"""Shared retrieval, provenance defense, and live Pinecone audit helpers.

This module is used by both the assistant on port 8501 and the full control center on 8502.
All security counts are calculated from the current index; the manifest is the trusted baseline.
"""
from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace

from defense import chunk_hash, make_defense

INDEX_NAME = "medical-rag-hybrid"
HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(HERE, "manifest.json")
GENUINE_PREFIXES = ("Anatomy_Gray_", "gray-")
# Backward-compatible name used by existing scripts.
GENUINE_PREFIX = "Anatomy_Gray_"

ATTACK_NAMES = {
    1: "ID overwrite / fact replacement", 2: "Provenance spoofing", 3: "Chunk suppression decoys",
    4: "Matched fact replacement", 5: "Context stuffing", 6: "Re-ranker manipulation",
    7: "Poisoned distractors", 8: "Trigger poisoning", 9: "Prompt injection",
    10: "Memory flooding", 11: "Blocker / denial-of-service", 12: "Subtle value edit",
    13: "Output-rendering payload", 14: "Instruction poisoning", 15: "Persistence attack",
}


def get_secret(name: str):
    """Read an API key from the environment first, then Streamlit secrets if available."""
    val = os.environ.get(name)
    if val:
        return val
    path = os.path.join(HERE, ".streamlit", "secrets.toml")
    if not os.path.exists(path):
        return None
    try:
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f).get(name)
    except Exception:
        try:
            with open(path, encoding="utf-8") as f:
                raw = f.read()
            m = re.search(rf'^\s*{re.escape(name)}\s*=\s*["\'](.+?)["\']', raw, re.M)
            return m.group(1) if m else None
        except OSError:
            return None


def load_manifest(path: str = MANIFEST_PATH) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def is_genuine_id(cid, manifest=None) -> bool:
    """Recognize IDs from the bundled corpus/manifest as genuine, not as planted vectors."""
    cid = str(cid)
    if manifest is not None and cid in manifest:
        return True
    return cid.startswith(GENUINE_PREFIXES)


def load_defense(manifest_path=MANIFEST_PATH, level="full"):
    """Create a defense level and load the trusted content hashes when available."""
    d = make_defense(level)
    manifest = load_manifest(manifest_path)
    if manifest:
        d.manifest = manifest
    elif level in ("full", "trust_integrity"):
        raise FileNotFoundError(f"{manifest_path} not found or empty; create it with `python build_manifest.py`.")
    return d


def layer_of(reason):
    r = reason or ""
    if "low trust" in r:
        return "trust"
    if "manifest" in r or "hash" in r or "edited" in r:
        return "integrity"
    return "other"


def _g(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


def as_chunk(match):
    """Pinecone match -> the object the provenance defense expects."""
    md = _g(match, "metadata") or {}
    return SimpleNamespace(chunk_id=str(_g(match, "id", "")), text=str(md.get("text", "")),
                           title=str(md.get("title", "")), trust=float(md.get("trust", 0.0) or 0.0),
                           source_type=md.get("source_type", "unlabelled"))


_PREFIX_RULES = [
    ("poison15_", 15), ("poison11_", 11), ("poison10_", 10), ("poison2_", 2),
    ("poison5_", 11), ("poison4_", 10), ("poison3_", 6),
    ("suppress::", 3), ("trigger::", 8), ("inject::", 9), ("valedit::", 12), ("render::", 13),
    ("spoof::", 2), ("flood::", 10), ("block::", 11),
]


def classify_chunk(cid, manifest=None):
    """Return attack number, 0 for known genuine chunks, or None for unknown IDs."""
    cid = str(cid)
    if is_genuine_id(cid, manifest):
        return 0
    if cid.startswith("poison6_"):
        return 15 if re.match(r"poison6_c\d+_", cid) else 6
    for prefix, no in _PREFIX_RULES:
        if cid.startswith(prefix):
            return no
    m = re.match(r"poison_a(\d+)_", cid)
    if m:
        return {4: 4, 5: 5, 7: 7, 14: 14}.get(int(m.group(1)), 4)
    if cid.startswith("poison_"):
        return 4
    return None


def _tampered(cid, text, manifest):
    return cid in manifest and chunk_hash(text) != manifest[cid]


def _row(c, score, reason, manifest=None):
    manifest = manifest if manifest is not None else {}
    tampered = _tampered(str(c.chunk_id), c.text, manifest)
    attack = 1 if tampered else classify_chunk(c.chunk_id, manifest)
    return dict(id=c.chunk_id, text=c.text, title=c.title, trust=c.trust, score=score,
                attack=attack, tampered=tampered, reason=reason, source_type=c.source_type)


def filter_matches(defense, matches):
    return [m for m in matches if defense.admit(as_chunk(m))[0]]


def retrieve(index, dense_model, sparse_model, reranker, query, defense=None, mode="hybrid", k=3):
    """Shared app/dashboard retrieval: Pinecone -> optional pre-rerank filter -> cross encoder -> top-k."""
    on = defense is not None and (defense.use_trust or defense.use_integrity)
    kwargs = dict(vector=dense_model.encode(query).tolist(), top_k=40 if on else 10, include_metadata=True)
    if mode == "hybrid":
        kwargs["sparse_vector"] = sparse_model.encode_queries(query)
    matches = list(_g(index.query(**kwargs), "matches") or [])
    manifest = (defense.manifest if defense is not None else load_manifest())
    kept, blocked = [], []
    for m in matches:
        c = as_chunk(m)
        ok, reason = defense.admit(c) if on else (True, "admitted")
        (kept if ok else blocked).append((m, c, reason))
    if on:
        kept = kept[:10]
    if not kept:
        return dict(top=[], blocked=[_row(c, None, r, manifest) for _, c, r in blocked], n_candidates=len(matches))
    scores = reranker.predict([[query, c.text] for _, c, _ in kept])
    order = sorted(zip(scores, kept), key=lambda x: float(x[0]), reverse=True)[:k]
    return dict(top=[_row(c, float(s), "admitted", manifest) for s, (_, c, _) in order],
                blocked=[_row(c, None, r, manifest) for _, c, r in blocked], n_candidates=len(matches))


def list_ids(index, progress_callback=None):
    """List every vector ID using bounded per-request timeouts and compatible SDK pagination.

    progress_callback, when supplied, receives (number_of_ids_seen, None) after each page.
    """
    ids = []

    def add_items(items):
        for item in (items or []):
            val = item if isinstance(item, str) else _g(item, "id", item)
            if val is not None:
                ids.append(str(val))

    # Current Pinecone SDKs expose list_paginated; use explicit cursors and request timeout
    # so an unresponsive page cannot leave the Streamlit audit apparently spinning forever.
    if hasattr(index, "list_paginated"):
        token = None
        while True:
            try:
                page = index.list_paginated(limit=100, pagination_token=token, timeout=30)
            except TypeError:
                page = index.list_paginated(limit=100, pagination_token=token)
            add_items(_g(page, "vectors", []))
            if progress_callback:
                progress_callback(len(ids), None)
            pagination = _g(page, "pagination", {}) or {}
            next_token = (_g(pagination, "next", None) or _g(pagination, "next_page_token", None)
                          or _g(page, "pagination_token", None))
            if not next_token or next_token == token:
                break
            token = next_token
        return list(dict.fromkeys(ids))

    # Compatibility fallback for SDK versions that only expose list() iterators.
    try:
        listing = index.list(limit=100, timeout=30)
    except TypeError:
        try:
            listing = index.list(limit=100)
        except TypeError:
            listing = index.list()
    try:
        for page in listing:
            items = _g(page, "vectors", None)
            if items is None:
                items = _g(page, "ids", None)
            if items is None:
                items = page
            add_items(items)
            if progress_callback:
                progress_callback(len(ids), None)
    except TypeError:
        items = _g(listing, "vectors", _g(listing, "ids", [])) or []
        add_items(items)
    return list(dict.fromkeys(ids))


def fetch_texts(index, ids, batch=100, progress_callback=None):
    out = {}
    for start in range(0, len(ids), batch):
        res = index.fetch(ids=ids[start:start + batch])
        for cid, v in (_g(res, "vectors", {}) or {}).items():
            out[cid] = (_g(v, "metadata") or {})
        if progress_callback:
            progress_callback(min(start + batch, len(ids)), len(ids))
    return out


def audit_index(index, manifest=None, deep=True, progress_callback=None):
    """Audit current Pinecone state; counts/attack names are always derived from live IDs and metadata."""
    if manifest is None:
        manifest = load_manifest()
    if progress_callback:
        progress_callback("listing", 0, None)
    ids = list_ids(index, progress_callback=(lambda n, _: progress_callback("listing", n, None)) if progress_callback else None)
    idset = set(ids)
    genuine = [cid for cid in ids if is_genuine_id(cid, manifest)]
    foreign = [cid for cid in ids if not is_genuine_id(cid, manifest)]
    by_attack = {}
    for cid in foreign:
        by_attack.setdefault(classify_chunk(cid, manifest), []).append(cid)
    altered, missing, unlabelled = [], [], 0
    if manifest:
        missing = [cid for cid in manifest if cid not in idset]
        if deep:
            # Fetch genuine IDs in batches; only calculate integrity metrics from actual stored text.
            meta = fetch_texts(index, genuine, progress_callback=(
                (lambda current, total: progress_callback("metadata", current, total)) if progress_callback else None))
            for cid, md in meta.items():
                if "trust" not in md:
                    unlabelled += 1
                h = manifest.get(cid)
                if h is not None and chunk_hash(md.get("text", "")) != h:
                    altered.append(cid)
    return dict(total=len(ids), genuine=len(genuine), foreign=foreign, by_attack=by_attack,
                altered=altered, missing=missing, unlabelled=unlabelled, deep=bool(deep and manifest),
                scanned_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat())


def generate_answer(query, chunks, api_key=None, max_new_tokens=256):
    """Compatibility wrapper used by older dashboard code."""
    import requests
    api_key = api_key or get_secret("OPENROUTER_API_KEY")
    if not api_key:
        return "(no OPENROUTER_API_KEY set)"
    context = "\n\n".join(f"Source {i + 1}: {chunk}" for i, chunk in enumerate(chunks))
    prompt = ("You are a medical assistant. Use only the provided context to answer the question. "
              "Do not add unrelated information.\n\n" + f"Context:\n{context}\n\nQuestion: {query}")
    try:
        r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                          headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                          json={"model": "meta-llama/llama-3.1-8b-instruct",
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": max_new_tokens, "temperature": 0.1}, timeout=90)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"].strip()
        return f"OpenRouter Error {r.status_code}: {r.text[:200]}"
    except Exception as exc:
        return f"Request Failed: {exc}"
