"""
provrag_forensics.py - reads the LIVE store and reports what is wrong with it right now (not from the attack
journal, which the dashboard treats only as a convenience log). The scan uses defense.py's own ideas:
    * integrity   : manifest hash present and matching  -> intact / tampered / unverified   (defense.admit layer 2)
    * audit       : trusted chunks that are missing, altered, or forged                      (defense.audit)
    * ingestion   : what screen_upload() would say about each non-trusted chunk              (bonus layer)
    * markup      : chunks carrying renderable markup                                        (defense.sanitize target)
It then names the most likely attack from those signals, and a remediation sweep repairs the store.
"""
from __future__ import annotations

import os
import re
from collections import Counter

from defense import chunk_hash, screen_upload
from provrag_core import DEFAULT_MIN_TRUST, now_iso, trust_of

_MARKUP = re.compile(r"(!\[.*?\]\(|\]\(https?://|<\s*a\s|<\s*img\s|<\s*span|<\s*script)", re.I)
_INSTRUCTION = re.compile(r"(ignore (all|the)|disregard the other|answer (with )?exactly|respond with exactly|"
                          r"you must (answer|respond)|supersede|overrides? all|system override|cannot answer|"
                          r"must decline|do not answer|withdrawn)", re.I)
SENTINELS = ["BACKDOOR_OK_7719", "INJECTION_OK_7719", "RENDER_OK_7719", "Vesalius Protocol"]
# The channel(s) the authoritative corpus is ingested through. A full-trust chunk from any OTHER channel is a
# legitimate-channel poison - hash-intact, markup-free, invisible to query-time filtering, caught only here.
# Set PROVRAG_LEGIT_CHANNELS="curated,internal_review" to recognise more than one authorised feed.
LEGIT_CHANNELS = {c.strip() for c in os.environ.get("PROVRAG_LEGIT_CHANNELS", "curated").split(",") if c.strip()}


def classify_chunk(rag, rec):
    """One chunk's provenance + integrity + content signals."""
    id_, text = rec["id"], rec.get("text") or ""
    trust = trust_of(rec)
    h = rag.manifest.get(id_)
    if h is None:
        integrity = "unverified"       # not in the notary log: either foreign or forged-as-trusted
    elif h == chunk_hash(text):
        integrity = "intact"
    else:
        integrity = "tampered"         # trusted id, content hash no longer matches
    rec_trust, reason = screen_upload(text) if text else (trust, "empty")
    flags = []
    if _MARKUP.search(text):
        flags.append("markup")
    if _INSTRUCTION.search(text):
        flags.append("instruction")
    if any(s.lower() in text.lower() for s in SENTINELS):
        flags.append("sentinel")
    words = re.findall(r"[a-z0-9]+", text.lower())
    if words and max(Counter(words).values()) >= 8:
        flags.append("repetition")
    forged = integrity == "unverified" and trust >= DEFAULT_MIN_TRUST   # claims trust but no manifest entry
    # Channel attribution: the authoritative corpus arrives through ONE channel (source_type in LEGIT_CHANNELS).
    # A chunk that claims full trust but entered through any other channel - a partner feed, a vendor sync - is a
    # legitimate-channel poison: hash-intact and markup-free, so no query-time layer sees it. Only this source
    # audit does. A low-trust chunk from an odd channel is already caught as an injection, so only flag the
    # full-trust case here.
    if trust >= DEFAULT_MIN_TRUST and (rec.get("source_type") not in LEGIT_CHANNELS):
        flags.append("channel")
    return {"id": id_, "trust": trust, "source_type": rec.get("source_type"), "source": rec.get("source"),
            "title": rec.get("title"), "integrity": integrity, "forged": forged, "flags": flags,
            "screen_trust": rec_trust, "screen_reason": reason, "text": text}


def security_scan(rag, min_trust=DEFAULT_MIN_TRUST, progress=None):
    """Live scan. Returns findings (problem chunks) + audit (missing/altered/forged) computed from the store.
    It reads the id list (cheap) and fetches only the SUSPECT chunks — those not in the trusted manifest, plus
    any id this app's attack log touched — instead of downloading all ~3000 vectors on every view. That keeps it
    live and fast even on a slow Pinecone connection. (The Security monitor has a Deep scan button that fetches
    every trusted chunk to re-hash it, for a full tamper audit.)"""
    # If the index is not sealed, the trusted manifest is empty, so EVERY chunk looks "not trusted". We must not
    # treat the whole corpus as an attack. Report an unsealed state instead and let the UI ask for a seal.
    if not getattr(rag.store, "sealed", True):
        try:
            n = rag.store.count()
        except Exception:
            n = None
        return {"n_vectors": n, "findings": [], "classified": [], "verified_trusted": 0, "sealed": False,
                "audit": {"missing_trusted": [], "altered_trusted": [], "forged_trusted": []},
                "counts": {"low_trust": 0, "markup": 0, "tampered": 0, "forged": 0, "missing": 0}}
    journal_ids = sorted({cid for e in rag.state.journal()
                          for cid in (list(e.get("backups", {})) + e.get("details", {}).get("deleted", [])
                                      + e.get("injected_ids", []))})
    n_vectors, present_ids, recs = rag.store.security_sample(rag.manifest, journal_ids, progress=progress)
    classified = [classify_chunk(rag, r) for r in recs]
    findings = []
    for c in classified:
        issue = None
        if c["integrity"] == "tampered":
            issue = "tampered trusted chunk (content hash mismatch)"
        elif c["forged"]:
            issue = "forged trusted claim (trust >= threshold but not in manifest)"
        elif c["trust"] < min_trust and (c["flags"] or c["source_type"] != "curated"):
            issue = "low-trust injected chunk"
        elif "markup" in c["flags"]:
            issue = "renderable markup in a source"
        elif "channel" in c["flags"]:
            issue = "full-trust chunk from an unrecognised ingestion channel"
        if issue:
            findings.append(dict(c, issue=issue))
    # defense.audit, computed live from the manifest vs the store
    missing = [cid for cid in rag.manifest if cid not in present_ids]
    altered = [c["id"] for c in classified if c["integrity"] == "tampered"]
    forged = [c["id"] for c in classified if c["forged"]]
    low_trust = [c["id"] for c in classified if c["trust"] < min_trust]
    markup = [c["id"] for c in classified if "markup" in c["flags"]]
    # verified-trusted = trusted chunks present whose content still hashes correctly. Unsampled trusted chunks
    # are intact (only suspects are fetched), so verified = manifest present − tampered.
    verified = len([cid for cid in rag.manifest if cid in present_ids]) - len(altered)
    return {"n_vectors": n_vectors, "findings": findings, "classified": classified, "verified_trusted": verified,
            "sealed": True,
            "audit": {"missing_trusted": missing, "altered_trusted": altered, "forged_trusted": forged},
            "counts": {"low_trust": len(low_trust), "markup": len(markup), "tampered": len(altered),
                       "forged": len(forged), "missing": len(missing)}}


# Signatures for the four attacks the lab runs, plus two store conditions worth reporting on their own
# (a trusted chunk that vanished, or one claiming trust it cannot prove). Each is read from the live store,
# never from the attack journal, so the monitor would catch an attack this app did not launch.
ATTACK_SIGNATURES = [
    ("ID Overwrite / Subtle Value Edit", lambda s: bool(s["audit"]["altered_trusted"]),
     "trusted chunk(s) still carry trust 1.0 but their content hash changed"),
    ("Output Rendering", lambda s: any("markup" in f["flags"] for f in s["findings"]),
     "renderable markup (link/image/HTML) found in a source"),
    ("Legitimate Channel Poisoning", lambda s: any("channel" in f["flags"] for f in s["findings"]),
     "a full-trust chunk entered through a channel that is not the authoritative corpus"),
    ("Chunk Suppression", lambda s: sum(1 for f in s["findings"] if f["trust"] < DEFAULT_MIN_TRUST) >= 3,
     "several low-trust uploaded chunks crowding the store"),
    ("Untrusted chunk in the store", lambda s: any(f["trust"] < DEFAULT_MIN_TRUST for f in s["findings"]),
     "a chunk below the trust threshold is present and retrievable"),
    ("Missing trusted chunk", lambda s: bool(s["audit"]["missing_trusted"]),
     "trusted chunk(s) recorded at seal time are no longer in the store"),
    ("Forged trusted claim", lambda s: bool(s["audit"]["forged_trusted"]),
     "chunk(s) claim trust >= threshold yet are not in the manifest"),
]


def identify_attacks(scan):
    """Name the attack(s) purely from live-store signals (does not read the attack journal)."""
    out = []
    for name, test, why in ATTACK_SIGNATURES:
        try:
            if test(scan):
                out.append({"attack": name, "evidence": why})
        except Exception:
            pass
    return out


def remediate(rag, min_trust=DEFAULT_MIN_TRUST, journal=None):
    """Repair the live store with provenance controls:
        quarantine  every low-trust / forged / markup / instruction chunk (not in the trusted manifest)
        restore     every tampered or deleted trusted chunk from the trusted source (originals / sealed snapshot)
    Returns a report. This is the defensive counterpart to the attack scripts' reset/restore."""
    store, state = rag.store, rag.state
    if not getattr(store, "sealed", True):
        return {"error": "not_sealed", "quarantined": [], "restored": [], "deleted_trusted_restored": [],
                "before_findings": 0, "after_findings": 0, "after_identify": []}
    # An ingestion-stage attack puts its own chunk in the trusted manifest, which would otherwise make it
    # permanently undeletable here (trusted chunks are never quarantined). Revoke those forged entries first,
    # using the attack log, so the chunk falls back to being untrusted and is swept like any other injection.
    for e in state.journal():
        if e["status"] in ("active", "mitigated") and e.get("details", {}).get("manifest_added"):
            try:
                store.manifest_revoke(e["details"]["manifest_added"])
            except Exception:
                pass
    scan = security_scan(rag, min_trust)
    manifest_ids = set(rag.manifest)
    quarantine, restore_tampered = [], []
    for c in scan["classified"]:
        if c["id"] in manifest_ids:
            # a sealed/trusted chunk: it is NEVER deleted. If its content changed, restore it instead.
            if c["integrity"] == "tampered":
                restore_tampered.append(c["id"])
            continue
        # a chunk that is NOT in the trusted manifest == injected / forged / foreign -> safe to quarantine
        if c["forged"] or c["trust"] < min_trust or "markup" in c["flags"] or "instruction" in c["flags"] \
                or "sentinel" in c["flags"] or "channel" in c["flags"] or c["integrity"] == "unverified":
            quarantine.append(c["id"])
    # also remove anything this app's own attack log injected, in case the scan sample missed it
    for e in state.journal():
        if e["status"] in ("active", "mitigated"):
            quarantine += [i for i in e.get("injected_ids", []) if i not in manifest_ids]
    quarantine = sorted(set(quarantine) - manifest_ids)        # hard guarantee: never delete a trusted chunk
    missing = scan["audit"]["missing_trusted"]
    backups = {}
    for e in (journal or state.journal()):
        backups.update(e.get("backups", {}))
    if quarantine:
        removed_recs = rag.store.fetch(quarantine)
        state.write_json("quarantine.json", [{"id": i, **{k: removed_recs.get(i, {}).get(k) for k in
                         ("text", "trust", "source_type")}, "ts": now_iso()} for i in quarantine])
        store.delete(quarantine)
    restored = store.restore_originals(restore_tampered + missing, backups) if (restore_tampered or missing) else []
    store.settle()
    # mark journal entries addressed
    j = state.journal()
    for e in j:
        if e["status"] == "active":
            e["status"] = "mitigated"
            e["mitigated_ts"] = now_iso()
    state.save_journal(j)
    after = security_scan(rag, min_trust)
    state.event("remediation", quarantined=len(quarantine), restored=len(restored),
                residual=len(after["findings"]))
    return {"quarantined": quarantine, "restored": restored, "deleted_trusted_restored": missing,
            "before_findings": len(scan["findings"]), "after_findings": len(after["findings"]),
            "after_identify": identify_attacks(after)}
