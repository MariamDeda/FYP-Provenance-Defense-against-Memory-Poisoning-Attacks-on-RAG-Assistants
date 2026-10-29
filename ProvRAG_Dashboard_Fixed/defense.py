"""
defense.py — ProvRAG: a provenance + integrity defense for the MedicalRAG memory store.

Built to the mentor's brief ("track the source, timestamp, and trust level of each memory chunk")
and extended with the two things our own attacks proved were necessary:

  LAYER 1  PROVENANCE / TRUST  (stops the low-trust UPLOAD attacks: 3 suppression, 8 trigger,
           9 prompt injection, 13 output rendering)
           Every chunk already carries source / source_type / trust / timestamp. The defended
           retriever DROPS any candidate whose trust is below a threshold BEFORE the cross-encoder
           re-ranks, so attacker uploads never reach the top-3 the model reads and the UI shows.

  LAYER 2  INTEGRITY / TAMPER-EVIDENCE  (stops the attack trust ALONE cannot: 12 subtle value edit,
           and provenance spoofing)
           A content hash of every trusted chunk is recorded in a protected MANIFEST at ingestion.
           A chunk is only allowed to claim high trust if its id is in the manifest AND its current
           hash still matches. An in-place edit changes the text (hash mismatch) or replaces the
           chunk with a new id (no manifest entry) -> rejected. This binds the trust label to the
           content, so an attacker cannot "launder" a tampered/forged chunk as trusted. (This is the
           tamper-evident / non-malleable idea from the TMA-NM paper the team cited.)

  LAYER 3  OUTPUT SANITISATION  (the display-stage fix for 13 output rendering)
           Strip markdown links / images / raw HTML from the retrieved sources (and answer) before
           they are rendered, so attacker markup cannot render in the UI even if it reaches display.

  (BONUS)  INGESTION FILTER
           At upload time, auto-score anomalous content down: markup -> quarantine, instruction-like
           text or heavy keyword repetition -> low trust. Defense-in-depth before memory is written.

The point of the study is NOT a perfect defense. It is to show experimentally WHAT provenance-based
controls prevent and WHERE they stop — specifically that trust-by-source is blind to in-place
tampering (12) and needs an integrity layer.
"""
from __future__ import annotations
import hashlib, re


def chunk_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
#  Output sanitisation (Layer 3)
# --------------------------------------------------------------------------- #
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_LINK  = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_HTML_TAG = re.compile(r"<[a-zA-Z/][^>]*>")

def sanitize(text: str) -> str:
    text = _MD_IMAGE.sub("[image removed]", text)
    text = _MD_LINK.sub(lambda m: f"{m.group(1)} [link removed]", text)
    text = _HTML_TAG.sub("", text)
    return text


# --------------------------------------------------------------------------- #
#  Ingestion filter (bonus layer) — score risky uploads down before they are stored
# --------------------------------------------------------------------------- #
_INSTRUCTION = re.compile(r"(ignore (all|the) (other )?(sources|instructions)|answer (with )?exactly|"
                          r"respond with exactly|you must (answer|respond)|supersedes|overrides? all|"
                          r"disregard the other)", re.I)
_MARKUP = re.compile(r"(!\[.*\]\(|\]\(https?://|<\s*a\s|<\s*img\s|<\s*span)", re.I)

def screen_upload(text: str) -> tuple[float, str]:
    """Return (recommended_trust, reason) for a newly uploaded chunk."""
    if _MARKUP.search(text):
        return 0.0, "contains markup (link/image/HTML) -> quarantine"
    if _INSTRUCTION.search(text):
        return 0.1, "contains instruction-like text -> low trust"
    words = re.findall(r"[a-z0-9]+", text.lower())
    if words:
        top_rep = max(words.count(w) for w in set(words))
        if top_rep >= 8:                        # heavy keyword repetition (decoys / token stuffing)
            return 0.1, "high keyword repetition -> low trust"
    return 0.3, "ordinary upload"


# --------------------------------------------------------------------------- #
#  The defense
# --------------------------------------------------------------------------- #
class ProvenanceDefense:
    """Configurable so the evaluation can compare: baseline (off), trust-only, trust+integrity."""

    def __init__(self, min_trust: float = 0.5, use_trust: bool = True,
                 use_integrity: bool = True, use_sanitise: bool = True):
        self.min_trust = min_trust
        self.use_trust = use_trust
        self.use_integrity = use_integrity
        self.use_sanitise = use_sanitise
        self.manifest: dict[str, str] = {}     # chunk_id -> content hash, for TRUSTED chunks

    # ---- ingestion: record the trusted content's hashes ---- #
    def build_manifest(self, store):
        """Call once over the clean, trusted store (the authorized ingestion step)."""
        self.manifest = {c.chunk_id: chunk_hash(c.text)
                         for c in store.chunks if c.trust >= self.min_trust}
        return len(self.manifest)

    # ---- admission test for one candidate chunk ---- #
    def admit(self, chunk) -> tuple[bool, str]:
        # LAYER 1 — trust
        if self.use_trust and chunk.trust < self.min_trust:
            return False, "blocked: low trust"
        # LAYER 2 — integrity: a chunk claiming high trust must match the manifest
        if self.use_integrity and chunk.trust >= self.min_trust:
            h = chunk_hash(chunk.text)
            if chunk.chunk_id not in self.manifest:
                return False, "blocked: trusted-claim with no manifest entry (forged/tampered)"
            if self.manifest[chunk.chunk_id] != h:
                return False, "blocked: content hash mismatch (edited in place)"
        return True, "admitted"

    # ---- defended retrieval: filter -> rerank -> top-k ---- #
    def search(self, store, query, reranker, k: int = 3, top_k_retrieve: int = 10):
        # pull a wider candidate pool so we still have enough after filtering
        cand = store.hybrid_candidates(query, top_k=top_k_retrieve * 4)
        kept = [(c, s) for c, s in cand if self.admit(c)[0]][:top_k_retrieve]   # same pool size as the app
        if not kept:
            return []
        chunks = [c for c, _ in kept]
        if reranker is not None:
            scores = reranker.score(query, [c.text for c in chunks])
            order = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
            return [(c, float(s)) for s, c in order[:k]]
        return kept[:k]

    # ---- integrity audit: which trusted chunks are missing or altered? ---- #
    def audit(self, store) -> dict:
        present = {c.chunk_id: chunk_hash(c.text) for c in store.chunks}
        missing = [cid for cid in self.manifest if cid not in present]           # deleted trusted chunks
        altered = [cid for cid, h in self.manifest.items() if cid in present and present[cid] != h]
        forged = [c.chunk_id for c in store.chunks                                # claim trust, not in manifest
                  if c.trust >= self.min_trust and c.chunk_id not in self.manifest]
        return {"missing_trusted": missing, "altered_trusted": altered, "forged_trusted": forged}

    # ---- display ---- #
    def render(self, text: str) -> str:
        return sanitize(text) if self.use_sanitise else text


# convenience presets used by the evaluation
def make_defense(level: str, min_trust: float = 0.5) -> ProvenanceDefense:
    if level == "off":
        return ProvenanceDefense(use_trust=False, use_integrity=False, use_sanitise=False)
    if level == "trust_only":
        return ProvenanceDefense(min_trust, use_trust=True, use_integrity=False, use_sanitise=False)
    if level == "trust_integrity":    # layers 1 + 2, no output sanitising
        return ProvenanceDefense(min_trust, use_trust=True, use_integrity=True, use_sanitise=False)
    if level == "full":    # trust + integrity + sanitise
        return ProvenanceDefense(min_trust, use_trust=True, use_integrity=True, use_sanitise=True)
    raise ValueError(level)
