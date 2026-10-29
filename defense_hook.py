"""defense_hook.py - glue between the ProvRAG defense and the real Pinecone-based app.py."""
import json
from types import SimpleNamespace
from defense import make_defense


def load_defense(manifest_path="manifest.json", level="full"):
    """Load the defense + the trusted manifest (the 'notary logbook')."""
    d = make_defense(level)
    with open(manifest_path, encoding="utf-8") as f:
        d.manifest = json.load(f)
    return d


def filter_matches(defense, matches):
    """Drop every Pinecone match that fails the trust check or the integrity check.
    Call this BEFORE the cross-encoder re-ranks. A match with no 'trust' label is treated as
    untrusted (trust 0.0), so unlabeled / attacker-inserted vectors are dropped."""
    kept = []
    for m in matches:
        md = m["metadata"]
        chunk = SimpleNamespace(chunk_id=m["id"], text=md.get("text", ""),
                                trust=float(md.get("trust", 0.0)))
        if defense.admit(chunk)[0]:
            kept.append(m)
    return kept
