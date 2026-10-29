"""build_manifest.py - ONE-TIME: record the SHA-256 fingerprint of every trusted chunk -> manifest.json.
Run on the CLEAN corpus, before any attack. Needs no Pinecone key.
Run:  python build_manifest.py
"""
import json, os
from defense import chunk_hash

def find_corpus():
    """Find the corpus file whether it is named .json or .jsonl (override: set CORPUS_PATH)."""
    import glob
    if os.environ.get("CORPUS_PATH"):
        return os.environ["CORPUS_PATH"]
    for pat in ("textbooks/chunk/Anatomy_Gray.json*", "textbooks/chunk/*.json*", "*Gray*.json*", "*.json"):
        hits = [p for p in glob.glob(pat) if os.path.basename(p) not in ("manifest.json", "bm25_params.json", "bm25_params_fixed.json")]
        if hits:
            return hits[0]
    raise SystemExit("Corpus not found. Put it in textbooks/chunk/ or set CORPUS_PATH=path\\to\\file.json")

def load_corpus(path):
    """Read the corpus whether it is JSON-Lines (one object per line) or one JSON array."""
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]

CORPUS = find_corpus()
print("Using corpus file:", CORPUS)
manifest = {}
for row in load_corpus(CORPUS):
    clean = row["content"].encode("ascii", "ignore").decode("ascii")   # SAME cleaning build_index.py applies
    manifest[row["id"]] = chunk_hash(clean)
with open("manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f)
print(f"Wrote manifest.json with {len(manifest)} fingerprints.")
