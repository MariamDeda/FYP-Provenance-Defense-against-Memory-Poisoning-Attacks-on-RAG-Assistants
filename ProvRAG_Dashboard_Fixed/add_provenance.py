"""add_provenance.py - ONE-TIME: stamp every existing Pinecone vector with its provenance label.
Does not re-embed anything; it only adds metadata (source, source_type, trust, timestamp).
Run:  set PINECONE_API_KEY=...   then   python add_provenance.py
"""
import json, os, datetime
from pinecone import Pinecone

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
INDEX_NAME = "medical-rag-hybrid"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])      # key comes from the environment, never hard-coded
index = pc.Index(INDEX_NAME)
stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

ids = [row["id"] for row in load_corpus(CORPUS)]
print(f"Stamping {len(ids)} vectors...")
for n, cid in enumerate(ids, 1):
    index.update(id=cid, set_metadata={"source": "gray_anatomy_textbook", "source_type": "curated",
                                       "trust": 1.0, "timestamp": stamp})
    if n % 250 == 0:
        print(f"  {n}/{len(ids)}")
print("Done.")
