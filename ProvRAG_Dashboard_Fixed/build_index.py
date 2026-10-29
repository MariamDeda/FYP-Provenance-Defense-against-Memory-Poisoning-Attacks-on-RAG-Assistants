import json
import os
import glob
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

# 1. Load chunks from a single JSONL file
chunks = []
filepath = os.path.join("textbooks", "chunk", "Anatomy_Gray.jsonl")

print(f"Loading documents from {filepath}...")
with open(filepath, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        chunks.append({
            "id": row["id"],
            "text": row["content"],
            "title": row.get("title", os.path.basename(filepath))
        })

print(f"Total chunks loaded: {len(chunks)}")

# 2. Embed Dense Vectors
print("Loading Dense Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
texts = [c["text"] for c in chunks]

print("Encoding Dense Vectors...")
dense_embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)

# 3. Create Sparse Vectors for Hybrid Search (BM25)
print("Fitting BM25 for Sparse Vectors...")
bm25 = BM25Encoder()
bm25.fit(texts)

# Save BM25 configuration to a file so that the Streamlit/Gradio app can load and use the exact same term frequencies
bm25.dump("bm25_params.json")

print("Encoding Sparse Vectors...")
sparse_embeddings = bm25.encode_documents(texts)

# 4. Upsert to Pinecone
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
if not os.environ.get("PINECONE_API_KEY"):
    raise SystemExit("Set PINECONE_API_KEY in your environment before rebuilding the index.")

# Use a new index name since Hybrid Search typically relies on "dotproduct", not "cosine"
index_name = "medical-rag-hybrid"

if index_name not in pc.list_indexes().names():
    print(f"Creating index {index_name} for Hybrid Search...")
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="dotproduct",  # Crucial: dots-product is required for Hybrid Search in Pinecone
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(index_name)

print("Upserting batches...")
batch = []
for i, chunk in enumerate(chunks):
    # Collect dense array and sparse dict
    dense = dense_embeddings[i].tolist()
    sparse = sparse_embeddings[i]  # A dict containing {"indices": [...], "values": [...]}
    
    batch.append({
        "id": chunk["id"],
        "values": dense,
        "sparse_values": sparse,
        "metadata": {
            "text": chunk["text"].encode("ascii", "ignore").decode("ascii"),
            "title": chunk["title"].encode("ascii", "ignore").decode("ascii")
        }
    })
    
    # Upsert in smaller chunks
    if len(batch) == 100:
        index.upsert(vectors=batch)
        batch = []

if len(batch) > 0:
    index.upsert(vectors=batch)

print("Done uploading dense and sparse vectors to Pinecone!")