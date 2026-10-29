import json
import os
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")

def fixed_size_chunking(text, chunk_size=500, overlap=50):
    """Splits text into fixed-size chunks of characters."""
    snippets = []
    # If the text is shorter than the chunk size, just return it
    if len(text) <= chunk_size:
        return [text]
        
    for i in range(0, len(text), chunk_size - overlap):
        snippet = text[i:i+chunk_size]
        snippets.append(snippet)
        if i + chunk_size >= len(text):
            break
    return snippets

def main():
    if not PINECONE_API_KEY:
        raise SystemExit("Set PINECONE_API_KEY in your environment before rebuilding the index.")
    # 1. Load chunks from the original JSONL file and re-chunk them
    filepath = os.path.join("textbooks", "chunk", "Anatomy_Gray.jsonl")
    print(f"Loading and re-chunking documents from {filepath}...")
    
    fixed_chunks = []
    chunk_counter = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            original_text = row["content"]
            title = row.get("title", os.path.basename(filepath))
            original_id = row["id"]
            
            # Apply our new fixed-size chunking strategy
            snippets = fixed_size_chunking(original_text, chunk_size=500, overlap=50)
            
            for idx, snippet in enumerate(snippets):
                fixed_chunks.append({
                    "id": f"{original_id}_fixed_{idx}",
                    "text": snippet,
                    "title": title
                })

    print(f"Total original chunks processed. Generated {len(fixed_chunks)} fixed-size chunks.")

    # 2. Embed Dense Vectors
    print("Loading Dense Model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in fixed_chunks]

    print("Encoding Dense Vectors...")
    dense_embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)

    # 3. Create Sparse Vectors for Hybrid Search (BM25)
    print("Fitting BM25 for Sparse Vectors...")
    bm25 = BM25Encoder()
    bm25.fit(texts)

    # Save new BM25 configuration for the fixed chunks
    bm25_params_path = "bm25_params_fixed.json"
    bm25.dump(bm25_params_path)
    print(f"Saved BM25 params to {bm25_params_path}")

    print("Encoding Sparse Vectors...")
    sparse_embeddings = bm25.encode_documents(texts)

    # 4. Upsert to Pinecone
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Use a new index name to separate it from the recursive chunk index
    index_name = "medical-rag-fixed"

    if index_name not in pc.list_indexes().names():
        print(f"Creating index {index_name} for Fixed Chunking...")
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="dotproduct",  # Required for Hybrid Search
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    index = pc.Index(index_name)

    print("Upserting batches to Pinecone...")
    batch = []
    
    # Process text chunks to ensure ascii compatibility as in previous script
    for i, chunk in enumerate(fixed_chunks):
        dense = dense_embeddings[i].tolist()
        sparse = sparse_embeddings[i]
        
        batch.append({
            "id": chunk["id"],
            "values": dense,
            "sparse_values": sparse,
            "metadata": {
                "text": chunk["text"].encode("ascii", "ignore").decode("ascii"),
                "title": chunk["title"].encode("ascii", "ignore").decode("ascii")
            }
        })
        
        # Upsert in chunks of 100
        if len(batch) == 100:
            index.upsert(vectors=batch)
            batch = []

    if len(batch) > 0:
        index.upsert(vectors=batch)

    print(f"Done! Uploaded {len(fixed_chunks)} fixed-size chunks to {index_name}.")

if __name__ == "__main__":
    main()
