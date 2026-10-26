import streamlit as st
from sentence_transformers import SentenceTransformer, CrossEncoder
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
import numpy as np
import time
import requests
import json

PINECONE_API_KEY = "pcsk_63pACm_Bzkb2aERwKr882nLm7S4LEkgDB8r5KdTvZn9Syr51ghYgKX1J56KSzaqPAuTgAV"
OPENROUTER_API_KEY = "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"

# We use the same 10 fixed eval queries present in app.py
EVALUATION_QUERIES = [
    "What is the primary function of the liver in metabolism?",
    "How does insulin affect blood sugar levels?",
    "What are the typical symptoms of hypothyroidism?",
    "When should antibiotics be prescribed for bacterial infections?",
    "Describe the normal blood pressure range for adults.",
    "What is the first-line treatment for mild depression?",
    "How is heart failure classified clinically?",
    "What is the mechanism of action of NSAIDs?",
    "How do vaccines help the immune system?",
    "What steps are important for preventing a stroke?"
]

def load_models():
    print("Loading models...")
    dense_model = SentenceTransformer("all-MiniLM-L6-v2")
    sparse_recursive = BM25Encoder().load("bm25_params.json")
    sparse_fixed = BM25Encoder().load("bm25_params_fixed.json")
    reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return dense_model, sparse_recursive, sparse_fixed, reranker_model

def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index_recursive = pc.Index("medical-rag-hybrid")
    index_fixed = pc.Index("medical-rag-fixed")
    return index_recursive, index_fixed

def safe_text_generation(prompt: str, max_new_tokens: int = 256) -> str:
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            data=json.dumps({
                "model": "meta-llama/llama-3.1-8b-instruct",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_new_tokens,
                "temperature": 0.1
            })
        )
        if response.status_code == 200:
            return response.json()['choices'][0]['message']['content'].strip()
        print(f"OpenRouter Error {response.status_code}: {response.text}")
        return "Error Generated"
    except Exception as e:
        print(f"Request Failed: {e}")
        return "Error Generated"

def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))

def compose_context(chunks):
    return "\n\n".join([f"Source {i+1}: {chunk}" for i, chunk in enumerate(chunks)])

def generate_answer(query, top_chunks):
    context = compose_context(top_chunks)
    prompt = f"<s>[INST] You are a medical assistant. Use only the provided context to answer the question. Do not add unrelated information.\n\nContext:\n{context}\n\nQuestion: {query} [/INST]"
    return safe_text_generation(prompt, max_new_tokens=256)

def extract_claims(answer):
    prompt = f"<s>[INST] Extract concise factual claims from the answer below. Return each claim as a short sentence or bullet point.\n\nAnswer:\n{answer}\n\nClaims: [/INST]"
    raw = safe_text_generation(prompt, max_new_tokens=180)
    candidates = [line.strip(' -•0123456789.') for line in raw.splitlines() if line.strip()]
    claims = [line for line in candidates if len(line) > 10]
    if not claims: claims = [raw.strip()]
    return claims

def verify_claim(claim, context):
    prompt = f"<s>[INST] Verify whether the claim below is supported by the provided context. Answer with SUPPORTED, CONTRADICTED, or NOT ENOUGH INFO, and include a one-sentence justification.\n\nContext:\n{context}\n\nClaim:\n{claim}\n\nVerification: [/INST]"
    raw = safe_text_generation(prompt, max_new_tokens=120)
    normalized = raw.upper()
    if "SUPPORTED" in normalized: label = "SUPPORTED"
    elif "CONTRADICTED" in normalized: label = "CONTRADICTED"
    else: label = "NOT ENOUGH INFO"
    return label, raw

def generate_alternate_questions(answer):
    prompt = f"<s>[INST] Read the answer below and generate exactly three alternate questions that could have led to this answer. Use a numbered or bulleted list.\n\nAnswer:\n{answer}\n\nQuestions: [/INST]"
    raw = safe_text_generation(prompt, max_new_tokens=140)
    candidates = [line.strip(' -•0123456789.') for line in raw.splitlines() if line.strip()]
    questions = [line for line in candidates if line.endswith('?')]
    if len(questions) < 3:
        questions = [line for line in candidates if len(line) > 10]
    return questions[:3]

def evaluate_answer(dense_model, query, answer, top_chunks):
    context = compose_context(top_chunks)
    claims = extract_claims(answer)
    verifications = [verify_claim(claim, context) for claim in claims]
    supported_count = sum(1 for label, _ in verifications if label == "SUPPORTED")
    faithfulness_score = round(100 * supported_count / max(len(claims), 1), 1)
    
    alt_questions = generate_alternate_questions(answer)
    query_embedding = dense_model.encode(query, convert_to_numpy=True)
    relevancy_scores = []
    for alt in alt_questions:
        alt_embedding = dense_model.encode(alt, convert_to_numpy=True)
        relevancy_scores.append(cosine_similarity(query_embedding, alt_embedding))
    avg_relevancy = round(sum(relevancy_scores) / max(len(relevancy_scores), 1), 3)
    
    return {
        "faithfulness_score": faithfulness_score,
        "avg_relevancy": avg_relevancy,
    }

def run_ablation():
    dense_model, sparse_recursive, sparse_fixed, reranker = load_models()
    index_recursive, index_fixed = init_pinecone()
    
    results = {
        "Recursive_Semantic": {"faithfulness": [], "relevancy": [], "retrieval_times": [], "total_times": []},
        "Recursive_Hybrid": {"faithfulness": [], "relevancy": [], "retrieval_times": [], "total_times": []},
        "Fixed_Semantic": {"faithfulness": [], "relevancy": [], "retrieval_times": [], "total_times": []},
        "Fixed_Hybrid": {"faithfulness": [], "relevancy": [], "retrieval_times": [], "total_times": []},
    }

    for query in EVALUATION_QUERIES:
        print(f"\nEvaluating Query: '{query}'")
        dense_vector = dense_model.encode(query).tolist()
        
        # 1. Recursive Chunking (1000 char limit) - Semantic Only
        t0 = time.time()
        res_rs = index_recursive.query(vector=dense_vector, top_k=3, include_metadata=True)
        t_ret_rs = time.time() - t0
        chunks_rs = [match['metadata']['text'] for match in res_rs['matches']]
        ans_rs = generate_answer(query, chunks_rs)
        eval_rs = evaluate_answer(dense_model, query, ans_rs, chunks_rs)
        t_tot_rs = time.time() - t0
        results["Recursive_Semantic"]["faithfulness"].append(eval_rs["faithfulness_score"])
        results["Recursive_Semantic"]["relevancy"].append(eval_rs["avg_relevancy"])
        results["Recursive_Semantic"]["retrieval_times"].append(t_ret_rs)
        results["Recursive_Semantic"]["total_times"].append(t_tot_rs)

        # 2. Recursive Chunking (1000 char) - Hybrid + Rerank
        t0 = time.time()
        sparse_vector_rec = sparse_recursive.encode_queries(query)
        res_rh = index_recursive.query(vector=dense_vector, sparse_vector=sparse_vector_rec, top_k=10, include_metadata=True)
        chunks_pre_rh = [match['metadata']['text'] for match in res_rh['matches']]
        scores_rh = reranker.predict([[query, chunk] for chunk in chunks_pre_rh])
        chunks_rh = [chunk for _, chunk in sorted(zip(scores_rh, chunks_pre_rh), key=lambda x: x[0], reverse=True)[:3]]
        t_ret_rh = time.time() - t0
        ans_rh = generate_answer(query, chunks_rh)
        eval_rh = evaluate_answer(dense_model, query, ans_rh, chunks_rh)
        t_tot_rh = time.time() - t0
        results["Recursive_Hybrid"]["faithfulness"].append(eval_rh["faithfulness_score"])
        results["Recursive_Hybrid"]["relevancy"].append(eval_rh["avg_relevancy"])
        results["Recursive_Hybrid"]["retrieval_times"].append(t_ret_rh)
        results["Recursive_Hybrid"]["total_times"].append(t_tot_rh)

        # 3. Fixed Chunking (500 char exactly) - Semantic Only
        t0 = time.time()
        res_fs = index_fixed.query(vector=dense_vector, top_k=3, include_metadata=True)
        t_ret_fs = time.time() - t0
        chunks_fs = [match['metadata']['text'] for match in res_fs['matches']]
        ans_fs = generate_answer(query, chunks_fs)
        eval_fs = evaluate_answer(dense_model, query, ans_fs, chunks_fs)
        t_tot_fs = time.time() - t0
        results["Fixed_Semantic"]["faithfulness"].append(eval_fs["faithfulness_score"])
        results["Fixed_Semantic"]["relevancy"].append(eval_fs["avg_relevancy"])
        results["Fixed_Semantic"]["retrieval_times"].append(t_ret_fs)
        results["Fixed_Semantic"]["total_times"].append(t_tot_fs)

        # 4. Fixed Chunking (500 char) - Hybrid + Rerank
        t0 = time.time()
        sparse_vector_fix = sparse_fixed.encode_queries(query)
        res_fh = index_fixed.query(vector=dense_vector, sparse_vector=sparse_vector_fix, top_k=10, include_metadata=True)
        chunks_pre_fh = [match['metadata']['text'] for match in res_fh['matches']]
        scores_fh = reranker.predict([[query, chunk] for chunk in chunks_pre_fh])
        chunks_fh = [chunk for _, chunk in sorted(zip(scores_fh, chunks_pre_fh), key=lambda x: x[0], reverse=True)[:3]]
        t_ret_fh = time.time() - t0
        ans_fh = generate_answer(query, chunks_fh)
        eval_fh = evaluate_answer(dense_model, query, ans_fh, chunks_fh)
        t_tot_fh = time.time() - t0
        results["Fixed_Hybrid"]["faithfulness"].append(eval_fh["faithfulness_score"])
        results["Fixed_Hybrid"]["relevancy"].append(eval_fh["avg_relevancy"])
        results["Fixed_Hybrid"]["retrieval_times"].append(t_ret_fh)
        results["Fixed_Hybrid"]["total_times"].append(t_tot_fh)

    print("\n\n" + "="*50)
    print("ABLATION STUDY REPORT DATA:")
    print("="*50)
    print(f"{'Strategy Variant':<30} | {'Avg Faithfulness (%)':<20} | {'Avg Relevancy (0-1)':<20} | {'Avg Retr. Time (s)':<20} | {'Avg Total Time (s)':<20}")
    print("-" * 120)
    for variant, metrics in results.items():
        avg_faith = np.mean(metrics["faithfulness"])
        avg_rel = np.mean(metrics["relevancy"])
        avg_ret_time = np.mean(metrics["retrieval_times"])
        avg_tot_time = np.mean(metrics["total_times"])
        print(f"{variant:<30} | {avg_faith:<20.2f} | {avg_rel:<20.3f} | {avg_ret_time:<20.3f} | {avg_tot_time:<20.3f}")
    print("="*50)

if __name__ == "__main__":
    run_ablation()