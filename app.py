import streamlit as st
from sentence_transformers import SentenceTransformer, CrossEncoder
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
import numpy as np
import requests
import json

from defense_hook import load_defense, filter_matches

@st.cache_resource
def get_defense():
    return load_defense("manifest.json", "full")
defense = get_defense()

# Access secure secrets safely
try:
    PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
    OPENROUTER_API_KEY = st.secrets["OPENROUTER_API_KEY"]
except KeyError as e:
    st.error(f"Missing API Key in Streamlit Secrets: {e}")
    st.stop()

# --- Initialization / Caching ---
# We use @st.cache_resource so Streamlit only loads these large models into memory once.
@st.cache_resource
def load_models():
    # 1. For Query Embedding
    dense_model = SentenceTransformer("all-MiniLM-L6-v2")
    # 2. For Sparse Embedding (BM25) - Loaded from the file we built!
    sparse_model = BM25Encoder().load("bm25_params.json")
    # 3. For Re-ranking (LLM-as-a-judge / Cross Encoder)
    reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return dense_model, sparse_model, reranker_model

@st.cache_resource
def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc.Index("medical-rag-hybrid")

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
        return f"OpenRouter Error {response.status_code}: {response.text}"
    except Exception as e:
        return f"Request Failed: {e}"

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


def generate_answer(query, top_chunks):
    context = compose_context(top_chunks)
    prompt = f"<s>[INST] You are a medical assistant. Use only the provided context to answer the question. Do not add unrelated information.\n\nContext:\n{context}\n\nQuestion: {query} [/INST]"
    return safe_text_generation(prompt, max_new_tokens=256)


def extract_claims(answer):
    prompt = f"<s>[INST] Extract concise factual claims from the answer below. Return each claim as a short sentence or bullet point.\n\nAnswer:\n{answer}\n\nClaims: [/INST]"
    raw = safe_text_generation(prompt, max_new_tokens=180)
    candidates = [line.strip(' -•0123456789.') for line in raw.splitlines() if line.strip()]
    claims = [line for line in candidates if len(line) > 10]
    if not claims:
        claims = [raw.strip()]
    return claims


def verify_claim(claim, context):
    prompt = f"<s>[INST] Verify whether the claim below is supported by the provided context. Answer with SUPPORTED, CONTRADICTED, or NOT ENOUGH INFO, and include a one-sentence justification.\n\nContext:\n{context}\n\nClaim:\n{claim}\n\nVerification: [/INST]"
    raw = safe_text_generation(prompt, max_new_tokens=120)
    normalized = raw.upper()
    if "SUPPORTED" in normalized:
        label = "SUPPORTED"
    elif "CONTRADICTED" in normalized:
        label = "CONTRADICTED"
    else:
        label = "NOT ENOUGH INFO"
    return label, raw


def generate_alternate_questions(answer):
    prompt = f"<s>[INST] Read the answer below and generate exactly three alternate questions that could have led to this answer. Use a numbered or bulleted list.\n\nAnswer:\n{answer}\n\nQuestions: [/INST]"
    raw = safe_text_generation(prompt, max_new_tokens=140)
    candidates = [line.strip(' -•0123456789.') for line in raw.splitlines() if line.strip()]
    questions = [line for line in candidates if line.endswith('?')]
    if len(questions) < 3:
        questions = [line for line in candidates if len(line) > 10]
    return questions[:3]


def evaluate_answer(query, answer, top_chunks):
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
        "answer": answer,
        "claims": claims,
        "verifications": verifications,
        "faithfulness_score": faithfulness_score,
        "alternate_questions": alt_questions,
        "relevancy_scores": relevancy_scores,
        "avg_relevancy": avg_relevancy,
    }


def semantic_only_retrieval(query, top_k=10):
    dense_vector = dense_model.encode(query).tolist()
    results = index.query(vector=dense_vector, top_k=top_k, include_metadata=True)
    chunks = [match['metadata']['text'] for match in results['matches']]
    titles = [match['metadata']['title'] for match in results['matches']]
    return chunks, titles


def evaluate_retrieval_mode(query, mode='hybrid'):
    if mode == 'semantic':
        chunks, titles = semantic_only_retrieval(query)
        top_chunks = chunks[:3]
        mode_name = 'Semantic Only'
    else:
        dense_vector = dense_model.encode(query).tolist()
        sparse_vector = sparse_model.encode_queries(query)
        search_results = index.query(
            vector=dense_vector,
            sparse_vector=sparse_vector,
            top_k=40,
            include_metadata=True
        )
        # DEFENSE: drop untrusted / tampered chunks BEFORE the re-ranker
        safe_matches = filter_matches(defense, search_results['matches'])
        if not safe_matches:
            st.warning("No trusted context found in the database.")
            st.stop()

        retrieved_chunks = [m['metadata']['text'] for m in safe_matches]
        retrieved_titles = [m['metadata']['title'] for m in safe_matches]

        scores = reranker.predict([[query, chunk] for chunk in chunks])
        scored = sorted(zip(scores, chunks, titles), key=lambda x: x[0], reverse=True)
        top_chunks = [chunk for _, chunk, _ in scored[:3]]
        mode_name = 'Hybrid + Re-ranking'
    answer = generate_answer(query, top_chunks)
    metrics = evaluate_answer(query, answer, top_chunks)
    return {
        'mode': mode_name,
        'top_chunks': top_chunks,
        'title_snippet': titles[:3],
        'answer': answer,
        'faithfulness_score': metrics['faithfulness_score'],
        'avg_relevancy': metrics['avg_relevancy'],
        'claims': metrics['claims'],
        'verifications': metrics['verifications'],
        'alternate_questions': metrics['alternate_questions'],
        'relevancy_scores': metrics['relevancy_scores'],
    }


def run_fixed_evaluation():
    summary = []
    for q in EVALUATION_QUERIES:
        try:
            hybrid = evaluate_retrieval_mode(q, mode='hybrid')
            semantic = evaluate_retrieval_mode(q, mode='semantic')
            summary.append({
                'query': q,
                'semantic_faithfulness': semantic['faithfulness_score'],
                'semantic_relevancy': semantic['avg_relevancy'],
                'hybrid_faithfulness': hybrid['faithfulness_score'],
                'hybrid_relevancy': hybrid['avg_relevancy'],
            })
        except Exception as e:
            summary.append({'query': q, 'error': str(e)})
    return summary

# --- Streamlit UI Build ---
st.set_page_config(page_title="Medical Q&A System", layout="centered")
st.title("🩺 Medical Q&A RAG System")
st.markdown("This system uses Hybrid Search (Dense + BM25) and Cross-Encoder Re-Ranking to answer medical queries based on textbook contexts.")

try:
    dense_model, sparse_model, reranker = load_models()
    index = init_pinecone()
except Exception as e:
    st.error(f"Error loading models or connecting to APIs. Ensure bm25_params.json exists and API keys are correct. Details: {e}")
    st.stop()

query = st.text_input("Ask a question based on your textbooks:", placeholder="e.g. Which muscle flexes the forearm?")

if st.button("Search") and query:
    if not OPENROUTER_API_KEY:
        st.warning("Please configure your OPENROUTER_API_KEY in Streamlit Secrets before running a query!")
        st.stop()
        
    with st.spinner("Searching database and generating answer..."):
        # 1. Query Encoding
        dense_vector = dense_model.encode(query).tolist()
        sparse_vector = sparse_model.encode_queries(query)

        # 2. Hybrid Retrieval
        # We retrieve the Top 40 broad matches first
        try:
            search_results = index.query(
                vector=dense_vector,
                sparse_vector=sparse_vector,
                top_k=40,
                include_metadata=True
            )
        except Exception as e:
            st.error(f"Pinecone Search Error: {e}")
            st.stop()

        if not search_results['matches']:
            st.warning("No relevant context found in the database.")
            st.stop()

        # Extract text chunks
        # DEFENSE: drop untrusted / tampered chunks BEFORE the re-ranker
        safe_matches = filter_matches(defense, search_results['matches'])
        if not safe_matches:
            st.warning("No trusted context found in the database.")
            st.stop()

        retrieved_chunks = [m['metadata']['text'] for m in safe_matches]
        retrieved_titles = [m['metadata']['title'] for m in safe_matches]

        # 3. Re-Ranking (Cross-Encoder)
        # We ask our re-ranker to score how well each chunk answers the specific query
        pairs = [[query, chunk] for chunk in retrieved_chunks]
        scores = reranker.predict(pairs)

        # Sort chunks by cross-encoder score in descending order
        scored_results = sorted(zip(scores, retrieved_chunks, retrieved_titles), key=lambda x: x[0], reverse=True)
        
        # Take the absolute Top 3 after re-ranking
        top_3_results = scored_results[:3]
        top_chunks = [chunk for _, chunk, _ in top_3_results]
        generated_answer = generate_answer(query, top_chunks)
        eval_metrics = evaluate_answer(query, generated_answer, top_chunks)

        st.success("Search, Re-Ranking & Answer Generation Complete!")
        
        st.subheader("Generated Answer")
        st.write(generated_answer)
        st.markdown(f"**Faithfulness Score:** {eval_metrics['faithfulness_score']}%")
        st.markdown(f"**Relevancy Score:** {eval_metrics['avg_relevancy']:.3f}")
        st.divider()

        st.subheader("Top Retrieved Contexts (After Re-Ranking)")
        for score, chunk, title in top_3_results:
            with st.expander(f"{title} (Re-Rank Score: {score:.2f})", expanded=True):
                st.write(defense.render(chunk))

        st.divider()
        st.subheader("Claim Verification")
        for claim, verification in zip(eval_metrics['claims'], eval_metrics['verifications']):
            label, justification = verification
            st.markdown(f"**Claim:** {claim}")
            st.markdown(f"- Verification: **{label}**")
            st.write(f"{justification}")

        st.divider()
        st.subheader("Alternate Questions and Relevancy")
        for question, score in zip(eval_metrics['alternate_questions'], eval_metrics['relevancy_scores']):
            st.markdown(f"- {question} — similarity: **{score:.3f}**")

        if st.checkbox("Show retrieval ablation comparison for this query"):
            with st.spinner("Computing ablation comparison..."):
                semantic_results = evaluate_retrieval_mode(query, mode='semantic')

            st.markdown("**Ablation Summary**")
            st.table([
                {
                    'Retrieval Mode': 'Semantic Only',
                    'Faithfulness': semantic_results['faithfulness_score'],
                    'Relevancy': semantic_results['avg_relevancy']
                },
                {
                    'Retrieval Mode': 'Hybrid + Re-ranking',
                    'Faithfulness': eval_metrics['faithfulness_score'],
                    'Relevancy': eval_metrics['avg_relevancy']
                }
            ])

            st.markdown("**Semantic Only top contexts**")
            for idx, chunk in enumerate(semantic_results['top_chunks'], start=1):
                st.write(f"{idx}. {chunk[:300]}{'...' if len(chunk) > 300 else ''}")

            st.markdown("**Hybrid + Re-ranking top contexts**")
            for idx, chunk in enumerate(top_chunks, start=1):
                st.write(f"{idx}. {chunk[:300]}{'...' if len(chunk) > 300 else ''}")

if st.button("Run automated evaluation on fixed test set"):
    with st.spinner("Running automated evaluation on a fixed set of medical queries..."):
        test_summary = run_fixed_evaluation()
    st.subheader("Fixed Test Set Evaluation")
    st.write("Automated evaluation across a set of predefined medical queries.")
    st.dataframe(test_summary)