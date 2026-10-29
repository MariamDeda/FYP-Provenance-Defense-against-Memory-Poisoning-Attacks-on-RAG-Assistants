import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import streamlit as st
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
from sentence_transformers import SentenceTransformer, CrossEncoder

st.set_page_config(page_title="Medical Q&A System", layout="centered")

# ----------------------------------------------------------------------------
# Config / secrets  (Streamlit secrets first, then environment variables)
# ----------------------------------------------------------------------------
INDEX_NAME = os.environ.get("PINECONE_INDEX", "medical-rag-hybrid")
BM25_PATH = os.environ.get("BM25_PATH", "bm25_params.json")
LLM_MODEL = "meta-llama/llama-3.1-8b-instruct"
LLM_TIMEOUT = 40          # seconds per request (the old code had NO timeout -> hung forever)
MAX_CLAIMS = 5            # cap sequential/parallel verification calls
ALPHA = 0.5               # hybrid weight: 1.0 = dense only, 0.0 = sparse only


def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:  # KeyError or StreamlitSecretNotFoundError (no secrets.toml locally)
        return os.environ.get(name)


PINECONE_API_KEY = get_secret("PINECONE_API_KEY")
OPENROUTER_API_KEY = get_secret("OPENROUTER_API_KEY")

if not PINECONE_API_KEY or not OPENROUTER_API_KEY:
    st.error(
        "Missing PINECONE_API_KEY and/or OPENROUTER_API_KEY. Add them to "
        "Streamlit secrets (.streamlit/secrets.toml) or set them as environment variables."
    )
    st.stop()


# ----------------------------------------------------------------------------
# Cached resources
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    dense = SentenceTransformer("all-MiniLM-L6-v2")
    sparse = BM25Encoder()
    sparse.load(BM25_PATH)  # load() fills the instance; don't rely on its return value
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return dense, sparse, reranker


@st.cache_resource
def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc.Index(INDEX_NAME)


try:
    dense_model, sparse_model, reranker = load_models()
    index = init_pinecone()
except Exception as e:
    st.error(f"Error loading models or connecting to Pinecone: {e}")
    st.stop()


# ----------------------------------------------------------------------------
# LLM helper  (raises instead of returning error text that gets treated as an answer)
# ----------------------------------------------------------------------------
class LLMError(RuntimeError):
    pass


def safe_text_generation(prompt: str, max_new_tokens: int = 256, retries: int = 2) -> str:
    last = None
    for attempt in range(retries + 1):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_new_tokens,
                    "temperature": 0.1,
                },
                timeout=LLM_TIMEOUT,
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
            last = f"OpenRouter HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (401, 402, 403):   # bad / revoked key or no credits: retrying is pointless
                break
        except requests.RequestException as e:
            last = f"OpenRouter request failed: {e}"
        time.sleep(1.5 * (attempt + 1))
    raise LLMError(last)


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
def _matches_to_rows(matches):
    rows = []
    for m in matches:
        md = m.get("metadata") or {}
        text = md.get("text")
        if text:  # skip vectors that have no text instead of crashing with KeyError
            rows.append({"id": m["id"], "text": text, "title": md.get("title", "unknown"), "score": m.get("score", 0.0)})
    return rows


def _query(vector, sparse=None, top_k=10, namespace=""):
    kwargs = dict(vector=vector, top_k=top_k, include_metadata=True)
    if sparse is not None:
        kwargs["sparse_vector"] = sparse
    if namespace:
        kwargs["namespace"] = namespace
    return index.query(**kwargs)


def retrieve(query, mode="hybrid", top_k=10, namespace=""):
    dense_vec = dense_model.encode(query).tolist()
    if mode == "semantic":
        res = _query(dense_vec, None, top_k, namespace)
    else:
        sp = sparse_model.encode_queries(query)
        # Pinecone hybrid = dot product, so weight dense/sparse explicitly
        dense_w = [v * ALPHA for v in dense_vec]
        sparse_w = {"indices": sp["indices"], "values": [v * (1 - ALPHA) for v in sp["values"]]}
        res = _query(dense_w, sparse_w, top_k, namespace)
    return _matches_to_rows(res["matches"])


def rerank(query, rows, keep=3):
    if not rows:
        return []
    scores = reranker.predict([[query, r["text"]] for r in rows])
    ranked = sorted(zip(scores, rows), key=lambda x: x[0], reverse=True)
    return [dict(r, rerank=float(s)) for s, r in ranked[:keep]]


def index_diagnostics():
    try:
        s = index.describe_index_stats()
        return {
            "index": INDEX_NAME,
            "total_vectors": s.get("total_vector_count"),
            "dimension": s.get("dimension"),
            "namespaces": {k: v.get("vector_count") for k, v in (s.get("namespaces") or {}).items()},
        }
    except Exception as e:
        return {"index": INDEX_NAME, "error": str(e)}


# ----------------------------------------------------------------------------
# Generation + evaluation
# ----------------------------------------------------------------------------
def compose_context(chunks):
    return "\n\n".join(f"Source {i+1}: {c}" for i, c in enumerate(chunks))


def cosine_similarity(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


def clean_lines(raw):
    return [l.strip(" -•0123456789.*") for l in raw.splitlines() if l.strip()]


def generate_answer(query, chunks):
    ctx = compose_context(chunks)
    p = (f"<s>[INST] You are a medical assistant. Use only the provided context to answer the question. "
         f"Do not add unrelated information.\n\nContext:\n{ctx}\n\nQuestion: {query} [/INST]")
    return safe_text_generation(p, 256)


def extract_claims(answer):
    p = (f"<s>[INST] Extract concise factual claims from the answer below. Return each claim as a short "
         f"sentence or bullet point.\n\nAnswer:\n{answer}\n\nClaims: [/INST]")
    raw = safe_text_generation(p, 180)
    claims = [l for l in clean_lines(raw) if len(l) > 10 and not l.lower().startswith(("here are", "claims"))]
    return (claims or [raw.strip()])[:MAX_CLAIMS]


LABEL_RE = re.compile(r"NOT ENOUGH INFO|NOT SUPPORTED|UNSUPPORTED|CONTRADICTED|SUPPORTED")


def verify_claim(claim, context):
    p = (f"<s>[INST] Verify whether the claim below is supported by the provided context. Answer with "
         f"SUPPORTED, CONTRADICTED, or NOT ENOUGH INFO, and include a one-sentence justification.\n\n"
         f"Context:\n{context}\n\nClaim:\n{claim}\n\nVerification: [/INST]")
    raw = safe_text_generation(p, 120)
    m = LABEL_RE.search(raw.upper())  # first label wins, so "NOT SUPPORTED" is no longer read as SUPPORTED
    tok = m.group(0) if m else "NOT ENOUGH INFO"
    label = "SUPPORTED" if tok == "SUPPORTED" else "CONTRADICTED" if tok == "CONTRADICTED" else "NOT ENOUGH INFO"
    return label, raw


def generate_alternate_questions(answer):
    p = (f"<s>[INST] Read the answer below and generate exactly three alternate questions that could have led "
         f"to this answer. Use a numbered or bulleted list.\n\nAnswer:\n{answer}\n\nQuestions: [/INST]")
    raw = safe_text_generation(p, 140)
    cands = clean_lines(raw)
    qs = [l for l in cands if l.endswith("?")]
    if len(qs) < 3:
        qs = [l for l in cands if len(l) > 10]
    return qs[:3]


def evaluate_answer(query, answer, chunks):
    ctx = compose_context(chunks)
    claims = extract_claims(answer)
    # claim verification and alt-question generation are independent -> run them concurrently
    with ThreadPoolExecutor(max_workers=4) as ex:
        alt_future = ex.submit(generate_alternate_questions, answer)
        verifications = list(ex.map(lambda c: verify_claim(c, ctx), claims))
        alt_questions = alt_future.result()
    supported = sum(1 for lab, _ in verifications if lab == "SUPPORTED")
    faith = round(100 * supported / max(len(claims), 1), 1)
    qv = dense_model.encode(query, convert_to_numpy=True)
    rel = [cosine_similarity(qv, dense_model.encode(a, convert_to_numpy=True)) for a in alt_questions]
    return {
        "claims": claims, "verifications": verifications, "faithfulness_score": faith,
        "alternate_questions": alt_questions, "relevancy_scores": rel,
        "avg_relevancy": round(sum(rel) / max(len(rel), 1), 3),
    }


def run_pipeline(query, mode="hybrid", namespace=""):
    rows = retrieve(query, mode, 10, namespace)
    if not rows:
        return {"empty": True}
    top = rerank(query, rows, 3) if mode == "hybrid" else rows[:3]
    chunks = [r["text"] for r in top]
    answer = generate_answer(query, chunks)
    return {"empty": False, "mode": mode, "top": top, "answer": answer,
            "metrics": evaluate_answer(query, answer, chunks)}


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
    "What steps are important for preventing a stroke?",
]


# ----------------------------------------------------------------------------
# UI.  Results live in st.session_state so checkboxes/buttons (which re-run the
# script) no longer wipe the page -- the old `if st.button(...)` block vanished
# on every interaction, which looked like "searching again and again".
# ----------------------------------------------------------------------------
st.title("🩺 Medical Q&A RAG System")
st.markdown("Hybrid search (dense + BM25) with cross-encoder re-ranking over textbook chunks.")

namespace = os.environ.get("PINECONE_NAMESPACE", "")  # default namespace

query = st.text_input("Ask a question based on your textbooks:", placeholder="e.g. Which muscle flexes the forearm?")

if st.button("Search") and query:
    st.session_state.pop("ablation", None)
    try:
        with st.spinner("Retrieving, re-ranking and generating..."):
            st.session_state["result"] = {"query": query, **run_pipeline(query, "hybrid", namespace)}
    except LLMError as e:
        st.session_state.pop("result", None)
        st.error(f"LLM call failed: {e}")
    except Exception as e:
        st.session_state.pop("result", None)
        st.error(f"Pipeline error: {type(e).__name__}: {e}")

res = st.session_state.get("result")
if res:
    if res["empty"]:
        st.warning("Pinecone returned no matches for this query.")
        st.json(index_diagnostics())
        st.caption("total_vectors = 0 means the index is empty (re-run build_index.py). If vectors exist only "
                   "under a named namespace, set the PINECONE_NAMESPACE environment variable. If the dimension "
                   "isn't 384, the index doesn't match all-MiniLM-L6-v2.")
    else:
        m = res["metrics"]
        st.success("Done.")
        st.subheader("Generated Answer")
        st.write(res["answer"])
        st.markdown(f"**Faithfulness Score:** {m['faithfulness_score']}%")
        st.markdown(f"**Relevancy Score:** {m['avg_relevancy']:.3f}")
        st.divider()

        st.subheader("Top Retrieved Contexts (After Re-Ranking)")
        for r in res["top"]:
            with st.expander(f"{r['title']} (Re-Rank Score: {r['rerank']:.2f})", expanded=True):
                st.write(r["text"])

        st.divider()
        st.subheader("Claim Verification")
        for claim, (label, why) in zip(m["claims"], m["verifications"]):
            st.markdown(f"**Claim:** {claim}")
            st.markdown(f"- Verification: **{label}**")
            st.write(why)

        st.divider()
        st.subheader("Alternate Questions and Relevancy")
        for q, s in zip(m["alternate_questions"], m["relevancy_scores"]):
            st.markdown(f"- {q} — similarity: **{s:.3f}**")

        st.divider()
        if st.button("Compare with semantic-only retrieval"):
            try:
                with st.spinner("Computing ablation..."):
                    st.session_state["ablation"] = run_pipeline(res["query"], "semantic", namespace)
            except Exception as e:
                st.error(f"Ablation failed: {e}")

        ab = st.session_state.get("ablation")
        if ab and not ab["empty"]:
            st.markdown("**Ablation Summary**")
            st.table([
                {"Retrieval Mode": "Semantic Only", "Faithfulness": ab["metrics"]["faithfulness_score"],
                 "Relevancy": ab["metrics"]["avg_relevancy"]},
                {"Retrieval Mode": "Hybrid + Re-ranking", "Faithfulness": m["faithfulness_score"],
                 "Relevancy": m["avg_relevancy"]},
            ])
            for label, rows in (("Semantic Only", ab["top"]), ("Hybrid + Re-ranking", res["top"])):
                st.markdown(f"**{label} top contexts**")
                for i, r in enumerate(rows, 1):
                    st.write(f"{i}. {r['text'][:300]}{'...' if len(r['text']) > 300 else ''}")

st.divider()
if st.button("Run automated evaluation on fixed test set"):
    summary, bar = [], st.progress(0.0, text="Starting...")
    for i, q in enumerate(EVALUATION_QUERIES, 1):
        bar.progress((i - 1) / len(EVALUATION_QUERIES), text=f"Query {i}/{len(EVALUATION_QUERIES)}: {q}")
        try:
            h = run_pipeline(q, "hybrid", namespace)
            s = run_pipeline(q, "semantic", namespace)
            if h["empty"] or s["empty"]:
                summary.append({"query": q, "error": "no matches returned by Pinecone"})
                continue
            summary.append({
                "query": q,
                "semantic_faithfulness": s["metrics"]["faithfulness_score"],
                "semantic_relevancy": s["metrics"]["avg_relevancy"],
                "hybrid_faithfulness": h["metrics"]["faithfulness_score"],
                "hybrid_relevancy": h["metrics"]["avg_relevancy"],
            })
        except Exception as e:
            summary.append({"query": q, "error": str(e)})
    bar.progress(1.0, text="Done")
    st.session_state["eval_summary"] = summary

if st.session_state.get("eval_summary"):
    st.subheader("Fixed Test Set Evaluation")
    st.dataframe(st.session_state["eval_summary"])
