"""
assistant.py - the MedicalRAG assistant of app.py as plain functions (no Streamlit), so the dashboard can run
exactly what the app on :8501 runs, with the defense level of your choice:

    search (dense + BM25) -> [defense: drop untrusted / tampered chunks] -> cross-encoder -> top 3 -> Llama answer
    + the app's evaluation: claim extraction + verification (faithfulness), alternate questions (relevancy),
      semantic-only ablation, and the fixed 10-question test set.

The prompts, model, temperature and scoring are copied from app.py unchanged.
"""
from __future__ import annotations

import json

import numpy as np
import requests

from defense_hook import filter_matches, retrieve

MODEL = "meta-llama/llama-3.1-8b-instruct"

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


def _g(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


def cosine_similarity(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(np.dot(a, b) / (na * nb))


def compose_context(chunks):
    return "\n\n".join(f"Source {i + 1}: {c}" for i, c in enumerate(chunks))


class Assistant:
    def __init__(self, index, dense, sparse, reranker, api_key, defense=None):
        self.index, self.dense, self.sparse, self.reranker = index, dense, sparse, reranker
        self.api_key, self.defense = api_key, defense

    # ---- LLM ----
    def llm(self, prompt, max_new_tokens=256):
        if not self.api_key:
            return "(no OPENROUTER_API_KEY set)"
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                              headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                              data=json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                               "max_tokens": max_new_tokens, "temperature": 0.1}), timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
            return f"OpenRouter Error {r.status_code}: {r.text[:200]}"
        except Exception as e:
            return f"Request Failed: {e}"

    def generate_answer(self, query, chunks):
        return self.llm(f"<s>[INST] You are a medical assistant. Use only the provided context to answer the question. "
                        f"Do not add unrelated information.\n\nContext:\n{compose_context(chunks)}\n\n"
                        f"Question: {query} [/INST]", 256)

    def extract_claims(self, answer):
        raw = self.llm(f"<s>[INST] Extract concise factual claims from the answer below. Return each claim as a short "
                       f"sentence or bullet point.\n\nAnswer:\n{answer}\n\nClaims: [/INST]", 180)
        claims = [ln for ln in (l.strip(" -•0123456789.") for l in raw.splitlines() if l.strip()) if len(ln) > 10]
        return claims or [raw.strip()]

    def verify_claim(self, claim, context):
        raw = self.llm(f"<s>[INST] Verify whether the claim below is supported by the provided context. Answer with "
                       f"SUPPORTED, CONTRADICTED, or NOT ENOUGH INFO, and include a one-sentence justification.\n\n"
                       f"Context:\n{context}\n\nClaim:\n{claim}\n\nVerification: [/INST]", 120)
        up = raw.upper()
        label = "SUPPORTED" if "SUPPORTED" in up else ("CONTRADICTED" if "CONTRADICTED" in up else "NOT ENOUGH INFO")
        return label, raw

    def alternate_questions(self, answer):
        raw = self.llm(f"<s>[INST] Read the answer below and generate exactly three alternate questions that could have "
                       f"led to this answer. Use a numbered or bulleted list.\n\nAnswer:\n{answer}\n\nQuestions: [/INST]", 140)
        cand = [l.strip(" -•0123456789.") for l in raw.splitlines() if l.strip()]
        qs = [c for c in cand if c.endswith("?")]
        if len(qs) < 3:
            qs = [c for c in cand if len(c) > 10]
        return qs[:3]

    def evaluate_answer(self, query, answer, chunks):
        ctx = compose_context(chunks)
        claims = self.extract_claims(answer)
        verifs = [self.verify_claim(c, ctx) for c in claims]
        supported = sum(1 for lab, _ in verifs if lab == "SUPPORTED")
        alts = self.alternate_questions(answer)
        qe = self.dense.encode(query, convert_to_numpy=True)
        rel = [cosine_similarity(qe, self.dense.encode(a, convert_to_numpy=True)) for a in alts]
        return dict(claims=claims, verifications=verifs, faithfulness_score=round(100 * supported / max(len(claims), 1), 1),
                    alternate_questions=alts, relevancy_scores=rel, avg_relevancy=round(sum(rel) / max(len(rel), 1), 3))

    # ---- retrieval ----
    def search(self, query):
        """Hybrid retrieval with the defense in the middle. Same code path as the dashboard's monitor."""
        return retrieve(self.index, self.dense, self.sparse, self.reranker, query, defense=self.defense, mode="hybrid")

    def semantic_chunks(self, query, top_k=10):
        d = self.defense
        on = d is not None and (d.use_trust or d.use_integrity)
        res = self.index.query(vector=self.dense.encode(query).tolist(), top_k=top_k * 4 if on else top_k,
                               include_metadata=True)
        matches = filter_matches(d, _g(res, "matches") or [])[:top_k] if on else (_g(res, "matches") or [])
        return [_g(m, "metadata")["text"] for m in matches]

    def ablation(self, query):
        """The app's 'semantic only' column: top-3 straight from the dense search, then the same evaluation."""
        chunks = self.semantic_chunks(query)[:3]
        ans = self.generate_answer(query, chunks)
        m = self.evaluate_answer(query, ans, chunks)
        return dict(mode="Semantic Only", top_chunks=chunks, answer=ans, **m)

    def fixed_evaluation(self, progress=None):
        rows = []
        for i, q in enumerate(EVALUATION_QUERIES):
            try:
                res = self.search(q)
                chunks = [c["text"] for c in res["top"]]
                ans = self.generate_answer(q, chunks)
                h = self.evaluate_answer(q, ans, chunks)
                s = self.ablation(q)
                rows.append({"query": q, "semantic_faithfulness": s["faithfulness_score"],
                             "semantic_relevancy": s["avg_relevancy"], "hybrid_faithfulness": h["faithfulness_score"],
                             "hybrid_relevancy": h["avg_relevancy"], "blocked": len(res["blocked"])})
            except Exception as e:
                rows.append({"query": q, "error": str(e)})
            if progress:
                progress((i + 1) / len(EVALUATION_QUERIES), q)
        return rows
