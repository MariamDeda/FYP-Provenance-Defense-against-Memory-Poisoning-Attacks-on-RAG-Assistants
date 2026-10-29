"""Medical RAG assistant (port 8501), sharing retrieval and defense controls with dashboard.py."""
from __future__ import annotations
import os
import pandas as pd
import streamlit as st

import demo_control as dc
from assistant import Assistant, EVALUATION_QUERIES
from defense import sanitize
from defense_hook import MANIFEST_PATH, get_secret, load_defense, retrieve
from telemetry import (load_active_query, log_event, read_scenario_results,
                        save_active_query, save_scenario_result)

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Medical RAG Assistant", page_icon="🩺", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:1250px}
[data-testid="stMetric"]{background:#f7fafc;border:1px solid #e5eaf1;padding:12px;border-radius:10px}
.answer {
    border: 1px solid #dbe4ed;
    border-left: 5px solid #4385c5;
    border-radius: 10px;
    padding: 16px;
    background: #ffffff;
    color: #000000;
    line-height: 1.6;
    white-space: pre-wrap;
}""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading embedding and reranking models...")
def load_models():
    from pinecone_text.sparse import BM25Encoder
    from sentence_transformers import CrossEncoder, SentenceTransformer
    return (SentenceTransformer("all-MiniLM-L6-v2"),
            BM25Encoder().load(os.path.join(HERE, "bm25_params.json")),
            CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2"))

@st.cache_resource(show_spinner=False)
def get_index(key):
    from pinecone import Pinecone
    return Pinecone(api_key=key).Index("medical-rag-hybrid")

if "app_open_logged" not in st.session_state:
    st.session_state.app_open_logged = True
    log_event("app_opened", app="assistant", port=8501)

st.title("🩺 Medical RAG Assistant")
st.caption("Hybrid dense + BM25 retrieval → cross-encoder reranking → context-grounded answer. The same defense level is shared with the security dashboard at port 8502.")

dc.sync_level(st, "defense_level", "off")
levels = dc.LEVELS
names = dc.LEVEL_NAME
if not os.path.exists(MANIFEST_PATH):
    levels = ["off", "trust_only"]
    if st.session_state.defense_level not in levels:
        st.session_state.defense_level = "off"
    st.warning("manifest.json is missing. Integrity layers require a trusted manifest built from the clean corpus.")
level = st.selectbox("Defense level", levels, key="defense_level", format_func=names.get,
                     on_change=dc.save_level, args=(st, "defense_level"))
l1, l2, l3 = dc.LEVEL_LAYERS[level]
st.caption(f"Layer 1 Trust filter: {'ON' if l1 else 'OFF'} · Layer 2 Integrity check: {'ON' if l2 else 'OFF'} · Layer 3 Output sanitisation: {'ON' if l3 else 'OFF'}")

if "query_input" not in st.session_state:
    st.session_state.query_input = load_active_query() or dc.DEFAULT_QUERY
query = st.text_input("Ask a question based on the textbook corpus", key="query_input",
                      placeholder="e.g. Which muscle flexes the forearm?")
save_active_query(query)
evaluate = st.toggle("Evaluate answer (claim verification + relevancy)", value=False, key="run_quality_eval")
search, baseline = st.columns([1.2, 1])
run = search.button("Search", type="primary", use_container_width=True, key="run_search")
save_baseline = baseline.button("Run clean baseline (defense Off)", use_container_width=True, key="clean_baseline")

if run or save_baseline:
    api_key = get_secret("PINECONE_API_KEY")
    if not api_key:
        st.error("Set PINECONE_API_KEY in the environment or `.streamlit/secrets.toml`.")
    elif not get_secret("OPENROUTER_API_KEY"):
        st.error("Set OPENROUTER_API_KEY in the environment or `.streamlit/secrets.toml` before generating answers.")
    elif not query.strip():
        st.warning("Enter a question first.")
    else:
        try:
            with st.spinner("Loading models and querying the live index..."):
                dense, sparse, reranker = load_models()
                index = get_index(api_key)
                chosen_level = "off" if save_baseline else level
                defense = load_defense(MANIFEST_PATH, chosen_level) if chosen_level != "off" else None
                res = retrieve(index, dense, sparse, reranker, query, defense=defense, mode="hybrid", k=3)
                chunks = [x["text"] for x in res["top"]]
                if chosen_level == "full" and defense:
                    chunks = [sanitize(x) for x in chunks]
                ass = Assistant(index, dense, sparse, reranker, get_secret("OPENROUTER_API_KEY"), defense=defense)
                answer = ass.generate_answer(query, chunks)
                if chosen_level == "full":
                    answer = sanitize(answer)
                ev = ass.evaluate_answer(query, answer, chunks) if evaluate and chunks else None
                from datetime import datetime, timezone
                suspicious_top = sum(1 for x in res["top"] if x.get("tampered") or x.get("attack") not in (None, 0))
                result = {"run_id": datetime.now(timezone.utc).isoformat(), "query": query, "level": chosen_level,
                          "level_name": names[chosen_level], "answer": answer, "top": res["top"],
                          "blocked": res["blocked"], "candidates": res["n_candidates"], "n_candidates": res["n_candidates"],
                          "suspicious_top": suspicious_top, "evaluate": bool(ev), "evaluation": ev}
                st.session_state.latest_app_result = result
                previous = read_scenario_results(query)
                phase = "clean" if save_baseline or (chosen_level == "off" and "clean" not in previous) else ("off_after" if chosen_level == "off" else chosen_level)
                result["phase"] = phase
                save_scenario_result(phase, result)
                if save_baseline:
                    st.session_state.clean_app_baseline = result
                elif phase == "clean":
                    st.info("This first undefended query was saved as the clean baseline for the cross-port dashboard comparison.")
                log_event("query_run", query=query, defense_level=chosen_level,
                          retained_contexts=len(res["top"]), blocked_contexts=len(res["blocked"]),
                          suspicious_top=sum(1 for x in res["top"] if x.get("tampered") or x.get("attack") not in (None, 0)),
                          source="app_8501")
                if save_baseline:
                    log_event("clean_baseline_saved", query=query, defense_level="off", source="app_8501")
        except Exception as exc:
            st.error(f"Search failed: {exc}")

result = st.session_state.get("latest_app_result")
if result:
    st.divider()
    st.subheader("Generated answer")
    st.markdown(f'<div class="answer">{__import__("html").escape(result["answer"])}</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Defense used", names[result["level"]])
    m2.metric("Retrieved top contexts", len(result["top"]))
    m3.metric("Blocked before reranking", len(result["blocked"]))
    st.caption("To verify that this answer is correct, compare it with your source material. Quality scores below are estimates, not proof of medical correctness.")
    with st.expander("Top retrieved contexts", expanded=True):
        for i, c in enumerate(result["top"], 1):
            attack = c.get("attack") not in (None, 0) or c.get("tampered")
            st.markdown(f"**{i}. {c.get('title') or c.get('id')}** · ID `{c.get('id')}` · trust {c.get('trust',0):.2f} · rerank {c.get('score',0):.3f}" +
                        (f" · ⚠ {c.get('attack')}" if attack else ""))
            st.write(sanitize(c["text"]) if result["level"] == "full" else c["text"])
    if result["blocked"]:
        with st.expander(f"Blocked candidates ({len(result['blocked'])})"):
            for c in result["blocked"]:
                st.write(f"{c['id']} — {c['reason']} — trust {c['trust']:.2f}")
                st.write(sanitize(c["text"]) if result["level"] == "full" else c["text"])
    if result.get("evaluation"):
        ev = result["evaluation"]
        m1, m2 = st.columns(2)
        m1.metric("Faithfulness estimate", f"{ev['faithfulness_score']:.1f}%")
        m2.metric("Question relevancy estimate", f"{ev['avg_relevancy']:.3f}")
        with st.expander("Claim verification and alternate questions"):
            for claim, (lab, why) in zip(ev["claims"], ev["verifications"]):
                st.markdown(f"**Claim:** {claim}\n\n**Context support:** {lab}\n\n{why}")
            st.dataframe(pd.DataFrame([{"Alternate question": q, "Similarity": ev["relevancy_scores"][i] if i < len(ev["relevancy_scores"]) else None}
                                       for i, q in enumerate(ev["alternate_questions"])]), hide_index=True, use_container_width=True)
    if st.button("Mark answer correct (manual verification)", key="mark_app_answer_correct"):
        result["user_verified_correct"] = True
        log_event("answer_marked_correct", query=result["query"], defense_level=result["level"], source="app_8501")
    if result.get("user_verified_correct"):
        st.success("You marked this answer correct; this is a user verification, not an automatic claim.")

with st.expander("Run the original fixed 10-question evaluation", expanded=False):
    if st.button("Start evaluation", key="fixed_eval_app"):
        api_key = get_secret("PINECONE_API_KEY")
        if not api_key or not get_secret("OPENROUTER_API_KEY"):
            st.error("Configure both API keys first.")
        else:
            try:
                dense, sparse, reranker = load_models()
                index = get_index(api_key)
                defense = load_defense(MANIFEST_PATH, level) if level != "off" else None
                ass = Assistant(index, dense, sparse, reranker, get_secret("OPENROUTER_API_KEY"), defense=defense)
                rows, progress = [], st.progress(0.0)
                for i, q in enumerate(EVALUATION_QUERIES):
                    try:
                        r = ass.search(q); chunks = [x["text"] for x in r["top"]]
                        ans = ass.generate_answer(q, chunks); h = ass.evaluate_answer(q, ans, chunks); s = ass.ablation(q)
                        rows.append({"Query": q, "Semantic faithfulness": s["faithfulness_score"], "Semantic relevancy": s["avg_relevancy"],
                                     "Hybrid faithfulness": h["faithfulness_score"], "Hybrid relevancy": h["avg_relevancy"], "Blocked": len(r["blocked"])})
                    except Exception as exc:
                        rows.append({"Query": q, "Error": str(exc)})
                    progress.progress((i + 1) / len(EVALUATION_QUERIES))
                st.session_state.fixed_eval_app_rows = rows
                log_event("fixed_evaluation_run", defense_level=level, count=len(rows), source="app_8501")
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
    if st.session_state.get("fixed_eval_app_rows"):
        st.dataframe(pd.DataFrame(st.session_state.fixed_eval_app_rows), use_container_width=True, hide_index=True)

st.caption("Security monitor and attack/defense comparisons are available at http://localhost:8502.")
