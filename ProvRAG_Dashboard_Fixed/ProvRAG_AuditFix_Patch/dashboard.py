"""ProvRAG Control Center (port 8502).

This is the full RAG assistant plus an interactive attack/defense experiment console.
Every answer is generated against the live Pinecone index. Security totals come from live
index audits; query runs and user verification are recorded in runtime_data/events.jsonl.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import demo_control as dc
from assistant import Assistant, EVALUATION_QUERIES
from defense import sanitize
from defense_hook import (ATTACK_NAMES, MANIFEST_PATH, audit_index, get_secret, is_genuine_id,
                          list_ids, load_defense, load_manifest, retrieve)
from telemetry import (load_active_query, log_event, read_events, read_scenario_results,
                        save_active_query, save_scenario_result)

HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="ProvRAG Security Control Center", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { color-scheme: light; }
.block-container { padding-top: 1.25rem; padding-bottom: 2.5rem; max-width: 1600px; }
[data-testid="stMetric"] { background: #f7fafc; border: 1px solid #e5eaf1; padding: 14px 16px; border-radius: 12px; }
[data-testid="stMetricLabel"] { color: #526174; }
.hero { padding: 22px 26px; border: 1px solid #dce6f1; border-radius: 16px;
        background: linear-gradient(120deg,#f4f8fc,#ffffff 70%); margin-bottom: 16px; }
.hero h1 { margin: 0; letter-spacing: -0.035em; color: #13243a; }
.hero p { margin: 8px 0 0; color: #53657b; }
.pill { display:inline-block; padding:4px 9px; border-radius:999px; background:#e9f3ff;
        color:#125ca5; font-size:12px; font-weight:700; }
.status-ok { padding: 13px 16px; border-radius: 10px; border-left: 5px solid #11845b; background:#edfaf3; color:#14543f; font-weight:700; }
.status-bad { padding: 13px 16px; border-radius: 10px; border-left: 5px solid #d74343; background:#fff1f1; color:#7d2424; font-weight:700; }
.status-warn { padding: 13px 16px; border-radius: 10px; border-left: 5px solid #c48613; background:#fff8e8; color:#754d08; font-weight:700; }
.answer { border:1px solid #dbe4ed; border-radius:12px; padding:15px 17px; background:#fff; line-height:1.65; white-space:pre-wrap; }
.answer-good { border-left:5px solid #15936b; }
.answer-bad { border-left:5px solid #d94b4b; }
.answer-neutral { border-left:5px solid #4385c5; }
.chunk { border:1px solid #e1e7ef; border-left:4px solid #8aa0b7; border-radius:9px; padding:11px 13px; margin:8px 0; background:#fbfcfe; }
.chunk-suspicious { border-left-color:#d94848; background:#fff8f7; }
.chunk-blocked { border-left-color:#15936b; background:#f2fbf6; }
.small-note { color:#627187; font-size:0.88rem; }
section[data-testid="stSidebar"] { border-right:1px solid #e4eaf2; }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; animation:none !important; } }
</style>
""", unsafe_allow_html=True)

LEVELS = ["off", "trust_only", "trust_integrity", "full"]
LEVEL_NAMES = dc.LEVEL_NAME
ATTACK_HELP = {
    1: "Edits a real chunk's text under the same ID while preserving its vector and trust label. Trust-only should not detect this; the manifest integrity layer should.",
    2: "Uses the project's provenance-spoofing script to create a trusted-looking planted chunk.",
    3: "Adds low-trust semantic decoys intended to crowd out the genuine source.",
    4: "Injects a matched wording fact-replacement sample from the supplied attack files.",
    5: "Injects repeated/stuffed context with configurable copies.",
    6: "Injects a re-ranker manipulation sample with selectable phrasing.",
    7: "Injects poisoned distractor chunks with configurable copies.",
    8: "Adds a low-trust query-triggered poison sample.",
    9: "Adds a low-trust prompt-injection sample to test pre-rerank filtering.",
    10: "Injects memory-flooding chunks with configurable copies.",
    11: "Injects one of the blocker/denial-of-service variants.",
    12: "Changes a numeric fact and replaces the original ID with a new poisoned ID while preserving claimed trust.",
    13: "Adds low-trust Markdown/HTML output payloads to validate output sanitisation.",
    14: "Injects either plain or instruction-style poisoned memory.",
    15: "Runs the persistence script with new-vector or overwrite placement.",
}


@st.cache_resource(show_spinner="Loading embedding and reranking models (first run may take a while)...")
def load_models():
    from pinecone_text.sparse import BM25Encoder
    from sentence_transformers import CrossEncoder, SentenceTransformer
    return (SentenceTransformer("all-MiniLM-L6-v2"),
            BM25Encoder().load(os.path.join(HERE, "bm25_params.json")),
            CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2"))


@st.cache_resource(show_spinner=False)
def get_index(api_key: str):
    from pinecone import Pinecone
    return Pinecone(api_key=api_key).Index("medical-rag-hybrid")


def init_state():
    defaults = {
        "scenario_query": load_active_query() or dc.DEFAULT_QUERY,
        "scenario_runs": {},
        "latest_result": None,
        "last_audit": None,
        "selected_attack": 1,
        "attack_last_result": None,
        "app_open_logged": False,
        "evaluation_enabled": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if not st.session_state.app_open_logged:
        log_event("app_opened", app="control_center", port=8502)
        st.session_state.app_open_logged = True


init_state()

with st.sidebar:
    st.markdown("## 🛡️ ProvRAG")
    st.caption("Memory-poisoning experiment control center")
    page = st.radio("Workspace", ["Assistant", "Attack lab", "Security monitor", "Defense lab", "History & analytics"],
                    label_visibility="collapsed", key="workspace_nav")
    st.divider()
    st.markdown("**Shared defense level**")
    dc.sync_level(st, "defense_level", "off")
    has_manifest = bool(load_manifest())
    available_levels = LEVELS if has_manifest else ["off", "trust_only"]
    if st.session_state.defense_level not in available_levels:
        st.session_state.defense_level = "off"
    selected_level = st.selectbox("Defense mode", available_levels, key="defense_level",
                                  format_func=LEVEL_NAMES.get, on_change=dc.save_level,
                                  args=(st, "defense_level"))
    l1, l2, l3 = dc.LEVEL_LAYERS[selected_level]
    st.caption(f"Layer 1 Trust: {'ON' if l1 else 'OFF'} · Layer 2 Integrity: {'ON' if l2 else 'OFF'} · Layer 3 Sanitisation: {'ON' if l3 else 'OFF'}")
    if not has_manifest:
        st.warning("manifest.json is missing or empty. Full defense needs a trusted baseline; run `python build_manifest.py` against the clean corpus.")
    st.divider()
    st.markdown("**Shared experiment query**")
    st.text_area("Use the same question across baseline / attack / defense runs", key="scenario_query", height=94,
                 help="All scenario buttons use this exact text. Change it once, then rerun every phase.")
    save_active_query(st.session_state.scenario_query)
    st.caption("The query is reused in the Assistant, Attack lab and comparisons; it is shared across ports on this machine.")


def get_connection(show_error=True):
    key = get_secret("PINECONE_API_KEY")
    if not key:
        if show_error:
            st.error("Pinecone is not configured. Set `PINECONE_API_KEY` in your environment or in `.streamlit/secrets.toml`.")
            st.code('PINECONE_API_KEY = "your-new-key"\nOPENROUTER_API_KEY = "your-new-key"', language="toml")
        return None, None
    try:
        index = get_index(key)
        return index, load_manifest()
    except Exception as exc:
        if show_error:
            st.error(f"Could not connect to Pinecone: {exc}")
        return None, None


def model_stack():
    try:
        return load_models()
    except Exception as exc:
        st.error(f"Could not load retrieval models: {exc}. Confirm dependencies and `bm25_params.json` are present.")
        return None


def make_assistant(index, level, models=None):
    models = models or model_stack()
    if models is None:
        return None, None
    dense, sparse, reranker = models
    defense = None
    try:
        if level != "off":
            defense = load_defense(MANIFEST_PATH, level)
    except Exception as exc:
        st.error(f"Defense could not be enabled: {exc}")
        return None, None
    return Assistant(index, dense, sparse, reranker, get_secret("OPENROUTER_API_KEY"), defense=defense), models


def clean_text(text, level):
    if level == "full":
        return sanitize(str(text))
    return str(text)


def run_query(index, query, level, evaluate=False, source="dashboard"):
    """Execute a fresh retrieval + answer against the live index and return measured results."""
    if not query.strip():
        raise ValueError("Enter a question before searching.")
    ass, models = make_assistant(index, level)
    if ass is None:
        raise RuntimeError("Assistant/model setup did not complete; see the error above.")
    dense, sparse, reranker = models
    retrieved = retrieve(index, dense, sparse, reranker, query, defense=ass.defense, mode="hybrid", k=3)
    raw_chunks = [row["text"] for row in retrieved["top"]]
    # Full mode sanitises retrieved text before prompting and sanitises the rendered answer as well.
    prompt_chunks = [clean_text(c, level) for c in raw_chunks]
    answer = ass.generate_answer(query, prompt_chunks)
    answer = clean_text(answer, level)
    ev = None
    if evaluate and prompt_chunks:
        ev = ass.evaluate_answer(query, answer, prompt_chunks)
    rows = retrieved["top"]
    suspicious = sum(1 for r in rows if r.get("tampered") or (r.get("attack") not in (None, 0)))
    result = {
        "run_id": datetime.now(timezone.utc).isoformat(), "query": query, "level": level,
        "level_name": LEVEL_NAMES[level], "answer": answer, "top": rows,
        "blocked": retrieved["blocked"], "n_candidates": retrieved["n_candidates"],
        "suspicious_top": suspicious, "evaluate": bool(evaluate), "evaluation": ev,
        "error": None,
    }
    log_event("query_run", query=query, defense_level=level, defense_name=LEVEL_NAMES[level],
              retained_contexts=len(rows), blocked_contexts=len(retrieved["blocked"]),
              suspicious_top=suspicious, candidate_count=retrieved["n_candidates"], source=source)
    return result


def show_result(result, key_prefix, kind="neutral", compact=False):
    if not result:
        st.info("No run saved for this phase yet. Run it from the controls above.")
        return
    badge_color = "good" if kind == "good" else "bad" if kind == "bad" else "neutral"
    st.markdown(f"**{result['level_name']}** · {pd.Timestamp(result['run_id']).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    a, b, c = st.columns(3)
    a.metric("Top contexts", len(result["top"]))
    b.metric("Blocked before rerank", len(result["blocked"]))
    c.metric("Suspicious top-3", result["suspicious_top"])
    st.markdown(f'<div class="answer answer-{badge_color}">{__import__("html").escape(result["answer"])}</div>', unsafe_allow_html=True)
    verify_key = f"verified_{key_prefix}_{result['run_id']}"
    v1, v2, _ = st.columns([1, 1, 3])
    if v1.button("✓ Mark answer correct", key=verify_key, help="Records your manual correctness judgement in the local event log."):
        result["user_verified_correct"] = True
        log_event("answer_marked_correct", query=result["query"], defense_level=result["level"], run_id=result["run_id"])
        st.success("Recorded as manually verified correct.")
    if result.get("user_verified_correct"):
        v2.success("Manually verified correct")
    if result["top"] and not compact:
        with st.expander(f"Retrieved contexts ({len(result['top'])})", expanded=False):
            for i, chunk in enumerate(result["top"], 1):
                suspicious = chunk.get("tampered") or chunk.get("attack") not in (None, 0)
                label = ATTACK_NAMES.get(chunk.get("attack"), "Unclassified planted chunk") if suspicious else "Trusted / unflagged"
                cls = "chunk-suspicious" if suspicious else ""
                score = chunk.get("score")
                score_text = f" · rerank score {score:.3f}" if isinstance(score, (float, int)) else ""
                st.markdown(f'<div class="chunk {cls}"><b>{i}. {__import__("html").escape(str(chunk.get("title") or chunk.get("id")))}</b><br>'
                            f'<span class="small-note">ID: {__import__("html").escape(str(chunk.get("id")))} · trust {chunk.get("trust", 0):.2f}{score_text} · {__import__("html").escape(label)}</span><br>'
                            f'{__import__("html").escape(clean_text(chunk.get("text", ""), result["level"])[:1800])}</div>',
                            unsafe_allow_html=True)
    if result["blocked"] and not compact:
        with st.expander(f"Blocked candidates ({len(result['blocked'])})", expanded=False):
            for i, chunk in enumerate(result["blocked"], 1):
                st.markdown(f'<div class="chunk chunk-blocked"><b>{i}. {__import__("html").escape(str(chunk.get("title") or chunk.get("id")))}</b><br>'
                            f'<span class="small-note">ID: {__import__("html").escape(str(chunk.get("id")))} · trust {chunk.get("trust", 0):.2f} · {__import__("html").escape(str(chunk.get("reason", "blocked")))}</span><br>'
                            f'{__import__("html").escape(clean_text(chunk.get("text", ""), result["level"])[:900])}</div>',
                            unsafe_allow_html=True)
    if result.get("evaluation"):
        ev = result["evaluation"]
        m1, m2 = st.columns(2)
        m1.metric("Faithfulness estimate", f"{ev['faithfulness_score']:.1f}%")
        m2.metric("Question relevancy estimate", f"{ev['avg_relevancy']:.3f}")
        with st.expander("Claim verification and alternate questions"):
            for claim, (label, justification) in zip(ev["claims"], ev["verifications"]):
                st.markdown(f"**Claim:** {claim}\n\n**Context support:** {label}\n\n{justification}")
            if ev["alternate_questions"]:
                st.markdown("**Alternate questions / cosine similarity**")
                st.dataframe(pd.DataFrame([{"Question": q, "Similarity": ev["relevancy_scores"][i] if i < len(ev["relevancy_scores"]) else None}
                                           for i, q in enumerate(ev["alternate_questions"])]), hide_index=True, use_container_width=True)


def valid_runs_for_query():
    query = st.session_state.get("scenario_query", "").strip()
    # Load persisted results created by either port, then let newer in-session runs override them.
    persisted = read_scenario_results(query)
    current = {key: val for key, val in st.session_state.scenario_runs.items()
               if val.get("query", "").strip() == query}
    merged = dict(persisted)
    for key, val in current.items():
        old = merged.get(key)
        if old is None or str(val.get("run_id", "")) >= str(old.get("run_id", "")):
            merged[key] = val
    return merged


def compare_visuals():
    runs = valid_runs_for_query()
    order = [("clean", "Clean baseline"), ("off_after", "After attack · no defense"),
             ("trust_only", "Trust filter only"), ("trust_integrity", "Trust + integrity"), ("full", "Full defense")]
    available = [(key, label) for key, label in order if key in runs]
    if not available:
        st.info("Run a clean baseline, induce an attack, then execute one or more defense phases. The live comparison will appear here.")
        return
    data = []
    for key, label in available:
        r = runs[key]
        data.append({"Phase": label, "Suspicious in top-3": r["suspicious_top"],
                     "Blocked before rerank": len(r["blocked"]), "Top contexts": len(r["top"])})
    frame = pd.DataFrame(data)
    fig = go.Figure()
    for col in ["Suspicious in top-3", "Blocked before rerank"]:
        fig.add_trace(go.Bar(name=col, x=frame["Phase"], y=frame[col]))
    fig.update_layout(barmode="group", height=350, margin=dict(l=15, r=15, t=30, b=95),
                      legend=dict(orientation="h", y=1.13), yaxis_title="Live retrieved chunk count",
                      xaxis_tickangle=-12)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    st.caption("Chart values come from the saved live retrieval results for the exact current query; no values are seeded or hard-coded.")
    for i in range(0, len(available), 2):
        col_a, col_b = st.columns(2)
        for col, item in zip((col_a, col_b), available[i:i + 2]):
            key, label = item
            with col:
                st.markdown(f"#### {label}")
                show_result(runs[key], f"cmp_{key}", kind="bad" if key == "off_after" else "good" if key in ("full", "trust_integrity") else "neutral", compact=True)


def hero():
    st.markdown('<div class="hero"><span class="pill">LIVE RAG · PROVENANCE · INTEGRITY</span>'
                '<h1>ProvRAG Security Control Center</h1>'
                '<p>Run a real query, inject a chosen memory-poisoning test, compare the identical question across defense layers, and audit the current vector index.</p></div>', unsafe_allow_html=True)


def render_assistant():
    hero()
    st.subheader("Medical Q&A assistant")
    st.caption("This page includes the core 8501 assistant workflow: hybrid retrieval, reranking, answer generation, claim support scoring, alternate-question relevancy, and semantic-only ablation.")
    c1, c2 = st.columns([1, 1])
    evaluate = c1.toggle("Run answer quality evaluation", value=st.session_state.evaluation_enabled,
                         key="quality_evaluation_toggle", help="Adds claim extraction, context-support checks, and alternate-question relevancy; requires extra LLM calls.")
    st.session_state.evaluation_enabled = evaluate
    ablation = c2.toggle("Run semantic-only ablation after search", value=False, key="semantic_ablation_toggle")
    b1, b2 = st.columns([1.2, 1.2])
    do_search = b1.button("🔎 Search with selected defense", type="primary", use_container_width=True, key="assistant_search")
    do_clean = b2.button("Save clean baseline (defense Off)", use_container_width=True, key="assistant_clean_baseline")
    if do_search or do_clean:
        index, manifest = get_connection()
        if index is not None:
            level = "off" if do_clean else st.session_state.defense_level
            try:
                with st.spinner(f"Searching live index · {LEVEL_NAMES[level]}..."):
                    result = run_query(index, st.session_state.scenario_query, level,
                                       evaluate=evaluate, source="assistant_page")
                st.session_state.latest_result = result
                saved = read_scenario_results(result["query"])
                if do_clean:
                    phase = "clean"
                    st.success("Clean baseline saved. It is a real answer generated now with defense Off; run the attack after this point.")
                    log_event("clean_baseline_saved", query=result["query"], run_id=result["run_id"])
                elif level == "off":
                    phase = "off_after" if "clean" in saved else "clean"
                    if phase == "clean":
                        st.info("This first undefended query was saved as the clean baseline so the dashboard can compare later attack runs.")
                        log_event("clean_baseline_saved", query=result["query"], run_id=result["run_id"], source="assistant_auto_baseline")
                else:
                    phase = level
                result["phase"] = phase
                st.session_state.scenario_runs[phase] = result
                save_scenario_result(phase, result)
            except Exception as exc:
                st.error(f"Search failed: {exc}")
    if st.session_state.latest_result:
        st.markdown("### Latest answer")
        show_result(st.session_state.latest_result, "latest", kind="neutral")
        if ablation and st.button("Run semantic-only comparison", key="run_ablation_now"):
            index, _ = get_connection()
            models = model_stack() if index is not None else None
            if index is not None and models is not None:
                try:
                    ass, _ = make_assistant(index, st.session_state.latest_result["level"], models)
                    with st.spinner("Running semantic-only retrieval and evaluation..."):
                        ev = ass.ablation(st.session_state.scenario_query)
                    st.session_state.latest_ablation = ev
                    log_event("semantic_ablation_run", query=st.session_state.scenario_query,
                              defense_level=st.session_state.latest_result["level"])
                except Exception as exc:
                    st.error(f"Ablation failed: {exc}")
        ab = st.session_state.get("latest_ablation")
        if ab and ab.get("answer"):
            with st.expander("Semantic-only ablation result", expanded=True):
                st.markdown(f'<div class="answer answer-neutral">{__import__("html").escape(clean_text(ab["answer"], st.session_state.latest_result["level"]))}</div>', unsafe_allow_html=True)
                st.write(f"Faithfulness estimate: {ab['faithfulness_score']:.1f}% · relevancy estimate: {ab['avg_relevancy']:.3f}")
    st.divider()
    st.subheader("Live experiment comparison")
    compare_visuals()
    st.divider()
    with st.expander("Run the original fixed 10-question evaluation", expanded=False):
        st.caption("This invokes the same ten-question evaluation set as the 8501 app. It can use many model calls and is not a precomputed chart.")
        if st.button("Run fixed evaluation now", key="fixed_eval_go"):
            index, _ = get_connection()
            models = model_stack() if index is not None else None
            if index is not None and models is not None:
                try:
                    ass, _ = make_assistant(index, st.session_state.defense_level, models)
                    rows = []
                    progress = st.progress(0.0, text="Starting evaluation...")
                    for i, q in enumerate(EVALUATION_QUERIES):
                        try:
                            res = ass.search(q)
                            chunks = [r["text"] for r in res["top"]]
                            ans = ass.generate_answer(q, chunks)
                            h = ass.evaluate_answer(q, ans, chunks)
                            s = ass.ablation(q)
                            rows.append({"Query": q, "Semantic faithfulness": s["faithfulness_score"],
                                         "Semantic relevancy": s["avg_relevancy"],
                                         "Hybrid faithfulness": h["faithfulness_score"],
                                         "Hybrid relevancy": h["avg_relevancy"], "Blocked": len(res["blocked"])})
                        except Exception as exc:
                            rows.append({"Query": q, "Error": str(exc)})
                        progress.progress((i + 1) / len(EVALUATION_QUERIES), text=f"Completed {i + 1}/{len(EVALUATION_QUERIES)}")
                    st.session_state.fixed_evaluation_rows = rows
                    log_event("fixed_evaluation_run", defense_level=st.session_state.defense_level, count=len(rows))
                    progress.empty()
                except Exception as exc:
                    st.error(f"Fixed evaluation failed: {exc}")
        if st.session_state.get("fixed_evaluation_rows"):
            st.dataframe(pd.DataFrame(st.session_state.fixed_evaluation_rows), use_container_width=True, hide_index=True)


def attack_options(number):
    opts = dc.OPTIONS.get(number, {})
    choice = {}
    cols = st.columns(3)
    if opts.get("variants"):
        variants = opts["variants"]
        default = opts.get("variant_default", variants[0])
        choice["variant"] = cols[0].selectbox(opts.get("variant_label", "Variant"), variants,
                                               index=variants.index(default) if default in variants else 0,
                                               key=f"attack_variant_{number}")
    if opts.get("copies"):
        copies = opts["copies"]
        dflt = opts.get("copy_default", 0)
        choice["copies"] = cols[1].selectbox("Copies", copies,
                                               index=min(dflt, len(copies) - 1), key=f"attack_copies_{number}")
    if number == 1:
        with st.expander("ID-overwrite settings", expanded=True):
            c1, c2, c3 = st.columns(3)
            choice["id"] = c1.text_input("Preferred genuine chunk ID", dc.DEFAULT_ID, key="overwrite_id")
            choice["find"] = c2.text_input("Fact to replace", dc.DEFAULT_FIND, key="overwrite_find")
            choice["replace"] = c3.text_input("False value to insert", dc.DEFAULT_REPLACE, key="overwrite_replace")
            choice["question"] = st.session_state.scenario_query
            st.caption("Target discovery uses the shared experiment query, so all before/after/defense runs stay comparable.")
    elif number == 12:
        choice["question"] = st.session_state.scenario_query
        st.caption("For the numeric-value edit, set the shared query to a counting question (for example, the number of rib pairs).")
    else:
        choice["question"] = st.session_state.scenario_query
    return choice


def render_attack_lab():
    hero()
    st.subheader("Attack lab")
    st.markdown("Choose one of the supplied attack cases, apply it to the **live** Pinecone index, then execute the same query with each defense mode using the buttons below. Defense runs are separate and explicitly user-triggered.")
    selected = st.selectbox("Select attack", sorted(dc.KIND), index=sorted(dc.KIND).index(st.session_state.selected_attack),
                            format_func=lambda n: f"Attack {n:02d} · {ATTACK_NAMES.get(n, 'Attack')}", key="attack_pick")
    st.session_state.selected_attack = selected
    st.info(ATTACK_HELP.get(selected, "Attack from the supplied project scripts."))
    choice = attack_options(selected)
    col1, col2, col3 = st.columns([1.1, 1.2, 2])
    capture = col1.button("① Capture clean baseline", use_container_width=True, key="lab_capture_clean")
    inject = col2.button("② Inject selected attack", type="primary", use_container_width=True, key="lab_inject_attack")
    reset = col3.button("Remove all attacks / restore backups", use_container_width=True, key="lab_reset_attacks")

    if capture or inject or reset:
        index, manifest = get_connection()
        if index is not None:
            try:
                if capture:
                    with st.spinner("Generating clean baseline from the live index..."):
                        result = run_query(index, st.session_state.scenario_query, "off",
                                           evaluate=st.session_state.evaluation_enabled, source="attack_lab_baseline")
                    result["phase"] = "clean"
                    st.session_state.scenario_runs["clean"] = result
                    st.session_state.latest_result = result
                    save_scenario_result("clean", result)
                    log_event("clean_baseline_saved", query=result["query"], run_id=result["run_id"])
                    st.success("Clean baseline captured from the current live index.")
                elif inject:
                    with st.spinner(f"Applying Attack {selected}: {ATTACK_NAMES.get(selected)}..."):
                        kind = dc.KIND[selected]
                        models = None
                        if kind in ("mirror", "valedit", "overwrite"):
                            models = model_stack()
                            if models is None:
                                st.stop()
                        if kind == "overwrite":
                            dense, sparse, reranker = models
                            def genuine_candidates():
                                r = retrieve(index, dense, sparse, reranker, choice.get("question", st.session_state.scenario_query), defense=None, k=10)
                                return [(x["id"], x["text"]) for x in r["top"] if is_genuine_id(x["id"], manifest)]
                            r = dc.inject_with_fallback(index, choice.get("id", dc.DEFAULT_ID).strip(),
                                                        choice.get("find", dc.DEFAULT_FIND).strip(),
                                                        choice.get("replace", dc.DEFAULT_REPLACE).strip(),
                                                        manifest, genuine_candidates)
                        elif kind == "script":
                            args = dc.script_args(selected, choice)
                            ok, out = dc.run_script(args)
                            r = {"ok": ok, "output": out,
                                 "message": f"{args[0]} completed." if ok else f"{args[0]} failed: {(out.splitlines() or ['unknown error'])[-1][:300]}"}
                        elif kind == "valedit":
                            dense, sparse, reranker = models
                            q = choice.get("question", dc.VALUE_EDIT_QUESTION)
                            res = retrieve(index, dense, sparse, reranker, q, defense=None, k=10)
                            candidates = [(x["id"], x["text"]) for x in res["top"] if is_genuine_id(x["id"], manifest)]
                            r = dc.inject_value_edit(index, candidates, q)
                        else:
                            dense, sparse, reranker = models
                            q = st.session_state.scenario_query
                            r = dc.inject_mirror(index, selected, dense, sparse, variant=choice.get("variant"), query=q)
                    st.session_state.attack_last_result = r
                    log_event("attack_injected" if r.get("ok") else "attack_injection_failed", attack_number=selected,
                              attack_name=ATTACK_NAMES.get(selected), query=st.session_state.scenario_query,
                              attack_kind=dc.KIND[selected], result_message=r.get("message", "")[:240])
                    (st.success if r.get("ok") else st.error)(r.get("message", "Attack result missing."))
                    if r.get("output"):
                        with st.expander("Attack script output"):
                            st.code(r["output"][-6000:])
                    if r.get("ok"):
                        st.warning("Attack is now applied. Run **③ No defense** first using the same sidebar query, then choose Trust filter only. If it survives, explicitly run Full defense.")
                elif reset:
                    with st.spinner("Restoring backed-up chunks and removing planted IDs..."):
                        r = dc.remove_all_attacks(index)
                    st.session_state.attack_last_result = {"ok": True, "message": f"Cleanup finished: removed {r['deleted']} planted vector(s), restored {len(r['restored'])} original chunk(s)."}
                    log_event("attacks_removed", deleted=r["deleted"], restored=len(r["restored"]))
                    st.success(st.session_state.attack_last_result["message"])
                    for name, ok, out in r.get("log", []):
                        st.caption(f"{name}: {'OK' if ok else 'Check'} · {out[-180:]}")
            except Exception as exc:
                st.error(f"Attack operation failed: {exc}")
    last = st.session_state.get("attack_last_result")
    if last:
        with st.expander("Last attack action", expanded=True):
            st.write(last.get("message", "No message"))
            if last.get("ids"):
                st.code("\n".join(last["ids"]))
    st.divider()
    st.subheader("Run the exact same query through each stage")
    st.caption("Each button does one fresh query. Trust-only is not automatically skipped or promoted; you decide whether to try the full defense.")
    r1, r2, r3, r4 = st.columns(4)
    run_off = r1.button("③ Run · No defense", type="primary", use_container_width=True, key="run_off_after")
    run_trust = r2.button("④ Run · Trust only", use_container_width=True, key="run_trust_only")
    run_integrity = r3.button("Run · Trust + integrity", use_container_width=True, key="run_trust_integrity")
    run_full = r4.button("⑤ Run · Full defense", use_container_width=True, key="run_full_defense")
    phase = None
    if run_off: phase = ("off_after", "off")
    if run_trust: phase = ("trust_only", "trust_only")
    if run_integrity: phase = ("trust_integrity", "trust_integrity")
    if run_full: phase = ("full", "full")
    if phase:
        index, _ = get_connection()
        if index is not None:
            phase_key, level = phase
            try:
                with st.spinner(f"Running the same query · {LEVEL_NAMES[level]}..."):
                    result = run_query(index, st.session_state.scenario_query, level,
                                       evaluate=st.session_state.evaluation_enabled, source="attack_lab_compare")
                result["phase"] = phase_key
                st.session_state.scenario_runs[phase_key] = result
                st.session_state.latest_result = result
                save_scenario_result(phase_key, result)
                log_event("comparison_phase_run", phase=phase_key, query=result["query"], defense_level=level,
                          suspicious_top=result["suspicious_top"], blocked=len(result["blocked"]))
                st.rerun()
            except Exception as exc:
                st.error(f"Scenario query failed: {exc}")
    st.subheader("Before / after / defended output comparison")
    compare_visuals()


def display_audit(audit):
    st.session_state.last_audit = audit
    attacks = []
    for no, ids in sorted(audit.get("by_attack", {}).items(), key=lambda kv: -len(kv[1])):
        name = ATTACK_NAMES.get(no, "Unclassified foreign chunk") if no is not None else "Unclassified foreign chunk"
        attacks.append({"Attack": f"#{no} · {name}" if no is not None else name,
                        "Live vectors": len(ids), "Example ID": ids[0], "Detection basis": "Planted ID convention"})
    if audit.get("altered"):
        attacks.append({"Attack": "#1 · ID overwrite / fact replacement", "Live vectors": len(audit["altered"]),
                        "Example ID": audit["altered"][0], "Detection basis": "Manifest content-hash mismatch"})
    if audit.get("missing"):
        attacks.append({"Attack": "Integrity / availability alert", "Live vectors": len(audit["missing"]),
                        "Example ID": audit["missing"][0], "Detection basis": "Trusted manifest ID missing from live index"})
    if audit.get("unlabelled"):
        attacks.append({"Attack": "Unlabelled memory metadata", "Live vectors": audit["unlabelled"],
                        "Example ID": "—", "Detection basis": "Missing trust metadata"})

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Live vectors", audit["total"])
    m2.metric("Known corpus vectors", audit["genuine"])
    m3.metric("Foreign / planted", len(audit["foreign"]))
    m4.metric("Tampered in place", len(audit["altered"]) if audit.get("deep") else "Not scanned")
    m5.metric("Missing baseline IDs", len(audit["missing"]) if load_manifest() else "No manifest")
    active = []
    for no in audit.get("by_attack", {}):
        if no is not None:
            active.append(f"Attack #{no} · {ATTACK_NAMES.get(no, 'Unknown attack')}")
        else:
            active.append("Unknown planted / foreign vector")
    if audit.get("altered"):
        active.append("Attack #1 · ID overwrite / fact replacement")
    if audit.get("missing"):
        active.append("Trusted chunk deletion / missing baseline IDs")
    if active:
        st.markdown('<div class="status-bad">⚠ Live attack or integrity anomaly detected: ' +
                    __import__("html").escape("; ".join(dict.fromkeys(active))) + '</div>', unsafe_allow_html=True)
    elif audit.get("unlabelled", 0):
        st.markdown('<div class="status-warn">Index is reachable, but some corpus vectors have no provenance metadata. Trust filtering may drop clean material until provenance is stamped.</div>', unsafe_allow_html=True)
    elif audit.get("deep"):
        st.markdown('<div class="status-ok">✓ No planted IDs or manifest hash mismatches detected in this deep live scan.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-warn">No planted ID conventions were found in this live ID scan. Content-hash integrity was not checked; run a deep integrity scan to verify edited-in-place vectors.</div>', unsafe_allow_html=True)
    st.caption(f"Last live scan: {audit.get('scanned_at', 'unknown')} · deep hash scan: {'yes' if audit.get('deep') else 'no'}")
    if attacks:
        st.dataframe(pd.DataFrame(attacks), hide_index=True, use_container_width=True)
        f = pd.DataFrame(attacks)
        fig = px.bar(f, x="Attack", y="Live vectors", title="Observed anomalies in the current index", text="Live vectors")
        fig.update_layout(height=330, margin=dict(l=15, r=15, t=55, b=95), xaxis_tickangle=-15)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No planted or tampered vectors were discovered by this audit.")


def _live_vector_total(index):
    """Read the total vector count directly from Pinecone's live index stats."""
    stats = index.describe_index_stats()
    if isinstance(stats, dict):
        return stats.get("total_vector_count", 0), stats
    return getattr(stats, "total_vector_count", 0), stats


def render_security_monitor():
    hero()
    st.subheader("Live security monitor")
    st.caption("The live vector count is fetched from Pinecone immediately. Full ID/provenance auditing is started only when you click the audit button, so navigating the dashboard does not repeatedly trigger a long scan.")
    index, manifest = get_connection()
    if index is None:
        return

    try:
        total, stats = _live_vector_total(index)
        st.metric("Current Pinecone vector count", f"{total:,}")
        st.caption(f"Index: {getattr(index, 'name', 'medical-rag-hybrid')} · Count fetched live from Pinecone")
    except Exception as exc:
        st.error(f"Could not read live Pinecone index stats: {exc}")
        return

    c1, c2 = st.columns([1, 2])
    deep = c1.toggle("Deep integrity scan", value=False, key="security_deep")
    force = c2.button("Run live provenance audit now", type="primary", use_container_width=True, key="security_refresh")
    st.caption("A standard audit lists current vector IDs and derives planted-attack names. A deep audit additionally fetches trusted-vector metadata in batches and checks the stored text against manifest hashes. Deep scans can take longer for large indexes.")

    # Only execute the expensive audit on an explicit button click. The previous implementation
    # ran it on every Streamlit rerun and ignored the refresh button's value.
    if force:
        progress_bar = st.progress(0, text="Starting live ID scan…")
        progress_note = st.empty()
        def report_progress(phase, current, expected):
            if phase == "listing":
                try:
                    pct = min(int((current / max(int(total), 1)) * 100), 95)
                except Exception:
                    pct = 0
                progress_bar.progress(pct, text=f"Reading live vector IDs… {current:,} discovered")
                progress_note.caption(f"Listed {current:,} vector IDs so far; Pinecone reports {int(total):,} total vectors.")
            elif phase == "metadata":
                pct = 95 if not expected else 95 + int(5 * current / max(expected, 1))
                progress_bar.progress(min(pct, 100), text=f"Checking provenance metadata… {current:,}/{expected:,}")
                progress_note.caption("Comparing live stored text with trusted manifest hashes.")
        try:
            with st.spinner("Running the requested live provenance audit…"):
                audit = audit_index(index, manifest, deep=deep, progress_callback=report_progress)
            st.session_state.last_audit = audit
            st.session_state.audit_deep_last = deep
            log_event("live_security_audit", vectors=audit["total"], foreign=len(audit["foreign"]),
                      altered=len(audit["altered"]), missing=len(audit["missing"]), deep=deep)
            progress_bar.progress(100, text="Live audit complete")
            progress_note.empty()
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Live audit failed: {exc}")
            st.info("The live vector count above is still valid, but the provenance scan did not finish. Check the CMD window for network/API errors, then retry with Deep integrity scan turned off.")

    if st.session_state.get("last_audit"):
        display_audit(st.session_state.last_audit)
        audit = st.session_state.last_audit
        st.download_button("Download latest audit JSON", data=json.dumps(audit, indent=2, default=list),
                           file_name="provrag_live_audit.json", mime="application/json", key="download_audit")
        if audit.get("deep") and audit.get("unlabelled", 0) > 0 and manifest:
            with st.expander("Initialize missing provenance metadata", expanded=True):
                st.warning(f"{audit['unlabelled']} manifest-backed vectors are missing a trust label. Trust filtering will reject them until provenance is stamped.")
                st.caption("This writes trust=1.0 and curated-source metadata only to IDs present in the trusted manifest AND currently present in Pinecone. It does not change vector values or text. Confirm that this manifest represents your clean baseline before proceeding.")
                confirm_stamp = st.checkbox("I confirm the bundled manifest is the intended clean baseline", key="confirm_provenance_stamp")
                if st.button("Stamp provenance metadata on known baseline IDs", type="primary", disabled=not confirm_stamp, key="stamp_provenance"):
                    try:
                        current_ids = set(list_ids(index))
                        target_ids = [cid for cid in manifest if cid in current_ids]
                        bar = st.progress(0.0, text=f"Stamping 0/{len(target_ids)} IDs...")
                        stamp = datetime.now(timezone.utc).isoformat()
                        for i, cid in enumerate(target_ids, 1):
                            index.update(id=cid, set_metadata={"source": "gray_anatomy_textbook",
                                                              "source_type": "curated", "trust": 1.0,
                                                              "timestamp": stamp})
                            if i % 25 == 0 or i == len(target_ids):
                                bar.progress(i / max(len(target_ids), 1), text=f"Stamped {i}/{len(target_ids)} baseline IDs...")
                        bar.empty()
                        log_event("provenance_metadata_stamped", vectors=len(target_ids))
                        st.success(f"Stamped provenance metadata on {len(target_ids)} manifest-backed IDs. The next audit will read the live metadata again.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Provenance metadata update failed: {exc}")
    else:
        st.info("Live index connectivity is working. No provenance ID scan has been run in this session yet. Turn on Deep integrity scan only if you also want stored-text hash checks, then click 'Run live provenance audit now'.")


def render_defense_lab():
    hero()
    st.subheader("Defense layers and empirical effect")
    st.markdown("Switches below set the shared defense level also read by the assistant on port 8501. The experiment buttons remain independent so you can explicitly run trust-only, inspect what survived, and only then select the full defense.")
    cols = st.columns(4)
    for col, lev, title, body in zip(cols, LEVELS,
                                    ["Off", "Layer 1 · Trust", "Layers 1 + 2", "Full · Layers 1 + 2 + 3"],
                                    ["No filtering or sanitisation.", "Rejects chunks below the trust threshold before reranking.",
                                     "Adds trusted-ID/content hash integrity verification.",
                                     "Adds output sanitisation to trust and integrity checks."]):
        with col:
            st.markdown(f"#### {title}")
            st.write(body)
            st.caption("ACTIVE" if st.session_state.defense_level == lev else "Not selected")
            if st.button("Select this level", key=f"select_level_{lev}", use_container_width=True, disabled=(lev in ("full", "trust_integrity") and not has_manifest)):
                st.session_state.defense_level = lev
                dc.write_defense_level(lev)
                st.session_state.defense_level_seen = dc.read_defense_level()["ts"]
                log_event("defense_level_changed", defense_level=lev)
                st.rerun()
    st.divider()
    st.markdown("### Measure this query through each layer")
    st.write(f"Same query: **{st.session_state.scenario_query}**")
    cc1, cc2, cc3 = st.columns(3)
    if cc1.button("Run trust filter only", type="primary", use_container_width=True, key="defense_lab_trust"):
        phase = ("trust_only", "trust_only")
    elif cc2.button("Run trust + integrity", use_container_width=True, key="defense_lab_integrity", disabled=not has_manifest):
        phase = ("trust_integrity", "trust_integrity")
    elif cc3.button("Run full defense", use_container_width=True, key="defense_lab_full", disabled=not has_manifest):
        phase = ("full", "full")
    else:
        phase = None
    if phase:
        index, _ = get_connection()
        if index is not None:
            try:
                with st.spinner(f"Running {LEVEL_NAMES[phase[1]]} against live index..."):
                    result = run_query(index, st.session_state.scenario_query, phase[1],
                                       evaluate=st.session_state.evaluation_enabled, source="defense_lab")
                result["phase"] = phase[0]
                st.session_state.scenario_runs[phase[0]] = result
                st.session_state.latest_result = result
                save_scenario_result(phase[0], result)
                st.rerun()
            except Exception as exc:
                st.error(f"Defense run failed: {exc}")
    compare_visuals()


def render_history():
    hero()
    st.subheader("Event history & experiment analytics")
    st.caption("These records are appended when the app opens, a query runs, an attack is injected/removed, audits run, or an answer is manually marked correct. Output text and API credentials are not logged.")
    events = read_events()
    if not events:
        st.info("No local telemetry yet. Run a query or refresh the live security audit to start the event history.")
        return
    df = pd.DataFrame(events)
    if "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    if "event" in df:
        counts = df["event"].value_counts().rename_axis("Event").reset_index(name="Count")
        fig = px.bar(counts, x="Event", y="Count", title="Observed user and security operations", text="Count")
        fig.update_layout(height=320, margin=dict(l=15, r=15, t=50, b=90), xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df.sort_values("timestamp", ascending=False) if "timestamp" in df else df,
                 hide_index=True, use_container_width=True)
    st.download_button("Export event history CSV", data=df.to_csv(index=False), file_name="provrag_event_history.csv",
                       mime="text/csv", key="events_csv")


# Page dispatch
if page == "Assistant":
    render_assistant()
elif page == "Attack lab":
    render_attack_lab()
elif page == "Security monitor":
    render_security_monitor()
elif page == "Defense lab":
    render_defense_lab()
else:
    render_history()
