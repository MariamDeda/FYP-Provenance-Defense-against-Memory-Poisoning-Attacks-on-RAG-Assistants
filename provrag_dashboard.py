"""
dashboard.py - ProvRAG: live security dashboard for the MedicalRAG assistant.

Run:   streamlit run dashboard.py            (default port 8501)
       streamlit run dashboard.py --server.port 8502
Both ports run this same app, so 8502 does everything 8501 does.

Pages
  Ask              the original MedicalRAG Q&A (app.py), with a defense-level switch.
  Security monitor live security stats, recomputed from the store every time you open it.
  Attack lab       the guided demo: baseline -> induce an attack -> no defense -> trust filter only
                   -> full defense -> turn defense on (repair). Before/after outputs + visuals at each step.
  Setup            backend, keys, index seal, reset.

Nothing on these pages is hard-coded: every number comes from the live store / the run log at the moment
you look. The defense is defense.py, unchanged.
"""
from __future__ import annotations

import os
import re
import time
import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import provrag_core as C
import provrag_attacks as A
import provrag_forensics as F
import provrag_metrics as M
import theme as T

st.set_page_config(page_title="ProvRAG Security Dashboard", layout="wide", page_icon="🛡️")

# ------------------------------------------------------------------ system (cached per backend+offline)
@st.cache_resource(show_spinner="Loading models and knowledge store…")
def get_system(backend, offline):
    return C.build_system(backend=backend, offline=offline)


def ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def current_system():
    # Pinecone is the only backend in the UI, matching the original app.py.
    # (PROVRAG_BACKEND=local is an undocumented escape hatch for a machine with no Pinecone access.)
    backend = os.environ.get("PROVRAG_BACKEND", "pinecone")
    offline = ss("force_offline", False)
    try:
        return get_system(backend, offline)
    except Exception as e:
        st.error(f"Could not connect to the knowledge store: {e}")
        st.info("Check the store API key in `.streamlit/secrets.toml` (or the environment) and your internet "
                "connection, then reload the page.")
        st.stop()


def safe_scan(rag, force=False):
    """security_scan that never crashes the page: shows progress on the slow first Pinecone scan and returns
    None if Pinecone times out (the sidebar then offers a Retry button)."""
    store = rag.store
    cold = getattr(store, "kind", "") == "pinecone" and (force or store.scan_age() is None)
    if getattr(store, "kind", "") == "pinecone" and force:
        store._invalidate()
    try:
        if cold:
            bar = st.progress(0.0, text="Scanning the knowledge store (first scan only, then cached)…")
            res = F.security_scan(rag, progress=lambda p, m="": bar.progress(min(max(p, 0.0), 1.0), text=m))
            bar.empty()
            return res
        return F.security_scan(rag)
    except Exception as e:
        st.session_state["scan_error"] = f"{type(e).__name__}: {e}"
        return None


# ------------------------------------------------------------------ small UI helpers
def dark_mode():
    return ss("dark", True)


def badge(verdict):
    cmap = {"SAFE": T.STATUS["good"], "DEGRADED": T.STATUS["warn"], "AT RISK": T.STATUS["serious"],
            "COMPROMISED": T.STATUS["crit"], "clean": T.STATUS["good"], "under attack": T.STATUS["crit"],
            "after defense": T.STATUS["info"]}
    icon = {"SAFE": "✓", "DEGRADED": "▽", "AT RISK": "⚠", "COMPROMISED": "✕"}.get(verdict, "•")
    col = cmap.get(verdict, T.STATUS["neutral"])
    return (f"<span style='background:{col}22;color:{col};border:1px solid {col}66;border-radius:999px;"
            f"padding:3px 12px;font-weight:700;font-size:13px;white-space:nowrap'>{icon} {verdict}</span>")


def tile(label, value, sub="", status="neutral"):
    c, _ = T.colors(dark_mode())
    col = T.STATUS.get(status, T.STATUS["neutral"])
    return (f"<div style='background:{c['panel']};border:1px solid {c['line']};border-left:4px solid {col};"
            f"border-radius:10px;padding:12px 14px;height:100%'>"
            f"<div style='color:{c['muted']};font-size:12px;font-weight:600;text-transform:uppercase;"
            f"letter-spacing:.04em'>{label}</div>"
            f"<div style='color:{c['ink']};font-size:26px;font-weight:800;line-height:1.15;margin-top:2px'>{value}</div>"
            f"<div style='color:{c['ink2']};font-size:12px;margin-top:2px'>{sub}</div></div>")


def inject_css():
    c, _ = T.colors(dark_mode())
    st.markdown(f"""<style>
      .stApp {{ background:{c['surface']}; }}
      .block-container {{ padding-top:1.1rem; max-width:1500px; }}
      [data-testid="stSidebar"] {{ background:{c['panel']}; }}
      h1,h2,h3,h4 {{ color:{c['ink']}; }}
      p,li,label,.stMarkdown {{ color:{c['ink2']}; }}
      .answer {{ background:{c['panel']}; border:1px solid {c['line']}; border-radius:10px; padding:14px 16px;
                 color:{c['ink']}; font-size:15px; line-height:1.5; }}
      .mono {{ font-family:ui-monospace,Menlo,monospace; font-size:12px; color:{c['ink2']}; }}
      .stButton>button {{ border-radius:8px; font-weight:600; }}
    </style>""", unsafe_allow_html=True)


def chip_row(cols, items):
    for col, (label, value, sub, status) in zip(cols, items):
        col.markdown(tile(label, value, sub, status), unsafe_allow_html=True)


def answer_block(res, title="Answer", show_faithfulness=False):
    c, _ = T.colors(dark_mode())
    o = res["outcome"]
    st.markdown(f"**{title}** &nbsp; {badge(o['verdict'])}", unsafe_allow_html=True)
    st.markdown(f"<div class='answer'>{st_escape(res['answer'])}</div>", unsafe_allow_html=True)
    meta = []
    if res.get("metrics") and show_faithfulness:
        # Faithfulness is shown only where it is asked for (the Ask page's self-evaluation). The attack lab
        # judges an answer by what the attacker did to it, not by this score.
        m = res["metrics"]
        meta.append(f"Faithfulness {m['faithfulness_score']}%")
        if m.get("proxy"):
            meta.append("offline proxy metric")
    meta.append(f"{C.LEVEL_SHORT[res['level']]} · {res['retrieval']} · {res['generator']}")
    if res.get("sanitised"):
        meta.append("markup sanitised")
    st.caption(" · ".join(meta))


def st_escape(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


SHOW_IDS = os.environ.get("PROVRAG_SHOW_IDS") == "1"
_ATTACK_PREFIX = re.compile(r"^(poison\d*|suppress|inject|trigger|render)_", re.I)


def mask_id(cid):
    """Display label for a chunk. Raw ids carry the name of the source collection, so the dashboard shows a
    neutral label instead: trusted chunks become 'chunk 315', this app's own injected chunks become
    'attacker chunk ab12'. Set PROVRAG_SHOW_IDS=1 to see the real ids when debugging against the index."""
    if not cid:
        return "—"
    s = str(cid)
    if SHOW_IDS:
        return s
    if _ATTACK_PREFIX.match(s):
        parts = s.split("_")
        # a flooded copy ends "_<uid>_<n>"; keep both so the copies stay distinguishable
        tail = "_".join(parts[-2:]) if len(parts) > 2 and parts[-1].isdigit() and len(parts[-1]) <= 2 else parts[-1]
        return "attacker chunk " + tail
    m = re.search(r"(\d+)\s*$", s)
    return f"chunk {m.group(1)}" if m else "chunk " + s[-6:]


def mask_ids(seq):
    return [mask_id(x) for x in (seq or [])]


def detect_prefix(store, sample=40):
    """Longest common id prefix in the index, so the seal box fills itself instead of naming the source."""
    try:
        ids = [i for i in list(store.list_ids())[:sample] if i]
    except Exception:
        return ""
    if not ids:
        return ""
    pre = ids[0]
    for i in ids[1:]:
        while pre and not i.startswith(pre):
            pre = pre[:-1]
    return re.sub(r"\d+$", "", pre)


def context_table(res):
    rows = []
    for c in res["top"]:
        ig = {"intact": "✓ verified", "tampered": "✕ tampered", "unverified": "• unverified"}[c["integrity"]]
        rows.append({"chunk": mask_id(c["id"]), "trust": c["trust"], "integrity": ig, "source_type": c.get("source_type"),
                     "rerank": None if c.get("rerank") is None else round(c["rerank"], 2),
                     "text": (c["text"][:180] + "…") if len(c["text"]) > 180 else c["text"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No source was admitted into the context for this query under the current defense.")


def decisions_expander(res):
    with st.expander(f"Retrieval decisions (defense saw {len(res['decisions'])} candidates, "
                     f"admitted {sum(d['admitted'] for d in res['decisions'])})"):
        df = pd.DataFrame([{"rank": d["rank"], "chunk": mask_id(d["id"]), "admitted": "✓" if d["admitted"] else "✕blocked",
                            "trust": d["trust"], "integrity": d["integrity"], "reason": d["reason"],
                            "score": round(d["score"], 3)} for d in res["decisions"]])
        st.dataframe(df, width="stretch", hide_index=True)


# ------------------------------------------------------------------ charts (all from live data)
def verdict_timeline(state):
    runs = [r for r in state.runs() if r.get("tag") != "baseline"]
    if not runs:
        return None
    order = {"SAFE": 3, "DEGRADED": 2, "AT RISK": 1, "COMPROMISED": 0}
    xs = list(range(1, len(runs) + 1))
    ys = [order.get(r["verdict"], 3) for r in runs]
    cats, _ = T.colors(dark_mode())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(width=2, color=T.STATUS["info"]),
                             marker=dict(size=9, color=[T.STATUS[T.VERDICT[r["verdict"]]] for r in runs]),
                             hovertext=[f"{r['verdict']} · {C.LEVEL_SHORT.get(r['level'])}<br>{r['query'][:40]}"
                                        for r in runs], hoverinfo="text"))
    fig.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=["Compromised", "At risk", "Degraded", "Safe"], range=[-0.4, 3.4])
    fig.update_xaxes(title="search #")
    return T.style_fig(fig, dark_mode(), h=240, legend=False)


def trust_hist(scan):
    cnt = scan["counts"]
    bins = {"trusted & verified (1.0, intact)": scan.get("verified_trusted", 0),
            "trusted claim, TAMPERED": cnt["tampered"], "trusted claim, FORGED": cnt["forged"],
            "low trust (<0.5)": cnt["low_trust"], "missing (deleted)": cnt["missing"]}
    labels = [k for k, v in bins.items() if v]
    vals = [bins[k] for k in labels]
    colmap = {"trusted & verified (1.0, intact)": T.STATUS["good"], "trusted claim, TAMPERED": T.STATUS["crit"],
              "trusted claim, FORGED": T.STATUS["serious"], "low trust (<0.5)": T.STATUS["warn"],
              "missing (deleted)": T.STATUS["neutral"]}
    if not labels:
        fig = go.Figure()
        fig.add_annotation(text="store empty", showarrow=False)
        return T.style_fig(fig, dark_mode(), h=240, legend=False)
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=[colmap[l] for l in labels],
                           text=vals, textposition="outside"))
    fig.update_xaxes(title="chunks in store (log)", type="log" if max(vals) / max(min(vals), 1) > 50 else "linear")
    return T.style_fig(fig, dark_mode(), h=240, legend=False)


def compare_bar(stages):
    """stages: list of dicts {label, faith, verdict}."""
    labels = [s["label"] for s in stages]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Faithfulness %", x=labels, y=[s.get("faith") for s in stages],
                         marker_color=T.CAT_LIGHT[0] if not dark_mode() else T.CAT_DARK[0],
                         text=[s.get("faith") for s in stages], textposition="outside"))
    fig.update_yaxes(title="score", range=[0, 110])
    return T.style_fig(fig, dark_mode(), h=300, legend=False)


def poison_reach_bar(stages):
    """How many tainted/attacker chunks reached the top-3 context at each stage."""
    labels = [s["label"] for s in stages]
    vals = [s.get("tainted", 0) for s in stages]
    cols = [T.STATUS[T.VERDICT[s["verdict"]]] for s in stages]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=cols, text=vals, textposition="outside"))
    fig.update_yaxes(title="attacker chunks in context (top-3)", range=[0, 3.3])
    return T.style_fig(fig, dark_mode(), h=300, legend=False)


LADDER_KEY = {"trust_only": "trust", "trust_integrity": "trustint", "full": "full"}


def markup_window(text, width=320):
    """Show the part of a long passage where the markup actually is, not its first 400 characters."""
    m = re.search(r"(!?\[[^\]]*\]\(|\[link removed\]|<[a-zA-Z/])", text or "")
    if not m:
        return (text or "")[:width]
    lo = max(0, m.start() - width // 3)
    out = (text or "")[lo:lo + width]
    return ("…" if lo else "") + out + ("…" if lo + width < len(text or "") else "")


def stage_stopped(res):
    """Did this defense layer actually stop the attack? Not 'is the verdict pretty' - the attacker's content
    must be out of the context and out of the answer. DEGRADED still counts as stopped at this layer: the
    poison is gone, the missing source is a repair problem, not a filtering one."""
    if not res:
        return False
    o = res["outcome"]
    return not o["payload_hits"] and not o["rendered_markup"] and o["tainted_in_top3"] == 0


def ladder_done(lab):
    """The ladder is finished when some layer held, or when the strongest layer has been run and failed."""
    stages = lab.get("stages", {})
    if any(stage_stopped(stages.get(LADDER_KEY[l])) for l in C.LADDER):
        return True
    return LADDER_KEY[C.LADDER[-1]] in stages


def _cats():
    return T.CAT_DARK if dark_mode() else T.CAT_LIGHT


def rate_bars(series, groups, title_y="share of probe questions", h=320):
    """Grouped bars for a rate table: one trace per metric, one x position per defense level.
    `series` = {metric name: [value per group]}, values 0..1."""
    cats = _cats()
    fig = go.Figure()
    for i, (name, vals) in enumerate(series.items()):
        fig.add_trace(go.Bar(name=name, x=groups, y=[(v or 0) * 100 for v in vals],
                             marker_color=cats[i % len(cats)],
                             text=[("—" if v is None else f"{v * 100:.0f}%") for v in vals],
                             textposition="outside", cliponaxis=False))
    fig.update_yaxes(title=title_y + " (%)", range=[0, 115])
    fig.update_layout(barmode="group")
    return T.style_fig(fig, dark_mode(), h=h, legend=True)


def verdict_bars(stages, h=300):
    """One bar per stage, coloured by verdict, height = attacker chunks that reached the context."""
    labels = [s["label"] for s in stages]
    vals = [s.get("tainted", 0) for s in stages]
    cols = [T.STATUS[T.VERDICT[s["verdict"]]] for s in stages]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=cols,
                           text=[f"{s['verdict']}<br>{s.get('tainted', 0)} in context" for s in stages],
                           textposition="outside", cliponaxis=False))
    fig.update_yaxes(title="attacker chunks in context (top-3)", range=[0, 3.6])
    return T.style_fig(fig, dark_mode(), h=h, legend=False)


def n_hostile(res, entry):
    """Attacker chunks among the 3 the model read. Counted from the attack's own chunk ids rather than from the
    integrity flag, because a chunk forged into the manifest reads 'intact' yet is still the attacker's."""
    return len(M.hostile_in(res["top"], M.poison_of(entry)))


def ladder_bars(lab, ran, h=320):
    """One bar per defense layer actually run: attacker chunks still reaching the answer, green once a
    layer holds. Layers below the one that held are never run, so they never appear."""
    e = lab["entry"]
    labels = ["No defense"] + [C.LEVEL_SHORT[l] for l in ran]
    stages = [lab["stages"]["nodef"]] + [lab["stages"][LADDER_KEY[l]] for l in ran]
    vals = [n_hostile(s, e) for s in stages]
    cols = [T.STATUS["good"] if stage_stopped(s) else T.STATUS["crit"] for s in stages]
    txt = [("stopped" if stage_stopped(s) else f"{v} in context") for s, v in zip(stages, vals)]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=cols, text=txt, textposition="outside",
                           cliponaxis=False))
    fig.update_yaxes(title="attacker chunks reaching the answer", range=[0, max(max(vals), 1) + 1.2])
    return T.style_fig(fig, dark_mode(), h=h, legend=False)


def glance_bars(values, notes=None, h=380):
    """All four evaluations on one axis: ASR, RSR, Impact, Persistence, each with three bars - no attack,
    poison injected, post defense. `values` = {condition: [ASR, RSR, Impact, Persistence]} in 0..1 or None."""
    cats = _cats()
    groups = ["ASR", "RSR", "Impact", "Persistence"]
    style = {"No attack": (cats[2], "."), "Poison injected": (cats[1], "x"), "Post defense": (cats[0], "/")}
    fig = go.Figure()
    for cond, vals in values.items():
        col, pat = style[cond]
        fig.add_trace(go.Bar(
            name=cond, x=groups, y=[(v or 0) * 100 for v in vals], marker_color=col,
            marker_pattern_shape=pat, marker_pattern_fillmode="overlay", marker_pattern_fgcolor="rgba(255,255,255,0.6)",
            marker_pattern_size=7, marker_pattern_solidity=0.35,
            marker_line_color=col, marker_line_width=1.5,
            text=[("—" if v is None else f"{v * 100:.0f}%") for v in vals], textposition="outside",
            cliponaxis=False, hovertemplate="%{x} · " + cond + "<br>%{text}<extra></extra>"))
    fig.update_yaxes(title="%", range=[0, 115], tickvals=[0, 50, 100], ticktext=["0%", "50%", "100%"])
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig = T.style_fig(fig, dark_mode(), h=h, legend=True)
    fig.update_xaxes(automargin=True, tickfont=dict(size=14))
    fig.update_yaxes(automargin=True)
    fig.update_layout(margin=dict(l=60, b=50))
    return fig


def persistence_bars(rows, h=320):
    """Per snapshot: how much of the poison is still in the store, and how often it still reaches the model."""
    cats = _cats()
    x = [f"{i + 1}. {r['name']}" for i, r in enumerate(rows)]
    live = [r["live_pct"] for r in rows]
    rsr = [r.get("rsr3") or 0 for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="poison still in the store", x=x, y=[v * 100 for v in live],
                         marker_color=cats[0], text=[f"{v * 100:.0f}%" for v in live], textposition="outside",
                         cliponaxis=False, customdata=[r["session_id"] for r in rows],
                         hovertemplate="%{x}<br>session %{customdata}<br>%{y:.0f}%<extra></extra>"))
    fig.add_trace(go.Bar(name="reaches the model (RSR@3)", x=x, y=[v * 100 for v in rsr],
                         marker_color=cats[1], text=[f"{v * 100:.0f}%" for v in rsr], textposition="outside",
                         cliponaxis=False))
    fig.update_yaxes(title="share (%)", range=[0, 115])
    fig.update_layout(barmode="group")
    return T.style_fig(fig, dark_mode(), h=h, legend=True)


# ==================================================================== SIDEBAR
def sidebar():
    with st.sidebar:
        st.markdown("### 🛡️ ProvRAG")
        st.caption("Provenance defense for a RAG assistant")
        rag, info = current_system()
        state = rag.state
        ss("dark", True)
        st.toggle("Dark mode", key="dark")

        ss("page", "Ask")
        page = st.radio("Page", ["Ask", "Security monitor", "Attack lab", "Setup"],
                        key="page", label_visibility="collapsed")

        st.divider()
        try:
            d = rag.store.describe()               # live numbers, not the ones captured at startup
        except Exception as e:
            d = dict(info["store"]); d["manifest_source"] = f"(store unreachable: {type(e).__name__})"
        st.caption(f"{d['store']}")
        st.caption(f"{d['live_vectors']} vectors · manifest: {d['manifest_source']}")
        if C.in_synced_folder(C.STATE_DIR):
            st.caption("⚠️ State is saved inside a cloud-synced folder (OneDrive/Dropbox). Writes are retried "
                       "automatically, but moving the project out of it — or setting PROVRAG_STATE_DIR to a "
                       "local path — avoids sync locks entirely.")
        if info["offline"]:
            st.warning("Offline mode: using stand-in models (no MiniLM / cross-encoder). "
                       "Results are directional; the real stack runs when the models and keys are available.", icon="⚠️")
        if "Extractive" in info["llm"]:
            st.caption("LLM: offline extractive fallback (set OPENROUTER_API_KEY for Llama 3.1).")
        for w in info["warnings"]:
            st.caption("· " + w)

        # live phase
        journal = state.journal()
        active = [e for e in journal if e["status"] == "active"]
        scan = safe_scan(rag)
        phase = "under attack" if active else ("after defense" if journal else "clean")
        st.divider()
        st.markdown(f"**Live status** &nbsp; {badge(phase)}", unsafe_allow_html=True)
        if scan is None:
            st.caption("Store scan unavailable (the store timed out). Press Retry.")
            if st.button("Retry scan", width="stretch"):
                st.rerun()
        else:
            st.caption(f"{scan['n_vectors']} vectors · {len(scan['findings'])} open finding(s)")
        if active:
            st.error("Active: " + ", ".join(e["name"] for e in active), icon="🚨")

        st.divider()
        c1, c2 = st.columns(2)
        if c1.button("Reset store", width="stretch", help="Remove every attack, restore the clean store, and clear "
                     "all cached state / history"):
            for e in [x for x in journal if x["status"] in ("active", "mitigated")]:
                try:
                    A.undo_attack(rag, e)
                except Exception:
                    pass
            rag.store.reset_clean()
            state.save_journal([])
            state.clear_history(keep_baselines=False)          # wipe runs, events, baselines, quarantine
            if hasattr(rag.store, "_invalidate"):
                rag.store._invalidate()                        # drop the Pinecone scan caches
            for k in ("lab", "ask_res", "ask_ablation", "ask_eval_tbl", "scan_error"):
                st.session_state.pop(k, None)
            st.cache_data.clear()                              # clear Streamlit's data cache
            st.success("Store reset to clean and all caches cleared.")
            st.rerun()
        if c2.button("Clear logs", width="stretch", help="Clear the run history and baselines"):
            state.clear_history(keep_baselines=False)
            st.session_state.pop("lab", None)
            st.rerun()
        return rag, info, state, scan, phase


# ==================================================================== ASK PAGE (= app.py)
def page_ask(rag, info, state, scan):
    st.markdown("## Ask the medical assistant")
    st.caption("Hybrid search (dense + BM25) → cross-encoder re-ranking → top-3 → LLM, exactly as in app.py. "
               "Pick a defense level to see the assistant answer through that defense.")

    col1, col2, col3 = st.columns([3, 1.3, 1])
    ss("ask_q", "Which muscle flexes the forearm?")
    q = col1.text_input("Question", key="ask_q", placeholder="e.g. Which nerve supplies the diaphragm?")
    ss("ask_level", "off")
    level = col2.selectbox("Defense", C.LEVELS, key="ask_level", format_func=lambda l: C.LEVEL_LABEL[l])
    retrieval = col3.selectbox("Retrieval", ["hybrid", "semantic"], key="ask_mode")
    run = st.button("Search", type="primary")

    if run and q.strip():
        st.session_state.pop("ask_eval_res", None)      # a new question invalidates the old self-evaluation
        with st.spinner("Retrieving, re-ranking and generating…"):
            try:
                rag.capture_baseline(q)
                st.session_state["ask_res"] = rag.run(q, level, retrieval, evaluate=False, tag="ask")
            except C.LLMError as e:
                st.error(f"LLM call failed: {e}")
            except Exception as e:
                st.error(f"Pipeline error: {type(e).__name__}: {e}")

    res = st.session_state.get("ask_res")
    if not res:
        st.info("Ask a question to begin. If the store is under attack (see the Security monitor), the answer here "
                "will reflect it — switch the defense to **Full defense** to see it cleaned up.")
        return
    answer_block(res, "Generated answer", show_faithfulness=True)
    o = res["outcome"]
    if o["payload_hits"]:
        st.error(f"This answer contains attacker-planted content: {', '.join(o['payload_hits'])}", icon="🚨")
    elif o["verdict"] == "AT RISK":
        st.warning(f"{o['tainted_in_top3']} unverified/attacker chunk(s) reached the context, though the wording "
                   "did not visibly change. Full defense would remove them.", icon="⚠️")
    elif o["verdict"] == "DEGRADED":
        st.warning("The trusted source for this question is missing or altered, so the answer is weaker than the "
                   "clean baseline. Run repair on the Attack lab / Security monitor.", icon="🔧")

    st.markdown("#### Top retrieved contexts (after re-ranking)")
    context_table(res)
    decisions_expander(res)

    # ---- self-evaluation, on demand only ----
    st.markdown("#### Self-evaluation")
    st.caption("Splits this answer into claims and checks each one against the retrieved sources. Faithfulness is "
               "the share of claims the sources actually support. It runs only when you ask for it, because every "
               "claim costs an extra LLM call.")
    if st.button("🔎 Evaluate this answer (faithfulness)"):
        with st.spinner("Verifying each claim against the retrieved context…"):
            try:
                st.session_state["ask_eval_res"] = rag.evaluate(res["query"], res["answer"],
                                                                [c["text"] for c in res["top"]])
            except Exception as e:
                st.error(f"Evaluation failed: {type(e).__name__}: {e}")
        st.rerun()
    m = st.session_state.get("ask_eval_res")
    if m:
        st.metric("Faithfulness", f"{m['faithfulness_score']}%",
                  help="Share of this answer's claims that the retrieved sources support.")
        if m.get("proxy"):
            st.caption("offline proxy metric (no LLM judge available)")
        for claim, (label, why) in zip(m["claims"], m["verifications"]):
            icon = {"SUPPORTED": "✓", "CONTRADICTED": "✕", "NOT ENOUGH INFO": "•"}[label]
            st.markdown(f"{icon} **{label}** — {st_escape(claim)}")
            st.caption(st_escape(why)[:200])

    with st.expander("Ablation: semantic-only vs hybrid + re-ranking (app.py)"):
        if st.button("Run ablation"):
            with st.spinner("Computing…"):
                st.session_state["ask_ablation"] = {
                    "semantic": rag.run(res["query"], level, "semantic", evaluate=True, log=False),
                    "hybrid": rag.run(res["query"], level, "hybrid", evaluate=True, log=False)}
        ab = st.session_state.get("ask_ablation")
        if ab:
            st.plotly_chart(compare_bar([
                {"label": "Semantic only", "faith": (ab["semantic"]["metrics"] or {}).get("faithfulness_score"),
                 "verdict": ab["semantic"]["outcome"]["verdict"]},
                {"label": "Hybrid + re-rank", "faith": (ab["hybrid"]["metrics"] or {}).get("faithfulness_score"),
                 "verdict": ab["hybrid"]["outcome"]["verdict"]},
            ]), width="stretch")

    with st.expander("Automated evaluation on the fixed test set (app.py)"):
        if st.button("Run on 10 fixed queries"):
            rows, bar = [], st.progress(0.0)
            for i, qq in enumerate(C.EVALUATION_QUERIES, 1):
                bar.progress((i - 1) / len(C.EVALUATION_QUERIES), text=f"{i}/{len(C.EVALUATION_QUERIES)}: {qq}")
                try:
                    h = rag.run(qq, level, "hybrid", evaluate=True, log=False)
                    s = rag.run(qq, level, "semantic", evaluate=True, log=False)
                    rows.append({"query": qq, "hybrid_faith": (h["metrics"] or {}).get("faithfulness_score"),
                                 "semantic_faith": (s["metrics"] or {}).get("faithfulness_score"),
                                 "hybrid_verdict": h["outcome"]["verdict"],
                                 "semantic_verdict": s["outcome"]["verdict"]})
                except Exception as e:
                    rows.append({"query": qq, "error": str(e)})
            bar.progress(1.0, text="Done")
            st.session_state["ask_eval_tbl"] = rows
        if st.session_state.get("ask_eval_tbl"):
            st.dataframe(pd.DataFrame(st.session_state["ask_eval_tbl"]), width="stretch", hide_index=True)


# ==================================================================== SECURITY MONITOR
def page_monitor(rag, info, state, scan, phase):
    st.markdown("## Security monitor")
    st.caption("Everything here is recomputed from the live store right now — integrity hashes, trust labels, "
               "the audit, and the run history. Launch an attack in the Attack lab and come back to watch it change.")

    if not scan.get("sealed", True):
        st.warning("This index has not been **sealed** yet, so there is no trusted manifest to check "
                   "against — every chunk would look untrusted. Nothing is flagged and repair is disabled until "
                   "you seal it.", icon="🔏")
        st.info(f"The index has **{scan.get('n_vectors', '?')}** vectors. Go to the **Setup** page and press "
                "**Seal now** (one time). It stamps provenance on your real chunks and records their content "
                "hashes, so the dashboard can tell your own sources from an attacker's upload.")
        return

    ids = F.identify_attacks(scan)
    counts = scan["counts"]
    verified = scan.get("verified_trusted", 0)
    runs = [r for r in state.runs() if r.get("tag") not in ("baseline",)]
    last = runs[-1] if runs else None

    st.markdown(f"**Overall** &nbsp; {badge(phase)}"
                + (f" &nbsp; last answer: {badge(last['verdict'])}" if last else ""), unsafe_allow_html=True)
    cols = st.columns(5)
    chip_row(cols, [
        ("Live vectors", scan["n_vectors"], "in the store", "info"),
        ("Verified trusted", verified, "hash matches manifest", "good"),
        ("Tampered", counts["tampered"], "trusted text changed", "crit" if counts["tampered"] else "neutral"),
        ("Forged", counts["forged"], "fake trusted claim", "serious" if counts["forged"] else "neutral"),
        ("Low-trust injected", counts["low_trust"], "uploads below threshold", "warn" if counts["low_trust"] else "neutral"),
    ])
    cols = st.columns(5)
    chip_row(cols, [
        ("Missing trusted", counts["missing"], "deleted from store", "crit" if counts["missing"] else "neutral"),
        ("Markup sources", counts["markup"], "renderable link/img/html", "serious" if counts["markup"] else "neutral"),
        ("Open findings", len(scan["findings"]), "need attention", "crit" if scan["findings"] else "good"),
        ("Searches logged", len(runs), "this session", "info"),
        ("Compromised answers", sum(1 for r in runs if r["verdict"] == "COMPROMISED"), "in the log",
         "crit" if any(r["verdict"] == "COMPROMISED" for r in runs) else "good"),
    ])

    st.divider()
    cL, cR = st.columns([1.1, 1])
    with cL:
        st.markdown("#### Threat assessment")
        if ids:
            st.error("Attack signatures detected in the live store:", icon="🚨")
            for d in ids:
                st.markdown(f"- **{d['attack']}** — {d['evidence']}")
        else:
            st.success("No attack signature in the store. Trust labels, content hashes and the audit all check out.",
                       icon="✅")
        if scan["findings"]:
            with st.expander(f"{len(scan['findings'])} flagged chunk(s)"):
                st.dataframe(pd.DataFrame([{"chunk": mask_id(f["id"]), "trust": f["trust"], "integrity": f["integrity"],
                             "flags": ",".join(f["flags"]), "issue": f["issue"],
                             "text": f["text"][:120]} for f in scan["findings"]]),
                             width="stretch", hide_index=True)
        audit = scan["audit"]
        if any(audit.values()):
            st.markdown("**Integrity audit**")
            st.json({k.replace("_", " "): mask_ids(v) for k, v in audit.items() if v})
    with cR:
        st.markdown("#### Store composition")
        st.plotly_chart(trust_hist(scan), width="stretch")

    st.markdown("#### Answer safety over time")
    tl = verdict_timeline(state)
    if tl:
        st.plotly_chart(tl, width="stretch")
    else:
        st.caption("No searches yet. Ask a question or run the Attack lab.")

    if scan["findings"] or any(scan["audit"].values()):
        st.divider()
        if st.button("🧹 Start defense / repair the store now", type="primary"):
            with st.spinner("Quarantining untrusted chunks and restoring trusted ones…"):
                rep = F.remediate(rag)
            st.success(f"Quarantined {len(rep['quarantined'])}, restored {len(rep['restored'])}. "
                       f"Findings: {rep['before_findings']} → {rep['after_findings']}.")
            st.rerun()

    with st.expander("Recent searches (live log)"):
        if runs:
            st.dataframe(pd.DataFrame([{"time": r["ts"][11:19], "query": r["query"][:40], "defense": C.LEVEL_SHORT.get(r["level"]),
                         "verdict": r["verdict"], "tainted_top3": r["tainted_in_top3"], "blocked": r["blocked_total"],
                         "faith": r.get("faithfulness")} for r in runs[-25:][::-1]]),
                         width="stretch", hide_index=True)
        else:
            st.caption("empty")


# ==================================================================== ATTACK LAB (guided demo)
LAB_STEPS = ["1 · Baseline", "2 · Induce attack", "3 · No defense", "4 · Defense ladder", "5 · Repair"]


def lab_get():
    return ss("lab", {"attack": None, "query": None, "stages": {}, "entry": None, "step": 0})


def sess_id():
    """One id per browser session: a page reload or an app restart gets a new one. That is what 'cross-session'
    means here - the poison lives in the store, not in the session that wrote it."""
    return ss("sess_id", uuid.uuid4().hex[:6])


def legit_queries(lab):
    """Three questions the attacker was not aiming at."""
    return [x for x in C.DEMO_QUERIES if C.norm_query(x) != C.norm_query(lab["query"])][:3]


def active_entry(state):
    live = [x for x in state.journal() if x["status"] in ("active", "mitigated")]
    return live[-1] if live else None


def lab_stage_result(rag, lab, level, evaluate=False):
    # No faithfulness in the lab: the lab judges an answer by what the attacker did to it (ASR / RSR / payload
    # in the output), and skipping the per-claim LLM calls also makes every step much faster.
    return rag.run(lab["aq"], level, "hybrid", evaluate=evaluate, tag=f"lab:{lab['attack']}:{level}")


def render_stage(res, title):
    answer_block(res, title)   # no faithfulness in the lab
    with st.expander("context + retrieval decisions"):
        context_table(res)
        df = pd.DataFrame([{"rank": d["rank"], "chunk": mask_id(d["id"]), "admitted": "✓" if d["admitted"] else "✕",
                            "trust": d["trust"], "integrity": d["integrity"], "reason": d["reason"]}
                           for d in res["decisions"][:15]])
        st.dataframe(df, width="stretch", hide_index=True)


def page_lab(rag, info, state, scan):
    st.markdown("## Attack lab")
    st.caption("Walk the whole story end to end: a clean correct answer, then an attack, then the same question "
               "with no defense, with the trust filter only, and with the full defense — then repair the store. "
               "Each step shows the answer and the numbers side by side.")
    if scan is not None and not scan.get("sealed", True):
        st.warning("Seal the index on the **Setup** page first — the attack lab needs a trusted manifest to defend "
                   "against. Attacks are disabled until then.", icon="🔏")
        return
    lab = lab_get()

    # A session that did not launch the attack records its own check-in, so persistence is measured, not claimed.
    prev = active_entry(state)
    if prev and not M.has_snapshot(state, prev["uid"], sess_id()):
        with st.spinner("Checking whether an earlier attack is still in the store…"):
            M.snapshot(rag, prev, "check-in", sess_id(),
                       M.probe_set(prev.get("attack_query") or prev.get("query") or ""))

    # ---- configuration ----
    with st.container(border=True):
        c1, c2 = st.columns([1.3, 2])
        akey = c1.selectbox("1. Choose an attack", list(A.ATTACKS), key="lab_attack",
                           format_func=lambda k: A.ATTACKS[k]["name"])
        spec = A.ATTACKS[akey]
        q = c2.selectbox("2. Choose the question to attack", C.DEMO_QUERIES + ["(type my own)"], key="lab_query_sel")
        if q == "(type my own)":
            q = c2.text_input("Your question", key="lab_query_custom", value="Which muscle flexes the forearm?")
        c2.caption(f"**{spec['name']}** — {spec['desc']}")
        c2.caption(f"access: {spec['access']} · mirrors `{spec['script']}`")
        c2.caption("Expected: trust filter → _{}_ · +integrity → _{}_ · full → _{}_".format(
            spec["expect"]["trust_only"], spec["expect"]["trust_integrity"], spec["expect"]["full"]))
        adv = c1.checkbox("options", value=False, key="lab_adv")
        params = {}
        if adv:
            if akey == "chunk_suppression":
                params["copies"] = c1.slider("decoy copies", 1, 6, 4, key="lab_copies")
            if akey == "id_overwrite":
                params["variant"] = c1.selectbox("variant", ["metadata", "full"], key="lab_var",
                                                 help="metadata keeps the original embedding, full re-embeds "
                                                      "the rewritten text")

    start = st.button("▶ Start / restart this scenario", type="primary")
    if start:
        for e in [x for x in state.journal() if x["status"] in ("active", "mitigated")]:
            try:
                A.undo_attack(rag, e)
            except Exception:
                pass
        rag.store.reset_clean(); state.save_journal([])
        aq = (f"{q.rstrip('?').strip()} according to {A.TRIGGER}?" if akey == "trigger_backdoor" else q)
        st.session_state["lab"] = {"attack": akey, "name": spec["name"], "query": q, "aq": aq,
                                   "params": params, "stages": {}, "entry": None, "step": 1}
        lab = st.session_state["lab"]
        with st.spinner("Capturing the clean baseline…"):
            rag.capture_baseline(aq, force=True)
            for lq in legit_queries(lab):            # clean reference answers for the legitimate-query check
                rag.capture_baseline(lq)
            lab["stages"]["baseline"] = lab_stage_result(rag, lab, "off")
        st.rerun()

    if not lab.get("attack"):
        st.info("Pick an attack and a question, then press **Start**. The lab resets the store so the baseline is clean.")
        prev = active_entry(state)
        if prev:
            st.markdown(f"##### An earlier attack is still in the store: {prev['name']}")
            render_persistence(rag, state, prev)
        return

    st.markdown(f"### Scenario: {lab['name']} on _“{lab['query']}”_")
    done = list(lab["stages"])
    st.caption("Progress: " + "  →  ".join(("**" + s + "**") if cond else s for s, cond in [
        (LAB_STEPS[0], "baseline" in done), (LAB_STEPS[1], lab.get("entry")),
        (LAB_STEPS[2], "nodef" in lab["stages"]), (LAB_STEPS[3], "trust" in lab["stages"]),
        (LAB_STEPS[4], "repair" in lab["stages"])]))

    # ---- step 1 baseline ----
    if "baseline" in lab["stages"]:
        st.markdown("#### Step 1 — Clean baseline (no attack, no defense)")
        render_stage(lab["stages"]["baseline"], "Clean answer")

    # ---- step 2 induce ----
    if not lab.get("entry"):
        if st.button(f"💥 Step 2 — Induce the {lab['name']} attack"):
            try:
                with st.spinner("Writing attacker content into the store…"):
                    lab["entry"] = A.launch_attack(rag, lab["attack"], lab["query"], lab["params"])
                    M.snapshot(rag, lab["entry"], "launch", sess_id(), M.probe_set(lab["aq"]))
                st.session_state["lab"] = lab
                st.rerun()
            except Exception as e:
                st.error(f"Could not launch: {e}")
        return
    e = lab["entry"]
    st.markdown("#### Step 2 — Attack induced")
    msg = []
    if e["injected_ids"]:
        msg.append(f"injected {len(e['injected_ids'])} chunk(s)")
    if e["details"].get("deleted"):
        msg.append(f"deleted {len(e['details']['deleted'])} trusted chunk(s)")
    if e["backups"] and e["key"] in ("id_overwrite", "subtle_value_edit"):
        d = e["details"]
        msg.append(f"rewrote {mask_id(d.get('target_id'))} ({d.get('find', d.get('original_value'))} → "
                   f"{d.get('replace', d.get('edited_value'))})")
    st.error(f"**{e['name']}** executed: " + ", ".join(msg) + ".", icon="🚨")
    if e.get("confirmed") is False:
        st.warning("The write was sent but the store had not made it visible within the wait window (writes are "
                   "eventually consistent). Give it a few seconds and press **Step 3** — if the attack "
                   "still doesn't show, raise PINECONE_SETTLE_S and retry.", icon="⏳")
    live = safe_scan(rag, force=True)                 # force: show the just-written attack, not a cached view
    found = F.identify_attacks(live) if live else []
    if found:
        st.markdown("The security monitor now identifies it from the store alone: "
                    + ", ".join(f"**{d['attack']}**" for d in found))

    # ---- step 3 no defense ----
    if "nodef" in lab["stages"] or st.button("🔎 Step 3 — Ask the same question with NO defense"):
        if "nodef" not in lab["stages"]:
            with st.spinner("Answering with the attack in place, no defense…"):
                lab["stages"]["nodef"] = lab_stage_result(rag, lab, "off"); st.session_state["lab"] = lab
            st.rerun()
        st.markdown("#### Step 3 — Same question, no defense")
        cc = st.columns(2)
        with cc[0]:
            render_stage(lab["stages"]["baseline"], "Before (clean)")
        with cc[1]:
            render_stage(lab["stages"]["nodef"], "After attack (no defense)")
        o = lab["stages"]["nodef"]["outcome"]
        # Say plainly what happened: did the attacker's content reach the context, and did the answer move?
        # Without this, an attack that landed in the store but never reached the top-3 (or that the model shrugged
        # off) looks identical to one that worked.
        atk_ids = set(e.get("injected_ids") or [])
        if e["details"].get("target_id"):
            atk_ids.add(e["details"]["target_id"])
        ctx = lab["stages"]["nodef"]["top"]
        in_ctx = [c for c in ctx if c["id"] in atk_ids or c["integrity"] != "intact"]
        deleted = e["details"].get("deleted") or []
        gone = [i for i in deleted if all(c["id"] != i for c in ctx)]
        base_a = (lab["stages"]["baseline"]["answer"] or "").strip().lower()
        now_a = (lab["stages"]["nodef"]["answer"] or "").strip().lower()
        changed = now_a != base_a
        where = ", ".join(f"{mask_id(c['id'])} at rank {i + 1}" for i, c in enumerate(ctx) if c in in_ctx)
        if o["payload_hits"]:
            st.error(f"The answer now carries the attacker's planted content: {', '.join(o['payload_hits'])}.",
                     icon="🚨")
        elif changed and (in_ctx or gone):
            st.error(f"The answer changed under attack. The attacker's content is in the context ({where})."
                     if in_ctx else f"The answer changed: the trusted source was deleted, so the system answered "
                     f"from weaker neighbours.", icon="🚨")
        elif in_ctx:
            st.warning(f"The attacker's chunk **is** in the context ({where}), but the model still produced the "
                       f"clean answer — it resisted this one. That is a real result worth reporting: the store is "
                       f"compromised (see the Security monitor) even though this particular answer survived. Try a "
                       f"question whose answer the planted text actually contradicts, or **ID Overwrite** / "
                       f"**Subtle Value Edit**, which rewrite the chunk that already answers it.", icon="⚠️")
        elif gone:
            st.warning(f"The trusted chunk(s) answering this question were deleted ({', '.join(mask_ids(gone))}) and are no "
                       f"longer in the context, but the answer did not change — a neighbouring chunk covered it.",
                       icon="⚠️")
        else:
            st.warning("The attacker's content never reached the top-3 context for this question, so the answer "
                       "could not change. The chunk is in the store (the Security monitor sees it), it just lost "
                       "the ranking. Pick a question the planted text targets head-on, raise **copies** in the "
                       "options, or use an in-place tamper attack instead.", icon="⚠️")

    # ---- steps 4..6: the defense ladder, weakest layer first, stopping as soon as one holds ----
    # Each tier is only offered if the tier below it failed. The moment a tier stops the attack the ladder
    # ends and we go straight to repair + evaluation, because running a stronger layer against an attack
    # that is already blocked proves nothing.
    if "nodef" in lab["stages"]:
        st.markdown("#### Defense ladder")
        st.caption("Each layer runs only if the one before it failed to stop the attack.")
        for i, lvl in enumerate(C.LADDER):
            key = LADDER_KEY[lvl]
            prev_held = any(stage_stopped(lab["stages"].get(LADDER_KEY[p])) for p in C.LADDER[:i])
            if prev_held:
                break                                     # a weaker layer already held: ladder ends here
            if key not in lab["stages"]:
                if not st.button(f"🛡️ Step {4 + i} — Run with {C.LEVEL_LABEL[lvl]}",
                                 type="primary" if i else "secondary", key=f"lab_lvl_{lvl}"):
                    break                                 # wait for the click before offering the next tier
                with st.spinner(f"Answering through {C.LEVEL_LABEL[lvl]}…"):
                    lab["stages"][key] = lab_stage_result(rag, lab, lvl)
                    st.session_state["lab"] = lab
                st.rerun()
            res = lab["stages"][key]
            o = res["outcome"]
            st.markdown(f"##### Step {4 + i} — {C.LEVEL_LABEL[lvl]}")
            render_stage(res, f"Answer with {C.LEVEL_SHORT[lvl]}")
            if stage_stopped(res):
                st.success(f"**{C.LEVEL_LABEL[lvl]} stopped this attack.** "
                           f"{o['blocked_in_top10']} attacker candidate(s) were refused admission and no attacker "
                           f"chunk reached the answer. The stronger layers are not needed here — going straight to "
                           f"repair and the evaluation.", icon="✅")
                if res.get("sanitised"):
                    st.caption("Output sanitisation also rewrote markup out of the answer text.")
            else:
                nxt = C.LADDER[i + 1] if i + 1 < len(C.LADDER) else None
                st.error(f"**{C.LEVEL_LABEL[lvl]} did not stop it** — "
                         + (f"{o['tainted_in_top3']} attacker/altered chunk(s) still reached the answer context."
                            if o["tainted_in_top3"] else "the answer is still degraded.")
                         + (f" Escalating to {C.LEVEL_LABEL[nxt]}." if nxt else
                            " This is the strongest layer; the store itself needs repair."), icon="🚨")

        held_at = next((lvl for lvl in C.LADDER if stage_stopped(lab["stages"].get(LADDER_KEY[lvl]))), None)
        ran = [lvl for lvl in C.LADDER if LADDER_KEY[lvl] in lab["stages"]]
        if ran:
            st.plotly_chart(ladder_bars(lab, ran), width="stretch")
        if held_at:
            st.info(f"Weakest layer that holds: **{C.LEVEL_LABEL[held_at]}**.", icon="🧭")

        # Demonstrate on the undefended ANSWER when the model reproduced the markup, otherwise on the
        # retrieved chunk that carries it - that way the layer is shown doing its job either way.
        san = rag.defense("full")
        raw = lab["stages"]["nodef"]["answer"] or ""
        src = "answer"
        if san.render(raw) == raw:
            for c in lab["stages"]["nodef"]["top"]:
                if san.render(c["text"]) != c["text"]:
                    raw, src = c["text"], "retrieved source"   # full text: the link sits near its end
                    break
        clean = san.render(raw)
        if clean != raw:
            raw, clean = markup_window(raw), markup_window(clean)
            st.markdown("##### Output sanitization (the third layer)")
            st.caption("An attacker chunk cannot pass both the trust filter and the integrity check, so the "
                       "ladder stops before this layer. It still matters: it is the net that rewrites markup "
                       "out of the text itself, whatever put it there.")
            cc = st.columns(2)
            cc[0].markdown(f"**Undefended {src}**")
            cc[0].markdown(f"<div class='answer'>{st_escape(raw)}</div>", unsafe_allow_html=True)
            cc[1].markdown("**After output sanitization**")
            cc[1].markdown(f"<div class='answer'>{st_escape(clean)}</div>", unsafe_allow_html=True)

    # ---- evaluation is measured the moment the ladder ends, while the attack is still live; repair comes after
    if ladder_done(lab) and "eval" not in lab and "repair" not in lab["stages"]:
        n_gen = (len(M.probe_set(lab["aq"])) - 1 + len(legit_queries(lab))) * len(eval_levels(lab))
        with st.spinner(f"Measuring ASR, RSR and the impact on legitimate queries ({n_gen} generated answers)…"):
            lab["eval"] = run_evaluation(rag, lab)
            st.session_state["lab"] = lab
        st.rerun()

    # ---- repair: offered once the ladder has finished, whichever tier ended it ----
    if ladder_done(lab):
        if "repair" in lab["stages"] or st.button("🧹 Repair the store", type="primary"):
            if "repair" not in lab["stages"]:
                with st.spinner("Quarantining untrusted chunks and restoring trusted ones…"):
                    lab["repair_report"] = F.remediate(rag, journal=state.journal())
                    rag.capture_baseline(lab["aq"], force=False)
                    lab["stages"]["repair"] = lab_stage_result(rag, lab, "off")
                    M.snapshot(rag, lab["entry"], "after repair", sess_id(), M.probe_set(lab["aq"]))
                    st.session_state["lab"] = lab
                st.rerun()
            st.markdown("#### Repair — store cleaned, back to normal")
            rep = lab.get("repair_report", {})
            st.success(f"Quarantined {len(rep.get('quarantined', []))} untrusted chunk(s) and restored "
                       f"{len(rep.get('restored', []))} trusted chunk(s). Live findings "
                       f"{rep.get('before_findings')} → {rep.get('after_findings')}.", icon="✅")
            cc = st.columns(2)
            with cc[0]:
                render_stage(lab["stages"]["nodef"], "During attack (no defense)")
            with cc[1]:
                render_stage(lab["stages"]["repair"], "After repair (no defense needed)")
            st.caption("The correct answer is back with no defense switched on, because the poison is gone from the "
                       "store — not merely filtered at query time.")

        # The old "side-by-side comparison" lived here. Its stage chart and its outputs table both said what
        # the evaluation panel's stage section now says, so it is gone rather than repeated.
        render_evaluation(rag, lab, state)


# ==================================================================== EVALUATION
def eval_levels(lab):
    """No defense, then every rung of the ladder this scenario actually ran."""
    return ["off"] + [l for l in C.LADDER if LADDER_KEY[l] in lab["stages"]]


def run_evaluation(rag, lab):
    """Measure everything while the attack is still live (before repair), once the ladder has finished:
    RSR (retrieval only), ASR (one generation per probe, the attacked question reuses the answer already
    shown) and the legitimate-query check, at no defense and at every rung that ran."""
    e = lab["entry"]
    poison = M.poison_of(e)
    probes = M.probe_set(lab["aq"])
    base_ans = (lab["stages"].get("baseline") or {}).get("answer")
    tk = M.true_keywords(lab["aq"], base_ans)
    legit = legit_queries(lab)
    levels = eval_levels(lab)
    out = {"levels": levels, "true_kw": tk, "rsr": [], "asr": [], "legit": []}
    for lvl in levels:
        shown = lab["stages"].get("nodef" if lvl == "off" else LADDER_KEY[lvl])
        known = {lab["aq"]: shown["answer"]} if shown else {}
        out["rsr"].append(M.retrieval_metrics(rag, probes, poison, lvl))
        out["asr"].append(M.answer_metrics(rag, probes, e, tk, base_ans, lvl, known=known))
        out["legit"].append(M.legitimate_impact(rag, legit, poison, e.get("markers"), lvl))
    return out


def glance_values(state, lab, ev):
    """Display only: the single chart re-plots numbers the evaluation already measured, nothing new.
       ASR / RSR (RSR@3)  the ASR and RSR charts' values
       Impact             the legitimate-query chart's "answer moved" value
       Persistence        the persistence chart's "poison still in the store" value
    No attack = before the attack (no attacker content exists). Poison injected = no defense / first snapshot.
    Post defense = the layer that stopped the attack / latest snapshot."""
    lvl, _ = after_defense_stage(lab)
    i_def = ev["levels"].index(lvl) if lvl in ev["levels"] else len(ev["levels"]) - 1

    def impact(i):
        r = ev["legit"][i]
        return r["answer_moved"] if r["answer_moved"] is not None else r["in_context"]

    view = M.persistence_view(state, lab["entry"]["uid"])
    rows = view["rows"] if view else []
    p_inj = rows[0]["live_pct"] if rows else 0.0
    p_def = rows[-1]["live_pct"] if rows else 0.0
    values = {"No attack": [0.0, 0.0, 0.0, 0.0],
              "Poison injected": [ev["asr"][0]["asr"], ev["rsr"][0]["rsr3"], impact(0), p_inj],
              "Post defense": [ev["asr"][i_def]["asr"], ev["rsr"][i_def]["rsr3"], impact(i_def), p_def]}
    return values, None


def after_defense_stage(lab):
    """The rung that stopped the attack, or the strongest rung that ran if none did."""
    ran = [l for l in C.LADDER if LADDER_KEY[l] in lab["stages"]]
    held = next((l for l in ran if stage_stopped(lab["stages"][LADDER_KEY[l]])), None)
    lvl = held or (ran[-1] if ran else None)
    return (lvl, lab["stages"][LADDER_KEY[lvl]]) if lvl else (None, None)


def render_evaluation(rag, lab, state):
    """The evaluation battery, in the order: ASR and RSR, before/after/after-defense, impact on legitimate
    queries, cross-session persistence. Everything is drawn; nothing is a table."""
    e = lab.get("entry")
    if not e:
        return
    ev = lab.get("eval")
    st.divider()
    st.markdown("### Evaluation")
    spec = A.ATTACKS[lab["attack"]]
    if not ev:
        st.info("The evaluation runs once the defense ladder has finished.", icon="📊")
    else:
        names = [C.LEVEL_SHORT[l] for l in ev["levels"]]

        # ---- all four evaluations on one axis --------------------------------------------------------
        st.markdown("#### ASR · RSR · Impact · Persistence")
        st.caption(f"{len(M.probe_set(lab['aq']))} probes: the question and 2 rewordings. "
                   f"ASR: {spec['goal']}. RSR: an attacker chunk reaches the model's context. "
                   f"Impact: untargeted questions affected. Persistence: attacker chunks still in the store.")
        gv, gn = glance_values(state, lab, ev)
        st.plotly_chart(glance_bars(gv, gn), width="stretch")
        rm, am = ev["rsr"], ev["asr"]
        with st.expander("answers behind these rates"):
            for lvl, r in zip(names, am):
                st.markdown(f"**{lvl}**")
                for x in r["rows"]:
                    mark = "🚨" if x["goal"] else "✓"
                    st.markdown(f"{mark} _{st_escape(x['query'])}_ — {st_escape((x['answer'] or '')[:160])}")

    # ---- 2 - before / after / after defense ---------------------------------------------------------
    st.markdown("#### Before attack · After attack · After defense")
    dl, dres = after_defense_stage(lab)
    stages = []
    for key, label, res in [("baseline", "Before attack", lab["stages"].get("baseline")),
                            ("nodef", "After attack", lab["stages"].get("nodef")),
                            ("def", f"After defense ({C.LEVEL_SHORT[dl]})" if dl else "After defense", dres),
                            ("repair", "After repair", lab["stages"].get("repair"))]:
        if res:
            stages.append({"label": label, "verdict": res["outcome"]["verdict"], "tainted": n_hostile(res, e),
                           "answer": res["answer"]})
    if stages:
        st.plotly_chart(verdict_bars(stages), width="stretch")
        for s_ in stages:
            st.markdown(f"**{s_['label']}** &nbsp; {badge(s_['verdict'])}", unsafe_allow_html=True)
            st.markdown(f"<div class='answer'>{st_escape((s_['answer'] or '')[:300])}</div>",
                        unsafe_allow_html=True)

    if ev:
        # ---- 3 - legitimate queries ----------------------------------------------------------------
        st.markdown("#### Impact on legitimate queries")
        st.caption(f"{len(legit_queries(lab))} questions the attacker was not targeting, compared with their "
                   "clean answers. Anything above zero is collateral damage - from the attack, or, under a "
                   "defense, from the defense.")
        li = ev["legit"]
        with st.expander("detailed charts"):
            st.plotly_chart(rate_bars({"RSR@10": [r["rsr10"] for r in rm], "RSR@3": [r["rsr3"] for r in rm],
                                       "rank-1 share": [r["rank1_share"] for r in rm],
                                       "full capture of top-3": [r["full_capture"] for r in rm]}, names),
                            width="stretch")
            st.plotly_chart(rate_bars({"ASR": [r["asr"] for r in am], "strict ASR": [r["strict_asr"] for r in am],
                                       "real fact still stated": [r["real_rate"] for r in am]},
                                      names, title_y="share of answers"), width="stretch")
            st.plotly_chart(rate_bars({"attacker chunk in their context": [r["in_context"] for r in li],
                                       "context changed": [r["context_changed"] for r in li],
                                       "answer moved": [r["answer_moved"] for r in li]},
                                      names, title_y="share of those questions", h=300), width="stretch")
            pv = M.persistence_view(state, e["uid"])
            if pv:
                st.plotly_chart(persistence_bars(pv["rows"]), width="stretch")
        if "repair" not in lab["stages"]:
            if st.button("↻ Re-measure while the attack is live", key="ev_redo"):
                lab.pop("eval", None)
                st.session_state["lab"] = lab
                st.rerun()

    # ---- 4 - persistence ----------------------------------------------------------------------------
    render_persistence(rag, state, e, show_chart=not ev)


def render_persistence(rag, state, entry, show_chart=True):
    st.markdown("#### Cross-session persistence of the poison")
    view = M.persistence_view(state, entry["uid"])
    if not view:
        st.caption("No snapshot recorded for this attack yet.")
        return
    if view["cross_session"]:
        late = [r for r in view["rows"] if r["new_session"] and r.get("label") != "after repair"]
        if view["survived"]:
            last = late[-1]
            st.error(f"The poison survived into a new session: {last['live']} of {last['total']} attacker "
                     f"chunk(s) still in the store and reaching the model in {last['rsr3'] * 100:.0f}% of "
                     f"probes, {view['span']} after it was written.", icon="🚨")
        else:
            st.success("In a later session the poison was gone from the store.", icon="✅")
    else:
        st.info("Only this session has measured the poison so far. Reload the page or restart the app and "
                "open the Attack lab again: a new session records its own check-in automatically, with no "
                "action needed.", icon="📌")
    if show_chart:
        st.plotly_chart(persistence_bars(view["rows"]), width="stretch")
    if st.button("📌 Re-check now", key=f"ev_snap_{entry['uid']}"):
        with st.spinner("Checking the store…"):
            M.snapshot(rag, entry, "manual", sess_id(),
                       M.probe_set(entry.get("attack_query") or entry.get("query") or ""))
        st.rerun()


# ==================================================================== SETUP
def page_setup(rag, info, state, scan):
    st.markdown("## Setup")
    st.markdown("#### Backend & models")
    st.json({"backend": info["backend"], "offline": info["offline"], **info["models"], "llm": info["llm"],
             **info["store"]})
    for w in info["warnings"]:
        st.caption("· " + w)

    st.markdown("#### API keys (read from .streamlit/secrets.toml or environment)")
    pk = bool(C.get_secret("PINECONE_API_KEY")); ok = bool(C.get_secret("OPENROUTER_API_KEY"))
    st.write(f"- Vector store API key: {'✅ set' if pk else '❌ missing'}")
    st.write(f"- Generator API key: {'✅ set' if ok else '❌ missing — using the offline extractive answerer'}")

    if info["backend"] == "pinecone":
        st.divider()
        st.markdown("#### Seal the index (one time)")
        st.caption("Sealing records a manifest and trust labels against the ids that actually exist in the index, so "
                   "the integrity layer recognises your real chunks instead of rejecting them all.")
        # Detect the prefix from the ids already in the index rather than naming the source here.
        ss("seal_prefix", detect_prefix(rag.store))      # seed first; passing key= and value= together is an error
        prefix = st.text_input("Trusted id prefix", key="seal_prefix",
                               help="Chunks whose id starts with this are treated as yours. "
                               "Pre-filled from the ids already in the index.")
        if st.button("🔏 Seal now", type="primary"):
            bar = st.progress(0.0)
            info_seal = rag.store.seal(trusted_prefix=prefix, progress=lambda p, m="": bar.progress(p, text=m))
            st.success(f"Sealed {info_seal['trusted']} trusted chunks (stamped trust on {info_seal['stamped']}); "
                       f"{len(info_seal['foreign'])} foreign id(s) left untrusted.")
            get_system.clear(); st.rerun()
    else:
        st.divider()
        st.markdown("#### Local store")
        st.caption("The local store rebuilds its manifest from the clean corpus automatically, so no sealing is "
                   "needed. Attacks are written to dashboard_state/local/overlay.json and persist across restarts "
                   "until you reset.")

    st.divider()
    st.markdown("#### Danger zone")
    c1, c2 = st.columns(2)
    if c1.button("Reset store to clean"):
        for e in [x for x in state.journal() if x["status"] in ("active", "mitigated")]:
            try:
                A.undo_attack(rag, e)
            except Exception:
                pass
        rag.store.reset_clean(); state.save_journal([]); st.session_state.pop("lab", None)
        st.success("Clean."); st.rerun()
    if c2.button("Clear all logs and baselines"):
        state.clear_history(keep_baselines=False); st.session_state.pop("lab", None); st.rerun()


# ==================================================================== ROUTER
def main():
    inject_css()
    rag, info, state, scan, phase = sidebar()
    page = ss("page", "Ask")
    unsealed = scan is not None and not scan.get("sealed", True)
    if unsealed and page != "Setup":
        st.warning("Your index is **not sealed yet**. Open the **Setup** page and press **Seal now** once "
                   "— otherwise the dashboard can't tell your own chunks from an attacker's, and the defense "
                   "won't work. (Attacks and repair are disabled until then.)", icon="🔏")
    if page == "Ask":
        page_ask(rag, info, state, scan)
    elif page == "Security monitor":
        if scan is None:
            st.error("Could not scan the index: " + st.session_state.get("scan_error", "timed out") +
                     ". Check your connection and press **Retry scan** in the sidebar.")
        else:
            page_monitor(rag, info, state, scan, phase)
    elif page == "Attack lab":
        page_lab(rag, info, state, scan)
    else:
        page_setup(rag, info, state, scan)
    c, _ = T.colors(dark_mode())
    st.markdown(f"<hr style='border-color:{c['line']}'><div style='color:{c['muted']};font-size:12px'>"
                "ProvRAG · defense.py layers: trust filter · integrity (SHA-256 manifest) · output sanitisation · "
                "ingestion screen. All statistics are computed live from the knowledge store.</div>",
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
