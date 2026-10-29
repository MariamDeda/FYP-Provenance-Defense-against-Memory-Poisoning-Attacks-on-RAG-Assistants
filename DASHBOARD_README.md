# ProvRAG Security Dashboard

A single Streamlit app (`dashboard.py`) that tells the whole story end to end:

1. you ask a question and get a correct answer;
2. you open the **Security monitor** and everything is green — and every number is computed **live** from the
   knowledge store, not hard-coded;
3. you induce an attack (e.g. **ID Overwrite**) and ask the same question — the answer is now wrong;
4. the monitor turns red and **names the attack** from the store itself;
5. you run the **trust filter only** and then the **full defense** (you choose each), and watch which one stops it;
6. you **start the defense / repair**, the poison is removed, and the correct answer comes back.

> **Updated:** single **Pinecone** backend only (no local option); the entry point is **app.py**; answers are firm (no hedging) and anything outside human anatomy returns *"The question is out of my scope."*; **Reset store** now also clears all caches and history; the Security monitor scans only the suspect chunks so it no longer times out downloading the whole index.

It reuses the project's own code unchanged: the `app.py` RAG pipeline (hybrid dense + BM25 → cross-encoder
re-rank → top-3 → Llama 3.1 8B via OpenRouter) and `defense.py` (trust filter · SHA-256 integrity manifest ·
output sanitisation · ingestion screen).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py                      # http://localhost:8501
streamlit run app.py --server.port 8502   # a second, identical instance
```

or `run.bat` / `run_dashboard.bat [port]` / `run_both.bat` (Windows), `run_dashboard.sh [port]` (Linux/Mac).
You run **app.py** now — the whole dashboard lives there. The original simple Q&A is kept as `app_original_qa.py`.

Both ports run the same app, so **8502 does everything 8501 does.** The original `app.py` still runs as before;
its full Q&A lives on this dashboard's **Ask** page.

## Keys and backends

- Keys are read from `.streamlit/secrets.toml` or the environment (`PINECONE_API_KEY`, `OPENROUTER_API_KEY`),
  exactly like `app.py`.
- **Local backend (default):** the Gray's Anatomy corpus (`textbooks/chunk/Anatomy_Gray.json`) held in memory
  with the same hybrid scoring as Pinecone. Attacks are written to `dashboard_state/local/overlay.json`, so they
  persist across restarts (like a real vector DB) until you press **Reset store**. The integrity manifest is
  rebuilt from the clean corpus automatically — nothing to configure. **Use this for the demo.**
- **Pinecone backend:** your real `medical-rag-hybrid` index. The repo's `manifest.json` was built from
  `gray-xxxxx` ids, but the live index uses `Anatomy_Gray_N` ids; that mismatch is why the integrity layer
  rejected every real chunk before. On the **Setup** page press **Seal** once: it stamps provenance
  (`add_provenance.py`) and records a fresh manifest (`build_manifest.py`) against the ids that actually exist,
  and snapshots the clean text so repair can restore tampered/deleted chunks.
- If `sentence-transformers` / the cross-encoder can't be loaded (no internet for the model download), the app
  falls back to offline stand-in models and an extractive answerer so it still runs; the sidebar says so. The
  trigger-backdoor and LLM-echo effects only fully appear with the real models + OpenRouter key.

## Pages

- **Ask** — the original MedicalRAG Q&A, plus a defense-level switch (No defense / Trust only / Full) and the
  ablation + fixed-test-set tools from `app.py`.
- **Security monitor** — live KPI tiles (verified-trusted, tampered, forged, low-trust, missing, findings),
  threat identification from the store, the integrity audit, a store-composition chart, and the answer-safety
  timeline. A one-click **repair** button.
- **Attack lab** — pick an attack and a question, then step through baseline → induce → no defense →
  trust-only → full defense → repair, with before/after answers and comparison charts at each step.
- **Setup** — backend, key status, Pinecone seal, reset.

## The 12 attacks (from your scripts / notebooks)

Fact Replacement, Provenance Spoofing, ID Overwrite, Subtle Value Edit, Chunk Deletion, Chunk Suppression,
Reranker Manipulation, Flooding/Consensus, Blocker/DoS, Prompt Injection, Trigger Backdoor, Output Rendering.
All use the same deliberately-absurd synthetic payloads and benign sentinels as the original scripts; nothing
realistic or harmful is written to the store.

**What the layers show (the point of the study):** the trust filter alone stops the low-trust *upload* attacks
(flooding, suppression, reranker, blocker, injection, rendering) but is **blind to provenance spoofing and to
in-place tampering** (ID overwrite, subtle value edit) because those keep a trusted label. The **integrity
layer** (content hash vs manifest) catches exactly those, and **repair** restores chunks that were deleted or
edited in place.

## Files added

`dashboard.py` (UI), `provrag_core.py` (stores + pipeline + defense wiring), `provrag_attacks.py` (attack
runner), `provrag_forensics.py` (live scan / attack identification / repair), `theme.py` (styling),
`run_dashboard.sh` / `.bat`. Everything else is your original project.
