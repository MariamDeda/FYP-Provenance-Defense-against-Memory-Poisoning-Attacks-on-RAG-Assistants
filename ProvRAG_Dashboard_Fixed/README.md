# ProvRAG: Medical RAG Assistant + Security Control Center

This project runs two Streamlit apps over the **same live Pinecone index**:

- **8501 — Medical RAG Assistant** (`app.py`): hybrid dense/BM25 search, cross-encoder reranking, grounded answer generation, optional claim/support and relevancy evaluation, and the fixed 10-query evaluation.
- **8502 — ProvRAG Security Control Center** (`dashboard.py`): all assistant workflows plus attack selection/injection, same-query phase comparisons, the trust/integrity/sanitisation defense layers, live Pinecone audits, and a real local event log.

The control center no longer depends on the missing `dashboard_data.py` file or on hard-coded chart fixtures. Index metrics are read from the current Pinecone index; comparison visualisations are built from actual retrieval runs. The optional 30-second security refresh uses a live index audit.

## 1. Configure credentials

**Important:** the uploaded source archives contained API-key strings. This build removes those values. Revoke/rotate the exposed Pinecone and OpenRouter credentials before running this project, then configure fresh keys using either environment variables or Streamlit secrets.

Recommended: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, then fill it with fresh credentials:

```toml
PINECONE_API_KEY = "your-new-pinecone-key"
OPENROUTER_API_KEY = "your-new-openrouter-key"
```

Do not commit `secrets.toml` or share it. Environment variables named `PINECONE_API_KEY` and `OPENROUTER_API_KEY` also work.

The configured Pinecone index name is `medical-rag-hybrid`. The vector corpus and bundled manifest are based on `textbooks/chunk/Anatomy_Gray.json` (3,000 baseline chunks). Ensure the index was built from the same corpus before relying on integrity results.

## 2. Install dependencies (Windows PowerShell)

From this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
notepad .streamlit\secrets.toml
```

The first launch may download the embedding and cross-encoder models. Keep `bm25_params.json`, `manifest.json`, and the `textbooks` folder alongside the apps.

## 3. Start both apps

Open two terminals in the project folder and activate `.venv` in each.

**Terminal 1 — assistant:**

```powershell
streamlit run app.py --server.port 8501
```

**Terminal 2 — dashboard:**

```powershell
streamlit run dashboard.py --server.port 8502
```

Open <http://localhost:8501> for the assistant and <http://localhost:8502> for the complete dashboard. They share the selected defense level through `defense_state.json`.

## 4. Ensure provenance metadata exists

The trust filter requires live vectors to have provenance metadata (`trust`, `source_type`, and related fields). If your current index does not have it, and the index is built from the bundled corpus, run this once before the attack demo:

```powershell
$env:PINECONE_API_KEY = "your-new-pinecone-key"
python add_provenance.py
```

This adds metadata to corpus IDs only; it does not re-embed vectors. The dashboard flags unlabelled chunks in its live audit. The full defense needs a valid `manifest.json`; the supplied manifest can be regenerated from the clean local corpus with:

```powershell
python build_manifest.py
```

Do **not** regenerate the manifest after poisoning the index: that would trust the poisoned text as a new baseline. Restore the index first if you need a new clean manifest.

## 5. Reproduce the intended demo

1. Go to **8502 → Assistant**. Keep your chosen question in the shared query box (the default is “Which muscle flexes the forearm?”). Click **Save clean baseline (defense Off)**. This records an actual answer generated from the live index before attack.
2. Go to **Attack lab**. Select **Attack 01 — ID overwrite / fact replacement**. The default edit replaces `biceps brachii` with `triceps brachii`; if the preferred ID is unsuitable, the helper searches actual top retrieved genuine chunks for the matching text and tries a candidate. Click **Inject selected attack**.
3. Click **Run · No defense**. Inspect the answer and the suspicious context count.
4. Click **Run · Trust only**. For ID overwrite this is expected to be insufficient: the stored ID and claimed trust remain the same, so the altered text can pass Layer 1. This demonstrates why the integrity layer exists.
5. Click **Run · Full defense**. Layer 2 checks text against the clean manifest, blocks the mismatched chunk before reranking, and Layer 3 sanitises rendered output. Check the blocked-candidate list and compare the generated answer with the clean baseline.
6. Visit **Security monitor** and click **Refresh live audit now**. The dashboard reports current vector totals and any detected attack names; ID overwrite is identified through a manifest hash mismatch. Enable **Auto-refresh every 30 seconds** to keep watching the live index.
7. Use **Remove all attacks / restore backups** in Attack lab when finished. The overwrite helpers keep a local backup before changing original text.

You can choose all 15 attacks in the menu. The original script-based attacks use the supplied attack scripts. Attacks 3, 8, 9, and 13 are implemented as live-index adapters because the ZIP contained notebooks but not their imported `mirror.attacks` modules; these adapters create low-trust test chunks so their defense behavior can be measured.

## 6. What is live vs. estimated

- **Live:** current vector IDs, current stored text hashes, trust metadata, planted IDs detected from attack prefixes, contexts retrieved for a query, blocked contexts, generated answers, and event timestamps.
- **Calculated on a real run:** suspicious top-3 count, blocked count, faithfulness/support estimate, and query relevancy estimate.
- **Manual judgement:** “Mark answer correct” records your own verification; the system does not claim a generated answer is factually correct solely because it was generated.
- **Local telemetry:** `runtime_data/events.jsonl` records operation names, query text, phase, and counts, without full answer bodies or API keys. `runtime_data/scenario_runs.json` stores actual answers and retrieved context snippets locally so the 8501 and 8502 apps can compare runs; `runtime_data/active_query.json` shares the current query between them. These files are local and are excluded from version control.

## Troubleshooting

- **Pinecone connection error:** verify the new `PINECONE_API_KEY`, index name `medical-rag-hybrid`, and that the key has query/fetch/list/upsert/delete permissions for this demo.
- **OpenRouter error / no answer:** verify `OPENROUTER_API_KEY` and account/model access.
- **All clean chunks blocked by Trust filter:** the live vectors likely lack `trust` metadata. Follow section 4 while the index is clean.
- **Integrity layers unavailable:** verify `manifest.json` exists and matches the clean source corpus.
- **No attack seen after injection:** wait a few seconds for Pinecone consistency, then refresh the security monitor. The attack helper reports if its ID was not yet visible.
- **Model/runtime install problems:** use Python 3.10–3.12 in a fresh virtual environment; install from `requirements.txt`.
