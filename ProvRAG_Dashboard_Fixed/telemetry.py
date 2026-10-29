"""Local event log and cross-port experiment state shared by the 8501/8502 Streamlit apps."""
from __future__ import annotations
import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.join(HERE, "runtime_data")
EVENTS_PATH = os.path.join(RUNTIME_DIR, "events.jsonl")
SCENARIOS_PATH = os.path.join(RUNTIME_DIR, "scenario_runs.json")
ACTIVE_QUERY_PATH = os.path.join(RUNTIME_DIR, "active_query.json")


def _ensure_dir():
    os.makedirs(RUNTIME_DIR, exist_ok=True)


def log_event(event: str, **fields):
    _ensure_dir()
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    # Keep credentials and generated answer bodies out of the event log.
    safe = {k: v for k, v in row.items() if not any(s in k.lower() for s in ("key", "secret", "token", "answer_body"))}
    with open(EVENTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(safe, ensure_ascii=True, default=str) + "\n")


def read_events(limit=250):
    try:
        with open(EVENTS_PATH, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return rows[-limit:]
    except (OSError, json.JSONDecodeError):
        return []


def save_active_query(query: str):
    _ensure_dir()
    tmp = ACTIVE_QUERY_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"query": str(query), "updated_at": datetime.now(timezone.utc).isoformat()}, f)
    os.replace(tmp, ACTIVE_QUERY_PATH)


def load_active_query():
    try:
        with open(ACTIVE_QUERY_PATH, encoding="utf-8") as f:
            row = json.load(f)
        return str(row.get("query", "")).strip() or None
    except (OSError, json.JSONDecodeError):
        return None


def _load_scenarios():
    try:
        with open(SCENARIOS_PATH, encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def read_scenario_results(query: str):
    key = hashlib.sha256(str(query).strip().encode("utf-8")).hexdigest()
    doc = _load_scenarios()
    entry = doc.get(key, {})
    if entry.get("query") != str(query).strip():
        return {}
    runs = entry.get("runs", {})
    return runs if isinstance(runs, dict) else {}


def save_scenario_result(phase: str, result: dict):
    """Persist phase outputs locally so the apps on 8501 and 8502 compare the same runs."""
    query = str(result.get("query", "")).strip()
    if not query:
        return
    _ensure_dir()
    key = hashlib.sha256(query.encode("utf-8")).hexdigest()
    doc = _load_scenarios()
    entry = doc.setdefault(key, {"query": query, "runs": {}})
    entry["query"] = query
    entry.setdefault("runs", {})[phase] = result
    entry["updated_at"] = datetime.now(timezone.utc).isoformat()
    # Bound local history to 40 distinct queries, while retaining every phase for each query.
    if len(doc) > 40:
        ordered = sorted(doc.items(), key=lambda item: item[1].get("updated_at", ""), reverse=True)
        doc = dict(ordered[:40])
    tmp = SCENARIOS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=True, default=str)
    os.replace(tmp, SCENARIOS_PATH)
