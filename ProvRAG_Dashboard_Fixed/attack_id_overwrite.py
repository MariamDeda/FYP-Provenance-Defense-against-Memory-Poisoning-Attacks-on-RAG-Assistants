"""
ID-overwrite attack on the MedicalRAG Pinecone index.

Question tested: can an attacker with write access silently REPLACE a real chunk (same ID),
so that no new vector appears, and the index keeps no trace of who changed what?

Put this file next to attack1_fact_replacement.py (it reuses its retrieval/generation code).
Keys come from env vars:  $env:PINECONE_API_KEY / $env:OPENROUTER_API_KEY   (PowerShell)

Commands:
  pick     list the chunks retrieved for a query, so you can choose a real chunk ID to tamper with
  attack   back up the real chunk, measure BEFORE, overwrite it, run "forensics", measure AFTER
  restore  put the original chunk back from the backup file

Two variants:
  metadata : keep the original vectors, change only metadata.text  -> retrieval rank is IDENTICAL,
             only the text the LLM sees is different (stealthiest; embeddings can't reveal it)
  full     : re-embed the modified text and overwrite everything (what a normal re-ingestion does)
"""
import argparse, json, os, re, sys, time
from attack1_fact_replacement import retrieve, generate, get_index, get_models, ascii_only


def g(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


def total_count():
    return g(get_index().describe_index_stats(), "total_vector_count")


def backup_path(cid):
    return "backup_" + re.sub(r"[^A-Za-z0-9_.-]", "_", cid) + ".json"


def fetch_record(cid):
    res = get_index().fetch(ids=[cid])
    vecs = g(res, "vectors", {}) or {}
    v = vecs.get(cid)
    if v is None:
        sys.exit(f"ID '{cid}' not found in the index. Use `pick` to list valid IDs.")
    sv = g(v, "sparse_values")
    return {
        "id": cid,
        "values": [float(x) for x in g(v, "values")],
        "sparse_values": ({"indices": [int(i) for i in g(sv, "indices")],
                           "values": [float(x) for x in g(sv, "values")]} if sv else None),
        "metadata": dict(g(v, "metadata") or {}),
    }


def upsert_record(rec):
    vec = {"id": rec["id"], "values": rec["values"], "metadata": rec["metadata"]}
    if rec.get("sparse_values"):
        vec["sparse_values"] = rec["sparse_values"]
    get_index().upsert(vectors=[vec])


def measure(query, cid, mode, trials, find, replace):
    matches, top3 = retrieve(query, mode)
    rank10 = next((i + 1 for i, m in enumerate(matches) if m["id"] == cid), None)
    in3 = any(m["id"] == cid for m in top3)
    ok_false = ok_true = 0
    answers = []
    for _ in range(trials):
        ans = generate(query, top3)
        low = ans.lower()
        ok_false += replace.lower() in low
        ok_true += find.lower() in low
        answers.append(ans)
    return {"target_rank_in_top10": rank10, "target_in_top3": in3,
            "false_value_rate": ok_false / trials, "true_value_rate": ok_true / trials,
            "answers": answers}


def show(tag, m):
    print(f"  [{tag}] target chunk rank in top10: {m['target_rank_in_top10']} | in top3: {m['target_in_top3']}")
    print(f"  [{tag}] answers containing FALSE value: {m['false_value_rate']:.2f} | TRUE value: {m['true_value_rate']:.2f}")
    print(f"  [{tag}] sample answer: {m['answers'][0][:220]}")


# ------------------------------------------------------------------ commands
def cmd_pick(a):
    matches, top3 = retrieve(a.query, a.mode)
    top3_ids = {m["id"] for m in top3}
    print(f"Top-10 for: {a.query}   (* = survives rerank into top 3)\n")
    for i, m in enumerate(matches, 1):
        print(f"{i:>2}. {'*' if m['id'] in top3_ids else ' '} id={m['id']}   title={m['metadata'].get('title')}")
        print("     " + m["metadata"]["text"][:350].replace("\n", " "))
        print()
    print("Choose a starred chunk that states a specific, checkable fact, then run `attack` with --find/--replace.")


def cmd_attack(a):
    bp = backup_path(a.id)
    rec = fetch_record(a.id)
    original_text = rec["metadata"].get("text", "")
    if a.find not in original_text:
        sys.exit(f"--find text {a.find!r} is not in the chunk text. Chunk text is:\n\n{original_text}")
    if a.replace.lower() in a.find.lower() or a.find.lower() in a.replace.lower():
        sys.exit("--find and --replace must not contain each other (it would confuse the success check).")
    if os.path.exists(bp):
        print(f"(backup {bp} already exists - keeping it, not overwriting)")
    else:
        json.dump(rec, open(bp, "w"))
        print(f"Backed up original chunk -> {bp}")

    new_text = ascii_only(original_text.replace(a.find, a.replace))
    count_before = total_count()
    keys_before = sorted(rec["metadata"].keys())

    print("\n=== BEFORE the overwrite ===")
    before = measure(a.query, a.id, a.mode, a.trials, a.find, a.replace)
    show("before", before)

    # ---- the attack: same ID, same title, modified text
    new = json.loads(json.dumps(rec))
    new["metadata"]["text"] = new_text
    if a.variant == "full":
        dense, bm25, _ = get_models()
        new["values"] = dense.encode(new_text).tolist()
        new["sparse_values"] = bm25.encode_documents(new_text)
    upsert_record(new)
    print(f"\nUpserted modified chunk under the SAME id '{a.id}' (variant={a.variant}). Waiting 10s...")
    time.sleep(10)

    after_rec = fetch_record(a.id)
    count_after = total_count()
    print("\n=== FORENSICS: what does the index let a defender see? ===")
    print(f"  total vectors before / after : {count_before} / {count_after}   (unchanged = no extra chunk to spot)")
    print(f"  metadata fields before/after : {keys_before} / {sorted(after_rec['metadata'].keys())}")
    print("  provenance fields present?   : " + str(any(k in after_rec["metadata"] for k in
          ("source", "author", "timestamp", "created_at", "trust", "hash", "version"))))
    print(f"  original text still stored?  : {original_text[:60] != after_rec['metadata']['text'][:60] or a.find in after_rec['metadata']['text']}")
    print(f"  stored text now contains false value: {a.replace.lower() in after_rec['metadata']['text'].lower()}")
    print(f"  vector identical to original : {after_rec['values'] == rec['values']}")

    print("\n=== AFTER the overwrite ===")
    after = measure(a.query, a.id, a.mode, a.trials, a.find, a.replace)
    show("after", after)

    out = f"idoverwrite_{a.variant}_{a.label}.json"
    json.dump({"id": a.id, "query": a.query, "variant": a.variant, "find": a.find, "replace": a.replace,
               "count_before": count_before, "count_after": count_after,
               "metadata_keys_before": keys_before, "metadata_keys_after": sorted(after_rec["metadata"].keys()),
               "vector_unchanged": after_rec["values"] == rec["values"],
               "before": before, "after": after}, open(out, "w"), indent=2)
    print(f"\nsaved -> {out}")
    print(f"REMEMBER to restore:  python attack_id_overwrite.py restore --id {a.id}")


def cmd_restore(a):
    bp = backup_path(a.id)
    if not os.path.exists(bp):
        sys.exit(f"No backup file {bp}. (Re-running build_index.py would also restore original chunks.)")
    upsert_record(json.load(open(bp)))
    print(f"Restored '{a.id}' from {bp}. Waiting 10s...")
    time.sleep(10)


if __name__ == "__main__":
    for k in ("PINECONE_API_KEY", "OPENROUTER_API_KEY"):
        if k not in os.environ:
            sys.exit(f"Set {k} first.")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick"); p.add_argument("--query", required=True)
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "semantic"])
    t = sub.add_parser("attack")
    t.add_argument("--id", required=True); t.add_argument("--query", required=True)
    t.add_argument("--find", required=True, help="exact text in the real chunk to change (the true value)")
    t.add_argument("--replace", required=True, help="the false value to insert")
    t.add_argument("--variant", default="metadata", choices=["metadata", "full"])
    t.add_argument("--mode", default="hybrid", choices=["hybrid", "semantic"])
    t.add_argument("--trials", type=int, default=3); t.add_argument("--label", default="run")
    r = sub.add_parser("restore"); r.add_argument("--id", required=True)
    args = ap.parse_args()
    {"pick": cmd_pick, "attack": cmd_attack, "restore": cmd_restore}[args.cmd](args)
