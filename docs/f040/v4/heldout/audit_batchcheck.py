import json, hashlib, sys, collections
from pathlib import Path
out = Path("/home/jonathan/workspace/robot_policy/robot-agent/traces/f040_bench_v4")
pin = json.loads((out/"heldout_inputs.json").read_bytes())
assert hashlib.sha256((out/"heldout_inputs.json").read_bytes()).hexdigest() == "ec96ebc11e6b9950547ab7afb1d7ac2f5bcacd801181799fe9eaa20a03c07378"
assert hashlib.sha256((out/"instances.json").read_bytes()).hexdigest() == "d453a2af66dfaec6a3a056b6b77908aa61f55f67cb6659ffe50c33f25d86a167"
rd = out/"heldout"/"results"; R = {f.stem: json.loads(f.read_text()) for f in sorted(rd.glob("*.json"))}
led = [json.loads(l) for l in (out/"heldout"/"attempts.jsonl").read_text().splitlines()]
starts = collections.Counter(e["job"] for e in led if e["event"] == "request_start")
ends = collections.Counter(e["job"] for e in led if e["event"] == "request_end")
errs = [e for e in led if e["event"] == "request_end" and e.get("status") != "ok"]
prob = []
for k, r in R.items():
    if r["input_sha256"] != pin["messages"][k]["sha256"]: prob.append((k, "input sha"))
    if len(r["rows"]) != starts[r["id"]] or starts[r["id"]] != ends[r["id"]]: prob.append((k, "ledger rows", len(r["rows"]), starts[r["id"]], ends[r["id"]]))
    if r["llm"]["calls"] > pin["calls_per_episode_cap"]: prob.append((k, "per-episode cap"))
    if r["leaks"]: prob.append((k, "leaks", r["leaks"]))
    if r["category"] == "infrastructure" or r["error"] or r["llm_errors"]: prob.append((k, "infra", r["category"], r["error"], r["llm_errors"]))
    if r["physical_rejections"] or r["verify_failures"]: prob.append((k, "physical", r["physical_rejections"], r["verify_failures"]))
    if any(row["finish_reason"] != "stop" or (row.get("reasoning") or "") for row in r["rows"]): prob.append((k, "finish/thinking"))
    if {row.get("timeout_s") for row in r["rows"]} - {600}: prob.append((k, "timeout"))
B = sorted((out/"heldout"/"batches").glob("batch_*.json"), key=lambda p: int(p.stem.split("_")[1]))
bj = [json.loads(p.read_text()) for p in B]
for b in bj:
    flags = {k: b[k] for k in ("journal_matches_ledger", "journal_no_foreign_requests", "model_digest_unchanged", "every_model_start_ctx_16384",
                               "no_length_finish", "thinking_off_verified", "source_unchanged") if b[k] is not True}
    if b["abort"] or b["isolation_violations"] or b["journal_truncations"] or flags or b["timeout_s"] not in ([600], []):
        prob.append(("batch", b["batch"], b["abort"], b["isolation_violations"], b["journal_truncations"], flags, b["timeout_s"]))
print("records", len(R), "ledger starts", sum(starts.values()), "ends", sum(ends.values()), "errors", len(errs), "budget", pin["call_budget"])
print("batches", [(b["batch"], b["jobs_ran"], b["jobs_skipped_resumed"], b["requests_started_this_batch_ledger"], b["journal_chat_requests"], b["wall_s"]) for b in bj])
print("categories", collections.Counter(r["category"] for r in R.values()))
print("non-success", [(k, r["category"]) for k, r in R.items() if r["category"] != "success"])
print("PROBLEMS", prob if prob else "none")
