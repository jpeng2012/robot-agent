#!/usr/bin/env python3
"""F024 warm-model latency check (one minimal pass; F024_ALLOW=1).

For each model: unload everything, load the model once, then replay the exact recorded request bytes of episode E01
(traces/f024_harness_v1/run/arms/<arm>/E01/requests/t*.json, in order) without unloading between calls. Latency is
compared with the recorded cold (P-call isolation: unload before every call) latencies of the same requests. Tool calls
in the warm responses are compared with the recorded ones (temperature 0). No new tasks, no env, no matrix change.
Note: consecutive requests share a prompt prefix, so a warm server may reuse its KV cache (as in normal warm use).
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import f011c_eval as h
from f024_harness import MODELS, unload_all

OUT = Path(__file__).parent / "traces" / "f024_harness_v1"
EP = "E01"


def calls_of(resp):
    m = resp["choices"][0]["message"]
    return [(c["function"]["name"], json.loads(c["function"].get("arguments") or "{}")) for c in m.get("tool_calls") or []]


def main():
    if os.environ.get("F024_ALLOW") != "1":
        sys.exit("set F024_ALLOW=1")
    path = OUT / "warm_latency.json"
    if path.exists():
        sys.exit(f"{path} exists")
    res = {}
    for model, arm in MODELS.items():
        d = OUT / "run" / "arms" / arm / EP
        cold = [json.loads(l) for l in (d / "calls.jsonl").read_text().splitlines()]
        unload_all()
        t0 = time.perf_counter()
        h.http("/api/generate", json.dumps({"model": model, "prompt": "", "keep_alive": "10m"}).encode())
        load_s = time.perf_counter() - t0
        rows = []
        for i, c in enumerate(cold):
            data = (d / "requests" / f"t{i:02d}.json").read_bytes()
            assert h.sha(data) == c["request_sha256"]
            req = urllib.request.Request(h.BASE + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
            t = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read())
            warm_s = time.perf_counter() - t
            rec = json.loads((d / "responses" / f"t{i:02d}.json").read_text())
            rows.append({"k": i, "cold_s": c["request_s"], "warm_s": round(warm_s, 3),
                         "same_tool_calls": calls_of(resp) == calls_of(rec), "warm_calls": calls_of(resp),
                         "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens"),
                         "completion_tokens": (resp.get("usage") or {}).get("completion_tokens")})
        unload_all()
        res[arm] = {"model": model, "episode": EP, "load_s": round(load_s, 2), "rows": rows,
                    "cold_total_s": round(sum(r["cold_s"] for r in rows), 2), "warm_total_s": round(sum(r["warm_s"] for r in rows), 2),
                    "warm_mean_s": round(sum(r["warm_s"] for r in rows) / len(rows), 2),
                    "all_same_tool_calls": all(r["same_tool_calls"] for r in rows)}
        print(arm, {k: v for k, v in res[arm].items() if k != "rows"}, flush=True)
    b, c = res["baseline"], res["candidate"]
    res["ratio_warm_candidate_over_baseline_per_call"] = round(c["warm_mean_s"] / b["warm_mean_s"], 2)
    path.write_text(json.dumps(res, indent=1))
    print("warm per-call ratio (Swift/Qwen):", res["ratio_warm_candidate_over_baseline_per_call"])


if __name__ == "__main__":
    main()
