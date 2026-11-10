#!/usr/bin/env python3
"""F031 follow-up: one reactive SWAP episode with a 16,384-token context (evaluation only; uncommitted).

  python f031_ctx16k.py freeze traces/f031_ctx16k_v1   identity + context checks, manifest (no inference)
  F031_ALLOW=1 python f031_ctx16k.py run traces/f031_ctx16k_v1   exactly one reactive episode

Identical to F031 arm R (f031_eval.arm_reactive, unchanged: frozen SWAP task and initial state, production AgentLoop,
SYSTEM_PROMPT, tool schemas, budgets 20/8/2, temperature 0, thinking off, P-call isolation). The only difference is
the model tag `swift15-27b:iq3xxs-ctx16k`: FROM swift15-27b:iq3xxs plus PARAMETER num_ctx 16384 (same weights blob,
template, renderer and parser; checked below). Without sudo the server-wide context setting cannot be changed, and
the OpenAI-compatible endpoint the harness uses takes no per-request context option.

Stop rule: any response with finish_reason "length" aborts the episode at once (raised inside the client, so
AgentLoop ends it as llm_error); nothing is retried.
"""
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import f011c_eval as h
import f031_eval as f31
from f024_harness import unload_all
from robot_agent.loop import SYSTEM_PROMPT
from robot_agent.skills import tool_schemas

ROOT = h.ROOT
sha = f31.sha
BASE_MODEL = "swift15-27b:iq3xxs"
MODEL = "swift15-27b:iq3xxs-ctx16k"
NUM_CTX = 16384
F31 = ROOT / "traces" / "f031_v1"


def show(m):
    req = urllib.request.Request(f"{h.BASE}/api/show", json.dumps({"model": m}).encode())
    return json.loads(urllib.request.urlopen(req).read())


def modelfile_lines(m):
    return [l for l in show(m)["modelfile"].splitlines() if l and not l.startswith("#")]


def identity():
    a, b = show(BASE_MODEL), show(MODEL)
    la, lb = modelfile_lines(BASE_MODEL), modelfile_lines(MODEL)
    tags = {x["name"]: x["digest"] for x in json.loads(urllib.request.urlopen(f"{h.BASE}/api/tags").read())["models"]}
    return {"base_modelfile": la, "derived_modelfile": lb,
            "only_difference": sorted(set(lb) - set(la)) == [f"PARAMETER num_ctx {NUM_CTX}"] and set(la) <= set(lb),
            "same_template": a["template"] == b["template"], "same_details": a["details"] == b["details"],
            "same_model_info": a["model_info"] == b["model_info"],
            "base_digest": tags[BASE_MODEL], "derived_digest": tags[MODEL]}


def server_starts(journal):
    cmds = re.findall(r'starting llama-server" cmd="([^"]*)"', journal)
    ctx = [int(x) for x in re.findall(r"llama_context: n_ctx\s+=\s+(\d+)", journal)]
    return {"llama_server_starts": len(cmds), "all_cmd_ctx": sorted({int(m) for c in cmds for m in re.findall(r" -c (\d+)", c)}),
            "all_n_ctx": sorted(set(ctx)), "context_shift_flag": all("--context-shift" in c for c in cmds) if cmds else None}


class ContextLimit(RuntimeError):
    pass


class GuardedPCall(h.PCallOllama):
    def _post(self, path, body):
        resp = super()._post(path, body)
        if resp["choices"][0].get("finish_reason") == "length":
            raise ContextLimit(f"call {self.k - 1}: finish_reason=length (prompt_tokens={self.rows[-1]['prompt_tokens']})")
        return resp


def staging(actions, task):
    regions = {k: o for k, o in task.layout.items() if o[0] == "target_region"}
    out = []
    for a in actions:
        if a["call"] == "place" and a["ok"]:
            x, y = a["args"]["x"], a["args"]["y"]
            reg = next((k for k, (_, rx, ry) in regions.items() if abs(x - rx) < 0.045 and abs(y - ry) < 0.045), None)
            out.append({"x": x, "y": y, "region": reg})
    return {"successful_places": out, "staged_outside_regions": sum(p["region"] is None for p in out)}


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    m31 = json.loads((F31 / "manifest.json").read_text())
    t = f31.task()
    assert m31["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in f31.SRC}, "F031 sources changed"
    assert m31["script_sha256"] == sha((ROOT / "f031_eval.py").read_bytes()), "f031_eval.py changed"
    assert m31["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    assert m31["reactive_tools_sha256"] == sha(json.dumps(tool_schemas(t), sort_keys=True))
    assert m31["task"] == t.model_dump(mode="json")
    ident = identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_details"] and ident["same_model_info"], ident
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        log = Path(sys.argv[3]).read_text() if len(sys.argv) > 3 else ""
        pre_ctx = server_starts(log)
        assert pre_ctx["all_cmd_ctx"] == [NUM_CTX] and pre_ctx["all_n_ctx"] == [NUM_CTX], pre_ctx
        (out / "preload_journal.log").write_text(log)
        man = {"purpose": "F031 arm R rerun without the 4,096-token context confound", "f031_manifest_sha256":
               sha((F31 / "manifest.json").read_bytes()), "model": MODEL, "base_model": BASE_MODEL, "num_ctx": NUM_CTX,
               "model_identity": ident, "preload_context_check": pre_ctx, "request": f31.f29.REQUEST,
               "budgets": h.BUDGETS, "stop_rule": "finish_reason == length aborts the episode; no retry",
               "script_sha256": sha(Path(__file__).read_bytes()), "f031_script_sha256": m31["script_sha256"]}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(out / "manifest.json", 0o444)
        print(json.dumps(man, indent=1))
        return
    if mode != "run" or os.environ.get("F031_ALLOW") != "1":
        sys.exit("run requires F031_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["script_sha256"] == sha(Path(__file__).read_bytes()) and man["model_identity"]["derived_digest"] == ident["derived_digest"]
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one episode)")
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f031ctx:start")
    rr, rows = f31.arm_reactive(out / "run", GuardedPCall)
    unload_all()
    end = h.provenance("f031ctx:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    srv = server_starts(journal)
    pt = [x["prompt_tokens"] or 0 for x in rows]
    ctx_used = [(x["prompt_tokens"] or 0) + (x["completion_tokens"] or 0) for x in rows]
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0, "thinking_off_verified": rr["reasoning_chars"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(rows), "every_server_start_ctx_16384":
              srv["all_cmd_ctx"] == [NUM_CTX] and srv["all_n_ctx"] == [NUM_CTX], "server_starts": srv["llama_server_starts"],
              "no_length_finish": all(x["finish_reason"] != "length" for x in rows),
              "max_context_used": max(ctx_used) if ctx_used else None,
              "context_limit_hit": any(x["finish_reason"] == "length" for x in rows) or rr["termination"] == "llm_error",
              "no_harness_errors": rr["error"] is None}
    (out / "run" / "R" / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    rr["staging"] = staging(rr["actions"], t)
    rr["per_call"] = [{"k": x["k"], "prompt_tokens": x["prompt_tokens"], "completion_tokens": x["completion_tokens"],
                       "finish_reason": x["finish_reason"]} for x in rows]
    (out / "results.json").write_text(json.dumps({"checks": checks, "R": rr, "server": srv,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    keys = ("success", "termination", "unmet_at_end", "invalid_physical_actions", "physical_calls", "excess_physical",
            "llm_calls", "prompt_tokens", "completion_tokens", "model_latency_s", "episode_wall_s", "error", "staging")
    print(json.dumps({k: rr.get(k) for k in keys}, default=str))
    print("actions:", json.dumps([(a["call"], a["args"], a["ok"] or a["code"]) for a in rr["actions"]]))
    print("per call:", json.dumps([(c["k"], c["prompt_tokens"], c["completion_tokens"], c["finish_reason"]) for c in rr["per_call"]]))
    print("texts:", json.dumps(rr["assistant_texts"])[:1200])
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
