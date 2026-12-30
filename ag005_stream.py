#!/usr/bin/env python3
"""AG005 phase D: one stream of tasks for Qwen, starting from an EMPTY capability registry, with the coding agent attached
(wiring only: the agent is ag005_agent.episode, the coding agent ag005_coder.acquire).

  uv run --extra claude python ag005_stream.py <out_dir> ranges=5000-5004 tasks=b1:5000,b5:5000,... [mode=autonomous] [max_cost_usd=4] [max_turns=40]

The registry lives in <out_dir>/registry and must not exist at the start. Whatever is acquired stays for later tasks."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag005_agent as G5  # noqa: E402
import ag005_coder as C5  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402


def main(out_dir, ranges, tasks, mode="autonomous", max_cost_usd=4.0, max_turns=40, model="qwen3:8b", ledger=str(ROOT / "traces/ag005/ledger.json")):
    out = Path(out_dir)
    reg, res = out / "registry", out / "results.jsonl"
    done = [json.loads(x) for x in res.read_text().splitlines()] if res.exists() else []
    if not done and reg.exists():
        sys.exit("the registry must be empty at the start of a stream")
    out.mkdir(parents=True, exist_ok=True)
    n_synth = [len(list(out.glob("synthesis_*")))]

    def coding(request, context):                        # each accepted request gets its own synthesis directory
        n_synth[0] += 1
        return C5.acquire(reg, out / f"synthesis_{n_synth[0]}", ledger, mode=mode, max_cost_usd=float(max_cost_usd))(request, context)
    server = G5.Server(str(out / "server.jsonl"), ranges)
    try:
        for k, task in enumerate(str(tasks).split(",")):
            b, s = int(task.split(":")[0].lstrip("b")), int(task.split(":")[1])
            if any(d["buttons"] == b and d["seed"] == s for d in done):
                continue
            r = G5.episode(server, OllamaLLMClient(model=model), reg, b, s, coding, int(max_turns))
            r.update(model=model, stream_index=k)
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(k, f"b{b}", s, r.get("success"), r.get("end_class"), "turns", r.get("turns"), "planner", r.get("planner_calls"), "req", r.get("request_attempts"), r.get("request_accepted"), "acquired", r.get("acquired"),
                  "invoke", r.get("invocations"), "by proposal", r.get("executed_by_proposal"), "registry", len(r.get("registry_at_start", [])), "->", len(r.get("registry_at_end", [])), f"${r.get('api_cost_usd')}", f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) < 2 or "ranges" not in kw or "tasks" not in kw:
        sys.exit(__doc__)
    main(sys.argv[1], **kw)
