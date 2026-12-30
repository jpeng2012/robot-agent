#!/usr/bin/env python3
"""AG006 cumulative stream: mixed tasks of two families for Qwen, starting from a registry that holds only the capability
acquired in AG005, with the coding agent attached (wiring only: ag006_agent.episode and ag006_coder.acquire).

  uv run --extra claude python ag006_stream.py <out_dir> ranges=8000-8003 tasks=stickbutton:5:8000,... start_registry=<dir> [condition=memory] [max_cost_usd=5] [max_turns=40] [experiment=AG006]"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag006_agent as G6  # noqa: E402
import ag006_budget  # noqa: E402
import ag006_coder as C6  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402


def main(out_dir, ranges, tasks, start_registry, condition="memory", max_cost_usd=5.0, max_turns=40, model="qwen3:8b", experiment="AG006", ledger=str(ROOT / "traces/campaign/ledger.json")):
    out = Path(out_dir)
    reg, res = out / "registry", out / "results.jsonl"
    done = [json.loads(x) for x in res.read_text().splitlines()] if res.exists() else []
    if not done:
        if reg.exists():
            sys.exit("the stream's registry must not exist at the start")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(start_registry, reg)                       # the earlier capability, byte for byte
    n = [len(list(out.glob("synthesis_*")))]

    def coding(request, context):
        ag006_budget.authorize(experiment, float(max_cost_usd), ledger)          # refuses to start a synthesis that does not fit
        n[0] += 1
        run = C6.acquire(reg, out / f"synthesis_{n[0]}", ledger, condition=condition, max_cost_usd=float(max_cost_usd))
        res_ = run(request, context)
        return res_
    server = G6.Server(str(out / "server.jsonl"), ranges)
    try:
        for k, (fam, size, seed) in enumerate(G6.parse_tasks(tasks)):
            if any(d["family"] == fam and d["size"] == size and d["seed"] == seed for d in done):
                continue
            r = G6.episode(server, OllamaLLMClient(model=model), reg, fam, size, seed, coding, int(max_turns))
            r.update(model=model, stream_index=k)
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(k, fam, size, seed, r.get("success"), r.get("end_class"), "turns", r.get("turns"), "planner", r.get("planner_calls"), "req", r.get("request_attempts"), r.get("request_accepted"), "acquired", r.get("acquired"),
                  "used", r.get("artifacts_used"), "wrong", r.get("wrong_family_invocations"), f"${r.get('api_cost_usd')}", f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) < 2 or not {"ranges", "tasks", "start_registry"} <= set(kw):
        sys.exit(__doc__)
    main(sys.argv[1], **kw)
