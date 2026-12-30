#!/usr/bin/env python3
"""AG010: finalize a run whose process was terminated at its acquisition deadline (infrastructure deviation).

The frozen harness checks the three-hour wall limit only between model turns, and the automatic regression check runs
inside a turn without a time limit, so a run could overrun its deadline while blocked in an evaluation. Such a run is
terminated by the operator at the deadline. Its saved versions (every program file written before the termination)
are then frozen, selected on the private instances and evaluated on the reserve instances exactly as ag010_coder
does, by the same code. Nothing is synthesized here and no model is called.

  uv run python ag010_finalize.py <run_dir> family=retrieval procedure=docs/agent_ag010/procedure_p1.json reason="..." """
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag006_coder as C6  # noqa: E402
import ag010_coder as C10  # noqa: E402


class Finished:
    """Stands where the development server stood: only its request counts are needed after the conversation."""

    def __init__(self, log):
        rows = [json.loads(x) for x in open(log)]
        self.calls = len(rows)
        self.skill_executions = sum(1 for r in rows if (r.get("req") or {}).get("cmd") == "execute_action")

    def call(self, *a, **k):
        raise RuntimeError("the development server of a terminated run is closed")

    def close(self):
        pass


def main(run_dir, family, procedure, reason, ledger=str(ROOT / "traces/campaign/ledger.json"), experiment="AG010"):
    d = Path(run_dir)
    if (d / "synthesis.json").exists():
        sys.exit("this run already has a synthesis record")
    proc = json.loads(Path(procedure).read_text())
    pr, sel, res = C10.configure(family)
    T = [json.loads(x) for x in open(d / "transcript.jsonl")]
    turns = [e for e in T if e.get("kind") == "assistant"]
    usage = {k: sum(int((e.get("usage") or {}).get(k, 0)) for e in turns) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
    cost, cum, saves, counts = round(sum(float(e.get("cost_usd") or 0.0) for e in turns), 4), 0.0, [], {}
    for e in turns:
        cum += float(e.get("cost_usd") or 0.0)
        for tc in e.get("tool_calls") or []:
            counts[tc.get("name")] = counts.get(tc.get("name"), 0) + 1
            if tc.get("name") == "save_program":
                saves.append((e["turn"], e["t"], round(cum, 4), tc.get("input") or tc.get("args") or {}))
    files = sorted((d / "programs").glob("v*.py"), key=lambda p: int(p.stem[1:]))
    syn = C10.Synthesis(d, Finished(d / "server.jsonl"), proc, family, sel, res, model_step=lambda *a: None)
    for i, f in enumerate(files):
        code = f.read_text()
        turn, t, c, args = saves[i] if i < len(saves) else (None, None, None, {})
        if i < len(saves) and str(args.get("code", "")) != code:
            sys.exit(f"{f.name} does not match the code of the corresponding save_program call")
        parent = args.get("parent")
        syn.versions.append({"version": i + 1, "parent": parent if isinstance(parent, int) and not isinstance(parent, bool) and 1 <= parent < i + 1 else None, "hypothesis": str(args.get("hypothesis", ""))[:400], "sha256": hashlib.sha256(code.encode()).hexdigest(),
                             "note": str(args.get("note", ""))[:200], "at_s": t, "turn": turn, "lines": code.count("\n") + 1, "simulator_requests_at_save": None, "cost_usd_at_save": c, "tests": []})
    out = {"mode": "autonomous", "end": reason, "model": syn.cfg["model"], "effort": syn.cfg["effort"], "turns": len(turns), "usage": usage, "estimated_cost_usd": cost, "cost_is": "estimate from token usage and list prices, summed from the transcript; not a billed amount",
           "wall_s": T[-1]["t"], "tool_calls": counts, "versions": syn.versions, "final_program": f"programs/v{len(files)}.py" if files else None, "final_sha256": syn.versions[-1]["sha256"] if files else None, "limits": syn.cfg,
           "terminated_by_operator": True, "finalized_by": "ag010_finalize.py (same selection and reserve code as ag010_coder.py)"}
    out = syn.finalize(out)
    C6.C5.record_cost(ledger, f"{experiment} synthesis ({family}, {proc.get('name')}; terminated at the deadline)", cost, str(d), out)
    print(json.dumps({k: out.get(k) for k in ("end", "turns", "estimated_cost_usd", "simulator_requests", "final_program", "registrable", "reserve", "isolation")}, indent=1, default=str))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) != 1 or not {"family", "procedure", "reason"} <= set(kw):
        sys.exit(__doc__)
    main(a[0], **kw)
