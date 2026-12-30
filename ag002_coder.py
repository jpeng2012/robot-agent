#!/usr/bin/env python3
"""AG002: corrections to AG001's synthesis harness (ag001_coder.py), as a subclass. No model call is made by importing
or testing this file; a synthesis run needs Claude credentials exactly as AG001's did.

  uv run --extra claude python ag002_coder.py synthesize <run_dir> regression=dev_00,dev_03,... [max_cost_usd=5]
  uv run python ag002_coder.py select <rows of v1.jsonl> <rows of v2.jsonl> ...        choose among already scored versions

What AG001's run showed and what changes here (the sandbox, the black box and the credentials are untouched):
  - the prompt called check_skill "free"; a check takes about 0.7 s and 6,279 of them were 58% of the run
        -> the prompt states the measured costs, and every tool result reports the budgets used so far
  - the last saved version was kept, and the run was cut off just after a regression (v3 fails a scenario v1 passed)
        -> the final program is SELECTED on a fixed development regression suite: most scenarios completed, then fewest
           monitor stops, then the EARLIER version; a later version never replaces a better earlier one silently
  - test_program could only score the last saved version            -> it takes an optional `version`
  - a run that ends at a limit was not marked                       -> synthesis.json records `complete` and why not"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag001_coder as C  # noqa: E402

COSTS = ("`check_skill` takes about 0.7 s and a reset about 7 s; `execute_skill` really runs the robot (about 8 s) and is counted against a budget of\n"
         "{max_skill_executions} executions. Simulator time is most of a run: prefer a few informative probes (bisection along a line, checks at the\n"
         "spots you actually intend to use) to dense grids, and spend executions on testing whole programs. Every tool result ends with the budgets used.")
FINAL = ("Save versions of your program with save_program as you go (you may be stopped at any time). The final program is chosen by the harness\n"
         "from ALL saved versions on a fixed set of development scenarios: the version completing the most, an earlier version on a tie. A later\n"
         "version does not replace a better earlier one, so retest what earlier versions passed after each revision (test_program takes `version`).")
OLD_COSTS = "`check_skill` is free; `execute_skill` is slow and counted against a budget of {max_skill_executions} executions. A reset\ntakes several seconds too."
OLD_FINAL = "Save versions of your program with save_program as you go (you may be stopped at any time;\nthe last saved version is what is kept), score them with test_program,"
TASK = C.TASK.replace(OLD_COSTS, COSTS).replace(OLD_FINAL, FINAL + "\nScore versions with test_program,")
assert COSTS in TASK and FINAL in TASK, "AG001's prompt changed: the replaced passages were not found"
TOOLS = [({**t, "input_schema": {**t["input_schema"], "properties": {**t["input_schema"]["properties"], "version": {"type": "integer"}}},
           "description": t["description"].replace("the last saved program", "a saved program (`version`; default the last saved)")} if t["name"] == "test_program" else
          {**t, "description": "Stop. The final program is selected by the harness from all saved versions."} if t["name"] == "finish" else t) for t in C.TOOLS]


def select(scored: dict) -> dict:
    """scored: {version: rows of the frozen runner on the same scenarios}. Most completed, then fewest monitor stops,
    then the earliest version."""
    ids = {v: sorted(r["scenario"] for r in rows) for v, rows in scored.items()}
    if len({tuple(x) for x in ids.values()}) > 1:
        raise ValueError("the versions were not scored on the same scenarios")
    table = {v: {"completed": sum(bool(r["success"]) for r in rows), "monitor_stops": sum(r.get("monitor_stops", 0) for r in rows), "of": len(rows),
                 "failed": sorted(r["scenario"] for r in rows if not r["success"])} for v, rows in scored.items()}
    best = min(table, key=lambda v: (-table[v]["completed"], table[v]["monitor_stops"], v))
    return {"selected": best, "last_saved": max(table), "last_saved_would_have_been_kept_by_ag001": True, "changed_the_outcome": best != max(table), "table": table,
            "rule": "most scenarios completed, then fewest monitor stops, then the earliest version"}


class Synthesis(C.Synthesis):
    def system(self):
        return (TASK.replace("{imports}", ", ".join(B.ALLOWED_IMPORTS)).replace("{max_skill_executions}", str(self.cfg["max_skill_executions"]))
                .replace("{max_cost_usd:.2f}", f"{self.cfg['max_cost_usd']:.2f}").replace("{max_cell_s}", str(int(self.cfg["max_cell_s"]))))

    def tool(self, name, args):
        keep, v = self.versions, args.get("version") if name == "test_program" else None
        if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= len(keep)):
            text, bad = f"No version {v!r}; saved versions: {[x['version'] for x in keep]}", True
        else:
            try:
                if v is not None:
                    self.versions = keep[:v]                   # the parent scores the last element; the dicts are shared, so the tests land on the right version
                text, bad = super().tool(name, args)
            finally:
                if v is not None:
                    self.versions = keep
        if name == "save_program" and not bad and len(self.versions) > 1:
            cur = self.versions[-1]["version"]
            passed = sorted({t["scenario"] for x in self.versions[:-1] for t in x["tests"] if t["success"]})
            text += f" Earlier versions completed {passed or 'no tested scenario'}; version {cur} has not been tested on them."
        return text + (f"\n[used: ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}; {self.server.skill_executions} of {self.cfg['max_skill_executions']} executions; "
                       f"{self.server.calls} simulator requests; {int(C.time.time() - self.t0)} s of {int(self.cfg['max_wall_s'])} s]"), bad

    def autonomous(self, regression=()):
        self.step = self.step if getattr(self, "_wrapped", False) else self._with_tools(self.step)
        out = super().autonomous()
        return self.finalize(out, regression)

    def _with_tools(self, step):
        self._wrapped = True
        return lambda system, messages, tools: step(system, messages, TOOLS if tools is C.TOOLS else tools)

    def finalize(self, out, regression):
        """Score every saved version on the fixed regression scenarios with the frozen runner and select. No model call."""
        out["complete"], out["incomplete_reason"] = out["end"] == "finished by the agent", None if out["end"] == "finished by the agent" else out["end"]
        out["last_saved_program"] = out["final_program"]
        if self.versions and regression:
            scored = {}
            for ver in self.versions:
                code = (self.dir / "programs" / f"v{ver['version']}.py").read_text()
                scored[ver["version"]] = [B.run_episode(self.server, code, s) for s in regression]
                with open(self.dir / f"regression_v{ver['version']}.jsonl", "w") as f:
                    f.writelines(json.dumps(r, default=float) + "\n" for r in scored[ver["version"]])
            sel = select(scored)
            best = next(x for x in self.versions if x["version"] == sel["selected"])
            out.update(selection={**sel, "scenarios": list(regression)}, final_program=f"programs/v{best['version']}.py", final_sha256=best["sha256"])
        elif self.versions:
            out["selection"] = {"selected": self.versions[-1]["version"], "rule": "no regression scenarios were given: the last saved version, as in AG001"}
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "select":
        print(json.dumps(select({k + 1: [json.loads(x) for x in Path(f).read_text().splitlines()] for k, f in enumerate(a)}), indent=1))
    elif cmd == "synthesize":
        try:
            import anthropic
            anthropic.Anthropic()
        except Exception as e:
            sys.exit(f"Claude is not available on this machine ({type(e).__name__}); nothing was run.")
        regression = [x for x in kw.pop("regression", "").split(",") if x]
        policy = kw.pop("policy", "b2")
        cfg = {k: (float(v) if k.startswith("max_cost") else int(v) if v.isdigit() else v) for k, v in kw.items()}
        server = B.SimServer(B.V2 / "dev.json", str(Path(a[0]) / "server.jsonl"), policy)
        try:
            out = Synthesis(a[0], server, **cfg).autonomous(regression)
        finally:
            server.close()
        print(json.dumps({k: out.get(k) for k in ("end", "complete", "turns", "estimated_cost_usd", "final_program", "last_saved_program", "selection")}, indent=1, default=str))
    else:
        sys.exit(__doc__)
