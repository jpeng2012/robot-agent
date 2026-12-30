#!/usr/bin/env python3
"""SCALE001-M4-R0: the generic automatic save-and-score (acquisition_autoscore.AutoScore) bound to the UNCHANGED P2
acquisition harness (scale001_p2_coder.Synthesis), and its scripted-model dry runs. No API call, nothing booked.

  .venv/bin/python scale001_m4r0_autoscore.py dryrun <out_dir> [real]     all scenarios (fake tool host); `real` adds
                                                                          the scenario on the real P2 tool host"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import acquisition_autoscore as AS  # noqa: E402
import ag001_coder as C1  # noqa: E402
import scale001_p2_coder as PC  # noqa: E402

P2_EVAL_FILES = [ROOT / f for f in ("scale001_p2_scorer.py", "scale001_p2_runner.py", "scale001_p1_runner.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py",
                                    "scale001_p2_toolhost.py", "src/robot_agent/code_sandbox.py")]
B0 = (ROOT / "docs/scale001/p2/baselines/b0_abstain.py").read_text()
B1 = (ROOT / "docs/scale001/p2/baselines/b1_tabletop_proposal.py").read_text()


class P2AutoScore(AS.AutoScore, PC.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, max_saves=None, selection_rule="scored_in_session", **cfg):
        PC.Synthesis.__init__(self, run_dir, model_step=model_step, host=host, **cfg)
        self.autoscore_setup(AS.evaluation_hash(P2_EVAL_FILES, self.items, {"condition": AS.AUTO_CONDITION, "harness": "scale001_p2_coder"}), max_saves, selection_rule)


class FakeHost:
    """Stands in for the P2 tool host (acquisition pool only). Records every request it receives."""
    def __init__(self):
        self.calls = []

    def __call__(self, op, **kw):
        self.calls.append({"op": op, **{k: v for k, v in kw.items() if k != "code"}})
        if op == "items":
            return {"items": [f"acq/natural/ep{i:02d}/s0000" for i in range(8)]}
        if op == "run_python":
            return {"text": "1", "is_error": False, "images": []}
        if op == "score":
            n = sum(c["op"] == "score" for c in self.calls)
            return {"result": {"criteria": {"visible_recall": {"value": 0.5 + 0.1 * n}, "absent_rejection": {"value": 0.9}}, "selection_D": 0.4 - 0.1 * n, "eligible": True,
                               "per_item": {"acq/x": "must not reach the agent"}}, "images": ["must-not-reach-the-agent"]}
        return {"host_error": f"unsupported op {op}"}

    def close(self):
        pass


def _variant(src, k):
    return src + f"\n# variant {k}\n"


def scripted(seq, raise_at=None, usage=(2000, 500)):
    it = iter(seq)
    state = {"n": 0}

    def step(system, messages, tools):
        state["n"] += 1
        if raise_at is not None and state["n"] == raise_at:
            raise ConnectionError("scripted transport failure")
        return C1.fake_response(next(it), usage=usage)
    return step


def T(name, **a):
    return ("tool", name, a)


SCENARIOS = {
    # normal: static rejection before scoring, duplicate reuse, budget exhaustion, unscored later versions, save cap
    "normal": dict(cfg=dict(max_score_calls=2, max_saves=4), seq=[
        T("run_python", code="print(1)"),
        T("save_program", code=B1, note="v1"),
        T("save_program", code="import os\nclass ObjectDetector: pass\n", note="statically invalid: neither saved nor scored"),
        T("save_program", code=B1, note="identical to v1"),
        T("score_program", condition="dev"),
        T("save_program", code=B0, note="v2"),
        T("save_program", code=_variant(B1, 3), note="v3 after the budget"),
        T("score_program", condition="rgbd"),
        T("save_program", code=_variant(B1, 4), note="v4"),
        T("save_program", code=_variant(B1, 5), note="over the save cap"),
        T("save_program", code=_variant(B1, 4), note="identical to unscored v4"),
        T("score_program", condition="confirmation"),
        T("finish", summary="dry run")]),
    "cost_guard": dict(cfg=dict(max_score_calls=3, max_cost_usd=3.0), usage=(150000, 40000), seq=[
        T("save_program", code=B1, note="v1"), T("save_program", code=B0, note="v2"), T("run_python", code="print(2)"), T("run_python", code="print(3)"),
        T("run_python", code="print(4)"), T("finish", summary="never reached")]),
    "turn_limit": dict(cfg=dict(max_score_calls=3, max_turns=3), seq=[
        T("save_program", code=B1, note="v1"), T("run_python", code="print(2)"), T("save_program", code=B0, note="v3"), T("finish", summary="never reached")]),
    "harness_exception": dict(cfg=dict(max_score_calls=3), raise_at=3, seq=[
        T("save_program", code=B1, note="v1"), T("run_python", code="print(2)"), T("finish", summary="never reached")]),
}


def run(name, out_dir, host=None):
    sc = SCENARIOS[name]
    d = Path(out_dir) / name
    shutil.rmtree(d, ignore_errors=True)
    host = host or FakeHost()
    syn = P2AutoScore(d, model_step=scripted([b for b in sc["seq"]], sc.get("raise_at"), sc.get("usage", (2000, 500))), host=host, **sc["cfg"])
    exc = None
    try:
        out = syn.autonomous()
    except Exception as e:  # noqa: BLE001
        exc, out = f"{type(e).__name__}: {e}", {}
    ev = [json.loads(ln) for ln in open(d / "autoscore.jsonl")]
    rows = [json.loads(ln) for ln in open(d / "transcript.jsonl")] if (d / "transcript.jsonl").exists() else []
    saves = [str(r.get("result", ""))[:160] for r in rows if r.get("kind") == "tool" and r.get("name") in ("save_program", "score_program")]
    leaked = any(s in json.dumps(rows) for s in ("must not reach the agent", "must-not-reach-the-agent"))
    calls = getattr(host, "calls", None)
    return {"scenario": name, "end": out.get("end"), "exception": exc, "turns": syn.turns, "score_calls": syn.score_calls, "max_score_calls": syn.cfg["max_score_calls"],
            "versions": [{"version": v["version"], "auto_score": v.get("auto_score")} for v in syn.versions], "events": [e["event"] for e in ev],
            "journal_session_end": ev[-1] if ev and ev[-1]["event"] == "session_end" else None, "pool": AS.selection_pool(syn.versions, syn.selection_rule),
            "pool_post_session_all": AS.selection_pool(syn.versions, "post_session_all"), "synthesis_has_autoscore": "autoscore" in json.loads((d / "synthesis.json").read_text()) if (d / "synthesis.json").exists() else False,
            "tool_results": saves, "per_item_or_images_reached_agent": leaked, "host_ops": None if calls is None else sorted({c["op"] for c in calls}),
            "host_kwargs_seen": None if calls is None else sorted({k for c in calls for k in c if k != "op"}), "estimated_cost_usd": round(syn.cost, 4)}


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "dryrun":
        sys.exit(__doc__)
    res = {n: run(n, sys.argv[2]) for n in SCENARIOS}
    if len(sys.argv) > 3 and sys.argv[3] == "real":
        res["normal_real_host"] = run("normal", Path(sys.argv[2]) / "real", host=PC.ToolHost())     # the real P2 tool host (acquisition pool, sandboxed scorer)
    print(json.dumps(res, indent=1, default=str))
