#!/usr/bin/env python3
"""SCALE001-M3-P2-S0 minimal acquisition-harness efficiency change (PROPOSAL; no paid session is run or authorized).

Problem (measured): P1 used 2/8 score calls, P1-R1 4/12, P2 3/12; P2 saved its first version at turn 18 and its
selected version on the final turn, never scored by the agent. Change, as a subclass of the UNCHANGED P2 coder
(scale001_p2_coder.Synthesis; P2 records and protocol untouched):

  1. AUTO-SCORE: every statically valid save is scored immediately on the ACQUISITION pool (rgbd, the tool host's
     only partition) while score budget remains; the compact feedback is appended to the save result in the SAME tool
     call (no extra paid request) and charged to the existing score budget (score_calls += 1).
  2. SAVE CAP: at most max_saves versions (default max_score_calls + 4); further saves are refused, so saves cannot
     bypass the evaluation limit; saves after the score budget is spent are kept unscored (scored after the session).
  3. FINALIZATION without a paid request: unchanged post-session harness scoring of every saved version and the
     frozen acquisition-only selection (scale001_p2_finalize.select).
  4. PHASE NUDGE: from turn `first_save_turn` on, while no version exists, the status line says so.

The hard paid cost guard (pre-request bound, max cost, turns) is inherited unchanged.

  .venv/bin/python scale001_s0_coder.py dryrun <run_dir>     scripted model, no API call, nothing booked"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ag001_coder as C1  # noqa: E402
import scale001_p2_coder as PC  # noqa: E402

AUTO_FEEDBACK_CHARS = 5000


def compact(fb):
    """The criteria, D, subgroup recalls and outcome counts of a score result (no per-item list, no images)."""
    rep = fb.get("reported") or {}
    keep = {"criteria": {k: (v or {}).get("value") for k, v in (fb.get("criteria") or {}).items()}, "selection_D": fb.get("selection_D"),
            "subgroups": {k: (v or {}).get("value") for k, v in rep.items() if k.startswith("recall_") and isinstance(v, dict)},
            "wrong_object_categories": rep.get("wrong_object_categories"), "false_detections": {k: v.get("value") for k, v in rep.items() if k.startswith("false_detection") and isinstance(v, dict)},
            "lowest_scenes": dict(sorted((rep.get("scene_recall") or {}).items(), key=lambda kv: kv[1])[:6])}
    return json.dumps(keep, default=str)[:AUTO_FEEDBACK_CHARS]


class AutoScoreSynthesis(PC.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, max_saves=None, first_save_turn=8, **cfg):
        super().__init__(run_dir, model_step=model_step, host=host, **cfg)
        self.max_saves = max_saves if max_saves is not None else self.cfg["max_score_calls"] + 4
        self.first_save_turn = first_save_turn
        self.auto_scores = []

    def status(self):
        s = super().status()
        if not self.versions and self.turns >= self.first_save_turn:
            s += " [no version saved yet: save a first working detector now; every valid save is scored automatically]"
        return s

    def tool(self, name, args):
        if name == "save_program" and len(self.versions) >= self.max_saves:
            self.counts[name] = self.counts.get(name, 0) + 1
            return f"Not saved: the limit of {self.max_saves} saved versions is reached.", True
        out, err = super().tool(name, args)
        if name != "save_program" or err:
            return out, err
        v = self.versions[-1]["version"]
        if self.score_calls >= self.cfg["max_score_calls"]:
            self.auto_scores.append({"version": v, "scored": False})
            return out + " Not scored automatically: the score budget is used up (every saved version is scored after the session).", False
        res, serr = super().tool("score_program", {"condition": "rgbd"})
        fb = res[0]["text"] if isinstance(res, list) else str(res)
        try:
            fb = compact(json.loads(fb))
        except ValueError:
            fb = fb[:AUTO_FEEDBACK_CHARS]
        self.auto_scores.append({"version": v, "scored": not serr, "score_call": self.score_calls})
        return out + f" Automatic acquisition score of version {v} (rgbd; charged to the score budget, now {self.score_calls}/{self.cfg['max_score_calls']}):\n" + fb, False

    def autonomous(self):
        out = super().autonomous()
        out.update(auto_scores=self.auto_scores, max_saves=self.max_saves)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "dryrun":
        sys.exit(__doc__)
    b0 = (ROOT / "docs/scale001/p2/baselines/b0_abstain.py").read_text()
    b1 = (ROOT / "docs/scale001/p2/baselines/b1_tabletop_proposal.py").read_text()
    script = iter([C1.fake_response(("tool", "run_python", {"code": "print(1)"}))] * 8 + [
        C1.fake_response(("tool", "save_program", {"code": b1, "note": "first version (stand-in)"})),
        C1.fake_response(("tool", "save_program", {"code": "import os\nclass ObjectDetector: pass\n", "note": "statically invalid: neither saved nor scored"})),
        C1.fake_response(("tool", "save_program", {"code": b0, "note": "second version (stand-in)"})),
        C1.fake_response(("tool", "save_program", {"code": b1, "note": "third: exceeds the dry-run score budget of 2 -> saved unscored"})),
        C1.fake_response(("tool", "save_program", {"code": b0, "note": "fourth: exceeds the dry-run save cap of 3 -> refused"})),
        C1.fake_response(("tool", "finish", {"summary": "dry run"}))])
    syn = AutoScoreSynthesis(sys.argv[2], model_step=lambda system, messages, tools: next(script), max_score_calls=2, max_saves=3)
    out = syn.autonomous()
    rows = [json.loads(ln) for ln in open(Path(sys.argv[2]) / "transcript.jsonl")]
    print(json.dumps({"end": out["end"], "turns": out["turns"], "score_calls": out["score_calls"], "versions": [v["version"] for v in out["lineage"]], "auto_scores": out["auto_scores"],
                      "max_saves": out["max_saves"], "nudge_seen": any("no version saved yet" in str(r.get("result", "")) for r in rows),
                      "tool_results": [str(r.get("result", ""))[:150] for r in rows if r.get("kind") == "tool" and r.get("name") == "save_program"]}, indent=1, default=str))
