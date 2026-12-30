#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_reuse1, run m10c1_reuse1: does a composition acquired for one task help to acquire another?
PROPOSED, NOT AUTHORIZED. Protocol: docs/scale001/m10/c1/compose/reuse/PROTOCOL.md.

Six sessions of the shared acquisition loop with the tree backend (m10_tree) on a task none of the stored trees was made
for. Every session gets the same task, capabilities and feedback; three also get one stored tree, from the M7 records.
The run procedure is m10_compose3.run. The evaluation (m10_reuse_eval) is never imported here.

  .venv/bin/python m10_reuse.py select | prompts | feasibility | manifest | run        (prints to stderr)"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import acquisition_budget_v2 as BV
import m10_compose2 as S
import m10_compose3 as S3
import m10_compose_library as L
import m10_tree as T
import m7_capability_record as CR
import m7_library_access as A
from robot_agent import compose as C

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/compose/reuse"
OUT = ROOT.parent / "external/scale001/out/m10c1_reuse1"
STAGE, RUN, TASK = "c1_reuse1", "m10c1_reuse1", "mug"
AUTH = DOCS / "m10c1_reuse1_authorization.json"
SESSIONS = (("1", "scratch"), ("1", "reuse"), ("2", "reuse"), ("2", "scratch"), ("3", "scratch"), ("3", "reuse"))
SESSION = {**T.CFG, "max_turns": 4, "max_saves": 3, "max_score_calls": 3, "max_cost_usd": 0.50}      # no starting tree: four replies, the last can only submit
CFG = {**SESSION, "max_requests": 24}
CAPS = {"sessions": 6, "session_usd_cap": SESSION["max_cost_usd"], "session_requests_cap": SESSION["max_turns"], "api_usd_cap": 3.0, "model_requests_cap": CFG["max_requests"], "simulator_runs_cap": 0, "gpu_h_cap": 0,
        "training": False, "downloads": 0}

# ------------------------------------------------------------------ the new task (declarations only; results are mocked)

GOAL = "A robot on wheels holds a mug and is to hang it on a wall hook. Hang it, if the hook's position and the angle of the mug's handle can both be determined reliably; otherwise end without acting."
S.ABOUT.update({"observe_wall": "takes an image of the hook and the mug from where the robot is", "look_from_new_spot": "drives the robot to another spot (event base_move) and takes a new image of the hook and the mug",
                "locate_hook": "estimates the hook's position, measured from the robot, from one image", "read_handle": "estimates the angle of the mug's handle in the gripper from one image",
                "check_hook": "judges a hook position against an image", "check_handle": "judges a handle angle against an image", "hang_mug": "asks to hang the mug"})


def mug():
    """Two values are needed. The handle's angle in the gripper survives driving the robot; the hook's position, measured
    from the robot, does not. Stand-in functions: robot_agent.compose_feedback replaces them."""
    still, fn, f = frozenset({"base_move"}), lambda *a: {"value": 0}, frozenset
    return {c.name: c for c in (
        C.Capability("observe_wall", (), "wall_view", fn, observes=True, survives=still, assumptions=f({"camera calibration"})),
        C.Capability("look_from_new_spot", (), "wall_view", fn, observes=True, motion="look", survives=still, assumptions=f({"camera calibration"})),
        C.Capability("locate_hook", ("wall_view",), "hook_position", fn, trusted=False, assumptions=f({"hook colour"}), doubts=f({"hook colour"})),
        C.Capability("read_handle", ("wall_view",), "handle_angle", fn, trusted=False, survives=still, assumptions=f({"mug colour"}), doubts=f({"mug colour"})),
        C.Capability("check_hook", ("hook_position", "wall_view"), "hook_position", fn, verifies=True, requires={"gap": ("<=", 2.0)}, assumptions=f({"camera calibration", "hook shape"})),
        C.Capability("check_handle", ("handle_angle", "wall_view"), "handle_angle", fn, verifies=True, requires={"gap": ("<=", 2.0)}, survives=still, assumptions=f({"camera calibration", "mug shape"})),
        C.Capability("hang_mug", ("hook_position", "handle_angle"), None, motion="task"))}


def registry(task):
    return mug() if task == TASK else S.registry(task)


def task_text(task):
    lines = "\n".join(S.contract(c) for c in registry(task).values()).replace("Harmless: .", "Harmless: nothing.")
    return f"GOAL\n{GOAL}\n\nCAPABILITIES (kinds of input -> kind of result)\n{lines}"


# ------------------------------------------------------------------ the stored tree

def candidates():
    """Practice evidence only, best first: no wrong action; then fewest missed actions, looks, calls; then the order in which
    c1_compose3 ran them."""
    recs, rows = L.build()["records"], []
    for i, (pair, task, _) in enumerate(L.REVISED):
        pid, e = next((k, e) for k, r in recs.items() for e in CR.value(r, "validation_evidence") if e["level"] == "behaviorally_tested" and e["pair"] == pair)
        rows.append({"id": pid, "pair": pair, "task": task, "wrong": len(e["wrong"]), "missed": len(e["missed"]), "looks": e["looks"], "calls": e["calls"], "order": i})
    return sorted((r for r in rows if not r["wrong"]), key=lambda r: (r["missed"], r["looks"], r["calls"], r["order"]))


def stored():
    """(row, M7 record as the library releases it for acquisition, the tree's text)."""
    row = candidates()[0]
    rec = A.Library({"records": L.build()["records"]}).get(row["id"], "acquisition_reference")
    b = rec["fields"]["implementation_sha256"]["basis"][0]
    text = L.LIB.pointer(json.loads((ROOT / b["from"]).read_text()), b["ptr"])
    assert L.sha(text) == CR.value(rec, "implementation_sha256")
    return row, rec, text


def library_text():
    row, rec, text = stored()
    level = L.maturity(L.build()["records"][row["id"]])[0].replace("_", " ")
    return ("\n\nFROM THE LIBRARY\nA tree that was acquired for another task. Status: " + level + ". " + " ".join(CR.value(rec, "known_limitations")) + " Its capabilities are not available here, and what holds for them may not hold here. "
            f"You may use it, change it or ignore it.\nIts task: {S.GOALS[row['task']]}\nIts capabilities:\n" + "\n".join(S.contract(c) for c in S.registry(row["task"]).values()) + f"\nThe tree:\n{text}")


class ReuseSession(T.TreeSession):
    tasks = NS(registry=registry, task_text=task_text)

    def __init__(self, *a, library="", **kw):
        self.library = library
        super().__init__(*a, **kw)

    def system(self):
        return super().system() + self.library


# ------------------------------------------------------------------ the stage, as m10_compose3.run expects it

def names():
    return [f"{n}_{arm}" for n, arm in SESSIONS]


def session(name, d, step):
    return ReuseSession(d, TASK, step, library=library_text() if name.endswith("reuse") else "", **SESSION)


def prompts():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        return {arm: session(f"0_{arm}", Path(t) / arm, None).system() for arm in ("scratch", "reuse")}


def feasibility():
    """The caps are hard: the loop sends no request whose cold bound does not fit the session cap. Full-length replies: budget_check.py."""
    total = round(len(SESSIONS) * SESSION["max_cost_usd"], 4)
    first = {k: round(BV.request_bound_usd(CFG["model"], BV.tokens_for_chars(len(v) + 2000), CFG["max_tokens"], T.TreeSession.V2_TTL), 4) for k, v in prompts().items()}
    return {"worst_case_usd": total, "cap_usd": CAPS["api_usd_cap"], "first_request_bound_usd": first, "fits": total <= CAPS["api_usd_cap"] and len(SESSIONS) * SESSION["max_turns"] <= CAPS["model_requests_cap"]}


def manifest():
    mods = ["m10_reuse.py", "m10_reuse_eval.py", "m10_compose3.py", "m10_compose3_eval.py", "m10_compose2_eval.py", "m10_tree.py", "m10_compose_library.py", "m7_library_access.py", "m7_capability_record.py", "m7_library.py", "m10_compose2.py",
            "m10_compose.py", "src/robot_agent/compose.py", "src/robot_agent/compose_feedback.py", "src/robot_agent/plan_check.py", "src/robot_agent/proposals.py", "acquisition_autoscore.py", "acquisition_harness_v2.py", "acquisition_budget_v2.py",
            "scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m3_coder.py", "ag001_coder.py", "m10_comp.py", "m10_c1.py", "m8_meter.py"]
    row, _, text = stored()
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: S.sha((ROOT / m).read_bytes()) for m in mods}, "protocol_sha256": S.sha((DOCS / "PROTOCOL.md").read_bytes()),
                                  "prompts_sha256": {k: S.sha(v) for k, v in prompts().items()}, "stored_tree": {**row, "sha256": L.sha(text)}, "sessions": SESSIONS, "cfg": CFG, "caps": CAPS, "feasibility": feasibility()}))


def run(transport=None):
    return S3.run(transport, sys.modules[__name__])


if __name__ == "__main__":
    f = {"select": candidates, "prompts": prompts, "feasibility": feasibility, "manifest": manifest, "run": run}.get((sys.argv[1:] or [""])[0])
    o = f() if f else __doc__
    print("\n\n=====\n\n".join(o.values()) if f is prompts else o if isinstance(o, str) else json.dumps(o, indent=1, default=str))
