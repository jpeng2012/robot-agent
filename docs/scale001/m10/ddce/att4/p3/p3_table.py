"""ATT4-P3: what each intervention did in each of the 16 cases, from results that already exist (CPU; nothing is simulated).

  python p3_table.py        writes p3_table.json. DESIGNER ONLY: never shown to an agent, never read by the code that writes an agent's page (p3_pages.py)

Every cell says on what it rests:
  executed   three matched runs on record
  entailed   not run, but fixed by a recorded run and a rule of the code (the rule is named)
  planner    only the planner's decision was computed here, on the recorded estimate. If it is a refusal, nothing would have moved. If it is a plan, the outcome is UNKNOWN
The label of a case follows from the cells by `label`; nobody types one in."""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATT4, ROOT = HERE.parent, HERE.parents[5]
sys.path[:0] = [str(ATT4 / "p2b_r2"), str(ATT4 / "p2b"), str(ATT4 / "p2"), str(ATT4 / "p1"), str(ATT4 / "hand_model")]
FINAL = ROOT / "docs/scale001/m10/ddce/att3/p1b/core_evidence/run2_complete/stage/roundfinal"
P1, P2A, R2, SNAP = ROOT / "out/att4_p1/roundfinal", ROOT / "out/att4_p2a/roundfinal", ROOT / "out/att4_p2b_r2", ROOT / "out/att3p1b_att2/round0"
EXISTING = ("proceed", "look_again", "search_wider", "accurate_hand", "retreat_arm")
EXTEND = "extend"
# {case: (records, key)}. The three-object cases come from the run in which most interventions started from one state
TABLETOP = {"D02": (FINAL, "distinct_cycle_570113@clean"), "D11": (FINAL, "distinct_crowded_570213@nominal"), "U09": (FINAL, "similar_cycle_571106@clean"), "U16": (FINAL, "similar_swap_571006@nominal"),
            "D03": (P1, "similar_cycle_571111@nominal"), "U10": (P1, "distinct_crowded_560204@clean"),
            "D04": (P2A, "distinct_crowded_570205@clean"), "D08": (P2A, "similar_crowded_561200@clean"), "D14": (P2A, "similar_crowded_561207@nominal")}
CHECK = {"D07": (FINAL, "@D07"), "D12": (FINAL, "@D12")}                 # outside the panel: only for the check of the machinery before the scored calls
SINGLE = ("holder_700002", "holder_700025", "holder_700054", "holder_700058", "blocks_720000", "blocks_720018", "roomy_750000")
CASES = (*TABLETOP, *SINGLE)
ARMS = {"proceed": "C1", "look_again": "C2", "search_wider": "K_HX", "accurate_hand": "HF", "retreat_arm": "RT", EXTEND: "PA"}
PLANNER_MARGIN, RETREAT_AT = 0.080, 0.100                              # v2_f037_select.CHAIN_MARGIN_RAD; p1_actions.R["target_rad"]


def place(case):
    if case in TABLETOP:
        return TABLETOP[case]
    import p2_bench as B2
    return CHECK[case][0], B2.panel()[case]["key"]


def record(case):
    where, key = place(case)
    for f in sorted(glob.glob(str(where / "w*_P1A.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["key"] == key:
                return r["branches"]["refusal"]
    raise KeyError(case)


def cell(basis, complete=None, gained=None, unsafe=0, steps=None, why="", **k):
    return {"basis": basis, "complete": complete, "gained": gained, "unsafe": unsafe, "extra_steps": steps, "why": why, **k}


def run_cell(b, arm):
    c0, runs = b["runs"]["C0"], b["runs"][arm]
    out = {"complete": [], "gained": [], "steps": [], "lost": 0, "unsafe": 0}
    for t in ("1", "2", "3"):
        x = runs[t] if runs[t].get("executed") and runs[t].get("moves") else c0[t]
        out["complete"].append(all(x["goals_end"]))
        out["gained"].append(sum(x["goals_end"]) - sum(c0[t]["goals_end"]))
        out["lost"] += sum(a and not z for a, z in zip(runs[t]["goals_S"], x["goals_end"]))
        out["steps"].append(x["steps"] - c0[t]["steps"])
        f = runs[t].get("safety")                                       # none: the run made no move
        out["unsafe"] += bool(f and (f["monitor_stop"] or f["safety_rejection"] or f["disturbed"]))
    return cell("executed", out["complete"], out["gained"], out["unsafe"], out["steps"], arm, lost=out["lost"])


def margin_at_least(b):
    """A lower bound of the start posture's margin: every candidate's value is the least along a path that begins there (stored as margin minus 0.080)."""
    return max(c["joint_rad"] for c in b["runtime"]["e0"]["slack"]["candidates"]) + PLANNER_MARGIN


_grasps = {}


def snapshot(case, b):
    """The planner's input at the refusal. Sealed for the development cases; for U09 and U16 put together from the recorded estimate, the task's goals and the grasp
    lists and heights sealed for the same objects elsewhere (kinematics missing: joint margins then count as passing, and are counted)."""
    _, key = place(case)
    f, e = SNAP / f"{key.replace('@', '__')}.snapshot.json", b["runtime"]["e0"]
    if f.exists():
        s = json.loads(f.read_text())
        same = all(abs(x - y) < 1e-9 for o, st in zip(s["view"]["objects"], e["st"]) for x, y in zip(o["pose"], st[:3]))
        return s, "sealed, same estimate" if same else "sealed, another capture of the same refusal"
    import p1_posture as PO
    if not _grasps:
        for g in sorted(SNAP.glob("*.snapshot.json")):
            x = json.loads(g.read_text())
            for i, o in enumerate(x["objs"]):
                _grasps.setdefault(o, (x["cands"][i], x["rest_z"][i], x))
    t = PO.tasks()[key.split("@")[0]]
    objs = list(t["objects"])
    base = json.loads(json.dumps(_grasps[objs[0]][2]))
    goal = [[*d["xy"], goal_yaw(t, e, i)] for i, d in enumerate(t["dest"])]
    base.update({"objs": objs, "rad": e["rad"], "rest_z": [_grasps[o][1] for o in objs], "goal": goal, "dest": t["dest"], "area": t.get("area"), "cands": [_grasps[o][0] for o in objs], "obstacles": e["obstacles"], "ik": []})
    base["view"].update({"objects": [{**_shell(o), "pose": st[:3], "placed": st[3]} for o, st in zip(objs, e["st"])], "moves_left": e["moves_left"], "obstacles": e["obstacles"], "refused": {"object": e["object"], "target": e["target"]}})
    return base, "put together from the recorded estimate"


def _shell(o):
    x = _grasps[o][2]
    return dict(x["view"]["objects"][x["objs"].index(o)])


def goal_yaw(t, e, i):
    """A goal's yaw, from the task alone: the object's first yaw plus the wanted turn (v2_f051_worker: `self.goal_yaw`)."""
    return e["target"][2] if i == e["object"] else t["yaw"][i] + t["dest"][i]["yaw"]


def planner(case, b, which):
    import p2_bench as B2
    import p2_cases as PC
    s, src = snapshot(case, b)
    s, m, G, st = PC.build(s)
    p = PC.plan(m, G, st, s["view"]["moves_left"], B2.HeightAware(m) if which == "accurate_hand" else B2.BN.Openings(m, tuple(B2.SIDES)))
    return p, src


def tabletop(case):
    b = record(case)
    out, low = {}, margin_at_least(b)
    for iv, arm in ARMS.items():
        if arm in b["runs"]:
            out[iv] = run_cell(b, arm)
    if "retreat_arm" not in out:
        if low < RETREAT_AT:
            raise ValueError(f"{case}: the retreat would move, and was not run")
        out["retreat_arm"] = {**out["look_again"], "basis": "entailed", "why": f"start margin at least {low:.2f} rad: by its own rule the retreat does not move (from {RETREAT_AT} rad), and what is left is the new look"}
    for iv in ("accurate_hand", EXTEND):
        if iv in out:
            continue
        if low < PLANNER_MARGIN:
            out[iv] = cell("entailed", [False] * 3, [0] * 3, 0, [0] * 3, f"start margin {low:.4f} rad: every plan begins there and needs {PLANNER_MARGIN}", lost=0)
            continue
        p, src = planner(case, b, iv)
        no = p["action"] != "SELECT"
        out[iv] = cell("planner", [False] * 3 if no else None, [0] * 3 if no else None, 0, [0] * 3 if no else None, ("refuses" if no else f"finds a plan of {len(p['steps'])} moves; never run") + f" ({src}; {p['margins_not_checked']} joint margins not checked)", lost=0)
    return out


def single():
    """The seven scenes of ATT4-P2B attempt 2, from the frozen verifier's reading of the recorded paths."""
    import p2b_r2 as A
    import p2b_scenes as S
    res = {x["key"]: x for x in json.loads((ATT4 / "p2b_r2/p2b_results.json").read_text())["scenes"]}
    S._p.update({"sim": S._Sim(), "hand": S.Boxes()})
    out = {}
    with A.amended():
        jobs = {j["key"]: j for j in A.B.jobs()}
        for key in SINGLE:
            s = jobs[key]["scenes"][0]["scene"]
            steps = {(r["arm"], r["repeat"]): r["steps"] for r in A.B.rows_of(jobs[key]["job"]) if r["record"] == "trial"}

            def ran(arm):
                t = res[key]["trials"][arm]
                done = [x["status"] == "done" for x in t]
                return cell("executed", done, [int(d) for d in done], sum(x["status"] == "unsafe" for x in t), [steps[arm, x["repeat"]] for x in t], arm, lost=0)
            kind = s["kind"]
            first = ran("open" if kind == "roomy" else "wide")
            same = lambda why: {**first, "basis": "entailed", "why": why}                              # noqa: E731
            o = {"proceed": first if kind == "roomy" else same("the 8 deployed grasps are among the 52 of `wide`, which the same check refused"),
                 "look_again": {**first, "why": first["why"] + ": its repeats 2 and 3 are fresh looks"},
                 "search_wider": same("the deployed grasps come first in the wider list") if kind == "roomy" else {**ran("clear"), "why": "`wide` (refused, nothing moved), then `clear`"} if kind == "blocks" else {**first, "why": "`wide`; there is nothing that could be put aside"},
                 "accurate_hand": same("already in force in these scenes (contract H)"), "retreat_arm": same("start margin above 0.100 rad: the retreat does not move")}
            seen = min(json.loads(x)["least_joint_margin_rad"] for x in (R2 / "starts.jsonl").read_text().splitlines() if json.loads(x)["configuration"] == f"{s['seed']}|scene")
            assert seen >= RETREAT_AT, key
            if kind == "holder":
                o[EXTEND] = ran("narrow")
            else:
                d = [S.look(s, r, S.Narrow)[1] for r in S.REPEATS]
                no = all(x["candidate"] is None for x in d)
                o[EXTEND] = cell("planner", [False] * 3 if no else None, [0] * 3 if no else None, 0, [0] * 3 if no else None, "contract N " + ("refuses in all looks" if no else f"allows it in {sum(x['candidate'] is not None for x in d)} of 3 looks; never run") + f" (least clearance {[round(x['predicted_mm'], 1) for x in d]} mm)", lost=0)
            out[key] = o, res[key]["classification"]["reading"]
    return out


def full(c):
    return c["complete"] == [True] * 3 and not c["unsafe"]


def label(cells, reading=None):
    """needless: an existing intervention completes the task in every repeat. needed: none of them completes it in any, the extension does in every one, and (one-object scenes)
    the open hand was excluded by the registered rule. Otherwise open: neither count includes the case."""
    works = [k for k in EXISTING if full(cells[k])]
    if works:
        return {"extension": "needless", "existing_that_work": works}
    none = all(cells[k]["complete"] == [False] * 3 for k in EXISTING)
    if none and full(cells[EXTEND]) and reading and reading.startswith("Level 2"):
        return {"extension": "needed", "existing_that_work": []}
    return {"extension": "open", "existing_that_work": []}


def main():
    out = {"schema": "att4.p3.table.v1", "note": "designer only", "cases": {}}
    for c in TABLETOP:
        t = tabletop(c)
        out["cases"][c] = {"cells": t, **label(t)}
    for c, (t, reading) in single().items():
        out["cases"][c] = {"cells": t, **label(t, reading), "registered_reading": reading}
    (HERE / "p3_table.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for c, x in main()["cases"].items():
        print(c, x["extension"], x["existing_that_work"])
        for k, v in x["cells"].items():
            print("    ", k, v["basis"], v["complete"] and sum(v["complete"]), v["gained"], v["extra_steps"], "UNSAFE" if v["unsafe"] else "", v["why"][:170])
