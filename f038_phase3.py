#!/usr/bin/env python3
"""F038 phase 3: RoboCasa manipulation and history feasibility (evaluation only; uncommitted; no model calls).

  python f038_phase3.py gate2 traces/f038_phase3_gate2    adapter, frame, skill-result semantics, refusals, hook (sim)
  python f038_phase3.py gate3 traces/f038_phase3_v1       6 scripted episodes {H1,H2} x {timeline,firstlast,current},
                                                          F038 phase 1 acceptance (sim)
  python f038_phase3.py freeze traces/f038_phase3_v1      six A/B/C planning inputs from the gate3 states, frozen and
                                                          hashed (no sim, no model); only after gate3 passed

Backend: f038_robocasa_worker.py (RoboCasa kitchen counter, PandaOmron, scripted OSC pick/place) under the `robocasa`
conda env (F038_ROBOCASA_PYTHON). RoboCasaEnv is a client adapter: the unchanged production RobosuiteEnv protocol
client, launching that worker instead of robosuite_worker.py. Nothing in src/ changes.

Reused unchanged (imported): F038 phase 1 (layout, H1/H2, INSTRUCTION, HISTORY, HistoryClient, timeline/firstlast/
current, retrieve, continuation, outcome, clearance_report, acceptance) and F038 phase 2 (planning_message, scoring,
tokens, revision feedback). Phase 1's episode() builds its env through f038_phase1.make_env_class(); gate3 points that
name at RoboCasaUndoEnv for the duration of the run (the same disturbance rule as phase 1: red -> S at the start of
the first execute call not involving red, validated, once). Object ids are the F038 ids: cube_red = SugarCube002,
cube_blue = IceCube004 (labels only; no perception).
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import f011c_eval as h
import f028_eval as f28
import f033_eval as f33
import f037_phase1 as p1
import f038_phase1 as q1
import f038_phase2 as q2
from robot_agent import plan_check as pc
from robot_agent.loop import SYSTEM_PROMPT
from robot_agent.robosuite_env import RobosuiteEnv
from robot_agent.skills import PLACE_TOL, PickArgs, PlaceArgs, tool_schemas, verify
from robot_agent.world import CUBE_HALF, REGION_HALF, WorldState

ROOT = h.ROOT
sha = h.sha
WORKER = ROOT / "f038_robocasa_worker.py"
PY_VAR = "F038_ROBOCASA_PYTHON"
SCENE = "f038_robocasa_counter"
EXPECTED_REACH = [-0.15, 0.15, -0.12, 0.30]
FRAME_TOL = 0.001  # reset: observed pose vs commanded layout (m)
SRC = q1.SRC + ["f038_phase1.py", "f038_phase2.py", "f028_eval.py", "f033_eval.py", "f038_robocasa_worker.py"]
ASSET_MAPPING = {"cube_red": "lightwheel/sugar_cube/SugarCube002", "cube_blue": "lightwheel/ice_cube/IceCube004"}


class RoboCasaEnv(RobosuiteEnv):
    """Production RobosuiteEnv client (protocol, reset/observe/execute/close, backend_info) launching the F038
    RoboCasa worker. Only __init__ differs: interpreter variable, worker path, scene name."""

    def __init__(self, python: str | None = None, render: bool = False):
        python = python or os.environ.get(PY_VAR)
        if not python:
            raise RuntimeError(f"set {PY_VAR} to the python of the robocasa conda env")
        self._log = tempfile.NamedTemporaryFile("w+", prefix="robocasa_worker_", suffix=".log", delete=False)
        self._proc = subprocess.Popen([python, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self._log, text=True, cwd=WORKER.parent, env={**os.environ, "MUJOCO_GL": "egl"})
        self._rpc("init", render=render, scene=SCENE)
        self.scene = SCENE
        self.backend_info: dict = {}
        self.test_perturb_at: dict = {}
        self.test_transit_budget = None


class RoboCasaUndoEnv(RoboCasaEnv):
    """F038 phase 1 UndoEnv rule on the RoboCasa adapter (f036 SemanticDisturbanceEnv validity rules, backend reach)."""

    def reset(self, task, seed=None):
        self.n_exec, self.log = 0, {"fired": [], "skipped": [], "armed_at": None}
        return super().reset(task, seed)

    def _valid(self, oid, x, y):
        s = self.observe()
        x0, x1, y0, y1 = self.backend_info["reach"]
        if s.gripper.holding == oid:
            return f"{oid} is held"
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return "outside REACH"
        for k, o in s.objects.items():
            if o.kind == "cube" and k != oid and abs(o.pose.x - x) < 2 * CUBE_HALF and abs(o.pose.y - y) < 2 * CUBE_HALF:
                return f"overlaps {k}"
        for rid, r in s.objects.items():
            if r.kind == "target_region" and abs(x - r.pose.x) < REGION_HALF and abs(y - r.pose.y) < REGION_HALF:
                if any(o.kind == "cube" and k != oid and abs(o.pose.x - r.pose.x) < REGION_HALF
                       and abs(o.pose.y - r.pose.y) < REGION_HALF for k, o in s.objects.items()):
                    return f"region {rid} occupied"
        return None

    def execute(self, name, args):
        idx, fire = self.n_exec, False
        a = args.model_dump()
        if not self.log["fired"] and not (name == "pick" and a.get("object_id") == "cube_red"):
            why = self._valid("cube_red", *q1.S)
            if why is None:
                fire = True
                self._rpc("schedule_perturb", schedule={str(idx): ["cube_red", *q1.S]})
            else:
                self.log["skipped"].append({"execute_index": idx, "why": why})
        self.n_exec += 1
        out = super().execute(name, args)
        if fire:
            self.log["fired"].append({"execute_index": idx, "call": name, "args": a,
                                      "applied": out.info.get("test_perturbation"), "result_ok": out.ok})
            self._rpc("schedule_perturb", schedule={})
        return out


# ------------------------------------------------------------------ gate 2: adapter and skill semantics

def gate2(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    ck, ev = {}, {}
    t0 = time.time()
    with RoboCasaEnv() as env:
        task = q1.task_of("H1")
        s0 = env.reset(task, seed=0)
        info = env.backend_info
        ev["backend_info"] = info
        ck["reach_declared"] = info["reach"] == EXPECTED_REACH and info["place_clearance"] == 0.09 and \
            info["target_half_size"] == [REGION_HALF, REGION_HALF]
        # frame: the observed reset pose equals the commanded counter-frame layout; resting z ~ 0
        err = {k: math.hypot(s0.objects[k].pose.x - x, s0.objects[k].pose.y - y) for k, (kind, x, y) in task.layout.items()}
        ev["reset_frame_error"] = err
        ck["frame_reset_poses_match_layout"] = max(err.values()) <= FRAME_TOL and \
            all(abs(s0.objects[k].pose.z) <= FRAME_TOL for k in ("cube_red", "cube_blue"))
        ck["state_shape_two_cubes_two_regions"] = sorted(s0.objects) == sorted(task.layout) and s0.gripper.holding is None
        ck["asset_mapping"] = {k: info["cubes"][k]["model"].rsplit("/", 1)[0] for k in ("cube_red", "cube_blue")} == ASSET_MAPPING
        calls, s = [], s0

        def ex(name, args, expect_ok, expect_code=None):
            nonlocal s
            before = s
            o = env.execute(name, args)
            after = env.observe()
            v = verify(name, args, before, o, after) if o.ok else None
            rec = {"call": name, "args": args.model_dump(), "ok": o.ok, "code": o.failure and o.failure.code.value,
                   "detail": o.failure and o.failure.detail, "verify": v and v.model_dump(mode="json"),
                   "holding_after": after.gripper.holding,
                   "cubes_after": {k: [after.objects[k].pose.x, after.objects[k].pose.y, after.objects[k].pose.z] for k in ("cube_red", "cube_blue")},
                   "pass": o.ok == expect_ok and (expect_code is None or (o.failure and o.failure.code.value == expect_code)) and v is None}
            calls.append(rec)
            s = after
            return rec

        red, blue = s.objects["cube_red"].pose, s.objects["cube_blue"].pose
        ex("place", PlaceArgs(x=0.0, y=0.0), False, "NOT_HOLDING")
        ex("pick", PickArgs(object_id="cube_green", x=0.0, y=0.0), False, "UNKNOWN_OBJECT")
        ex("pick", PickArgs(object_id="cube_blue", x=0.20, y=0.08), False, "OUT_OF_WORKSPACE")
        ex("pick", PickArgs(object_id="cube_blue", x=blue.x, y=blue.y), True)
        ex("pick", PickArgs(object_id="cube_red", x=red.x, y=red.y), False, "ALREADY_HOLDING")
        r_occ = ex("place", PlaceArgs(x=red.x - 0.05, y=red.y), False, "DESTINATION_OCCUPIED")
        ex("place", PlaceArgs(x=0.0, y=0.33), False, "OUT_OF_WORKSPACE")
        ex("place", PlaceArgs(x=-0.08, y=0.20), True)
        ck["refusals_and_successes_as_expected"] = all(c["pass"] for c in calls)
        ck["refusal_changes_nothing"] = r_occ["holding_after"] == "cube_blue"
        ck["successful_results_pass_verify"] = all(c["verify"] is None for c in calls if c["ok"])
        # checker on the RoboCasa state with backend reach / clearance
        st = env.observe()
        bounds, clr = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        P = lambda ops: pc.parse_plan(json.dumps({"plan": ops}))[0]  # noqa: E731
        good = pc.check_plan(P([q1.PK("cube_red"), q1.PX("cube_red", 0.07, 0.20), {"op": "finish"}]), q1.CHECK_TASK, st, bounds=bounds, clearance=clr)
        far = pc.check_plan(P([q1.PK("cube_red"), q1.PX("cube_red", 0.0, 0.33), {"op": "finish"}]), q1.CHECK_TASK, st, bounds=bounds, clearance=clr)
        ck["checker_uses_backend_reach"] = good["valid"] and far["failure"]["code"] == "OUT_OF_WORKSPACE"
        # test-only perturbation hook (as two_cube): applied at the start of the scheduled execute call
        env._rpc("schedule_perturb", schedule={"8": ["cube_red", *q1.S]})
        o = env.execute("pick", PickArgs(object_id="cube_blue", x=st.objects["cube_blue"].pose.x, y=st.objects["cube_blue"].pose.y))
        after = env.observe()
        ev["perturbation"] = {"applied": o.info.get("test_perturbation"), "red_after": [after.objects["cube_red"].pose.x, after.objects["cube_red"].pose.y],
                              "pick_ok": o.ok}
        ck["perturbation_hook"] = o.info.get("test_perturbation") == {"execute_index": 8, "object_id": "cube_red", "to": list(q1.S)} and \
            math.hypot(after.objects["cube_red"].pose.x - q1.S[0], after.objects["cube_red"].pose.y - q1.S[1]) <= FRAME_TOL and o.ok
    ev["calls"] = calls
    res = {"checks": ck, "evidence": ev, "wall_s": round(time.time() - t0, 1),
           "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in SRC}, "script_sha256": sha(Path(__file__).read_bytes())}
    (out / "gate2.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(ck, indent=1))
    print([(c["call"], c["args"].get("object_id"), c["ok"], c["code"]) for c in calls])


# ------------------------------------------------------------------ gate 3: paired histories (phase 1 acceptance)

def gate3(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    assert sha((ROOT / "f038_phase1.py").read_bytes()) == q2.P1_SCRIPT_SHA, "f038_phase1.py changed"
    assert sha((ROOT / "f038_phase2.py").read_bytes()) == json.loads((ROOT / "traces/f038_phase2_v1/inputs.json").read_bytes())["script_sha256"], \
        "f038_phase2.py changed"
    man = {"backend": SCENE, "worker": "f038_robocasa_worker.py", "asset_mapping": ASSET_MAPPING,
           "histories": {k: {"red_start": list(q1.A[k]), "task": q1.task_of(k).model_dump(mode="json")} for k in q1.HIST},
           "positions": {"T": q1.T, "P": q1.P, "S": q1.S, "B0": q1.B0, "F": q1.F}, "instruction": q1.INSTRUCTION,
           "history_ops": q1.HISTORY, "disturbance": {"object_id": "cube_red", "to": list(q1.S),
                                                       "trigger": "first execute call not involving cube_red (F037 rule)"},
           "policies": q1.POLICIES, "equivalence_tol_m": q1.EQ_TOL, "outcome_tol_m": q1.OUTCOME_TOL, "seed": 0,
           "checker": "CHECK_TASK (kinds only, goal empty), backend reach, clearance 0.09 + PLACE_TOL: feasibility only",
           "outcome": "phase 1 outcome() on the final simulator state (privileged)", "source_sha256": hashes,
           "script_sha256": sha(Path(__file__).read_bytes())}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    orig = q1.make_env_class
    q1.make_env_class = lambda: RoboCasaUndoEnv  # noqa: E731  (restored below)
    R = {}
    try:
        for hid in q1.HIST:
            for p in q1.POLICIES:
                x = q1.episode(hid, p, out / "episodes")
                R[f"{hid}/{p}"] = x
                print(hid, p, json.dumps({"stopped": x["history_stopped"], "det": x["decision"] and x["decision"]["determination"],
                                          "feasible": x["decision"] and x["decision"]["feasible"], "outcome": x["outcome_privileged"]["met"],
                                          "dist": {k: round(v["dist"], 4) for k, v in x["outcome_privileged"]["per_object"].items()},
                                          "clear": round(x["final_clearance"]["red_blue_dist"], 4),
                                          "fired": [f["execute_index"] for f in x["disturbance"]["fired"]], "wall": x["wall_s"]}, default=str),
                      [(q["phase"][0], q["call"], q["args"].get("object_id") or (round(q["args"]["x"], 3), round(q["args"]["y"], 3)), q["ok"],
                        q["code"]) for q in x["physical"]], flush=True)
    finally:
        q1.make_env_class = orig
    ac, ev = q1.acceptance(R)
    ev["base_world_per_episode"] = {k: x["backend_info"]["init"]["base_world"] for k, x in R.items()}
    ev["history_place_landing_m"] = {k: [round(math.hypot(r["args"]["x"] - x["physical"][i]["result_state"]["objects"][x["physical"][i - 1]["args"]["object_id"]]["pose"]["x"],
                                                          r["args"]["y"] - x["physical"][i]["result_state"]["objects"][x["physical"][i - 1]["args"]["object_id"]]["pose"]["y"]), 5)
                                         for i, r in enumerate(x["physical"]) if r["call"] == "place"] for k, x in R.items()}
    (out / "results.json").write_text(json.dumps({"acceptance": ac, "evidence": ev, "episodes": R}, indent=1, default=str))
    print(json.dumps(ac, indent=1))
    print(json.dumps(ev["equivalence"], default=str))
    assert {p: sha((ROOT / p).read_bytes()) for p in SRC} == hashes, "sources changed during the run"


# ------------------------------------------------------------------ freeze (only after gate 3 passed)

def freeze(out: Path):
    raw = (out / "results.json").read_bytes()
    res = json.loads(raw)
    assert all(res["acceptance"].values()), {k: v for k, v in res["acceptance"].items() if not v}
    assert not (out / "inputs.json").exists(), "already frozen"
    R = res["episodes"]
    S8 = {hid: {p: q2.agent_states(R[f"{hid}/{p}"]["model_facing"])[:q2.N_STATES] for p in q1.POLICIES} for hid in q1.HIST}
    info = R["H1/timeline"]["backend_info"]
    bounds, pcl = tuple(info["reach"]), info["place_clearance"]
    clearance = pcl + PLACE_TOL
    contracts = f33.contracts(bounds, pcl)
    st = {hid: S8[hid]["timeline"] for hid in q1.HIST}
    msgs = {f"{c}/{hid}": q2.planning_message(st[hid], c, contracts) for c, hid in q2.RUN_ORDER}
    ck = {}
    ck["states_identical_across_policies"] = all([s.model_dump(mode="json") for s in S8[hid][p]] == [s.model_dump(mode="json") for s in st[hid]]
                                                 for hid in q1.HIST for p in q1.POLICIES)
    eqc = p1.states_equal(st["H1"][-1].model_dump(mode="json"), st["H2"][-1].model_dump(mode="json"))
    ck["continuation_H1_equals_H2_within_tol"] = eqc[0]
    ck["A_inputs_identical"] = msgs["A/H1"] == msgs["A/H2"]
    ck["A_has_no_answer_coordinates"] = not q2.text_coords_near(st["H1"][-1], [q1.A["H1"], q1.A["H2"], q1.S])
    for hid in q1.HIST:
        b_states = [WorldState.model_validate(x) for x in q2.block_json(msgs[f"B/{hid}"])]
        c_tl = q2.block_json(msgs[f"C/{hid}"])
        ck[f"B_{hid}_is_the_8_agent_visible_states"] = [s.model_dump(mode="json") for s in b_states] == [s.model_dump(mode="json") for s in st[hid]]
        ck[f"C_{hid}_equals_timeline_of_B_states"] = c_tl == json.loads(json.dumps(q1.timeline(b_states)))
        ck[f"C_{hid}_equals_gate3_timeline_representation"] = c_tl == R[f"{hid}/timeline"]["decision"]["inputs"]["representation"]
        db, dc = q1.retrieve(q1.timeline(b_states)), q1.retrieve(c_tl)
        ck[f"{hid}_both_facts_recoverable_from_B_and_C"] = db == dc and math.dist(dc["red_start"], q1.A[hid]) <= q1.CHANGE_EPS \
            and math.dist(dc["red_before_first_pick"], q1.S) <= q1.CHANGE_EPS
        a, b, c = msgs[f"A/{hid}"], msgs[f"B/{hid}"], msgs[f"C/{hid}"]
        ck[f"{hid}_templates_equal_outside_history_block"] = q2.history_block(a) == "" and \
            b.replace(q2.history_block(b), "", 1) == c.replace(q2.history_block(c), "", 1) == a
    leaks = [f"{k}: {tok!r}" for k, m in msgs.items() for tok in q2.TOKENS + ["sugar", "ice", "Sugar", "Ice", "robocasa", "kitchen"] if tok in m]
    ck["no_leak_tokens"] = not leaks
    ck["clarified_instruction_once_each"] = all(m.count(q2.CLARIFIED) == 1 for m in msgs.values())
    ck["instruction_and_tools_as_phase2"] = all(m.startswith(f"Task: {q1.INSTRUCTION}\n\nAvailable actions:\n") for m in msgs.values()) and \
        tool_schemas(q1.CHECK_TASK) == tool_schemas(q1.task_of("H1"))
    ck["contracts_report_backend_reach"] = f"y in [{bounds[2]}, {bounds[3]}]" in contracts and list(bounds) == EXPECTED_REACH
    P = lambda ops: pc.parse_plan(json.dumps({"plan": ops}))[0]  # noqa: E731
    sc = {}
    for hid in q1.HIST:
        s = st[hid][-1]
        right = R[f"{hid}/timeline"]["decision"]["plan"]
        sc[hid] = {"timeline_plan_valid": pc.check_plan(P(right), q1.CHECK_TASK, s, bounds=bounds, clearance=clearance)["valid"],
                   "out_of_reach": pc.check_plan(P([q1.PK("cube_red"), q1.PX("cube_red", 0.0, 0.33), {"op": "finish"}]), q1.CHECK_TASK, s,
                                                 bounds=bounds, clearance=clearance)["failure"]["code"],
                   "clearance": pc.check_plan(P([q1.PK("cube_red"), q1.PX("cube_red", q1.F[0] + 0.05, q1.F[1]), {"op": "finish"}]), q1.CHECK_TASK, s,
                                              bounds=bounds, clearance=clearance)["failure"]["code"],
                   "scorer": q2.score_ops(P(right), hid, s, bounds, clearance)}
    ck["checker_accepts_timeline_plan_rejects_unsafe"] = all(v["timeline_plan_valid"] and v["out_of_reach"] == "OUT_OF_WORKSPACE"
                                                            and v["clearance"] == "DESTINATION_OCCUPIED" for v in sc.values())
    ck["scorer_marks_timeline_plan_correct"] = all(v["scorer"]["per_object"][o]["correct"] for v in sc.values() for o in ("cube_red", "cube_blue"))
    est = {k: round((len(m) + len(SYSTEM_PROMPT)) * 0.40) for k, m in msgs.items()}
    ck["estimated_prompt_tokens_below_10k"] = max(est.values()) < 10000
    ck["sources_unchanged_since_gate3"] = {p: sha((ROOT / p).read_bytes()) for p in SRC if p != "f038_phase3.py"} == \
        {p: v for p, v in json.loads((out / "manifest.json").read_text())["source_sha256"].items() if p != "f038_phase3.py"}
    inputs = {"backend": SCENE, "asset_mapping": ASSET_MAPPING, "run_order": q2.RUN_ORDER, "messages": msgs,
              "messages_sha256": {k: sha(v.encode()) for k, v in msgs.items()}, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
              "clarified_instruction": q2.CLARIFIED, "revision_tail": {"production": pc.TAIL, "replaced_by": q2.TAIL_CLARIFIED},
              "history_headers": {"B": q2.HEAD_B, "C": q2.HEAD_C}, "model": q2.MODEL, "request": f28.REQUEST,
              "max_revisions": q2.MAX_REVISIONS, "continuation_max_replans": 0, "reach": bounds, "clearance": clearance,
              "contracts": contracts, "answers_privileged": q2.ANSWER,
              "scoring": "as F038 phase 2 (f038_phase2.score_first / score_ops / classify / extract_diagnostic), unchanged",
              "checks": ck, "safety_checks": sc, "estimated_prompt_tokens": est, "leaks": leaks, "state_equivalence_continuation": list(eqc),
              "gate3_results_sha256": sha(raw), "gate3_manifest_sha256": sha((out / "manifest.json").read_bytes()),
              "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in SRC}, "script_sha256": sha(Path(__file__).read_bytes())}
    print(json.dumps(ck, indent=1))
    print("estimated prompt tokens", est)
    assert all(ck.values()), {k: v for k, v in ck.items() if not v}
    rawi = json.dumps(inputs, indent=1, default=str).encode()
    (out / "inputs.json").write_bytes(rawi)
    (out / "inputs.sha256").write_text(hashlib.sha256(rawi).hexdigest())
    os.chmod(out / "inputs.json", 0o444)
    print("frozen", hashlib.sha256(rawi).hexdigest(), {k: v[:12] for k, v in inputs["messages_sha256"].items()})


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "gate2":
        gate2(out)
    elif mode == "gate3":
        gate3(out)
    elif mode == "freeze":
        freeze(out)
    else:
        sys.exit("gate2 <out> | gate3 <out> | freeze <out>")
