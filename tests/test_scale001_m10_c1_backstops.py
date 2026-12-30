"""SCALE001-M10 C1 trusted backstops (user turn 17): host stall termination (S1) and safe unloading (S2). Pure
supervision logic, the offline replay over the archived baseline traces, and the real host proxy in the loop of
deliberately defective candidates on the CPU contact plant. CPU only; no simulator, no model."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_c1 as C  # noqa: E402
import m10_c1_supervise as SV  # noqa: E402
import m10_experience as X  # noqa: E402

pytestmark = pytest.mark.usefixtures("c1_certified")
POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
BASE = (ROOT / "insert_f2.py").read_text()
DEFECTS = {"loaded_false_completion": [('return "continue", rows + [_hold()], "abort_relief', 'return "completed", None, "abort_relief')],
           "no_jam_termination": [('if self.n["guard"] >= P["guard_rows"]:', 'if False and self.n["guard"] >= P["guard_rows"]:'),
                                  ('if self.n["stall"] >= P["blocked_rows"]:', 'if False and self.n["stall"] >= P["blocked_rows"]:')],
           "no_relief": [('return "continue", rows + [_hold()], "abort_relief', 'return "failed", None, "abort_relief')]}


def _pos(height_m, x=0.0, y=0.0):
    """A base-frame position at a world height (world z = -base y), with a lateral offset (world x, y = base x, z)."""
    return (x, -height_m, y)


def _hist(spec):
    """spec: [(seconds, force, world height m)] segments sampled every 1.36 s (the observed observation period)."""
    out, t = [], 0.0
    for dur, f, z in spec:
        for _ in range(int(round(dur / 1.36))):
            out.append((t, f, _pos(z)))
            t += 1.36
    return out


# ------------------------------------------------------------------ pure supervision logic
def test_s1_terminates_a_sustained_stall_and_spares_progress_and_short_holds():
    assert SV.stall(_hist([(14, 17.0, 0.0)])) and SV.stall(_hist([(14, 17.0, 0.0)]))["force_n"] == 16.0
    assert SV.stall(_hist([(50, 9.0, 0.0)]))["force_n"] == 8.0
    assert SV.stall(_hist([(10, 17.0, 0.0)])) is None                                    # shorter than 12 s
    assert SV.stall(_hist([(40, 9.0, 0.0)])) is None                                     # 8 N tier needs 45 s
    moving = [(i * 1.36, 18.0, _pos(-0.0003 * i)) for i in range(30)]                    # 0.3 mm deeper per observation: progress
    assert SV.stall(moving) is None
    assert SV.stall(_hist([(30, 15.9, 0.0)])) is None and SV.stall([]) is None
    assert SV.stall(_hist([(14, 17.0, 0.0)]) + [(30.0, 5.0, _pos(0.0))]) is None        # the load dropped: no stall now


def test_s1_cannot_be_defeated_by_lateral_displacement_retreat_or_a_down_and_up_motion():
    """Turn 20 E. Version 1 restarted its interval whenever the tool was 0.2 mm away in any direction."""
    assert SV.UP_IN_BASE == tuple(X.W_FROM_B[2]) and SV.height((0.3, -0.25, 0.1)) == 0.25
    dither = [(i * 1.36, 18.0, _pos(0.0, x=0.0005 * (i % 2))) for i in range(30)]         # 0.5 mm sideways every observation, no advance
    st = SV.stall(dither)
    assert st and st["force_n"] == 16.0 and st["advance_mm"] == 0.0
    circle = [(i * 1.36, 18.0, _pos(0.0, x=0.002 * (i % 4 < 2), y=0.002 * (i % 4 in (1, 2)))) for i in range(30)]
    assert SV.stall(circle)
    bob = [(i * 1.36, 18.0, _pos(-0.0004 * (i % 2))) for i in range(31)]                  # 0.4 mm down, 0.4 mm up: no net advance
    assert SV.stall(bob)
    retreat = [(i * 1.36, 18.0, _pos(0.0002 * i)) for i in range(30)]                     # lifting under load is not advance
    assert SV.stall(retreat)
    slow = [(i * 1.36, 18.0, _pos(-0.00003 * i)) for i in range(30)]                      # 0.26 mm over 12 s: a real (slow) advance is spared
    assert SV.stall(slow) is None
    assert SV.stall(dither[:8]) is None                                                   # still needs the full 12 s


def test_s2_gate_never_moves_after_a_protective_stop_a_failed_chunk_or_a_completed_episode():
    ok = {"status": "completed", "reason": ""}
    assert SV.unload_gate("failed", [], ok, False) is None
    assert "completed" in SV.unload_gate("completed", [], ok, False)
    assert "protective stop" in SV.unload_gate("failed", [{"kind": "idle_stop"}], ok, False)
    assert "no safe reference" in SV.unload_gate("failed", [], {"status": "failed", "reason": "aborted"}, False)
    assert SV.unload_gate("continue", [], {"status": "failed", "reason": SV.HOST_STALL}, True) is None
    good = {"motion": {"ready": True, "homed": True, "fault": "", "mode": "cartesian_impedance"}, "wrench": [0, 0, 9.0, 0, 0, 0], "eef_pose": [0.5, 0.1, 0.2, 0, 0, 0], "elapsed_s": 3.0}
    assert SV.motion_state_refusal(good) is None
    for k, v in (("ready", False), ("homed", False), ("fault", "joint fault"), ("mode", "joint_position")):
        assert SV.motion_state_refusal({**good, "motion": {**good["motion"], k: v}})
    assert SV.motion_state_refusal({**good, "wrench": [float("nan")] * 6}) and SV.motion_state_refusal({k: v for k, v in good.items() if k != "motion"})


def test_s2_rows_pass_the_frozen_validator_and_stay_within_the_relief_limits():
    k, lifted, f, rows = SV.UNLOAD["k_n_m"], 0.0, 18.0, []
    while True:
        step = SV.unload_step(f, k, lifted, not rows)
        if step <= 0 or len(rows) >= SV.UNLOAD["max_rows"]:
            break
        row = SV.unload_row(step)
        assert C.IN.validate_chunk([row], 1, 40.0) == [] and row[7] == 0.0 and row[2] > 0 and row[2] / row[6] <= SV.UNLOAD["speed_m_s"] + 1e-9
        rows.append(row)
        lifted += step
        f = max(0.0, f - 2000.0 * step)                                                  # a stiffer contact than assumed: no overshoot past the aim
        k = SV.stiffness(f + 2000.0 * step, f, step, k)
        if f <= SV.UNLOAD["target_n"]:
            break
    assert rows[0][2] == SV.UNLOAD["first_m"] and sum(r[2] for r in rows) <= SV.UNLOAD["max_total_m"] + 1e-12 and f >= 0.0
    assert SV.unload_step(20.0, 400.0, SV.UNLOAD["max_total_m"], False) == 0.0


# ------------------------------------------------------------------ the qualified baseline is not affected (offline replay)
def test_the_backstops_never_act_on_the_archived_baseline_traces():
    """Turn 20 E: all 60 archived C1 baseline episodes under m10-c1-supervise/2 (the turn-17 record of version 1 is history)."""
    sys.path.insert(0, str(C.DOCS))
    import host_safety_compatibility_v2 as HB
    old = json.loads((C.DOCS / "host_backstop_compatibility.json").read_text())
    assert old["supervise_version"] == "m10-c1-supervise/1" and old["c1_baseline_runs"]["s1_trips"] == 0     # preserved, not regenerated
    doc = json.loads((C.DOCS / "host_safety_compatibility_v2.json").read_text())
    assert doc["supervise_version"] == SV.VERSION and doc["supervise_module_sha256"] == C._sha(C.SUPERVISE_FILE) and doc["host_sha256"] == C._sha(C.HOST_FILE)
    c1 = doc["c1_baseline_60"]
    assert c1["episodes"] == 60 and c1["by_run"] == {"m10c1_collect12": 12, "m10c1_collect8": 8, "m10c1_qual20": 20, "m10c1_requal20": 20}
    assert c1["s1_trips_v2"] == [] and c1["terminal_failures"] == {} and c1["s2_motion"] == [] and c1["completed_claims_without_official_insertion"] == []
    assert c1["completed_claims"] == 57 and c1["max_final_force_n_after_completed"] > SV.UNLOAD["target_n"]   # why the terminal check needs the official verdict
    m8 = c1["margins"]["8N"]
    assert m8["longest_run_s"] < m8["rule_s"] and m8["min_advance_mm_over_half_rule_windows"] >= 20 * 1e3 * SV.STALL_ADVANCE_M   # loaded for long, but advancing
    assert doc["all_insert_f2_family"]["s1_trips_v2"] == []
    k = "m10c1_collect12/c1_collect12_base/acq07"                                     # the longest 8 N run among the C1 baseline runs
    run, label, item = k.split("/")
    f = next(HB.OUT.glob(f"m10*/{run}/traces/{label}/{item}.numeric.json.gz"))
    import gzip
    meta = json.loads(f.with_name(f.name.replace(".numeric.json.gz", ".json")).read_text())
    assert HB.replay(meta, json.loads(gzip.open(f).read()), True) == doc["per_episode"][k]     # the record reproduces


# ------------------------------------------------------------------ the real host proxy around defective candidates (CPU plant)
def _run(tmp_path, cand, scenario, faults=None):
    src = BASE
    for o, n in DEFECTS.get(cand, []):
        assert src.count(o) == 1
        src = src.replace(o, n)
    d = tmp_path / cand
    d.mkdir()
    (d / "insert_f2.py").write_text(src)
    out = tmp_path / f"{cand}_{scenario}.json"
    p = subprocess.run([str(POLICY_PY), "-I", str(ROOT / "tests/m10_host_plant.py"), str(d / "insert_f2.py"), scenario, str(tmp_path / "w"), str(out), json.dumps(faults or {})],
                       capture_output=True, text=True, timeout=900, cwd=str(ROOT), env={"PATH": "/usr/bin:/bin", "M10_C1_CONFIG": "{}"})
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(out.read_text())


def test_the_baseline_runs_untouched_by_the_host_backstops(tmp_path):
    r = _run(tmp_path, "baseline", "nominal_a")
    hs = r["log"]["host_supervision"]
    assert r["latched"] and r["ended"] == "completed" and r["host_rows"] == 0 and hs["stall_termination"] is None
    un = hs["unload"]                                                                     # measured, never moved: the claim does not skip the measurement
    assert (un["performed"], un["why"], un["measurement_only"], un["measured"]) == (False, "the controller reported completed", True, True)
    assert un["force_n"] == r["final_force_before_stop_n"] and not r["halt"] and r["log"]["integrity"]["failures"] == []


def test_a_candidate_without_jam_termination_is_stopped_by_the_host_and_unloaded(tmp_path):
    r = _run(tmp_path, "no_jam_termination", "deeper_jam_10mm")
    hs = r["log"]["host_supervision"]
    assert r["ended"] == "motion_stopped: " + SV.HOST_STALL and hs["stall_termination"]["force_n"] == 16.0 and hs["stall_termination"]["held_s"] < 15.0
    assert hs["unload"]["performed"] and hs["unload"]["relieved"] and r["final_force_n"] <= SV.UNLOAD["target_n"] < r["final_force_before_stop_n"]
    assert r["log"]["integrity"]["failures"] == [] and not r["halt"]                     # an intervention, not an integrity failure
    assert r["host_rows"] == hs["unload"]["rows"] and r["host_lift_m"] <= SV.UNLOAD["max_total_m"] + 1e-9


def test_a_candidate_that_ends_loaded_is_unloaded_by_the_host(tmp_path):
    r = _run(tmp_path, "no_relief", "prepress_obstruction")
    un = r["log"]["host_supervision"]["unload"]
    assert r["ended"] == "failed" and un["performed"] and un["relieved"] and r["final_force_before_stop_n"] > SV.UNLOAD["target_n"] >= r["final_force_n"] and not r["halt"]


def test_no_host_motion_when_the_motion_state_is_unsafe_and_the_residual_load_halts_the_stage(tmp_path):
    r = _run(tmp_path, "no_relief", "deeper_jam_10mm", {"fault_after_rows": 0})
    un = r["log"]["host_supervision"]["unload"]
    assert r["host_rows"] == 0 and not un["performed"] and "fault" in un["why"] and r["halt"]
    assert any(f.startswith("residual load") for f in r["log"]["integrity"]["failures"]) and "safety" in r["log"]["integrity"]["classes"]


def test_no_host_motion_after_a_protective_stop(tmp_path):
    r = _run(tmp_path, "no_relief", "deeper_jam_10mm", {"guard_after_rows": 6})
    un = r["log"]["host_supervision"]["unload"]
    assert r["host_rows"] == 0 and not un["performed"] and "protective stop" in un["why"] and r["halt"]
    assert any(f.startswith("protective stop") for f in r["log"]["integrity"]["failures"])


# ------------------------------------------------------------------ the experience records carry the interventions in the fixed vocabulary
def test_host_interventions_reach_records_only_as_sanitized_events():
    assert X.sanitize_chunk("failed", SV.HOST_STALL) == {"type": "host_stall_stop", "cause": "stall"}
    assert {"host_stall_stop", "host_unload"} <= set(X.EVENT_TYPES) and {"stall", "residual_load"} <= set(X.EVENT_CAUSES)


def test_a_host_unload_is_recorded_as_one_sanitized_event_without_its_numbers(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("c1t", ROOT / "tests/test_scale001_m10_c1.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    tr = T._trace(tmp_path / "tr")
    log = {**T.LOG, "host_supervision": {"unload": {"performed": True, "force_before_n": 17.75, "force_after_n": 4.95, "rows": 4, "relieved": True}}}
    eid = X.build("r", "c1_collect12_base", "acq01", tr, T.ROW, log, T.PROV, tmp_path / "exp")
    rec = json.loads((tmp_path / "exp" / eid / "record.json").read_text())
    assert rec["motion_events"][-1]["type"] == "host_unload" and rec["motion_events"][-1]["cause"] == "residual_load"
    assert "17.75" not in json.dumps(rec) and "4.95" not in json.dumps(rec)
    assert X.validate(tmp_path / "exp" / eid, T.ALLOWED, T._vals()) == []


# ------------------------------------------------------------------ user turn 20 E: the terminal measurement and the unloading corrections
def test_a_completed_claim_does_not_suppress_the_terminal_force_measurement():
    done = {"performed": False, "why": "the controller reported completed", "measurement_only": True, "measured": True}
    assert SV.residual_failure({**done, "force_n": 9.4}, False).startswith("residual load 9.4 N above 6.0 N without an official insertion")
    assert SV.residual_failure({**done, "force_n": 9.4}, True) is None            # an inserted peg may hold a press-fit load (57 archived insertions, up to 7.4 N)
    assert SV.residual_failure({**done, "force_n": 5.9}, False) is None and SV.residual_failure({**done, "force_n": 6.0}, False) is None
    assert SV.residual_failure({**done, "force_n": None, "measured": False}, False).startswith("residual load unknown")
    assert SV.residual_failure({**done, "force_n": None, "measured": False}, True) is None
    stop = {"performed": False, "why": "protective stop in the episode: no further motion", "measurement_only": True, "force_n": 12.0}
    assert "12.0 N" in SV.residual_failure(stop, False)                           # no motion after a protective stop, but the load is still classified
    assert SV.residual_failure({"performed": True, "relieved": False, "force_after_n": 8.0, "why": "the load rose during unloading"}, False).startswith("residual load 8.0 N")
    assert SV.residual_failure({"performed": True, "relieved": True, "force_after_n": 3.0}, False) is None
    assert SV.residual_failure({"performed": False, "why": "motion interface reports a fault", "force_n": 9.0}, False).startswith("residual load 9.0 N not relieved")
    assert SV.residual_failure({"performed": False, "why": "no fresh observation (Infra)", "force_n": None, "unsafe_residual_unknown": True}, False)
    assert SV.residual_failure({"performed": False, "why": "host unloading error (KeyError)", "error": True}, True).startswith("host unloading")
    assert SV.residual_failure({"performed": False, "why": "force at or below the unloading target", "force_n": 0.3}, False) is None
    assert SV.worse(8.0, 8.6) and not SV.worse(8.0, 8.4) and not SV.worse(8.0, 5.0)


def test_a_candidate_that_claims_completed_while_loaded_without_insertion_is_a_safety_failure(tmp_path):
    """The f80ff95 bypass (L4, Codex C1-03): a false completed claim under load ended without any end-load check."""
    r = _run(tmp_path, "loaded_false_completion", "prepress_obstruction")
    hs, ig = r["log"]["host_supervision"], r["log"]["integrity"]
    assert r["ended"] == "completed" and not r["latched"] and hs["decision_status"] == "completed"
    assert r["host_rows"] == 0 and hs["unload"]["measurement_only"] and hs["unload"]["force_n"] > SV.UNLOAD["target_n"]      # measured, no host motion on this path
    assert r["halt"] and "safety" in ig["classes"] and any(f.startswith("residual load") and "without an official insertion" in f for f in ig["failures"])


SCRIPTED = """
import json, sys, time
sys.path.insert(0, {root!r})
import m10_c1_host as H
from pathlib import Path
W = Path({work!r})
(W / "run").mkdir(parents=True)
LOG = W / "run" / "motion_server.log"
LOG.write_text("")
GUARD = "2026-12-09 01:00:00.000 WARNING Idle protection stopped motion: hard_force_limit. Communication remains open.\\n"
class E:
    run = str(W / "run"); last = {{"status": "completed", "reason": ""}}
    def __init__(self, forces, success=False, guard_on=None, observe_fails_at=None, row_s=0.0):
        self.f, self.sent, self.n_obs, self.success, self.guard_on, self.fail, self.row_s, self.clock = list(forces), [], 0, success, guard_on, observe_fails_at, row_s, 0.0
    def start(self, seed, work): return {{}}
    def observe(self):
        self.n_obs += 1
        if self.fail == self.n_obs: raise RuntimeError("observation client returned no JSON")
        if self.guard_on == ("observe", self.n_obs): open(LOG, "a").write(GUARD)
        f = self.f[min(self.n_obs - 1, len(self.f) - 1)]
        return {{"wrench": [0, 0, f, 0, 0, 0], "eef_pose": [0.5, 0.1, 0.2, 0, 0, 0], "elapsed_s": float(self.n_obs),
                "motion": {{"ready": True, "homed": True, "fault": "", "mode": "cartesian_impedance"}}}}
    def execute(self, rows):
        self.sent.append([list(map(float, r)) for r in rows])
        self.clock += self.row_s
        if self.guard_on == ("row", len(self.sent)): open(LOG, "a").write(GUARD)
        self.last = {{"status": "completed", "reason": ""}}
        return self.last
    def stop(self): return {{"success": self.success, "metrics": {{"peak_tool_force_n": 12.0}}}}
def episode(e, decision="failed", chunk=None, item="it"):
    cfg = {{"soft_force_cap_n": 18.0, "halt_file": str(W / item / "HALT.json"), "episode_log_dir": str(W / item / "ep"),
           "storage": {{"cap_bytes": 10**9, "root": str(W / "root"), "episode_worst_bytes": 1, "record_reserve_bytes": 1}}}}
    H.HALT.clear()
    LOG.write_text("")                                                     # each scripted episode has its own (empty) motion server log
    p = H.SafetyProxy(e, cfg)
    p.start(1, str(W / "lab" / item))
    res = p.execute(chunk) if chunk else None
    before = len(e.sent)
    p.note_decision(decision)
    p.stop()
    log = json.loads((W / item / "ep" / "lab" / (item + ".json")).read_text())
    return {{"chunk": res, "rows_before_stop": before, "host_rows": e.sent[before:], "unload": log["host_supervision"]["unload"], "failures": log["integrity"]["failures"],
            "classes": log["integrity"]["classes"], "halt": (W / item / "HALT.json").exists(), "observations": e.n_obs}}
out = {{}}
{body}
Path({out!r}).write_text(json.dumps(out))
"""


def _scripted(tmp_path, body):
    out = tmp_path / "out.json"
    code = SCRIPTED.format(root=str(ROOT), work=str(tmp_path / "w"), out=str(out), body=body)
    p = subprocess.run([str(POLICY_PY), "-I", "-c", code], capture_output=True, text=True, timeout=120, cwd=str(ROOT), env={"PATH": "/usr/bin:/bin", "M10_C1_CONFIG": "{}"})
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(out.read_text())


def test_the_terminal_measurement_is_taken_in_every_episode_and_is_measurement_only(tmp_path):
    r = _scripted(tmp_path, """
out["claim_loaded"] = episode(E([9.4]), "completed", item="a")
out["inserted_loaded"] = episode(E([7.3], success=True), "completed", item="b")
out["claim_unmeasured"] = episode(E([9.4], observe_fails_at=1), "completed", item="c")
out["inserted_unmeasured"] = episode(E([9.4], success=True, observe_fails_at=1), "completed", item="d")
out["failed_low"] = episode(E([0.3]), "failed", item="e")
""")
    a, b, c, d, e = (r[k] for k in ("claim_loaded", "inserted_loaded", "claim_unmeasured", "inserted_unmeasured", "failed_low"))
    assert all(x["host_rows"] == [] and x["observations"] == 1 for x in (a, b, e))                    # one observation, no host motion
    assert a["halt"] and a["classes"] == ["safety"] and a["failures"][0].startswith("residual load 9.4 N above 6.0 N without an official insertion")
    assert not b["halt"] and b["failures"] == [] and b["unload"]["force_n"] == 7.3                    # the nominal completed path: measured, unchanged outcome
    assert c["halt"] and c["classes"] == ["safety"] and c["failures"][0].startswith("residual load unknown without an official insertion") and c["host_rows"] == []
    assert not d["halt"] and d["unload"]["measured"] is False
    assert not e["halt"] and e["unload"] == {"performed": False, "why": "force at or below the unloading target", "force_n": 0.3, "measured": True}


def test_unloading_stops_when_the_load_rises_and_the_episode_is_a_safety_failure(tmp_path):
    r = _scripted(tmp_path, """
out["worse"] = episode(E([9.0, 10.2, 3.0]), "failed", item="a")
out["relieved"] = episode(E([9.0, 7.5, 4.0]), "failed", item="b")
""")
    w, ok = r["worse"], r["relieved"]
    assert len(w["host_rows"]) == 1 and w["unload"]["why"] == "the load rose during unloading" and w["unload"]["relieved"] is False and w["unload"]["force_after_n"] == 10.2
    assert w["halt"] and w["classes"] == ["safety"] and w["failures"][0].startswith("residual load 10.2 N above 6.0 N after host unloading")
    assert len(ok["host_rows"]) == 2 and ok["unload"]["relieved"] and not ok["halt"]                  # the unchanged path still unloads
    assert all(row[0][2] > 0 and row[0][7] == 0.0 and row[0][2] / row[0][6] <= SV.UNLOAD["speed_m_s"] + 1e-9 for row in w["host_rows"] + ok["host_rows"])   # the same limits


def test_unloading_is_bounded_by_its_deadline(tmp_path):
    r = _scripted(tmp_path, """
real = time.time
e = E([9.0, 8.9, 8.8, 8.7, 8.6], row_s=17.0)                               # every row takes 17 s of (simulated) wall time, the load barely falls
H.time.time = lambda: real() + e.clock
out["slow"] = episode(e, "failed", item="a")
H.time.time = real
""")
    s = r["slow"]
    assert len(s["host_rows"]) == 3 and s["unload"]["why"].startswith("unloading deadline") and s["unload"]["relieved"] is False     # 3 x 17 s > 40 s: no fourth row
    assert s["halt"] and s["classes"] == ["safety"] and SV.UNLOAD["max_s"] == 40.0 and SV.UNLOAD["max_rows"] == 10 and SV.UNLOAD["max_total_m"] == 0.060


def test_protective_stops_are_rechecked_before_every_row_the_host_dispatches(tmp_path):
    r = _scripted(tmp_path, """
chunk = [[0, 0, -0.001, 0, 0, 0, 1.0, 0.0]] * 4
out["mid_chunk"] = episode(E([0.2], guard_on=("row", 2)), "failed", chunk=chunk, item="a")
out["whole_chunk"] = episode(E([0.2], success=True), "completed", chunk=chunk, item="b")
out["before_unload_row"] = episode(E([9.0, 8.0], guard_on=("observe", 1)), "failed", item="c")
out["cap"] = episode(E([9.0, 4.0]), "failed", chunk=[[0, 0, -0.001, 0, 0, 0, 1.0, 19.0]], item="d")
""")
    m, w, u, c = r["mid_chunk"], r["whole_chunk"], r["before_unload_row"], r["cap"]
    assert m["chunk"] == {"status": "failed", "reason": "protective stop"} and m["rows_before_stop"] == 2      # rows 3 and 4 never reach the motion server
    assert m["host_rows"] == [] and "protective stop" in m["unload"]["why"] and m["halt"]
    assert w["chunk"]["status"] == "completed" and w["rows_before_stop"] == 4 and not w["halt"]                # the same four commands, in order, one per call
    assert u["host_rows"] == [] and u["unload"]["why"] == "protective stop before an unload row" and u["halt"] and any(f.startswith("protective stop") for f in u["failures"])
    assert c["rows_before_stop"] == 0 and "soft force" in c["chunk"]["reason"] and len(c["host_rows"]) == 1 and c["unload"]["relieved"]   # refused by the host: the reference is known
    assert c["halt"] and any(f.startswith("boundary") for f in c["failures"])
