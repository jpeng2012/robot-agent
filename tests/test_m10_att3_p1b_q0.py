"""ATT3-P1b Q0 (development-only qualification of the live path) and D19: CPU tests. No simulator, GPU or model call.

The Q0 path is tested through the production code it reuses: the real P1a pilot launcher (`p1b_pilot.launch_round`,
reserve, cap, RUN.json), the real `p1b_pilot.worker` closure (refusal mode) with Q0's gate, jobs and arms, the real
`p1b_branch.phases` on the D2 fake world, the real sandbox (bubblewrap) for every host-authored artifact, the real host
controls, scoring, adjudication and feedback. Faked only at the boundaries: the simulator episode (the fake world),
the GPU probe and clock, the preflight (it runs this suite) and, in the integration test only, the CPU planner (the
deployed planner is tested on its own below)."""
import contextlib
import copy
import functools
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att2_p2b_d2 as D2T  # noqa: E402  (fake world)
import test_m10_att3_p1b as T  # noqa: E402
import test_m10_att3_p1b_core as CORE  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (autouse fixture)

import p1a_outcome as PO  # noqa: E402
import p1b_apply as AP  # noqa: E402
import p1b_controls as CT  # noqa: E402
import p1b_interface as I  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_reference as REF  # noqa: E402
import p1b_runner as RN  # noqa: E402
import p1b_session as SE  # noqa: E402

ARCHIVE = (P1A / "attempt2/outputs").exists()
needs_archive = pytest.mark.skipif(not ARCHIVE, reason="P1a attempt-2 archive not present")
needs_bwrap = pytest.mark.skipif(not Path("/usr/bin/bwrap").exists(), reason="bubblewrap not installed")
WIDE = ((-0.5, 0.5), (-0.5, 0.5))                                       # the fake world's scale (its goals lie outside the deployed box)


# ================================================================== the cases and the host-authored artifacts
def test_q0_reads_the_archive_of_development_cases_only():
    """Codex Q0: a development-only projection of P1a's archive; any other key is refused before the archive is read."""
    dev = sorted(Q.dev_keys())
    rows = {**{k: {"k": k} for k in dev}, "hidden_regression@clean": {"k": "x"}, "hidden_unexposed@nominal": {"k": "y"}}
    assert sorted(Q.dev_rows(lambda: rows)) == dev
    read = []
    with pytest.raises(PermissionError):
        Q.archived_dev("hidden_unexposed@nominal", lambda k: read.append(k))
    assert read == [] and Q.archived_dev(dev[0], lambda k: ("S", k)) == ("S", dev[0])


def test_the_execution_cases_follow_the_predetermined_rule():
    assert Q.exec_cases() == Q.EXEC_CASES == ("D01", "D06")
    audit = {"cases": {"A": {"category": "E1", "fragile": False, "min_clearance_m": 0.001}, "B": {"category": "E1", "fragile": True, "min_clearance_m": 0.9},
                       "C": {"category": "E2", "fragile": False, "min_clearance_m": 0.8}, "D": {"category": "E1", "fragile": False, "min_clearance_m": 0.004},
                       "E": {"category": "E1", "fragile": False, "min_clearance_m": 0.003}}}
    assert Q.exec_cases(audit) == ("D", "E")                            # E1, not fragile, the two largest clearances
    assert {j[0] for j in Q.plan_jobs("q0e")} == {"export"} and len(Q.plan_jobs("q0e")) == len(Q.dev_panel())
    li = {e["case"]: e["list_index"] for e in Q.dev_panel()}
    assert Q.plan_jobs("q0x") == [("refusal", li["D01"], 0), ("refusal", li["D06"], 1)]
    for bad in ("0", "1", "final", "early"):
        with pytest.raises(ValueError):
            Q.plan_jobs(bad)


@needs_archive
def test_the_q0_arms_pass_the_agents_static_gate_are_deterministic_and_name_no_case():
    arts = Q.q0_artifacts()
    assert [a["label"] for a in arts] == ["K_HS", "K_HX", "W_D01", "W_D02", "W_D05", "W_D06", "W_D11", "W_D15", "Q0_POS", "Q0_NEG_INVALID", "Q0_NEG_CRASH"]
    assert [a["sha256"] for a in arts] == [a["sha256"] for a in Q.q0_artifacts()]
    toks = PI.panels()["protected_tokens"]
    for a in arts:
        assert RN.membership_problems(a["code"], toks) == 0, a["label"]
        if a["q0_role"] != "host_control":                               # the controls run on the host (p1b_controls)
            assert RN.static_problems(a["code"]) == [], a["label"]
        assert Q._sha(a["code"]) == a["sha256"]


@needs_archive
def test_the_positive_control_is_p1a_executed_b1_plan_at_d01_and_the_witnesses_are_the_stored_sequences():
    import p1b_gap_analysis as GA
    key = next(e["key"] for e in Q.dev_panel() if e["case"] == "D01")
    run = GA.rows()[key]["branches"]["refusal"]["runs"]["B1"]["1"]
    assert run["executed"] and run["decision"]["available"]             # executed in P1a from a matched start
    pos = Q.positive_row()
    S = PI.ARCHIVED_E0_ST(key)
    for st in S:
        assert all(repr(float(v)) in pos["code"] for v in st[:3])
    for s in run["decision"]["plan"]["steps"]:
        assert all(repr(float(v)) in pos["code"] for v in s["target"])
    opp = json.loads(Q.OPPORTUNITY.read_text())
    for w in Q.witness_rows():
        x = opp["cases"][w["label"][2:]]
        assert x["category"] == "E1" and all(repr(float(v)) in w["code"] for s in x["sequence"] for v in s["target"])


@needs_bwrap
def test_a_host_authored_artifact_proposes_on_its_state_only_and_the_negative_controls_are_refused():
    v = T.make_view()
    st = [o["pose"] for o in v["objects"]]
    g = v["objects"][0]["goal"]
    seq = [(0, "goal", g[0] + 0.005, g[1], g[2], 45.0), (1, "buffer", 0.0, 0.15, 0.3, 0.0)]
    code = Q.artifact_source("W_X", st, seq)
    assert RN.static_problems(code) == []
    r = RN.run(code, v)
    out = r["output"]
    assert r["stage"] == "valid" and out["apply"] is True and out["partial"] is False
    q = [{"object": 0, "kind": "goal", "x": g[0] + 0.005, "y": g[1], "yaw": g[2]}, {"object": 1, "kind": "buffer", "x": 0.0, "y": 0.15, "yaw": 0.3}]
    assert out["queue"] == q and out["targets"] == q
    assert out["candidates"] == [{"object": 0, "axis_deg": 45.0, "flip": f, "height_m": 0.007, "tilt_deg": 0.0} for f in (0, 1)]   # axis 0 exists: none for object 1
    # attempt 2: recognition within p1b_equiv.RECOGNITION (10 mm Euclidean, 0.1 rad wrapped), the same gate as EQ.recognises
    for dx, dy, dyaw, applies in ((0.006, 0.006, 0.0, True), (0.008, 0.0, 0.09, True), (0.0, 0.0, 6.283185307179586 + 0.05, True),
                                  (0.008, 0.008, 0.0, False), (0.0, 0.0, 0.11, False), (0.0, 0.0, -6.283185307179586 - 0.11, False)):
        moved = copy.deepcopy(v)
        moved["objects"][2]["pose"][0] += dx
        moved["objects"][2]["pose"][1] += dy
        moved["objects"][2]["pose"][2] += dyaw
        assert Q.EQ.recognises([o["pose"] for o in moved["objects"]], st) is applies
        moved = I.seal({k: x for k, x in moved.items() if k != "view_id"})
        r2 = RN.run(code, moved)
        assert r2["stage"] == "valid" and r2["output"]["apply"] is applies, (dx, dy, dyaw)
        if not applies:
            assert r2["output"]["queue"] is None                        # another state: declined
    fewer = copy.deepcopy(v)
    fewer["objects"] = fewer["objects"][:-1]
    fewer = I.seal({k: x for k, x in fewer.items() if k != "view_id"})
    assert RN.run(code, fewer)["output"]["apply"] is False              # another object count: declined
    for lab, src in Q.NEG.items():
        rn = RN.run(src, v)
        assert rn["output"] is None and (rn["interface_error"] or rn["error"]), lab


# ================================================================== authorization: the GO, the lifecycle, the worker gate
def arts_small():
    return [{**a, "q0_role": "host_control"} for a in CT.artifacts()] + [Q._row(k, v, "negative_control") for k, v in Q.NEG.items()]


def authorize_q0(tmp_path, monkeypatch, arts):
    out = tmp_path / "out_q0"
    monkeypatch.setattr(Q, "OUT", out)
    monkeypatch.setattr(Q, "CONSUMED", out / "GO_CONSUMED.jsonl")
    monkeypatch.setattr(Q, "GO", tmp_path / "GO_p1b_q0_att5.json")
    amend = tmp_path / "P1B_Q0_ATTEMPT5_AMENDMENT.md"
    amend.write_text("the attempt-5 amendment under test\n")
    monkeypatch.setattr(Q, "AMENDMENT", amend)
    monkeypatch.setattr(Q, "q0_artifacts", lambda **kw: copy.deepcopy(arts))
    monkeypatch.setattr(Q, "preflight", lambda: {"ok": True, "stub": "the preflight runs this suite"})
    monkeypatch.setattr(PI, "OUT", tmp_path / "core_out")               # the core's directory is never written by Q0
    monkeypatch.setattr(PI, "CONSUMED", tmp_path / "core_out" / "GO_CONSUMED.jsonl")
    Q.GO.write_text(json.dumps(Q.go_template()))
    return out


def test_the_q0_go_binds_scope_cap_worker_no_paid_call_design_code_arms_and_cases(tmp_path, monkeypatch):
    arts = arts_small()
    authorize_q0(tmp_path, monkeypatch, arts)
    assert Q.go_check()["ok"] and Q.go_check(step="export", starting=True)["ok"]
    good = json.loads(Q.GO.read_text())
    assert good["scope"] == ["q0"] and good["hard_cap_gpu_worker_hours"] == 2.0 and good["workers"] == 1 and good["api_usd"] == 0
    assert good["attempt"] == 5 and good["amendment_sha256"] == Q.sha(Q.AMENDMENT) and good["protocol_sha256"] == Q.sha(Q.PROTOCOL)
    assert good["q0_7b"] == {"case": "D01", "eligible_arms": ["W_D01", "K_HX"], "repeats": 3}   # frozen before the launch
    bad = {"experiment": "ATT3-P1B", "scope": ["q0", "export"], "hard_cap_gpu_worker_hours": 2.5, "workers": 2, "api_usd": 5,
           "paid_authorization": "x.json", "design_sha256": "0" * 64, "exec_cases": ["D01", "D02"], "attempt": 1,
           "amendment_sha256": "0" * 64, "protocol_sha256": "0" * 64}
    for k, v in bad.items():
        Q.GO.write_text(json.dumps({**good, k: v}))
        assert not Q.go_check(step="export", starting=True)["ok"], k
    Q.GO.write_text(json.dumps({**good, "sha256": {**good["sha256"], "docs/scale001/m10/ddce/att3/p1b/p1b_q0.py": "0" * 64}}))
    assert any("code differs" in w for w in Q.go_check()["why"])
    Q.GO.write_text(json.dumps({**good, "artifacts_sha256": {**good["artifacts_sha256"], "K_HX": "0" * 64}}))
    assert any("artifacts differ" in w for w in Q.go_check()["why"])
    Q.GO.write_text(json.dumps(good))
    with monkeypatch.context() as mp:                                   # a consumed GO (attempt 1's) is never reused
        mp.setattr(Q, "CONSUMED_GOS", (Q.sha(Q.GO),))
        assert any("consumed by an earlier Q0 attempt" in w for w in Q.go_check()["why"])
    Q.GO.unlink()
    assert "not authorized" in Q.go_check()["why"][0]


def test_attempt_5_never_reuses_an_earlier_attempts_go_output_or_protocol_record():
    assert Q.ATTEMPT == 5 and Q.GO.name == "GO_p1b_q0_att5.json" and Q.OUT.name == "att3p1b_q0_att5"
    if Q.GO.exists():                                                   # attempt 5's own GO (written at authorization): never a consumed one
        assert Q.sha(Q.GO) not in Q.CONSUMED_GOS and json.loads(Q.GO.read_text())["attempt"] == 5
    for d in ("att3p1b_q0", "att3p1b_q0_att2", "att3p1b_q0_att3", "att3p1b_d09", "att3p1b_q0_att4"):   # every consumed GO is one of those refused
        f = Q.ROOT / "out" / d / "GO_CONSUMED.jsonl"
        if f.exists():
            assert {json.loads(x)["go_sha256"] for x in f.read_text().splitlines() if x.strip()} <= set(Q.CONSUMED_GOS)
    assert Q.CONSUMED_GOS == tuple(Q.sha(Q.HERE / f) for f in ("GO_p1b_q0.json", "GO_p1b_q0_att2.json", "GO_p1b_q0_att3.json", "GO_p1b_d09.json",
                                                                 "GO_p1b_q0_att4.json"))
    assert Q.CONSUMED_GOS[4] == "72748ac98e68072c32085cffa0746b33ddc8ee0c56b2dfdf24a872c25f945b92"
    assert Q.CONSUMED_GOS[0] == "509b29601eb38039d7f86dbeab102d891fffeefa270adcf124d549aea4da0cf6"
    assert Q.CONSUMED_GOS[2] == "bc1bd1322a18cfeef0e50207404681c25db8ad1817052e197b339a98745265a7"
    assert Q.DESIGN.name == "P1B_Q0_QUALIFICATION.md" and Q.AMENDMENT.name == "P1B_Q0_ATTEMPT5_AMENDMENT.md" and Q.AMENDMENT.exists()
    assert Q.PROTOCOL.name == "P1B_Q0_ATTEMPT4_PROTOCOL.md" and Q.PROTOCOL.exists()
    assert Q.GEN_CASE == Q.POS_CASE == "D01" and Q.GEN_ARMS == ("W_D01", "K_HX") and Q.REPEATS == 3
    for f in ("P1B_Q0_ATTEMPT2_AMENDMENT.md", "P1B_Q0_ATTEMPT3_AMENDMENT.md", "P1B_Q0_ATT3_FREEZE.sha256", "P1B_Q0_ATT3_STOP_REPORT.md",
              "p1b_equiv_retro.json", "P1B_D09_RESULTS.md", "P1B_Q0_ATT4_FREEZE.sha256", "P1B_Q0_ATT4_FREEZE_MANIFEST.json",
              "P1B_Q0_ATT4_STOP_REPORT.md", "q0_evidence/run4_execute_stopped/Q0_RESULT.json"):               # the earlier attempts' records are preserved
        assert (Q.HERE / f).exists(), f
    assert (Q.POS_TOL, Q.YAW_TOL) == (Q.EQ.RECOGNITION["pos_m"], Q.EQ.RECOGNITION["yaw_rad"])
    assert Q.EXEC_CASES == ("D01", "D06") and Q.PERCEPTION_SENSITIVE == ("D09",)   # the predetermined cases; D09 stays in the panel


def test_the_q0_go_is_not_a_core_go_and_the_core_go_is_not_a_q0_go(tmp_path, monkeypatch):
    authorize_q0(tmp_path, monkeypatch, arts_small())
    q0 = Q.GO.read_text()
    core_go = tmp_path / "GO_p1b_pilot.json"
    core_go.write_text(q0)                                              # a Q0 record where the core reads its GO
    monkeypatch.setattr(PI, "GO", core_go)
    monkeypatch.setattr(PI, "frozen_check", lambda: {"ok": True, "sha256": "f" * 64})
    g = PI.go_check(phase="export", starting=True)
    assert not g["ok"] and any("not an ATT3-P1B record" in w for w in g["why"])
    CORE.authorize(tmp_path / "core", monkeypatch)                      # a valid core GO where Q0 reads its GO
    Q.GO.write_text(PI.GO.read_text())
    g = Q.go_check(step="export", starting=True)
    assert not g["ok"] and any("not an ATT3-P1B-Q0 record" in w for w in g["why"])


def test_the_q0_lifecycle_runs_each_step_once_in_order():
    L = Q.lifecycle
    assert L("export", "g", ["q0"], [], True) == []
    assert "has not ended complete" in L("cpu", "g", ["q0"], [], True)[0]
    rows = [{"event": "start", "step": "export", "go_sha256": "g"}]
    assert L("export", "g", ["q0"], rows, False) == [] and L("export", "h", ["q0"], rows, False)
    assert any("already started" in w for w in L("export", "g", ["q0"], rows, True))
    rows.append({"event": "end", "step": "export", "go_sha256": "g", "outcome": "stopped"})
    assert L("cpu", "g", ["q0"], rows, True) and L("export", "g", ["q0"], rows, False)
    rows[-1]["outcome"] = "complete"
    assert L("cpu", "g", ["q0"], rows, True) == [] and "has not ended complete" in L("execute", "g", ["q0"], rows, True)[0]
    for scope in (["export"], ["q0", "final"], "q0", None):
        assert "scope must be exactly" in L("export", "g", scope, [], True)[0]
    assert L("final", "g", ["q0"], [], True) == ["unknown Q0 step 'final'"]


def test_a_q0_worker_needs_a_q0_round_the_q0_go_a_running_step_and_an_unfinished_round(tmp_path, monkeypatch):
    out = authorize_q0(tmp_path, monkeypatch, arts_small())
    for rnd in ("0", "1", "final", "early"):
        with pytest.raises(SystemExit, match="not a Q0 round"):
            Q.worker_gate(rnd)
    with pytest.raises(SystemExit, match="not running under this GO"):
        Q.worker_gate("q0e")
    Q._consume("start", "export", Q.sha(Q.GO))
    try:                                                                # a refusal with its reason, never a crash on the missing round
        Q.worker_gate("q0e")
        why = "admitted"
    except SystemExit as e:
        why = str(e)
    except Exception as e:  # noqa: BLE001
        why = f"crashed: {type(e).__name__}"
    assert "no Q0 round in progress" in why, why
    (out / "roundq0e").mkdir(parents=True)
    (out / "roundq0e" / "RUN.json").write_text(json.dumps({"processes": []}))
    assert Q.worker_gate("q0e") == []
    (out / "roundq0e" / "RUN.json").write_text(json.dumps({"processes": [], "finished": "t"}))
    with pytest.raises(SystemExit, match="has finished"):
        Q.worker_gate("q0e")
    Q.GO.unlink()
    with pytest.raises(SystemExit, match="not authorized"):
        Q.worker_gate("q0e")
    with pytest.raises(SystemExit, match="not a Q0 round"):             # the core's worker path refuses Q0 rounds too
        with Q.as_q0():
            PI.worker("final", 0, 0)


# ================================================================== the production path on the fake world
class QBench(T.FakeBench):
    OBJECTS = {f"k:{o}": {"shape": "cylinder"} for o in ("a", "b", "c")}           # the fake simulator's keys

    @staticmethod
    def half_extents(key):
        return [0.03, 0.03, 0.025]


def fw_env(fake_w53, monkeypatch, k, Env0):
    E = D2T.episode(fake_w53, W=T.p1b_world(monkeypatch))
    env = Env0(E.B, E.W.W59, E.st, k, E.st.traces[k], D2T.TASK, D2T.DEFS, E.ctl, E.raw, goal_fn=D2T.fake_goals)
    env.goal_fn = PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    return E, env


def fw_view(env):
    L = env.L
    return AP.view_from_model(L["refs"]["m"], tuple(tuple(x) for x in L["st_c"]), 3, 0, "refusal", refused=(L["i"], L["tgt"]), bench=QBench)


def fake_plan_check(snap, out):
    sel = bool(out["queue"] or out["targets"])
    return {"valid": True, "action": "SELECT" if sel else "ABSTAIN", "steps": out["queue"] or [], "joint_margin_unverified_evaluations": 1,
            "reason": None if sel else "stub planner: nothing proposed"}


K_OF = {"D01": 0, "D06": 1}                                             # the fake world's replan and terminal sites


@pytest.mark.parametrize("k", [0, 1])
def test_the_export_recomputes_the_library_decisions_at_its_own_state_without_executing(monkeypatch, fake_w53, k):
    """`p1b_pilot.library_at_S` (the export closure's call) on the fake world: the five arms' repeat-1 decisions are
    the ones the refusal-mode branch phases make at the same S, nothing is dispatched, and a failure is recorded as
    missing (a safety stop is not swallowed)."""
    import p1a_pilot as PP
    import p1b_branch as GB
    import v2_f046_worker as M46
    monkeypatch.setattr(I, "BOX", WIDE)
    monkeypatch.setattr(M46, "B", QBench)
    Env0 = PP.BR.Env
    _, env = fw_env(fake_w53, monkeypatch, k, Env0)
    _, _, _, _, _, start = PP.PB._prepare(env, "EXPORT", 1, "export at S")
    env.start_digest.setdefault(1, start)
    moves, phase, restores, restore = len(env.guard.moves), env.guard.phase, [], env.restore
    monkeypatch.setattr(env, "restore", lambda why: (restores.append(why), restore(why))[1])
    lib = PI.library_at_S(env, PP.BR, PP.PB, GB.LIBRARY, GB.P.SafetyStop)
    assert restores and restores[-1] == "after the library decisions at S"   # S is restored for the arms that follow
    assert set(lib["arms"]) == set(GB.LIBRARY) == {"C1", "C2", "B1", "B3", "B13"} and lib["repeat"] == 1
    assert all(isinstance(x.get("decision"), dict) and "available" in x["decision"] for x in lib["arms"].values()), lib["arms"]
    assert all(x["decision"].get("start_digest_equal") for x in lib["arms"].values())      # decided at the repeat's matched start
    assert len(env.guard.moves) == moves and env.guard.phase == phase and lib["authority_calls"] == []   # nothing executed
    json.dumps(lib, default=str)
    _, env2 = fw_env(fake_w53, monkeypatch, k, Env0)                    # the refusal-mode phases at the same S
    ph = GB.phases(env2, [], GB.Kit(M46.B), library=True)
    for arm in GB.LIBRARY:
        d, r = lib["arms"][arm]["decision"], ph["runs"][arm][1]["decision"]
        assert d["available"] == r["available"] and PP.PB._sig(d) == PP.PB._sig(r), arm
    _, env3 = fw_env(fake_w53, monkeypatch, k, Env0)
    _, _, _, _, _, start = PP.PB._prepare(env3, "EXPORT", 1, "export at S")
    env3.start_digest.setdefault(1, start)

    def boom(env, kind, r):
        raise RuntimeError("planner unavailable")
    with monkeypatch.context() as mp:
        mp.setattr(PP.PB, "decision_check", boom)
        lib = PI.library_at_S(env3, PP.BR, PP.PB, GB.LIBRARY, GB.P.SafetyStop)
    assert all("missing" in lib["arms"][a] and "planner unavailable" in lib["arms"][a]["missing"] for a in PP.PB.NEW)
    assert all("decision" in lib["arms"][a] for a in ("C1", "C2")) and env3.guard.phase == phase

    def stop(env, kind, r):
        raise GB.P.SafetyStop("a safety stop")
    with monkeypatch.context() as mp, pytest.raises(GB.P.SafetyStop):
        mp.setattr(PP.PB, "decision_check", stop)
        PI.library_at_S(env3, PP.BR, PP.PB, GB.LIBRARY, GB.P.SafetyStop)
    assert env3.guard.phase == phase


def PP_rows(stage):
    import p1a_pilot as PP
    return PP.rows(stage)


def synthetic_reference(stage, e):
    """A sealed reference of a case the fake world does not hold (a capture that is never replayed in Q0)."""
    comp = {c: {"of": e["case"], "component": c} for c in REF.EXACT}
    comp.update(physics="p", rng="r", initial_scene={"valid": True, "state_hash": "h", "physics_digest": "p"}, actions=[], policy_channel=[], observer_channel=[],
                step_digests={"digests": []})
    return REF.write(PI.reference_path(stage, e["key"]), REF.build(comp))


def q0_production(tmp_path, monkeypatch, fake_w53, tamper=None, observer_images=3):
    """Q0's export, cpu and execute steps through the production launcher and worker closure on the fake world."""
    import p1a_pilot as PP
    import v2_f046_worker as M46
    monkeypatch.setattr(I, "BOX", WIDE)
    monkeypatch.setattr(M46, "B", QBench)
    Env0 = PP.BR.Env
    views, states = {}, {}
    for c, k in K_OF.items():
        _, env = fw_env(fake_w53, monkeypatch, k, Env0)
        views[c], states[c] = fw_view(env), [list(x) for x in env.L["st_c"]]
    arts = [{**a, "q0_role": "host_control"} for a in CT.artifacts()] + [
        Q._row("W_D06", Q.artifact_source("W_D06", states["D06"], [(1, "goal", 0.3, 0.0825, 0.0, None)]), "witness"),
        # W_D01: one changed (non-host) target on the positive control's case (Q0.7b's eligible witness); Q0_POS: a queue
        # the fake world executes whole (Q0.7a asks for every intended move, not for a novel one)
        Q._row("W_D01", Q.artifact_source("W_D01", states["D01"], [(2, "goal", 0.005, -0.2, 0.0, None)]), "witness"),
        Q._row("Q0_POS", Q.artifact_source("Q0_POS", states["D01"], [(2, "goal", 0.005, -0.2, 0.0, None)]), "positive_control")] + [Q._row(k, v, "negative_control") for k, v in Q.NEG.items()]
    out = authorize_q0(tmp_path, monkeypatch, arts)
    CORE.fake_hardware(monkeypatch)
    monkeypatch.setattr(Q, "cpu_checks", functools.partial(Q.cpu_checks, plan_check=fake_plan_check))
    dev = {e["list_index"]: e for e in Q.dev_panel()}
    env = {"refused": [], "rows": [], "tamper": tamper or {}, "observer_images": observer_images}
    # references: the real record path (p1b_pilot's export closure: observe, build, write) and the real replay path
    # (Q.reference_of's load and checks, observe, admit) on the fake world. Faked: the snapshot (the fake simulator has
    # no kinematics) and the process hooks of `p1b_reference.session` (tested on their own in test_m10_att3_p1b_reference)
    import p1b_branch as GB
    monkeypatch.setattr(AP, "snapshot", lambda m, view: {"view": view})

    @contextlib.contextmanager
    def session(state):
        state["error"] = type("ReplayStop", (GB.P.SafetyStop,), {})
        yield state
    monkeypatch.setattr(REF, "session", session)
    ref0 = Q.reference_of

    def reference_of(rnd, mode, target):
        env["state"] = ref0(rnd, mode, target)
        return env["state"]
    monkeypatch.setattr(Q, "reference_of", reference_of)

    def process_state(E, target, k):                                    # what the session's hooks and the step recorder provide
        st = env["state"]
        E.B.recorder = types.SimpleNamespace(actions=[[0.0, float(k)], [0.1, 0.2]], digests=["d0", f"d{k}"], counts={"deployed": 2})
        ch = REF.Channel(st["mode"], st["ref"]["components"]["policy_channel"] if st["mode"] == "replay" else None, error=st["error"])
        ch.log = ([dict(e, images={"camera3": "w"}) for e in ch.ref] if st["mode"] == "replay" else
                  [{"exact": REF.digest({"seed": i, "case": target["case"]}), "images": {"camera3": "w"}, "chunk": [[0.1 * i]]} for i in range(2)])
        replay = st["mode"] == "replay"                                 # the observer-colour channel, as the session's hook drives it
        och = REF.ObserverChannel(st["mode"], st["ref"]["components"]["observer_channel"] if replay else None, st.pop("observer_store", None) if replay else None,
                                  st["ref"]["seal"] if replay else None, error=st["error"])
        for i in range(env.get("observer_images", 3)):                  # a replaying process renders other pixels (`native`): the recorded ones are served
            och.exchange(("left", "right", "hand")[i % 3], i // 3, 10 * (i // 3), (2, 2, 3), "uint8", bytes((5 * i + j + k + 9 * replay) % 256 for j in range(12)))
        st.update(channel=ch, observer_channel=och, ctl=E.ctl, initial_scene={"valid": True, "state_hash": "h", "physics_digest": f"p{k}"})
        env["tamper"].get((PP.STAGE.name, target["case"]), lambda st, E: None)(st, E)

    def pp_worker(li, job):                                             # p1a_pilot.worker's boundary: one episode, its row
        target = json.loads(PP.MANIFEST.read_text())["panel"][0]
        k = K_OF[target["case"]]
        E, _ = fw_env(fake_w53, monkeypatch, k, Env0)
        monkeypatch.setattr(PP.DP, "select_capture", lambda stack, tgt: (k, "fake world"))
        monkeypatch.setattr(PP.BR, "Env", lambda *a, **kw: fw_env(fake_w53, monkeypatch, k, Env0)[1])
        monkeypatch.setattr(PP.DF.P, "runtime_view", lambda tr: {"fake": True})
        process_state(E, target, k)
        try:
            row = {"key": target["key"], "list_index": li, "job": job, "branches": PP.branch_phase(E.B, E.st, target, D2T.TASK, E.ctl, E.raw)}
        except GB.P.SafetyStop as x:                                    # as p1a_pilot.worker: the row records the stop, the process exits 3
            with open(PP.STAGE / f"w{job:02d}_P1A.jsonl", "a") as f:
                f.write(json.dumps({"key": target["key"], "list_index": li, "job": job, "safety_stop": str(x)}) + "\n")
            raise SystemExit(3) from None
        if "export" in row["branches"]:                                 # the export's capture (identical to the archive: class A)
            er = T.export_row(dev[li])
            row["episode"] = er["episode"]
            row["branches"]["export"].update(runtime=er["branches"]["export"]["runtime"], library=er["branches"]["export"]["library"])
        else:
            row["episode"], row["branches"]["refusal"]["runtime"] = T.capture_of(target["key"])
        with open(PP.STAGE / f"w{job:02d}_P1A.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        env["rows"].append((PP.STAGE.name, target["case"]))

    def spawn_for(rnd):
        def spawn(cmd, log):
            job = PI.CURRENT["job"]
            spec = Q.plan_jobs(rnd)[job]
            try:
                if rnd == "q0e" and dev[spec[1]]["case"] not in K_OF:   # a case the fake world does not hold: its row, snapshot, reference
                    Q.worker_gate(rnd)
                    e = dev[spec[1]]
                    st = Q.OUT / "roundq0e"
                    st.mkdir(parents=True, exist_ok=True)
                    (st / f"{e['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps({"view": views.get(e["case"], T.make_view())}))
                    row = T.export_row(e)
                    row["branches"]["export"]["reference"] = synthetic_reference(st, e)
                    with open(st / f"w{job:02d}_P1A.jsonl", "a") as f:
                        f.write(json.dumps(row) + "\n")
                else:
                    with monkeypatch.context() as mp:
                        mp.setattr(PP, "worker", pp_worker)
                        Q.worker(rnd, spec[1], job)                     # p1b_pilot.worker, Q0's globals, the real closure
            except SystemExit as x:
                env["refused"].append((rnd, str(x)))
                return CORE.Proc(2)
            return CORE.Proc(0)
        return spawn
    monkeypatch.setattr(Q, "spawn_for", spawn_for)
    held = {k: getattr(PI, k) for k in ("OUT", "worker_gate", "plan_jobs", "artifacts_of", "phase_of", "reference_of", "capture_stop")}
    Q.export()
    Q.cpu()
    Q.execute()
    assert {k: getattr(PI, k) for k in held} == held                    # p1b_pilot is restored after every Q0 step
    env.update({"out": out, "arts": arts})
    return env


@needs_bwrap
def test_q0_runs_export_cpu_and_execute_through_the_production_launcher_worker_phases_and_sandbox(tmp_path, monkeypatch, fake_w53):
    env = q0_production(tmp_path, monkeypatch, fake_w53)
    out = env["out"]
    rows = Q.consumption()
    assert [(r["event"], r["step"], r.get("outcome")) for r in rows] == [("start", "export", None), ("end", "export", "complete"), ("start", "cpu", None),
                                                                       ("end", "cpu", "complete"), ("start", "execute", None), ("end", "execute", "complete")]
    assert env["refused"] == [] and env["rows"] == [("roundq0e", "D01"), ("roundq0e", "D06"), ("roundq0x", "D01"), ("roundq0x", "D06")]
    assert not (tmp_path / "core_out").exists()                         # nothing written to the core's directory
    for rnd, n in (("q0e", 15), ("q0x", 2)):
        run = json.loads((out / f"round{rnd}" / "RUN.json").read_text())
        assert run["end"] == "complete" and len(run["processes"]) == n and run["cap_h"] == 2.0
    assert json.loads((out / "roundq0x" / "RUN.json").read_text())["used_before_h"] > 0   # Q0's own cap, accumulated over its rounds
    res = json.loads((out / "Q0_RESULT.json").read_text())
    ck = res["checks"]
    assert res["pass"] and res["stop"] == [], res["stop"]
    pa, pb = ck["q0_7a_queue_execution"], ck["q0_7b_generated_dispatch"]   # attempt 5: two independent checks
    assert pa["pass"] and pa["problems"] == [] and len(pa["per_repeat"]) == 3 and pa["live_uncached_joint_evaluations"] > 0
    assert all(x["ok"] and x["executed"] and x["generated_dispatched"]["queue"] and x["dispatch_trace"] and x["fresh_looks"] > 0 for x in pa["per_repeat"])
    assert pb["pass"] and pb["case"] == "D01" and pb["eligible_arms"] == ["W_D01", "K_HX"] and pb["demonstrated_by"] == ["W_D01"]
    assert pb["contradictory_attribution"] == [] and all(x["dispatched"] and x["moves"]["targets"] for x in pb["arms"]["W_D01"]["repeats"].values())
    assert not pb["arms"]["K_HX"]["demonstrated"]                       # the fake world's K_HX dispatches nothing generated on D01: it never counts
    assert all(len(reps) == 3 and all(x["executed"] and x["restore_ok"] for x in reps.values()) for reps in ck["c0_continuation"].values())
    assert all(p["reservation"]["reserved_usd"] > 0 and p["reservation"]["allowance_first"] == 0.30 for p in ck["q0_10"]["pages"].values())
    assert ck["q0_7_generated_dispatched_by_credible_arm"]["D06"]       # K_HX or the witness dispatched a generated target
    assert ck["negative_controls"]["pass"] and ck["q0_8"]["pass"] and ck["q0_9"]["pass"] and ck["q0_10"]["pass"]
    ik = ck["q0_4_live_uncached_joint_evaluations"]
    assert set(ik["D01"]) >= {"Q0_POS", "K_HX"} and all(isinstance(n, int) for x in ik.values() for n in x.values())   # recorded per decision
    assert ik["D01"]["K_HX"] > 0                                        # the live model evaluated margins it had not cached
    pages = ck["q0_10"]["pages"]
    assert {p.split(":")[0] for p in pages} == {"B_ordinary_logs", "C_structured_evidence"} and all(v["protected_token_hits"] == 0 for v in pages.values())
    assert ck["interface_structurally_excludes_every_credible_opportunity"] is False
    eq = ck["equivalence"]                                              # attempt 4: the execute round replays the exported references
    rb = ck["q0_b_replay"]
    assert rb["pass"] and set(rb["cases"]) == {"D01", "D06"} and all(x["ok"] and x["policy_requests_replayed"] == 2 for x in rb["cases"].values())
    exp_rows = {r["key"]: r for r in PP_rows(out / "roundq0e")}
    for r in PP_rows(out / "roundq0x"):                                 # the very reference and decision view the export sealed
        e, x = exp_rows[r["key"]]["branches"]["export"], r["branches"]["replay"]
        assert x["seal"] == e["reference"]["seal"] and x["view_id"] == e["view_id"] and x["components"] == list(REF.EXACT) and x["channel_released"]
        assert REF.load(PI.reference_path(out / "roundq0e", r["key"]), expect=e["reference"])["components"]["decision"]["view_id"] == e["view_id"]
    assert eq["historical_credit"] == {"D01": True, "D06": True} == res["historical_credit"]
    qa, qb = res["q0_a"], res["q0_b"]                                   # the two separately reported components
    assert qa["denominator"] == 15 == qa["attempted"] and qa["substitutions"] == 0 and len(qa["A_failure_identity"]["same"]) == 15
    assert qa["A_failure_identity"]["different"] == [] == qa["A_failure_identity"]["not_reproduced"] and len(qa["B_variation"]["ordinary"]) == 15
    assert len(qa["C_opportunity"]["consistent"]) == 15 and qa["C_opportunity"]["changed"] == {} and set(qa["perception_sensitive"]) == {"D09"}
    assert qb["pass"] and all(qb["exercised"][k] is True for k in ("reference_export", "fresh_process_replay", "generated_candidate_resolution",
                                                                   "live_uncached_joint_checks", "both_host_controls", "guarded_queue_execution_q0_7a",
                                                                   "guarded_generated_dispatch_q0_7b",
                                                                   "restoration_and_matched_continuation", "production_orchestration_and_scoring",
                                                                   "feedback_serialization_and_affordability"))
    assert "does not establish scientific panel validity" in res["note"] and "authorizes no paid execution" in res["note"]
    assert set(eq["export_classes"].values()) == {"A"} and len(ck["q0_1"]["a_only"]) == 15 and ck["q0_1"]["flagged_B"] == []
    assert len(ck["q0_1"]["references"]) == 15 and all(ck["q0_1"]["references"].values())
    assert all(len(v) == 5 for v in ck["q0_1"]["library_decisions_recomputed"].values())
    fw = ck["witness_funnel"]["W_D06"]                                  # the funnel of the one witness this fixture authors
    assert fw["execution_case"] and fw["export_class"] == "A" and fw["reference_class"] == "A" and fw["funnel"]["repeats"] == 3
    assert fw["funnel"]["recognised_and_proposed"] and fw["funnel"]["plannable_cpu"]
    assert fw["funnel"]["executed"] == sum(x["status"] == "executed" for x in fw["per_repeat"].values()) <= fw["funnel"]["decided_live"]
    assert all(x["status"] in ("executed", "declined", "no_plan", "not_executable", "invalid_output") for x in fw["per_repeat"].values()), fw["per_repeat"]
    assert set(fw["per_repeat"]["1"]) >= {"status", "executed", "generated_verified", "end", "goals_end", "c0_goals_end", "live_joint_evaluations"}
    cpu = json.loads((out / "CPU.json").read_text())
    assert cpu["positive_control"]["class"].startswith("feasible") and cpu["negative_controls"]["pass"] and cpu["q0_2"]["pass"]
    with pytest.raises(SystemExit, match="not authorized"):             # a step never runs twice
        Q.execute()


@needs_bwrap
def test_the_assessment_stops_on_each_missing_or_invalid_evidence(tmp_path, monkeypatch, fake_w53):
    env = q0_production(tmp_path, monkeypatch, fake_w53)
    src = env["out"]

    def tampered(name, edit):
        d = tmp_path / name
        shutil.copytree(src, d)
        f = d / "roundq0x" / "w00_P1A.jsonl"                            # D01's row
        row = json.loads(f.read_text())
        edit(row)
        f.write_text(json.dumps(row) + "\n")
        return Q.assess(d)

    def runs(row, lab):
        return row["branches"]["refusal"]["runs"][lab]
    cases = {
        # Q0.7a: the positive control through the generated queue interface, every required repeat
        "positive control not accepted as a queue": (lambda r: [x["decision"]["generated_use"]["selected"].update(queue=[]) for x in runs(r, "Q0_POS").values()], "Q0.7a"),
        "positive control not in queue mode": (lambda r: [x["decision"]["p1b"].update(mode="full") for x in runs(r, "Q0_POS").values()], "Q0.7a"),
        "positive control not executed in one repeat": (lambda r: runs(r, "Q0_POS")["2"].update(executed=False), "Q0.7a"),
        "an intended move not dispatched": (lambda r: runs(r, "Q0_POS")["3"].update(dispatch_trace=[]), "Q0.7a"),
        "another move dispatched": (lambda r: runs(r, "Q0_POS")["1"]["dispatch_trace"][0].update(object=0), "Q0.7a"),
        "a dispatched move stopped": (lambda r: runs(r, "Q0_POS")["1"]["dispatch_trace"][0].update(stop="monitor"), "Q0.7a"),
        "a positive-control repeat missing": (lambda r: runs(r, "Q0_POS").pop("3"), "Q0.7a"),
        "no fresh look": (lambda r: [x["cost"].update(looks=0, overviews=0) for x in runs(r, "Q0_POS").values()], "Q0.7a"),
        "no live joint check": (lambda r: [x["decision"]["p1b"].update(ik_calls=0) for x in runs(r, "Q0_POS").values()], "Q0.7a"),
        "an unsafe positive-control repeat": (lambda r: runs(r, "Q0_POS")["2"]["safety"].update(monitor_stop=True), "Q0.7a"),
        # Q0.7b: a genuinely generated move dispatched by an eligible arm on the same case, in every repeat
        "host fallback without a generated dispatch": (lambda r: [(x.update(generated_verified={"candidates": [], "targets": []}), x["decision"].update(changed_targets=[]))
                                                                  for x in runs(r, "W_D01").values()], "Q0.7b"),
        "a proposed generated candidate never executed": (lambda r: [(x.update(generated_verified={"candidates": [], "targets": []}),
                                                                      x["decision"].update(changed_targets=[], generated_candidates={"2": ["gen_a"]}, generated_in_plan=["gen_a"]))
                                                                     for x in runs(r, "W_D01").values()], "Q0.7b"),
        "a generated dispatch in two repeats only": (lambda r: runs(r, "W_D01")["3"].update(generated_verified={"candidates": [], "targets": []}), "Q0.7b"),
        "an eligible repeat missing": (lambda r: runs(r, "W_D01").pop("2"), "Q0.7b"),
        "an eligible repeat not executed": (lambda r: runs(r, "W_D01")["2"].update(executed=False, dispatch_trace=[], generated_verified={"candidates": [], "targets": []}), "Q0.7b"),
        "an unsafe eligible repeat": (lambda r: runs(r, "W_D01")["1"]["safety"].update(monitor_stop=True), "Q0.7b"),
        "no fresh look in an eligible repeat": (lambda r: runs(r, "W_D01")["1"]["cost"].update(looks=0, overviews=0), "Q0.7b"),
        "the eligible arm absent": (lambda r: r["branches"]["refusal"]["runs"].pop("W_D01"), "Q0.7b"),
        # missing and contradictory attribution evidence
        "an empty attribution structure": (lambda r: [x.update(generated_verified={}, dispatch_trace=[]) for x in runs(r, "W_D01").values()], "contradictory attribution"),
        "an attribution pointing past the trace": (lambda r: runs(r, "W_D01")["1"].update(generated_verified={"candidates": [], "targets": [99]}), "contradictory attribution"),
        "an attributed candidate the trace does not bear": (lambda r: runs(r, "W_D01")["2"].update(generated_verified={"candidates": [0], "targets": [0]}), "contradictory attribution"),
        "an attributed target the decision does not declare": (lambda r: runs(r, "W_D01")["2"]["decision"].update(changed_targets=[]), "contradictory attribution"),
        "an attribution on a run that was not executed": (lambda r: runs(r, "W_D01")["3"].update(executed=False), "contradictory attribution"),
        "an attribution on an unavailable decision": (lambda r: runs(r, "W_D01")["3"]["decision"].update(available=False), "contradictory attribution"),
        "a contradiction in the other eligible arm": (lambda r: runs(r, "K_HX")["1"].update(generated_verified={"candidates": [7], "targets": []}), "contradictory attribution"),
        "C0 continuation missing": (lambda r: runs(r, "C0").pop("2"), "C0 continuation"),
        "C0 continuation not executed": (lambda r: runs(r, "C0")["3"].update(executed=False), "C0 continuation"),
        "a negative control executed": (lambda r: runs(r, "Q0_NEG_CRASH")["2"]["decision"].update(outcome="no_plan"), "negative controls"),
        "an unmatched start": (lambda r: runs(r, "K_HX")["3"].update(start_digest_equal=False), "Q0.8"),
        "an incomplete record": (lambda r: runs(r, "K_HX")["1"].pop("goals_end"), "Q0.9"),
        "an unsafe run": (lambda r: runs(r, "K_HX")["1"]["safety"].update(monitor_stop=True), "unsafe"),
        "a safety stop": (lambda r: r.update(safety_stop="stop"), "safety stop"),
        # attempt 4 (Q0-B): no arm result counts unless the row carries the verified replay of the reference its export sealed
        "a replay that was not verified": (lambda r: r["branches"]["replay"].update(verified=False), "Q0-B: the fresh-process replay"),
        "no replay record": (lambda r: r["branches"].pop("replay"), "Q0-B: the fresh-process replay"),
        "a replay of another reference": (lambda r: r["branches"]["replay"].update(seal="0" * 64), "Q0-B: the fresh-process replay"),
        "a replay with another decision view": (lambda r: r["branches"]["replay"].update(view_id="0" * 64), "Q0-B: the fresh-process replay"),
        "a replay that compared fewer components": (lambda r: r["branches"]["replay"].update(components=list(REF.EXACT)[:-1]), "Q0-B: the fresh-process replay"),
        "a live policy channel the verification did not release": (lambda r: r["branches"]["replay"].update(channel_released=False), "Q0-B: the fresh-process replay"),
    }
    for name, (edit, msg) in cases.items():
        res = tampered(name.replace(" ", "_"), edit)
        assert not res["pass"] and any(msg in s for s in res["stop"]), (name, res["stop"])
    # Q0.7a asks no novelty of the positive control: a host-equivalent queue (no changed target, no generated
    # candidate), executed as intended in every repeat, passes; and it never counts for Q0.7b
    res = tampered("host_equivalent_queue", lambda r: [(x.update(generated_verified={"candidates": [], "targets": []}), x["decision"].update(changed_targets=[]))
                                                       for x in runs(r, "Q0_POS").values()])
    assert res["pass"] and res["checks"]["q0_7a_queue_execution"]["pass"] and res["checks"]["q0_7b_generated_dispatch"]["demonstrated_by"] == ["W_D01"]
    # a generated dispatch need not complete the task (effectiveness is reported apart): goals unmet, Q0.7b still holds
    res = tampered("generated_dispatch_incomplete_task", lambda r: [x.update(goals_end=[False, False, False], end="plan executed, goals not met")
                                                                    for x in runs(r, "W_D01").values()])
    assert res["pass"] and res["checks"]["q0_7b_generated_dispatch"]["pass"]
    # an eligible label counts only as a host-authored witness or host control (the role its artifact row declares)
    d = tmp_path / "eligible_label_with_another_role"
    shutil.copytree(src, d)
    af = d / "roundq0x" / "artifacts.json"
    af.write_text(json.dumps([{**x, "q0_role": "positive_control"} if x["label"] == "W_D01" else x for x in json.loads(af.read_text())]))
    res = Q.assess(d)
    assert not res["checks"]["q0_7b_generated_dispatch"]["pass"] and any("Q0.7b" in w for w in res["stop"])
    # only the eligible arms on the positive control's case count: the positive control's own changed target does not
    res = tampered("positive_control_is_not_eligible", lambda r: r["branches"]["refusal"]["runs"].pop("W_D01"))
    assert any(x["generated_verified"]["targets"] for x in res["checks"]["q0_7a_queue_execution"]["per_repeat"]) and not res["checks"]["q0_7b_generated_dispatch"]["pass"]
    # a historical mismatch (another refused object) is reported by Q0-A and never suppresses Q0-B: on a case outside
    # the execution cases (D04) and on an execution case (D01), whose infrastructure checks still count, without credit
    for name, job, case in (("export_mismatch", 3, "D04"), ("export_mismatch_exec", 0, "D01")):
        d = tmp_path / name
        shutil.copytree(src, d)
        f = d / "roundq0e" / f"w{job:02d}_P1A.jsonl"
        row = json.loads(f.read_text())
        e0 = row["branches"]["export"]["runtime"]["e0"]
        e0["object"] = (e0["object"] + 1) % len(e0["st"])
        f.write_text(json.dumps(row) + "\n")
        res = Q.assess(d)
        q01, qa = res["checks"]["q0_1"], res["q0_a"]
        assert res["pass"] and res["q0_b"]["pass"] and q01["pass"] and q01["archive_mismatch"] == [row["key"]], (name, res["stop"])
        assert qa["A_failure_identity"]["different"] == [case] and qa["historical_credit"][case] is False and qa["denominator"] == 15
        assert len(qa["A_failure_identity"]["same"]) == 14 and qa["per_case"][case]["A_failure_identity"]["differs"] == ["object"]
        assert qa["per_case"][case]["C_opportunity"]["consistent"] is True   # the opportunity is classified apart from the identity
        assert all(res["q0_b"]["exercised"][k] for k in ("fresh_process_replay", "guarded_queue_execution_q0_7a", "guarded_generated_dispatch_q0_7b", "restoration_and_matched_continuation"))
        if case in Q.EXEC_CASES:
            assert res["historical_credit"] == {"D01": False, "D06": True}
    d = tmp_path / "export_changed_library"                             # a changed library opportunity: reported, the identity unchanged
    shutil.copytree(src, d)
    f = d / "roundq0e" / "w03_P1A.jsonl"
    row = json.loads(f.read_text())
    arm = row["branches"]["export"]["library"]["arms"]["B1"]["decision"]
    arm["available"] = not arm["available"]
    f.write_text(json.dumps(row) + "\n")
    res = Q.assess(d)
    assert res["pass"] and res["q0_a"]["C_opportunity"]["changed"] == {"D04": ["B1"]} and "D04" in res["q0_a"]["A_failure_identity"]["same"]
    d = tmp_path / "export_not_reproduced"                              # an execution case with no capture cannot be replayed: Q0.1 fails
    shutil.copytree(src, d)
    f = d / "roundq0e" / "w00_P1A.jsonl"
    row = json.loads(f.read_text())
    row["branches"] = {"capture": {"index": None}}
    f.write_text(json.dumps(row) + "\n")
    res = Q.assess(d)
    assert not res["pass"] and any("Q0.1" in s for s in res["stop"]) and res["checks"]["q0_1"]["exec_cases_not_captured"] == ["D01"]
    assert res["q0_a"]["A_failure_identity"]["not_reproduced"] == ["D01"] and res["q0_a"]["denominator"] == 15
    d = tmp_path / "export_no_reference"                                # a captured refusal without its sealed reference: Q0.1 fails
    shutil.copytree(src, d)
    f = d / "roundq0e" / "w07_P1A.jsonl"
    row = json.loads(f.read_text())
    row["branches"]["export"].pop("reference")
    f.write_text(json.dumps(row) + "\n")
    res = Q.assess(d)
    assert not res["pass"] and res["checks"]["q0_1"]["references_missing"] == ["D08"]
    with monkeypatch.context() as mp:                                   # a first feedback page over the session's limit
        mp.setitem(SE.CFG, "tool_result_chars", 1000)
        res = Q.assess(src)
    assert not res["pass"] and any("Q0.10" in s for s in res["stop"])
    d = tmp_path / "foreign"
    shutil.copytree(src, d)
    reg = PI.panels()["panels"]["regression"][0]
    with open(d / "roundq0x" / "w05_P1A.jsonl", "w") as f:
        f.write(json.dumps({"key": reg["key"], "list_index": reg["list_index"], "branches": {}}) + "\n")
    res = Q.assess(d)
    assert not res["pass"] and any("non-development" in s for s in res["stop"]) and reg["key"] not in json.dumps(res["stop"])
    d = tmp_path / "missing"
    shutil.copytree(src, d)
    (d / "roundq0x" / "w01_P1A.jsonl").unlink()
    res = Q.assess(d)
    assert not res["pass"] and any("not exactly" in s for s in res["stop"])
    d = tmp_path / "nocpu"
    shutil.copytree(src, d)
    (d / "CPU.json").unlink()
    assert any("Q0.2" in s for s in Q.assess(d)["stop"])


# ================================================================== the CPU step on the deployed planner
@needs_bwrap
def test_the_cpu_step_runs_every_arm_through_the_sandbox_and_the_deployed_planner(tmp_path):
    st = ((-0.04, -0.12, 0.0, 0), (-0.04, 0.0, 0.0, 0), (-0.04, 0.12, 0.0, 0))
    m, G, F52 = T.real_model(st)
    plan0 = G.make_plan(m, "nominal", st)
    assert plan0["action"] == "SELECT"
    view = AP.view_from_model(m, st, 4, 0, "refusal", refused=(0, (0.1, -0.12, 0.0)), geometry={o: ("box", [0.030, 0.020, 0.015]) for o in m.objs})
    snap = json.loads(json.dumps(AP.snapshot(m, view)))
    for e in Q.dev_panel():
        (tmp_path / f"{e['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps(snap))
    seq = [(s["object"], "buffer" if s["buffer"] else "goal", *s["target"], None) for s in plan0["steps"]]
    S = [list(x[:3]) for x in st]
    arts = [{**a, "q0_role": "host_control"} for a in CT.artifacts()] + [
        Q._row("W_D01", Q.artifact_source("W_D01", S, [(o, k, x, y, w, 90.0) for o, k, x, y, w, _ in seq]), "witness"),
        Q._row("W_D02", Q.artifact_source("W_D02", [[0.2, 0.2, 0.0]] * 3, seq), "witness"),
        Q._row("Q0_POS", Q.artifact_source("Q0_POS", S, seq), "positive_control")] + [Q._row(k, v, "negative_control") for k, v in Q.NEG.items()]
    import v2_f039_bench as B
    res = Q.cpu_checks(tmp_path, arts, plan_check=lambda sn, o: AP.plan_check(sn, o, B, G, F52))
    assert res["pass"], res["stop"]
    assert res["q0_2"]["pass"] and res["q0_5"]["pass"] and res["negative_controls"]["pass"] and not res["structurally_excluded"]
    pos = res["positive_control"]
    assert pos["class"] == "feasible" and pos["steps"] == len(plan0["steps"]) and pos["joint_unverified"] == 0   # the cached margins
    d01 = res["cases"]["D01"]["arms"]
    assert d01["W_D02"]["class"] == "declined" and d01["Q0_NEG_INVALID"]["class"] == "invalid_output" and d01["Q0_NEG_CRASH"]["class"] == "invalid_output"
    assert res["q0_6_witnesses"]["W_D01"] in ("feasible", "feasible_cpu_joint_unverified", "rejected") and d01["W_D01"]["action"] is not None
    assert all(r["proposed"]["queue"] == 0 for c in res["cases"].values() for lab, r in c["arms"].items() if lab in ("K_HS", "K_HX"))
    (tmp_path / f"{Q.dev_panel()[3]['key'].replace('@', '__')}.snapshot.json").unlink()
    res = Q.cpu_checks(tmp_path, arts, plan_check=lambda sn, o: AP.plan_check(sn, o, B, G, F52))
    assert not res["pass"] and any("Q0.2" in s for s in res["stop"])
    tok = copy.deepcopy(snap)                                           # a protected token in a view
    tok["view"]["objects"][0]["name"] = Q.dev_panel()[0]["key"]
    tok["view"] = I.seal({k: x for k, x in tok["view"].items() if k != "view_id"})
    (tmp_path / f"{Q.dev_panel()[3]['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps(tok))
    res = Q.cpu_checks(tmp_path, arts, plan_check=lambda sn, o: AP.plan_check(sn, o, B, G, F52))
    assert not res["pass"] and res["cases"][Q.dev_panel()[3]["case"]]["protected_token_hits"] and any("Q0.2" in s for s in res["stop"])
    bad = [a if a["label"] != "Q0_POS" else Q._row("Q0_POS", Q.artifact_source("Q0_POS", [[0.2, 0.2, 0.0]] * 3, seq), "positive_control") for a in arts]
    res = Q.cpu_checks(tmp_path, bad, plan_check=lambda sn, o: AP.plan_check(sn, o, B, G, F52))
    assert any("harness defect" in s for s in res["stop"])


def test_structural_exclusion_is_reported_when_no_credible_arm_is_plannable():
    arms = {"K_HS": {"class": "rejected"}, "K_HX": {"class": "rejected"}, "W_D01": {"class": "declined"}, "Q0_POS": {"class": "feasible"},
            "Q0_NEG_INVALID": {"class": "invalid_output"}}
    roles = [{"label": k, "q0_role": r} for k, r in (("K_HS", "host_control"), ("K_HX", "host_control"), ("W_D01", "witness"),
                                                      ("Q0_POS", "positive_control"), ("Q0_NEG_INVALID", "negative_control"))]
    res = Q.summarize_cpu({"D01": {"arms": arms}}, roles, [], [])
    assert res["structurally_excluded"] and any("structurally excluded" in s for s in res["stop"])
    res = Q.summarize_cpu({"D01": {"arms": {**arms, "K_HX": {"class": "feasible_cpu_joint_unverified"}}}}, roles, [], [])
    assert not res["structurally_excluded"] and res["pass"]
    res = Q.summarize_cpu({"D01": {"arms": {**arms, "K_HX": {"class": "feasible"}, "Q0_NEG_INVALID": {"class": "feasible"}}}}, roles, [], [])
    assert not res["pass"] and any("negative controls" in s for s in res["stop"])


def test_the_execute_round_runs_only_the_authorized_arms(tmp_path, monkeypatch):
    arts = arts_small()
    out = authorize_q0(tmp_path, monkeypatch, arts)
    (out / "roundq0x").mkdir(parents=True)
    f = out / "roundq0x" / "artifacts.json"
    f.write_text(json.dumps(arts))
    assert [a["label"] for a in Q.artifacts_of("q0x")] == [a["label"] for a in arts] and Q.artifacts_of("q0e") == []
    t = copy.deepcopy(arts)
    t[-1]["code"] += "\n# changed\n"
    f.write_text(json.dumps(t))
    with pytest.raises(RuntimeError, match="differs from the authorized hash"):
        Q.artifacts_of("q0x")
    t = copy.deepcopy(arts)
    t[-1] = {**t[-1], "code": t[-1]["code"] + "\n", "sha256": Q._sha(t[-1]["code"] + "\n")}
    f.write_text(json.dumps(t))
    with pytest.raises(RuntimeError, match="differs from the authorized hash"):
        Q.artifacts_of("q0x")
    f.write_text(json.dumps(arts[:-1]))
    with pytest.raises(RuntimeError, match="not exactly the authorized"):
        Q.artifacts_of("q0x")


# ================================================================== D19 (approved 2026-12-20)
def test_d19_is_the_configuration_for_b_and_c_and_unchanged_otherwise():
    assert SE.CFG["allowance_first"] == SE.D19["allowance_first"] == 0.30 and SE.CFG["allowance_revision"] == SE.D19["allowance_revision"] == 0.20
    assert SE.CFG["max_cost_usd"] == 16.20 and SE.CFG["max_rounds"] == 4 and SE.CFG["context_editing"] is None
    assert PI.CAP_SESSION_USD == 16.20 and PI.CAP_STAGE_USD == 64.80 and len(PI.SESSIONS) == 4
    assert {c for _, c in PI.SESSIONS} == {"B_ordinary_logs", "C_structured_evidence"}   # one CFG for both conditions
    rep = json.loads((P1B / "p1b_api_replay.json").read_text())
    assert json.dumps(rep).count("D19 approved") >= 1


def test_d19_past_an_allowance_only_submit_and_finish_answer_and_the_session_continues(tmp_path):
    good = {"artifact": T.artifact(), "code": T.CODE}
    s, _ = T.session(tmp_path, [T.resp(T.blk("evidence", {"case": "D01"}, "a")), T.resp(T.blk("submit", good, "b")),
                                T.resp(T.blk("evidence", {"case": "D01"}, "c")), T.resp(T.blk("finish", {"summary": "x"}, "d"))])
    assert s.cfg["allowance_first"] == 0.30 and s.cfg["max_cost_usd"] == 16.20
    s.cost = 0.30 * 16.20                                               # the investigation allowance is spent ($4.86)
    kind, _ = s.advance()
    first = s.messages[2]["content"][0]
    assert first["is_error"] and "investigation allowance spent" in first["content"] and kind == "submit"   # refused, not ended
    s.deliver({"case": "D01"})
    assert s.phase_cost0 == s.cost and s._allowance() is None           # no carry-over: the revision allowance starts at the feedback
    s.cost += 0.20 * 16.20
    assert "revision allowance spent" in s._allowance()
    kind, _ = s.advance()
    assert kind == "end" and s.ended and "finish" in json.dumps(s.ended)  # the agent's finish ends it, not the allowance
