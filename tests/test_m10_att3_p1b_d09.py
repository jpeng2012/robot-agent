"""ATT3-P1b-D09 (single-case capture diagnostic): CPU tests. No simulator, GPU or model call.

The diagnostic runs through the real P1a pilot launcher (`p1b_pilot.launch_round`) with the GPU probe and the clock
injected; the worker process is the boundary. The policy-channel tap is tested on stand-in pipes."""
import gzip
import io
import json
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
import test_m10_att3_p1b_core as CORE  # noqa: E402

import p1b_d09 as D  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_rep as R  # noqa: E402
import p1b_session as SE  # noqa: E402


def authorize(tmp_path, monkeypatch):
    out = tmp_path / "out_d09"
    monkeypatch.setattr(D, "OUT", out)
    monkeypatch.setattr(D, "CONSUMED", out / "GO_CONSUMED.jsonl")
    monkeypatch.setattr(D, "GO", tmp_path / "GO_p1b_d09.json")
    design = tmp_path / "P1B_D09_DIAGNOSTIC.md"
    design.write_text("the design under test\n")
    monkeypatch.setattr(D, "DESIGN", design)
    monkeypatch.setattr(D, "preflight", lambda: {"ok": True, "stub": "the preflight runs this suite"})
    monkeypatch.setattr(PI, "OUT", tmp_path / "core_out")
    monkeypatch.setattr(Q, "OUT", tmp_path / "q0_out")
    monkeypatch.setattr(R, "OUT", tmp_path / "rep_out")
    D.GO.write_text(json.dumps(D.go_template()))
    return out


def test_the_d09_go_binds_scope_cap_worker_no_paid_call_design_code_case_and_count(tmp_path, monkeypatch):
    authorize(tmp_path, monkeypatch)
    assert D.go_check()["ok"] and D.go_check(starting=True)["ok"]
    good = json.loads(D.GO.read_text())
    assert good["scope"] == ["d09"] and good["hard_cap_gpu_worker_hours"] == 0.25 and good["workers"] == 1 and good["api_usd"] == 0
    assert good["cases"] == ["distinct_swap_570010@nominal"] and good["captures"] == 10 and D.CASE == "D09"
    assert D.case_entry()["key"] in [e["key"] for e in PI.panels()["panels"]["development"]]   # a development case
    other = next(e["key"] for e in PI.panels()["panels"]["development"] if e["case"] == "D01")
    bad = {"experiment": "ATT3-P1B-REP", "scope": ["d09", "q0"], "hard_cap_gpu_worker_hours": 0.5, "workers": 2, "api_usd": 1,
           "paid_authorization": "x.json", "design_sha256": "0" * 64, "cases": [good["cases"][0], other], "captures": 20}
    for k, v in bad.items():
        D.GO.write_text(json.dumps({**good, k: v}))
        assert not D.go_check(starting=True)["ok"], k
    D.GO.write_text(json.dumps({**good, "sha256": {**good["sha256"], "docs/scale001/m10/ddce/att3/p1b/p1b_d09.py": "0" * 64}}))
    assert any("code differs" in w for w in D.go_check()["why"])
    D.GO.unlink()
    assert "not authorized" in D.go_check()["why"][0]


def test_the_d09_go_is_not_a_q0_rep_or_core_go(tmp_path, monkeypatch):
    authorize(tmp_path, monkeypatch)
    monkeypatch.setattr(Q, "GO", tmp_path / "GO_q0.json")
    Q.GO.write_text(D.GO.read_text())
    assert any("not an ATT3-P1B-Q0 record" in w for w in Q.go_check()["why"])
    monkeypatch.setattr(R, "GO", tmp_path / "GO_rep.json")
    R.GO.write_text(D.GO.read_text())
    assert any("not an ATT3-P1B-REP record" in w for w in R.go_check()["why"])
    monkeypatch.setattr(PI, "GO", tmp_path / "GO_p1b_pilot.json")
    monkeypatch.setattr(PI, "frozen_check", lambda: {"ok": True, "sha256": "f" * 64})
    PI.GO.write_text(D.GO.read_text())
    assert any("not an ATT3-P1B record" in w for w in PI.go_check(phase="export", starting=True)["why"])


def test_the_diagnostic_runs_once():
    L = D.lifecycle
    assert L("g", ["d09"], [], True) == []
    rows = [{"event": "start", "go_sha256": "g"}]
    assert L("g", ["d09"], rows, False) == [] and L("h", ["d09"], rows, False)
    assert any("already started" in w for w in L("g", ["d09"], rows, True))
    rows.append({"event": "end", "go_sha256": "g"})
    assert any("never runs twice" in w for w in L("g", ["d09"], rows, True)) and L("g", ["d09"], rows, False)
    for scope in (["rep"], ["d09", "core"], "d09", None):
        assert "scope must be exactly" in L("g", scope, [], True)[0]


def test_a_worker_needs_a_d09_round_the_go_a_running_diagnostic_and_an_unfinished_round(tmp_path, monkeypatch):
    out = authorize(tmp_path, monkeypatch)
    for rnd in ("0", "final", "q0e", "repa", "d09_10"):
        with pytest.raises(SystemExit, match="not a D09 diagnostic round"):
            D.worker_gate(rnd)
    with pytest.raises(SystemExit, match="not running under this GO"):
        D.worker_gate("d09_00")
    D._consume("start", D.sha(D.GO))
    with pytest.raises(SystemExit, match="no diagnostic round in progress"):
        D.worker_gate("d09_00")
    (out / "roundd09_00").mkdir(parents=True)
    (out / "roundd09_00" / "RUN.json").write_text(json.dumps({"processes": []}))
    assert D.worker_gate("d09_00") == []
    (out / "roundd09_00" / "RUN.json").write_text(json.dumps({"processes": [], "finished": "t"}))
    with pytest.raises(SystemExit, match="has finished"):
        D.worker_gate("d09_00")


def test_every_round_is_one_export_job_of_d09_and_no_session_can_read_the_driver():
    li = D.case_entry()["list_index"]
    assert len(D.ROUNDS) == 10 == len(set(D.ROUNDS))
    for rnd in D.ROUNDS:
        assert D.plan_jobs(rnd) == [("export", li, 0)] and D.phase_of(rnd) == "export" and D.artifacts_of(rnd) == []
    with pytest.raises(ValueError):
        D.plan_jobs("repa")
    assert "p1b_d09.py" not in SE.READABLE and "p1b_d09_analysis.py" not in SE.READABLE


def test_as_d09_disables_only_the_capture_stop_and_the_start_reserve_and_restores_everything():
    import p1a_pilot as PP
    held = {k: getattr(PI, k) for k in ("OUT", "worker_gate", "plan_jobs", "artifacts_of", "phase_of", "capture_stop", "stop_rules", "launch_round", "RESERVE_S")}
    r0 = PP.RESERVE_S
    c_row = {"key": D.case_entry()["key"], "branches": {"capture": {"index": None}}}        # an unreproduced refusal: class D in production
    assert PI.capture_stop([c_row]) is None                             # one unreproduced refusal stops nothing (no historical credit)
    assert "captured more than once" in PI.capture_stop([c_row, c_row])  # the production stop that remains: a case captured twice
    with D.as_d09():
        assert PI.OUT == D.OUT and PI.worker_gate is D.worker_gate and PI.capture_stop([c_row, c_row]) is None
        assert PI.stop_rules is held["stop_rules"] and PI.launch_round is held["launch_round"]
        assert PP.RESERVE_S == D.RESERVE_S == 180 and PP.END_MARGIN_S == 60
        for row, why in (({"key": "k", "safety_stop": "monitor"}, "safety stop"), ({"key": "k", "incident": {"x": 1}}, "safety stop"),
                         ({"key": "k", "infrastructure": "crash"}, "infrastructure failure"),
                         ({"key": "k", "branches": {"stop": "some integrity stop"}}, "some integrity stop")):
            assert why in (PI.stop_rules([row], None, None, 0)["stop"] or ""), row
            assert why in D.stops([row])
    assert {k: getattr(PI, k) for k in held} == held and PP.RESERVE_S == r0 == 900


# ================================================================== the policy-channel tap
class _Pol:
    def __init__(self):
        self.sent = io.StringIO()
        self.replies = io.StringIO(json.dumps({"ok": True, "chunk": [[0.1, 0.2]], "inference_s": 0.5}) + "\n"
                                   + json.dumps({"ok": True, "chunk": [[0.1, 0.2]], "inference_s": 0.9}) + "\n"
                                   + json.dumps({"ok": True, "chunk": [[0.3, 0.2]], "inference_s": 0.5}) + "\n")
        self.proc = types.SimpleNamespace(stdin=self.sent, stdout=self.replies)


def _backend(pol):
    H = types.SimpleNamespace(_controllers=lambda out, scripted: ("a", "b", "s", pol))
    return types.SimpleNamespace(H=H)


def test_the_policy_tap_hashes_requests_and_replies_without_changing_them_and_restores_its_hooks(monkeypatch):
    import p1a_pilot as PP
    pol = _Pol()
    B = _backend(pol)
    c0 = B.H._controllers
    monkeypatch.setattr(PP.A, "make_backend", lambda: B)
    mk0 = PP.A.make_backend
    diag = {"_rec": types.SimpleNamespace(counts={"deployed": 7})}
    reqs = [{"op": "act", "state": [1.0, 2.0], "goal": [0.5], "images": {"front": "AAAA", "wrist": "BBBB"}, "seed": 5, "task": "t"},
            {"op": "act", "state": [1.0, 2.0], "goal": [0.5], "images": {"front": "AAAA", "wrist": "BBBB"}, "seed": 5, "task": "t"},
            {"op": "act", "state": [1.0, 2.0], "goal": [0.5], "images": {"front": "AAAC", "wrist": "BBBB"}, "seed": 6, "task": "t"}]
    with D.policy_tap(diag):
        b = PP.A.make_backend()
        _, _, _, p = b.H._controllers("out", False)
        assert p is pol and diag["policy_tap"] == "installed"
        got = []
        for q in reqs:
            line = json.dumps(q) + "\n"
            p.proc.stdin.write(line)
            p.proc.stdin.flush()                                        # every other pipe method passes through
            got.append(json.loads(p.proc.stdout.readline()))
    assert pol.sent.getvalue() == "".join(json.dumps(q) + "\n" for q in reqs)            # the requests, unchanged
    assert [g["inference_s"] for g in got] == [0.5, 0.9, 0.5]                             # the replies, unchanged
    a, b2, c = diag["policy"]
    assert [x["i"] for x in diag["policy"]] == [0, 1, 2] and a["deployed_step"] == 7 and a["op"] == "act" and a["seed"] == 5
    assert a["request"] == b2["request"] and a["images"] == b2["images"] and a["reply"] == b2["reply"]   # timing is not part of the reply hash
    assert c["request"] != a["request"] and c["images"]["front"] != a["images"]["front"] and c["images"]["wrist"] == a["images"]["wrist"]
    assert c["state"] == a["state"] and c["goal"] == a["goal"] and c["chunk"] != a["chunk"] and c["other"] == a["other"]
    assert PP.A.make_backend is mk0 and B.H._controllers is c0
    json.dumps(diag["policy"])                                           # serializable into the sidecar


def test_a_tap_error_is_recorded_and_never_raised_into_the_run(monkeypatch):
    import p1a_pilot as PP
    pol = _Pol()
    pol.replies = io.StringIO("not json\n")
    pol.proc.stdout = pol.replies
    monkeypatch.setattr(PP.A, "make_backend", lambda: _backend(pol))
    diag = {}
    with D.policy_tap(diag):
        p = PP.A.make_backend().H._controllers("out", False)[3]
        p.proc.stdin.write("also not json\n")
        assert p.proc.stdout.readline() == "not json\n"
    assert pol.sent.getvalue() == "also not json\n" and len(diag["instrumentation_errors"]) == 1
    scripted = types.SimpleNamespace(H=types.SimpleNamespace(_controllers=lambda out, s: ("a", "b", None, None)))
    monkeypatch.setattr(PP.A, "make_backend", lambda: scripted)
    with D.policy_tap(diag):
        assert PP.A.make_backend().H._controllers("o", True)[3] is None                   # no policy client: nothing to tap


def test_the_sidecar_is_written_even_when_the_worker_exits(tmp_path, monkeypatch):
    out = authorize(tmp_path, monkeypatch)

    def exits(rnd, li, job):
        raise SystemExit(3)
    monkeypatch.setattr(PI, "worker", exits)
    (out / "roundd09_03").mkdir(parents=True)
    with pytest.raises(SystemExit):
        D.worker("d09_03", 5, 0)
    side = json.loads(gzip.open(R.sidecar(out / "roundd09_03", 0), "rt").read())
    assert side["round"] == "d09_03" and side["experiment"] == "ATT3-P1B-D09" and side["finished"] and "at_S" not in side


# ================================================================== the captures through the production launcher
def world(monkeypatch, env, no_refusal=(), safety=()):
    """The worker process boundary: passes the gate, then writes the row the real worker writes. A capture in
    `no_refusal` reproduces no refusal; one in `safety` carries a safety stop; every other row's estimate is far from
    the archive (class C in production)."""
    e = D.case_entry()

    def spawn_for(rnd):
        def spawn(cmd, log):
            try:
                D.worker_gate(rnd)
            except SystemExit as x:
                env["refused"].append((rnd, str(x)))
                return CORE.Proc(2)
            st = D.OUT / f"round{rnd}"
            br = {"capture": {"index": None}} if rnd in no_refusal else {"capture": {"index": 0}, "export": {"st_c": [[0.0, 0.0, 0.5]], "runtime": {"e0": {}}}}
            row = {"key": e["key"], "list_index": e["list_index"], "job": 0, "branches": br}
            if rnd in safety:
                row["safety_stop"] = "monitor stop"
            with open(st / "w00_P1A.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            env["jobs"].append(rnd)
            return CORE.Proc(0)
        return spawn
    monkeypatch.setattr(D, "spawn_for", spawn_for)


def test_all_ten_captures_are_collected_whatever_their_class_under_one_cap(tmp_path, monkeypatch):
    out = authorize(tmp_path, monkeypatch)
    CORE.fake_hardware(monkeypatch)
    env = {"refused": [], "jobs": []}
    world(monkeypatch, env, no_refusal=("d09_04",))
    D.capture()
    assert env["refused"] == [] and env["jobs"] == list(D.ROUNDS)       # a non-equivalent or unreproduced capture never stops the diagnostic
    rows = D.consumption()
    assert [(r["event"], r.get("outcome")) for r in rows] == [("start", None), ("end", "complete")]
    used = [json.loads((out / f"round{r}" / "RUN.json").read_text()) for r in D.ROUNDS]
    assert all(u["cap_h"] == 0.25 and len(u["processes"]) == 1 for u in used) and used[-1]["used_before_h"] > used[1]["used_before_h"] > 0
    assert sum(1 for r in D.ROUNDS for _ in (out / f"round{r}").glob("w*_P1A.jsonl")) == 10
    assert not (tmp_path / "core_out").exists() and not (tmp_path / "q0_out").exists() and not (tmp_path / "rep_out").exists()
    with pytest.raises(SystemExit, match="not authorized"):
        D.capture()


def test_a_safety_stop_ends_the_diagnostic(tmp_path, monkeypatch):
    authorize(tmp_path, monkeypatch)
    CORE.fake_hardware(monkeypatch)
    env = {"refused": [], "jobs": []}
    world(monkeypatch, env, safety=("d09_02",))
    D.capture()
    end = D.consumption()[-1]
    assert env["jobs"] == ["d09_00", "d09_01", "d09_02"] and end["outcome"].startswith("stopped at d09_02") and "safety stop" in end["outcome"]


def test_the_cap_is_enforced_by_the_launcher(tmp_path, monkeypatch):
    authorize(tmp_path, monkeypatch)
    CORE.fake_hardware(monkeypatch)
    g = json.loads(D.GO.read_text())
    D.GO.write_text(json.dumps({**g, "hard_cap_gpu_worker_hours": 0.06}))   # 216 s: one start, then under the 180 s reserve
    env = {"refused": [], "jobs": []}
    world(monkeypatch, env)
    D.capture()
    end = D.consumption()[-1]
    assert 1 <= len(env["jobs"]) < 10 and end["outcome"].startswith("stopped") and "reserve" in end["outcome"]


# ================================================================== the offline analysis
import p1b_d09_analysis as DA  # noqa: E402


def _diag(digests, actions, policy, physics="P"):
    return {"reset": {"state_hash": "h", "physics_digest": "p0", "truth": {"o": [0, 0, 0, 0]}}, "steps": {"digests": digests, "actions": actions},
            "at_S": {"parts": {"physics": physics, "rng": "r", "graph": "g"}, "hash": physics, "truth": {"o": [0, 0, 0, 0]}, "contacts": [],
                     "deployed_steps_at_S": len(digests)}, "policy": policy}


def _req(step, wrist="w", state="s", chunk="c", front="f"):
    return {"deployed_step": step, "request": f"{front}{wrist}{state}", "images": {"front": front, "wrist": wrist}, "state": state, "goal": "g",
            "seed": 1, "other": "o", "chunk": chunk}


def test_the_first_difference_separates_physical_state_policy_request_and_policy_output():
    same = DA.first_difference(_diag(["a", "b"], [[0.0], [1.0]], [_req(0), _req(1)]), _diag(["a", "b"], [[0.0], [1.0]], [_req(0), _req(1)]))
    assert same["divergence"] == "none" and same["first_policy_difference"] is None and same["physics_at_S_equal"] and same["reset_equal"]
    img = DA.first_difference(_diag(["a", "b"], [[0.0], [1.0]], [_req(0), _req(1)]),
                              _diag(["a", "x"], [[0.0], [1.5]], [_req(0), _req(1, wrist="W", chunk="C")], physics="Q"))
    d = img["first_policy_difference"]
    assert img["divergence"] == "action_first" and img["first_action_step"] == 1 and d["request_index"] == 1
    assert d["images_equal"] == {"front": True, "wrist": False} and d["state_equal"] and d["seed_equal"] and not d["request_equal"] and not d["output_equal"]
    inf = DA.first_difference(_diag(["a", "b"], [[0.0], [1.0]], [_req(0)]), _diag(["a", "x"], [[0.0], [1.5]], [_req(0, chunk="C")], physics="Q"))
    d = inf["first_policy_difference"]                                  # an equal request with another output would be inference variation
    assert d["request_equal"] and d["images_equal"] == {"front": True, "wrist": True} and not d["output_equal"]


def test_estimates_are_paired_with_true_objects_by_position_and_the_tie_rule_is_not_named():
    e0 = {"st": [[0.0, 0.0, 0.1], [0.1, 0.1, 0.2]]}
    assert DA.name_map(e0, {"far": [0.1005, 0.0995, 0.8, 0.0], "near": [0.001, -0.001, 0.8, 0.0], "other": [0.5, 0.5, 0.8, 0.0]}) == {0: "near", 1: "far"}
    assert "tied_set" not in (P1B / "p1b_d09_analysis.py").read_text()
