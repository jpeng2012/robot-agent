"""SCALE001-M10 D0: the foundational insertion controller, the oracle isolation, the trusted D0 host and runner, the
compact record. CPU only: the fake episode backend, an invented CPU plant and synthetic images; no simulator, no model.
Controller and vision checks run under the policy interpreter (numpy, cv2) via tests/m10_plant_check.py."""
import ast
import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_d0 as D  # noqa: E402
import m10_oracle as O  # noqa: E402
import m10_record as REC  # noqa: E402

IN = D.IN
PLANT = ROOT / "tests/m10_plant_check.py"
BUDGET = {"authorized_by": "cpu test", "api_usd": 0.0, "gpu_h": 100.0, "simulator_runs": 200, "storage_gb": 1.0}


def plant(case):
    p = subprocess.run([str(IN.M3.POLICY_PY), str(PLANT), case], capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def _code_without_docstrings(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            n.body = n.body[1:] or [ast.Pass()]
    return ast.unparse(t)


# ------------------------------------------------------------------ oracle isolation (negative paths)
def test_the_deployable_controller_has_no_oracle_reader():
    code = _code_without_docstrings((ROOT / "insert_f2.py").read_text()).lower()
    assert "oracle" not in code and "sim_" not in code and "task.json" not in code and "open(" not in code


def test_the_diagnostic_program_is_the_deployable_file_unchanged_plus_the_appendix():
    dep, diag = O.deployable_source(), O.diagnostic_program()
    assert diag.startswith(dep) and diag[len(dep):] == O.ORACLE_APPENDIX and O.MARK in diag and O.MARK not in dep


def test_the_frozen_observation_projection_never_yields_an_oracle_field():
    raw = {"observations": {**{k: None for k in IN.OBS_REQUEST}, "oracle": {"hole_top": [0, 0, 0]}}, "errors": {}}
    with pytest.raises(IN.ObservationError, match="unexpected"):
        IN.project_observation(raw)
    with pytest.raises(IN.ObservationError):
        IN.project_observation({"observations": {k: None for k in IN.OBS_REQUEST}, "errors": {}, "oracle": {}})


def test_the_deployable_controller_ignores_a_wrong_oracle_and_the_diagnostic_fails_closed_without_one():
    same = plant("ignore_oracle")[0]
    assert same == {"same_decisions": True, "same_chunks": True, "status": "completed"}
    diag = plant("diag_without_oracle")[0]
    assert diag["status"] == "failed" and "geometry_unavailable" in diag["evidence"][-1] and "oracle_absent" in diag["evidence"][-1]
    assert all(row[:6] == [0.0] * 6 for c in diag["chunks"] for row in c)          # only the P0 wait holds; the arm never moved


def test_the_diagnostic_program_under_the_frozen_host_gets_no_oracle(tmp_path):
    prog = tmp_path / "cap" / "diag.py"
    prog.parent.mkdir()
    prog.write_text(O.diagnostic_program())
    (tmp_path / "ev").mkdir()
    h = IN.ToolHost("adapter_diagnostics", tmp_path / "rec", tmp_path / "ev", episode="fake", proto=D.PROTOCOLS["d0"], label="frozen")
    try:
        r = h("score", program=str(prog), label="frozen")
    finally:
        h.close()
    items = r["result"]["outcomes"]["items"]
    assert r["result"]["outcomes"]["counts"] == {"not_inserted": 10}
    assert all("oracle_absent" in v["evidence"] and v["ended"] == "failed" for v in items.values())


def _d0_host(tmp_path, cfg, proto, partition="adapter_diagnostics"):
    (tmp_path / "ev").mkdir(exist_ok=True)
    return D.D0Host(partition, tmp_path / "rec", tmp_path / "ev", tmp_path / "traces", cfg, proto, "x", 10, episode="fake")


@pytest.mark.parametrize("why", ["role", "program", "inject_vd0", "partition", "oracle_dir", "storage", "halt_file", "op"])
def test_the_d0_host_refuses(tmp_path, why):
    prog = tmp_path / "p.py"
    prog.write_text(O.diagnostic_program())
    cfg = {"tier": "T1", "program_sha256": O.sha(O.diagnostic_program()), "oracle_dir": str(tmp_path / "trusted"), "inject": {},
           "storage": {**D.STORAGE, "cap_bytes": 10**9, "root": str(tmp_path)}, "halt_file": str(tmp_path / "trusted" / "HALT.json")}
    proto, part = D.PROTOCOLS["d0"], "adapter_diagnostics"
    if why == "role":
        p = json.loads(proto.read_text())
        p.pop("m10_role")
        proto = tmp_path / "noro.json"
        proto.write_text(json.dumps(p))
    elif why == "program":
        prog.write_text(O.deployable_source())
    elif why == "inject_vd0":
        cfg.update(tier="VD0", program_sha256=O.sha(O.deployable_source()), inject={"ada01": {"e_m": [0.001, 0]}})
        prog.write_text(O.deployable_source())
    elif why == "partition":
        part = "methodology_development"
    elif why == "oracle_dir":
        cfg["oracle_dir"] = str(tmp_path / "traces" / "o")
    elif why == "storage":
        cfg.pop("storage")
    elif why == "halt_file":
        cfg.pop("halt_file")
    h = _d0_host(tmp_path, cfg, proto, part)
    try:
        with pytest.raises(RuntimeError, match="^refused: " + {"role": "the protocol is not", "program": "the program is not", "inject_vd0": "D1 offsets",
                                                                "partition": "partition", "oracle_dir": "the oracle log", "storage": "no storage cap", "halt_file": "no stage halt file",
                                                                "op": "op 'run_python'"}[why]):
            h("run_python", code="print(1)") if why == "op" else h("score", program=str(prog), label="x")
    finally:
        h.close()
    assert not (tmp_path / "rec").exists() or not list((tmp_path / "rec").glob("*.json"))


# ------------------------------------------------------------------ end to end on the fake backend
def test_t1_dev_stage_end_to_end_on_the_fake_backend_keeps_the_oracle_out_of_the_trace(tmp_path):
    d = tmp_path / "run"
    out = D.execute(d, "dev", D.PROTOCOLS["d0"], BUDGET, episode="fake")
    assert out["stopped"] == "all cells ran" and out["meter_total"]["simulator_runs"] == 10
    rep = D.analyse(d)
    assert rep["inserted"] == 10 and rep["episodes"] == 10 and rep["storage"]["over_ceiling"] == 0
    e = rep["per_episode"][0]
    assert [t["transition"].split(":")[0] for t in e["phases"]][:2] == ["P0>P1", "P1>P2"] and e["final_reason"].startswith("seated_estimate")
    for f in (d / "traces").rglob("*.json"):
        assert "oracle" not in f.read_text() and "hole_top" not in f.read_text()
    for f in (d / "traces").rglob("*.numeric.json.gz"):
        assert "oracle" not in set(json.loads(gzip.open(f).read()))
    logs = list((d / "trusted" / "oracle").rglob("*.json"))
    assert len(logs) == 10 and all(json.loads(f.read_text())["provenance"] == "oracle_diagnostic" for f in logs)
    assert all(json.loads(f.read_text())["rows"][0]["delivered_to_controller"] for f in logs)
    assert not (d / "trusted").resolve().is_relative_to((d / "evidence").resolve())


def test_vd0_delivers_nothing_and_fails_closed_without_a_visible_peg(tmp_path):
    d = tmp_path / "run"
    D.execute(d, "test_vd0", D.PROTOCOLS["d0"], BUDGET, episode="fake")
    rep = D.analyse(d)
    # insert_f2/4-N (amendment 5): the frozen fake backend stamps elapsed_s with wall time and its holds
    # return at once, so no observation pair is ever verified at rest (>= 0.6 s apart) and the controller fails closed
    # before measuring (not_at_rest; was geometry_unavailable through insert_f2/3). The at-rest, peg-not-seen path is
    # test_rest_gate_measures_only_at_rest_and_fails_closed.
    assert rep["inserted"] == 0 and rep["failure_labels"] == {"not_at_rest": 20}
    for f in (d / "trusted" / "oracle").rglob("*.json"):
        assert not any(r["delivered_to_controller"] for r in json.loads(f.read_text())["rows"])


def test_d1_cells_run_one_score_each_with_the_preregistered_offsets(tmp_path):
    d = tmp_path / "run"
    out = D.execute(d, "d1_sweep", D.PROTOCOLS["d1"], BUDGET, cells=D.SWEEP[:2], episode="fake")
    assert list(out["scores"]) == ["d1_sweep_e1", "d1_sweep_e2"]
    row = json.loads(next((d / "trusted/oracle/d1_sweep_e2").glob("ada01.json")).read_text())["rows"][0]
    off = [a - b for a, b in zip(row["delivered"]["hole_top"], row["hole_top"])]
    assert abs((off[0] ** 2 + off[1] ** 2) ** 0.5 - 0.002) < 1e-6 and off[2] == 0 and row["delivered"]["peg_end"] == row["peg_end"]


def test_an_integrity_failure_on_the_first_episode_stops_the_stage_before_the_next_start(tmp_path):
    d = tmp_path / "run"
    out = D.execute(d, "dev", D.PROTOCOLS["d0"], BUDGET, episode="fake", integrity_override={"peak_force_n": 5.0})
    assert out["stopped"].startswith("stopped at dev_base")
    rec = json.loads(Path(out["scores"]["dev_base"]["record"]).read_text())
    assert rec["episodes"] == 1 and rec["episodes_started"] == 2 and "D0 integrity stop" in rec["infrastructure_error"] and "peak tool force" in rec["infrastructure_error"]
    assert len(list((d / "trusted" / "oracle").rglob("*.json"))) == 1
    rep = D.analyse(d)
    assert rep["episodes"] == 1 and rep["episodes_with_integrity_failures"] == 1 and rep["cells"]["base"]["infrastructure_error"]


def test_the_storage_guard_refuses_an_episode_that_could_exceed_the_cap(tmp_path):
    d = tmp_path / "run"
    cap = D.EPISODE_HARD_BYTES + D.STORAGE["after_bytes"] + D.STORAGE["record_reserve_bytes"] - 1      # room for exactly one episode at the hard bound
    out = D.execute(d, "dev", D.PROTOCOLS["d0"], {**BUDGET, "storage_gb": cap / 1e9}, episode="fake")
    rec = json.loads(Path(out["scores"]["dev_base"]["record"]).read_text())
    assert rec["episodes"] == 1 and "storage guard" in rec["infrastructure_error"]
    assert out["storage_bytes_after_episodes"] <= cap


def test_the_calibration_check_passes_for_this_controller():
    v = D.controller_info()["version"]
    f = ROOT / "docs/scale001/m10/f2" / ("calibration_legitimacy_check.json" if v == "insert_f2/0" else "calibration_legitimacy_check_" + v.replace("/", "_") + ".json")
    chk = json.loads(f.read_text())
    assert chk["all_pass"] and chk["controller_sha256"] == D.R._sha(ROOT / "insert_f2.py") and "fixture-calibrated" in chk["claim_label"]


# ------------------------------------------------------------------ controller behaviour (CPU plant, not physics)
def test_t1_controller_inserts_searches_and_reports_failures_on_the_plant():
    res = plant("t1")
    base, near, far = res[:3], res[3:6], res[6:]
    assert all(r["status"] == "completed" and r["success"] for r in base + near)
    assert all("probe" in " ".join(r["evidence"]) for r in near)
    assert all(r["status"] == "failed" and "search_exhausted" in r["evidence"][-1] for r in far)
    for r in res:
        left = 120
        for c in r["chunks"]:
            assert IN.validate_chunk(c, left) == [], c
            left -= len(c)
        assert all(len(e) <= 300 and " ph=P" in e for e in r["evidence"])


def test_a_press_fit_above_the_force_limit_ends_as_an_insertion_stall_within_the_limits():
    r = plant("stall")[0]
    assert r["status"] == "failed" and "insertion_stall" in r["evidence"][-1] and not r["success"]
    soft = [row[7] for c in r["chunks"] for row in c if row[7]]
    assert max(soft) == D.controller_info()["params"]["insert_soft_n"][1] and min(soft) >= 5.0


def test_vision_controller_inserts_on_synthetic_images():
    res = plant("vision")
    assert all(r["status"] == "completed" and r["success"] for r in res)
    for r in res:
        ests = [D.parse_evidence(e) for e in r["evidence"]]
        assert ests[0]["src"] == "vis" and any(x["src"] == "dr" for x in ests)


def _chunks_valid(r):
    left = 120
    for c in r["chunks"]:
        assert IN.validate_chunk(c, left) == [], c
        left -= len(c)


def test_the_bounded_push_lowers_peak_force_and_arrival_speed_and_keeps_insertion_on_the_plant():
    """insert_f2/1 against insert_f2/0 (as run in m10d0_dev_v0) on the same CPU plants: an engineering check, not physics."""
    res = {(r["variant"], r["version"]): r for r in plant("push_compare")}
    for (name, ver), r in res.items():
        _chunks_valid(r)
        if ver == "v0":
            continue
        m, m0 = r["metrics"], res[(name, "v0")]["metrics"]
        if name == "static_19_kinetic_12":                     # insert_f2/5-N: a 19 N breakaway needed the removed 22 N escalation
            assert r["status"] == "failed" and "ph=P6 insertion_stall" in r["final"] and r["final_force_n"] < 1.0 and m["above_30_s"] == 0.0
            continue
        assert r["status"] == "completed" and r["success"] and "seated_estimate" in r["final"], name
        assert m["peak_n"] < 20.0 and m["peak_n"] < m0["peak_n"] and m["above_30_s"] == 0.0, name
        assert m["ref_after_seat_mm"] <= 2.0 and m["ref_after_seat_mm"] < m0["ref_after_seat_mm"], name
        assert m["contact_speed_mm_s"] is None or m["contact_speed_mm_s"] <= 3.0, name
        assert 4.0 <= r["final_force_n"] <= 8.0 or name == "no_press_fit", name                       # relieved to about hold_n, never a pull
        if not name.startswith("static_"):
            assert m["final8_speed_max_mm_s"] <= 4.5, name
    assert res[("nominal", "v0")]["metrics"]["peak_n"] >= 30.0                                       # the plant reproduces the dev-run mechanism for v0


def test_the_bounded_push_reports_stalls_and_incomplete_seating_within_the_limits():
    res = {r["variant"]: r for r in plant("push_failures")}
    for r in res.values():
        _chunks_valid(r)
        assert max(row[7] for c in r["chunks"] for row in c if row[7]) == 18.0                     # insert_f2/5-N: no escalation (was 22 N)
        assert "ph=P6" in r["final"] and r["final_force_n"] < 1.0 and r["metrics"]["lead_max_mm"] < 46.0   # stopped, stored lead withdrawn
    s = res["stall_30n"]
    assert s["status"] == "failed" and not s["success"] and "insertion_stall" in s["final"]
    assert s["metrics"]["peak_n"] < 30.0 or s["metrics"]["peak_at"]["soft_n"] == 5.0                 # >= 30 only from P2's engagement in a 30 N press fit
    e = res["needs_escalation_20n"]                                                                     # succeeded through insert_f2/4-N
    assert e["status"] == "failed" and not e["success"] and "insertion_stall" in e["final"] and e["metrics"]["peak_n"] < 30.0
    o = res["obstruction_21mm"]
    assert o["status"] == "failed" and not o["success"] and "incomplete_seating" in o["final"] and o["metrics"]["peak_n"] < 30.0


# ------------------------------------------------------------------ gates, rules, authorization
def test_gate_dispositions():
    assert [D.disposition(k, 20) for k in (20, 18, 17, 14, 13, 0)] == ["pass", "pass", "inconclusive", "inconclusive", "stop_interface_limit", "stop_interface_limit"]
    assert D.disposition(19, 19) == "invalid" and D.disposition(20, 20, "oracle faults") == "invalid"


def test_expansion_rule():
    assert D.expansion({"e1": 10, "e2": 10, "t2": 10, "t4": 10}) == [("e4", 4.0, 0.0), ("t6", 0.0, 6.0)]
    assert D.expansion({"e1": 9, "e2": 3, "t2": 2, "t4": 0}) == [("e1.5", 1.5, 0.0), ("t1", 0.0, 1.0)]
    assert D.expansion({"e1": 4, "e2": 0, "t2": 9, "t4": 5}) == [("e0.5", 0.5, 0.0), ("t3", 0.0, 3.0)]
    assert len(D.expansion({"e1": 0, "e2": 0, "t2": 0, "t4": 0})) == 2


def test_d1_directions_are_fixed_and_offsets_have_the_cell_magnitude():
    assert D.d1_directions() == D.d1_directions() and len(D.d1_directions()) == 10
    for cell in D.SWEEP:
        for v in D.inject_plan(cell).values():
            assert abs((v["e_m"][0] ** 2 + v["e_m"][1] ** 2) ** 0.5 - cell[1] * 1e-3) < 1e-8 and v["tilt_deg"] == cell[2]


def test_no_stage_runs_without_its_authorization_and_a_frozen_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "OUT", tmp_path)
    for stage in D.STAGES:
        with pytest.raises(SystemExit, match="nothing was run"):
            D.run(stage, "r1")
    assert not list(tmp_path.iterdir())
    assert json.loads(D.PLAN.read_text())["status"].startswith(("CANDIDATE", "FROZEN"))


def _auth(stage, run="r1", protocols=None):
    st, n = D.STAGES[stage], D.STAGES[stage]["episodes"]
    return {"authorized": True, "authorized_by": "cpu test", "run": run, "stage": stage, "tier": st["tier"], "partition": st["partition"],
            "protocol_sha256": D.R._sha((protocols or D.PROTOCOLS)[st["protocol"]]), "api_usd_cap": 0, "simulator_runs_cap": n,
            "gpu_h_cap": round(n * D.GPU_H_EPISODE, 6), "storage_gb_cap": round(n * D.EPISODE_HARD_BYTES / 1e9, 6),
            "controller_sha256": D.R._sha(ROOT / "insert_f2.py"), "diagnostic_program_sha256": O.sha(O.diagnostic_program())}


@pytest.mark.parametrize("why", ["controller", "implementation"])
def test_an_authorization_must_name_this_controller_and_the_frozen_implementation(tmp_path, monkeypatch, why):
    pl = json.loads(D.PLAN.read_text())
    pl["status"] = "FROZEN test copy"
    if why == "implementation":
        next(x for x in pl["implementation_sha256_at_candidate"] if x["file"] == "m10_d0_host.py")["sha256"] = "0" * 64
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(pl))
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(D, "PLAN", plan)
    monkeypatch.setattr(D, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(D, "OUT", tmp_path / "out")
    (tmp_path / "docs" / "dev_authorization.json").write_text(json.dumps({**_auth("dev"), "plan_sha256": D.R._sha(plan),
                                                                         **({"controller_sha256": "0" * 64} if why == "controller" else {})}))
    with pytest.raises(SystemExit, match={"controller": "does not name this controller", "implementation": "differ from those recorded"}[why]):
        D.run("dev", "r1")
    assert not (tmp_path / "out").exists()


def _report(stage, controller=None, disposition="pass", episodes=None, failures=(), stopped="all cells ran", protocol=None, protocols=None):
    """A complete official stage report and raw record as analyse writes them (only the fields the gate reads)."""
    n = D.STAGES[stage]["episodes"] if episodes is None else episodes
    ctl = controller or D.R._sha(ROOT / "insert_f2.py")
    eps = [{"item": f"i{i}", "success": True, "integrity_failures": list(failures) if i == n - 1 else []} for i in range(n)]
    rep = {"stage": stage, "episode_backend": "official", "controller_sha256": ctl, "episodes": n, "stopped": stopped, "per_episode": eps,
           **({"disposition": disposition} if stage == "test_t1" else {})}
    raw = {"stage": stage, "controller_sha256": ctl, "stopped": stopped,
           "protocol_sha256": protocol or D.R._sha((protocols or D.PROTOCOLS)[D.STAGES[stage]["protocol"]])}
    return rep, raw


def _write_report(out, run, rep_raw):
    (out / run).mkdir(parents=True)
    (out / run / "stage_report.json").write_text(json.dumps(rep_raw[0]))
    (out / run / "stage_raw.json").write_text(json.dumps(rep_raw[1]))
    stage = rep_raw[0]["stage"]
    return {f"{stage}_run": run, f"{stage}_report_sha256": D.R._sha(out / run / "stage_report.json"), f"{stage}_raw_sha256": D.R._sha(out / run / "stage_raw.json")}


def _test_plan(plan_edit=None):
    pl = json.loads(D.PLAN.read_text())
    pl["status"] = "FROZEN test copy"
    pl["implementation_sha256_at_candidate"] = [x if x["file"] != "insert_f2.py" else {**x, "sha256": "0" * 64} for x in D.implementation()]
    (plan_edit or (lambda p: None))(pl)
    return pl


def _gate(tmp_path, monkeypatch, amendment=None, name_amendment=True, stage="dev", auth=None, freeze=False, reports=None, plan_edit=None, protocol_edit=None,
          extra_docs=None):
    """The run gate on a frozen test copy of the plan whose pins are this checkout's (the controller pin left stale, as a
    development revision leaves it). execute is replaced: nothing can start an episode here. reports: {run: (report,
    raw)}, named in the authorization with their sha256. Returns the exit message and the arguments execute was reached
    with."""
    pl = _test_plan(plan_edit)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(pl))
    docs, out = tmp_path / "docs", tmp_path / "out"
    docs.mkdir(exist_ok=True)
    monkeypatch.setattr(D, "PLAN", plan)
    monkeypatch.setattr(D, "DOCS", docs)
    monkeypatch.setattr(D, "OUT", out)
    monkeypatch.setattr(D, "FREEZE", docs / "controller_freeze.json")
    monkeypatch.setattr(D, "FREEZE_2", docs / "controller_freeze_2.json")
    protos = dict(D.PROTOCOLS)
    if protocol_edit:
        protos = {k: docs / p.name for k, p in D.PROTOCOLS.items()}
        for k, p in D.PROTOCOLS.items():
            doc = json.loads(p.read_text())
            protos[k].write_text(json.dumps(protocol_edit(k, doc) or doc))
        monkeypatch.setattr(D, "PROTOCOLS", protos)
    for name, text in (extra_docs or {}).items():
        (docs / name).write_text(text)
    reached = []
    monkeypatch.setattr(D, "execute", lambda *a, **k: reached.append((a, k)) or sys.exit("execute reached"))
    a = {**_auth(stage), "plan_sha256": D.R._sha(plan)}
    if freeze:
        D.FREEZE.write_text(json.dumps({"controller_sha256": D.R._sha(ROOT / "insert_f2.py") if freeze is True else freeze, "diagnostic_program_sha256": O.sha(O.diagnostic_program())}))
        a["freeze_sha256"] = D.R._sha(D.FREEZE)
    for run_name, rr in (reports or {}).items():
        a.update(_write_report(out, run_name, rr))
    if amendment is not None:
        am = docs / D.AMENDMENT
        am.write_text(json.dumps({"frozen_plan_sha256": D.R._sha(plan), **amendment}))
        if name_amendment:
            a["plan_amendment_sha256"] = D.R._sha(am)
    a.update(auth or {})
    (docs / f"{stage}_authorization.json").write_text(json.dumps(a))
    with pytest.raises(SystemExit) as e:
        D.run(stage, "r1")
    return str(e.value), reached


def test_a_development_revision_is_pinned_by_the_authorization_not_by_the_plan_candidate(tmp_path, monkeypatch):
    msg, reached = _gate(tmp_path, monkeypatch)
    assert msg == "execute reached" and len(reached) == 1


@pytest.mark.parametrize("case", ["unnamed", "host_repin", "runner_repin", "recorder_repin", "frozen_host_repin"])
def test_a_plan_amendment_must_be_named_and_may_re_pin_only_the_m10_runner_host_and_oracle(tmp_path, monkeypatch, case):
    f = {"unnamed": "m10_d0.py", "host_repin": "m10_d0_host.py", "runner_repin": "m10_d0.py", "recorder_repin": "m10_record.py", "frozen_host_repin": "m9_trace_host.py"}[case]
    msg, reached = _gate(tmp_path, monkeypatch, {"repins": {f: D.R._sha(ROOT / f)}}, name_amendment=case != "unnamed")
    if case in ("host_repin", "runner_repin"):
        assert msg == "execute reached"
    else:
        assert "plan amendment" in msg and not reached


@pytest.mark.parametrize("case", ["current", "changed", "missing", "other_plan", "changed_two_levels_down", "other_plan_two_levels_down", "outside_repin_two_levels_down"])
def test_an_amendment_must_name_the_amendments_it_supersedes_unchanged_recursively(tmp_path, monkeypatch, case):
    docs = tmp_path / "docs"
    docs.mkdir()
    plan_sha = hashlib.sha256(json.dumps(_test_plan()).encode()).hexdigest()            # the plan copy _gate writes
    one = json.dumps({"frozen_plan_sha256": "0" * 64 if case.startswith("other_plan") else plan_sha,
                      "repins": {"m10_record.py": "0" * 64} if case.startswith("outside_repin") else {}})
    if case != "missing":
        (docs / "plan_amendment_1.json").write_text(one)
    sha1 = "0" * 64 if case.startswith("changed") else hashlib.sha256(one.encode()).hexdigest()
    sup = {"plan_amendment_1.json": sha1}
    if case.endswith("two_levels_down"):
        two = json.dumps({"frozen_plan_sha256": plan_sha, "supersedes": sup})
        (docs / "plan_amendment_2.json").write_text(two)
        sup = {"plan_amendment_2.json": hashlib.sha256(two.encode()).hexdigest()}
    msg, reached = _gate(tmp_path, monkeypatch, {"repins": {"m10_d0.py": D.R._sha(ROOT / "m10_d0.py")}, "supersedes": sup})
    assert (msg == "execute reached") == (case == "current") and bool(reached) == (case == "current")
    if case != "current":
        assert "amendment chain" in msg


QUAL_SEEDS = list(range(60010, 60030))


def test_qualification_reaches_execution_only_for_the_frozen_controller_on_the_test_partition(tmp_path, monkeypatch):
    msg, reached = _gate(tmp_path, monkeypatch, stage="test_t1", freeze=True)
    assert msg == "execute reached" and len(reached) == 1
    (d, stage, proto_path, budget), kw = reached[0]
    assert stage == "test_t1" and D.STAGES[stage]["partition"] == "acquisition_practice" and D.STAGES[stage]["tier"] == "T1"
    proto = IN.protocol(proto_path)
    assert proto["partitions"]["acquisition_practice"]["seeds"] == QUAL_SEEDS and not set(QUAL_SEEDS) & set(D.SEEDS["dev"])
    assert budget == {"authorized_by": "cpu test", "api_usd": 0.0, "gpu_h": 4.5, "simulator_runs": 20, "storage_gb": 0.172}
    assert "integrity_override" not in kw and Path(d).name == "r1"                    # the frozen 30 N integrity thresholds apply
    pr = kw["project"]                                                                 # the project guard goes to every start
    assert pr["ceiling_bytes"] == 45_000_000_000 and pr["peak_bytes"] == 500_000_000 and pr["free_margin_bytes"] == 20_000_000_000 and pr["footprint_bytes_at_start"] > 0


@pytest.mark.parametrize("why, match", [
    ("no_freeze", "freeze"), ("freeze_not_named", "freeze"), ("frozen_other_controller", "differs from the frozen"), ("auth_other_controller", "does not name this controller"),
    ("not_authorized", "no valid"), ("other_run", "no valid"), ("api", "no valid"), ("episodes_over", "no valid"), ("gpu_over", "no valid"), ("gpu_under", "no valid"),
    ("storage_short", "no valid"), ("storage_old_3mb_rule", "no valid"), ("storage_over", "no valid"), ("cap_nan", "no valid"), ("cap_inf", "no valid"),
    ("cap_string", "no valid"), ("cap_bool", "no valid"), ("cap_missing", "no valid"), ("other_stage", "no valid"), ("other_tier", "no valid"),
    ("other_partition", "no valid"), ("other_protocol", "no valid"),
    ("plan_not_named", "not frozen"), ("plan_not_frozen", "not frozen"), ("scorer_changed", "differ from those recorded"),
    ("safety_changed", "differ from those recorded"), ("host_changed", "differ from those recorded"), ("thresholds_changed", "integrity thresholds differ"),
    ("protocol_seed_swapped", "protocol file differs"), ("protocol_partition_moved", "protocol file differs"), ("run_dir_exists", "never reused")])
def test_qualification_is_refused_before_any_episode(tmp_path, monkeypatch, why, match):
    auth = {"freeze_not_named": {"freeze_sha256": "0" * 64}, "auth_other_controller": {"controller_sha256": "0" * 64}, "not_authorized": {"authorized": False},
            "other_run": {"run": "r2"}, "api": {"api_usd_cap": 0.01}, "episodes_over": {"simulator_runs_cap": 25}, "gpu_over": {"gpu_h_cap": 5.625},
            "gpu_under": {"gpu_h_cap": 4.4}, "storage_short": {"storage_gb_cap": 0.171}, "storage_old_3mb_rule": {"storage_gb_cap": 0.06}, "storage_over": {"storage_gb_cap": 50.0},
            "cap_nan": {"gpu_h_cap": float("nan")}, "cap_inf": {"storage_gb_cap": float("inf")}, "cap_string": {"simulator_runs_cap": "20"}, "cap_bool": {"api_usd_cap": False},
            "cap_missing": {"api_usd_cap": None}, "other_stage": {"stage": "repeat_t1"}, "other_tier": {"tier": "VD0"}, "other_partition": {"partition": "adapter_diagnostics"},
            "other_protocol": {"protocol_sha256": D.R._sha(D.PROTOCOLS["d1"])}, "plan_not_named": {"plan_sha256": "0" * 64}}.get(why)
    def plan_edit(pl):
        if why == "plan_not_frozen":
            pl["status"] = "CANDIDATE"
        if why == "scorer_changed":
            k = sorted(pl["frozen_scoring_files_sha256"])[0]                 # any frozen scoring file
            pl["frozen_scoring_files_sha256"][k] = "0" * 64
        if why == "thresholds_changed":
            pl["integrity_stop"]["thresholds"]["peak_force_n"] = 50.0
        for f, w in (("m10_oracle.py", "safety_changed"), ("m10_d0_host.py", "host_changed")):
            if why == w:
                next(x for x in pl["implementation_sha256_at_candidate"] if x["file"] == f)["sha256"] = "0" * 64
    def protocol_edit(k, doc):
        if k == "d0" and why == "protocol_seed_swapped":
            doc["partitions"]["acquisition_practice"]["seeds"][0] = 60000
        if k == "d0" and why == "protocol_partition_moved":
            doc["partitions"]["acquisition_practice"], doc["partitions"]["adapter_diagnostics"] = doc["partitions"]["adapter_diagnostics"], doc["partitions"]["acquisition_practice"]
        return doc
    freeze = {"no_freeze": False, "frozen_other_controller": "0" * 64}.get(why, True)
    if why == "run_dir_exists":
        (tmp_path / "out" / "r1").mkdir(parents=True)
    msg, reached = _gate(tmp_path, monkeypatch, stage="test_t1", auth=auth, freeze=freeze, plan_edit=plan_edit,
                         protocol_edit=protocol_edit if why.startswith("protocol") else None)
    # protocol_*: the authorization names the edited file's sha256 (_gate patches PROTOCOLS first); the content check refuses it
    assert match in msg and not reached and (why == "run_dir_exists" or not (tmp_path / "out" / "r1").exists())


@pytest.mark.parametrize("disposition", ["pass", "inconclusive", "stop_interface_limit", "invalid", "other_controller"])
def test_repeatability_runs_only_after_a_qualification_pass_of_the_frozen_controller(tmp_path, monkeypatch, disposition):
    ctl = "0" * 64 if disposition == "other_controller" else None
    rr = _report("test_t1", ctl, "pass" if disposition == "other_controller" else disposition)
    msg, reached = _gate(tmp_path, monkeypatch, stage="repeat_t1", freeze=True, reports={"q1": rr})
    if disposition == "pass":
        (d, stage, proto_path, budget), kw = reached[0]
        assert IN.protocol(proto_path)["partitions"]["adapter_diagnostics"]["seeds"] == QUAL_SEEDS[:5] and budget["gpu_h"] == 1.125 and budget["simulator_runs"] == 5
        assert "integrity_override" not in kw
    else:
        assert not reached and ("not pass" in msg or "of this controller" in msg)


@pytest.mark.parametrize("why, match", [
    ("ok", None), ("not_named", "must name a completed test_t1"), ("report_sha_stale", "sha256 of its stage_report"), ("raw_sha_stale", "sha256 of its stage_report"),
    ("raw_missing", "must name a completed test_t1"), ("incomplete_episodes", "incomplete"), ("stopped_early", "incomplete"),
    ("integrity_failed_last_episode", "integrity evidence missing or failed"), ("integrity_missing", "integrity evidence missing or failed"),
    ("other_protocol", "another protocol"), ("fake_backend", "not an official"), ("other_controller", "not a run of this controller")])
def test_a_dependent_stage_needs_a_complete_hash_bound_clean_predecessor(tmp_path, monkeypatch, why, match):
    rep, raw = _report("test_t1", episodes=19 if why == "incomplete_episodes" else None, stopped="stopped at test_t1_base: x" if why == "stopped_early" else "all cells ran",
                       failures=["peak tool force 31.0 N >= 30.0 N"] if why == "integrity_failed_last_episode" else (),
                       protocol=D.R._sha(D.PROTOCOLS["d1"]) if why == "other_protocol" else None, controller="0" * 64 if why == "other_controller" else None)
    if why == "integrity_missing":
        rep["per_episode"][7]["integrity_failures"] = None
    if why == "fake_backend":
        rep["episode_backend"] = "fake"
    auth = {"not_named": {"test_t1_run": None}, "report_sha_stale": {"test_t1_report_sha256": "0" * 64}, "raw_sha_stale": {"test_t1_raw_sha256": "0" * 64}}.get(why)
    if why == "raw_missing":                                         # the report alone is not a completed predecessor
        (tmp_path / "q1").mkdir()
        (tmp_path / "q1" / "stage_report.json").write_text(json.dumps(rep))
        bad = D.prerequisites("repeat_t1", {"test_t1_run": "q1", "test_t1_report_sha256": D.R._sha(tmp_path / "q1" / "stage_report.json")}, tmp_path)
        assert any(match in b for b in bad)
        return
    msg, reached = _gate(tmp_path, monkeypatch, stage="repeat_t1", freeze=True, reports={"q1": (rep, raw)}, auth=auth)
    if match is None:
        assert msg == "execute reached" and reached
    else:
        assert match in msg and not reached


def test_the_archived_qualification_report_is_a_valid_predecessor_as_recorded():
    """The real m10d0_test_t1 report and raw record pass the amendment-3 predecessor check for the controller they ran."""
    run = D.OUT / "m10d0_test_t1"
    if not (run / "stage_report.json").exists():
        pytest.skip("archived qualification run not on this machine")
    a = {"test_t1_run": "m10d0_test_t1", "test_t1_report_sha256": D.R._sha(run / "stage_report.json"), "test_t1_raw_sha256": D.R._sha(run / "stage_raw.json")}
    fr = json.loads(D.FREEZE.read_text())
    assert D.predecessor("test_t1:pass", a, D.OUT, fr) == []
    assert D.predecessor("test_t1:pass", {**a, "test_t1_report_sha256": "0" * 64}, D.OUT, fr)
    assert D.predecessor("test_t1:pass", a, D.OUT, {"controller_sha256": D.R._sha(ROOT / "insert_f2.py")})   # insert_f2/2 alone did not run it


def test_d1_is_suspended_by_amendment_3_before_any_other_check(tmp_path, monkeypatch):
    for stage in ("d1_sweep", "d1_expand"):
        tp = tmp_path / stage
        tp.mkdir()
        monkeypatch.undo()
        msg, reached = _gate(tp, monkeypatch, stage=stage, freeze=True, reports={"q1": _report("test_t1")})
        assert "suspended by amendment 3" in msg and not reached and not (tp / "out" / "r1").exists()
        assert any("suspended" in b for b in D.prerequisites(stage, {}, tp / "out"))


def test_no_development_run_after_the_freeze_and_no_stage_after_it_without_its_predecessors(tmp_path, monkeypatch):
    msg, reached = _gate(tmp_path, monkeypatch, stage="dev", freeze=True)
    assert "frozen; no further development run" in msg and not reached
    tp = tmp_path / "vd0"
    tp.mkdir()
    monkeypatch.undo()
    msg, reached = _gate(tp, monkeypatch, stage="test_vd0", freeze=True)
    assert "test_t1" in msg and not reached


def _real_docs(tmp_path, monkeypatch, keep_freeze_2=False):
    import shutil
    docs = tmp_path / "docs"
    shutil.copytree(D.DOCS, docs, ignore=shutil.ignore_patterns("authorizations", "*_authorization.json", "__pycache__",
                                                                 *([] if keep_freeze_2 else ["controller_freeze_2.json"])))
    for name in ("PLAN", "FREEZE", "FREEZE_2", "CERT"):
        monkeypatch.setattr(D, name, docs / getattr(D, name).name)
    monkeypatch.setattr(D, "PROTOCOLS", {k: docs / p.name for k, p in D.PROTOCOLS.items()})
    monkeypatch.setattr(D, "DOCS", docs)
    out = tmp_path / "out"
    monkeypatch.setattr(D, "OUT", out)
    reached = []
    monkeypatch.setattr(D, "execute", lambda *a, **k: reached.append((a, k)) or sys.exit("execute reached"))
    return docs, out, reached


def test_the_recorded_amendment_chain_admits_vd0_only_after_a_recorded_qualification_transfer(tmp_path, monkeypatch):
    """The real frozen plan, the real amendment chain (3 -> 2 -> 1), the real freeze record, certificate and protocols, the
    real archived m10d0_test_t1 report and raw record, a VD0 authorization in a copy of the docs directory; execute
    replaced. Without the second freeze (the user's transfer decision) VD0 is refused; test_t1 cannot re-run for the
    changed controller; with it, VD0 reaches execution with the hard storage bound and the project guard."""
    run = D.OUT / "m10d0_test_t1"
    if not (run / "stage_report.json").exists():
        pytest.skip("archived qualification run not on this machine")
    docs, out, reached = _real_docs(tmp_path, monkeypatch)
    am3, am = json.loads((docs / "plan_amendment_3.json").read_text()), json.loads((docs / D.AMENDMENT).read_text())
    assert set(am3["repins"]) == D.REPINNABLE and am3["frozen_plan_sha256"] == D.R._sha(D.PLAN) and "plan_amendment_2.json" in am3["supersedes"]
    am4 = json.loads((docs / "plan_amendment_4.json").read_text())
    assert "plan_amendment_3.json" in am4["supersedes"] and "plan_amendment_4.json" in am["supersedes"] and set(am["repins"]) == D.REPINNABLE
    assert am["repins"]["m10_d0_host.py"] == am4["repins"]["m10_d0_host.py"] and "Authorizes nothing" in am["status"]
    assert D.amendment_chain(D.AMENDMENT, D.R._sha(D.PLAN)) == []
    (out / "m10d0_test_t1").mkdir(parents=True)
    for f in ("stage_report.json", "stage_raw.json"):
        (out / "m10d0_test_t1" / f).write_bytes((run / f).read_bytes())
    pred = {"test_t1_run": "m10d0_test_t1", "test_t1_report_sha256": D.R._sha(run / "stage_report.json"), "test_t1_raw_sha256": D.R._sha(run / "stage_raw.json")}
    base = {**_auth("test_vd0", protocols=D.PROTOCOLS), "plan_sha256": D.R._sha(D.PLAN), "plan_amendment_sha256": D.R._sha(docs / D.AMENDMENT), **pred}
    (docs / "test_vd0_authorization.json").write_text(json.dumps({**base, "freeze_sha256": D.R._sha(D.FREEZE)}))
    with pytest.raises(SystemExit, match="differs from the frozen one"):                  # the first freeze is insert_f2/1
        D.run("test_vd0", "r1")
    (docs / "test_t1_authorization.json").write_text(json.dumps({**_auth("test_t1", protocols=D.PROTOCOLS), "plan_sha256": D.R._sha(D.PLAN),
                                                                "plan_amendment_sha256": D.R._sha(docs / D.AMENDMENT), "freeze_sha256": D.R._sha(D.FREEZE)}))
    with pytest.raises(SystemExit, match="differs from the frozen one"):
        D.run("test_t1", "r1")
    assert not D.FREEZE_2.exists()
    # The working controller is insert_f2/4-N: the runner's certificate covers /1 -> /2 only, the /1 -> /3 certificate names
    # another file, and the real /1 -> /4-N record is NOT T1-path-equivalent (pre-press guard, P6), so no transfer can be
    # recorded (no silent transfer). The transfer machinery is exercised below with a certificate edited IN THIS TEST
    # COPY ONLY (a real transfer needs an equivalent controller, the user's decision and a new amendment).
    for cert in (D.CERT, docs / "t1_equivalence_insert_f2_1_to_3.json", docs / "t1_equivalence_insert_f2_1_to_4-N.json", docs / "t1_equivalence_insert_f2_1_to_5-N.json"):
        monkeypatch.setattr(D, "CERT", cert)
        with pytest.raises(SystemExit, match="no T1-equivalence certificate"):
            D.freeze2("cpu test", "test only: must be refused for insert_f2/5-N")
        assert not D.FREEZE_2.exists()
    fake_cert = docs / "t1_equivalence_test_only.json"
    fake_cert.write_text(json.dumps({**json.loads((docs / "t1_equivalence_insert_f2_1_to_5-N.json").read_text()), "t1_path_equivalent": True}))
    monkeypatch.setattr(D, "CERT", fake_cert)
    D.freeze2("cpu test", "test only: transfer the T1 qualification")
    with pytest.raises(SystemExit, match="never rewritten"):
        D.freeze2("cpu test", "again")
    (docs / "test_vd0_authorization.json").write_text(json.dumps({**base, "freeze_sha256": D.R._sha(D.FREEZE_2)}))
    with pytest.raises(SystemExit, match="execute reached"):
        D.run("test_vd0", "r1")
    (d, stage, proto_path, budget), kw = reached[0]
    assert stage == "test_vd0" and D.STAGES[stage]["tier"] == "VD0" and budget["storage_gb"] == 0.172 and budget["simulator_runs"] == 20 and budget["gpu_h"] == 4.5
    assert IN.protocol(proto_path)["partitions"]["acquisition_practice"]["seeds"] == QUAL_SEEDS and "project" in kw and "integrity_override" not in kw
    fr2 = json.loads(D.FREEZE_2.read_text())
    assert fr2["qualification_transfer"]["from_controller_sha256"] == json.loads(D.FREEZE.read_text())["controller_sha256"]


def test_freeze2_needs_a_matching_t1_equivalence_certificate(tmp_path, monkeypatch):
    docs, out, reached = _real_docs(tmp_path, monkeypatch)
    for edit in ("missing", "not_equivalent", "other_target"):
        c = json.loads((ROOT / "docs/scale001/m10/d0" / D.CERT.name).read_text())
        if edit == "missing":
            D.CERT.unlink()
        else:
            D.CERT.write_text(json.dumps({**c, **({"t1_path_equivalent": False} if edit == "not_equivalent" else {"to_controller_sha256": "0" * 64})}))
        with pytest.raises(SystemExit, match="no T1-equivalence certificate"):
            D.freeze2("cpu test", "x")
        assert not D.FREEZE_2.exists()


V2_SHA = "b6472939f8809bf2bfec8f9eb9a147dfeb509ea7cb2dc0983ba8a25c09fb1cf2"         # insert_f2/2 (0a20443), frozen for VD0 only


V3_SHA = "f79eb9b97fa097cc0608301eccc954695f44c61b4d2ab6d5ed179a2ce768c862"         # insert_f2/3 (d730609), never frozen
V4_SHA = "92ee190db6794825be430cbaf6f3e935686734dc4d41fd03131e2898be146d2f"         # insert_f2/4-N (0f27330), never frozen


def test_the_t1_equivalence_certificates_bind_their_controllers():
    """/1 -> /2 (hash-bound by controller_freeze_2.json) stays bound to insert_f2/2; /1 -> /3 stays bound to insert_f2/3
    (d730609); /1 -> /4-N is the record for the working file and is NOT a certificate (the T1 path changed: pre-press guard,
    P6), with every behavioural outcome unchanged. None is a qualification transfer."""
    for commit, sha in (("0a20443", V2_SHA), ("d730609", V3_SHA), ("0f27330", V4_SHA)):
        v = subprocess.run(["git", "show", commit + ":insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout
        assert hashlib.sha256(v.encode()).hexdigest() == sha
    for name, to in (("t1_equivalence_insert_f2_1_to_2.json", V2_SHA), ("t1_equivalence_insert_f2_1_to_3.json", V3_SHA)):
        c = json.loads((ROOT / "docs/scale001/m10/d0" / name).read_text())
        assert c["t1_path_equivalent"] and c["to_controller_sha256"] == to, name
        assert c["from_controller_sha256"] == json.loads(D.FREEZE.read_text())["controller_sha256"]
        assert set(c["static"]["top_level_changed"]) <= {"VisionGeometry", "VERSION", "<docstring>"} and c["behavioural"]["identical"] == c["behavioural"]["cases"] >= 18
    c3 = json.loads((ROOT / "docs/scale001/m10/d0/t1_equivalence_insert_f2_1_to_3.json").read_text())
    assert c3["to_version"] == "insert_f2/3" and "none is recorded" in c3["transfer_requires"]
    c4 = json.loads((ROOT / "docs/scale001/m10/d0/t1_equivalence_insert_f2_1_to_4-N.json").read_text())
    assert c4["to_version"] == "insert_f2/4-N" and c4["to_controller_sha256"] == V4_SHA and not c4["t1_path_equivalent"]
    assert c4["scope"].startswith("NOT a certificate") and "vd0_diag4" in c4["transfer_requires"] and "none is recorded" in c4["transfer_requires"]
    b = c4["behavioural"]
    assert b["cases"] >= 18 and b["identical"] + len(b["differing"]) == b["cases"] and all(x["same_outcome"] for x in b["differing"])
    assert {x["case"] for x in b["differing"]} == {"push_stall_30n", "push_obstruction_21mm"}     # both end through the P6 relief
    # insert_f2/5-N (user turn 14 B): no escalation beyond 18 N; plants that need it now stop safely instead of inserting
    c5 = json.loads((ROOT / "docs/scale001/m10/d0/t1_equivalence_insert_f2_1_to_5-N.json").read_text())
    assert c5["to_version"] == "insert_f2/5-N" and c5["to_controller_sha256"] == D.R._sha(ROOT / "insert_f2.py") and not c5["t1_path_equivalent"]
    b = c5["behavioural"]
    assert b["identical"] + len(b["differing"]) == b["cases"] >= 18 and all(x["status"] == "failed" for x in b["differing"])
    assert {x["case"] for x in b["differing"]} == {"push_stall_30n", "push_obstruction_21mm", "push_needs_escalation_20n", "push_static_19_kinetic_12"}


def test_prerequisites_follow_the_gate(tmp_path):
    rep, raw = _report("test_t1", disposition="inconclusive")
    a = _write_report(tmp_path, "t1", (rep, raw))
    bad = D.prerequisites("test_vd0", a, tmp_path)
    assert any("freeze" in b for b in bad) and any("not pass" in b for b in bad)
    for i in range(3):
        (tmp_path / f"dev{i}").mkdir()
        (tmp_path / f"dev{i}" / "stage_report.json").write_text(json.dumps({"stage": "dev", "episode_backend": "official", "controller_sha256": str(i)}))
    assert any("2 revisions" in b for b in D.prerequisites("dev", {}, tmp_path))


# ------------------------------------------------------------------ amendment 3: stage halt, evidence, storage, deadline
def host_check(case):
    p = subprocess.run([str(IN.M3.POLICY_PY), str(ROOT / "tests/m10_host_check.py"), case], capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


def test_integrity_rejects_missing_or_non_finite_evidence_and_compares_only_synchronized_frames():
    r = host_check("integrity")
    assert r["clean"] == [] and r["moving_skew_5mm_ignored"] == [] and r["one_rest_row_fake"] == []
    assert "at rest" in r["rest_disagree_3mm"][0] and "unverifiable" in r["one_rest_row_official"][0]
    for k in ("peak_missing", "peak_nan", "peak_inf", "peak_string"):
        assert r[k] == ["peak tool force evidence missing or non-finite"], k
    assert r["peak_30"] == ["peak tool force 30.0 N >= 30.0 N"]                       # the frozen 30 N threshold, unchanged
    for k in ("oracle_s_nan", "oracle_s_missing"):
        assert "not recorded" in r[k][0], k
    for k in ("episode_s_nan", "episode_s_none"):
        assert r[k] == ["episode time missing or non-finite"], k
    assert r["classes"] == ["safety", "safety", "infrastructure", "infrastructure"]


def test_storage_and_project_guards_count_aborted_folders_and_refuse_before_a_start():
    r = host_check("storage")
    assert r["stage_bytes"] == 6000 and "storage guard" in r["refusal_counts_aborted"] and r["admits_with_room"] is None
    assert r["project_admits"] is None and "project ceiling" in r["project_ceiling"] and "disk margin" in r["project_disk_margin"] and r["project_absent"] is None


def test_oracle_reads_are_deadline_bounded_and_a_stage_halt_stops_every_later_start():
    r = host_check("proxy")
    assert r["deadline_past"].startswith("D0 episode deadline") and r["before_infra_propagates"].startswith("D0 episode deadline")
    assert 6.0 < r["deadline_near_timeout_s"] <= 7.0 and r["client_mode_argv"] == "full"
    assert "previous episode" in r["halt_file_start"] and "31.0 N" in r["halt_file_start"] and r["episode_starts_after_halt_file"] == 0
    assert "previous episode" in r["halt_memory_start"] and r["episode_starts_after_halt_memory"] == 0
    assert r["save_writes_halt_file"] and r["save_log_classes"] == ["infrastructure", "infrastructure"]   # missing evidence is not a measured safety excursion


def _one_seed_protocol(tmp_path):
    doc = json.loads(D.PROTOCOLS["d0"].read_text())
    doc["partitions"]["adapter_diagnostics"]["seeds"] = doc["partitions"]["adapter_diagnostics"]["seeds"][:1]
    p = tmp_path / "one_seed_protocol.json"
    p.write_text(json.dumps(doc))
    return p


def test_a_failure_on_the_last_episode_of_a_cell_prevents_every_later_launch_of_the_stage(tmp_path):
    """Two cells of one episode each: the only (= last) episode of the first cell fails the integrity check; its host
    process ends; the second cell's host must never start an episode."""
    d = tmp_path / "run"
    out = D.execute(d, "dev", _one_seed_protocol(tmp_path), BUDGET, cells=[("c1", 0.0, 0.0), ("c2", 0.0, 0.0)], episode="fake", integrity_override={"peak_force_n": 5.0})
    assert list(out["scores"]) == ["dev_c1"] and "dev_c1" in out["stopped"]
    assert (d / "trusted" / "HALT.json").exists() and "peak tool force" in (d / "trusted" / "HALT.json").read_text()
    assert len(list((d / "trusted" / "oracle").rglob("*.json"))) == 1 and out["meter_total"]["simulator_runs"] <= 1


def test_a_halt_file_from_an_earlier_host_refuses_the_first_start(tmp_path):
    d = tmp_path / "run"
    (d / "trusted").mkdir(parents=True)
    (d / "trusted" / "HALT.json").write_text(json.dumps({"failures": ["oracle client fault: x"]}) + "\n")
    out = D.execute(d, "dev", D.PROTOCOLS["d0"], BUDGET, episode="fake")
    rec = json.loads(Path(out["scores"]["dev_base"]["record"]).read_text())
    assert rec["episodes"] == 0 and "D0 integrity stop" in rec["infrastructure_error"] and not list((d / "trusted" / "oracle").rglob("*.json"))


def test_cell_integrity_requires_present_clean_evidence_for_every_episode(tmp_path):
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps({"items": [{"item": "ada01"}, {"item": "ada02"}]}))
    od = tmp_path / "trusted" / "oracle" / "lbl"
    od.mkdir(parents=True)
    (od / "ada01.json").write_text(json.dumps({"integrity": {"failures": []}}))
    assert any("ada02: integrity evidence missing" in b for b in D.cell_integrity(tmp_path, rec, "lbl", 10**9, []))
    (od / "ada02.json").write_text(json.dumps({"integrity": {"failures": "none"}}))
    assert any("ada02: integrity evidence missing" in b for b in D.cell_integrity(tmp_path, rec, "lbl", 10**9, []))
    (od / "ada02.json").write_text(json.dumps({"integrity": {"failures": []}}))
    assert D.cell_integrity(tmp_path, rec, "lbl", 10**9, []) == []
    assert any(b.startswith("storage:") for b in D.cell_integrity(tmp_path, rec, "lbl", 10, []))
    assert any(b == "no scorer record" for b in D.cell_integrity(tmp_path, None, "lbl", 10**9, []))


def test_official_success_and_safety_eligibility_are_separate():
    row = {"item": "acq01", "success": True, "official": {"metrics": {"peak_tool_force_n": 31.0}}}
    bad = D.episode_analysis(row, {"decisions": [], "dropped": []}, {}, {"rows": [], "integrity": {"failures": ["peak tool force 31.0 N >= 30.0 N"]}})
    none = D.episode_analysis(row, None, {}, {"rows": []})
    ok = D.episode_analysis(row, {"decisions": [], "dropped": []}, {}, {"rows": [], "integrity": {"failures": []}})
    assert bad["success"] and not bad["safety_eligible"] and none["success"] and not none["safety_eligible"] and ok["safety_eligible"]
    assert none["trace_dropped"] == [{"what": "trace", "why": "no trace file"}] and ok["trace_dropped"] == []


def test_in_hand_change_is_measured_in_the_hand_frame_from_one_simulator_state():
    import math as m

    def rot_z(a):
        c, s_ = m.cos(a), m.sin(a)
        return [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]

    def mat(r, v):
        return [sum(r[i][j] * v[j] for j in range(3)) for i in range(3)]
    off = [0.002, -0.001, -0.06]
    rows = []
    for k, a in enumerate((0.0, 0.05, 0.08)):                                           # wrist rotation with a rigidly held peg
        r, hp = rot_z(a), [0.5, 0.01 * k, 0.2]
        rows.append({"hand_rot": r, "hand_pos": hp, "peg_end": [x + y for x, y in zip(hp, mat(r, off))], "peg_axis": [0.0, 0.0, 1.0]})
    rigid = D.in_hand(rows)
    assert rigid["axial_mm_maxabs"] < 1e-6 and rigid["lateral_mm_max"] < 1e-6 and rigid["angular_deg_max"] < 1e-6
    rows[-1]["peg_end"] = [rows[-1]["peg_end"][0], rows[-1]["peg_end"][1], rows[-1]["peg_end"][2] + 0.0005]   # 0.5 mm axial slip
    slip = D.in_hand(rows)
    assert abs(slip["axial_mm_end"] - 0.5) < 1e-3 and slip["lateral_mm_max"] < 1e-6
    assert D.in_hand(rows[:1]) is None and D.in_hand([{k: v for k, v in r.items() if k != "hand_rot"} for r in rows]) is None


def test_vision_geometry_propagates_in_realistic_frames():
    """insert_f2/1 (cf28745), insert_f2/2 (0a20443), insert_f2/3 (d730609) and the current insert_f2/4-N on synthetic measurements in the benchmark's
    frames (hole-relative measurement, TCP in the robot frame 0.3-1.0 m from the hole, six fixture placements), realistic
    lever arms, wrist rotations 0.1-6 deg before or after the last measurement, combined translation and rotation, the
    vision -> dead-reckoning switch, the peg moving in the hand, origin invariance and a 200-case noisy sweep.
    Replaced the h = 0 check on 2026-12-08: that check placed the robot base at the hole and hid the insert_f2/2 defect."""
    p = subprocess.run([str(IN.M3.POLICY_PY), str(ROOT / "tests/m10_vision_geometry_check.py")], capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout)
    sc, inv = r["scenarios"], r["invariance_mm"]
    assert r["versions"] == {"v1": "insert_f2/1", "v2": "insert_f2/2", "v3": "insert_f2/3", "v4": "insert_f2/4-N", "v5": "insert_f2/5-N"}
    assert min(math.hypot(*h) for h in r["h_set_m"].values()) >= 0.3 - 1e-9 and max(math.hypot(*h) for h in r["h_set_m"].values()) >= 0.98
    rigid = {n: s for n, s in sc.items() if not n.startswith("peg_moves_in_hand/")}
    assert len(rigid) == 4 * 18
    for n, s in rigid.items():
        v3 = s["v3"]
        assert v3["slips"] == [0] and v3["err_mm_last"] <= v3["bound_mm"] + 1e-4, n             # |error| <= max_i |R(t) - R_i| |b_hat - b|
        assert inv[n]["v3"] < 1e-6 and inv[n]["v1"] < 1e-6, n                                   # the robot-to-hole offset cancels
        if "translation_only" in n or "transition_continuity" in n or n.startswith("nominal/"):
            assert v3["err_mm_max"] < 1e-3, n                                                   # exact when the lever arm is the prior or nothing rotates
        if "after_last_measurement" in n or "translation_and_rotation" in n:
            deg = float(n.rsplit("_", 1)[1].replace("deg", ""))
            assert v3["err_mm_last"] <= 0.08 * deg + 1e-3, n                                    # <= 4.6 mm lever-arm error x angle
            assert s["v1"]["err_mm_last"] >= 0.6 * deg and s["v2"]["err_mm_last"] >= 15.0 * deg, n   # /1: the 39-46 mm lever arm; /2: the 0.3-1.0 m offset
    assert max(inv[n]["v2"] for n in rigid if "after_last" in n) > 50.0                          # insert_f2/2: not invariant (the VD0 defect)
    assert sc["tilted_acq01/rotation_between_measurements_6.0deg"]["v3"]["b_err_mm"] < sc["tilted_acq01/translation_only"]["v3"]["b_err_mm"]   # rotation observes b (partly)
    mv = {n.split("/")[1]: s["v3"] for n, s in sc.items() if n.startswith("peg_moves_in_hand/")}
    assert mv["slip_1p5mm_between_measurements"]["slips"] == [1] and mv["slip_1p5mm_between_measurements"]["err_mm_last"] < 1e-3
    assert 0.2 < mv["slip_0p5mm_below_gate"]["err_mm_last"] < 0.5                               # below the 1 mm gate: averaged in, disclosed
    assert abs(mv["slip_1p5mm_while_hidden"]["err_mm_last"] - 1.5) < 1e-3 and mv["pivot_3deg_while_hidden"]["err_mm_last"] > 2.0   # unobservable while hidden
    sw = r["sweep"]
    assert sw["v3"]["n"] == 200 and sw["v3"]["max_mm"] < 0.3 and sw["v3"]["p90_mm"] < 0.2
    assert sw["v3"]["p90_mm"] < sw["v1"]["p90_mm"] < sw["v2"]["p90_mm"] and sw["v2"]["median_mm"] > 2.0
    # insert_f2/4-N: at rest, with the stand-in carrying the calibrated offset, the estimator is exactly /3 (offset removed)
    for n, s in sc.items():                                                                      # /5-N did not change VisionGeometry
        for v in ("v4", "v5"):
            assert {k: s[v][k] for k in ("err_mm_max", "err_mm_last", "slips")} == {k: s["v3"][k] for k in ("err_mm_max", "err_mm_last", "slips")}, (n, v)
    assert sw["v4"] == sw["v3"] == sw["v5"]


def test_rest_gate_measures_only_at_rest_and_fails_closed():
    """insert_f2/4-N (amendment 5): a vision measurement is taken only when the pose is unchanged within 0.05 mm and 0.05
    deg between consecutive observations at least 0.6 s apart (eef_pose and elapsed_s only); the measurement prior is the
    prediction plus the development-calibrated offset; an at-rest arm with no visible peg still reports peg_not_seen; a
    controller whose arm is never verified at rest waits with pure 0.6 s holds and fails not_at_rest after 3 waits."""
    p = subprocess.run([str(IN.M3.POLICY_PY), str(ROOT / "tests/m10_vision_geometry_check.py")], capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-2000:]
    g = json.loads(p.stdout)["rest_gate"]
    assert g["at_rest"] == {"valid": True, "src": "vis", "note": None, "rest_pending": None, "err_mm": 0.0}
    assert g["moved_0p04mm"]["valid"] and g["moved_0p04mm"]["err_mm"] == 0.0                      # inside the 0.05 mm gate
    for k in ("moved_0p1mm", "too_quick_0p3s", "rotated_0p1deg", "first_observation"):
        assert not g[k]["valid"] and g[k]["note"] == "not_at_rest" and g[k]["rest_pending"], k
    assert g["at_rest_peg_not_seen"] == {"valid": False, "src": "vis", "note": "peg_not_seen", "rest_pending": False, "err_mm": None}
    assert g["prior_is_prediction_plus_offset"]
    c = g["controller_never_at_rest"]
    assert c["statuses"] == ["continue"] * 3 + ["failed"] and c["why"] == ["rest_wait"] * 3 + ["not_at_rest"] and c["waits_are_pure_holds"] and c["hold_s"] == [0.6]
    # Codex R17 (nonblocking): slip gate and window around it
    w = json.loads(p.stdout)["slip_window"]
    assert w["window_rollover"]["kept"] == w["window_rollover"]["window"] == 8 and w["window_rollover"]["slips"] == 0 and w["window_rollover"]["err_mm_max"] < 0.2
    assert w["rejected_measurement"] == {"src": "dr", "kept": 8, "kept_before": 8, "err_mm": w["window_rollover"]["err_mm_max"], "slips": 0}
    assert w["slip_1p5mm"] == {"src": "vis", "kept": 1, "slips": 1, "err_mm": 0.0}                 # the segment restarts on the new grasp
    assert w["below_gate_0p6mm"] == {"kept": 2, "slips": 1}                                         # below the 1 mm gate: averaged in


def test_protocol_files_load_and_serve_only_the_checked_blocks():
    for name, p in D.PROTOCOLS.items():
        proto = IN.protocol(p)
        assert proto["m10_role"] == D.ROLE
        unserved = proto["partitions"]["methodology_development"]["seeds"] + proto["partitions"]["independent_evaluation"]["seeds"]
        assert set(unserved) <= set(D.PLACEHOLDER)
    chk = json.loads((ROOT / "docs/scale001/m10/f2/seed_disjointness_check_2.json").read_text())
    assert chk["all_pass"] and chk["blocks"]["curriculum_bank_ext"]["collisions"] == 0 and chk["blocks"]["unserved_placeholder"]["collisions"] == 0


def test_the_plan_records_the_frozen_scoring_files_unchanged():
    pl = json.loads(D.PLAN.read_text())
    assert pl["frozen_scoring_files_sha256"] == {f.name: D.R._sha(f) for f in IN.EVAL_FILES}


# ------------------------------------------------------------------ compact record
def test_promotion_refuses_diagnostic_records_and_leaks(tmp_path):
    trusted = {"seed": 60001, "oracle_rows": [{"peg_end": [0.61234, 0.00321, 0.0712], "hole_top": [0.6, 0.0, 0.04]}]}
    diag = REC.build("e1", {"kind": REC.DIAGNOSTIC, "tier": "T1"}, {"decisions": ["ph=P1"]}, trusted)
    REC.write(diag, tmp_path / "rec")
    with pytest.raises(REC.LeakError, match="never promoted"):
        REC.promote(tmp_path / "rec/observable/e1.json.gz", tmp_path / "mem")
    leaky = REC.build("e2", {"kind": REC.DEPLOYABLE, "tier": "V"}, {"notes": {"hole_top": 1}}, trusted)
    REC.write(leaky, tmp_path / "rec")
    with pytest.raises(REC.LeakError, match="trusted fields"):
        REC.promote(tmp_path / "rec/observable/e2.json.gz", tmp_path / "mem")
    assert "value:0.61234" in REC.build("e3", {"kind": REC.DEPLOYABLE}, {"x": [0.61234]}, trusted)["leak_hits"]
    assert any(h.startswith("text_mm") for h in REC.build("e4", {"kind": REC.DEPLOYABLE}, {"ev": "r=612.34,1.00"}, trusted)["leak_hits"])
    clean = REC.build("e5", {"kind": REC.DEPLOYABLE, "tier": "V"}, {"decisions": ["ph=P1 r=1.20,0.30,6.00"]}, trusted)
    REC.write(clean, tmp_path / "rec")
    assert REC.promote(tmp_path / "rec/observable/e5.json.gz", tmp_path / "mem").exists()
    assert not list((tmp_path / "mem").glob("e1*")) and not list((tmp_path / "mem").glob("e2*"))


def test_the_recorded_second_freeze_stays_bound_to_insert_f2_2_and_refuses_the_working_controller(tmp_path, monkeypatch):
    """The recorded controller_freeze_2.json (the user's turn-11 decision): insert_f2/2 frozen, transfer from the first
    freeze's controller on the /1 -> /2 certificate, scope VD0 only. Since turn 12 the working file is insert_f2/3: with the
    real docs every stage is refused (no freeze names /3; the transfer does not carry over). The /2 admission path was
    exercised at 0a20443, where VD0 m10d0_vd0 ran under it."""
    if not D.FREEZE_2.exists():
        pytest.skip("no second freeze recorded")
    run = D.OUT / "m10d0_test_t1"
    if not (run / "stage_report.json").exists():
        pytest.skip("archived qualification run not on this machine")
    fr2, fr1 = json.loads(D.FREEZE_2.read_text()), json.loads(D.FREEZE.read_text())
    tr = fr2["qualification_transfer"]
    v2 = subprocess.run(["git", "show", "0a20443:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout
    assert fr2["controller_sha256"] == V2_SHA and fr2["diagnostic_program_sha256"] == O.sha(v2 + O.ORACLE_APPENDIX)
    assert tr["from_freeze_sha256"] == D.R._sha(D.FREEZE) and tr["from_controller_sha256"] == fr1["controller_sha256"]
    assert tr["certificate_sha256"] == D.R._sha(D.CERT) and "VD0 only" in tr["scope"] and "NOT independently passed" in tr["decision"]
    assert D.R._sha(ROOT / "insert_f2.py") not in (fr1["controller_sha256"], fr2["controller_sha256"])
    docs, out, reached = _real_docs(tmp_path, monkeypatch, keep_freeze_2=True)
    (out / "m10d0_test_t1").mkdir(parents=True)
    for f in ("stage_report.json", "stage_raw.json"):
        (out / "m10d0_test_t1" / f).write_bytes((run / f).read_bytes())
    pred = {"test_t1_run": "m10d0_test_t1", "test_t1_report_sha256": D.R._sha(run / "stage_report.json"), "test_t1_raw_sha256": D.R._sha(run / "stage_raw.json")}
    for fz in (D.FREEZE, D.FREEZE_2):
        common = {"plan_sha256": D.R._sha(D.PLAN), "plan_amendment_sha256": D.R._sha(docs / D.AMENDMENT), "freeze_sha256": D.R._sha(fz)}
        for stage in ("test_t1", "repeat_t1", "test_vd0"):
            (docs / f"{stage}_authorization.json").write_text(json.dumps({**_auth(stage, protocols=D.PROTOCOLS), **common, **pred}))
            with pytest.raises(SystemExit, match="differs from the frozen one"):
                D.run(stage, "r1")
    assert reached == []


# ------------------------------------------------------------------ amendment 5 (insert_f2/4-N, vd0_diag4)
def test_prepress_guard_stops_a_rim_jam_early_and_p6_relieves_the_force():
    """VD0 acq02 in caricature (a rigid wedge 1.2 mm inside the rim, the delivered hole top 0.5 mm too deep): insert_f2/1
    keeps pressing (lead and force grow until the stall rule) and leaves the force on; insert_f2/4-N stops in the
    pre-press zone at the 8 N soft limit (prepress_jam) and the P6 relief withdraws the stored lead before reporting."""
    v1, cur = plant("prepress_jam")
    assert v1["version"] == "v1" and v1["status"] == "failed" and "insertion_stall" in v1["final"]
    assert v1["final_force_n"] > 15.0 and v1["lead_max_mm"] > 40.0 and v1["p4_rows"] > 15
    assert cur["status"] == "failed" and not cur["success"] and "ph=P6 prepress_jam" in cur["final"]
    assert cur["peak_n"] < 10.0 and cur["lead_max_mm"] < 0.5 * v1["lead_max_mm"] and cur["final_force_n"] < 1.0 and cur["p4_rows"] <= 6


def test_motion_guard_events_place_idle_stops_on_chunks(tmp_path):
    """Amendment 5: idle-guard stops and aborted jobs from the benchmark's own motion_server.log, placed on the chunk they
    follow; an idle stop followed by more commands is a reference reset (the stored lead is lost; the host is not told)."""
    job = lambda t, k: f"2026-12-08 {t} INFO Job 34713e82-ce85-491c-ab9b-6da91c72485{k}: action 1/1 (delta)"   # noqa: E731
    lines = ["2026-12-08 20:27:38,493 INFO Job e70325b3-7573-4d37-bbe2-1e52eeb5403c: action 1/1 (home)",
             job("20:27:46,078", 1), job("20:27:47,078", 2), job("20:27:48,078", 3),
             "2026-12-08 20:29:00,388 WARNING Idle protection stopped motion: hard_force_limit. Communication remains open.",
             job("20:29:00,450", 4), job("20:29:01,450", 5),
             "2026-12-08 20:29:02,000 WARNING Job 34713e82-ce85-491c-ab9b-6da91c724855 aborted: target refused (stale)"]
    (tmp_path / "motion_server.log").write_text("\n".join(lines) + "\n")
    r = D.motion_guard_events(tmp_path, [2, 1, 2])
    assert r["commands_in_log"] == 5 and r["commands_match_trace"] and r["reference_resets"] == 1
    stop, abort = r["events"]
    assert stop == {"time": "20:29:00,388", "kind": "idle_stop", "reason": "hard_force_limit", "after_commands": 3, "after_chunk": 1, "later_commands": 2, "reference_reset": True}
    assert abort["kind"] == "job_aborted" and abort["reason"].startswith("target refused") and abort["after_chunk"] == 2 and not abort["reference_reset"]
    assert D.motion_guard_events(tmp_path, [2, 1])["commands_match_trace"] is False
    assert D.motion_guard_events(tmp_path / "missing", [1]) is None


def test_in_hand_validates_the_gripper_frame_against_eef_pose_at_rest():
    """Amendment 5: the gripper0_right_gripper frame (from the same locked read as the peg) has the TCP's axes and the grip
    site at (0, 0, 0.097) m; the validation uses only rows where the simulator TCP did not move across the observation."""
    import math as m
    c, s_ = m.cos(0.3), m.sin(0.3)
    g = [[c, s_, 0.0], [s_, -c, 0.0], [0.0, 0.0, -1.0]]                                     # hand down with a yaw (proper rotation)
    hp, b = [0.6, -0.05, 0.25], [0.001, -0.002, 0.097 + 0.0416]
    mat = lambda r, v: [sum(r[i][j] * v[j] for j in range(3)) for i in range(3)]          # noqa: E731
    site = [hp[i] + g[i][2] * 0.097 for i in range(3)]
    peg = [hp[i] + mat(g, b)[i] for i in range(3)]
    row = {"hand_rot": g, "hand_pos": hp, "peg_end": peg, "peg_axis": [0.0, 0.0, 1.0], "tcp": site, "tcp_rot": g,
           "sim_tcp_before": [0.1, 0.2, 0.3], "sim_tcp_world": [0.1, 0.2, 0.3]}
    r = D.in_hand([row, dict(row)])
    assert r["lever_arm_tcp_mm_first"] == [1.0, -2.0, 41.6]
    assert r["frame_validation_at_rest"] == {"rows": 2, "site_vs_eef_pose_mm_max": 0.0, "axes_vs_eef_pose_deg_max": 0.0, "valid": True}
    off = dict(row, tcp=[site[0] + 0.0001, site[1], site[2]])                              # 0.1 mm site disagreement
    assert not D.in_hand([row, off])["frame_validation_at_rest"]["valid"]
    moving = dict(off, sim_tcp_world=[0.1, 0.2, 0.3001])                                   # the TCP moved 0.1 mm: not used
    assert D.in_hand([row, moving])["frame_validation_at_rest"]["rows"] == 1 and D.in_hand([row, moving])["frame_validation_at_rest"]["valid"]


def test_vd0_diag4_runs_only_under_a_third_freeze_with_its_exact_caps(tmp_path, monkeypatch):
    """Amendment 5: vd0_diag4 (4 episodes, seeds 60011, 60010, 60012, 60014 in that order) is refused under the first and
    second freeze records and without a freeze; a third freeze record (the user's written decision; written here in a TEST
    COPY ONLY) admits it alone, with the exact storage cap 4 x (8.6 + 0.3) MB + 1.0 + 0.1 MB = 36.7 MB, 4 runs, 0.9 GPU-h."""
    if D.FREEZE_3.exists():                                                                 # recorded on the user's turn-14 decision
        fr = json.loads(D.FREEZE_3.read_text())
        assert fr["admits"] == ["vd0_diag4"] and fr["qualification_transfer"] is None and "user" in fr["decided_by"]
        assert fr["controller_sha256"] in (D.R._sha(ROOT / "insert_f2.py"),) and "insert_f2/5-N" in fr["decision"]
    assert D.STAGES["vd0_diag4"]["episodes"] == 4 and D.storage_cap_bytes("vd0_diag4") == 36_700_000
    assert IN.protocol(D.PROTOCOLS["vd0diag"])["partitions"]["adapter_diagnostics"]["seeds"] == [60011, 60010, 60012, 60014]
    docs, out, reached = _real_docs(tmp_path, monkeypatch, keep_freeze_2=True)
    monkeypatch.setattr(D, "FREEZE_3", docs / D.FREEZE_3.name)
    if D.FREEZE_3.exists():                                                                 # TEST COPY ONLY: exercise the gate from no third freeze
        D.FREEZE_3.unlink()
    caps = {"storage_gb_cap": 0.0367, "gpu_h_cap": round(4 * D.GPU_H_EPISODE, 6)}
    common = {**_auth("vd0_diag4", protocols=D.PROTOCOLS), **caps, "plan_sha256": D.R._sha(D.PLAN), "plan_amendment_sha256": D.R._sha(docs / D.AMENDMENT)}
    for fz, why in ((None, "third freeze"), (D.FREEZE, "third freeze"), (D.FREEZE_2, "admits test_vd0 only")):
        (docs / "vd0_diag4_authorization.json").write_text(json.dumps({**common, **({"freeze_sha256": D.R._sha(fz)} if fz else {})}))
        with pytest.raises(SystemExit, match=why):
            D.run("vd0_diag4", "r1")
    D.freeze3("cpu test", "test only: admit the four-episode diagnostic")
    with pytest.raises(SystemExit, match="never rewritten"):
        D.freeze3("cpu test", "again")
    fr3 = json.loads(D.FREEZE_3.read_text())
    assert fr3["admits"] == ["vd0_diag4"] and fr3["qualification_transfer"] is None and fr3["controller_sha256"] == D.R._sha(ROOT / "insert_f2.py")
    f3 = {"freeze_sha256": D.R._sha(D.FREEZE_3)}
    (docs / "vd0_diag4_authorization.json").write_text(json.dumps({**common, **f3, "storage_gb_cap": round(4 * D.EPISODE_HARD_BYTES / 1e9, 6)}))
    with pytest.raises(SystemExit):                                                        # the pre-amendment-5 cap (34.4 MB) is not the exact cap
        D.run("vd0_diag4", "r1")
    assert reached == []
    (docs / "vd0_diag4_authorization.json").write_text(json.dumps({**common, **f3}))
    with pytest.raises(SystemExit, match="execute reached"):
        D.run("vd0_diag4", "r1")
    (d, stage, proto_path, budget), kw = reached[0]
    assert stage == "vd0_diag4" and budget["simulator_runs"] == 4 and budget["storage_gb"] == 0.0367 and budget["gpu_h"] == round(4 * D.GPU_H_EPISODE, 6) and budget["api_usd"] == 0.0
    assert IN.protocol(proto_path)["partitions"]["adapter_diagnostics"]["seeds"] == [60011, 60010, 60012, 60014] and "integrity_override" not in kw
    for stage in ("test_t1", "repeat_t1", "test_vd0"):                                     # the third freeze admits nothing else
        (docs / f"{stage}_authorization.json").write_text(json.dumps({**_auth(stage, protocols=D.PROTOCOLS), "plan_sha256": D.R._sha(D.PLAN),
                                                                     "plan_amendment_sha256": D.R._sha(docs / D.AMENDMENT), **f3}))
        with pytest.raises(SystemExit, match="admits only"):
            D.run(stage, "r1")
    assert len(reached) == 1


def test_engineering_checks_on_the_clocked_plant():
    """insert_f2/5-N (user turn 14 C). ENGINEERING tests on the CPU plant, whose clock advances across holds and rows
    (unlike the frozen fake backend); not physical validation. Stationary observations are measured and moving ones
    refused; the deployable vision path inserts; pre-press and deeper jams stop safely with the stored lead withdrawn; a
    motion-server reference reset (fault-injected) ends the push without rebuilding the lead."""
    r = {(x["case"], x["version"]): x for x in plant("engineering_checks")}
    for s_ in range(3):
        v = r[(f"vision_nominal_{s_}", "current")]
        assert v["success"] and v["status"] == "completed" and v["vision_rows"] >= 1 and v["rest_waits"] >= 1 and v["peak_n"] < 20.0 and v["above_30_s"] == 0.0
    mv = r[("vision_moving_arm", "current")]
    assert mv["final"] == "not_at_rest" and mv["vision_rows"] == 0 and mv["peak_n"] == 0.0 and mv["rest_waits"] == 3
    pj = r[("prepress_jam", "current")]
    assert pj["final"] == "prepress_jam" and pj["peak_n"] < 10.0 and pj["lead_max_mm"] < 25.0 and pj["final_force_n"] < 1.0 and pj["relief_mm"]
    for case in ("deeper_jam_10mm", "press_stall_30n"):
        old, new = r[(case, "v4")], r[(case, "current")]
        assert old["lead_max_mm"] > 54.0 and new["final"] == "insertion_stall" and new["lead_max_mm"] < 46.0 < old["lead_max_mm"], case
        assert new["final_force_n"] < 1.0 and abs(new["relief_mm"][0] - new["lead_max_mm"]) < 0.5 and new["above_30_s"] == 0.0, case   # unloading = the stored lead
    assert r[("deeper_jam_10mm", "current")]["peak_n"] < 18.5 < r[("deeper_jam_10mm", "v4")]["peak_n"]
    for case in ("reset_in_deeper_jam", "reset_while_pressing"):
        old, new = r[(case, "v4")], r[(case, "current")]
        assert old["resets"] and new["resets"] == old["resets"]                              # the same injected reset
        assert new["final"] == "unexpected_unload" and new["relief_mm"] == [0.0] and new["final_force_n"] < 1.0, case   # no phantom unload
        assert new["lead_max_mm"] <= new["resets"][0]["lead_lost_mm"] + 0.01 and new["commands"] < old["commands"], case   # the lead is not rebuilt
    assert r[("reset_in_deeper_jam", "v4")]["lead_max_mm"] > 54.0                             # /4-N rebuilt it to the 22 N stall
    for name in ("nominal", "static_gt_kinetic", "rtf_0.37", "realtime", "obs_delay_0.3s", "compliant_k345", "weak_grasp_25n", "no_press_fit"):
        assert r[("push_" + name, "current")]["success"], name
    assert r[("push_static_19_kinetic_12", "current")]["final"] == "insertion_stall"           # needed the removed 22 N escalation


def _load_export_check():
    import importlib.util
    sp = importlib.util.spec_from_file_location("agent_export_check", ROOT / "docs/scale001/m10/d0/agent_export_check.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_agent_export_check_admits_only_deployable_practice_records(tmp_path):
    """Plan section 12.19 F: the provenance check of a candidate agent-view export (nothing is built or launched).
    Diagnostic or oracle-guided provenance, src=or estimates, trusted vocabulary, seeds outside the practice block,
    hash mismatches and method-prescribing task statements are refused; with no practice block fixed it fails closed."""
    X = _load_export_check()
    ev = "f2 insert_f2/5-N bd4cc1 k8 ph=P4 push1:pre8.4mm@8N,F=1.2 src=dr r=0.03,-0.06,-1.66"
    stage = X.REQ["source_stages_allowed"][0]

    def rec(name, kind="deployable", tier="V", evidence=ev, extra=None):
        f = tmp_path / f"{name}.json.gz"
        f.write_bytes(gzip.compress(json.dumps({"schema": REC.SCHEMA, "id": name, "provenance": {"kind": kind, "tier": tier, "stage": stage},
                                                "observable": {"decisions": [{"observation": 0, "evidence": evidence}], **(extra or {})}}).encode()))
        return {"role": "observable_record", "path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}

    skill = {"role": "skill_source", "path": str(ROOT / "insert_f2.py"), "sha256": hashlib.sha256((ROOT / "insert_f2.py").read_bytes()).hexdigest()}
    seeds = {"ok": 5, "diag": 60011, "orc": 6, "leak": 7, "t1": 8, "diagkind": 9}
    ok = X.REQ["task_statement_template"]
    assert X.check([skill, rec("ok")], seeds.get, ok, (1, 100)) == []
    assert X.check([skill, rec("ok")], seeds.get, ok)                                        # no practice block fixed yet
    for m in (rec("diag"), rec("orc", evidence=ev.replace("src=dr", "src=or")), rec("leak", extra={"peg_end": [0, 0, 0]}),
              rec("t1", tier="T1"), rec("diagkind", kind="oracle_diagnostic", tier="VD0"), dict(skill, sha256="0" * 64)):
        assert X.check([m], seeds.get, ok, (1, 100)), m["path"]
    assert X.check([skill], seeds.get, ok + " Then retry.", (1, 100))
    assert not any(w in ok.lower().split() for w in X.REQ["prompt_method_denylist"])
