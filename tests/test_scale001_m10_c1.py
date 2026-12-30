"""SCALE001-M10 C1 (plan section 12.20): fresh seed blocks and regions, the deployable collection path (C1 host, runner,
experience records), sanitized motion events, the stop rule, the gate, and negative paths for indirect oracle leakage.
CPU only: the fake episode backend and synthetic traces; no simulator, no model."""
import ast
import gzip
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_c1 as C  # noqa: E402
import m10_experience as X  # noqa: E402

pytestmark = pytest.mark.usefixtures("c1_certified")
BUDGET = {"authorized_by": "cpu test", "api_usd": 0.0, "gpu_h": 100.0, "simulator_runs": 200, "storage_gb": 1.0}
CTRL = hashlib.sha256((ROOT / "insert_f2.py").read_bytes()).hexdigest()
HOST = hashlib.sha256((ROOT / "m10_c1_host.py").read_bytes()).hexdigest()
SUP = hashlib.sha256((ROOT / "m10_c1_supervise.py").read_bytes()).hexdigest()
ALLOWED = {"stages": ["c1_collect12"], "controllers": [CTRL], "hosts": [HOST]}
PROV = {"kind": "deployable", "tier": "V", "stage": "c1_collect12", "collection": "t", "controller_version": "insert_f2/5-N", "controller_sha256": CTRL,
        "host_sha256": HOST, "recorder_schema": "m9r1-trace/1", "protocol_role": "c1_deployable"}


# ------------------------------------------------------------------ seeds and regions
def test_c1_blocks_are_fresh_and_the_lists_follow_the_prospective_regions():
    sd = json.loads((ROOT / "docs/scale001/m10/f2/seed_disjointness_check_3.json").read_text())
    assert sd["new_blocks_pass"] and sd["blocks_mutually_disjoint"]
    for k in ("c1_practice_acquisition", "c1_nominal_qualification", "c1_generalization_evaluation"):
        assert sd["blocks"][k] == {"size": 1000, "disjoint_from_reserved": True, "collisions": 0}
    reg = json.loads(C.REGIONS.read_text())
    L = reg["lists"]
    assert all(70000 <= s < 71000 for s in L["collection_nominal"] + L["collection_moderate"])
    assert all(71000 <= s < 72000 for s in L["qualification"]) and len(L["qualification"]) == 20
    assert all(72000 <= s < 73000 for s in L["evaluation_moderate"] + L["evaluation_nominal"])
    assert reg["moderate_axis_counts"]["collection_moderate"] == {"hand_xy": 2, "yaw": 2, "peg_x": 1, "peg_z": 1}
    assert reg["moderate_axis_counts"]["evaluation_moderate"] == {"hand_xy": 1, "yaw": 1, "peg_x": 1, "peg_z": 1}
    assert L["qualification"] == sorted(L["qualification"])                  # seed order, no outcome-based choice
    for name, p in C.PROTOCOLS.items():
        assert json.loads(p.read_text()) == C.protocol_doc(name)
    collect = json.loads(C.PROTOCOLS["collect"].read_text())["partitions"]["acquisition_practice"]["seeds"]
    assert collect == sorted(L["collection_nominal"] + L["collection_moderate"]) and len(collect) == 12


def test_exact_resource_requests():
    r = C.request("c1_collect12")
    assert (r["simulator_runs_cap"], r["gpu_h_cap"], r["storage_cap_bytes"], r["api_usd_cap"], r["model_calls"]) == (12, 2.7, 169_100_000, 0.0, 0)
    assert sum(r["storage_breakdown_bytes"].values()) == r["storage_cap_bytes"]
    q = C.request("c1_qual20")
    assert (q["simulator_runs_cap"], q["gpu_h_cap"], q["storage_cap_bytes"]) == (20, 4.5, 174_100_000)
    rq = C.request("c1_requal20")                                                         # user turn 18 C caps: 20 launches, 4.5 GPU-h, 174.1 MB, $0
    assert (rq["simulator_runs_cap"], rq["gpu_h_cap"], rq["storage_cap_bytes"], rq["api_usd_cap"], rq["model_calls"]) == (20, 4.5, 174_100_000, 0.0, 0)


# ------------------------------------------------------------------ host source: deployable by construction
def test_the_c1_host_reads_no_simulator_state():
    tree = ast.parse((ROOT / "m10_c1_host.py").read_text())
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "m9_trace_host" in mods and not {m for m in mods if m and ("oracle" in m or "d0_host" in m)}
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)][1:]   # after the docstring
    for banned in ("sim_rpc_token", "sim_geom", "sim_tcp", "task.json", "trajectory", "oracle"):
        assert not any(banned in s for s in strings), banned


POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"


def _policy(code, out):
    """The host module needs the policy interpreter (numpy); the frozen host redirects stdout, so the result goes to a file."""
    p = subprocess.run([str(POLICY_PY), "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code], capture_output=True, text=True, timeout=120, cwd=str(ROOT),
                       env={"PATH": "/usr/bin:/bin", "M10_C1_CONFIG": "{}"})
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(out.read_text())


def test_protective_stop_and_soft_force_cap_end_the_episode_before_any_chunk_is_sent(tmp_path):
    log = tmp_path / "motion_server.log"
    log.write_text("2026-12-08 20:28:59.100 INFO Job a1: action 1/1 (delta)\n"
                   "2026-12-08 20:29:00.388 WARNING Idle protection stopped motion: hard_force_limit. Communication resumed\n")
    code = f"""
import json, m10_c1_host as H
class E:
    run = {str(tmp_path)!r}; last = None; sent = []
    def execute(self, rows):
        self.sent.append(rows); return {{"status": "completed", "reason": ""}}
e = E()
p = H.SafetyProxy(e, {{"soft_force_cap_n": 18.0}})
p._seen, p._stops, p._refused, p._hist, p._host_refused = 0, [], [], [], False
over = p.execute([[0, 0, -0.001, 0, 0, 0, 1.0, 19.0]])
stop = p.execute([[0, 0, -0.001, 0, 0, 0, 1.0, 18.0]])
bad = H.integrity({{"metrics": {{"peak_tool_force_n": 12.0}}}}, e.last, 10.0, p._stops)
open({str(tmp_path / "r.json")!r}, "w").write(json.dumps({{"over": over, "stop": stop, "sent": len(e.sent), "bad": bad, "classes": H.classify(bad + ["boundary: x"]),
                  "teardown": H.protective({{"kind": "idle_stop", "reason": "cancelled"}})}}))
"""
    r = _policy(code, tmp_path / "r.json")
    assert r["over"]["status"] == "failed" and "soft force" in r["over"]["reason"]
    assert r["stop"] == {"status": "failed", "reason": "protective stop"} and r["sent"] == 0     # nothing reached the motion server
    assert any(b.startswith("protective stop") for b in r["bad"]) and any(b.startswith("motion server stopped") for b in r["bad"])
    assert set(r["classes"]) == {"safety"} and r["teardown"] is False


@pytest.mark.parametrize("when", ["before_stop", "after_stop"])
def test_a_guard_stop_counts_until_the_stop_command_and_teardown_is_logged_not_counted(tmp_path, when):
    log = tmp_path / "motion_server.log"
    log.write_text("2026-12-08 18:36:06.104 INFO Job a4: action 1/1 (delta)\n")
    line = "2026-12-08 18:36:11.846 WARNING Idle protection stopped motion: motion_state timeout after 0.15s. Communication remains open.\n"
    if when == "before_stop":
        log.write_text(log.read_text() + line)
    code = f"""
import json, m10_c1_host as H
from pathlib import Path
class E:
    run = {str(tmp_path)!r}; last = {{"status": "completed", "reason": ""}}
    def start(self, seed, work): return {{}}
    def observe(self):                                                     # the terminal measurement (turn 20 E): 5 N held by an inserted peg
        return {{"wrench": [0, 0, 5.0, 0, 0, 0], "eef_pose": [0.5, 0.1, 0.2, 0, 0, 0], "elapsed_s": 9.0}}
    def stop(self):
        if {when == "after_stop"!r}:
            open({str(log)!r}, "a").write({line!r})
        return {{"success": True, "metrics": {{"peak_tool_force_n": 12.0}}}}
cfg = {{"soft_force_cap_n": 18.0, "halt_file": {str(tmp_path / "HALT.json")!r}, "episode_log_dir": {str(tmp_path / "ep")!r},
       "storage": {{"cap_bytes": 10**9, "root": {str(tmp_path / "root")!r}, "episode_worst_bytes": 1, "record_reserve_bytes": 1}}}}
p = H.SafetyProxy(E(), cfg)
p.start(1, {str(tmp_path / "lab" / "it")!r})
p.note_decision("completed")                                               # a completed episode: no host unloading
p.stop()
log = json.loads(Path({str(tmp_path / "ep" / "lab" / "it.json")!r}).read_text())
open({str(tmp_path / "r.json")!r}, "w").write(json.dumps({{"log": log, "halt": Path({str(tmp_path / "HALT.json")!r}).exists()}}))
"""
    r = _policy(code, tmp_path / "r.json")
    ml = r["log"]["motion_log"]
    if when == "before_stop":
        assert r["halt"] and r["log"]["integrity"]["classes"] == ["safety"] and len(ml["guard_events"]) == 1 and ml["teardown_guard_events"] == []
    else:
        assert not r["halt"] and r["log"]["integrity"]["failures"] == [] and ml["guard_events"] == [] and len(ml["teardown_guard_events"]) == 1
        assert X.sanitize_motion([], ml["guard_events"]) == []                    # teardown never reaches an agent record


# ------------------------------------------------------------------ end to end on the fake backend
def test_collection_end_to_end_on_the_fake_backend_builds_valid_deployable_experiences_and_applies_the_stop_rule(tmp_path):
    out = C.execute(tmp_path / "run", "c1_collect12", BUDGET, episode="fake")
    assert out["stopped"] == "all episodes ran" and out["episodes_scored"] == 12 and out["halt"] is None
    rep = C.build(tmp_path / "run")
    assert rep["episodes"] == 12 and rep["exportable_safe"] == 0                         # the fake backend is not an approved data source: stage level
    assert rep["stage_refusals"] == ["collection: episode backend 'fake' is not approved"] and rep["export_policy"] == "m10-export-policy/2"
    assert all(e["refusals"] == [] and e["value_warnings"] == ["value diagnostic incomplete: trusted task parameters unavailable"] for e in rep["experiences"])
    assert rep["successful"] == 0 and rep["stop_rule"].startswith("STOP AND REPORT")   # report, never extend
    chk = C.export_check(tmp_path / "run", json.loads(C.EXPORT_REQ.read_text())["task_statement_template"])
    assert chk["exportable"] == [] and any("STOP AND REPORT" in r for r in chk["refusals"])
    assert not [r for r in chk["refusals"] if r.startswith("task statement")]
    assert any("prescribes a method: 'spiral'" in r for r in C.export_check(tmp_path / "run", "try a spiral")["refusals"])
    root = tmp_path / "run" / "experience"
    man = json.loads((root / "manifest.json").read_text())["experiences"]
    assert len(man) == 12 and all(set(v) <= {"record.json", "frames.npz"} for v in man.values())
    for e in rep["experiences"]:
        rec = json.loads((root / e["id"] / "record.json").read_text())
        assert rec["provenance"]["kind"] == "deployable" and rec["provenance"]["tier"] == "V"
        assert X.validate(root / e["id"], ALLOWED, [(float(s), "int") for s in json.loads(C.PROTOCOLS["collect"].read_text())["partitions"]["acquisition_practice"]["seeds"]]) == []
    txt = "".join(p.read_text() for p in (tmp_path / "run" / "traces").rglob("*.json"))
    assert "oracle" not in txt and "r_true" not in txt
    assert not (tmp_path / "run" / "trusted" / "oracle").exists()


def test_qualification_on_the_fake_backend_is_disposed_by_the_frozen_gate_without_replacement(tmp_path):
    out = C.execute(tmp_path / "run", "c1_qual20", BUDGET, episode="fake")
    assert out["episodes_scored"] == 20 and not (tmp_path / "run" / "experience").exists()
    rep = C.qualification(tmp_path / "run")
    assert rep["valid"] == 0 and all(e["ik_invalid"] == "task.json unreadable" for e in rep["episodes"])     # fake: no task parameters
    assert rep["disposition"].startswith("inconclusive") and "no replacement" in rep["disposition"]
    with pytest.raises(SystemExit, match="only a collection stage"):
        C.build(tmp_path / "run")


def test_ik_validity_replicates_the_first_draw_and_detects_a_shift(tmp_path):
    code = ("import sys, json; sys.path.insert(0, %r); import c1_ik_check as K\n"
            "n = K.first_draw_held_noise_m(70022).tolist()\n"
            "t = {'factory_init': {'held_noise': n, 'ik_err': [1e-6, 1e-5]}}\n"
            "print(json.dumps([K.check(70022, t), K.check(70023, t), K.check(70022, {'factory_init': {'held_noise': n, 'ik_err': [2e-3, 0.0]}}), n[1]]))") % str(C.DOCS)
    p = subprocess.run([str(C.BENCH_PY), "-I", "-c", code], capture_output=True, text=True, timeout=120)
    ok, shifted, ik_bad, y = json.loads(p.stdout)
    assert ok is None and "IK retry" in shifted and "acceptance" in ik_bad and y == 0.0


def test_a_safety_failure_halts_the_stage_after_the_first_episode(tmp_path):
    out = C.execute(tmp_path / "run", "c1_collect12", BUDGET, episode="fake", integrity_override={"peak_force_n": -1.0})
    assert out["halt"] and "peak tool force" in out["halt"] and out["stopped"].startswith("halt")
    logs = list((tmp_path / "run" / "trusted" / "episodes").rglob("*.json"))
    assert len(logs) == 1 and json.loads(logs[0].read_text())["integrity"]["classes"] == ["safety"]


def test_the_run_gate_refuses_without_an_exact_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DOCS", tmp_path)
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="nothing was run"):
        C.run("c1_collect12", "x")
    need = C.request("c1_collect12")
    a = {"authorized": True, "authorized_by": "user (test)", "stage": "c1_collect12", "partition": "acquisition_practice", "run": "x",
         "protocol_sha256": hashlib.sha256(C.PROTOCOLS["collect"].read_bytes()).hexdigest(), "freeze_sha256": hashlib.sha256(C.FREEZE.read_bytes()).hexdigest(),
         "controller_sha256": CTRL, "host_sha256": HOST,
         "experience_module_sha256": hashlib.sha256((ROOT / "m10_experience.py").read_bytes()).hexdigest(), "model_calls": 0, "training": False, "supervise_module_sha256": SUP,
         **{k: need[k] for k in ("simulator_runs_cap", "gpu_h_cap", "storage_gb_cap", "api_usd_cap")}}
    assert C.authorization_refusal("c1_collect12", "x", a) == []
    assert "storage_gb_cap" in C.authorization_refusal("c1_collect12", "x", {**a, "storage_gb_cap": 1.0})
    assert "run" in C.authorization_refusal("c1_collect12", "y", a)
    assert "freeze_sha256" in C.authorization_refusal("c1_collect12", "x", {**a, "freeze_sha256": None})
    assert "supervise_module_sha256" in C.authorization_refusal("c1_collect12", "x", {**a, "supervise_module_sha256": CTRL})   # the host backstops are pinned
    assert C.prerequisites("c1_collect12") == []                                          # the recorded baseline freeze admits the stage
    monkeypatch.setattr(C, "FREEZE", tmp_path / "baseline_freeze.json")
    assert any("baseline freeze" in b for b in C.prerequisites("c1_collect12"))          # without it nothing is admitted


def test_c1_collect8_is_within_the_turn17_caps_and_needs_its_own_freeze_naming_seeds_hosts_and_reservation(tmp_path, monkeypatch):
    r = C.request("c1_collect8")
    assert r["simulator_runs_cap"] == 8 and r["gpu_h_cap"] <= 1.8 and r["storage_cap_bytes"] <= 120_000_000 and r["api_usd_cap"] == 0.0 and r["model_calls"] == 0
    seeds = json.loads(C.PROTOCOLS["collect8"].read_text())["partitions"]["acquisition_practice"]["seeds"]
    ch = json.loads(C.CHALLENGE.read_text())
    assert seeds == ch["seeds"] and len(seeds) == 8 and all(70000 <= s <= 70999 for s in seeds)
    assert not set(seeds) & set(json.loads(C.PROTOCOLS["collect"].read_text())["partitions"]["acquisition_practice"]["seeds"])
    monkeypatch.setattr(C, "STAGE_FREEZES", {"c1_collect8": tmp_path / "c1_collect8_freeze.json"})
    assert any("c1_collect8_freeze.json missing" in b for b in C.prerequisites("c1_collect8"))     # the baseline freeze alone does not admit it
    with pytest.raises(SystemExit, match="user"):
        C.stage_freeze("c1_collect8", "someone", "x")
    C.stage_freeze("c1_collect8", "user (test)", "turn 17")
    fr = json.loads((tmp_path / "c1_collect8_freeze.json").read_text())
    assert C.prerequisites("c1_collect8") == [] and fr["qualification_transfer"] is None and "not transferred" in fr["qualification_note"]
    assert fr["seeds"] == seeds and fr["supervise_module_sha256"] == SUP and fr["host_sha256"] == HOST and fr["reservation"] == r
    monkeypatch.setattr(C, "SUPERVISE_FILE", ROOT / "insert_f2.py")                                   # any change to the backstops voids the freeze
    assert any("supervise_module_sha256" in b for b in C.prerequisites("c1_collect8"))


def test_c1_requal20_uses_a_fresh_disjoint_nominal_block_and_its_own_freeze():
    sd = json.loads((ROOT / "docs/scale001/m10/f2/seed_disjointness_check_4.json").read_text())
    assert sd["new_blocks_pass"] and sd["blocks"]["c1_requalification"] == {"size": 1000, "disjoint_from_reserved": True, "collisions": 0}
    rs = json.loads(C.REQUAL_SEEDS.read_text())
    fr = json.loads(C.STAGE_FREEZES["c1_requal20"].read_text())
    assert fr["seeds"] == rs["seeds"] == sorted(rs["seeds"]) and len(set(fr["seeds"])) == 20 and all(73000 <= x < 74000 for x in fr["seeds"])
    qual = json.loads(C.REGIONS.read_text())["lists"]["qualification"]
    assert not set(fr["seeds"]) & set(qual)                                              # c1_qual20 episodes are not reused
    assert fr["qualification_transfer"] is None and "does not validate" in fr["qualification_note"]
    q, _ = C.requalification()                                                           # the freeze names the host the stage ran under (history, unchanged)
    assert (fr["host_sha256"], fr["supervise_module_sha256"]) == (q["host_sha256"], q["supervise_module_sha256"]) and q["disposition"] == "pass"
    assert set(C.stage_freeze_refusal("c1_requal20")) == {"stage freeze host_sha256 differs", "stage freeze supervise_module_sha256 differs"}   # turn 20 E changed both: no rerun without a new freeze
    assert [73000, 73999] in json.loads(C.EXPORT_REQ.read_text())["excluded_seed_blocks"]     # never shown to an agent
    a = json.loads((C.DOCS / "authorizations" / "c1_requal20_m10c1_requal20.json").read_text())
    assert a["stage_freeze_sha256"] == C._sha(C.STAGE_FREEZES["c1_requal20"]) and not (C.DOCS / "c1_requal20_authorization.json").exists()


def test_the_baseline_freeze_names_the_frozen_controller_and_boundaries():
    fr = json.loads(C.FREEZE.read_text())
    assert fr["controller_sha256"] == CTRL and fr["controller_version"] == "insert_f2/5-N" and fr["qualification_transfer"] is None
    mb = json.loads((ROOT / fr["modification_boundaries"]).read_text())
    assert mb["admission_check"]["status"].startswith("NOT BUILT")
    assert mb["host_enforced_regardless_of_candidate"]["soft_force_cap_n"] == C.SOFT_FORCE_CAP_N == 18.0
    with pytest.raises(SystemExit, match="never rewritten"):
        C.freeze_baseline("user (test)", "x")


# ------------------------------------------------------------------ experience records: indirect oracle leakage (negative paths)
def _npy(shape=(240, 320, 3), descr="|u1"):
    hdr = repr({"descr": descr, "fortran_order": False, "shape": shape}).encode()
    hdr += b" " * (64 - (10 + len(hdr) + 1) % 64) + b"\n"
    n = 1
    for x in shape:
        n *= x
    return b"\x93NUMPY\x01\x00" + len(hdr).to_bytes(2, "little") + hdr + bytes(n)


def _trace(d, item="acq01", evidence=None, extra_npz=None, shape=(240, 320, 3)):
    d.mkdir(parents=True, exist_ok=True)
    ev = evidence or ["f2 insert_f2/5-N bd4cc1 k0 ph=P1 align tr=P0>P1:geometry_ok src=vis r=0.10,-0.20,6.00 dF=0.0,0.0,0.0",
                      "f2 insert_f2/5-N bd4cc1 k1 ph=P6 prepress_jam src=dr r=0.40,1.10,-1.70 dF=0.1,0.6,0.4"]
    pose = [[0.6, -0.05, 0.1, 3.1, 0.0, 0.0], [0.6, -0.051, 0.1, 3.1, 0.0, 0.0]]
    num = {"obs_t": [0.0, 1.0], "obs_elapsed_s": [0.0, 1.0], "obs_soft_force_n": [10.0, 8.0], "obs_pad_gap_m": [0.008, 0.008], "obs_sample_skew_s": [0.01, 0.01],
           "obs_ready": [True, True], "obs_homed": [True, True], "obs_eef_pose": pose, "obs_wrench": [[0.0] * 6, [0.1, 0.6, 6.0, 0, 0, 0]], "obs_joint_angles": [[0.1] * 7] * 2,
           "obs_tip_force_n": [[0.0] * 3] * 2, "obs_tip_lever_arm_torque_nm": [[0.0] * 3] * 2, "obs_tip_torque_native_left": [[0.0] * 3] * 2, "obs_tip_torque_native_right": [[0.0] * 3] * 2,
           "commands": [[0.0, 0.0, -0.001, 0, 0, 0, 1.0, 8.0]], "command_chunk": [0], "chunk_t_start": [0.1], "chunk_t_end": [0.9], "chunk_after_observation": [0]}
    with gzip.open(d / f"{item}.numeric.json.gz", "wt") as g:
        g.write(json.dumps(num))
    with zipfile.ZipFile(d / f"{item}.frames.npz", "w") as z:
        for cam in ("head", "left_wrist", "right_wrist"):
            z.writestr(f"o000_{cam}.npy", _npy(shape))
        for k, v in (extra_npz or {}).items():
            z.writestr(k, v)
    meta = {"schema": "m9r1-trace/1", "label": "c1_collect12_base", "item": item, "partition": "acquisition_practice", "ended_by": "stop", "observations": 2,
            "chunks": [{"after_observation": 0, "status": "completed", "reason": "", "commands": 1}], "commands": 1,
            "decisions": [{"observation": i, "status": "continue" if i == 0 else "failed", "evidence": e, "actions": 1 if i == 0 else None, "error": False, "prints": "", "compute_s": 0.01}
                          for i, e in enumerate(ev)],
            "motion": [{"mode": "impedance", "fault": ""}] * 2, "recorder_fault": None, "limits": {}, "files": {}, "dropped": []}
    (d / f"{item}.json").write_text(json.dumps(meta))
    return d


ROW = {"success": False, "ended": "failed", "peak_force_band": "below_15N", "seed": 70123, "official": {"progress": {"insertion_depth_m": 0.00175, "xy_dist_m": 0.00022}}}
LOG = {"integrity": {"failures": []}, "motion_log": {"guard_events": []}}
TASK = {"seed": 70123, "factory_init": {"fixed_pos": [0.61234, -0.02345, 0.05], "fixed_yaw": 1.2345, "held_noise": [0.0012345, 0.0, -0.0008765],
                                        "hand_target": [0.6, 0.0, 0.12], "ik_err": [1e-6, 2e-6]}}


def _exp(tmp_path, **kw):
    tr = _trace(tmp_path / "traces", **kw)
    eid = X.build("r", "c1_collect12_base", "acq01", tr, ROW, LOG, PROV, tmp_path / "exp")
    return tmp_path / "exp" / eid


def _vals():
    return X.trusted_values(ROW["seed"], TASK, ROW["official"])


def test_a_clean_synthetic_experience_validates_and_carries_every_required_part(tmp_path):
    d = _exp(tmp_path)
    rec = json.loads((d / "record.json").read_text())
    assert X.validate(d, ALLOWED, _vals()) == []
    assert rec["outcome"] == {"inserted": False, "controller_claim": "failed", "ended": "failed", "end_reason": "prepress_jam", "peak_force_band": "below_15N", "safety_eligible": True}
    assert rec["phases"] == [{"observation": 0, "transition": "P0>P1:geometry_ok"}] and len(rec["estimates"]) == 2 and rec["estimates"][1]["src"] == "dr"
    assert len(rec["keyframes"]) == 3 and rec["chunks"][0]["realized_translation_m"] is not None and rec["missing"] == []


def _edit(d, fn):
    rec = json.loads((d / "record.json").read_text())
    fn(rec)
    (d / "record.json").write_text(json.dumps(rec))


@pytest.mark.parametrize("case", ["seed_in_evidence", "depth_in_mm", "held_noise_number", "yaw_in_degrees", "name_in_mode", "oracle_src", "extra_key",
                                  "provenance_diagnostic", "raw_motion_text", "hole_position_as_number"])
def test_indirect_oracle_leakage_is_refused(tmp_path, case):
    d = _exp(tmp_path)
    edits = {
        "seed_in_evidence": lambda r: r["decisions"][0].__setitem__("evidence", r["decisions"][0]["evidence"] + " k=70123"),
        "depth_in_mm": lambda r: r["decisions"][1].__setitem__("evidence", r["decisions"][1]["evidence"] + " d=1.75"),
        "held_noise_number": lambda r: r["steps"][1].__setitem__("pad_gap_m", 0.0012345),
        "yaw_in_degrees": lambda r: r["decisions"][0].__setitem__("evidence", r["decisions"][0]["evidence"] + " a=70.73"),
        "name_in_mode": lambda r: r["steps"][0].__setitem__("mode", "hole_top"),
        "oracle_src": lambda r: r["decisions"][1].__setitem__("evidence", r["decisions"][1]["evidence"].replace("src=dr", "src=or")),
        "extra_key": lambda r: r["outcome"].__setitem__("xy_dist_m", 0.00022),
        "provenance_diagnostic": lambda r: r["provenance"].update(kind="oracle_diagnostic", tier="VD0"),
        "raw_motion_text": lambda r: r["motion_events"].append({"after_chunk": 0, "type": "protective_stop", "cause": "Idle protection stopped motion: hard_force_limit"}),
        "hole_position_as_number": lambda r: r["steps"][0]["eef_pose"].__setitem__(0, 0.61234),
    }
    _edit(d, edits[case])
    assert X.validate(d, ALLOWED, _vals()), case


@pytest.mark.parametrize("case", ["extra_file", "symlink", "subdir", "tampered_frames", "extra_array", "wrong_shape"])
def test_artifact_tampering_is_refused(tmp_path, case):
    if case == "wrong_shape":
        with pytest.raises(X.ExperienceError, match="uint8 240x320x3"):          # refused already when the record is built
            _exp(tmp_path, shape=(240, 320, 4))
        return
    d = _exp(tmp_path)
    if case == "extra_array":
        with zipfile.ZipFile(d / "frames.npz", "a") as z:
            z.writestr("oracle.npy", _npy((3,), "<f8"))
    if case == "extra_file":
        (d / "notes.json").write_text(json.dumps(TASK))
    elif case == "symlink":
        (d / "link.json").symlink_to(tmp_path / "traces" / "acq01.json")
    elif case == "subdir":
        (d / "more").mkdir()
    elif case == "tampered_frames":
        with zipfile.ZipFile(d / "frames.npz", "a") as z:
            z.writestr("o001_head.npy", _npy())
    assert X.validate(d, ALLOWED, _vals()), case


def test_build_refuses_an_oracle_estimate_and_marks_missing_artifacts(tmp_path):
    with pytest.raises(X.ExperienceError, match="src=or"):
        _exp(tmp_path / "a", evidence=["f2 insert_f2/5-N bd4cc1 k0 ph=P4 push1 src=or r=0.1,0.1,-1.0 dF=0,0,1"])
    tr = _trace(tmp_path / "b" / "traces")
    (tr / "acq01.frames.npz").unlink()
    m = json.loads((tr / "acq01.json").read_text())
    m["dropped"] = [{"what": "keyframes", "why": "storage limit", "uncompressed_bytes": 1}]
    (tr / "acq01.json").write_text(json.dumps(m))
    eid = X.build("r", "c1_collect12_base", "acq01", tr, ROW, LOG, PROV, tmp_path / "b" / "exp")
    rec = json.loads((tmp_path / "b" / "exp" / eid / "record.json").read_text())
    assert rec["missing"] == [{"artifact": "keyframes", "why": "storage limit"}] and rec["keyframes"] == []
    assert X.validate(tmp_path / "b" / "exp" / eid, ALLOWED, _vals()) == []


def test_sanitized_motion_events_use_fixed_vocabularies_only():
    ev = X.sanitize_motion([{"status": "completed", "reason": "", "commands": 2}, {"status": "failed", "reason": "soft force request refused: busy", "commands": 1},
                            {"status": "cancelled", "reason": "cancelled", "commands": 1}],
                           [{"kind": "idle_stop", "reason": "hard_force_limit", "after_commands": 2}, {"kind": "idle_stop", "reason": "cancelled by stop", "after_commands": 4}])
    assert ev == [{"after_chunk": 1, "type": "command_refused", "cause": "soft_force_refused"}, {"after_chunk": 2, "type": "incomplete_execution", "cause": "cancelled"},
                  {"after_chunk": 0, "type": "protective_stop", "cause": "force_limit"}]
    assert all(e["type"] in X.EVENT_TYPES and e["cause"] in X.EVENT_CAUSES for e in ev)


def test_diagnostic_records_are_not_reclassified():
    """vd0_diag4 / D0 observable records stay oracle_diagnostic; nothing in C1 rewrites them."""
    import m10_record as REC
    assert REC.DIAGNOSTIC == "oracle_diagnostic"
    src = (ROOT / "m10_c1.py").read_text() + (ROOT / "m10_experience.py").read_text()
    assert "promote(" not in src


# ------------------------------------------------------------------ c1_acq1 and c1_eval12 runner (turn 16)
def test_acquisition_and_evaluation_requests_and_protocols():
    a = C.acq_request()
    assert (a["simulator_runs_cap"], a["gpu_h_cap"], a["storage_cap_bytes"], a["api_usd_cap"], a["model_requests_cap"], a["candidate_revisions_cap"]) == (24, 5.4, 345_400_000, 3.0, 20, 4)
    assert (a["model"], a["prompt_cache_ttl"]) == ("claude-opus-5-5", "1h") and sum(a["storage_breakdown_bytes"].values()) == a["storage_cap_bytes"]
    e = C.request("c1_eval12")
    assert (e["simulator_runs_cap"], e["gpu_h_cap"], e["storage_cap_bytes"], e["api_usd_cap"]) == (12, 2.7, 108_200_000, 0.0)
    ev = [json.loads(C.PROTOCOLS[b].read_text())["partitions"]["independent_evaluation"]["seeds"] for b in ("eval_a", "eval_b")]
    assert ev == [[72002, 72013, 72017], [72024, 72065, 72244]]
    ad = json.loads(C.ADAPT_SEEDS.read_text())
    assert ad["seeds"] == json.loads(C.PROTOCOLS["acq"].read_text())["partitions"]["acquisition_practice"]["seeds"] and len(ad["seeds"]) == 6
    assert set(ad["seeds"]) <= set(json.loads(C.PROTOCOLS["collect"].read_text())["partitions"]["acquisition_practice"]["seeds"])
    assert ad["prepress_jam_seeds"] and len(ad["insertion_seeds"]) >= 2
    with pytest.raises(SystemExit, match="never rewritten"):
        C.adaptation_seeds("m10c1_collect12", "test")
    v2 = json.loads(C.ADAPT_SEEDS_V2.read_text())                                         # user turn 18 B: the approved set, frozen after eligibility
    assert v2["seeds"] == C.ADAPT_V2 == [70014, 70031, 70035, 70041, 70058, 70082] == json.loads(C.PROTOCOLS["acq_v2"].read_text())["partitions"]["acquisition_practice"]["seeds"]
    assert v2["prepress_jam_seeds"] == [70058, 70082] and len(v2["insertion_seeds"]) == 4 and C.STAGES["c1_acq1"]["protocol"] == "acq_v2"
    assert set(v2["eligibility"]) == {str(x) for x in C.ADAPT_V2} and v2["export_policy"] == "m10-export-policy/2"
    with pytest.raises(SystemExit, match="never rewritten"):
        C.adaptation_seeds_v2(["m10c1_collect12"], "user test")


def test_a_candidate_runs_under_its_own_renamed_version_and_provenance(tmp_path):
    src = (ROOT / "insert_f2.py").read_text()
    assert 'VERSION = "insert_f2/5-N+c2"' in C._rename_version(src, 2)
    with pytest.raises(ValueError):
        C._rename_version("x = 1\n", 1)
    res = C.acq_score(tmp_path, 1, src, "cpu test", episode="fake")
    assert len(res["episodes"]) == 6 and res["halt"] is None and res["root"]
    assert res["exportable"] == set()                                                    # fake backend: not an approved data source, nothing served
    raw = json.loads((tmp_path / "c1" / "stage_raw.json").read_text())
    prog = (tmp_path / "c1" / "program" / "insert_f2.py").read_text()
    assert raw["controller_version"] == "insert_f2/5-N+c1" and raw["controller_sha256"] == hashlib.sha256(prog.encode()).hexdigest() != CTRL
    assert raw["baseline_controller_sha256"] == CTRL
    rep = json.loads((tmp_path / "c1" / "collection_report.json").read_text())
    assert rep["stop_rule"].startswith("not applicable")
    rec = json.loads(next((tmp_path / "c1" / "experience").glob("exp_*/record.json")).read_text())
    assert rec["provenance"]["controller_version"] == "insert_f2/5-N+c1" and rec["provenance"]["stage"] == "c1_acq1"


def test_the_paired_evaluation_report_counts_pairs_by_seed_position(tmp_path):
    src = C._rename_version((ROOT / "insert_f2.py").read_text(), 1)
    order = [("A", "eval_a"), ("B", "eval_a"), ("B", "eval_b"), ("A", "eval_b")]
    runs = []
    for i, (arm, blk) in enumerate(order, 1):
        d = tmp_path / f"{i}_{arm}_{blk}"
        o = C.execute(d, "c1_eval12", BUDGET, proto_path=C.PROTOCOLS[blk], episode="fake", program_src=None if arm == "A" else src, label=f"c1_eval12_{arm}_{blk}")
        runs.append({"arm": arm, "block": blk, "dir": str(d), "stopped": o["stopped"], "halt": o["halt"], "controller_sha256": o["controller_sha256"]})
    rep = C.paired_report(tmp_path, runs)
    assert rep["complete_pairs"] == 6 and rep["incomplete_positions"] == [] and set(rep["by_seed_position"]) == {1, 2, 3, 4, 5, 6}
    assert rep["order"] == order and rep["conversions"] + rep["regressions"] <= 6 and "exploratory" in rep["status"]
    assert runs[0]["controller_sha256"] == CTRL != runs[1]["controller_sha256"]
    part = C.paired_report(tmp_path, runs[:3])
    assert part["complete_pairs"] == 3 and part["incomplete_positions"] == [4, 5, 6]


def test_the_acquisition_gate_refuses_without_an_exact_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ACQ_AUTH", tmp_path / "c1_acq1_authorization.json")
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="nothing was run"):
        C.run_acq("x", "m10c1_collect12")
    import m10_acq as A
    need = C.acq_request()
    a = {"authorized": True, "authorized_by": "user (test)", "stage": "c1_acq1", "partition": "acquisition_practice", "run": "x", "collection_run": "c",
         "protocol_sha256": C.protocol_shas("c1_acq1"), "adaptation_seeds_sha256": hashlib.sha256(C.ADAPT_SEEDS_V2.read_bytes()).hexdigest(),
         "freeze_sha256": hashlib.sha256(C.FREEZE.read_bytes()).hexdigest(), "controller_sha256": CTRL, "host_sha256": HOST,
         "experience_module_sha256": hashlib.sha256((ROOT / "m10_experience.py").read_bytes()).hexdigest(),
         "modules_sha256": {m: hashlib.sha256((ROOT / m).read_bytes()).hexdigest() for m in C.ACQ_MODULES}, "supervise_module_sha256": SUP,
         "model": A.CFG["model"], "prompt_cache_ttl": "1h", "effort": A.CFG["effort"], "max_tokens": A.CFG["max_tokens"], "training": False, "prices_verified_on": "2026-12-09",
         **{k: need[k] for k in ("simulator_runs_cap", "gpu_h_cap", "storage_gb_cap", "api_usd_cap", "model_requests_cap", "candidate_revisions_cap", "adaptation_episodes_cap")}}
    assert C.acq_authorization_refusal("x", a, "c") == ["launch_manifest"]               # turn 20 F: the full launch manifest is part of the record
    a["launch_manifest"] = json.loads(json.dumps(C.launch_manifest("c")))
    assert set(a["launch_manifest"]) == {"runner_and_dependencies_sha256", "import_closure", "acquisition_modules_sha256", "controller_sha256", "host_sha256", "supervise_module_sha256", "export",
                                         "adaptation", "qualification", "prompt", "budget"}
    assert all(a["launch_manifest"]["runner_and_dependencies_sha256"].values()) and "m10_c1.py" in a["launch_manifest"]["runner_and_dependencies_sha256"]
    assert "m8_meter.py" in a["launch_manifest"]["runner_and_dependencies_sha256"] and a["launch_manifest"]["budget"]["cfg"]["max_tokens"] == 8000
    assert C.acq_authorization_refusal("x", a, "c") == []
    assert C.acq_authorization_refusal("x", {**a, "launch_manifest": {**a["launch_manifest"], "host_sha256": "0" * 64}}, "c") == ["launch_manifest"]
    assert "api_usd_cap" in C.acq_authorization_refusal("x", {**a, "api_usd_cap": 5.0}, "c")
    assert "modules_sha256" in C.acq_authorization_refusal("x", {**a, "modules_sha256": {}}, "c")
    assert "prompt_cache_ttl" in C.acq_authorization_refusal("x", {**a, "prompt_cache_ttl": "5m"}, "c")
    assert C.acq_authorization_refusal("x", {**a, "prices_verified_on": None}, "c")
    assert "collection_run" in C.acq_authorization_refusal("x", a, "other")
    with pytest.raises(SystemExit, match="unknown stage"):
        C.run("c1_acq1", "x")                                                            # never through the unpaid stage path


def test_run_acq_refuses_when_no_listed_collection_is_exportable_and_runs_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "ACQ_AUTH", tmp_path / "auth.json")
    (tmp_path / "auth.json").write_text("{}")
    monkeypatch.setattr(C, "acq_authorization_refusal", lambda *a: [])
    monkeypatch.setattr(C, "prerequisites", lambda s: [])
    seen = []
    monkeypatch.setattr(C, "export_check", lambda d, t: seen.append(Path(d).name) or {"exportable": ["exp_1"] if Path(d).name == "b" else [], "stage_refusals": ["not isolated"]})
    with pytest.raises(SystemExit, match="collections must be exactly m10c1_collect12,m10c1_collect8"):
        C.run_acq("r", "a,b")                                                            # turn 20 F: both approved inventories, nothing else
    assert seen == [] and not (tmp_path / "r").exists()
