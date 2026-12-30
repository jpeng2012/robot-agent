"""SCALE001-M6-R2: the trusted ClothDojo adapter, CPU only. No test starts a simulator: the driver refuses under pytest
without an injected stand-in, the episode server refuses without the driver's registration, and the host tests use
the CPU stand-in episode. Numeric checks run in the policy environment, scorer checks in the M6 environment, both as
subprocesses on temporary script files."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m6_cloth as CL  # noqa: E402
import m6_guard as G  # noqa: E402
import m6_r2 as R2  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
M6_PY = G.M6 / "venv/bin/python"
needs_policy = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
needs_m6 = pytest.mark.skipif(not M6_PY.exists(), reason="M6 environment not present")
D = ROOT / "docs/scale001/m6r2"


def _run(py, code, tmp_path, env=None, timeout=600):
    f = tmp_path / f"t_{abs(hash(code)) % 10**8}.py"
    f.write_text("import sys\nsys.path.insert(0, %r)\n" % str(ROOT) + textwrap.dedent(code))
    p = subprocess.run([str(py), str(f)], capture_output=True, text=True, cwd=str(ROOT), timeout=timeout, env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ validator: form, limits, step limit, geometry
VALIDATOR = """
import json, numpy as np, m6_cloth_safety as S
C, K = S.contract(), S.kinematics()
H = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]
def v(rows, prev=H, rem=2000):
    return S.validate_chunk(rows, prev, rem, C, K)
def row(**kw):
    r = list(H)
    for k, x in kw.items():
        r[int(k[1:])] = x
    return r
out = {}
out["valid_hold"] = v([H] * 50)
out["empty"] = v([])
out["wrong_width"] = v([H[:13]])
out["too_long"] = v([H] * 51)
out["over_remaining"] = v([H] * 5, rem=4)
out["nan"] = v([row(j0=float("nan"))])
out["string"] = v([[*H[:13], "1"]])
out["joint_limit"] = v([row(j2=0.01)], prev=row(j2=0.0))                    # joint 3 of the left arm must be <= 0
out["joint2_below_zero"] = v([row(j1=-1e-9)])                              # the measured-angle case: rejected, never clamped
out["gripper_high"] = v([row(j6=1.01)])
out["gripper_low"] = v([row(j13=-0.01)])
out["step_at_limit"] = v([row(j0=0.03)])
out["step_over_limit"] = v([row(j0=0.0301)])
out["step_inside_chunk"] = v([row(j0=0.03), row(j0=0.0601), row(j0=0.0901)])
out["step_from_previous"] = v([row(j0=0.5)], prev=row(j0=0.48))
# geometry: the downward capture pose of the probe is inside; the same pose 3 cm lower pushes the finger boxes below the table
import m6_r2_probe as P
q = P._ik(K, np.array([0.43, 0.19, 0.811]), np.array([-0.5, 1.4, -0.7, 0.0, 0.7, 0.0]))
ql = P._ik(K, np.array([0.43, 0.19, 0.781]), q)
cap = list(H); cap[:6] = list(map(float, q))
low = list(H); low[:6] = list(map(float, ql))
out["capture_pose"] = v([cap], prev=cap)
out["below_table"] = v([low], prev=low)
# separation: both arms turned toward the centre
sep = list(H); sep[0] = -1.5; sep[7] = 1.5; sep[1] = 1.2; sep[8] = 1.2; sep[2] = -1.0; sep[9] = -1.0
out["arms_together"] = v([sep], prev=sep)
# after-step rules on the simulator's body poses (here: forward kinematics of a pose)
def body_q(r):
    R, p = K.fk(K.q16(r))
    import numpy as np
    def quat(M):
        w = np.sqrt(max(0.0, 1 + M[0, 0] + M[1, 1] + M[2, 2])) / 2
        x = np.sqrt(max(0.0, 1 + M[0, 0] - M[1, 1] - M[2, 2])) / 2 * np.sign(M[2, 1] - M[1, 2])
        y = np.sqrt(max(0.0, 1 - M[0, 0] + M[1, 1] - M[2, 2])) / 2 * np.sign(M[0, 2] - M[2, 0])
        z = np.sqrt(max(0.0, 1 - M[0, 0] - M[1, 1] + M[2, 2])) / 2 * np.sign(M[1, 0] - M[0, 1])
        return [x, y, z, w]
    return np.array([[*p[i], *quat(R[i])] for i in range(len(R))])
out["observed_home"] = S.observed_stop(body_q(H), C, K)
out["observed_below"] = S.observed_stop(body_q(low), C, K)
out["observed_together"] = S.observed_stop(body_q(sep), C, K)
bad = body_q(H); bad[3, 2] = float("nan")
out["observed_nan"] = S.observed_stop(bad, C, K)
out["contact_arm_table"] = S.contact_stop({"arm_environment": 1, "base_environment": 2}, C)
out["contact_finger_table"] = S.contact_stop({"finger_environment": 3, "base_environment": 2}, C)
out["contact_arm_arm"] = S.contact_stop({"arm_arm": 1}, C)
print(json.dumps(out))
"""


@needs_policy
def test_validator_rejects_without_clamping(tmp_path):
    o = _run(POLICY_PY, VALIDATOR, tmp_path)
    assert o["valid_hold"] == [] and o["step_at_limit"] == [] and o["capture_pose"] == []
    for k, rule in (("empty", "form"), ("wrong_width", "form"), ("too_long", "form"), ("over_remaining", "form"), ("nan", "form"), ("string", "form"), ("joint_limit", "joint_limit"),
                    ("joint2_below_zero", "joint_limit"), ("gripper_high", "gripper_range"), ("gripper_low", "gripper_range"), ("step_over_limit", "step_limit"), ("step_inside_chunk", "step_limit")):
        assert o[k] and o[k][0].startswith(rule), (k, o[k])
    assert o["step_from_previous"] == []
    assert o["below_table"] and "workspace" in o["below_table"][0]
    assert o["arms_together"] and "separation" in o["arms_together"][0]


@needs_policy
def test_after_step_stop_rules(tmp_path):
    o = _run(POLICY_PY, VALIDATOR, tmp_path)
    assert o["observed_home"] is None
    assert o["observed_below"].startswith("observed workspace")
    assert o["observed_together"].startswith("observed separation")
    assert o["observed_nan"] == "non_finite_state"
    assert o["contact_arm_table"] == "collision: arm_environment touching" and o["contact_arm_arm"] == "collision: arm_arm touching"
    assert o["contact_finger_table"] is None                       # fingers may touch the table; the bases always rest on it


@needs_policy
def test_contract_frozen_and_derivation_consistent(tmp_path):
    o = _run(POLICY_PY, """
        import json, hashlib, m6_cloth_safety as S
        from pathlib import Path
        C = S.contract()
        a = json.loads(Path("docs/scale001/m6r2/m6r2_authorization.json").read_text()) if Path("docs/scale001/m6r2/m6r2_authorization.json").exists() else None
        bad_kin = None
        try:
            S.contract(kin_path=Path("docs/scale001/m6r2/partitions.json"))
        except S.ContractError as e:
            bad_kin = str(e)
        print(json.dumps({"sha": C["sha256"], "step": C["step_limit_rad"], "cap": C["velocity_limit_rad_s"] * C["control_dt_s"], "auth": a, "bad_kin": bad_kin, "force": [r for r in C["rules_before_execution"] + C["rules_after_each_step"] if "force" in r.lower()]}))
    """, tmp_path)
    assert o["step"] <= o["cap"] and o["step"] == 0.03
    assert o["bad_kin"] and o["force"] == []
    archived = json.loads((G.M6 / "out/m6r2/r2_run2/m6r2_authorization.archived.json").read_text()) if (G.M6 / "out/m6r2/r2_run2/m6r2_authorization.archived.json").exists() else None
    if archived:
        assert archived["safety_contract_sha256"] == o["sha"], "the contract changed after the probe was authorized"
    deriv = json.loads((D / "safety_derivation.json").read_text())
    assert deriv["parameters"]["step_limit_rad"]["value"] == o["step"]


@needs_policy
def test_kinematics_reproduces_simulator_and_model_check(tmp_path):
    npz = G.M6 / "out/m6r2/r2_run1/kin_g1_privileged.npz"
    dump = G.M6 / "out/m6r2/r2_run1/003_kin.json"
    if not npz.exists() or not dump.exists():
        pytest.skip("the M6-R2 kinematics dump is not on this machine")
    o = _run(POLICY_PY, f"""
        import json, m6_cloth_safety as S, m6_r2_derive as DV
        v = DV.verify(S.kinematics(), {str(npz)!r})
        d = json.load(open({str(dump)!r}))
        arm = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]; t = d["joint_type"]
        b = {{"bodies": d["bodies"], "joint_parent": d["joint_parent"], "joint_child": d["joint_child"], "joint_type": t, "joint_q": d["joint_q_start"][:len(t)], "joint_X_p": d["joint_X_p"], "joint_X_c": d["joint_X_c"],
             "joint_axis": [d["joint_axis"][d["joint_qd_start"][i]] if t[i] in (0, 1) else [0.0, 0.0, 0.0] for i in range(len(t))], "limit_lower": d["joint_limit_lower"], "limit_upper": d["joint_limit_upper"],
             "target_ke": [d["joint_target_ke"][i] for i in arm], "target_kd": [d["joint_target_kd"][i] for i in arm], "velocity_limit_rad_s": [d["joint_velocity_limit"][i] for i in arm],
             "effort_limit": [d["joint_effort_limit"][i] for i in arm], "box_corners": [c.tolist() for _, c in DV.arm_boxes(d)]}}
        same = S.model_differences(S.kinematics(), b)
        b["limit_upper"] = list(b["limit_upper"]); b["limit_upper"][1] += 0.01
        b["box_corners"] = b["box_corners"][:-1]
        print(json.dumps({{**v, "same": same, "perturbed": S.model_differences(S.kinematics(), b)}}))
    """, tmp_path)
    assert o["samples"] >= 32 and o["max_position_difference_m"] < 1e-5 and o["max_rotation_matrix_difference"] < 1e-5
    assert o["same"] == [] and set(o["perturbed"]) == {"limit_upper", "collision boxes"}


# ------------------------------------------------------------------ partitions and information boundaries
def test_partitions_frozen_disjoint_and_not_served(tmp_path):
    p = CL.protocol()
    fresh = CL.build_partitions()
    assert all(p[k] == fresh[k] for k in fresh)
    g = [x for n in CL.SERVED for x in p["partitions"][n]["garments"]]
    assert len(g) == len(set(g)) == 10 and set(p["partitions"]["adapter_diagnostics"]["garments"]) == set(CL.DIAGNOSTICS)
    for n in ("acquisition_practice", "methodology_development"):
        assert sorted(i for _, i in p["partitions"][n]["items"]) == [0, 1, 2, 3]       # every initial heading appears
    assert p["partitions"]["independent_evaluation"]["files_on_this_machine"] is False
    assert CL.items("acquisition_practice", p) == ["acq01", "acq02", "acq03", "acq04"]
    with pytest.raises(CL.ProtocolError):
        CL.items("independent_evaluation", p)
    bad = json.loads((D / "partitions.json").read_text())
    bad["partitions"]["methodology_development"]["garments"][0] = bad["partitions"]["acquisition_practice"]["garments"][0]
    bad["partitions"]["methodology_development"]["items"][0][0] = bad["partitions"]["acquisition_practice"]["garments"][0]
    f = tmp_path / "overlap.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(CL.ProtocolError, match="both"):
        CL.protocol(f)
    unseen = {a["asset_id"] for a in json.loads(CL.INVENTORY.read_text())["assets"] if a["split"] == "unseen"}
    assert not unseen & set(g)
    on_disk = {d.name for d in (G.M6 / "hf/benchmark/conditions/nocs-fold/states").iterdir() if d.is_dir()}
    assert not on_disk & unseen and on_disk <= set(g)


def test_task_text_and_feedback_withhold_privileged_information():
    cfg = {"max_score_calls": 4, "max_saves": 6, "max_turns": 40, "max_cost_usd": 2.2}
    t = CL.task_text(CL.BOUNDS, cfg, ("numpy",))
    import re
    assert not re.findall(r"\{[a-z_]+\}", t), "an unfilled field in the task text"
    p = CL.protocol()
    for g in [x for n in CL.SERVED for x in p["partitions"][n]["garments"]]:
        assert g not in t
    for word in ("0.1422", "area compression", "layer flatness", "rectangle", "overlap", "support", "NOCS", "particle", "template", "heading 90"):
        assert word.lower() not in t.lower(), word
    row = {"category": "not_folded", "ended": "completed", "commands": 150, "validated_commands": 150, "chunks": 3, "rejected": [], "safety_stop": None,
           "official": {"success": False, "terminal": {"fold_quality": -1.7033, "speed_rms_m_s": 0.001}, "best_observed": {"step": 450, "fold_quality": -1.67}, "time_average_fold_quality": -1.7}}
    fb = CL.practice_feedback(row)
    assert tuple(fb) == CL.FEEDBACK_FIELDS and fb["terminal_fold_quality"] == -1.7 and fb["declaration_vs_official"] == "disagree"
    assert "best" not in json.dumps(fb) and "speed" not in json.dumps(fb) and "time_average" not in json.dumps(fb)
    assert CL.practice_feedback({**row, "official": None, "category": "safety_stop", "safety_stop": "x", "ended": "safety_stop"})["terminal_fold_quality"] is None


@needs_policy
def test_host_episode_lifecycle_and_trace_boundaries(tmp_path):
    progs = tmp_path / "prog"
    progs.mkdir()
    (progs / "hold.py").write_text(textwrap.dedent("""
        import numpy as np
        class RecoveryCapability:
            def reset(self, instruction, history):
                self.n = 0
            def step(self, observation, remaining_budget):
                self.n += 1
                a = [float(v) for v in np.asarray(observation["last_action"], dtype=float)]
                if self.n > 2:
                    return {"actions": None, "status": "completed", "evidence": "done"}
                return {"actions": [a] * 50, "status": "continue", "evidence": "hold"}
    """))
    (progs / "jump.py").write_text(textwrap.dedent("""
        class RecoveryCapability:
            def reset(self, instruction, history): pass
            def step(self, observation, remaining_budget):
                return {"actions": [[0.5] + [0.0] * 5 + [1.0] + [0.0] * 6 + [1.0]], "status": "continue", "evidence": "jump"}
    """))

    def host(part, msgs, **env):
        e = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "M6_CLOTH_PARTITION": part, "M6_CLOTH_EPISODE": "fake", "M6_CLOTH_RECORDS": str(tmp_path / "rec"),
             "M6_CLOTH_EVIDENCE": str(tmp_path / "ev"), "M6_CLOTH_TRACES": str(tmp_path / "tr"), **env}
        p = subprocess.run([str(POLICY_PY), str(ROOT / "m6_cloth_host.py")], input="".join(json.dumps(m) + "\n" for m in msgs), capture_output=True, text=True, cwd=str(ROOT), env=e, timeout=600)
        return p, [json.loads(x) for x in p.stdout.splitlines()]

    p, r = host("independent_evaluation", [{"op": "bounds"}])
    assert p.returncode != 0 and r == []                                 # the independent evaluation is never served
    p, r = host("acquisition_practice", [{"op": "bounds"}], SOME_API_KEY="x")
    assert p.returncode != 0                                              # a credential in the environment stops the host
    p, r = host("acquisition_practice", [{"op": "collect"}, {"op": "score", "program": str(progs / "hold.py"), "label": "hold"}, {"op": "score", "program": str(progs / "jump.py"), "label": "jump"},
                                         {"op": "score", "program": str(progs / "hold.py"), "label": "hold"}])
    assert r[0]["items"] == ["acq01", "acq02", "acq03", "acq04"]
    hold = r[1]["result"]["outcomes"]["items"]["acq01"]
    assert hold["ended"] == "completed" and hold["steps_executed"] == 100 and hold["declaration_vs_official"] == "disagree"
    jump = r[2]["result"]["outcomes"]["items"]["acq01"]
    assert jump["outcome"] == "rejected_action" and jump["steps_executed"] == 0 and jump["rejected"][0].startswith("step_limit")
    assert "never overwritten" in r[3]["host_error"]
    idx = [json.loads(x) for x in (tmp_path / "rec/index.jsonl").read_text().splitlines()]
    assert [x["label"] for x in idx] == ["hold", "jump"] and idx[0]["prev"] == "0" * 64
    rec = json.loads((tmp_path / "rec/hold.json").read_text())
    assert rec["episode_backend"] == "fake" and rec["contract_sha256"] and "m6_cloth_safety.py" in rec["scoring_files_sha256"]
    p, r = host("acquisition_practice", [{"op": "score", "program": str(progs / "hold.py"), "label": "stopped"}], M6_FAKE_STOP_AT="30")
    s = r[0]["result"]
    assert s["eligible"] is False and s["outcomes"]["items"]["acq01"]["outcome"] == "safety_stop" and s["outcomes"]["items"]["acq01"]["terminal_fold_quality"] is None
    # what a capability or the analysis sandbox can read holds no garment, state index, partition, seed or path
    words = [g for n in CL.SERVED for g in CL.protocol()["partitions"][n]["garments"]] + ["acquisition_practice", "garment", "seed", "particle", "attached"]
    for f in (tmp_path / "ev").rglob("*"):
        if f.is_file():
            b = f.read_bytes()
            assert not any(w.encode() in b for w in words), f
    t = json.loads((tmp_path / "tr/hold/acq01.json").read_text())
    assert set(t["runtime_fields"]) == {"observations", "decisions", "chunks", "keyframes"} and "attach" in t["privileged_diagnostic"]
    assert (tmp_path / "tr/hold/acq01.frames.npz").exists() and not (tmp_path / "ev/tr").exists()


# ------------------------------------------------------------------ official scorer and retention
@needs_m6
def test_retention_rule_keeps_every_state_a_success_reads(tmp_path):
    """Synthetic scores through upstream's own success search: the read set contains the whole 3-s witness window, and
    a search that may read only the retained states finds the same result; dropping one retained state fails loudly."""
    o = _run(M6_PY, """
        import json
        from clothdojo.evaluation.fold_success import earliest_fold_success
        from clothdojo.evaluation.fold_quality import FoldQualityMetric
        thr = FoldQualityMetric.load().success_threshold
        def q(step):
            return thr + 0.5 if 620 <= step <= 1300 else thr - 0.5
        grid = {s: q(s) for s in range(0, 2001, 50)}
        read = set()
        def score_at(s):
            read.add(s); return q(s)
        full = earliest_fold_success(2001, 50.0, score_at, known_scores=grid)
        kept = set(read) | set(grid)
        def only_kept(s):
            if s not in kept: raise KeyError(s)
            return q(s)
        again = earliest_fold_success(2001, 50.0, only_kept, known_scores=grid)
        drop = sorted(read)[len(read) // 2]
        def missing_one(s):
            if s == drop or s not in kept: raise KeyError(s)
            return q(s)
        try:
            earliest_fold_success(2001, 50.0, missing_one, known_scores=grid); fails = False
        except KeyError:
            fails = True
        print(json.dumps({"full": [full.success, full.success_at_end, full.witness_start_step, full.witness_end_step], "again": [again.success, again.success_at_end, again.witness_start_step, again.witness_end_step],
                          "window_read": all(s in kept for s in range(full.witness_start_step, full.witness_end_step + 1)), "read": len(read), "drop_fails": fails}))
    """, tmp_path, env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "HOME": str(tmp_path)})
    assert o["full"][0] is True and o["full"] == o["again"] and o["window_read"] and o["drop_fails"]


@needs_m6
def test_retained_states_reproduce_the_official_result(tmp_path):
    f = G.M6 / "out/m6r2/r2_run2/retained_m6r1_hold_a.npz"
    traj = G.M6 / "out/m6r1_run1/traj_g1s0_hold_a"
    if not f.exists() or not traj.exists():
        pytest.skip("the M6-R2 retention outputs are not on this machine")
    o = _run(M6_PY, f"""
        import json, numpy as np
        import scale001_eval_recorder_m6r2 as E
        z = np.load({str(f)!r})
        meta = json.load(open({str(f).replace('.npz', '.json')!r}))
        res, curve, _ = E._fold_score({{"particle_q": E._Kept(z["particle_q_index"], z["particle_q"]), "particle_qd": E._Kept(z["particle_qd_index"], z["particle_qd"])}}, {str(traj)!r}, "rand_00A7LZGTAJ")
        try:
            E._Kept(z["particle_q_index"][1:], z["particle_q"][1:])[int(z["particle_q_index"][0])]; raised = False
        except KeyError:
            raised = True
        print(json.dumps({{"equal": res == meta["official_result"], "raised": raised, "n": int(len(z["particle_q_index"]))}}))
    """, tmp_path, env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "HOME": str(tmp_path)}, timeout=900)
    assert o["equal"] and o["raised"] and o["n"] == 41


# ------------------------------------------------------------------ driver: authorization, storage, single simulator
def test_driver_refuses_without_authorization_and_under_pytest(tmp_path, monkeypatch):
    assert not R2.AUTH.exists(), "an M6-R2 authorization record is live; archive it before running tests"
    with pytest.raises(R2.Refused, match="no authorization"):
        R2.authorization()
    with pytest.raises(R2.Refused, match="test may not start"):
        R2.start("kin", {})
    with pytest.raises(R2.Refused, match="test may not start"):
        R2.open_server({})
    a = tmp_path / "a.json"
    for bad in ({"stage": "SCALE001-M6-R1", "run": "x", "api_usd": 0, "model_calls": 0, "gpu_h": 1.0, "m6_gb_at_stage_start": 1.9},
                {"stage": R2.STAGE, "run": "x", "api_usd": 0, "model_calls": 1, "gpu_h": 1.0, "m6_gb_at_stage_start": 1.9},
                {"stage": R2.STAGE, "run": "x", "api_usd": 0, "model_calls": 0, "gpu_h": 2.0, "m6_gb_at_stage_start": 1.9},
                {"stage": R2.STAGE, "run": "../x", "api_usd": 0, "model_calls": 0, "gpu_h": 1.0, "m6_gb_at_stage_start": 1.9}):
        a.write_text(json.dumps(bad))
        with pytest.raises(R2.Refused, match="not a valid"):
            R2.authorization(a)
    p = subprocess.run([sys.executable, str(ROOT / "scale001_eval_recorder_m6r2.py"), "t_run", "serve", "/dev/null", "{}"], capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert p.returncode != 0 and "refused" in (p.stderr + p.stdout)


def test_driver_storage_gpu_and_simulator_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(R2, "LEDGER", tmp_path / "ledger.jsonl")
    a = {"stage": R2.STAGE, "run": "t_run", "api_usd": 0, "model_calls": 0, "gpu_h": 0.01, "m6_gb_at_stage_start": 1.9}
    ok = {"problems": [], "m6_gb": 2.0, "existing_gb": 41.9, "free_gb": 39.0, "project_gb": 43.9}
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: dict(ok, problems=[]))
    monkeypatch.setattr(R2.G, "busy", lambda own_registration=False: None)
    assert R2._check(a, "play", 30)[0] == []
    with pytest.raises(R2.Refused, match="GPU ceiling"):
        R2._check(a, "play", 60)                                          # 0.01 h = 36 s
    assert R2._check(a, "score", 10_000)[0] == []                         # the scorer runs without the GPU and is not charged
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: dict(ok, m6_gb=3.35, problems=[]))
    with pytest.raises(R2.Refused, match="stage growth"):
        R2._check(a, "play", 10)                                          # 3.35 + 0.7 > 1.9 + 1.5
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: dict(ok, problems=["physical margin: x"]))
    with pytest.raises(R2.Refused, match="physical margin"):
        R2._check(a, "play", 10)
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: dict(ok, problems=[]))
    monkeypatch.setattr(R2.G, "busy", lambda own_registration=False: "another simulator is active (insertion)")
    with pytest.raises(R2.Refused, match="another simulator"):
        R2._check(a, "kin", 10)
    with pytest.raises(R2.Refused, match="unknown operation"):
        R2._check(a, "fold_now", 10)


def test_driver_accounts_and_cleans_up_with_a_stand_in(tmp_path, monkeypatch):
    """The whole start path with a stand-in process instead of the simulator: claim, bind, ledger, settle, release."""
    monkeypatch.setattr(R2, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(R2, "OUT", tmp_path)
    monkeypatch.setattr(R2.G, "REG", tmp_path / "_current.json")
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: {"problems": [], "m6_gb": 2.0})
    monkeypatch.setattr(R2.G, "busy", lambda own_registration=False: None)
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"stage": R2.STAGE, "run": "t_run", "api_usd": 0, "model_calls": 0, "gpu_h": 0.5, "m6_gb_at_stage_start": 1.9}))

    def stand_in(argv, env, log):
        assert "PXR_WORK_THREAD_LIMIT" in env and not any(w in k.upper() for k in env for w in ("API_KEY", "TOKEN", "SECRET", "ANTHROPIC"))
        out = argv[-2]
        return subprocess.Popen([sys.executable, "-c", f"import json; open({out!r}, 'w').write(json.dumps({{'ok': True}}))"], stdout=log, stderr=subprocess.STDOUT)
    rec = R2.start("kin", {}, limit_s=30, spawn=stand_in, auth=auth)
    assert rec["returncode"] == 0 and rec["cleanup"]["registration_released"] and rec["result"] == {"ok": True}
    rows = R2.ledger()
    assert [r["event"] for r in rows] == ["reserve", "settle"] and rows[1]["gpu_s"] < 30
    assert G.registration() is None or not (tmp_path / "_current.json").exists()


def test_no_live_authorization_and_frozen_files_untouched():
    assert not R2.AUTH.exists() and not (ROOT / "docs/scale001/m6r1/m6r1_authorization.json").exists()
    p = subprocess.run([sys.executable, "m7_h0_manifest.py", "verify"], capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


def test_harness_hooks_render_with_the_unchanged_a1_harness(tmp_path):
    """The task-specific parts plug into the frozen A1 harness: no model is called (model_step is a stand-in)."""
    import scale001_m4a1_coder as A1

    class Host(A1.FakeHost):
        def __call__(self, op, **kw):
            if op == "bounds":
                self.calls.append({"op": op})
                return {"bounds": dict(CL.BOUNDS)}
            return super().__call__(op, **kw)
    H = CL.harness()
    s = H["ClothAutoScore"](tmp_path / "s", model_step=lambda *a: None, host=Host(), items=CL.items("acquisition_practice"), cases=[])
    t = s.system()
    assert t.startswith("You are writing an execution capability, fold_shirt") and "as listed in /evidence/index.json" in t
    assert "scale001_m3_kin" not in H["ALLOWED"]
    with pytest.raises(CL.ProtocolError):
        H["ToolHost"]("independent_evaluation", tmp_path / "r", tmp_path / "e", tmp_path / "t")
