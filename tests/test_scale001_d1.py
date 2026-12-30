"""SCALE001-M3-P1-D1: frozen declaration (seed disjointness, rank-order assignment, partitions), event rules, stale-
interval tagging, the pruned-collection visibility fallback, the prune guard, the launcher budget guards and the
information boundary of the collected D1 views. numpy code runs in the policy environment as a subprocess."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
D1 = Path("/home/user/workspace/robot_policy/external/scale001/out/p1d1")
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
needs_d1_data = pytest.mark.skipif(not (D1 / "views").exists(), reason="D1 data not present")

import scale001_d1_collect as COL  # noqa: E402
import scale001_d1_declare as DEC  # noqa: E402

FROZEN = json.loads((ROOT / "docs/scale001/p1d1/frozen_d1.json").read_text())
PLAN = json.loads((ROOT / "docs/scale001/p1d1/plan_main_controlled.json").read_text())


def _ints(v):
    if isinstance(v, str):
        a, b = map(int, v.split("-"))
        return set(range(a, b + 1))
    return set(v)


def py(code):
    r = subprocess.run([str(POLICY_PY), "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_declared_seeds_are_outside_every_protected_pool_and_assigned_in_rank_order():
    prot = set().union(*(_ints(v) for k, v in FROZEN["seeds"]["protected_pools_never_used"].items() if k != "d1_pilots"))
    seeds = [e["seed"] for e in PLAN["episodes"]]
    assert len(seeds) == len(set(seeds)) == 25
    assert not set(seeds) & prot and all(9500 <= s <= 9549 for s in seeds)
    assert not set(seeds) & _ints(FROZEN["seeds"]["protected_pools_never_used"]["d1_pilots"])
    # hanging_mug scenes: rank order over 9500-9549, consumed scenario by scenario; never chosen by provider results
    hm = [e["seed"] for e in PLAN["episodes"] if e["task"] == "hanging_mug"]
    assert hm == DEC.rank("hanging_mug", range(9500, 9550))[:len(hm)]
    # partition rule: per scenario kind the first ceil(n/2) scenes in rank order are acquisition
    for sc, _, n, _ in DEC.KINDS:
        parts = [e["partition"] for e in PLAN["episodes"] if e["scenario"] == sc]
        assert len(parts) == n and parts == ["d1_acquisition"] * math.ceil(n / 2) + ["d1_diagnostic"] * (n - math.ceil(n / 2))


def test_launcher_refuses_runs_beyond_the_gpu_and_disk_budgets(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"max_keyframes": 60, "episodes": [{}] * 5}))
    monkeypatch.setattr(COL, "OUT", tmp_path)
    monkeypatch.setattr(COL, "footprint_gb", lambda: 39.0)
    monkeypatch.setattr(COL, "used_s", lambda: 0.0)
    with pytest.raises(SystemExit, match="disk"):          # 39.0 + 2*0.65*60*5/1000 = 39.39 <= 39.9 passes; one more GB does not
        monkeypatch.setattr(COL, "footprint_gb", lambda: 39.6)
        COL.run("x1", str(plan), 60)
    monkeypatch.setattr(COL, "footprint_gb", lambda: 30.0)
    monkeypatch.setattr(COL, "used_s", lambda: 3 * 3600 - 30)
    with pytest.raises(SystemExit, match="GPU cap"):
        COL.run("x2", str(plan), 60)
    assert not (tmp_path / "x1").exists() and not (tmp_path / "x2").exists()


@needs_policy_env
def test_event_rules_on_a_synthetic_episode():
    out = py(r'''
import json, numpy as np, scale001_d1_events as EV
def row(s, gl, c, tl, up=True):
    return {"step": s, "g": np.array([gl, 1.0]), "tcp": {"left": np.array(tl, float), "right": np.array([0.3, -0.2, 0.95])}, "present": True, "c": np.array(c, float), "upright": up}
R = []
R.append(row(0, 1.0, [0, 0, 0.78], [0, 0, 0.95]))
R.append(row(10, 0.28, [0, 0, 0.78], [0, 0, 0.80]))      # close at the mug
R.append(row(20, 0.28, [0, 0, 0.85], [0, 0, 0.87]))      # lifted
R.append(row(30, 0.28, [0.05, 0, 0.85], [0.05, 0, 0.87]))  # transport
R.append(row(40, 0.28, [0.10, 0, 0.85], [0.10, 0, 0.87]))
R.append(row(50, 1.0, [0.10, 0, 0.78], [0.10, 0, 0.87], up=False))  # released on the table, tipped
R.append(row(60, 1.0, [0.10, 0, 0.78], [0.10, 0.2, 0.95], up=False))  # gripper away
R.append(row(70, 0.18, [0.10, 0, 0.78], [0.10, 0.2, 0.95], up=False))  # empty closure after the release, still closed at the end
vis = {0: "visible", 10: "partial", 20: "visible", 50: "visible", 60: "visible", 70: "visible"}
ev, ph = EV.events(R, vis)
print(json.dumps({"types": [e["type"] for e in ev], "phase": ph}))
''')
    t = out["types"]
    for k in ("grasp_success", "transport", "release_table", "tip", "gripper_away", "grasp_empty", "reappear"):
        assert k in t, (k, t)
    assert "grasp_contact" not in t and "release_elevated" not in t
    assert out["phase"]["20"] == "attached" and out["phase"]["60"] == "post_release" and out["phase"]["0"] == "before_first_grasp"


@needs_policy_env
def test_stale_intervals_and_mechanism_tags():
    out = py(r'''
import json, scale001_d1_trace as TR
def r(step, err, note, pos, centre, att=None, d_true=0.3):
    return {"step": step, "provider": {"status": "localized", "position": pos, "uncertainty_m": 0.01, "note": note, "state": {"attach": att}},
            "truth": {"err": err, "centre": centre, "d_true_tcp": {"left": d_true, "right": d_true}, "d_est_tcp": {"left": 0.3, "right": 0.3}}}
rows = [r(0, 0.01, "observed", [0, 0, 0.8], [0, 0, 0.8]),
        r(10, 0.20, "observed (local)", [0.2, 0, 0.8], [0, 0, 0.8]),                        # fit elsewhere, mug static, grippers far
        r(20, 0.25, "propagated hypothesis (last observed position)", [0.2, 0, 0.8], [0, 0.05, 0.8]),  # mug moved, estimate did not
        r(30, 0.01, "observed", [0, 0.05, 0.8], [0, 0.05, 0.8]),
        r(40, 0.30, "propagated hypothesis (last observed position)", [0.3, 0, 0.8], [0, 0.05, 0.8])]
iv = TR.intervals({"rows": rows}, {40: {"rack_pose": [0.3, 0.0, 0.8, 1, 0, 0, 0]}})
print(json.dumps(iv))
''')
    assert [(i["start"], i["end"], i["keyframes"]) for i in out] == [(10, 20, 2), (40, 40, 1)]
    assert {"observed_fit_on_other_object", "not_following_moving_mug", "propagates_last_position"} <= set(out[0]["tags"])
    assert out[0]["ends"] == "localized" and out[1]["ends"] == "episode end" and "estimate_at_rack" in out[1]["tags"]


@needs_policy_env
def test_prune_refuses_when_a_raw_keyframe_has_no_staged_copy(tmp_path):
    out = py(rf'''
import json, numpy as np, scale001_d1_stage as ST
from pathlib import Path
t = Path("{tmp_path}")
coll = t / "c1"; raw = coll / "sensor" / "sensor_hanging_mug_seed9508_ep00"; raw.mkdir(parents=True)
for s in (0, 10): np.savez(raw / f"s{{s:04d}}.npz", step=s)
ST.RN.VIEWS = t / "views"; v = ST.RN.VIEWS / "d1_acquisition" / "c1" / "hanging_mug_seed9508_ep00"; v.mkdir(parents=True)
np.savez(v / "s0000.npz", step=0)
res = {{}}
try:
    ST.prune(coll); res["refused"] = False
except SystemExit as e:
    res["refused"] = "not pruned" in str(e)
res["raw_kept"] = raw.exists()
np.savez(v / "s0010.npz", step=10); ST.prune(coll)
res["pruned_after_complete"] = not raw.exists() and (coll / "sensor_pruned.json").exists()
print(json.dumps(res))
''')
    assert out == {"refused": True, "raw_kept": True, "pruned_after_complete": True}


@needs_policy_env
@needs_d1_data
def test_pruned_d1_collections_still_get_visibility_from_staged_views():
    out = py(r'''
import json, collections, scale001_d1_events as EV, scale001_p1_scorer as SC
D = "/home/user/workspace/robot_policy/external/scale001/out/p1d1"
raw = EV.visibility_of(D + "/main_2", "hanging_mug_seed9533_ep04")                    # SC.truth needs the pruned raw files
fixed = EV.visibility_of(D + "/main_2", "hanging_mug_seed9533_ep04", D + "/views/d1_diagnostic/main_2")
print(json.dumps({"raw": len(raw), "fixed": dict(collections.Counter(fixed.values()))}))
''')
    assert out["raw"] == 0 and sum(out["fixed"].values()) == 60 and out["fixed"].get("visible", 0) > 0


@needs_policy_env
@needs_d1_data
def test_d1_information_boundary(tmp_path):
    out = py(rf'''
import json, scale001_d1_report as REP
r = REP.boundary("{tmp_path}/b.json")
print(json.dumps({{k: r[k] for k in ("pass", "view_violations", "d1_seeds_in_protected_pools", "eval_runs_with_privileged_violations", "view_files_audited")}}))
''')
    assert out["pass"] and not out["view_violations"] and not out["d1_seeds_in_protected_pools"] and not out["eval_runs_with_privileged_violations"]
    assert out["view_files_audited"] > 1000
