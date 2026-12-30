"""PER002-A estimator primitives on synthetic geometry, and the separation of estimator inputs from scoring truth.
numpy and scipy live in the simulator's interpreter, not the project's, so the numeric part runs there in a subprocess."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VP = ROOT.parent / "external/vabar_study/VABAR/.venv/bin/python"
CODE = r"""
import json, numpy as np, per002_estimate as E
rng, out = np.random.default_rng(1), {}
# a hexagonal inner profile (inscribed radius 14 mm) seen over 200 degrees, centre known
ang = np.radians(np.linspace(-100, 100, 400)); k = np.round(ang / (np.pi / 3)) * (np.pi / 3)
rad = 0.014 / np.cos(ang - k); c = np.array([0.003, -0.002])
xy = c + np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
fit = E.ransac_circle(xy, 0.0006, rng)
ins = E.inscribed_circle(xy, fit[0], fit[1], 0.0006)
out["ordinary"] = [float(np.linalg.norm(fit[0] - c)) * 1e3, (fit[1] - 0.014) * 1e3]
out["inscribed"] = [float(np.linalg.norm(ins[0] - c)) * 1e3, (ins[1] - 0.014) * 1e3]
# the camera-facing half of a cylinder of radius 2.5 mm
a0, d, r, cam = np.array([0.8, 0.0, 1.1]), np.array([1.0, 0.0, 0.0]), 0.0025, np.array([0.5, 0.2, 1.3])
t, th = rng.uniform(0, 0.06, 1500), rng.uniform(-1.2, 1.2, 1500)
to_cam = cam - a0; to_cam -= (to_cam @ d) * d; to_cam /= np.linalg.norm(to_cam); side = np.cross(d, to_cam)
Q = a0 + np.outer(t, d) + r * (np.outer(np.cos(th), to_cam) + np.outer(np.sin(th), side))
c0 = Q.mean(0); d0 = np.linalg.svd(Q - c0, full_matrices=False)[2][0]
a, dd, rr, rms = E.cylinder_fit(Q, c0, d0, cam)
rel = a0 + 0.03 * d - a
out["cylinder"] = [float(np.linalg.norm(rel - (rel @ dd) * dd)) * 1e3, float(np.degrees(np.arccos(abs(dd @ d)))), (rr - r) * 1e3]
a, dd, rr, rms = E.cylinder_fit(Q, c0, d0, cam, radius=r)
out["cylinder_declared"] = rr
# a plane with 30% outliers
P = np.c_[rng.uniform(-1, 1, (600, 2)), np.zeros(600)]; P[:180, 2] = rng.uniform(0.01, 0.1, 180)
pc, n, m = E.ransac_plane(P, 0.0005, rng)
out["plane"] = [abs(float(n[2])), int(m.sum())]
print("RESULT" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def o():
    if not VP.exists():
        pytest.skip("simulator interpreter not installed")
    r = subprocess.run([str(VP), "-c", CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-2000:]
    return json.loads(lines[0][6:])


def test_the_inscribed_circle_removes_the_bias_of_an_ordinary_fit_on_a_non_round_profile(o):
    assert o["ordinary"][1] > 0.3                                    # an ordinary circle through a hexagon is too large
    assert o["inscribed"][0] < 0.3 and abs(o["inscribed"][1]) < 0.3      # the lower-envelope fit keeps a small bias (about 0.15 mm here)
    assert o["inscribed"][0] < o["ordinary"][0] or o["ordinary"][0] < 0.3


def test_the_cylinder_fit_recovers_axis_and_radius_from_the_visible_half(o):
    assert o["cylinder"][0] < 0.1 and o["cylinder"][1] < 0.2 and abs(o["cylinder"][2]) < 0.1 and o["cylinder_declared"] == 0.0025


def test_the_plane_fit_ignores_outliers(o):
    assert o["plane"][0] > 0.9999 and o["plane"][1] == 420


def test_the_estimator_never_reads_the_truth_file():
    src = (ROOT / "per002_estimate.py").read_text()
    code = src.split('"""', 2)[2]                                   # everything after the module docstring
    assert "truth" not in code and "per002_score" not in code and "query(" not in code and "robosimstudio" not in code
    assert "truth.json" in (ROOT / "per002_score.py").read_text()


# ---- PER002 independent evaluation: configuration and the separation of estimation from scoring
EVAL_CODE = r"""
import json, per002_eval_render as R, per002_render as D, per002_eval_score as SC
A, B = R.STRATA["A"], R.STRATA["B"]
dev = {json.dumps(p, default=float) for _, p in D.SETS["development"]["scenes"] if p}
out = {"a": len(A["scenes"]), "b": len(B["scenes"]), "names": len({n for s in R.EVALUATION_STRATA for n, _ in R.STRATA[s]["scenes"]}),
       "dev_pose_reused": any(json.dumps(p, default=float) in dev for s in R.EVALUATION_STRATA for _, ps in R.STRATA[s]["scenes"] for p in ps.values()),
       "dev_camera_reused": bool(set(R.FIXED) & set(D.EXTRA_CAMERAS)) or any(tuple(v["eye"]) in {tuple(c["eye"]) for c in D.EXTRA_CAMERAS.values()} for v in R.FIXED.values()),
       "fixed": sorted(R.FIXED), "eval": list(R.EVALUATION_STRATA),
       "classes": [SC.camera_class(c) for c in ("overhead", "eye_in_hand_left", "eye_in_hand_left_P1", "ring_d30_el70", "hook_d80_el10")],
       "within": SC.within([0.5, 3.0, 9.0, None], 6)}
print("RESULT" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def ev():
    if not VP.exists():
        pytest.skip("simulator interpreter not installed")
    r = subprocess.run([str(VP), "-c", EVAL_CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-2000:]
    return json.loads(lines[0][6:])


def test_the_evaluation_declares_24_and_8_new_scenes_and_new_viewpoints(ev):
    assert (ev["a"], ev["b"], ev["names"]) == (24, 8, 32) and ev["eval"] == ["A", "B"]
    assert not ev["dev_pose_reused"] and not ev["dev_camera_reused"] and len(ev["fixed"]) == 6


def test_unavailable_estimates_count_against_the_share_within_tolerance(ev):
    assert ev["within"] == {"of": 6, "available": 3, "within_2mm": 1, "within_4mm": 2, "share_within_2mm": 0.167, "share_within_4mm": 0.333}
    assert ev["classes"] == ["task fixed", "wrist, home posture", "wrist, near-hook posture", "declared fixed, 0.3 m", "declared fixed, 0.8 m"]


def test_the_evaluation_driver_never_reads_the_truth_and_only_declared_variants_get_dimensions():
    code = (ROOT / "per002_eval_estimate.py").read_text().split('"""', 2)[2]
    assert "truth" not in code and "per002_eval_score" not in code and "per002_score" not in code and "robosimstudio" not in code
    assert code.count("DECLARED_THICKNESS_M[") == 1 and code.count("known_thickness=") == 1 and code.count("known_radius=") == 1
    assert "truth.json" in (ROOT / "per002_eval_score.py").read_text()
