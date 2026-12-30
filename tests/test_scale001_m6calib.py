"""SCALE001-M6-A0 amendment 4: the exposed camera calibration, CPU only, against the archived smoke-test evidence
(docs/scale001/m6smoke/camera_config.json and docs/scale001/m6a0/camera_calibration_check.json). No simulator start,
no model request, no credential."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m6_a0 as A0  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
CHECK = ROOT / "docs/scale001/m6a0/camera_calibration_check.json"
needs_policy = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
needs_evidence = pytest.mark.skipif(not (ROOT.parent / "external/scale001_m6/out/m6smoke/smoke_run1/host/evidence/acq01/trigger_obs.npz").exists(), reason="smoke evidence not present")


def _cal():
    return A0.robot_description()["camera_calibration"]


def test_intrinsics_are_the_renderers_measured_ones_not_the_usd_ones():
    cal, ev = _cal(), json.loads(A0.CAMERA_EVIDENCE.read_text())
    assert cal["image"] == {**cal["image"], "width": ev["width"], "height": ev["height"]} and (cal["image"]["width"], cal["image"]["height"]) == (640, 480)
    assert cal["distortion"]["model"] == "none" and cal["near_clip_m"] == pytest.approx(0.01, abs=1e-6)
    assert set(cal["cameras"]) == {"cam_high", "cam_left_wrist", "cam_right_wrist"}
    for name, c in cal["cameras"].items():
        m, usd = ev["cameras"][name]["measured_from_rays"], ev["cameras"][name]["usd"]
        assert c["fx"] == c["fy"] == 480 * usd["focal_length"] / usd["horizontal_aperture"]                  # the legacy 4:3 path: vertical FOV from the horizontal aperture
        assert abs(c["fx"] - m["fx"]) < 1e-4 and abs(c["fy"] - m["fy"]) < 1e-4 and (c["cx"], c["cy"]) == (320.0, 240.0)
        assert abs(m["cx"] - 320) < 1e-4 and abs(m["cy"] - 240) < 1e-4 and m["max_residual"] < 1e-6         # an exact pinhole: no distortion to model
        assert abs(c["fx"] / usd["pinhole_from_usd"]["fx"] - 0.75) < 1e-6                                     # the USD-derived focal length is NOT the renderer's
        assert "focal_length" not in c and "horizontal_aperture" not in c                                    # the inconsistent USD values are not exposed
    assert cal["cameras"]["cam_high"]["fx"] == pytest.approx(336.4643, abs=1e-4) and cal["cameras"]["cam_left_wrist"]["fx"] == pytest.approx(397.0413, abs=1e-4)


NUMERIC = """
import json, sys
import numpy as np
sys.path.insert(0, ROOT)
import m6_a0 as A0, m6_camera_ref as CR, m6_robot_kinematics_ref as KR
d = A0.robot_description()
cal, kin = d["camera_calibration"], d["kinematics"]
ev = json.loads(A0.CAMERA_EVIDENCE.read_text())["cameras"]
chk = json.loads((A0.ROOT / "docs/scale001/m6a0/camera_calibration_check.json").read_text())
cams = CR.Cameras(cal, KR.Robot(kin))
out = {"pose": {}, "roundtrip": {}, "axes": {}, "behind_visible": {}}
for name in cal["cameras"]:
    W = cams.world_from_camera(name, chk["state_at_the_camera_query"])
    out["pose"][name] = float(np.abs(W - np.asarray(ev[name]["world_from_camera_used_by_renderer"])).max())
row = np.zeros(14); row[[6, 13]] = 1.0
rng = np.random.default_rng(0)
for name in cal["cameras"]:
    uv = np.column_stack([rng.uniform(0, 640, 50), rng.uniform(0, 480, 50)])
    o, dirs = cams.ray(name, uv, row)
    back, depth, vis = cams.project(name, o + dirs * rng.uniform(0.05, 2.0, (50, 1)), row)
    out["roundtrip"][name] = [float(np.abs(back - uv).max()), bool(vis.all()), bool((depth > 0).all())]
    W = cams.world_from_camera(name, row)
    c, u, r = W[:3, 3] - W[:3, 2], W[:3, 3] - W[:3, 2] + 0.1 * W[:3, 1], W[:3, 3] - W[:3, 2] + 0.1 * W[:3, 0]
    q, _, _ = cams.project(name, [c, u, r], row)
    out["axes"][name] = [bool(np.allclose(q[0], [320, 240])), bool(q[1, 1] < 240), bool(q[2, 0] > 320)]
    out["behind_visible"][name] = bool(cams.project(name, [W[:3, 3] + W[:3, 2]], row)[2].any())
K = cams.K("cam_high")
out["K"] = [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])]
try:
    CR.Cameras(cal).world_from_camera("cam_left_wrist")
    out["wrist_without_robot"] = "accepted"
except ValueError as e:
    out["wrist_without_robot"] = str(e)
open(OUT, "w").write(json.dumps(out))
"""


@needs_policy
def test_extrinsics_fk_integration_projection_and_conventions(tmp_path):
    code = NUMERIC.replace("sys.path.insert(0, ROOT)", f"sys.path.insert(0, {str(ROOT)!r}); OUT = {str(tmp_path / 'out.json')!r}")
    subprocess.run([str(POLICY_PY), "-c", code], capture_output=True, text=True, timeout=300, cwd=str(ROOT), check=True)        # library imports send stdout to stderr: the result goes to a file
    out = json.loads((tmp_path / "out.json").read_text())
    assert all(v < 1e-6 for v in out["pose"].values()), out["pose"]                                     # FK at the agent-visible measured state + parent_from_camera = the renderer's pose
    assert all(r[0] < 1e-6 and r[1] and r[2] for r in out["roundtrip"].values()), out["roundtrip"]        # project(ray(uv)) = uv
    assert all(all(a) for a in out["axes"].values()) and not any(out["behind_visible"].values())        # looks along -z; +y up in the image, +x right; behind is not visible
    f = _cal()["cameras"]["cam_high"]["fx"]
    assert out["K"] == [f, f, 320.0, 240.0] and "rides body" in out["wrist_without_robot"]


def test_extrinsics_are_the_authored_camera_to_parent_transforms():
    cal, kin = _cal(), A0.robot_description()["kinematics"]
    ev, chk = json.loads(A0.CAMERA_EVIDENCE.read_text())["cameras"], json.loads(CHECK.read_text())
    assert chk["evidence"]["camera_config_sha256"] == A0._sha(A0.CAMERA_EVIDENCE)
    for name, c in cal["cameras"].items():
        assert c["parent_from_camera"] == ev[name]["usd"]["parent_from_camera"] and chk["cameras"][name]["pose_max_abs_difference_to_the_renderer"] < 1e-6
        if c["parent_body"] is None:
            assert c["parent_body_index"] is None and name == "cam_high"
        else:
            assert kin["bodies"][c["parent_body_index"]] == c["parent_body"] == ev[name]["usd"]["parent_body"]


def test_fingertips_project_onto_the_fingers_in_the_archived_wrist_images():
    chk = json.loads(CHECK.read_text())
    for name in ("cam_left_wrist", "cam_right_wrist"):
        c = chk["cameras"][name]
        assert all(c["visible"]) and all(b < 60 for b in c["finger_brightness"]) and c["tool_point_brightness"] > 120, (name, c)
        (ua, va), (ub, vb) = c["fingertips_uv"]
        assert abs(va - vb) < 1 and abs((ua + ub) / 2 - c["tool_point_uv"][0]) < 1                         # the tool point lies between the fingertips


@needs_policy
@needs_evidence
def test_the_archived_check_reproduces_from_the_smoke_evidence(tmp_path):
    code = (f"import json, sys; sys.path.insert(0, {str(ROOT / 'docs/scale001/m6a0')!r}); sys.path.insert(0, {str(ROOT)!r}); import camera_calibration_check as C; "
            f"open({str(tmp_path / 'chk.json')!r}, 'w').write(json.dumps(C.check(), indent=1) + chr(10))")
    subprocess.run([str(POLICY_PY), "-c", code], capture_output=True, text=True, timeout=300, cwd=str(ROOT), check=True)
    assert json.loads((tmp_path / "chk.json").read_text()) == json.loads(CHECK.read_text())


def test_calibration_is_nonprivileged_and_the_helper_is_copyable():
    cal = _cal()
    assert set(cal) == {"schema", "source", "image", "camera_frame", "world_frame", "projection", "distortion", "near_clip_m", "cameras", "reference_code"}
    for c in cal["cameras"].values():
        assert set(c) == {"fx", "fy", "cx", "cy", "parent_body", "parent_body_index", "parent_from_camera"}
    text = json.dumps(cal).lower()
    for word in ("garment", "shirt", "cloth", "particle", "fold", "goal", "item", "partition", "score", "success"):
        assert word not in text, word
    src = A0.CAMERA_REF.read_text()
    assert "import numpy as np" in src and not any(x in src for x in ("open(", "subprocess", "socket", "os.", "sys."))
    import scale001_m3_coder as M3
    hold = A0.HOLD_REFERENCE
    assert M3.static_check(src + "\n" + A0.KINEMATICS_REF.read_text() + "\n" + hold) == []                # pasted into a capability with the kinematics, it passes the static check
    assert math.isclose(cal["near_clip_m"], 0.01, abs_tol=1e-6) and "/evidence/camera_model.py" == cal["reference_code"]
