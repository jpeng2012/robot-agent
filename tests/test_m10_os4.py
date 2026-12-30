"""OS4 localization feasibility (turn 136) and its continuation (turn 137): calibration scenes only, annotations and the seam
reference never an estimator input, OS3 untouched. The synthetic geometry test runs under the policy interpreter and skips
without it."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OS4 = ROOT / "docs/scale001/m10/ddce/object_state/os4"
OS3 = ROOT / "docs/scale001/m10/ddce/object_state/os3"
CAL = {"15001", "15002", "15019", "15005", "15006", "15009"}
PY = ROOT.parent / "external/scale001/policy-venv/bin/python"


def _code(p):
    """Source without the module docstring."""
    s = p.read_text()
    return s.split('"""', 2)[2] if s.startswith('"""') else s


def test_localizers_read_no_annotations_and_no_evaluation_partition():
    loc = _code(OS4 / "os4_localize.py")
    assert "annotations" not in loc and "import json" not in loc and "truth" not in loc
    for f in ("os4_localize.py", "os4_feasibility.py"):
        src = _code(OS4 / f)
        assert '"eval"' not in src and "renders/eval" not in src
    assert 'S.rows("cal")' in _code(OS4 / "os4_feasibility.py")


def test_feasibility_covers_the_six_calibration_scenes_only():
    ann = json.loads((OS4 / "annotations.json").read_text())
    assert set(ann["scenes"]) == CAL and "DIAGNOSTIC REFERENCE ONLY" in ann["_purpose"]
    out = json.loads((OS4 / "feasibility.json").read_text())
    assert set(out["scenes"]) == CAL
    for m, v in out["downstream"].items():
        assert v["all"]["n"] == 78 and set(v["per_scene"]) == CAL, m
    assert out["params"] == json.loads((OS3 / "params_os3.json").read_text())


def test_os3_frozen_files_unchanged_and_artifacts_small():
    for line in (OS3 / "frozen.sha256").read_text().splitlines():
        h, f = line.split()
        assert hashlib.sha256((OS3 / f).read_bytes()).hexdigest() == h, f
    assert sum(p.stat().st_size for p in OS4.iterdir() if p.is_file()) < 1_000_000


def test_continuation_estimator_code_reads_no_truth_or_references():
    for f in ("os4_hinge.py", "os4_localize.py"):
        src = _code(OS4 / f)
        assert "annotations" not in src and "truth" not in src and "seam(" not in src and "import json" not in src, f
    src = _code(OS4 / "os4_continuation.py")
    assert '"eval"' not in src and "renders/eval" not in src and "F.prepare()" in src


def test_continuation_results_consistent_with_turn_136_and_gates():
    c = json.loads((OS4 / "continuation.json").read_text())
    f = json.loads((OS4 / "feasibility.json").read_text())
    assert set(c["scenes"]) == CAL and c["params"] == json.loads((OS3 / "params_os3.json").read_text())
    for name, v in c["combined"].items():
        assert v["all"]["n"] == 78 and set(v["per_scene"]) == CAL and v["all"]["false_open"]["of_not_open"] == 60, name
    for mine, old in (("R_manualref_original", "annotation"), ("C1_os3_original", "os3_frozen"), ("C2_front_band_original", "structural_lsd")):
        a, b = c["combined"][mine]["all"], f["downstream"][old]["all"]
        assert (a["coverage"], a["raw"]["mae"], a["false_open"]["count"]) == (b["coverage"], b["mae_raw"], b["false_open"]), mine
    g = c["gates"]
    for k, r in c["gates_result"].items():
        cfg = c["combined"]["C5_front_layout_corrected" if k == "C5_in_sample" else "C5L_front_layout_corrected_loso"]
        errs = [abs(c["E1_free_edge"][s]["layout"]["seam"]) for s in sorted(c["E1_free_edge"], key=list(c["scenes"]).index)]
        assert r["free_edge_abs_err_px"] == errs
        assert r["pass"]["free_edge"] == all(e <= g["free_edge_px_max"] for e in errs)
        assert r["pass"]["false_open"] == (cfg["all"]["false_open"]["rate"] <= g["false_open_rate_max"])
        assert r["pass"]["bias_7310"] == (abs(cfg["model_7310"]["raw"]["bias"]) < g["bias_7310_abs_max"])


@pytest.mark.skipif(not PY.exists(), reason="policy interpreter missing")
def test_synthetic_offset_model_and_layout_rule():
    r = subprocess.run([str(PY), "-B", str(OS4 / "os4_selftest.py")], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout)
    assert d["offset_zero_is_frozen_build"] and all(d["scores_fast_equals_frozen"])
    corner, behind = d["axis_at_corner"], d["axis_behind_0.1w"]
    assert corner["original"] == corner["offset_true_alpha"]
    mean = lambda e: sum(e.values()) / len(e)  # noqa: E731
    assert min(behind["original"].values()) > 0 and mean(behind["original"]) - mean(corner["original"]) > 0.05   # axis behind: reads too open
    assert abs(mean(behind["offset_true_alpha"]) - mean(corner["original"])) <= 0.01      # offset model: the corner case's error back
    assert all(abs(behind["offset_true_alpha"][k] - corner["original"][k]) <= 0.03 for k in corner["original"])
    lay = d["layout"]
    assert abs(lay["visible_seam"] - lay["seam_x"]) <= 1.0                               # a visible seam is found to 1 px
    assert abs(lay["invisible_seam"] - lay["handle_right_x"]) <= 1.0 and lay["seam_x"] - lay["invisible_seam"] > 2.0   # documented limitation
    assert abs(lay["hinge"][0] - d["pixel_geometry"]["hinge"][0]) <= 1.5 and abs(lay["hinge"][1] - d["pixel_geometry"]["hinge"][1]) <= 1.5
