"""SCALE001-M4-RC-R1: frozen protocol v2 / seed manifests / statistics guards (pure Python, no simulator)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scale001_m4rc_r1_stats as ST  # noqa: E402

R1 = ROOT / "docs/scale001/m4rc/r1"
FREEZE = json.loads((R1 / "protocol_v2_freeze.json").read_text())


def test_frozen_artifacts_unchanged():
    for k, p in FREEZE["paths"].items():
        path = Path(p) if p.startswith("/") else ROOT / p
        assert hashlib.sha256(path.read_bytes()).hexdigest() == FREEZE["sha256"][k], k


def test_protocol_final_content():
    p = json.loads((ROOT / "docs/scale001/m4rc/comparison_protocol_v2_final.json").read_text())
    assert set(p["arms"]) == {"A", "B", "C", "D", "E"}
    assert p["implementations"]["v3"]["sha256"].startswith("1efe54cf8c5d") and p["implementations"]["v3s"]["sha256"].startswith("58481ab9a5f1")
    assert "10%" in p["gates_development_RC_V1"]["G5_unnecessary_intervention"] and "unchanged" in p["gates_development_RC_V1"]["G5_unnecessary_intervention"]
    assert "never fails D" in p["gates_development_RC_V1"]["C_strictness_validity"]
    assert "COMBINED" in p["research_questions"]["D_vs_C"] and "10800-10819" in p["arms"]["E"]


def test_seed_manifests_disjoint_and_sized():
    v1 = json.loads((R1 / "seed_manifest_rc_v1.json").read_text())
    c1 = json.loads((R1 / "seed_manifest_rc_c1.json").read_text())
    assert v1["scenes"] == list(range(10800, 10860)) and v1["E_scenes"] == list(range(10800, 10820)) and v1["policy_seed"] == 0
    assert c1["scenes"] == list(range(10900, 10980)) and c1["policy_seed"] == 0
    allv = set(v1["scenes"]) | set(v1["reserve_in_order"])
    allc = set(c1["scenes"]) | set(c1["reserve_in_order"])
    assert not allv & allc
    assert not (allv | allc) & set(range(10600, 10660)) and not (allv | allc) & set(range(10350, 10380)) and not (allv | allc) & set(range(10700, 10750))
    assert json.loads((R1 / "partition_check.json").read_text())["disjoint"] is True


def test_exact_power_matches_reported_monte_carlo():
    assert ST.exact_power(60, 0.10, 0.0, ST.DEV) == 0.8626 and ST.exact_power(80, 0.10, 0.0, ST.CONF) == 0.912
    assert abs(ST.p_sign(9, 0) - 0.001953125) < 1e-12                  # V1 C vs B 9/0 one-sided p
    assert not ST.g9(3, 0, ST.DEV) and ST.g9(4, 0, ST.DEV) and not ST.g9(4, 0, ST.CONF) and ST.g9(5, 0, ST.CONF)   # smallest passing results
