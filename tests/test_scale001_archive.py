"""SCALE001 archive: index consistency (every unit verified with 0 mismatches before removal; manifests and archive hashes recorded)."""
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "docs/scale001/archive"


def test_every_unit_verified_before_removal():
    idx = json.loads((D / "archive_index.json").read_text())
    assert set(idx["units"]) == {"m0r", "m1a", "m1b", "m1b2", "m1b2b", "m2", "m3", "s0", "m4r1_scorer", "m4v1", "rcv1", "e2e_s4", "m4r1_scorer_m10", "m10ho_closed", "m10ho_parked", "m10ts2_closed", "m10ts3_closed", "m4r1_closed_t103", "rc_diag01_t104", "m10mw2_e2_closed", "m10mw3_B_closed", "m10mw3_A_closed", "m10mw4_B_closed", "m10tr_closed", "m10mw_e0e1_closed", "m10ts_s1_closed"}
    for u, r in idx["units"].items():
        assert r["verify"]["ok"] and r["verify"]["n_mismatched"] == 0 and r["verify"]["files_checked"] == r["inventory"]["files"], u
        assert r["verify"]["t"] < r["remove"]["t"] and r["remove"]["kept_changed"] == 0, u
        assert hashlib.sha256((D / "manifests" / f"{u}.manifest.tsv").read_bytes()).hexdigest() == r["inventory"]["manifest_sha256"], u
    hashes = dict(l.split()[::-1] for l in (D / "archives.sha256").read_text().splitlines())
    assert all(hashes[f"{u}.tar.zst"] == r["archive"]["archive_sha256"] for u, r in idx["units"].items())


def test_exclusions_not_in_manifests():
    for f in (D / "manifests").glob("*.tsv"):
        for line in f.read_text().splitlines():
            rel = line.split("\t")[0]
            assert not rel.startswith(("m1b2b/b2b_stack_blocks_three/", "m3/evidence/", "m3/probes/")) and not rel.startswith("m4r1/") or rel.startswith(("m4r1/scorer/", "m4r1/v1_b0", "m4r1/rcv1_p", "m4r1/e2e_s4_p", "m4r1/ho_res_", "m4r1/ho_s1c_", "m4r1/ho_v3c_", "m4r1/e2_ho/", "m4r1/e2_stack/", "m4r1/ts2_prep/", "m4r1/ts2_prep2/", "m4r1/ts2_score", "m4r1/ts3r3_", "m4r1/feas_02/", "m4r1/rcv1_preflight_selftest/", "m4r1/base_0", "m4r1/rc_r1_ready01/", "m4r1/rc_diag01/", "m4r1/mw2A_score", "m4r1/mw2B_score", "m4r1/mw3B_score", "m4r1/mw3A_score", "m4r1/mw4B_score", "m4r1/tr_t1/", "m4r1/tr_c1/", "m4r1/rcv1_instructions_tr_t1/", "m4r1/rcv1_instructions_tr_c1/", "m4r1/mw_e0/", "m4r1/mw2_prep/", "m4r1/ts_s1/", "m4r1/ts_s1b/"))
