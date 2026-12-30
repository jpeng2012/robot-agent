"""PER003-C observability diagnostic and the protected sequential evaluation's scorer. Kept apart from the frozen
tests/test_per003c.py."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VP = ROOT.parent / "external/vabar_study/VABAR/.venv/bin/python"
CODE = r"""
import json, per003c_sequences3 as Q3, per003c_sequences2 as Q2, per003c_render as Q, per003r_render as RR, per003_render as P, per003c_eval_score as X
eyes = lambda cs: {tuple(c["eye"]) for n, c in cs.items() if not n.startswith("blind")}
old = set().union(*[eyes(s["cameras"]) for s in list(Q.SEQUENCES.values()) + list(Q2.SEQUENCES.values()) + list(RR.SETS.values()) + list(P.SETS.values())])
pairs = {"U": ("Us", "Ud"), "P": ("Ps", "Pd"), "QEU": ("QEUs", "QEUd")}
out = {"roles": [list(Q3.DEVELOPMENT), list(Q3.PROTECTED)], "reuse": any(eyes(Q3.SEQUENCES[n]["cameras"]) & old for n in Q3.SEQUENCES),
       "pairs_share_cameras_only_within_a_pair": all(eyes(Q3.SEQUENCES[a]["cameras"]) == eyes(Q3.SEQUENCES[b]["cameras"]) for a, b in pairs.values()) and not (eyes(Q3.SEQUENCES["Us"]["cameras"]) & eyes(Q3.SEQUENCES["QEUs"]["cameras"])),
       "steps": {n: len(s["steps"]) for n, s in Q3.SEQUENCES.items()}}
def differs(a, b):
    return [i for i, (x, y) in enumerate(zip(Q3.SEQUENCES[a]["steps"], Q3.SEQUENCES[b]["steps"])) if x != y]
out["difference_steps"] = {k: differs(*v) for k, v in pairs.items()}
out["only_the_shift_differs"] = all({kk for kk in x if x[kk] != y[kk]} <= {"hook_shift"} for a, b in pairs.values() for x, y in zip(Q3.SEQUENCES[a]["steps"], Q3.SEQUENCES[b]["steps"]))
out["hidden_delivery"] = sorted({s["cameras"] for i, s in enumerate(Q3.SEQUENCES["Ud"]["steps"]) if i in Q3.HIDDEN}), sorted({s["cameras"] for i, s in enumerate(Q3.SEQUENCES["Ud"]["steps"]) if i not in Q3.HIDDEN})
out["scopes"] = [list(X.A)[0], list(X.A)[-1], list(X.B)[0], list(X.B)[-1], list(X.C)[0], list(X.C)[-1], list(X.D)[0], list(X.D)[-1], list(X.HIDDEN)[0], list(X.HIDDEN)[-1]]
src = open(Q3.__file__).read() + open(X.__file__).read()
print("RESULT" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def o():
    if not VP.exists():
        pytest.skip("simulator interpreter not installed")
    r = subprocess.run([str(VP), "-c", CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-1500:]
    return json.loads(lines[0][6:])


def test_matched_pairs_differ_only_in_the_displacement_and_only_from_the_declared_step(o):
    assert o["roles"] == [["Us", "Ud", "Ps", "Pd"], ["QEUs", "QEUd"]] and not o["reuse"] and o["pairs_share_cameras_only_within_a_pair"]
    assert o["only_the_shift_differs"] and all(v == list(range(5, 14)) for v in o["difference_steps"].values())
    assert o["hidden_delivery"] == [["task"], ["all"]] and set(o["steps"].values()) == {14}      # during the hidden steps only the cameras that look elsewhere deliver


def test_criteria_scopes_are_the_declared_step_ranges(o):
    assert o["scopes"] == [0, 13, 14, 20, 21, 24, 25, 29, 3, 8]


def test_protected_pair_is_guarded_and_the_scorer_reads_no_schedule_from_the_estimation_side():
    proto = ROOT / "docs/per003c/evaluation_protocol.json"
    frozen = proto.exists() and json.loads(proto.read_text()).get("status") == "FROZEN"
    assert frozen or not any((ROOT / f"traces/per003c/{n}").exists() for n in ("QEUs", "QEUd", "QE1", "QE2", "QE3"))
    assert "PROTECTED and not (Q.PROTOCOL.exists()" in (ROOT / "per003c_sequences3.py").read_text()
    for f in ("per003c_run.py", "per003c_t3.py", "per003c_cache.py"):                    # the perception side never sees the displacement schedule or the truth
        code = (ROOT / f).read_text().split('"""', 2)[2]
        assert "hook_shift" not in code and "truth" not in code and "per003c_sequences" not in code, f


def test_unobservable_pair_on_this_machine_has_identical_frames_and_outputs_while_hidden():
    p = ROOT / "docs/per003c/development_U_pair_summary.json"
    if not p.exists():
        pytest.skip("development summary not present")
    d = json.loads(p.read_text())
    assert d["all_identical"] and len(d["delivered_frames_identical_during_hidden_steps"]) == 6
    for cond in ("unknown", "known"):
        for n in ("T1", "T2", "T3"):
            x = d["conditions"][cond][n]
            assert x["output_identical_in_hidden_steps"] and x["reported_displaced_wrong_estimates_during_the_hidden_interval"] == 4      # nothing can tell the variants apart, so the wrong estimates are unavoidable
        assert d["conditions"][cond]["T3"]["displaced_basis_of_wrong_estimates_during_the_hidden_interval"] == ["predicted"]                # and T3 does not present them as verified
