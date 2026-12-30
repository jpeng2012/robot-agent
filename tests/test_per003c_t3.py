"""PER003-C variant T3 and the sequences declared after the first set. Kept apart from tests/test_per003c.py, which is
part of a frozen record and must stay byte-identical."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VP = ROOT.parent / "external/vabar_study/VABAR/.venv/bin/python"
CODE = r"""
import json, per003c_t3 as T, per003c_sequences2 as Q2, per003c_render as Q, per003r_render as RR, per003_render as P
v = lambda hook, occ, opn, n=20, sin=0.8, b=(0.0, 0.0, 1.0, 10): {"end": {"hook": hook, "occluder": occ, "open": opn, "samples": n}, "beyond": {"hook": b[0], "occluder": b[1], "open": b[2], "samples": b[3]}, "sin_view": sin}
out = {"in_view": T.end_status({"a": v(0.9, 0.05, 0.05)})[0], "hidden": T.end_status({"a": v(0.1, 0.9, 0.0)})[0], "absent": T.end_status({"a": v(0.4, 0.0, 0.6)})[0],
       "continues": T.end_status({"a": v(1.0, 0.0, 0.0, b=(0.8, 0.0, 0.2, 10))})[0], "continues_a_little": T.end_status({"a": v(1.0, 0.0, 0.0, b=(0.4, 0.0, 0.6, 10))})[0],
       "end_on_only": T.end_status({"a": v(1.0, 0.0, 0.0, sin=0.2, b=(1.0, 0.0, 0.0, 10))})[0], "seen_elsewhere": T.end_status({"a": v(1.0, 0.0, 0.0, b=(0.9, 0.0, 0.1, 10)), "b": v(0.95, 0.0, 0.05)})[0],
       "few_samples": T.end_status({"a": v(0.9, 0.0, 0.1, n=3)})[0]}
src = open(T.__file__).read().split(chr(34) * 3, 2)[2]
out["clean"] = all(w not in src for w in ("truth", "robosimstudio", "shape_transform", "hook_shift"))
eyes = lambda cs: {tuple(c["eye"]) for c in cs.values()}
old = set().union(*[eyes(s["cameras"]) for s in list(Q.SEQUENCES.values()) + list(RR.SETS.values()) + list(P.SETS.values())])
new = {n: eyes(s["cameras"]) for n, s in Q2.SEQUENCES.items()}
out["camera_reuse"] = any(v & old for v in new.values()) or any(new[a] & new[b] for a in new for b in new if a < b)
out["steps"] = {n: len(s["steps"]) for n, s in Q2.SEQUENCES.items()}
out["roles"] = [list(Q2.DEVELOPMENT), list(Q2.PROTECTED)]
out["first_set_untouched"] = sorted(Q.SEQUENCES) == ["Q1", "Q2", "QE1", "QE2"]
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


def test_t3_end_test_and_its_known_blind_spot(o):
    assert (o["in_view"], o["hidden"], o["absent"], o["continues"]) == ("in view", "hidden", "absent", "absent")
    assert o["continues_a_little"] == "in view"                        # recorded blind spot: a short continuation past the tip is not noticed (development sequence Q5)
    assert o["end_on_only"] == "not in any frame" and o["few_samples"] == "not in any frame"      # a camera looking along the axis, or with too few samples, does not judge the end
    assert o["seen_elsewhere"] == "in view" and o["clean"]             # the estimation side reads no truth and no displacement schedule


def test_later_sequences_are_new_and_the_protected_one_is_guarded(o):
    assert o["steps"] == {"Q3": 30, "Q4": 30, "Q5": 30, "QE3": 30} and o["roles"] == [["Q3", "Q4", "Q5"], ["QE3"]] and not o["camera_reuse"] and o["first_set_untouched"]
    proto = ROOT / "docs/per003c/evaluation_protocol.json"
    frozen = proto.exists() and json.loads(proto.read_text()).get("status") == "FROZEN"
    assert frozen or not (ROOT / "traces/per003c/QE3").exists()
    assert "PROTECTED and not (Q.PROTOCOL.exists()" in (ROOT / "per003c_sequences2.py").read_text()


def test_the_frozen_test_file_of_the_ring_protocol_is_byte_identical():
    import hashlib
    rec = json.loads((ROOT / "docs/per003r/evaluation_protocol.json").read_text())
    for f in ("tests/test_per003c.py", "per003r_ring.py", "per003r_eval_score.py"):
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == rec["frozen_files_sha256"][f], f
