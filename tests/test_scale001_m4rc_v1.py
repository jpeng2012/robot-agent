"""SCALE001-M4-RC-V1 driver: frozen plan, arm mapping and the instruction manifest actually used."""
import hashlib
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scale001_m4rc_v1_driver as V  # noqa: E402


def test_plan_counts_and_order():
    scenes = list(range(10800, 10860))
    plan = V.plan_for(scenes, set(scenes[:20]))
    assert len(plan) == 260
    c = Counter(V.protocol_arm(p) for p in plan)
    assert c == {"A": 60, "B": 60, "C": 60, "D": 60, "E": 20}
    assert {p["env_seed"] for p in plan if V.protocol_arm(p) == "E"} == set(range(10800, 10820))
    assert all(p["policy_seed"] == 0 for p in plan)
    first = [V.protocol_arm(p) for p in plan[:5]]
    assert first == ["A", "B", "C", "D", "E"]


def test_arm_mapping_uses_frozen_providers():
    plan = V.plan_for([10800], {10800})
    by = {V.protocol_arm(p): p for p in plan}
    assert by["B"]["arm"] == "R"
    assert by["C"]["capability"] == V.V3S and by["C"]["ownership"] == "restore_only"
    assert by["D"]["capability"] == V.V3 and by["D"]["ownership"] == "continuation"
    assert by["E"]["capability"] == V.V3 and by["E"]["ownership"] == "restore_only"


def test_manifest_matches_declared_partition_and_hash():
    if not os.path.exists(V.INSTR):
        return
    d = json.load(open(V.INSTR))
    assert d["scenes_used_in_order"] == list(range(10800, 10860)) and d["replacements"] == {}
    assert d["e_scenes"] == list(range(10800, 10820))
    key = lambda s: f"{V.TASK}|{s}"  # noqa: E731  generator key format
    assert all(d["pairs"][key(s)]["instruction"] for s in d["scenes_used_in_order"])
    h = hashlib.sha256(json.dumps({key(s): d["pairs"][key(s)] for s in d["scenes_used_in_order"]}, sort_keys=True).encode()).hexdigest()
    assert h == d["sha256_of_pairs"]
    assert not any(10600 <= s <= 10659 or s >= 10900 for s in d["scenes_used_in_order"])
