#!/usr/bin/env python3
"""SCALE001-M4-RC-R1: freeze protocol v2 (final), write the RC-V1 / RC-C1 seed manifests and the partition disjointness
check. Name-level scan only (record directory names, plan / manifest seed fields): no outcome of any kind is read.
  python3 scale001_m4rc_r1_freeze.py      (refuses if the freeze record exists)"""
import glob
import hashlib
import json
import os
import re
import sys

R = os.path.dirname(os.path.abspath(__file__))
S = "/home/user/workspace/robot_policy/external/scale001"
D = f"{R}/docs/scale001/m4rc"
OUTD = f"{D}/r1"
FREEZE = f"{OUTD}/protocol_v2_freeze.json"
DEV, DEV_RES, CONF, CONF_RES = range(10800, 10860), range(10860, 10900), range(10900, 10980), range(10980, 11000)
CONSUMED_OR_PROTECTED = {"official Contact-4 seeds": "0-9", "< 10000 (earlier SCALE001 stages)": "0-9999", "10000-10299": "10000-10299", "10300-10349": "10300-10349",
                         "M4-V1 (consumed)": "10350-10379", "10500-10529": "10500-10529", "original M4-C1 (protected, untouched)": "10600-10659",
                         "acquisition side / RC-R0 / RC-R1 diagnostics": "10700-10749"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rng(s):
    a, b = (int(x) for x in s.split("-"))
    return range(a, b + 1)


def scan():
    seeds = set()
    for d in glob.glob(f"{S}/out/**/*seed*", recursive=True):
        m = re.search(r"seed(\d+)", os.path.basename(d))
        if m:
            seeds.add(int(m.group(1)))
    pat = re.compile(r'"(?:env_seed|seed|scene)":\s*(\d{5})\b')
    for f in glob.glob(f"{S}/out/**/*.json", recursive=True) + glob.glob(f"{R}/docs/scale001/**/instructions*.json", recursive=True) + glob.glob(f"{R}/docs/scale001/**/*manifest*.json", recursive=True):
        if f.startswith(OUTD):
            continue
        try:
            seeds.update(int(x) for x in pat.findall(open(f).read()))
        except (OSError, UnicodeDecodeError):
            pass
    return seeds


def main():
    if os.path.exists(FREEZE):
        sys.exit(f"{FREEZE} exists")
    used = scan()
    fresh = set(DEV) | set(DEV_RES) | set(CONF) | set(CONF_RES)
    overlap_records = sorted(used & fresh)
    overlap_declared = {k: sorted(set(rng(v)) & fresh)[:5] for k, v in CONSUMED_OR_PROTECTED.items()}
    check = {"id": "SCALE001-M4-RC-R1 partition disjointness check (name-level; no outcome read)",
             "fresh_ranges": {"development": "10800-10859", "development_reserve": "10860-10899", "confirmation": "10900-10979", "confirmation_reserve": "10980-10999"},
             "recorded_or_declared_seeds_found": len(used), "recorded_seed_range_ge_10000": [min(s for s in used if s >= 10000), max(s for s in used if s >= 10000)],
             "overlap_with_recorded_or_declared": overlap_records, "overlap_with_consumed_or_protected_ranges": {k: v for k, v in overlap_declared.items() if v},
             "consumed_or_protected": CONSUMED_OR_PROTECTED, "development_confirmation_disjoint": not (set(DEV) | set(DEV_RES)) & (set(CONF) | set(CONF_RES)),
             "disjoint": not overlap_records and not any(overlap_declared.values())}
    assert check["disjoint"] and check["development_confirmation_disjoint"], check
    man_v1 = {"id": "SCALE001-M4-RC-V1 development seed manifest (frozen at RC-R1)", "task": "stack_blocks_three", "scenes": list(DEV), "policy_seed": 0,
              "arms": ["A", "B", "C", "D"], "E_scenes": list(DEV)[:20], "reserve_in_order": list(DEV_RES), "processes": "5 scenes per process in ascending order",
              "instructions": "generated at the RC-V1 start; (seed, instruction) sha256 recorded before the first rollout"}
    man_c1 = {"id": "SCALE001-M4-RC-C1 confirmation seed manifest (frozen at RC-R1; run only if RC-V1 passes)", "task": "stack_blocks_three", "scenes": list(CONF), "policy_seed": 0,
              "arms": ["A", "B", "D"], "optional_arm": "C if authorized before RC-C1", "reserve_in_order": list(CONF_RES), "processes": "5 scenes per process in ascending order",
              "instructions": "generated at the RC-C1 start; (seed, instruction) sha256 recorded before the first rollout"}
    files = {"partition_check": f"{OUTD}/partition_check.json", "seed_manifest_rc_v1": f"{OUTD}/seed_manifest_rc_v1.json", "seed_manifest_rc_c1": f"{OUTD}/seed_manifest_rc_c1.json"}
    for k, doc in (("partition_check", check), ("seed_manifest_rc_v1", man_v1), ("seed_manifest_rc_c1", man_c1)):
        json.dump(doc, open(files[k], "w"), indent=1)
    frozen = {"comparison_protocol_v2_final": f"{D}/comparison_protocol_v2_final.json", **files,
              "v3": f"{R}/docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py",
              "v3s": f"{D}/derived/restore_block_stack_v3s_58481ab9a5f1.py", "v3s_provenance": f"{D}/derived/provenance.json", "v3s_diff": f"{D}/derived/v3_to_v3s.diff",
              "derived_recorder": f"{R}/scale001_eval_recorder_m4rc.py", "ownership_rules": f"{R}/scale001_m4rc_provenance.py", "frozen_recorder_m4": f"{R}/scale001_eval_recorder_m4.py",
              "runtime_m3": f"{R}/scale001_m3_runtime.py", "launcher": f"{S}/run_m4rc.sh", "launcher_copy": f"{D}/run_m4rc.sh",
              "previous_protocol_v2_proposed": f"{D}/comparison_protocol_v2.json", "previous_protocol_v1": f"{D}/comparison_protocol.json", "contract": f"{D}/contract.md"}
    rec = {"id": "SCALE001-M4-RC protocol v2 freeze record (RC-R1)", "date": "2026-12-05",
           "frozen_before": "any RC-R1 readiness outcome was inspected and any fresh (10800-10999) evaluation",
           "sha256": {k: sha(p) for k, p in frozen.items()}, "paths": {k: os.path.relpath(p, R) if p.startswith(R) else p for k, p in frozen.items()},
           "rule": "RC-V1 and RC-C1 drivers must verify these hashes at the start of every process; any change requires a documented amendment authorized by the user before the affected stage"}
    json.dump(rec, open(FREEZE, "w"), indent=1)
    print(json.dumps({"disjoint": check["disjoint"], "seeds_scanned": len(used), "recorded_range": check["recorded_seed_range_ge_10000"], "protocol_sha256": rec["sha256"]["comparison_protocol_v2_final"]}))


if __name__ == "__main__":
    main()
