#!/usr/bin/env python3
"""SCALE001-M4-RC-R1: build / verify the strict restoration-only ablation v3s (HUMAN-AUTHORED; not an acquired provider).

v3s = frozen v3 (sha256 1efe54cf...) with exactly ONE approved change (user authorization RC-R1, item 2): the body of the
top-block placement branch of RecoveryCapability.plan() ('elif not tm:', v3 lines 252-256: when n_stack_releases() >= 2,
pick the top block and place it on the middle block) is replaced by an abstention. Everything else (perception, the
restore-middle branch, grasp / place planning, history handling, verification, thresholds) is byte-identical.
v3 is read, never written. v3s is a NEW file with its own sha256, a unified diff and a provenance record.

  python3 scale001_m4rc_v3s.py build     create derived/ (refuses if it exists)
  python3 scale001_m4rc_v3s.py verify    re-derive in memory and compare with the files on disk"""
import difflib
import hashlib
import json
import os
import sys

R = os.path.dirname(os.path.abspath(__file__))
V3 = f"{R}/docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"
V3_SHA = "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"
DERIVED = f"{R}/docs/scale001/m4rc/derived"
PROV = f"{DERIVED}/provenance.json"
DIFF = f"{DERIVED}/v3_to_v3s.diff"

# v3 lines 252-256 (1-based). Line 252 (the branch condition) is kept; lines 253-256 (its body) are replaced.
BRANCH_HEAD = "        elif not tm:\n"
REMOVED = ['            if self.n_stack_releases() < 2: return None, "stack %s/%s intact, %s not yet placed" % (m, b, t)\n',
           '            if not good(t): return None, "top block %s not visible" % t\n',
           '            if np.linalg.norm(st[t][0]["xy"] - st[b][0]["xy"]) < 0.06: return None, "top ambiguous"\n',
           '            pick, base, blvl = t, m, 1\n']
ADDED = ['            return None, "stack %s/%s intact; top-block placement outside the restoration-only contract" % (m, b)\n']
FIRST = 253                                                  # 1-based index of the first removed line


def sha(b):
    return hashlib.sha256(b).hexdigest()


def derive():
    src = open(V3, "rb").read()
    assert sha(src) == V3_SHA, "v3 hash mismatch"
    lines = src.decode().splitlines(keepends=True)
    assert lines[FIRST - 2] == BRANCH_HEAD, "v3 line 252 is not the approved branch head"
    assert lines[FIRST - 1:FIRST - 1 + len(REMOVED)] == REMOVED, "v3 lines 253-256 differ from the approved branch body"
    out = lines[:FIRST - 1] + ADDED + lines[FIRST - 1 + len(REMOVED):]
    new = "".join(out).encode()
    diff = "".join(difflib.unified_diff(lines, out, "restore_block_stack_v3_1efe54cf8c5d.py", "restore_block_stack_v3s.py", n=3))
    return new, diff


def record(new, diff):
    h = sha(new)
    return {"id": "SCALE001-M4-RC-R1 strict restoration-only ablation v3s", "date": "2026-12-05",
            "file": f"restore_block_stack_v3s_{h[:12]}.py", "sha256": h,
            "parent": {"path": os.path.relpath(V3, R), "sha256": V3_SHA, "origin": "generated (M4-A1 acquisition session), unmodified"},
            "origin": "HUMAN-AUTHORED ablation (SCALE001 harness, user authorization SCALE001-M4-RC-R1 item 2); NOT an autonomously acquired provider; never registered as one",
            "change": {"function": "RecoveryCapability.plan", "parent_lines": "252-256 (branch 'elif not tm:'; line 252 kept, body 253-256 replaced)",
                       "removed": REMOVED, "added": ADDED,
                       "semantics": "when the middle block is on the base and the top block is not on the middle block, v3 placed the top block (if its count of high releases in the truthful history was >= 2); v3s abstains instead. Restoration of the middle block, perception, grasp / place planning, history handling, verification and every threshold are unchanged"},
            "not_changed": ["perception (cmask, fit_cube, perceive, analyse)", "restore-middle branch ('if not mb:')", "plan_side / plan_place", "history reading (nominal_psi, n_stack_releases kept, now unreferenced)", "step / emit / verify", "all numeric thresholds"],
            "privileged_information": "none: v3s decides from its own perception exactly as v3 does",
            "history": "not filtered, relabelled or fabricated; the runtime passes the frozen history_record unchanged",
            "unified_diff_sha256": sha(diff.encode()), "diff_file": os.path.basename(DIFF), "arms": ["C"]}


def build():
    if os.path.exists(DERIVED):
        sys.exit(f"{DERIVED} exists")
    new, diff = derive()
    os.makedirs(DERIVED)
    rec = record(new, diff)
    open(f"{DERIVED}/{rec['file']}", "wb").write(new)
    open(DIFF, "w").write(diff)
    json.dump(rec, open(PROV, "w"), indent=1)
    print(diff)
    print(json.dumps({"file": rec["file"], "sha256": rec["sha256"], "diff_sha256": rec["unified_diff_sha256"]}))


def verify():
    new, diff = derive()
    rec = json.load(open(PROV))
    exp = record(new, diff)
    assert rec == exp, "provenance record differs from a fresh derivation"
    assert open(f"{DERIVED}/{rec['file']}", "rb").read() == new, "v3s file differs from a fresh derivation"
    assert open(DIFF).read() == diff, "diff file differs"
    print(json.dumps({"verified": True, "v3_sha256": V3_SHA, "v3s_sha256": rec["sha256"]}))
    return rec


if __name__ == "__main__":
    {"build": build, "verify": verify}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
