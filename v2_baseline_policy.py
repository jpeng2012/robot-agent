#!/usr/bin/env python3
"""The adopted V2 policy baseline (docs/v2_baseline_policy.json): verify its files, and load and run it once.

  python v2_baseline_policy.py verify          every file of the checkpoint against the recorded sha256
  python v2_baseline_policy.py smoke [task]    verify, then one end-to-end task of F064's fresh list (default 1) at
                                               clean and nominal noise through the unchanged F063 controller under
                                               v2-sym (v2_f066_worker.e2e, unchanged), served from the canonical path;
                                               output traces/v2/baseline/smoke/task<k>.jsonl

Neither command changes the checkpoint, the controller or the evaluator."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POINTER = ROOT / "docs" / "v2_baseline_policy.json"


def pointer():
    return json.loads(POINTER.read_text())["policy_baseline"]


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def verify():
    """{file: True|False} for every recorded file; raises if the directory holds a file that is not recorded."""
    p = pointer()
    d = ROOT / p["path"]
    present = sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file())
    extra = set(present) - set(p["files_sha256"])
    assert not extra, f"unrecorded files in {d}: {sorted(extra)}"
    return {name: (d / name).is_file() and sha256(d / name) == h for name, h in p["files_sha256"].items()}


def smoke(task=1):
    ok = verify()
    assert all(ok.values()), ok
    sys.path.insert(0, str(ROOT))
    import v2_f066_worker as W66
    out = ROOT / "traces" / "v2" / "baseline" / "smoke" / f"task{task}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    W66.e2e(str(out), str(ROOT / pointer()["path"]), int(task), 1, 0)
    r = json.loads(out.read_text().splitlines()[-1])
    res = {lv: {k: r["conditions"][f"contained_sym@{lv}"].get(k) for k in ("valid", "end", "steps", "complete", "reset_hash")} for lv in ("clean", "nominal")}
    print(json.dumps({"id": r["id"], "checkpoint": pointer()["path"], "files_verified": len(ok), **res}, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        r = verify()
        print(json.dumps(r, indent=1))
        sys.exit(0 if all(r.values()) else 1)
    elif cmd == "smoke":
        smoke(*sys.argv[2:3])
    else:
        sys.exit(__doc__)
