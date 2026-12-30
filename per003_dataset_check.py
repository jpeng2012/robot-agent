#!/usr/bin/env python3
"""Completion check for rendered PER003 development datasets: a dataset is COMPLETE only if every declared scene (or
step) has every declared frame, every frame file passes its archive checksum, and meta.json and truth.json exist.
A complete dataset gets a marker file COMPLETE.json; an interrupted render has none and is reported as such.
Reads only; the marker is the one file written into a dataset directory. Protected datasets are never created here.

  <VABAR python> per003_dataset_check.py [--write]        checks every declared development dataset; --write adds markers
                                                          and docs/per003/development_datasets.json"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import per003_render as P
import per003c_render as Q
import per003c_sequences2 as Q2
import per003c_sequences3 as Q3
import per003r_render as RR

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs/per003/development_datasets.json"
DATASETS = [("per003", n, P.SETS[n], "scenes") for n in P.DEVELOPMENT] + [("per003r", n, RR.SETS[n], "scenes") for n in RR.DEVELOPMENT] + [("per003c", n, Q.SEQUENCES[n], "steps") for n in Q.DEVELOPMENT] + [("per003c", n, Q2.SEQUENCES[n], "steps") for n in Q2.DEVELOPMENT] + [("per003c", n, Q3.SEQUENCES[n], "steps") for n in Q3.DEVELOPMENT]
PROTECTED = [("per003r", n) for n in RR.PROTECTED] + [("per003c", n) for n in Q.PROTECTED + Q2.PROTECTED + Q3.PROTECTED]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(group, name, cfg, kind):
    d = ROOT / "traces" / group / name
    r = {"dataset": f"{group}/{name}", "path": str(d.relative_to(ROOT)), "exists": d.is_dir(), "problems": []}
    if not d.is_dir():
        r["problems"].append("directory missing")
        return r
    files = [p for p in d.rglob("*") if p.is_file() and p.name != "COMPLETE.json"]
    r.update(files=len(files), bytes=sum(p.stat().st_size for p in files))
    if not (d / "meta.json").exists() or not (d / "truth.json").exists():
        r["problems"].append("meta.json or truth.json missing: the render did not finish")
        return r
    meta = json.loads((d / "meta.json").read_text())
    if kind == "scenes":
        declared, units = [s for s, _ in cfg["scenes"]], {s: meta["cameras"] for s in meta["scenes"]}
        if meta["scenes"] != declared:
            r["problems"].append("scenes differ from the declaration")
    else:
        declared, units = [f"s{i:02d}" for i in range(len(cfg["steps"]))], {s["step"]: s["cameras"] for s in meta["steps"]}
        if list(units) != declared:
            r["problems"].append("steps differ from the declaration")
    missing_cams = sorted(set(cfg["cameras"]) - set(meta["cameras"]))
    if missing_cams:
        r["problems"].append(f"declared cameras missing from meta: {missing_cams[:3]}")
    frames = bad = 0
    for unit, cams in units.items():
        for c in cams:
            f = d / unit / f"{c}.npz"
            frames += 1
            try:
                with zipfile.ZipFile(f) as z:
                    if z.testzip() is not None or not {"depth.npy", "seg.npy", "K.npy", "camera_to_world.npy"} <= set(z.namelist()):
                        bad += 1
            except (OSError, zipfile.BadZipFile):
                bad += 1
    extra = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name not in units)
    if bad:
        r["problems"].append(f"{bad} frame files missing or damaged")
    if extra:
        r["problems"].append(f"undeclared directories: {extra[:3]}")
    r.update(units=len(units), cameras=len(meta["cameras"]), frames=frames, render_s_total=round(sum(meta["render_s"]), 3), render_s_median=sorted(meta["render_s"])[len(meta["render_s"]) // 2],
             gpu_mib_max=max([x for x in meta["gpu_mib"] if x is not None], default=None), meta_sha256=sha(d / "meta.json"), truth_sha256=sha(d / "truth.json"), complete=not r["problems"], marker=(d / "COMPLETE.json").exists())
    return r


def main(write):
    rows = [check(*x) for x in DATASETS]
    frozen = {g: (ROOT / "docs" / g / "evaluation_protocol.json").exists() and json.loads((ROOT / "docs" / g / "evaluation_protocol.json").read_text()).get("status") == "FROZEN" for g in ("per003r", "per003c")}
    prot = [{"dataset": f"{g}/{n}", "rendered": (ROOT / "traces" / g / n).exists(), "protocol_frozen": frozen[g]} for g, n in PROTECTED]
    if write:
        for r in rows:
            if r.get("complete"):
                (ROOT / r["path"] / "COMPLETE.json").write_text(json.dumps({k: r[k] for k in ("dataset", "units", "cameras", "frames", "files", "bytes", "meta_sha256", "truth_sha256", "render_s_total", "gpu_mib_max")}, indent=1) + "\n")
                r["marker"] = True
        OUT.write_text(json.dumps({"development_datasets": rows, "protected_datasets_not_to_exist_before_a_freeze": prot, "total_bytes": sum(r.get("bytes", 0) for r in rows)}, indent=1) + "\n")
    for r in rows:
        print(r["dataset"], "COMPLETE" if r.get("complete") else "INCOMPLETE", {k: r.get(k) for k in ("units", "cameras", "frames", "bytes", "render_s_total", "gpu_mib_max", "marker")}, r["problems"])
    early = [p["dataset"] for p in prot if p["rendered"] and not p["protocol_frozen"]]
    print("protected", prot, "RENDERED BEFORE A FREEZE: " + ", ".join(early) if early else "")
    if any(not r.get("complete") for r in rows) or early:
        sys.exit(1)


if __name__ == "__main__":
    main("--write" in sys.argv)
