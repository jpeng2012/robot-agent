#!/usr/bin/env python3
"""SCALE001-M10: the capability library with the programs acquired since M7. No new library: the M7 builder (m7_library)
runs on the M7 pointer spec plus docs/scale001/m10/library/sources.json and writes a second product. The M7 library itself
is left as it is, because the M8 manifests pin its hash. Membership promotes nothing: access (m7_library_access) and
execution (m7_library_execution: a grant from the user, sandboxed simulation only) keep their rules.

Version 4 of the stacking program calls the older stored program, and a stored program may not ask for another. So it is
stored as ONE file: the older source, then version 4, byte for byte except the line that asked for the older one.

  .venv/bin/python m10_library.py package | build | check
  policy-venv/bin/python -B m10_library.py same [n]     CPU: the packaged file and the file scored in simulation give the same chunks"""
import hashlib
import json
import sys
from pathlib import Path

import m7_library as LIB

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs/scale001/m10/library"
OLD, V4 = ROOT / "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py", ROOT / "docs/scale001/m10/e2e/stage2/selected/restore_block_stack_v4_e57ddcb1838c.py"
ASK = '_lib = library("cap_1efe54cf8c5d")\n'
TAKEN = ("RecoveryCapability", "Rdown", "wrap", "perceive")                # all that version 4 takes from the older program
DATA = ROOT.parent / "external/scale001/out/m10e2e"
SCORED = DATA / "stage3/program/v4.py"                                     # the file every simulation result of version 4 comes from


def sha(b):
    return hashlib.sha256(b).hexdigest()


def flat():
    v4 = V4.read_text()
    assert v4.count("library(") == 1 and ASK in v4
    return OLD.read_text().rstrip("\n") + "\n\n" + v4.replace(ASK, "_lib = {" + ", ".join(f'"{n}": {n}' for n in TAKEN) + "}\n")


def package():
    text = flat().encode()
    f = OUT / f"restore_block_stack_v4_cap_{sha(text)[:12]}.py"
    f.write_bytes(text)
    return str(f.relative_to(ROOT))


def products():
    spec, more = json.loads((ROOT / LIB.SPEC).read_text()), json.loads((OUT / "sources.json").read_text())
    merged = {**spec, "aliases": {**spec["aliases"], **more["aliases"]}, "capabilities": {**spec["capabilities"], **more["capabilities"]}}

    class B(LIB.Builder):
        def load(self, path):
            doc = super().load(path)
            return merged if path == LIB.SPEC else doc

    b = B()
    b.load(str((OUT / "sources.json").relative_to(ROOT)))                  # its hash is recorded with the other sources
    lib = b.build()
    dump = lambda o: json.dumps(o, indent=1, sort_keys=True, ensure_ascii=False) + "\n"  # noqa: E731
    return {"library.json": dump(lib), "index.json": dump(LIB.index_of(lib))}


def load():
    return json.loads((OUT / "library.json").read_text())


def same(n=6):
    """Both files in the sandbox on the agent's recorded situations: n calls each, the robot imagined to follow the commands."""
    import tempfile
    import numpy as np
    import scale001_m3_runtime as RT
    import scale001_m3_toolhost as TH

    def nested(p):
        out, z = {}, np.load(p)
        for k in z.files:
            d, *path = out, *k.split("/")
            for x in path[:-1]:
                d = d.setdefault(x, {})
            d[path[-1]] = z[k]
        return out

    def chunks(src, case, work):
        h, obs = nested(case / "history.npz"), nested(case / "trigger_obs.npz")
        r, out = RT.CapabilityRunner(src, work, np.asarray(h["robot"]["base_pose"], float)), []
        st = r.start(str(h["instruction"]), h)
        while st.get("ok", True) and st.get("end") is None and len(out) < n:
            st = r.query(obs, np.asarray(obs["joint_cmd"], float), 600)
            a = st.get("actions")
            out.append((st["status"] if "status" in st else st["end"], str(st.get("evidence", "")).split("] ", 1)[-1], None if a is None else a))
            if a is not None:
                obs = {**obs, "step": np.asarray(int(obs["step"]) + len(a)), "joint_cmd": np.asarray(a[-1], float), "gripper_cmd": np.asarray(a[-1], float)[[6, 13]], "gripper_measured": np.maximum(np.asarray(a[-1], float)[[6, 13]], 0.5)}
        r.close()
        return out

    files = {"scored": SCORED, "packaged": next(OUT.glob("restore_block_stack_v4_cap_*.py"))}
    rows = {}
    with tempfile.TemporaryDirectory() as t:
        for c in sorted((DATA / "agent").glob("case_*")):
            got = {}
            for k, f in files.items():
                d = Path(t) / c.name / k
                (d / "cap").mkdir(parents=True)
                (d / "cap/program.py").write_bytes(f.read_bytes())
                got[k] = chunks(d / "cap/program.py", c, d / "work")
            a, b = got["scored"], got["packaged"]
            eq = len(a) == len(b) and all(x[:2] == y[:2] and (x[2] is y[2] is None or np.array_equal(x[2], y[2])) for x, y in zip(a, b))
            rows[c.name] = {"same": eq, "calls": len(a), "actions": sum(0 if x[2] is None else len(x[2]) for x in a), "last": list(a[-1][:2]) if a else None, **({} if eq else {"packaged_last": list(b[-1][:2]) if b else None})}
            print(c.name, rows[c.name], file=sys.stderr, flush=True)
    return {"situations": len(rows), "same": sum(r["same"] for r in rows.values()), "with_actions": sum(r["actions"] > 0 for r in rows.values()), "files_sha256": {k: sha(f.read_bytes()) for k, f in files.items()}, "rows": rows}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["package"]:
        print(package())
    elif a == ["build"]:
        for name, text in products().items():
            (OUT / name).write_text(text)
    elif a == ["check"]:
        diff = [n for n, t in products().items() if not (OUT / n).exists() or (OUT / n).read_text() != t]
        print({"differs": diff})
        sys.exit(1 if diff else 0)
    elif a[:1] == ["same"]:
        r = same(*map(int, a[1:]))
        (OUT / "same.json").write_text(json.dumps(r, indent=1) + "\n")
        print({k: r[k] for k in ("situations", "same", "with_actions")})
    else:
        sys.exit(__doc__)
