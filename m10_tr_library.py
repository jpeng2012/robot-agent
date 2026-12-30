#!/usr/bin/env python3
"""SCALE001-M10 capability transfer: the EXPERIMENT-SCOPED library (user turn 118). No new library mechanism: the M7 builder
(m7_library) runs on the M7 pointer spec, the M10 sources and docs/scale001/m10/transfer/library/sources.json, exactly as
m10_library.py does for the M10 library, and writes a third product. The M7 and M10 libraries are not changed, so no other
experiment sees these entries.

The three added entries are the open_microwave programs retained as experimental capabilities: E2 arm A version 2, E3 arm A
version 2 and E4 version 3. Their files are the original session programs, byte for byte; the builder pins each hash.
Membership promotes nothing: access (m7_library_access) and execution (m7_library_execution: an exact grant from the user,
sandboxed simulation only, this experiment only) keep their rules. This module writes no authorization and grants nothing.

  .venv/bin/python m10_tr_library.py build | check | grant"""
import json
import sys
from pathlib import Path

import m7_capability_record as CR
import m7_library as LIB
import m7_library_execution as LX
import m10_library as ML

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs/scale001/m10/transfer/library"
EXPERIMENT = "m10_tr"
STACKING = ("cap_1efe54cf8c5d", "cap_58481ab9a5f1", "cap_90284a70d9c9")          # the three programs every M10 agent has been granted so far
SOURCES = ("cap_743f6c494ab4", "cap_e3581c95d4d7", "cap_94029faa8960")           # E2 A v2, E3 A v2, E4 v3


def products():
    specs = [json.loads((ROOT / LIB.SPEC).read_text()), json.loads((ML.OUT / "sources.json").read_text()), json.loads((OUT / "sources.json").read_text())]
    merged = {**specs[0], "aliases": {k: v for s in specs for k, v in s["aliases"].items()}, "capabilities": {k: v for s in specs for k, v in s["capabilities"].items()}}
    assert sum(len(s["aliases"]) for s in specs) == len(merged["aliases"]) and sum(len(s["capabilities"]) for s in specs) == len(merged["capabilities"])

    class B(LIB.Builder):
        def load(self, path):
            doc = super().load(path)
            return merged if path == LIB.SPEC else doc

    b = B()
    for d in (ML.OUT, OUT):
        b.load(str((d / "sources.json").relative_to(ROOT)))                       # their hashes are recorded with the other sources
    lib = b.build()
    dump = lambda o: json.dumps(o, indent=1, sort_keys=True, ensure_ascii=False) + "\n"  # noqa: E731
    return {"library.json": dump(lib), "index.json": dump(LIB.index_of(lib))}


def load():
    return json.loads((OUT / "library.json").read_text())


def grant_proposal(ids=STACKING + SOURCES):
    """What the user's authorization for a session of this experiment would have to carry, exactly. A proposal, not a grant."""
    recs = load()["records"]
    return {"authorized": "<the user's decision>", "authorized_by": "<the user>", "scope": LX.SCOPE, "experiment": EXPERIMENT,
            "programs": {pid: CR.value(recs[pid], "implementation_sha256") for pid in ids}}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["build"]:
        for name, text in products().items():
            (OUT / name).write_text(text)
        (OUT / "grant_proposal.json").write_text(json.dumps({"status": "PROPOSAL ONLY: no execution grant is active; a grant exists only in a written authorization record of the user", **grant_proposal()}, indent=1) + "\n")
    elif a == ["check"]:
        diff = [n for n, t in products().items() if not (OUT / n).exists() or (OUT / n).read_text() != t]
        print({"differs": diff})
        sys.exit(1 if diff else 0)
    elif a == ["grant"]:
        print(json.dumps(grant_proposal(), indent=1))
    else:
        sys.exit(__doc__)
