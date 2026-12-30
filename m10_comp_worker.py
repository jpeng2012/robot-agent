#!/usr/bin/env python3
"""SCALE001-M10 C1 component verification: the sandbox worker (user turn 32/33). Trusted side, policy interpreter, started
by m10_comp_tools with an EMPTY environment. Reads one JSON job on stdin {"data_dir", "cells": [code, ...], "limits"}; runs
every cell in its own fresh M3 sandbox (scale001_m3_runtime.open_sandbox, unchanged: no network, seccomp, read-only
mounts) that sees data_dir read-only at /data; prints one JSON list of {"stdout", "error"}."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import scale001_m3_runtime as M3  # noqa: E402


def main():
    job = json.load(sys.stdin)
    out = []
    for code in job["cells"]:
        try:
            with M3.open_sandbox([(Path(job["data_dir"]).resolve(), "/data")], job["limits"]) as sb:
                r = sb.run_cell(code)
            out.append({"stdout": r["stdout"], "error": r["error"]})
        except M3.CS.SandboxError as e:
            out.append({"stdout": "", "error": "sandbox: " + str(e)[:200]})
        except M3.CS.SandboxUnavailable as e:
            out.append({"stdout": "", "error": "sandbox unavailable", "fatal": str(e)[:500]})
    json.dump(out, sys.stdout)


main()
