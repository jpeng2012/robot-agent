#!/usr/bin/env python3
"""SCALE001-M10 end-to-end stacking experiment, Stage 3: version 4, unchanged, on the 26 held-out situations. One simulator
launch, 0.6 GPU-hours at most, no model call. TRUSTED SIDE. Protocol: docs/scale001/m10/e2e/EVALUATION.md, STAGE3_AMENDMENT.md.

  .venv/bin/python m10_e2e_stage3.py depends           CPU, the AGENT's situations: what version 4 does with the stored program missing or switched off
  .venv/bin/python m10_e2e_stage3.py compose           the file to run (needs the authorization); prints to stderr
  policy-venv/bin/python -B m10_e2e_stage3.py manifest what an authorization must repeat
  policy-venv/bin/python -B m10_e2e_stage3.py run

Reused: scale001_m4r1_toolhost.score (scorer and guards), m10_e2e_toolhost (GPU libraries, stop at the GPU cap, block positions).
Added, observation only: every chunk sent to the simulator with the tool points after it, and every decision of the program."""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/e2e"
DATA = ROOT.parent / "external/scale001/out/m10e2e"
AUTH, LEDGER, WORK, ITEMS = DOCS / "m10e2e_stage3_authorization.json", DATA / "gpu_ledger_stage3.jsonl", DATA / "stage3", DATA / "stage1/items_held_out.json"
V4, LABEL, EXPERIMENT = DOCS / "stage2/selected/restore_block_stack_v4_e57ddcb1838c.py", "e2e_s3_v4", "m10_e2e"
COMPOSED = WORK / "program/v4.py"
COMPOSED_SHA = "44e3c1fc98bbb30602f69082ef37cee8eff359621d1a61bd81e28f2ea40725fc"      # the file Stage 2 scored as version 4 (stage2/uses/score012.uses.json)
PROGRAMS = {"cap_1efe54cf8c5d": "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"}
CAPS = {"launches": 1, "gpu_h": 0.6, "api_usd": 0, "model_requests": 0, "training": False, "downloads": 0}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest():
    mods = ["m10_e2e_stage3.py", "m10_e2e_toolhost.py", "m10_e2e_stage1_launch.py", "m7_library_execution.py", "scale001_m4r1_toolhost.py", "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_driver.py",
            "scale001_m4_simguard.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_sidecar.py", "scale001_m4r0_scenarios.py", "src/robot_agent/code_sandbox.py"]
    return {"stage": "e2e_stage3", "caps": CAPS, "label": LABEL, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "program_sha256": sha(V4), "composed_sha256": COMPOSED_SHA, "stored_programs": PROGRAMS,
            "items_sha256": sha(ITEMS), "protocol_sha256": {p: sha(DOCS / p) for p in ("EVALUATION.md", "STAGE3_AMENDMENT.md", "partition.json")}}


def refusal():
    import m7_library_execution as LX
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no Stage 3 authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if why := LX.grant_refusal(a.get("library_execution"), EXPERIMENT):
        return why
    if (WORK / "run.json").exists():
        return "Stage 3 runs once"
    return None


def compose():
    import m7_library_execution as LX
    import scale001_m3_coder as M3
    if why := refusal():
        sys.exit(f"{why}; nothing was written")
    text, rec = LX.compose(V4.read_text(), json.loads(AUTH.read_text())["library_execution"], EXPERIMENT, M3.static_check)
    assert rec["composed_sha256"] == COMPOSED_SHA, "not the file Stage 2 scored"
    COMPOSED.parent.mkdir(parents=True)
    COMPOSED.write_text(text)
    (WORK / "uses.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def depends():
    """Version 4 without the stored program. Static: what it takes from it. CPU: first steps on the agent's 22 situations, switched on and off."""
    import tempfile
    import m10_e2e as E
    import m7_library_execution as LX
    import scale001_m3_coder as M3
    src, stored = V4.read_text(), (ROOT / "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py").read_text()
    cls = lambda t: next(n for n in ast.parse(t).body if isinstance(n, ast.ClassDef) and n.name == "RecoveryCapability")  # noqa: E731
    methods = lambda t: {n.name for n in cls(t).body if isinstance(n, ast.FunctionDef)}  # noqa: E731
    called = {n.func.attr for n in ast.walk(cls(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    out = {"asks_for": LX.asked_for(src), "base_class": ast.unparse(cls(src).bases[0]), "inherited_and_called": sorted((methods(stored) - methods(src)) & called), "replaced": sorted(methods(stored) & methods(src)),
           "step_is_inherited": "step" in methods(stored) - methods(src)}
    grant = {"authorized": True, "authorized_by": "user (turn 54: CPU-only dependency test)", "scope": LX.SCOPE, "experiment": EXPERIMENT, "programs": PROGRAMS}
    try:
        LX.compose(src, None, EXPERIMENT, M3.static_check)
        out["without_a_grant"] = "composed"
    except LX.Refused as e:
        out["without_a_grant"] = f"refused: {e}"
    host, got = E.ToolHost(), {}
    with tempfile.TemporaryDirectory() as t:
        for off in (False, True):
            d = Path(t) / f"off{off}"
            d.mkdir()
            (d / "v4.py").write_text(LX.compose(src, grant, EXPERIMENT, M3.static_check, disabled=off)[0])
            for c in sorted(p.name for p in (E.DATA / "agent").iterdir() if p.name.startswith("case_")):
                r = host("check", program=str(d / "v4.py"), case=c, work=str(Path(t) / f"w{off}{c}"))["result"]
                got.setdefault(c, {})["off" if off else "on"] = [r.get("stage"), r.get("status"), r.get("n_actions"), (r.get("evidence") or r.get("error") or "")[-90:]]
        (Path(t) / "alone").mkdir()
        (Path(t) / "alone/v4.py").write_text(src)
        r = host("check", program=str(Path(t) / "alone/v4.py"), case="case_02", work=str(Path(t) / "walone"))["result"]
        out["source_alone"] = [r.get("stage"), str(r.get("error"))[-120:]]
    host.close()
    out.update(first_steps=got, acts_when_on=sum(v["on"][2] is not None for v in got.values()), acts_when_off=sum(v["off"][2] is not None for v in got.values()))
    return out


def run():
    why = refusal() or (None if COMPOSED.exists() and sha(COMPOSED) == COMPOSED_SHA else "the composed program is missing or different")
    if why:
        sys.exit(f"{why}; nothing was run")
    os.environ.update(M10_E2E_GPU_LEDGER=str(LEDGER), M4_ACQ_GPU_CAP_H=str(CAPS["gpu_h"]), M4_ACQ_ITEMS=str(ITEMS))
    import m10_e2e_toolhost as H
    import scale001_m4r1_toolhost as T                                # from here on, prints go to stderr
    RT, port, last = H.SCR.RT, H.SCR.ScenePort, {}

    def call(self, **req):
        r = H.S1.observed(self, **req)
        last["dir"], last["id"] = self.dir, getattr(self, "item", None)
        if req.get("op") == "step":
            with open(self.dir / "steps.jsonl", "a") as f:
                f.write(json.dumps({"id": self.item, "actions": req["actions"], "tcp": r["rt"]["tcp_pose"], "gripper": r["rt"]["gripper_measured"]}) + "\n")
        return r

    def close(self, inner=RT.CapabilityRunner.close):
        inner(self)
        with open(last["dir"] / "decisions.jsonl", "a") as f:
            f.write(json.dumps({"id": last["id"], "log": self.log}, default=str) + "\n")

    port.__init__, port.close, port.__call__, RT.CapabilityRunner.close = H.started, H.closed, call, close
    log = {"label": LABEL, "end": "interrupted"}
    (WORK / "run.json").write_text(json.dumps(log) + "\n")             # one launch, whatever happens
    r = T.score(str(COMPOSED), LABEL)
    log["end"] = "complete" if r["result"] and not r["result"]["harness_error"] else "failed"
    log["detail"] = r["detail"] or (r["result"] or {}).get("harness_error")
    (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


if __name__ == "__main__":
    f = {"manifest": manifest, "run": run, "compose": compose, "depends": depends}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__, file=sys.stdout if f is manifest else sys.stderr)
