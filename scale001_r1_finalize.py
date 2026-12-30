#!/usr/bin/env python3
"""SCALE001-M3-P1-R1 post-session pipeline (local, no API calls; .venv orchestrates, the policy-venv evaluates).
Every step follows docs/scale001/p1r1/frozen_protocol_r1.json; the P1 scorer, gate and evaluator are unchanged.

  .venv/bin/python scale001_r1_finalize.py select   <session_dir> <out_dir>   re-score every saved version on ACQUISITION, apply
                                                                             the frozen selection rule, freeze the selected file
  .venv/bin/python scale001_r1_finalize.py compare  <out_dir>                acquisition: RGB-D reference vs v3 vs selected
  .venv/bin/python scale001_r1_finalize.py dev      <out_dir>                selected version on dev_validation (rgbd, once) +
                                                                             robustness conditions + R1 diagnostics
  .venv/bin/python scale001_r1_finalize.py confirm  <out_dir>                internal_confirmation, ONLY if dev passed (adequate sample)
  .venv/bin/python scale001_r1_finalize.py register <out_dir>                lifecycle decision in traces/scale001_m3/registry"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_r1_select as SEL  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
PROTO = json.loads((ROOT / "docs/scale001/p1r1/frozen_protocol_r1.json").read_text())
REF = ROOT / "docs/scale001/p1/baselines/baseline_rgbd.py"
V3 = ROOT / PROTO["inherited"]["program"]
ROBUST = ("depth_noise", "depth_edges", "depth_holes", "head_rgbd", "rgb")
REG = ROOT / "traces/scale001_m3/registry"
PARENT = "cap_b08ea4845d47"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluate(prog, part, cond, out):
    subprocess.run([str(POLICY_PY), str(ROOT / "scale001_p1_evaluate.py"), str(prog), part, cond, str(out)], check=True, cwd=str(ROOT))
    return json.loads((Path(out) / f"eval_{part}_{cond}.json").read_text())


def diag(part, est, out):
    subprocess.run([str(POLICY_PY), str(ROOT / "scale001_r1_diag.py"), "report", part, str(est), str(out)], check=True, cwd=str(ROOT), stdout=subprocess.DEVNULL)
    return json.loads(Path(out).read_text())


def _sel(out):
    s = json.loads((Path(out) / "selection.json").read_text())
    if s["selected"] is None:
        sys.exit(f"nothing selected ({s['outcome']}); no validation is run")
    prog = Path(out) / f"selected_v{s['selected']}.py"
    if sha(prog) != s["sha256"]:
        sys.exit("the frozen selected program changed after selection; nothing was run")
    return s, prog


def cmd_select(session, out):
    import scale001_p1_coder as P1
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    progs = sorted((Path(session) / "programs").glob("v*.py"), key=lambda p: int(p.stem[1:]))
    if sha(progs[0]) != PROTO["inherited"]["sha256"] or progs[0].stem != "v3":
        sys.exit("the session's v3 is not the frozen inherited program")
    rows = []
    for p in progs:
        v = int(p.stem[1:])
        static = P1.static_check(p.read_text())
        row = {"version": v, "sha256": sha(p), "static_ok": not static, "static": static}
        if not static:
            e = evaluate(p, "acquisition", "rgbd", out / f"acq_v{v}")
            row["checks"] = {k: c["value"] for k, c in e["gate"]["checks"].items()}
        rows.append(row)
    s = SEL.select(rows)
    s["versions"] = [{k: r[k] for k in ("version", "sha256", "static_ok")} for r in rows]
    s["rule"] = PROTO["selection"]
    if s["selected"] is not None:
        src = next(p for p in progs if p.stem == f"v{s['selected']}")
        shutil.copy(src, out / f"selected_v{s['selected']}.py")
        s["sha256"] = sha(out / f"selected_v{s['selected']}.py")
    (out / "selection.json").write_text(json.dumps(s, indent=1, default=str) + "\n")
    print(json.dumps({k: s[k] for k in ("selected", "outcome")} | {"table": [(t["version"], t["eligible"], round(t["J"], 3) if t["J"] != float("inf") else None) for t in s["table"]]}, indent=1))


def cmd_compare(out):
    out = Path(out)
    s = json.loads((out / "selection.json").read_text())
    res = {}
    for name, prog in (("reference_rgbd", REF), ("v3", V3)) + (((f"v{s['selected']}", out / f"selected_v{s['selected']}.py"),) if s["selected"] else ()):
        d = out / f"compare_{name}"
        evaluate(prog, "acquisition", "rgbd", d)
        res[name] = diag("acquisition", d / "estimates_acquisition_rgbd.jsonl", d / "r1_acquisition.json")
    (out / "compare_acquisition.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    for k, r in res.items():
        print(k, json.dumps({"visible": r["visible"], "abst": r["absent_abstention"], "scene_balanced": r["diagnostics"]["scene_balanced"], "stale": {x: r["diagnostics"]["stale"][x] for x in ("runs", "items", "max_len")}}))


def cmd_dev(out):
    s, prog = _sel(out)
    d = Path(out) / "dev"
    if (d / "eval_dev_validation_rgbd.json").exists():
        sys.exit("dev_validation was already evaluated for this selection; it is evaluated once")
    e = evaluate(prog, "dev_validation", "rgbd", d)
    for c in ROBUST:
        evaluate(prog, "dev_validation", c, d)
    r = diag("dev_validation", d / "estimates_dev_validation_rgbd.jsonl", d / "r1_dev_validation.json")
    print(json.dumps({"gate_pass": e["gate"]["pass"], "sample": e["gate"]["sample"], "checks": {k: c["value"] for k, c in e["gate"]["checks"].items()}, "scene_balanced": r["diagnostics"]["scene_balanced"]}, indent=1))


def cmd_confirm(out):
    s, prog = _sel(out)
    e = json.loads((Path(out) / "dev" / "eval_dev_validation_rgbd.json").read_text())
    if not (e["gate"]["pass"] and e["gate"]["sample"] == "adequate" and e["provider_sha256"] == s["sha256"]):
        sys.exit("dev_validation did not pass with an adequate sample for the frozen selection; internal_confirmation stays untouched")
    d = Path(out) / "confirm"
    if (d / "eval_internal_confirmation_rgbd.json").exists():
        sys.exit("internal_confirmation was already evaluated; it is evaluated once")
    c = evaluate(prog, "internal_confirmation", "rgbd", d)
    diag("internal_confirmation", d / "estimates_internal_confirmation_rgbd.jsonl", d / "r1_internal_confirmation.json")
    print(json.dumps({"gate_pass": c["gate"]["pass"], "sample": c["gate"]["sample"], "checks": {k: x["value"] for k, x in c["gate"]["checks"].items()}}, indent=1))


def cmd_register(out):
    import ag_capability_deps as D
    s, prog = _sel(out)
    dev = json.loads((Path(out) / "dev" / "eval_dev_validation_rgbd.json").read_text())
    cf = Path(out) / "confirm" / "eval_internal_confirmation_rgbd.json"
    conf = json.loads(cf.read_text()) if cf.exists() else None
    dev_ok = dev["gate"]["pass"] and dev["gate"]["sample"] == "adequate"
    conf_ok = bool(conf and conf["gate"]["pass"] and conf["gate"]["sample"] == "adequate")
    val = {"gate_passed": dev_ok and conf_ok, "dev_validation": {k: c["value"] for k, c in dev["gate"]["checks"].items()} | {"pass": dev["gate"]["pass"], "note": "repair-informed"},
           "internal_confirmation": None if conf is None else {k: c["value"] for k, c in conf["gate"]["checks"].items()} | {"pass": conf["gate"]["pass"]},
           "provider_sha256": s["sha256"], "selection": s["outcome"],
           "scope": "RGB-D; tested mug family of hanging_mug only; geometric centre only (no full pose); no grasp-pose estimation, no hanging success, no cross-task transfer demonstrated"}
    applic = {"object": ["mug"], "task": ["hanging_mug"], "sensor": ["rgbd"]}
    origin = f"SCALE001-M3-P1-R1 repair session, lineage version {s['selected']} of {PARENT}"
    if dev_ok and conf_ok:
        pid = D.register_provider(REG, prog.read_text(), "localize_object", "1", "alternative", val, origin, applicability=applic, parent=PARENT)
        decision = "validated alternative (does not change the task registry's active behaviour)"
    else:
        pid = D.register_provider(REG, prog.read_text(), "localize_object", "1", "candidate", val, origin, applicability=applic, parent=PARENT)
        if dev_ok:
            decision = "candidate (exploratory): dev passed, internal confirmation failed"
        else:
            D.reject_provider(REG, pid, "failed the frozen dev_validation gate (repair-informed): " + ", ".join(k for k, c in dev["gate"]["checks"].items() if not c["ok"]))
            decision = "rejected"
    (Path(out) / "registry_decision.json").write_text(json.dumps({"provider": pid, "decision": decision, "validation": val}, indent=1) + "\n")
    print(pid, decision)


if __name__ == "__main__":
    c = sys.argv[1]
    {"select": lambda: cmd_select(sys.argv[2], sys.argv[3]), "compare": lambda: cmd_compare(sys.argv[2]), "dev": lambda: cmd_dev(sys.argv[2]),
     "confirm": lambda: cmd_confirm(sys.argv[2]), "register": lambda: cmd_register(sys.argv[2])}.get(c, lambda: sys.exit(__doc__))()
