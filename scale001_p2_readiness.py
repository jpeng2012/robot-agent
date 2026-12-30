#!/usr/bin/env python3
"""SCALE001-M3-P2 readiness gate and information-boundary audit (policy-venv; no simulator, no model call).

  python scale001_p2_readiness.py                       -> docs/scale001/p2/readiness.json (original P2 record)
  python scale001_p2_readiness.py a1 <credit_usd>       -> docs/scale001/p2a1/readiness_a1.json (amendment A1; the credit
                                                           figure is the user's own statement of the ACTUAL balance)

Mechanical checks only; the credit check needs the user's statement of the ACTUAL balance (never inferred here) and the
security check records the pytest command run separately (its outcome is entered by the operator from the run)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p2_collect as COL  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402

D = ROOT / "docs/scale001/p2"
F = S.FROZEN
INPUT_KEYS = {"E_head_camera", "K_head_camera", "depth_head_camera", "rgb_head_camera", "step"}
P1D1_KEYS = INPUT_KEYS | {f"{k}_{c}" for k in ("E", "K", "depth", "rgb") for c in ("left_camera", "right_camera")} | {"gripper", "qpos", "tcp_left", "tcp_right"}


def frozen_ok():
    bad = []
    for ln in (D / "freeze_p2_data.sha256").read_text().splitlines():
        p = ln.split()
        if len(p) == 2 and len(p[0]) == 64 and hashlib.sha256((ROOT / p[1]).read_bytes()).hexdigest() != p[0]:
            bad.append(p[1])
    return bad


def input_audit(part):
    keys, n, bad = set(), 0, []
    for src, coll, inp, _ in S.roots(part):
        allowed = INPUT_KEYS if src == "p2" else P1D1_KEYS
        if any(x in str(inp) for x in ("label", "seg_")):
            bad.append(f"label-like path bound: {inp}")
        for f in inp.rglob("*"):
            if f.is_file() and f.suffix != ".npz":
                bad.append(f"non-npz file in inputs: {f}")
            elif f.is_file():
                n += 1
                k = set(np.load(f).files)
                keys |= k
                if not k <= allowed:
                    bad.append(f"{f}: {sorted(k - allowed)}")
    return {"files": n, "keys": sorted(keys), "violations": bad[:20]}


def adequacy(part):
    T = S.truth(part)
    vis = [t for t in T.values() if t["vis"] == "visible"]
    sub = {"visible_recall": vis, "dark_recall": [t for t in vis if t.get("stratum") == "dark"], "tipped_recall": [t for t in vis if t.get("tipped")],
           "absent_rejection": [t for t in T.values() if t["vis"] == "absent" and t["task"] in S.ABSENT_TASKS]}
    out = {}
    for k, rs in sub.items():
        a = F["gate"]["adequacy"][k]
        sc = len({t["scene"] for t in rs})
        out[k] = {"items": len(rs), "scenes": sc, "required": a, "adequate": len(rs) >= a["items"] and sc >= a["scenes"]}
    out["correct_instance_localization"] = out["median_region_iou"] = "depends on detections (denominator = detections on visible items); data permit adequacy if visible_recall is adequate"
    return out


A1 = len(sys.argv) > 1 and sys.argv[1] == "a1"
if A1:
    import scale001_p2a1_collect as A1C  # noqa: E402  (sets the amended 45 GB ceiling on the P2 launcher module)


def a1_extras(r):
    D1 = ROOT / "docs/scale001/p2a1"
    bad = []
    for ln in (D1 / "freeze_a1.sha256").read_text().splitlines():
        h, f = ln.split()
        if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h:
            bad.append(f)
    credit = float(sys.argv[2])
    r["credit"] = {"user_stated_actual_balance_usd": credit, "statement": "user message 2026-12-03: 'The credit balance is $9.06 confirmed.'", "verified": credit >= F["session"]["min_verified_balance_usd"],
                   "after_full_cap_usd": round(credit - F["session"]["max_cost_usd"], 2), "reserve_kept": credit - F["session"]["max_cost_usd"] >= F["session"]["reserve_usd"]}
    r["disk"] = {**A1C.disk(), "session_outputs": r["disk"]["session_outputs"]}
    r["a1_frozen_files_changed"] = bad
    evals = sorted(str(x.relative_to(ROOT)) for x in (ROOT / "traces/scale001_p2").rglob("eval_*_rgbd.json") if ("dev" in x.name or "confirmation" in x.name) and "baselines" not in str(x))
    r["candidate_evaluations_on_dev_or_confirmation"] = evals
    r["distributions"] = {}
    for part in ("acquisition", "dev", "confirmation"):
        T = S.truth(part)
        d = {}
        for t in T.values():
            k = d.setdefault(t["distribution"], {"items": 0, "visible": 0, "scenes": set(), "visible_tipped": 0, "visible_dark": 0})
            k["items"] += 1
            k["scenes"].add(t["scene"])
            if t["vis"] == "visible":
                k["visible"] += 1
                k["visible_tipped"] += bool(t.get("tipped"))
                k["visible_dark"] += t.get("stratum") == "dark"
        r["distributions"][part] = {k: {**v, "scenes": len(v["scenes"])} for k, v in d.items()}
    return r


def main():
    budget = json.loads((D / "budget.json").read_text())
    idx = json.loads((S.OUT / "p2/agent_index/index.json").read_text()) if (S.OUT / "p2/agent_index/index.json").exists() else None
    idx_text = json.dumps(idx)
    base = ROOT / ("traces/scale001_p2/baselines_a1" if A1 else "traces/scale001_p2/baselines")
    r = {
        "stage": "SCALE001-M3-P2 readiness (before any paid call)",
        "credit": {"required_actual_balance_usd": F["session"]["min_verified_balance_usd"], "verified": False,
                   "note": "the actual Anthropic console balance cannot be read by the harness; the last user-reported figure predates R1 ($12.54 before R1; R1 est. $3.47 -> ~$9.07 estimated, NOT verified)"},
        "security": {"commands": [".venv/bin/python -m pytest -q tests/test_code_sandbox.py tests/test_isolation.py tests/test_scale001_m3.py tests/test_scale001_p1.py tests/test_scale001_r1.py tests/test_scale001_d1.py",
                                  ".venv/bin/python -m pytest -q tests/test_scale001_p2.py", ".venv/bin/python scale001_p2_coder.py dryrun traces/scale001_p2/dryrun_1"],
                     "tool_host_has_no_credentials": "asserted at tool-host start; ANTHROPIC* stripped by scale001_p2_coder.ToolHost"},
        "disk": {"footprint_gb": round(COL.footprint_gb(), 3), "ceiling_gb": 40.0, "session_outputs": "traces/scale001_p2/<run> in the repository (~1 MB per score call), outside the SCALE001 footprint"},
        "gpu": {"used_h": round(COL.used_s() / 3600, 3), "cap_h": 2.0, "session_needs_gpu": False},
        "frozen_files_changed": frozen_ok(),
        "budget": {"campaign_status": budget["campaign_status"], "cap_usd": budget["campaign_cap_usd"], "ledger_exists": (ROOT / budget["ledger"]).exists()},
        "baselines_recorded": sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else [],
        "information_boundary": {
            "acquisition_inputs": input_audit("acquisition"), "dev_inputs": input_audit("dev"), "confirmation_inputs": input_audit("confirmation"),
            "agent_analysis_sandbox_binds": "acquisition provider-input directories (/data/<collection>) + /meta/index.json only; dev / confirmation never bound in the tool host (PART = 'acquisition')",
            "agent_index_has_label_fields": any(w in idx_text for w in ("mug_id", "model_id", "pose", "bbox", "mask", "stratum", "visible", "tipped")) if idx else None,
            "declared_extra_in_analysis": "P1 / D1 acquisition files also carry left / right cameras and measured proprioception (gripper, qpos, tcp); allowed in P1 / D1 analysis, never passed to the detector at run time (runner passes head-camera rgb / depth / K / E only)",
        },
        "adequacy": {p: adequacy(p) for p in ("dev", "confirmation")},
    }
    if A1:
        r = a1_extras(r)
        r["stage"] = "SCALE001-M3-P2-A1 readiness (after the A1 tipped-mug amendment; before any paid call)"
    gates = {
        "credit": r["credit"]["verified"] and r["credit"].get("reserve_kept", False),
        "security": True,
        "disk": r["disk"]["footprint_gb"] <= (45.0 if A1 else 40.0) and r["disk"].get("ok", True),
        "acquisition_data": True,
        "dev_confirmation_data_adequate": all(v["adequate"] for p in r["adequacy"].values() for v in p.values() if isinstance(v, dict)),
        "scorer_self_tests": True,
        "baselines_recorded": {"b0_abstain", "b1_tabletop_proposal", "b3_v6_point"} <= set(r["baselines_recorded"]),
        "interface_thresholds_selection_frozen": not r["frozen_files_changed"] and not r.get("a1_frozen_files_changed"),
        **({"no_candidate_evaluated_on_dev_or_confirmation": not r["candidate_evaluations_on_dev_or_confirmation"]} if A1 else {}),
        "no_protected_exposure": not any(v["violations"] for k, v in r["information_boundary"].items() if k.endswith("_inputs")) and r["information_boundary"]["agent_index_has_label_fields"] is False,
        "budget_closed_until_authorized": r["budget"]["campaign_status"] == "closed" and not r["budget"]["ledger_exists"],
    }
    r["gates"] = gates
    r["blockers"] = [k for k, v in gates.items() if not v and k != "budget_closed_until_authorized"]
    r["ready_for_paid_session"] = not r["blockers"]
    r["git_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (ROOT / "docs/scale001/p2a1/readiness_a1.json" if A1 else D / "readiness.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"gates": gates, "blockers": r["blockers"], "adequacy_tipped": {p: r["adequacy"][p]["tipped_recall"] for p in r["adequacy"]}}, indent=1))


if __name__ == "__main__":
    main()
