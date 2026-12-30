#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_compose3, run m10c1_compose3 (revision 2): does behavioural feedback improve an agent's tree?
PROPOSED, NOT AUTHORIZED: run() needs the user's written record. Protocol: docs/scale001/m10/c1/compose/stage3/PROTOCOL.md.

Every session is the shared acquisition loop with the tree backend (m10_tree). Four pairs; both sessions of a pair start
from the same stage 2 tree and differ only in whether the result of a saved version contains the report. The evaluation
(m10_compose3_eval) is never imported here. Revision 1 (its own session loop, never run): commit 19997bf.

  .venv/bin/python m10_compose3.py feasibility | manifest | run        (prints to stderr: the shared coder modules redirect stdout)"""
import json
import sys
from pathlib import Path

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import m10_compose2 as S
import m10_tree as T

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/compose/stage3"
OUT = ROOT.parent / "external/scale001/out/m10c1_compose3"
STAGE, RUN = "c1_compose3", "m10c1_compose3"
AUTH = DOCS / "m10c1_compose3_authorization.json"
ARMS = ("feedback", "control")
PAIRS = (("A1", "peg", ARMS), ("B1", "block", ARMS[::-1]), ("A2", "peg", ARMS[::-1]), ("B2", "block", ARMS))      # named after the stage 2 session that wrote the starting tree
SESSIONS = tuple((p, task, arm) for p, task, order in PAIRS for arm in order)
CFG = {**T.CFG, "max_requests": 24}
CAPS = {"sessions": 8, "session_usd_cap": T.CFG["max_cost_usd"], "session_requests_cap": T.CFG["max_turns"] - 1, "api_usd_cap": 2.8, "model_requests_cap": CFG["max_requests"], "simulator_runs_cap": 0, "gpu_h_cap": 0,
        "training": False, "downloads": 0}


def start(pair):
    return json.loads((S.DOCS / f"run/session_{pair}.json").read_text())["tree_text"]


def feasibility():
    """The caps are hard: the loop never sends a request whose cold bound does not fit the session cap. `ordinary`: the dearest
    stage 2 request twice, then the cold bound of a third. Full-length replies: docs/scale001/m10/c1/compose/stage3/BUDGET_CHECK.md."""
    n = BV.tokens_for_chars(8000 + 3 * T.AS.FEEDBACK_CHARS) + 2 * 2000
    third = BV.request_bound_usd(CFG["model"], n, CFG["max_tokens"], T.TreeSession.V2_TTL)
    total = round(len(SESSIONS) * CFG["max_cost_usd"], 4)
    return {"worst_case_usd": total, "cap_usd": CAPS["api_usd_cap"], "ordinary_session_usd": round(2 * 0.0389 + third, 4), "session_cap_usd": CFG["max_cost_usd"],
            "fits": total <= CAPS["api_usd_cap"] and 2 * 0.0389 + third <= CFG["max_cost_usd"] and len(SESSIONS) * CAPS["session_requests_cap"] <= CAPS["model_requests_cap"]}


def manifest():
    mods = ["m10_compose3.py", "m10_compose3_eval.py", "m10_tree.py", "m10_compose2.py", "m10_compose.py", "src/robot_agent/compose.py", "src/robot_agent/compose_feedback.py", "src/robot_agent/plan_check.py", "src/robot_agent/proposals.py",
            "acquisition_autoscore.py", "acquisition_harness_v2.py", "acquisition_budget_v2.py", "scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m3_coder.py", "ag001_coder.py", "m10_comp.py", "m10_c1.py", "m8_meter.py"]
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: S.sha((ROOT / m).read_bytes()) for m in mods}, "protocol_sha256": S.sha((DOCS / "PROTOCOL.md").read_bytes()),
                                  "prompt_parts_sha256": {"head": S.sha(T.HEAD + T.SEED), "body": S.sha(T.BODY), "tools": S.sha(json.dumps(T.TOOLS)), **{t: S.sha(S.task_text(t)) for t in S.TASKS}},
                                  "starting_trees_sha256": {p: S.sha(start(p)) for p, _, _ in PAIRS}, "sessions": SESSIONS, "cfg": CFG, "caps": CAPS, "feasibility": feasibility()}))


def session(name, d, step):
    pair, task, arm = next(x for x in SESSIONS if f"{x[0]}_{x[2]}" == name)
    return T.TreeSession(d, task, step, seed=start(pair), withhold=arm == "control", **T.CFG)


def names():
    return [f"{p}_{a}" for p, _, a in SESSIONS]


def authorization_refusal(a, x=None):
    x = x or sys.modules[__name__]
    bad = [k for k, v in {**x.CAPS, "stage": x.STAGE, "run": x.RUN, "promotion_eligible": False, "launch_manifest": x.manifest()}.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    return bad + ([] if x.feasibility()["fits"] else ["the worst case does not fit the ceiling"])


def checked(meter, log, s, mark, seen):
    """acquisition_harness_v2.reconcile for one session. The saving of a starting tree was not a model request."""
    v2 = json.loads((s.dir / "v2_record.json").read_text())
    v2["requests"] = v2["requests"][bool(s.seed):]
    return AH.reconcile(meter, log, v2, mark, seen, s.cfg["max_tokens"], s.cfg["model"])


def deterministic(e):
    """Would the next session fail the same way? Rejected by the provider as a bad request (4xx other than timeout, conflict or
    rate limit), or not a request that could be built. Anything else (connection, rate limit, server) may pass."""
    code = getattr(e, "status_code", None)
    return 400 <= code < 500 and code not in (408, 409, 429) if isinstance(code, int) else isinstance(e, (TypeError, ValueError, AttributeError, KeyError))


def run(transport=None, x=None):
    """A paid experiment, once. transport is for the CPU tests; the command line passes none. x: the stage (a module with the
    names used below; m10_reuse is another), this one by default."""
    x = x or sys.modules[__name__]
    import m10_c1
    import m8_meter as MT
    if not x.AUTH.exists():
        sys.exit(f"no {x.STAGE} authorization record; nothing was run")
    a, d = json.loads(x.AUTH.read_text()), x.OUT / x.RUN
    if bad := authorization_refusal(a, x):
        sys.exit(f"no valid {x.STAGE} authorization ({'; '.join(bad)}); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    d.mkdir(parents=True)
    (d / "launch_manifest.json").write_text(json.dumps(a["launch_manifest"], indent=1) + "\n")
    log = d / "provider_log.jsonl"
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": a["authorized_by"], "api_usd": x.CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    step = m10_c1.acq_step(meter, x.CFG, transport or AH.claude_step_v2(x.CFG, log))
    recs, end = {}, "complete"
    try:
        for name in x.names():
            mark, seen = len(MT.read(meter.path)[0]), len(log.read_text().splitlines()) if log.exists() else 0
            s = x.session(name, d / name, step)
            try:
                r = s.autonomous()
                recs[name] = {"end": r["end"], "valid": r["valid"], "cost_usd": r["cost_usd"]}
                fault = None
            except Exception as e:                                 # a provider failure, charged at its bound; not repeated
                recs[name] = {"end": f"failed ({type(e).__name__})", "valid": False, "cost_usd": None}
                fault = e
            recs[name]["reconciliation"] = checked(meter, log, s, mark, seen)
            print(f"{name}: {recs[name]['end']}", flush=True)
            if not recs[name]["reconciliation"]["ok"]:
                end = "stopped: the accounts of a session do not reconcile"
                break
            if fault is not None and deterministic(fault):
                end = f"stopped: {name} failed in a way that would repeat ({type(fault).__name__})"
                break
    except BaseException as e:
        end = f"interrupted ({type(e).__name__})"
        raise
    finally:
        out = {"stage": x.STAGE, "run": x.RUN, "end": end, "promotion_eligible": False, "sessions": recs, "api_meter_total": meter.since(0), "api_meter_head": meter.head()}
        (d / "run_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    f = {"feasibility": feasibility, "manifest": manifest, "run": run}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1, default=str) if f else __doc__)
