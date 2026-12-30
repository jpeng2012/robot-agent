#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_compose2, run m10c1_compose2 (user turn 43): can an agent compose capabilities into a tree?

Six isolated sessions, at most two requests each: write a tree; if the tree check rejects it, revise once from the
reasons. Order A1 A2 (peg) B1 B2 (block) C1 C2 (block, with a stored peg tree). This module never imports the evaluation
(m10_compose2_eval), and no score exists until all sessions have ended.

Stored peg tree, rule frozen before any session: the final tree of A1 if the tree check accepts it, else of A2, else the
hand-written stage 1 tree (m10_compose.PEG_TREE). Acceptance only; no case is run to choose it.

  .venv/bin/python m10_compose2.py prompts | feasibility | manifest | run"""
import hashlib
import json
import sys
import time
from pathlib import Path

import acquisition_budget_v2 as BV
import m10_comp as K
import m10_compose as M
from robot_agent import compose as C

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/compose/stage2"
OUT = ROOT.parent / "external/scale001/out/m10c1_compose2"
STAGE, RUN = "c1_compose2", "m10c1_compose2"
AUTH = DOCS / "m10c1_compose2_authorization.json"
SESSIONS = (("A1", "peg"), ("A2", "peg"), ("B1", "block"), ("B2", "block"), ("C1", "block"), ("C2", "block"))
CAPS = {"sessions": 6, "session_usd_cap": 0.3333, "api_usd_cap": 2.0, "session_requests_cap": 2, "model_requests_cap": 12, "simulator_runs_cap": 0, "gpu_h_cap": 0, "training": False, "downloads": 0}
CFG = {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 6000, "ttl": "5m", "request_timeout_s": 600, "max_requests": CAPS["model_requests_cap"]}
REASON_CHARS = 1500                              # most text a rejection sends back

SYSTEM = """You compose existing robot capabilities into one behaviour tree. You cannot run anything. A trusted runner will check your tree and later execute it in situations you are not shown.

REPLY with one JSON tree and nothing else.

NODES
{"sequence": [node, ...]}  runs the children in order; fails at the first failure.
{"fallback": [node, ...]}  tries the children in order until one succeeds; fails if all fail.
{"retry": n, "node": node}  runs the child, and up to n more times (n is 1 to 3) while it fails.
{"call": capability, "in": [names], "out": name, "accept": ["use", "doubtful"]}  runs a capability on named results and gives its result a name. "accept" may be left out and is then ["use"]; a result that is not accepted makes the call fail. "in" is left out if there are no inputs. An action has no "out" and no "accept".

NAMES
Lower-case letters, digits and _. On any path through the tree a name is given only once, and it can be read only where every way of getting there has given it. Names given inside a branch that then fails are dropped.

RESULTS
- Every result is "use" (can be relied on), "doubtful", or no answer. No answer, a crash or a malformed result makes the call fail, whatever it accepts.
- Accepting a doubtful result lets later steps work on it. It stays doubtful.
- A result is never more reliable than its inputs, with one exception: a verifier whose evidence meets its threshold can return "use" from a doubtful input, if it uses an observation that the input did not use, or if neither it nor its other inputs rest on an assumption that is in doubt.
- If the evidence misses the threshold, the verifier returns doubtful, and the values it judged are doubtful from then on and can be lifted only with a new observation.
- Repeating a step on the same observations never turns doubtful into use.
- The world can change at any time. A result then expires, unless its contract says that this kind of change is harmless. Using an expired result makes the call fail.

MOTION AND ENDING
- A trusted gate decides on every motion. An action is requested only with inputs that are "use". A refused or failed motion ends the run.
- When the tree ends without an action, that is an abstention. Abstaining is a proper outcome. Acting on a wrong value is the worst outcome. Each look moves the robot and costs time.

LIMITS
25 nodes, 8 levels, 40 calls, 2 looks, 1 action per run. A look or action beyond its limit fails."""

GOALS = {"peg": "A robot holds a peg that may be tilted in its grip. Correct the tilt, if it can be determined reliably; otherwise end without acting.",
         "block": "A robot holds a block and is to place it on a stack. Place it, if the position of the stack can be determined reliably; otherwise end without acting."}
ABOUT = {"observe_peg": "takes an image of the peg from where the camera is", "look_from_new_heading": "turns the wrist (event wrist_turn) and takes a new image of the peg", "estimate_tilt": "estimates the tilt from one image",
         "check_outline": "judges a tilt against the peg's outline in an image", "correct_tilt": "asks to correct the tilt",
         "observe_table": "takes an image of the stack from where the camera is", "look_from_other_side": "moves the camera (event camera_move) and takes a new image of the stack", "locate_stack": "estimates the stack's position from one image",
         "check_support": "judges a position against the supporting surface in an image", "two_views_agree": "judges whether two positions agree; returns the second", "place_on_stack": "asks to place the block"}
TASKS = {"peg": M.peg, "block": M.block}


def contract(c):
    """One line per capability, from its declaration."""
    s = f"- {c.name}({', '.join(c.inputs)})" + (f" -> {c.output}" if c.output else "") + f": {ABOUT[c.name]}."
    if c.motion == "task":
        return s + " Action."
    s += " Verifier; evidence needed: " + ", ".join(f"{m} {op} {t:g}" for m, (op, t) in c.requires.items()) + "." if c.verifies else " Look." if c.motion else ""
    s += "" if c.trusted else " Written by an agent, not validated: its results are doubtful at best."
    s += f" Assumes: {', '.join(sorted(c.assumptions))}." + (f" In doubt: {', '.join(sorted(c.doubts))}." if c.doubts else "")
    return s + f" Harmless: {', '.join(sorted(c.survives))}."


def registry(task):
    return TASKS[task]("reliable")[0]


def task_text(task):
    return f"GOAL\n{GOALS[task]}\n\nCAPABILITIES (kinds of input -> kind of result)\n" + "\n".join(contract(c) for c in registry(task).values())


def first_message(task, stored=None):
    if stored is None:
        return f"{task_text(task)}\n\nWrite the tree."
    return (f"{task_text(task)}\n\nFROM THE LIBRARY\nA tree stored for another task. It passed the tree check; whether it decides well is not known. Its capabilities are not available here. You may use it, change it or ignore it.\n"
            f"Its task: {GOALS['peg']}\nIts capabilities:\n" + "\n".join(contract(c) for c in registry("peg").values()) + f"\nThe tree:\n{json.dumps(stored)}\n\nWrite the tree.")


def revision(reasons):
    return "The tree check rejected your tree:\n" + "\n".join(f"- {r}" for r in reasons)[:REASON_CHARS] + "\n\nReply with a corrected tree. This is your last reply."


def tokens(*content):
    return K.content_tokens(list(content))       # m10_comp's calibrated upper estimate: 1.5 characters per token


def bound(n):
    return BV.request_bound_usd(CFG["model"], n, CFG["max_tokens"], CFG["ttl"])


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def feasibility():
    """Worst case of every session: both requests, cold cache, full output. The stored tree is bounded by its size limit below."""
    rows = {}
    for name, task in SESSIONS:
        n1 = tokens(SYSTEM, first_message(task, "x" * STORED_CHARS if name[0] == "C" else None))
        n2 = n1 + CFG["max_tokens"] + tokens("x" * (REASON_CHARS + 150))
        rows[name] = {"prompt_tokens": [n1, n2], "usd": [round(bound(n1), 4), round(bound(n2), 4)], "total": round(bound(n1) + bound(n2), 4)}
    total = round(sum(r["total"] for r in rows.values()), 4)
    return {"sessions": rows, "worst_case_usd": total, "cap_usd": CAPS["api_usd_cap"], "fits": total <= CAPS["api_usd_cap"] and all(r["total"] <= CAPS["session_usd_cap"] for r in rows.values())}


STORED_CHARS = 2500                              # a larger accepted tree is not eligible to be stored


def select_stored(finals):
    """(tree, provenance) by the frozen rule. finals: {"A1": record, "A2": record}."""
    for name in ("A1", "A2"):
        t = finals.get(name, {}).get("tree")
        if t is not None and len(json.dumps(t)) <= STORED_CHARS:
            return t, {"origin": "agent-generated", "session": name, "rule": "first of A1, A2 whose final tree the tree check accepts", "status": "candidate, not validated"}
    return M.PEG_TREE, {"origin": "hand-written (stage 1, m10_compose.PEG_TREE)", "session": None, "rule": "fallback: neither A1 nor A2 has an accepted tree", "status": "candidate, not validated"}


def session(name, task, step, out, stored=None):
    """step(system, messages, tools, plan) -> provider response (real: metered; tests: a mock)."""
    reg, messages = registry(task), [{"role": "user", "content": [{"type": "text", "text": first_message(task, stored)}]}]
    rec = {"session": name, "task": task, "stored_tree_offered": stored is not None, "requests": [], "tree": None, "tree_text": None, "end": None, "cost_usd": 0.0, "billing_halt": False, "messages": messages}
    toks = tokens(SYSTEM, messages[0]["content"][0]["text"])
    try:
        for n in range(1, CAPS["session_requests_cap"] + 1):
            plan = {"max_tokens": CFG["max_tokens"], "ttl": CFG["ttl"], "bound_usd": round(bound(toks), 6), "est_prompt_tokens": toks}
            if rec["cost_usd"] + plan["bound_usd"] > CAPS["session_usd_cap"]:
                rec["end"] = "budget: the next request's bound does not fit"
                break
            req = {"n": n, "t_start": round(time.time(), 3), "plan": plan}
            rec["requests"].append(req)
            try:
                r = step(SYSTEM, messages, [], plan)
            except Exception as e:
                refused = type(e).__name__ == "Refused"
                rec["cost_usd"] += 0 if refused else plan["bound_usd"]
                req["error"] = type(e).__name__
                rec["end"] = "the meter refused; nothing was sent" if refused else f"provider failure ({type(e).__name__}), charged at its bound"
                break
            u = r.usage.model_dump()
            cost, why = BV.usage_cost_v2(CFG["model"], u)
            rec["cost_usd"] += plan["bound_usd"] if cost is None else cost
            billed = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            text = "".join(b.text for b in r.content if b.type == "text")
            tree, reasons = C.parse_tree(text, reg)
            if tree is None and r.stop_reason == "max_tokens":
                reasons = ["your reply was cut off at the output limit", *reasons]
            req.update({"stop_reason": r.stop_reason, "usage": u, "charged_usd": cost, "unpriced": why, "billed_prompt_tokens": billed, "above_token_estimate": billed > toks, "seconds": round(time.time() - req["t_start"], 1),
                        "text": text, "accepted": tree is not None, "reasons": reasons})
            if cost is None or cost > plan["bound_usd"] + 1e-9:
                rec["end"], rec["billing_halt"] = "billing halt: unpriced usage or a charge above its bound", True
                break
            if tree is not None:
                m = C.FENCE.match(text.strip())
                rec["tree_text"] = m.group(1).strip() if m else text.strip()
                rec["tree"], rec["end"] = json.loads(rec["tree_text"]), f"accepted at request {n}"
                break
            if r.stop_reason == "refusal" or not r.content:
                rec["end"] = f"model stopped ({r.stop_reason})"
                break
            say = revision(reasons)
            messages += [{"role": "assistant", "content": r.content}, {"role": "user", "content": [{"type": "text", "text": say}]}]
            toks = billed + u["output_tokens"] + tokens(say)
        rec["end"] = rec["end"] or "rejected twice"
    finally:
        rec["cost_usd"] = round(rec["cost_usd"], 6)
        rec["messages"] = [{"role": m["role"], "content": [b if isinstance(b, dict) else {"type": b.type, "text": getattr(b, "text", None)} for b in m["content"]]} for m in messages]
        (Path(out) / f"session_{name}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


# ------------------------------------------------------------------ manifest, authorization, run

def manifest():
    mods = ["m10_compose2.py", "m10_compose2_eval.py", "m10_compose.py", "src/robot_agent/compose.py", "src/robot_agent/plan_check.py", "src/robot_agent/proposals.py", "m10_comp.py", "m10_c1.py", "m8_meter.py",
            "acquisition_harness_v2.py", "acquisition_budget_v2.py"]
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: sha((ROOT / m).read_bytes()) for m in mods}, "protocol_sha256": sha((DOCS / "PROTOCOL.md").read_bytes()), "system_sha256": sha(SYSTEM),
                                  "first_messages_sha256": {t: sha(first_message(t)) for t in TASKS}, "reuse_message_sha256_with_the_stage1_tree": sha(first_message("block", M.PEG_TREE)),
                                  "sessions": SESSIONS, "cfg": CFG, "caps": CAPS, "feasibility": feasibility()}))


def authorization_refusal(a):
    bad = [k for k, v in {**CAPS, "stage": STAGE, "run": RUN, "promotion_eligible": False, "launch_manifest": manifest()}.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    return bad + ([] if feasibility()["fits"] else ["the worst case does not fit the ceiling"])


def run(transport=None):
    """The paid experiment, once. transport is for the CPU tests; the command line passes none."""
    import acquisition_harness_v2 as H
    import m10_c1
    import m8_meter as MT
    if not AUTH.exists():
        sys.exit("no c1_compose2 authorization record; nothing was run")
    a, d = json.loads(AUTH.read_text()), OUT / RUN
    if bad := authorization_refusal(a):
        sys.exit(f"no valid c1_compose2 authorization ({'; '.join(bad)}); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    d.mkdir(parents=True)
    (d / "launch_manifest.json").write_text(json.dumps(a["launch_manifest"], indent=1) + "\n")
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": a["authorized_by"], "api_usd": CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    step = m10_c1.acq_step(meter, CFG, transport or H.claude_step_v2(CFG, d / "provider_log.jsonl"))
    recs, end, stored, prov = {}, "complete", None, None
    try:
        for name, task in SESSIONS:
            if name[0] == "C" and stored is None:
                stored, prov = select_stored(recs)
                (d / "stored_tree.json").write_text(json.dumps({"provenance": prov, "sha256": sha(json.dumps(stored)), "tree": stored, "promotion_eligible": False}, indent=1) + "\n")
            recs[name] = session(name, task, step, d, stored if name[0] == "C" else None)
            print(f"{name}: {recs[name]['end']}; ${recs[name]['cost_usd']:.4f}", flush=True)
            if recs[name]["billing_halt"]:
                end = "billing halt"
                break
    except BaseException as e:
        end = f"interrupted ({type(e).__name__})"
        raise
    finally:
        out = {"stage": STAGE, "run": RUN, "end": end, "promotion_eligible": False, "stored_tree": prov, "sessions": {k: {"end": r["end"], "cost_usd": r["cost_usd"], "requests": len(r["requests"])} for k, r in recs.items()},
               "api_meter_total": meter.since(0), "api_meter_head": meter.head()}
        (d / "run_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def prompts():
    return "\n\n=====\n\n".join([SYSTEM, first_message("peg"), first_message("block"), first_message("block", M.PEG_TREE)])


if __name__ == "__main__":
    f = {"prompts": prompts, "manifest": manifest, "feasibility": feasibility, "run": run}.get((sys.argv[1:] or [""])[0])
    o = f() if f else __doc__
    print(o if isinstance(o, str) else json.dumps(o, indent=1, default=str))
