"""ATT3-P1b minimal classical controls (remediation R-07; CPU-tested; executed only in the final round).

Two fixed, deterministic interventions that go through the SAME interface, validator, planner, checks, dispatch
and matched execution as a generated artifact. Neither is an agent artifact or a new planner: both are the deployed
host search (p1b_apply.decide) given a fixed, panel-independent output.

  K_HS  host search, no generated expansion: {"apply": true, "partial": true} and nothing else; the host searches
        over the existing candidates and targets only (accepting the best goal-preserving partial plan).
  K_HX  deterministic candidate and goal-region expansion with the agents' search budget (the interface LIMITS):
        grasp candidates on the deployed grid from a fixed enumeration (refused object first, then unsatisfied
        objects), and goal-region targets on a fixed ring inside the goal predicate; plus partial.

They run on the host (not in the sandbox) so that their outputs can be filtered with the interface's own validity
rules (p1b_interface.candidate_problems / target_problems) before validation; the validated output is then exactly
what an artifact's would be. `runner` dispatches a control by its exact code tag and every other source to the
sandbox (p1b_runner.run): the Kit's runner in the final round."""
import hashlib
import math
import time

import p1b_interface as I
import p1b_runner as RN

TAGS = {"K_HS": "# p1b host control K_HS (host search, no generated expansion)\n",
        "K_HX": "# p1b host control K_HX (deterministic candidate and goal-region expansion)\n"}
HEIGHTS_M = (0.004, 0.008, 0.006, 0.010)                                 # on the deployed grid, inside Skill A's range
TILTS_DEG = (0.0, 6.0, -6.0)
RING = ((0.0, 0.0), (0.01, 0.0), (0.0, 0.01), (-0.01, 0.0), (0.0, -0.01), (0.015, 0.0), (0.0, 0.015), (-0.015, 0.0), (0.0, -0.015))
YAWS_DEG = (0.0, 10.0, -10.0)


def artifacts():
    """The control arms as executable rows (label, code, sha256); never pinned, never selected, never fed back."""
    return [{"label": k, "code": v, "sha256": hashlib.sha256(v.encode()).hexdigest(),
             "control": True} for k, v in TAGS.items()]


def _order(view):
    """Objects in the fixed expansion order: the refused object, then the unsatisfied ones, then the rest (index)."""
    ref = (view.get("refused") or {}).get("object")
    rest = sorted(range(len(view["objects"])), key=lambda i: (i != ref, view["objects"][i]["satisfied_on_estimate"], i))
    return rest


def k_hx(view):
    L = I.LIMITS
    cands, tg = [], []
    for i in _order(view):
        o = view["objects"][i]
        axes = I.spannable_axes_deg(o)
        axes = [0.0, 45.0, 90.0, 135.0] if axes is None else axes
        have = {(round(c["axis_deg"]) % 180, c["flip"], round(c["height_m"], 3), round(c["tilt_deg"])) for c in o["candidates"] if abs(c["offset_m"]) < 1e-9}
        n = 0
        for t in TILTS_DEG:
            for h in HEIGHTS_M:
                for a in axes:
                    for f in (0, 1):
                        c = {"object": i, "axis_deg": float(a), "flip": f, "height_m": h, "tilt_deg": t}
                        if n >= L["candidates_per_object"] or len(cands) >= L["candidates"]:
                            break
                        if (round(a) % 180, f, round(h, 3), round(t)) in have or I.candidate_problems(o, c):
                            continue
                        cands.append(c)
                        n += 1
        if o["satisfied_on_estimate"]:
            continue
        gx, gy, gyaw = o["goal"]
        m = 0
        for dx, dy in RING:
            for dyaw in YAWS_DEG:
                t = {"object": i, "kind": "goal", "x": gx + dx, "y": gy + dy, "yaw": gyaw + math.radians(dyaw)}
                if m >= L["targets_per_object"] or len(tg) >= L["targets"]:
                    break
                if I.target_problems(view, t):
                    continue
                tg.append(t)
                m += 1
    return {"candidates": cands, "targets": tg}


def output(name, view):
    out = {"schema": I.OUTPUT_SCHEMA, "view_id": view["view_id"], "apply": True, "partial": True, "note": f"host control {name}"}
    if name == "K_HX":
        out.update(k_hx(view))
    return out


def runner(src, view, limits=None, defence=True, nonce=None):
    """p1b_runner.run for an artifact; the host control for a control tag (same record shape, validated output)."""
    name = next((k for k, v in TAGS.items() if src == v), None)
    if name is None:
        return RN.run(src, view, limits=limits, defence=defence, nonce=nonce)
    t0 = time.time()
    rec = {"static": [], "stdout": "", "error": None, "raw_output": None, "interface_error": None, "output": None, "stage": "host_control",
           "rpcs": 0, "control": name, "view_id": view["view_id"]}
    try:
        raw = output(name, view)
        rec["raw_output"] = raw
        rec["output"] = I.validate_output(view, raw)
        rec["stage"] = "valid"
    except I.InterfaceError as e:
        rec["interface_error"] = str(e)
    rec["seconds"] = round(time.time() - t0, 4)
    return rec
