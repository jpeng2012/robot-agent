#!/usr/bin/env python3
"""PER004: what a provider program is shown, per condition. Harness side, pure Python; the programs are not changed.

  G0    the privileged features of the frozen server, as acquired
  G0v   privileged, with the shank on its VISIBLE physical axis: both end points of the declared axis translated by
        VISIBLE_MINUS_DECLARED_M (docs/per002/shank_axis_investigation.json: the centroid line of the visible straight
        arm minus the declared feature axis, in world coordinates; the level-1 hook is fixed, so one constant vector)
  G1    ring and shank from the sensors, estimated afresh at every observation (per004_sense, mode G1)
  G2    G1 with the shank served from the T2 cache (mode G2)
  G1k, G2k  the same with the ring's thickness and the rod's radius DECLARED (secondary, reported separately)

Every feature entry carries identity, validity, basis, source and age in every condition. In G1 and G2 a feature
without a valid estimate has NO geometry keys: nothing is substituted, so a program that needs it cannot compute an
action from it, and the episode is then ended and classified as perception-unavailable. There is no retry and no
fallback in any condition.

Identical in every condition (matched arms): the evaluator's geometric outputs in goal_feedback (encloses, offset,
clearance, distance) are WITHHELD; the wrench's pose, the object queries, goal_met and done are RETAINED and are oracle
information. The true observation, the sensor record and the feature errors go to a harness-side trace that no program
and no perception code reads."""
import copy
import json
import math

CONDITIONS = {"G0": ("off", False), "G0v": ("off", False), "G1": ("G1", False), "G2": ("G2", False), "G1k": ("G1", True), "G2k": ("G2", True)}
WITHHELD = ("encloses", "offset", "clearance", "distance")
RETAINED_ORACLE = ("objects[wrench_1] pose", "query_obb, query_grasp_candidates, query_grasp", "goal_met, done", "entity masks", "camera calibration")
VISIBLE_MINUS_DECLARED_M = (0.000008, -0.000003, -0.001721)
STATUS_KEYS = ("identity", "valid", "basis", "source", "age")


def _privileged(ref, f, basis):
    return {**f, "identity": ref, "valid": True, "basis": basis, "source": {"estimator": None, "origin": "simulator feature query (oracle)"}, "age": 0}


def view(obs, condition):
    """(observation shown to the program, names of unavailable features, perception fault or None). The input is not changed."""
    o = copy.deepcopy(obs)
    sensor = o.pop("per004", None) or {}
    if "goal_feedback" in o:
        o["goal_feedback"] = {k: v for k, v in o["goal_feedback"].items() if k.split(".")[-1] not in WITHHELD}
    feats, missing = o.get("features") or {}, []
    if condition in ("G0", "G0v"):
        for ref, f in feats.items():
            if condition == "G0v" and "axis" in f:
                f = {**f, "axis": [[round(c + d, 6) for c, d in zip(p, VISIBLE_MINUS_DECLARED_M)] for p in f["axis"]]}
                feats[ref] = _privileged(ref, f, "privileged, moved to the visible physical axis")
            else:
                feats[ref] = _privileged(ref, f, "privileged")
        return o, missing, None
    if CONDITIONS[condition][0] != sensor.get("mode") or "error" in sensor:
        return o, list(feats), sensor.get("error") or f"the server's perception mode is {sensor.get('mode')!r}, not {CONDITIONS[condition][0]!r}"
    for ref in list(feats):
        s = (sensor.get("features") or {}).get(ref)
        if s is not None and s.get("valid") and s.get("geometry"):
            feats[ref] = {**s["geometry"], "identity": ref, "valid": True, "basis": s["basis"], "source": s["source"], "age": s["age"]}
        else:
            feats[ref] = {"identity": ref, "valid": False, "available": False, "basis": None, "source": None, "age": None,
                          "unavailable_because": (s or {}).get("unavailable_because", "no sensor estimate exists for this feature")}
            missing.append(ref)
    return o, missing, None


def _d(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def feature_errors(true_feats, shown_feats):
    """DIAGNOSTICS ONLY (harness-side trace): errors of what the program was shown against simulator truth, in mm and degrees.
    The shank is compared with the declared axis and with the visible one; the declared axis lists the free end first."""
    out = {}
    for ref, t in (true_feats or {}).items():
        s = (shown_feats or {}).get(ref) or {}
        if "center" in t and "center" in s:
            e = [a - b for a, b in zip(s["center"], t["center"])]
            n = t.get("normal") or [0.0, 0.0, 1.0]
            along = sum(a * b for a, b in zip(e, n))
            out[ref] = {"center_mm": round(_d(s["center"], t["center"]) * 1e3, 3), "along_normal_mm": round(along * 1e3, 3), "world_z_mm": round(e[2] * 1e3, 3)}
        if "axis" in t and "axis" in s:
            tip_d, far_d = t["axis"]
            tip_v = [c + d for c, d in zip(tip_d, VISIBLE_MINUS_DECLARED_M)]
            u_t, u_s = [b - a for a, b in zip(tip_d, far_d)], [b - a for a, b in zip(s["axis"][0], s["axis"][1])]
            c = abs(sum(a * b for a, b in zip(u_t, u_s))) / ((_d(u_t, [0, 0, 0]) * _d(u_s, [0, 0, 0])) or 1.0)
            lt = _d(u_t, [0, 0, 0])
            along = sum((a - b) * u for a, b, u in zip(s["axis"][0], tip_v, u_t)) / lt
            out[ref] = {"tip_to_visible_mm": round(_d(s["axis"][0], tip_v) * 1e3, 3), "tip_to_declared_mm": round(_d(s["axis"][0], tip_d) * 1e3, 3), "tip_along_axis_mm": round(along * 1e3, 3),
                        "tip_world_z_to_visible_mm": round((s["axis"][0][2] - tip_v[2]) * 1e3, 3), "axis_angle_deg": round(math.degrees(math.acos(min(1.0, c))), 3)}
    return out


class Adapter:
    """A skill server as one episode's program sees it under one condition. Writes the harness-side trace."""

    def __init__(self, server, trace, condition):
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.s, self.trace, self.condition, self.tag = server, trace, condition, {}
        self.seed, self.k, self.missing, self.fault, self.first_missing = None, 0, [], None, None

    @property
    def calls(self):
        return self.s.calls

    def call(self, cmd, **kw):
        r = self.s.call(cmd, **kw)
        if "error" in r:
            return r
        if cmd == "reset":
            self.seed, self.k, self.missing, self.fault, self.first_missing = kw["seed"], 0, [], None, None
        obs = r if cmd in ("reset", "observe") else r.get("observation")
        if not (isinstance(obs, dict) and "objects" in obs):
            return r
        seen, self.missing, fault = view(obs, self.condition)
        if self.missing and self.first_missing is None:
            self.first_missing = {"k": self.k, "features": list(self.missing)}
        self.trace.write(json.dumps({**self.tag, "condition": self.condition, "seed": self.seed, "k": self.k, "cmd": cmd, "action": kw.get("action"), "status": r.get("status"), "steps": r.get("steps"), "wall_s": r.get("wall_s"),
                                     "shown_features": seen.get("features"), "shown": seen, "result": r.get("result"), "unavailable": self.missing, "sensor": obs.get("per004"), "errors": feature_errors(obs.get("features"), seen.get("features")),
                                     "true": {x: obs.get(x) for x in ("objects", "features", "goal_feedback", "goal_met", "steps_used", "stale")}}) + "\n")
        self.trace.flush()
        self.k += 1
        if fault:
            self.fault = fault
            return {"error": "perception fault: " + str(fault)[:200]}
        return seen if cmd in ("reset", "observe") else {**r, "observation": seen}


def classify(row, missing_now, first_missing, fault):
    """One failure category per episode, from the episode record and what the adapter saw. No program knowledge is used:
    a program that fails on an observation in which a feature is unavailable is counted as perception-unavailable."""
    if row.get("success"):
        return "success"
    end = row.get("end") or ""
    if fault or end.startswith("infrastructure"):
        return "infrastructure or perception fault"
    if end == "program error":
        return "perception unavailable" if missing_now else "program error"
    if end.startswith("program stopped"):
        return "provider stopped without the goal" + (" (a feature was unavailable earlier)" if first_missing else "")
    return end + (" (a feature was unavailable earlier)" if first_missing else "")
