"""ATT3-P1b restricted intervention interface (data only; pure Python, no numpy, no simulator, no planner import).

A generated intervention is a function `intervene(view) -> output` that runs in the bubblewrap sandbox
(`p1b_runner`). It receives a frozen JSON VIEW of the deployed decision estimate and returns a JSON OUTPUT. Nothing
else crosses the boundary: no simulator object, no planner object, no file, no network.

VIEW (built by the host from the deployed planning model, `p1b_apply.view_from_model`; never from simulator truth)
  schema, view_id, site ("refusal" | "initial_plan"), frame, objects (estimated pose, estimated geometry, goal,
  satisfied on the estimate, candidate table), obstacles (estimated), allowed area, temporary-placement grid,
  moves and steps left, the refused move (refusal site), the deployed check constants (read-only), the envelope.

OUTPUT (validated here, strictly, before anything is planned or dispatched)
  {"schema": OUTPUT_SCHEMA, "view_id": <the view's id>, "apply": bool,
   "candidates": [{"object", "axis_deg", "flip", "height_m", "tilt_deg"}],       extra grasp candidates (Type I, D6)
   "candidate_order": {"<object>": [candidate ids]},                               a permutation of that object's ids
   "targets": [{"object", "kind": "goal" | "buffer", "x", "y", "yaw"}],            extra targets (Type I, D5)
   "queue": null | [{"object", "kind", "x", "y", "yaw"}],                          an explicit sequence of existing steps
   "partial": bool,                                                                accept a goal-preserving partial plan
   "note": str}
  The host plans with the UNCHANGED deployed checks (`p1b_apply.decide`), and the deployed loop revalidates every
  move on a fresh look before dispatch. The output can only propose.

Envelope (decisions D5, D6; the trained skill ranges, pinned here and compared with the deployed modules by test):
  Skill A grasp: height 2-12 mm above the object centre, tilt within +-12 degrees, offset 0 (no offsets: the planner's
    hand model ignores the offset), the generator's own geometric validity rules (width, grip site, pad, palm).
  Skill B placement: a goal target must satisfy the AUTHORITATIVE goal predicate on the estimate (within
    REGION_RADIUS_M and PLACE_YAW_TOL_RAD of the goal; the evaluator is unchanged); a temporary placement must lie in
    the allowed area with a yaw change within Skill B's trained +-30 degrees. Every target lies in the allowed area.
"""
import hashlib
import json
import math

VIEW_SCHEMA = "att3.p1b.view.v1"
OUTPUT_SCHEMA = "att3.p1b.intervention.v1"
FRAME = "counter: x, y in metres, yaw in radians about +z"
SITES = ("refusal", "initial_plan")

# deployed constants, pinned (tests/test_m10_att3_p1b.py compares each with its module)
REGION_RADIUS_M = 0.02                    # v2_f035_skill.REGION_RADIUS_M (goal predicate)
PLACE_YAW_TOL_RAD = math.radians(15.0)    # v2_f035_skill.PLACE_YAW_TOL_RAD (goal predicate)
DEST_YAW_RAD = math.radians(30.0)         # v2_f035_skill.DEST_YAW (Skill B's trained requested yaw change)
MIN_TRANSPORT_M = 0.08                    # v2_f035_skill.MIN_TRANSPORT_M (checked by the deployed planner)
BOX = ((-0.06, 0.12), (-0.18, 0.18))      # v2_f046_worker.BOX (allowed area when the task names none)
CHECK_CONSTANTS = {"FINGER_REACH_M": 0.058, "HAND_HALF_M": 0.030, "BODY_GAP_M": 0.010, "CHAIN_MARGIN_RAD": 0.08,
                   "MIN_TRANSPORT_M": MIN_TRANSPORT_M, "MAX_MOVES": 4, "OFFICIAL_HORIZON": 750, "PRED_STEPS_PER_MOVE": 180}
SKILL_A_HEIGHT_M = (0.002, 0.012)         # v2_f028_skill.GRASP_HEIGHT_M
SKILL_A_TILT_RAD = math.radians(12.0)     # v2_f028_skill.GRASP_TILT
GEOMETRY = {"MAX_GRASP_WIDTH_M": 0.070, "PAD_HALF_M": 0.008, "MIN_SITE_HEIGHT_M": 0.022, "MIN_PAD_BELOW_TOP_M": 0.008,
            "MAX_TOP_ABOVE_SITE_M": 0.035}   # v2_f039_bench (the candidate generator's validity rules)
LIMITS = {"candidates": 16, "candidates_per_object": 8, "targets": 48, "targets_per_object": 16, "queue": 4,
          "note_chars": 500, "output_bytes": 32768}
OUTPUT_KEYS = {"schema", "view_id", "apply", "candidates", "candidate_order", "targets", "queue", "partial", "note"}
CAND_KEYS = {"object", "axis_deg", "flip", "height_m", "tilt_deg"}
TARGET_KEYS = {"object", "kind", "x", "y", "yaw"}
EPS = 1e-9

# Keys that only simulator truth, the harness, the evaluator's privileged parts or retrospective analysis produce.
# Nothing handed to an agent may contain one (assert_runtime_only); evaluator verdicts are passed only under the one
# declared key EVALUATOR_KEY in development feedback (decision D11).
PRIVILEGED_KEYS = {"truth", "true_pose", "true_extra", "true_extra_after", "truth_after", "truth_at_S", "privileged", "goals_met",
                   "goals_end", "goals_S", "goals_end_xy", "xy_err_m", "achieved_minus_intended", "pre_grasp_error", "held",
                   "wrong_object", "error", "est_error_m", "est_error_band", "size_bias_mm", "size_bias_band", "obstacle_error_m",
                   "obstacle_missed", "extra_blocks", "mechanism", "label", "strata", "B2", "truth_accepts_move",
                   "reference_executes_move", "audit", "audit_privileged", "transfer_reward", "others_moved_m",
                   "disturbed", "disturbed_max_m", "contacts", "contacts_at_S", "sim", "final_xy_err_m", "final_yaw_err_rad",
                   "first_fail", "p0", "complete_truth", "restore", "harness_aimed_at", "harness_aim_error_m"}
PRIVILEGED_PREFIXES = ("harness_", "true_", "truth", "oracle", "privileged")
EVALUATOR_KEY = "evaluator_verdict"
# The evaluator verdict (D11) is admitted only at these exact paths of a development feedback record and only with this
# exact content (remediation R-08: an allowlist, not a skipped subtree).
import re as _re  # noqa: E402
EVALUATOR_PATH = _re.compile(r"^(cases\.D\d\d\.)?repeats\.[123]$")
VERDICT_SIDES = ("artifact", "c0")

# Candidate grid (remediation R-13): generated grasp parameters must lie on the deployed generator's identity grid
# (v2_f039_bench.cand_id rounds axis and tilt to whole degrees and height to whole millimetres), so that two distinct
# physical candidates can never share an id, a joint-cache entry, an alias or an execution credit.
GRID = {"axis_deg": 1.0, "tilt_deg": 1.0, "height_m": 0.001}


class InterfaceError(ValueError):
    """A submission the interface refuses (nothing is planned or dispatched)."""


# ------------------------------------------------------------------ canonical JSON and ids
def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def view_id(view):
    return hashlib.sha256(canonical({k: v for k, v in view.items() if k != "view_id"}).encode()).hexdigest()


def seal(view):
    """The view with its id (sha256 of everything else)."""
    v = {k: x for k, x in view.items() if k != "view_id"}
    v["view_id"] = view_id(v)
    return v


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------ privileged-information guard
def verdict_ok(v):
    """The one admitted evaluator content: {"artifact": side, "c0": side}, side = {"goals_satisfied_at_end": null or
    [bool], "complete": bool}. Anything else (an extra key, a nested record, another type) is privileged."""
    if not isinstance(v, dict) or set(v) != set(VERDICT_SIDES):
        return False
    for s in v.values():
        if not isinstance(s, dict) or set(s) != {"goals_satisfied_at_end", "complete"} or not isinstance(s["complete"], bool):
            return False
        g = s["goals_satisfied_at_end"]
        if g is not None and not (isinstance(g, list) and len(g) <= 16 and all(isinstance(x, bool) for x in g)):
            return False
    return True


def privileged_paths(obj, path="", allow_evaluator=False):
    """Every path in `obj` whose key is privileged (see PRIVILEGED_KEYS). `allow_evaluator`: the evaluator verdict of
    development feedback is admitted at EVALUATOR_PATH parents only and only with the exact content of `verdict_ok`."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            p = f"{path}.{ks}" if path else ks
            if ks == EVALUATOR_KEY:
                if not (allow_evaluator and EVALUATOR_PATH.match(path or "") and verdict_ok(v)):
                    out.append(p)
                continue
            if ks in PRIVILEGED_KEYS or ks.startswith(PRIVILEGED_PREFIXES):
                out.append(p)
            else:
                out += privileged_paths(v, p, allow_evaluator)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for k, v in enumerate(obj):
            out += privileged_paths(v, f"{path}[{k}]", allow_evaluator)
    return out


def assert_runtime_only(obj, what, allow_evaluator=False):
    bad = privileged_paths(obj, allow_evaluator=allow_evaluator)
    if bad:
        raise InterfaceError(f"{what} contains privileged fields: {bad[:8]}")
    return obj


# ------------------------------------------------------------------ numbers
def _num(x, what):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise InterfaceError(f"{what}: not a number")
    try:
        x = float(x)                                                    # a huge integer overflows here
    except OverflowError:
        raise InterfaceError(f"{what}: not finite") from None
    if not math.isfinite(x):
        raise InterfaceError(f"{what}: not finite")
    return x


def _int(x, what, lo, hi):
    if isinstance(x, bool) or not isinstance(x, int) or not lo <= x <= hi:
        raise InterfaceError(f"{what}: integer in [{lo}, {hi}] required")
    return x


def _area(view):
    return view.get("area") or [list(BOX[0]), list(BOX[1])]


def inside(view, x, y):
    a = _area(view)
    return a[0][0] - EPS <= x <= a[0][1] + EPS and a[1][0] - EPS <= y <= a[1][1] + EPS


# ------------------------------------------------------------------ candidates (Skill A envelope, D6)
def spannable_axes_deg(obj):
    """Closing axes (object frame, degrees) the open hand can span, from the estimated geometry (F039's rule)."""
    h, w = obj["half_m"], GEOMETRY["MAX_GRASP_WIDTH_M"]
    if obj["shape"] == "cylinder":
        return None if 2 * h[0] <= w + EPS else []                    # None: any axis
    return [a for a, half in ((0.0, h[0]), (90.0, h[1])) if 2 * half <= w + EPS]


def candidate_problems(obj, c):
    """The generator's geometric validity rules (v2_f039_bench.local_check without the simulator-only parts, which the
    deployed joint-margin check covers) and the Skill A envelope. Empty list: valid."""
    g, h, bad = GEOMETRY, obj["half_m"], []
    if not SKILL_A_HEIGHT_M[0] - EPS <= c["height_m"] <= SKILL_A_HEIGHT_M[1] + EPS:
        bad.append(f"height {c['height_m']:.4f} m outside Skill A's trained range {SKILL_A_HEIGHT_M}")
    if abs(math.radians(c["tilt_deg"])) > SKILL_A_TILT_RAD + EPS:
        bad.append(f"tilt {c['tilt_deg']:.2f} deg outside +-12 deg")
    axes = spannable_axes_deg(obj)
    if axes is not None and not any(abs(((c["axis_deg"] - a + 90.0) % 180.0) - 90.0) < 1e-6 for a in axes):
        bad.append(f"axis {c['axis_deg']:.2f} deg is not a spannable closing axis of this box {axes}")
    if axes == []:
        bad.append("no spannable closing axis")
    if h[2] + c["height_m"] < g["MIN_SITE_HEIGHT_M"] - EPS:
        bad.append("grip site below the minimum height above the table")
    if h[2] - c["height_m"] < g["MIN_PAD_BELOW_TOP_M"] - EPS:
        bad.append("finger pad not below the object's top face")
    if h[2] - c["height_m"] > g["MAX_TOP_ABOVE_SITE_M"] + EPS:
        bad.append("object top too far above the grip site (palm)")
    return bad


# ------------------------------------------------------------------ targets (Skill B envelope, D5)
def target_problems(view, t):
    o = view["objects"][t["object"]]
    x, y, yaw = t["x"], t["y"], t["yaw"]
    bad = []
    if not inside(view, x, y):
        bad.append("target outside the allowed area")
    if t["kind"] == "goal":
        gx, gy, gyaw = o["goal"]
        if math.hypot(x - gx, y - gy) > REGION_RADIUS_M + EPS or abs(wrap(yaw - gyaw)) > PLACE_YAW_TOL_RAD + EPS:
            bad.append("goal target does not satisfy the goal predicate on the estimate (2 cm, 15 deg)")
        nominal = abs(wrap(gyaw - o["pose"][2]))
        if abs(wrap(yaw - o["pose"][2])) > max(DEST_YAW_RAD, nominal) + EPS:
            bad.append("goal target needs a larger yaw change than the deployed goal move or Skill B's trained range")
    else:
        if abs(wrap(yaw - o["pose"][2])) > DEST_YAW_RAD + EPS:
            bad.append("temporary placement yaw change outside Skill B's trained +-30 deg")
    return bad


def _target(view, t, what):
    if not isinstance(t, dict) or set(t) - TARGET_KEYS or not TARGET_KEYS <= set(t):
        raise InterfaceError(f"{what}: keys must be exactly {sorted(TARGET_KEYS)}")
    out = {"object": _int(t["object"], f"{what}.object", 0, len(view["objects"]) - 1), "kind": t["kind"],
           "x": _num(t["x"], f"{what}.x"), "y": _num(t["y"], f"{what}.y"), "yaw": _num(t["yaw"], f"{what}.yaw")}
    if out["kind"] not in ("goal", "buffer"):
        raise InterfaceError(f"{what}.kind must be 'goal' or 'buffer'")
    bad = target_problems(view, out)
    if bad:
        raise InterfaceError(f"{what}: " + "; ".join(bad))
    return out


# ------------------------------------------------------------------ the output validator
def validate_output(view, out):
    """The normalized output, or InterfaceError (any other fault in an agent's output is turned into one)."""
    try:
        return _validate_output(view, out)
    except InterfaceError:
        raise
    except Exception as e:  # noqa: BLE001  (a malformed output must never crash the host)
        raise InterfaceError(f"output refused ({type(e).__name__})") from None


def _validate_output(view, out):
    """The normalized output, or InterfaceError. Checks: schema and keys, the view id (stale proposals), object
    indices, finite numbers, the envelope, lengths, and that every candidate id named in an order exists."""
    if not isinstance(out, dict):
        raise InterfaceError("output must be a JSON object")
    try:
        size = len(canonical(out))
    except (TypeError, ValueError):
        raise InterfaceError("output is not plain JSON or holds a number that is not finite") from None
    if size > LIMITS["output_bytes"]:
        raise InterfaceError("output too large")
    extra = set(out) - OUTPUT_KEYS
    if extra:
        raise InterfaceError(f"unknown output keys {sorted(extra)}")
    if out.get("schema") != OUTPUT_SCHEMA:
        raise InterfaceError(f"schema must be {OUTPUT_SCHEMA!r}")
    if out.get("view_id") != view["view_id"]:
        raise InterfaceError("stale or foreign proposal: view_id does not match the current view")
    if not isinstance(out.get("apply"), bool):
        raise InterfaceError("apply must be true or false")
    n = len(view["objects"])
    norm = {"schema": OUTPUT_SCHEMA, "view_id": view["view_id"], "apply": out["apply"], "candidates": [], "candidate_order": {},
            "targets": [], "queue": None, "partial": False, "note": ""}
    note = out.get("note", "")
    if not isinstance(note, str) or len(note) > LIMITS["note_chars"]:
        raise InterfaceError("note must be a string of at most 500 characters")
    norm["note"] = note
    if not isinstance(out.get("partial", False), bool):
        raise InterfaceError("partial must be true or false")
    norm["partial"] = out.get("partial", False)
    cands = out.get("candidates", [])
    if not isinstance(cands, list) or len(cands) > LIMITS["candidates"]:
        raise InterfaceError(f"candidates: a list of at most {LIMITS['candidates']}")
    per = [0] * n
    for k, c in enumerate(cands):
        w = f"candidates[{k}]"
        if not isinstance(c, dict) or set(c) != CAND_KEYS:
            raise InterfaceError(f"{w}: keys must be exactly {sorted(CAND_KEYS)} (grasp offsets are not part of the envelope)")
        cc = {"object": _int(c["object"], f"{w}.object", 0, n - 1), "axis_deg": _num(c["axis_deg"], f"{w}.axis_deg"),
              "flip": _int(c["flip"], f"{w}.flip", 0, 1), "height_m": _num(c["height_m"], f"{w}.height_m"), "tilt_deg": _num(c["tilt_deg"], f"{w}.tilt_deg")}
        if not 0.0 - EPS <= cc["axis_deg"] < 180.0:
            raise InterfaceError(f"{w}.axis_deg must be in [0, 180)")
        for f, step in GRID.items():                                    # canonical: exact values on the identity grid
            k = round(cc[f] / step)
            if abs(cc[f] - k * step) > 1e-9:
                raise InterfaceError(f"{w}.{f} must lie on the deployed candidate grid (whole degrees, whole millimetres)")
            cc[f] = round(k * step, 6) if f == "height_m" else float(k)
        if cc["axis_deg"] >= 180.0:
            raise InterfaceError(f"{w}.axis_deg must be in [0, 180)")
        bad = candidate_problems(view["objects"][cc["object"]], cc)
        if bad:
            raise InterfaceError(f"{w}: " + "; ".join(bad))
        per[cc["object"]] += 1
        if per[cc["object"]] > LIMITS["candidates_per_object"]:
            raise InterfaceError(f"{w}: more than {LIMITS['candidates_per_object']} candidates for object {cc['object']}")
        norm["candidates"].append(cc)
    order = out.get("candidate_order", {})
    if not isinstance(order, dict):
        raise InterfaceError("candidate_order must be an object")
    for key, ids in order.items():
        if key not in {str(i) for i in range(n)}:
            raise InterfaceError(f"candidate_order key {key!r} is not an object index")
        have = [c["id"] for c in view["objects"][int(key)]["candidates"]]
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
            raise InterfaceError(f"candidate_order[{key}] must be a list of distinct ids")
        if not set(ids) <= set(have):
            raise InterfaceError(f"candidate_order[{key}] names ids that are not existing candidates of that object "
                                 "(generated candidates are appended after the existing ones)")
        norm["candidate_order"][key] = list(ids)
    tg = out.get("targets", [])
    if not isinstance(tg, list) or len(tg) > LIMITS["targets"]:
        raise InterfaceError(f"targets: a list of at most {LIMITS['targets']}")
    per = [0] * n
    for k, t in enumerate(tg):
        tt = _target(view, t, f"targets[{k}]")
        per[tt["object"]] += 1
        if per[tt["object"]] > LIMITS["targets_per_object"]:
            raise InterfaceError(f"targets[{k}]: more than {LIMITS['targets_per_object']} targets for object {tt['object']}")
        norm["targets"].append(tt)
    q = out.get("queue")
    if q is not None:
        if not isinstance(q, list) or not q:
            raise InterfaceError("queue must be null or a non-empty list")
        cap = min(LIMITS["queue"], int(view["moves_left"]))
        if len(q) > cap:
            raise InterfaceError(f"queue longer than the moves left ({cap}): the physical execution budget")
        norm["queue"] = [_target(view, s, f"queue[{k}]") for k, s in enumerate(q)]
    return norm


def empty_output(view, note=""):
    return {"schema": OUTPUT_SCHEMA, "view_id": view["view_id"], "apply": False, "note": note}


# ------------------------------------------------------------------ documentation shown to the agent (both conditions)
DOC = f"""Restricted intervention interface ({OUTPUT_SCHEMA}).
Write a module that defines `intervene(view)` and returns a dict. It runs in an isolated sandbox: standard library
`math` only, no files, no network, no simulator, no planner. `view` is the deployed decision estimate ({VIEW_SCHEMA}):
objects (estimated pose [x, y, yaw], estimated geometry, goal [x, y, yaw], satisfied_on_estimate, candidate table),
obstacles [x, y, radius], area, buffers (the temporary-placement grid), moves_left, steps_spent, refused (the move the
deployed controller refused at a refusal site, else null), check_constants (read-only), envelope. Frame: {FRAME}.
`view["view_id"]` is a fresh random token for each run: return it unchanged (it is not stable across runs).
Return {{"schema": "{OUTPUT_SCHEMA}", "view_id": view["view_id"], "apply": bool, ...}} with any of:
  candidates       extra grasp candidates {{object, axis_deg [0,180), flip 0|1, height_m, tilt_deg}}: height 0.002-0.012 m,
                   |tilt| <= 12 deg, box axes only along a spannable side, plus the generator's geometric rules; no offsets.
                   Values lie on the deployed grid: whole degrees (axis, tilt) and whole millimetres (height).
  candidate_order  {{"<object>": [existing ids]}}: try these first, in this order.
  targets          extra targets {{object, kind: "goal"|"buffer", x, y, yaw}}: a goal target must satisfy the goal
                   predicate on the estimate (within 0.02 m and 15 deg of the goal); a buffer target must be in the area
                   with a yaw change of at most 30 deg. All targets inside the area.
  queue            an explicit sequence of steps {{object, kind, x, y, yaw}} (same rules), at most moves_left long;
                   otherwise the host searches over the existing and your extra targets and candidates.
  partial          accept the best goal-preserving partial plan when no full plan exists.
  note             up to 500 characters.
apply=false declines (no intervention). The host plans with the UNCHANGED deployed checks (clearance, body gap,
joint margin, carry) and the deployed controller re-checks every move on a fresh look before it moves; a plan that
would leave a goal satisfied at the decision unsatisfied, or an object on a temporary placement, is refused. Outputs
that break any rule are rejected and never planned."""
