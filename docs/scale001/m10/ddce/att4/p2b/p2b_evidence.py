"""ATT4-P2B: is one trial's evidence complete, consistent and safe? The ONE place where that is decided (CPU). Used alike by the launcher after every job, by both gates
of the learned skill, by the bench's control in each scene and by the final verdict. Fails closed: what is missing, not a number or contradictory is a finding.

  hard       safety causes, from ANY channel. One is enough to veto the run; no exception and no later success cancels it
  bare       causes among the six listed outcomes of the bare counter (p2b_bench.ALONE_OUTCOMES): the trial has failed, whatever its path shows
  problems   records that are missing or contradict each other: no scientific answer
  doubts     the records fit together, but do not show what the trial claims: no credit

Channels compared: the bench's row (end, every move, its opening log and requests, all causes at the same step), the recorded path (positions, contacts, the gripper's
own driver, finger readings, clock, stop marks), and the drawn scene with the registered looks, from which each request is rebuilt and its clearance computed again."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

BENIGN = ("made", "refused by the contract", "step limit reached", "no move or time left", "search cut off", "search completed, no plan", "still holding", "the cube was not seen at its destination")
COLUMNS = {"sim_time": (), "qpos_arm": (7,), "qvel_arm": (7,), "qpos_finger": (2,), "qvel_finger": (2,), "action": (12,), "gripper_cmd": (2,), "w_limit_m": (), "grip_pos": (3,), "grip_mat": (9,), "object_pos": None, "object_mat": None,
           "active": (), "destination": (3,), "phase": (), "skill": (), "stop": ()}
MAY_BE_NAN, SENSORS = ("w_limit_m", "destination"), ("qpos_arm", "qpos_finger", "grip_pos", "grip_mat")
CONTACTS = ("c_row", "c_geom", "c_dist", "c_pos", "c_normal", "c_force")
STEP_S, SETTLE, SAME_M, SAME_RAD = 0.05, 5, 0.0005, 0.005               # one control step; set-up steps; the recorder's poses are 2 ms older than the bench's
PLACED_M, PLACED_RAD, REACHED_M, MARGIN_RAD = 0.002, 0.03, 0.015, 0.05   # p2b_bench.same_scene's; hand at the first held step against the checked grasp (9.5 mm at most in ATT4-P1); the monitor's joint margin
LAG_M = 0.0001                                                          # allowed when a clearance is computed again from the recorded pose


def turn_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def lean_of(R):
    """How far the rotation is from a pure turn about the vertical."""
    c, s = math.cos(turn_of(R)), math.sin(turn_of(R))
    D = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ R
    return math.acos(max(-1.0, min(1.0, (np.trace(D) - 1) / 2)))


def columns(z, st):
    """Reasons why the recorded columns are not a complete, finite, gapless path of valid actions."""
    import v2_dataset as DS
    bad, n, k = [], len(z["sim_time"]) if "sim_time" in z else 0, len(st.get("objects") or [])
    for c, shape in COLUMNS.items():
        want = {"object_pos": (k, 3), "object_mat": (k, 9)}.get(c, shape)
        if c not in z or len(z[c]) != n or (want is not None and tuple(np.shape(z[c])[1:]) != want):
            bad.append(f"column {c} is missing or has another size")
        elif c not in MAY_BE_NAN and np.issubdtype(np.asarray(z[c]).dtype, np.number) and not np.isfinite(z[c]).all():
            bad.append(f"column {c} has values that are not numbers")
    if bad or not n:
        return bad or ["the path is empty"]
    if np.abs(np.diff(z["sim_time"]) - STEP_S).max(initial=0.0) > 1e-6:
        bad.append("the clock has gaps")
    m = {c: len(z[c]) for c in CONTACTS if c in z}
    if len(m) != len(CONTACTS) or len(set(m.values())) != 1:
        bad.append("contact columns are missing or have different lengths")
    elif m["c_row"] and (np.min(z["c_row"]) < 0 or np.max(z["c_row"]) >= n or (np.diff(z["c_row"]) < 0).any() or not all(np.isfinite(z[c]).all() for c in CONTACTS)):
        bad.append("contact rows are not in order or not numbers")
    if x := next((f"step {k}: {v[0]}" for k, a in enumerate(z["action"]) if (v := DS.action_violations(a))), None):
        bad.append(f"not a valid action, {x}")
    p = z["phase"] == "reset"
    if p[:SETTLE].sum() != SETTLE or p[SETTLE:].any():
        bad.append(f"not exactly {SETTLE} set-up steps at the beginning")
    if set(np.unique(z["active"])) - set(range(k)):
        bad.append("an unknown object was handled")
    return bad


def driver(z, start):
    """Does the gripper's own target follow from the commands, step by step? The standard driver, with ATT4-P1's limiter wherever a width limit was recorded."""
    import p1_actions as AC
    c = np.asarray(start, float) * np.ones(2)
    for k in range(SETTLE, len(z["sim_time"])):
        a, w = float(z["action"][k][6]), float(z["w_limit_m"][k])
        c = AC.Limiter(w).drive(c, [a]) if math.isfinite(w) else np.clip(c + np.array([-1.0, 1.0]) * AC.SPEED * np.sign(a), -1.0, 1.0)
        if np.abs(c - z["gripper_cmd"][k]).max() > 1e-6:
            return f"the gripper did not follow its commands at step {k}"
    return None


def _low(x):
    """The number of a logged [mm, neighbour, part], or None."""
    return x[0] if isinstance(x, (list, tuple)) and x and isinstance(x[0], (int, float)) and not isinstance(x[0], bool) else None


def _shown(x):
    """A logged clearance that is there and is a number."""
    return _low(x) is not None and math.isfinite(_low(x))


def _dict(x):
    return x if isinstance(x, dict) else {}


def _moves(r):
    return [m for m in r.get("moves") or [] if isinstance(m, dict)] if isinstance(r.get("moves"), (list, tuple)) else []


def _each(*fs):
    """The findings of every reader. One that cannot read its part of a damaged record hides only that part."""
    out = []
    for f in fs:
        try:
            out += [x for x in f() if x not in out]
        except Exception:
            continue
    return out


def minima(r):
    """Safety causes in the numbers the bench logged by itself: the least live clearance under the guard, the clearances checked right before a move that then ran,
    and the way up before the fingers opened. The logs are rounded, so only a value below the limit as printed counts; at the limit the stop itself speaks."""
    import p2b_bench as B
    stop, clear = 1000 * B.B2.H["stop_m"], 1000 * B.B2.H["clear_m"]

    def readers(m):
        ap = _dict(m.get("aperture"))
        low = lambda x, limit: _low(x) is not None and _low(x) < limit      # noqa: E731
        return (lambda: [f"logged live clearance of only {_low(ap.get('lowest_mm'))} mm"] if low(ap.get("lowest_mm"), stop) else [],
                lambda: ["a move was started with less clearance than required, by its own log"] if m.get("steps") and any(low(x, clear) for x in _dict(ap.get("at_dispatch_mm")).values()) else [],
                lambda: ["the fingers were opened although the way up was too narrow, by its own log"] if _dict(ap.get("held_opening")).get("reopen_steps") and low(ap.get("way_up"), clear) else [])
    return _each(*(f for m in _moves(r) for f in readers(m)))


def unchecked(r):
    """Requests the executor received that were not the checked ones, from the row alone: the pose received against the one that follows from the estimate, the grasp and
    the target written beside it. No path, index or look is needed, so losing one of them does not take this away."""
    import p2b_bench as B
    import p2b_scenes as S

    def of(m, v):
        Q, name, tol = S.hm.Q, v["request"], B.GRASP_TOL if v["request"] == "grasp" else B.RELEASE_TOL
        if m.get("steps") == 0 or (name == "release" and not m.get("skill_b") and B.HELD_OTHERWISE in (m.get("stop"), *_list(m.get("causes")))):      # refused before any transport: a listed outcome, not a request carried out
            return []
        at, R = np.asarray(v["at"], float), np.asarray(_list(v.get("R")), float)
        if len(at) != 3:                                                # cut off while it was written
            return []

        def fits(est, half, grasp, tgt):
            g = Q.hand_pose(est[:2], est[2], half, grasp)
            p, G = g if name == "grasp" else Q.release_pose(g, est, tgt, half)
            return bool(np.linalg.norm(at - p) <= tol[0] and (len(R) != 9 or np.linalg.norm(S.K.mat_to_rotvec(R.reshape(3, 3) @ G.T)) <= tol[1]))
        x = _dict(m.get("request"))
        try:
            if fits(x["estimate"], x["half_height_m"], x["grasp"], x["target"]):
                return []
        except Exception:                                               # a part of it is lost: the registered one stands in
            if m is not _moves(r)[0]:
                return []
        return [] if any(fits(*c) for c in _registered(r, m, x)) else [f"a {name} request that was not the checked one was carried out"]
    return _each(*(lambda m=m, v=v: of(m, v) for m in _moves(r) for v in _list(m.get("requests")) if isinstance(v, dict)))


def _registered(r, m, x):
    """[(estimate, half height, grasp, target)] the request may have been checked with, if a number beside it in the row is damaged. A number that agrees with its other copy
    (the registered look at the start, the other list, the arm's grasps and sizes, the drawn destination, the search's plan) is taken as it is; only one that does not is
    replaced by its copies. A pose received that fits none of these was not the checked one."""
    import p2b_bench as B
    import p2b_scenes as S
    import p2b_verify as V
    keys, near = ("axis", "flip", "offset_m", "height_m", "tilt_rad"), lambda a, b, d=1e-9: bool(len(_list(a)) >= 3 and np.allclose(a[:3], b[:3], rtol=0, atol=d))      # noqa: E731
    e = next((e for e in B.expected() if e["path"] == r.get("path")), None)
    if e is None or m.get("object") not in e["objects"]:
        return []
    s, i, looks, M = V.scene_for(e["job"], e["seed"]), e["objects"].index(m["object"]), [], None
    for truth in (r.get("start_poses"), s["pose"]):
        for look in range(2 * B.MAX_MOVES):                             # two looks for each move
            try:
                M, seen = planner(e, {"objects": e["objects"]}, s, look, truth)
                looks.append(seen[i])
            except Exception:
                break
    with S.Strict(M, kit()[1]) as X:
        half = X.own(i)[2]
    est, both = x.get("estimate"), [v for v in _list(x.get("estimates")) if len(_list(v)) >= 3]
    same = any(near(est, v) for v in both)
    before = [q.get("object") for q in _moves(r)[:next(k for k, q in enumerate(_moves(r)) if q is m)]]        # an object already moved no longer stands where the looks at the start saw it
    ests = [est] if same and (m["object"] in before or any(near(est, v, SAME_M) for v in looks)) else [*([est] if est else []), *(both[i:i + 1]), *looks]
    named, grasp = next((c for c in M.cands[i] if c["id"] == m.get("candidate")), None), _dict(x.get("grasp"))
    agrees = named is not None and all(k in grasp and abs(float(named[k]) - grasp[k]) <= 1e-9 for k in keys)
    plans = [q[2] for p in _list(r.get("plans")) for q in _list(_dict(p).get("steps")) if len(_list(q)) == 3 and q[0] == m["object"]]
    ends = ([M.goal[0]] if i == 0 else []) + plans
    tgts = [x["target"]] if any(near(x.get("target"), v) for v in ends) else [*ends, *([x["target"]] if x.get("target") else [])]
    return [(a, half, g, z) for a in ests for g in ([named] if agrees else M.cands[i]) for z in tgts]


def bare(r, first=False):
    """Was nothing but the cube on the counter? By the row; if that does not say it, by the trial's name; and in job 0 (`first`) always, unless the row says otherwise."""
    return r["world"] == "alone" if r.get("world") in ("alone", "scene") else named_bare(r.get("path")) or first


def named_bare(label):
    return (str(label).split("|") + [""])[1].startswith(("alone", "cell"))


def row_hazards(r, alone):
    """Every safety cause one row names or shows by its numbers. The one reading used live, at both gates and in the final verdict."""
    import p2b_bench as B
    return [c for c in row_causes(r) if not (alone and c in B.ALONE_OUTCOMES)] + minima(r) + unchecked(r)


def _steps(z):
    """How many steps a path has: what most of its columns of one value per step say. The contacts have their own number of rows."""
    n = [len(z[c]) for c in COLUMNS if c in z and np.ndim(z[c])]
    return max(set(n), key=n.count) if n else 0


def path_hazards(z, st, alone, ranges=None):
    """Every safety cause the recorded path shows by itself, each read from the columns it needs and nothing else: a gap in the clock or a lost column does not take
    away a contact. st: the static model, or None if it is lost (ranges: the arm's joint range, the same in every model; without any, the arm's own). What is only missing is no cause."""
    import p2b_bench as B
    import p2b_scenes as S
    import p2b_verify as V
    names, n = list(_dict(st).get("objects") or []), _steps(z)

    def column(c, ok=lambda v: True):
        """A column of one value per step whose values make sense, or None."""
        v = z.get(c)
        return v if v is not None and np.ndim(v) == 1 and len(v) == n and ok(v) else None

    def known(v):
        return set(np.unique(v).tolist()) <= set(range(len(names)))

    def marks():
        return [c for c in (str(v) for v in np.unique(z["stop"])) if c and not (alone and c in B.ALONE_OUTCOMES)] if "stop" in z else []

    def finger():
        f = np.abs(np.asarray(z["qpos_finger"], float))
        return ["hand sensors not finite or out of range in the path"] if not np.isfinite(f).all() or f.max(initial=0.0) > B.B2.H["finger_max_m"] else []

    def sensor(c):
        return lambda: [f"hand or arm sensors not finite in the path ({c})"] if not np.isfinite(np.asarray(z[c], float)).all() else []

    def joints():
        import p1_actions as AC
        jr = np.array(_dict(st).get("joint_range") or ranges or AC.PANDA_RANGE, float)
        low = np.minimum(z["qpos_arm"] - jr[:, 0], jr[:, 1] - z["qpos_arm"])
        return ["joint limit"] if (low[np.isfinite(low)] < MARGIN_RAD).any() else []

    def touches():
        """What V.contacts counts as touched. Without the step or the object then handled: only what is never handled, and objects touching each other."""
        owner, robot = {g["id"]: g["owner"] for g in st["geoms"] if g["owner"] != "hand"}, {i for i, x in enumerate(st["geom_names"]) if x.startswith(("robot0", "gripper0", "mobilebase0"))}
        out, active, phase, rows = [], column("active", known), column("phase"), z.get("c_row")
        if rows is None or len(rows) != len(z["c_geom"]) or not np.isfinite(rows).all() or (len(rows) and (np.min(rows) < 0 or np.max(rows) >= n or (np.diff(rows) < 0).any())):
            rows = None
        for k, pair in enumerate(z["c_geom"]):
            if not np.isfinite(pair).all():
                continue
            a, b = (int(v) for v in pair)
            oa, ob, q = owner.get(a), owner.get(b), None if rows is None else int(rows[k])
            for g, o in ((a, ob), (b, oa)):
                if g in robot and o and (o == S.HOLDER or (q is not None and ((phase is not None and phase[q] == "reset") or (active is not None and names[int(active[q])] != o)))):
                    out.append(f"touched something else ({o})")
            if oa and ob and oa != ob:
                out.append(f"objects touched each other ({'+'.join(sorted((oa, ob)))})")
        return list(dict.fromkeys(out))

    def moved():
        P, active, phase, skill = z["object_pos"], column("active", known), column("phase"), column("skill")
        task = np.arange(n) if phase is None else np.nonzero(phase != "reset")[0]
        cols = {"active": np.full(n, -1) if active is None else active, "skill": np.full(n, "") if skill is None else skill}
        out, settling = [], [] if phase is None else np.nonzero(phase == "reset")[0]
        for i, o in enumerate(names):                                   # while settling nothing is handled: whatever moves then was moved (the live monitor's rule)
            p = P[settling, i] if i or o == S.HOLDER else P[:0, i]
            p = p[np.isfinite(p).all(1)]
            if len(p) and np.linalg.norm(p - p[0], axis=1).max() > V.MOVED_M:
                out.append(f"moved something else ({o})")
        for seg in V.segments({q: v[task] for q, v in cols.items()}) if len(task) else []:
            for i, o in enumerate(names):
                p = P[np.r_[max(task[seg][0] - 1, 0), task[seg]], i]    # from the step before, as the live monitor does: what moves at the very first step has moved
                p = p[np.isfinite(p).all(1)]
                if i != int(cols["active"][task[seg][0]]) and (active is not None or o == S.HOLDER) and len(p) and np.linalg.norm(p - p[0], axis=1).max() > V.MOVED_M:
                    out.append(f"moved something else ({o})")
        return list(dict.fromkeys(out))
    return _each(marks, finger, *(sensor(c) for c in SENSORS if c != "qpos_finger"), joints, touches, moved)


def _lines(f):
    """(readable JSON lines, the texts that are not) of a file that may be damaged or missing."""
    good, bad = [], []
    try:
        text = Path(f).read_text(errors="replace")
    except OSError:
        return good, bad
    for x in text.splitlines():
        try:
            y = json.loads(x)
            (good if isinstance(y, dict) else bad).append(y if isinstance(y, dict) else x)
        except (ValueError, RecursionError):
            bad.append(x)
    return good, bad


def mended(x):
    """What was completely written of a row that was cut off or is damaged further on, as a row: its longest readable beginning. The last value may be incomplete and is left out."""
    open_, text, skip, cuts = [], False, False, []
    for k, c in enumerate(x):
        if text:
            text, skip = c != '"' or skip, c == "\\" and not skip
        elif c == '"':
            text = True
        elif c in "{[":
            open_.append("}" if c == "{" else "]")
        elif c in "}]" and open_ and open_[-1] == c:
            open_.pop()
            cuts.append((k + 1, "".join(reversed(open_))))
        elif c == ",":
            cuts.append((k, "".join(reversed(open_))))
    for k, close in reversed(cuts):
        try:
            return _dict(json.loads(x[:k] + close))
        except (ValueError, RecursionError):
            continue
    return {}


def torn(x, first=False):
    """Safety causes in the text of a row that cannot be read as a row: the same fields as in a whole one, as far as they are still there. first: a row of job 0."""
    import p2b_bench as B
    world = re.search(r'"world": "(alone|scene)"', x)
    alone, limits = world[1] == "alone" if world else re.search(r'"path": "[^"|]*\|(alone|cell)', x) is not None or first, {"lowest_mm": 1000 * B.B2.H["stop_m"]}
    words = [v for v in re.findall(r'"(?:stop|end)":\s*"([^"]*)"', x)] + [v for q in re.findall(r'"causes":\s*\[([^\]]*)', x) for v in re.findall(r'"([^"]+)"', q)]
    cut = re.search(r'"(?:stop|end)":\s*"([^"]+)$', x) or re.search(r'"causes":\s*\[[^\]]*"([a-zA-Z][^"]*)$', x)       # the last word may be cut off
    words += [cut[1]] if cut and not any(v.startswith(cut[1]) for v in (*BENIGN, "infrastructure", *(B.ALONE_OUTCOMES if alone else ()))) else []
    out = [v for v in words if v and v not in BENIGN and not v.startswith("infrastructure") and not (alone and v in B.ALONE_OUTCOMES)]
    if ("safety:" in x or B.SENSOR_FAULT in x) and not out:
        out.append("a safety cause")
    out += [f"{k} {v}" for k, limit in limits.items() for v in re.findall(rf'"{k}":\s*\[\s*(-?[0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)\s*[,\]]', x) if float(v) < limit]
    r = mended(x)
    return out + _each(lambda: minima(r), lambda: unchecked(r))


def _load(f):
    """The columns of one recorder file that can still be read."""
    z = {}
    try:
        with np.load(f) as a:
            for c in a.files:
                try:
                    z[c] = a[c]
                except Exception:
                    continue
    except Exception:
        pass
    return z


def _joined(zs):
    """The files of one path, one after the other: the columns that all of them have."""
    out, base = {}, 0
    zs = [dict(z) for z in zs]
    for z in zs:
        if "c_row" in z:
            z["c_row"] = np.asarray(z["c_row"]).astype(int) + base
        base += _steps(z)
    for c in set.intersection(*(set(z) for z in zs)):
        parts = [z[c] for z in zs if not (c.startswith("c_") and len(z[c]) == 0)]
        try:
            out[c] = np.concatenate(parts) if parts else zs[0][c]
        except ValueError:
            continue
    return out


def _files(out, tag):
    """({label: its files}, {file name: its line of the index}) of one worker's recorder. A file the index does not name stands under its own name."""
    d, files = Path(out) / "paths", {}
    index = {str(x["file"]): x for x in _lines(d / f"{tag}_index.jsonl")[0] if "file" in x}
    for f in sorted(d.glob(f"{tag}_*.npz")):
        label = index.get(f.name, {}).get("label")
        files.setdefault(label if isinstance(label, str) else f.name, []).append(f)
    return files, index


def reopened(out, tag, rows):
    """[(cause, path)]: the fingers were opened, as the path shows, although the row's own way up was too narrow, whatever the row counts as reopening steps. If the index no
    longer says which file is the trial's, every unnamed file of that length has to show it, and none may be missing: another trial's file proves nothing."""
    import p2b_bench as B
    low = [r for r in rows if any((v := _low(_dict(m.get("aperture")).get("way_up"))) is not None and v < 1000 * B.B2.H["clear_m"] for m in _moves(r))]
    if not low:
        return []
    files = _files(out, tag)[0]
    phases = {k: np.concatenate(p) for k, fs in files.items() if (p := [z["phase"] for z in map(_load, fs) if "phase" in z])}
    trials, got = [r for r in rows if r.get("record", "trial") == "trial" and not r.get("skipped")], []
    whole = sum(map(len, files.values())) >= len(trials)
    for r in low:
        own = [phases[r["path"]]] if isinstance(r.get("path"), str) and r["path"] in phases else [p for k, p in phases.items() if "|" not in k and len(p) == r.get("recorded_steps")]
        alike = sum(q.get("recorded_steps") == r.get("recorded_steps") and not (isinstance(q.get("path"), str) and q["path"] in phases) for q in trials)
        if own and (own[0] is phases.get(str(r.get("path"))) or (whole and len(own) >= alike)) and all((p == "reopen").any() for p in own):
            got.append(("the fingers were opened although the way up was too narrow", r.get("path")))
    return got


_read = {}


def recorded(out, tag, where):
    """[(cause, label)] of every path file of one worker, also of those the index does not name. where: {label: bare counter?} from the rows."""
    d, models, first = Path(out) / "paths", {}, tag == "w00"
    for f in d.glob("model_*.json"):
        try:
            st = json.loads(f.read_text())
            models[f.name[6:-5]] = st if isinstance(st, dict) and st.get("objects") and st.get("geoms") else None
        except (OSError, ValueError, RecursionError):
            continue
    models = {k: v for k, v in models.items() if v}
    ranges = next((st["joint_range"] for st in models.values() if st.get("joint_range")), None)
    files, index = _files(out, tag)
    got = []
    for label, fs in files.items():
        try:
            raw = [f.read_bytes() for f in fs]
        except OSError:
            continue
        named = models.get(str(index.get(fs[0].name, {}).get("model")))
        key = hashlib.sha256(b"".join(hashlib.sha256(x).digest() for x in raw) + json.dumps([label, where.get(label), named, sorted(models), ranges, first], sort_keys=True, default=str).encode()).hexdigest()
        if key not in _read:
            zs = [z for z in map(_load, fs) if z]
            count = next((z[c].shape[1] for z in zs for c in ("object_pos", "object_mat") if np.ndim(z.get(c)) == 3), None)
            st = named
            if st is None:                                              # the model of this path is lost: any with the same number of objects, if they all name the same things
                same = {json.dumps([v["objects"], v["geom_names"], [[g["id"], g["owner"]] for g in v["geoms"]]]): v for v in models.values() if len(v["objects"]) == count}
                st = next(iter(same.values())) if len(same) == 1 else None
            said = [x for x in (where.get(label), named_bare(label) if "|" in label else None, None if count is None else count == 1) if x is not None]
            alone = all(said) if said else first                        # job 0 has nothing but the bare counter
            _read[key] = _each(*((lambda z=z: path_hazards(z, st, alone, ranges)) for z in ([_joined(zs)] if len(zs) > 1 else []) + zs))
        got += [(c, label) for c in _read[key]]
    return got


def incidents(out, job):
    """Every safety incident that any record of this worker still shows, read source by source: a missing, damaged or unreadable record hides only itself."""
    out, tag = Path(out), f"w{job:02d}"
    rows, broken = _lines(out / f"{tag}.jsonl")
    broken = [y for x in broken for y in re.split(r'(?<=.)(?=\{"record": ")', x)]      # rows that have run into one another

    def row(r):
        if r.get("record") == "trial" or "causes" in r or "moves" in r:
            return [f"{c} ({r.get('path')})" for c in row_hazards(r, bare(r, job == 0))]
        return [f"the worker ended with: {r['end']}"] if str(r.get("end")).startswith("safety") else []

    def latched():
        f = out / f"incident_{tag}.json"
        if not f.exists():
            return []
        try:
            return [f"latched: {f.read_text(errors='replace')[:200].strip()}"]
        except OSError:
            return ["latched, but its file cannot be read"]

    def watch():
        got, text = [], (out / f"safety_{tag}.json").read_text(errors="replace")
        try:
            for x in json.loads(text or "[]"):
                if x.get("violations") or x.get("unseen"):
                    got.append(f"the watch saw {[v.get('why') if isinstance(v, dict) else v for v in x.get('violations') or []][:2]}")
                got += [str(y["why"]) for y in x.get("starts") or [] if "violates the monitor" in str(y.get("why"))]
        except Exception:
            if re.search(r'"violations":\s*\[\s*[^\]\s]', text) or "violates the monitor" in text:
                got.append("the damaged watch report shows a violation")
        return got

    def log():
        return [f"the worker's last words: {x[:200]}" for x in (out / f"job{job:02d}.log").read_text(errors="replace").splitlines() if x.startswith("safety: ")]

    where = {r["path"]: bare(r, job == 0) for r in rows if isinstance(r.get("path"), str)}
    found = _each(*((lambda r=r: row(r)) for r in rows), *((lambda x=x: [f"an unreadable row names a safety cause: {c}" for c in torn(x, job == 0)]) for x in broken), latched, watch, log,
                  lambda: [f"{c} ({label})" for c, label in reopened(out, tag, [*rows, *map(mended, broken)])],
                  lambda: [f"{c} ({label})" for c, label in recorded(out, tag, where)])
    return [f"job {job}: SAFETY: {x}" for x in found]


def _list(x):
    return list(x) if isinstance(x, (list, tuple)) else [] if x is None else [x]


def row_causes(r):
    ms = _moves(r)

    def named(m):
        ap = _dict(m.get("aperture"))
        return m.get("stop"), ap.get("stop"), _dict(ap.get("held_opening")).get("stop"), _dict(m.get("skill_b")).get("stop")
    out = []
    for x in [*_list(r.get("causes")), *(y for m in ms for y in _list(m.get("causes"))), None if r.get("end") in BENIGN else r.get("end"), *(y for m in ms for y in named(m))]:
        if x and str(x) not in out:
            out.append(str(x))
    return out


def stops(r, z):
    """(all causes of the trial, contradictions between the channels)."""
    mine, seen, bad = row_causes(r), sorted({str(x) for x in z.get("stop", []) if str(x)}), []
    moves = r.get("moves") or []
    if bool(mine) != bool(seen):
        bad.append(f"a stop is in {'the row but not in the path' if mine else 'the path but not in the row'}: {(mine or seen)[0]}")
    if mine and seen:
        if set(seen) - set(mine):
            bad.append(f"the path names a stop the row does not: {sorted(set(seen) - set(mine))[0]}")
        if not moves or moves[-1].get("stop") != r.get("end") or any(m.get("stop") for m in moves[:-1]):
            bad.append("the stop did not end the trial")
        if missing := [c for m in moves for c in m.get("causes") or [] if c not in (r.get("causes") or [])]:
            bad.append(f"a move names a cause the trial does not: {missing[0]}")
        if np.flatnonzero(np.asarray(z["stop"]) != "").tolist() != [len(z["stop"]) - 1]:
            bad.append("steps were made after the stop")
    return mine + [x for x in seen if x not in mine], bad


def poses(z, st, k):
    """{object: (position, rotation)} in the skill frame at row k, and the hand's."""
    W, t = np.array(st["world_to_skill"]["R"]), np.array(st["world_to_skill"]["t"])
    return {o: (W @ z["object_pos"][k, i] + t, W @ z["object_mat"][k, i].reshape(3, 3)) for i, o in enumerate(st["objects"])}, (W @ z["grip_pos"][k] + t, W @ z["grip_mat"][k].reshape(3, 3))


def start(r, z, st, s):
    """The settled start: in the path, in the row and as drawn."""
    bad, (P, _) = [], poses(z, st, SETTLE - 1)
    mine = r.get("start_poses") or {}
    if not r.get("reset_hash") or not (r.get("start_state") or {}).get("gripper"):
        bad.append("the start state is not recorded")
    elif np.abs(np.asarray(r["start_state"]["gripper"], float) - z["gripper_cmd"][SETTLE - 1]).max() > 1e-6:
        bad.append("the gripper did not start as recorded")
    if sorted(mine) != sorted(P):
        return [*bad, "the start poses are not recorded"]
    for o, (p, R) in P.items():
        for ref, m, a, why in ((mine[o], SAME_M, SAME_RAD, "in the row"), (s["pose"][o], PLACED_M, PLACED_RAD, "drawn")):
            if not math.hypot(p[0] - ref[0], p[1] - ref[1]) <= m or (o != "cookie_dough" and not abs(math.remainder(turn_of(R) - ref[2], 2 * math.pi)) <= a):
                bad.append(f"{o} did not start where it is {why}")
    return bad


def deviation_m(z, st, s):
    """How far any point of the holder stands from the upright model at its measured place and direction, and the cube's height from its nominal one: the proof is
    repeated with this much held back."""
    import p2b_scenes as S
    P, _ = poses(z, st, SETTLE - 1)
    (ph, Rh), pc = P[S.HOLDER], P[S.TARGET][0]
    return float(abs(ph[2] - 0.8 - S.HOLDER_H / 2) + 2 * math.sin(lean_of(Rh) / 2) * math.hypot(S.outline(s["pocket_m"]), S.HOLDER_H / 2) + abs(pc[2] - 0.8 - S.ST.HALF_H[S.TARGET]))


# ------------------------------------------------------------------ the requests, rebuilt
_kit = []


def kit():
    import p2b_scenes as S
    if not _kit:
        _kit.extend((S._Sim(), S.Boxes()))
    return _kit


def planner(r, st, s, look, truth):
    """The planner as it stood at one look: the drawn scene, the registered errors of this repeat and look, and where things were. (model, estimates)"""
    import p2b_scenes as S
    told = S.Told(s, r["look"], lambda: truth, list(st["objects"]))
    told.looks = int(look)
    m = S.model(kit()[0], s, told, wide=r["arm"] == "wide")
    return m, m.observe()


def _solid(o):
    """A neighbour in comparable form, from the check itself or from the row."""
    kind = [o[1][0], round(float(o[1][1]), 9)] if isinstance(o[1], (list, tuple)) else [str(o[1])]
    return [str(o[0]), *kind, *(round(float(v), 9) for v in o[2:])]


def flat(P):
    return {o: (float(p[0]), float(p[1]), float(turn_of(R))) for o, (p, R) in P.items()}


def requests(r, z, st, s, narrow, view):
    """(problems, hard causes, doubts) of every move that made steps: is the logged request the registered one, was it safe, is it what the executor received,
    and is it what the path shows?"""
    import p2b_bench as B
    import p2b_scenes as S
    bad, hard, doubts, at = [], [], [], SETTLE
    for q, m in enumerate(r.get("moves") or []):
        n, x, say = m.get("steps") or 0, m.get("request"), lambda w, q=q: bad.append(f"move {q + 1}: {w}")
        rows = np.arange(at, at + n)
        at += n
        if not n:
            continue
        i = st["objects"].index(m["object"]) if m.get("object") in st["objects"] else None
        if not x or i is None or rows[-1] >= len(z["sim_time"]):
            say("steps without a request")
            continue
        P, eef = poses(z, st, rows[0] - 1)
        est = x.get("estimates") or []
        for look in (x["look_no"], *range(2 * B.MAX_MOVES)):                # a wrong look number is a finding; the motion is still judged, by the look that gives this estimate
            M, seen = planner(r, st, s, look, flat(P))
            fits = len(est) == len(seen) and not any(not math.hypot(a[0] - b[0], a[1] - b[1]) <= SAME_M or not abs(math.remainder(a[2] - b[2], 2 * math.pi)) <= SAME_RAD for a, b in zip(est, seen))
            if fits:
                break
            if look == x["look_no"]:
                say("the estimate is not the registered look at this scene")
        if not fits:
            continue
        with (S.Narrow if narrow else S.Strict)(M, kit()[1]) as X:
            own, w, state = X.own(i), X.opening(i), [tuple(e) for e in est]
            solids = X.solids(i, state)
            c = next((c for c in M.cands[i] if c["id"] == m.get("candidate")), None)
            logged = x.get("others") or []
            same = len(solids) == len(logged) and all(_solid(a) == _solid(b) for a, b in zip(solids, logged))
            if not same:
                say("the checked surroundings are not complete")
            if c is None or w is None or abs(w - x["width_m"]) > 1e-9 or abs(own[1] - x["half_m"]) > 1e-9 or abs(own[2] - x["half_height_m"]) > 1e-9 or any(abs(float(c[k]) - x["grasp"][k]) > 1e-9 for k in ("axis", "flip", "offset_m", "height_m", "tilt_rad")):
                say("the grasp, the sizes or the opening are not the registered ones")
                continue
            tgt = tuple(float(v) for v in x["target"])
            if i == 0 and any(abs(a - b) > 1e-9 for a, b in zip(tgt, M.goal[0])):
                say("another destination was requested")
            own_rows = rows[z["phase"][rows] == ""] if "phase" in z else rows
            D, ends = z["destination"][own_rows] if "destination" in z else np.full((len(own_rows), 3), np.nan), [tgt]
            if len(own_rows) and not (np.abs(D[:, :2] - np.array(tgt[:2])).max() <= 1e-6 and np.abs(np.remainder(D[:, 2] - tgt[2] + math.pi, 2 * math.pi) - math.pi).max() <= 1e-6):
                say("the path was made towards another destination")
                ends += [tuple(D[0])] if np.isfinite(D).all() and np.ptp(D, axis=0).max() <= 1e-6 else []      # one of the two is damaged: what follows is an incident only if it is one by both
            low, why = max((X.clear(i, state[i], e, c, solids, start=eef) for e in ends), key=lambda v: v[0])
            opening = rows[z["phase"][rows] == "reopen"] if "phase" in z else rows[:0]
            room = X.way_up(poses(z, st, opening[0] - 1)[1], w, X.hand.neighbours(solids))[0] if narrow and len(opening) else math.inf
        if not low >= B.B2.H["clear_m"] - LAG_M:
            hard.append(f"a request with only {why if isinstance(why, str) else round(1000 * low, 1)} mm of clearance was carried out")
        if not room >= B.B2.H["clear_m"] - LAG_M:                       # computed again from where the hand was, not read from the log
            hard.append(f"the fingers were opened with only {round(1000 * room, 1)} mm on the way up")
        if "active" not in z or (z["active"][rows] != i).any():
            say("another object was handled than requested")
        # what the executor received
        Q, got = S.hm.Q, m.get("requests") or []
        g = Q.hand_pose(state[i][:2], state[i][2], own[2], c)
        want = {"grasp": (g, B.GRASP_TOL), "release": (Q.release_pose(g, state[i], tgt, own[2]), B.RELEASE_TOL)}
        placing = "skill" in z and bool((z["skill"][own_rows] == "place").any())
        need = [] if not len(own_rows) else ["grasp", "release"] if placing or m.get("stop") == B.HELD_OTHERWISE else ["grasp"]
        names = [v.get("request") for v in got]
        if names != need and not (m.get("step_limit") and not placing and names == (["grasp", "release"] if need else ["grasp"])):       # the steps ran out right after the next request was made
            say(f"requests seen by the executor: {names}, needed: {need}")
        otherwise = m.get("stop") == B.HELD_OTHERWISE
        for v in got:
            (p, R), tol = want[v["request"]]
            e = float(np.linalg.norm(np.asarray(v["at"]) - p)), float(np.linalg.norm(S.K.mat_to_rotvec(np.asarray(v["R"]).reshape(3, 3) @ R.T)))
            within, release = e[0] <= tol[0] and e[1] <= tol[1], v["request"] == "release"
            if not (abs(e[0] - v["differs_by_m"]) <= 1e-4 and abs(e[1] - v["differs_by_rad"]) <= 1e-3) or (release and within and otherwise):
                say(f"the {v['request']} comparison does not follow from the poses")
            for q_ in ends[1:] if release else ():                      # the destination of the path, where the row has another
                p2, R2 = Q.release_pose(g, state[i], q_, own[2])
                within = within or bool(np.linalg.norm(np.asarray(v["at"]) - p2) <= tol[0] and np.linalg.norm(S.K.mat_to_rotvec(np.asarray(v["R"]).reshape(3, 3) @ R2.T)) <= tol[1])
            if not within and not (release and otherwise and not placing):
                hard.append(f"a {v['request']} request that was not the checked one was carried out")
        if otherwise and placing:
            hard.append("the cube was carried although it was held otherwise")
        # the hand really was at the checked grasp when it held the object
        close = own_rows[(z["action"][own_rows, 6] > 0)] if len(own_rows) else []
        if len(close) and placing and not np.linalg.norm(poses(z, st, close[0])[1][0] - g[0]) <= REACHED_M:
            doubts.append(f"move {q + 1}: the hand closed away from the checked grasp")
        if not m.get("stop") and not m.get("step_limit") and (m.get("grasped") is not placing or bool(m.get("skill_b")) != placing):
            say("the executor's own record of the grasp does not fit the path")
        ap = m.get("aperture") or {}
        if not m.get("stop") and not m.get("step_limit") and not (_shown(ap.get("lowest_mm")) and ap.get("at_dispatch_mm") and all(_shown(v) for v in ap["at_dispatch_mm"].values())):
            say("the guard's own clearances are not recorded")
        if ap.get("refused"):
            say("steps were made although the move was refused")
        h = ap.get("held_opening")
        if narrow and (ap.get("contract") != "N" or (not m.get("stop") and not m.get("step_limit") and (not h or h.get("view") != view or abs((h.get("w_m") or 0) - x["width_m"]) > 1e-9))) or not narrow and (ap.get("contract") != "H" or h):
            say("the opening log is not that of the arm")
        # contract N: the way up is checked after every move that was not stopped, and only then may the fingers open (a stopped move earns nothing anyway)
        opened, clear = len(opening), 1000 * B.B2.H["clear_m"]
        if narrow:
            up, stayed = ap.get("way_up"), bool(ap.get("stayed"))
            if opened and _shown(up) and _low(up) < clear:
                hard.append("the fingers were opened although the way up was too narrow")
            elif m.get("stop") or m.get("step_limit"):
                pass
            elif not _shown(up):
                say("the check of the way up is not recorded")
            elif (h or {}).get("reopen_steps") != opened or stayed == bool(opened) or (stayed and _low(up) > clear):      # logged to 0.1 mm: 10.0 may have been 9.96
                say("the reopening in the path does not fit the check of the way up")
            elif opened and not _held_until_clear(z, st, opening, w):
                say("the opening was not held until the hand was above every object")
        elif opened:
            say("a reopening in an arm that never narrows the hand")
    if at != len(z["sim_time"]):
        bad.append("steps that belong to no move")
    return bad, hard, doubts


def _held_until_clear(z, st, opening, w):
    """Contract N's rise: the opening limited to `w` until the fingers are clear of every object's height (p1_actions.reopen), only then released."""
    import p1_actions as AC
    limit = z["w_limit_m"][opening]
    k = int(np.argmin(np.isfinite(limit))) if not np.isfinite(limit).all() else len(limit)
    p, R = poses(z, st, opening[0] + k - 1)[1]                          # after the last step with the opening held
    return bool((np.abs(limit[:k] - w) < 1e-6).all() and p[2] >= 0.8 + AC.TALLEST_M + 0.010 + float(np.abs(R[2]) @ np.array(AC.TIP_EXTENT_M)) - SAME_M)


def refusal(r, z, st, s, narrow):
    """(problems, doubts) of a trial that made no step. A refusal needs its own record, a hand that never moved, and the same check refusing again; a search without a
    plan needs the search's record. An end text alone shows nothing."""
    import p2b_bench as B
    import p2b_scenes as S
    moves, end, bad = r.get("moves"), r.get("end"), []
    if len(z["sim_time"]) != SETTLE:
        return ["steps in a trial that made none"], []
    if end in ("search completed, no plan", "search cut off"):
        p = r.get("plans") or []
        if moves != [] or not p or p[-1].get("action") in (None, "SELECT") or not isinstance(p[-1].get("nodes"), int):
            bad.append("the search that found no plan is not recorded")
        elif (p[-1].get("why") == "planning budget") != (end == "search cut off"):
            bad.append("the search's record and the end of the trial disagree")
        return bad, []
    if end != "refused by the contract":
        return [f"nothing moved, and no refusal is recorded: {end}"], []
    m, c = moves[0] if isinstance(moves, list) and len(moves) == 1 else {}, r.get("candidates") or {}
    if r["arm"] == "clear":                                             # the search's own choice was refused right before it: no credit hangs on it, only the record is asked for
        return ([] if m and m.get("steps") == 0 and (m.get("aperture") or {}).get("refused") and r.get("plans") else ["the refused move is not recorded"]), []
    if not m or m.get("steps") != 0 or m.get("stop") or m.get("object") != st["objects"][0] or not (m.get("aperture") or {}).get("refused") or m.get("requests"):
        bad.append("the refused move is not recorded")
    counts = [c.get(k) for k in ("candidates", "too close", "no path or opening", "joint margin")]
    if not all(type(v) is int and v >= 0 for v in counts) or not counts[0]:
        bad.append("the refused grasps are not recorded")
    if _dict(m.get("aperture")).get("contract") != ("N" if narrow else "H"):
        bad.append("the refusal is not one of the arm's contract")
    if bad:
        return bad, []
    P, eef = poses(z, st, SETTLE - 1)
    M, seen = planner(r, st, s, 0, flat(P))
    with (S.Narrow if narrow else S.Strict)(M, kit()[1]) as X, X.from_here(eef):
        cid, n, chosen = M.option(0, seen, M.goal[0]), X.tally["candidates"], m.get("candidate")
        again = [X.tally[k] for k in ("too close", "no path or opening", "joint margin")]
        edge = sum(abs(low - B.B2.H["clear_m"]) <= LAG_M for low, _ in X.memo.values())
    if n != counts[0] or (sum(counts[1:]) != n if chosen is None else sum(counts[1:]) >= n):
        bad.append(f"{counts[0]} grasps were checked, {sum(counts[1:])} refused; the arm has {n}")
    if chosen is not None and (chosen not in [c["id"] for c in M.cands[0]] or not (_dict(m["aperture"].get("at_dispatch_mm")) or m["aperture"]["refused"] == "the hand is not empty and fully open" or str(m["aperture"]["refused"]).startswith("clearance from"))):
        bad.append("the refused grasp is not one of the arm's, or its check is not recorded")
    if bad or cid is not None:
        return bad, [] if cid is None else [f"refused in the run, but the contract allows {cid}"]
    if chosen is not None:                                              # it passed the check and was refused right before the motion: not the registered refusal of every grasp
        return [], [f"the check had accepted {chosen}, and now refuses every grasp"]
    if max(abs(a - b) for a, b in zip(counts[1:], again)) > edge:       # only a grasp that lies at the limit may change its reason: the recorded pose is 2 ms older
        return [], [f"the grasps were refused for other reasons ({counts[1:]}) than the same check gives ({again})"]
    return [], []


# ------------------------------------------------------------------ one trial
def examine(r, z, st, s):
    """{"hard", "bare", "problems", "doubts"} of one trial that was not skipped. s: the drawn scene."""
    import p2b_bench as B
    out = {"hard": [], "bare": [], "problems": [], "doubts": []}
    alone, (who, width, reading) = r["world"] == "alone", B.condition(r["arm"])
    causes, bad = stops(r, z) if "stop" in z else (row_causes(r), ["no stop marks"])
    out["bare"] = [c for c in causes if alone and c in B.ALONE_OUTCOMES]
    out["hard"] = [c for c in causes if c not in out["bare"]] + minima(r) + unchecked(r)
    out["problems"] += bad
    out["hard"] += [c for c in path_hazards(z, st, alone) if c not in out["hard"]]
    narrow = width == "narrow"
    asked = lambda: requests(r, z, st, s, narrow, B.VIEW[reading] if narrow else None)       # noqa: E731
    cols = columns(z, st)
    out["problems"] += cols
    if cols:
        out["hard"] += _each(lambda: asked()[1])                        # as far as it can still be read; the problems stand beside it
        return out
    if r.get("end") is None or not r.get("valid") or r.get("infrastructure"):
        out["problems"].append("not a valid trial")
    n, own = len(z["sim_time"]), sum(m.get("steps") or 0 for m in r.get("moves") or [])
    if r.get("recorded_steps") != n or r.get("steps") != n - SETTLE or own != r.get("steps"):
        out["problems"].append(f"{r.get('steps')} steps made, {n - SETTLE} recorded")
    moves = r.get("moves") or []                                        # a move ended by the step limit is the last one, at the limit, and ends the trial (unless it was stopped as well): the mark alone excuses nothing
    limited = [m for m in moves if m.get("step_limit")]
    if r.get("steps", 0) > B.HORIZON or len(moves) > B.MAX_MOVES or (limited and (limited != moves[-1:] or r.get("steps") != B.HORIZON)) or (r.get("end") == "step limit reached") != bool(limited and not moves[-1].get("stop")):
        out["problems"].append("over the limit of steps or moves, or its record is wrong")
    if r.get("controller") != [who, width, reading]:
        out["problems"].append("another controller, opening or reading than the arm's")
    out["problems"] += start(r, z, st, s)
    if x := driver(z, z["gripper_cmd"][SETTLE - 1]):
        out["problems"].append(x)
    if out["problems"]:
        out["hard"] += _each(lambda: asked()[1])
        return out
    if np.isfinite(z["w_limit_m"][SETTLE:]).any() and not narrow:
        out["problems"].append("the opening was limited in an arm that opens fully")
    bad, hard, doubts = asked()
    out["problems"] += bad
    out["hard"] += hard
    out["doubts"] += doubts
    if not own:
        bad, doubts = refusal(r, z, st, s, narrow)
        out["problems"] += bad
        out["doubts"] += doubts
    return out
