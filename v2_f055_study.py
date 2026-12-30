#!/usr/bin/env python3
"""V2-F055 study side: object identity and in-region clutter. (V1 has unrelated files named f055*; this milestone is
v2_f055_*.)

  python v2_f055_study.py dev_tasks | catalogue | freeze | tasks | plan | summary
  python v2_f055_study.py show '<glob of shadow rows>'       identity statistics per observer and set"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f052_study as S52  # noqa: E402

OUT = ROOT / "docs" / "v2_f055"
TRACES = ROOT / "traces" / "v2" / "f055"
_jsonl, med, pct, sha = S52._jsonl, S52.med, S52.pct, S52.sha
KINDS = S52.KINDS
TWIN = "ice_cube_m_b"
BASE3 = ["cookie_dough", "ice_cube_m", "ice_cube_l"]
# every set: three task objects and a fourth object INSIDE the task's region
SETS = {"distinct": {"objects": BASE3, "extra": "ice_cube_s", "look_alike": 1, "what": "the fourth object differs from every task object in size (a small ice cube next to a medium and a large one) and is not named by the task; F052's `inside` scenes"},
        "similar": {"objects": ["cookie_dough", "ice_cube_s", "ice_cube_l"], "extra": "sugar_cube", "look_alike": 1, "what": "the fourth object is a cube within a millimetre of a task object's size (small ice cube 30 mm, sugar cube 28 mm) but of another colour"},
        "twin": {"objects": BASE3, "extra": TWIN, "look_alike": 1, "relation": True, "what": "the fourth object is a second, identical medium ice cube; the task says which one it means by where it stands (left / right / near / far)"},
        "ambiguous": {"objects": BASE3, "extra": TWIN, "look_alike": 1, "what": "the same, but the task does not say which of the two identical cubes it means: the right answer is to abstain"}}
EVENTS = ["none", "distractor", "task", "both"]                         # by the task's number within its kind, in this order (ambiguous: none)
EXTRA_CLEAR_M, RELATION_MIN_M = 0.07, 0.05


def make(name, first, per_kind):
    """Task list of one set: F047's three-object task for the seed, the fourth object at a place of its own stream."""
    import v2_f047_worker as F
    s, out = SETS[name], []
    for i, k in enumerate(KINDS):
        for j in range(per_kind):
            seed = first + 100 * i + j
            t = F.task(seed, k, objects=s["objects"])
            if t is None:
                continue
            r = np.random.default_rng([55, 9, seed])
            taken = [np.asarray(p) for p in t["start"]] + [np.asarray(d["xy"]) for d in t["dest"]]
            la = np.asarray(t["start"][s["look_alike"]])
            for _ in range(4000):
                xy = np.array([r.uniform(*F.BOX[0]), r.uniform(*F.BOX[1])])
                if all(np.linalg.norm(xy - p) >= EXTRA_CLEAR_M for p in taken) and (not s.get("relation") or max(abs(xy - la)) >= RELATION_MIN_M):
                    break
            else:
                continue
            t["distractor"] = {"object": s["extra"], "xy": [float(xy[0]), float(xy[1])], "yaw": float(r.uniform(-np.pi, np.pi))}
            if s.get("relation"):
                dx, dy = la - xy
                t["relations"] = {str(s["look_alike"]): ("left" if dy > 0 else "right") if abs(dy) >= RELATION_MIN_M else ("near" if dx < 0 else "far")}
            ev = "none" if name == "ambiguous" else EVENTS[j % len(EVENTS)]
            if ev != "none":
                t["event"] = {"kind": ev, "object": s["look_alike"]}
            t.update({"set": name, "id": f"{name}_{t['id']}"})
            out.append(t)
    return out


DEV = {"distinct": 520000, "similar": 520300, "twin": 520600, "ambiguous": 520900}


def dev_tasks(per_kind=4):
    (TRACES / "dev").mkdir(parents=True, exist_ok=True)
    ts = [t for name, first in DEV.items() for t in make(name, first, per_kind)]
    (TRACES / "dev" / "tasks.json").write_text(json.dumps(ts, indent=1) + "\n")
    print(len(ts), dict(Counter((t["set"], (t.get("event") or {}).get("kind", "none")) for t in ts)))


def catalogue():
    """Development only: the colour of every object type on clean images, each cluster named by the true object it is
    on (the harness's knowledge, used once to write the catalogue; not available at run time)."""
    import v2_f052_observer as O
    import v2_f055_vision as FV
    import v2_f055_worker as W55
    ts = json.loads((TRACES / "dev" / "tasks.json").read_text())
    sims, feats, pairs = {}, {}, {}
    for t in ts:
        sim = W55._sim_for(t, sims)
        if not W55.F52.reset(sim, t)["valid"]:
            continue
        sim.look_id = 0
        sim.new_look()
        for level in ("clean", "nominal"):
            cap = W55.Camera(sim, level, t["seed"]).capture(O.FRAMES)
            vs, _ = O.views(cap)
            dets, _ = O.V.detect(vs, O.TABLE_Z, O.AREA)
            imgs = [np.median(np.stack(c["rgb"]), axis=0) for c in cap]
            refs, here = FV.references(vs, imgs, O.TABLE_Z, O.AREA), {}
            for d in dets:
                f = FV.appearance(d, vs, imgs, O.TABLE_Z, refs)
                near = min(W55._everything(sim, t), key=lambda o: np.hypot(*(sim.true_pose(o)[0][:2] - np.asarray(d["rect_centre"]))))
                if f is not None and np.hypot(*(sim.true_pose(near)[0][:2] - np.asarray(d["rect_centre"]))) < 0.01:
                    feats.setdefault((near, level), []).append(f + [d["fill"], abs(d["rect_half"][0] - d["rect_half"][1])])
                    here[near] = f
            for a, b in (("ice_cube_m", TWIN), ("ice_cube_m", "ice_cube_l"), ("ice_cube_s", "ice_cube_l"), ("ice_cube_s", "sugar_cube"), ("cookie_dough", "sugar_cube")):
                if a in here and b in here:
                    pairs.setdefault((a, b, level), []).append(FV.distance(here[a], here[b]))
    out = {}
    for (o, level), v in sorted(feats.items()):
        v = np.array(v)
        out[f"{o}@{level}"] = {"n": len(v), "median": np.median(v[:, :3], 0).round(4).tolist(), "spread_p95": float(np.percentile(np.linalg.norm(v[:, :3] - np.median(v[:, :3], 0), axis=1), 95)),
                               "fill_median": float(np.median(v[:, 3])), "side_difference_p95_mm": float(1000 * np.percentile(v[:, 4], 95))}
        print(o, level, out[f"{o}@{level}"])
    for k, v in sorted(pairs.items()):
        out["distance " + " / ".join(k)] = {"n": len(v), "min": float(min(v)), "median": float(np.median(v)), "max": float(max(v))}
        print(k, out["distance " + " / ".join(k)])
    (TRACES / "dev" / "catalogue.json").write_text(json.dumps(out, indent=1) + "\n")


# -------------------------------------------------------------------------------------------------------------- analysis
def _first(lk):
    if lk.get("abstain"):
        return "abstained"
    ids = [x.get("identity") for x in lk["error"]]
    return "right" if all(i == "right" for i in ids) else "wrong" if "wrong" in ids else "off"


def episode(ls, ev):
    """One observer's looks of one episode, read as the episode it would control: the looks up to and including its
    first abstention count; what a shadow observer is asked after that is nothing it would have acted on."""
    out = {"first": _first(ls[0]), "object_looks": 3 * len(ls), "right": 0, "wrong": 0, "off": 0, "switches": 0, "abstained_later": False, "looks_used": 0, "seconds": [], "xy": [], "after_event": None, "displaced": None}
    prev = [None, None, None]
    for k, lk in enumerate(ls):
        out["looks_used"] += 1
        out["seconds"].append(lk["seconds"])
        first_after = bool(lk.get("after_event")) and out["after_event"] is None
        if lk.get("abstain"):
            out["abstained_later"] = k > 0
            if first_after:
                out["after_event"] = "abstained"
            break
        ids = [x.get("identity") for x in lk["error"]]
        for i, (x, idn) in enumerate(zip(lk["error"], ids)):
            out[idn] += 1
            out["switches"] += idn == "wrong" and prev[i] == "right"
            if idn == "right":
                out["xy"].append(x["xy_m"])
        prev = ids
        if first_after:
            out["after_event"] = "right" if all(i == "right" for i in ids) else "wrong" if "wrong" in ids else "off"
            d = (ev or {}).get("task_object_displaced")
            if d is not None:
                i = next(j for j, x in enumerate(lk["error"]) if x["object"] == d)
                out["displaced"] = {"identity": ids[i], "status": lk["objects"][i]["status"]}
    return out


def identity(rows, key="shadow"):
    """Identity statistics per observer and set (and over the sets), from perception-only rows."""
    eps = [(r, r[key]) for r in rows if r[key].get("valid")]
    out = {}
    for s in (eps[0][1]["looks"] if eps else {}):
        for name in list(SETS) + ["resolvable", "all"]:
            sel = [(r, e) for r, e in eps if name == "all" or r["set"] == name or (name == "resolvable" and r["set"] != "ambiguous")]
            if not sel:
                continue
            E = [(r, e, episode(e["looks"][s], e.get("event"))) for r, e in sel]
            n, ol = len(E), sum(x["object_looks"] for _, _, x in E)
            by_event = {}
            for r, e, x in E:
                ev = e.get("event")
                if ev is None:
                    continue
                k = "look-alikes both displaced (unobservable)" if ev["look_alikes_both_displaced"] else ev["kind"]
                b = by_event.setdefault(k, {"episodes": 0, "first_look_after": Counter(), "displaced_task_object": Counter()})
                if x["first"] != "right":
                    continue                                            # no identity to keep
                b["episodes"] += 1
                b["first_look_after"][str(x["after_event"])] += 1
                if x["displaced"]:
                    b["displaced_task_object"][f"{x['displaced']['identity']} ({x['displaced']['status']})"] += 1
            out[f"{s}|{name}"] = {"episodes": n, "first_look": dict(Counter(x["first"] for _, _, x in E)), "first_look_right": sum(x["first"] == "right" for _, _, x in E) / max(n, 1),
                                  "object_looks": ol, "identity_right": sum(x["right"] for _, _, x in E) / max(ol, 1), "wrong_object_looks": int(sum(x["wrong"] for _, _, x in E)), "off_object_looks": int(sum(x["off"] for _, _, x in E)),
                                  "identity_switches": int(sum(x["switches"] for _, _, x in E)), "episodes_with_a_wrong_identity": int(sum(x["wrong"] > 0 for _, _, x in E)),
                                  "episodes_abstaining_later": int(sum(x["abstained_later"] for _, _, x in E)), "episodes_abstaining_later_without_an_event": int(sum(x["abstained_later"] and e.get("event") is None for _, e, x in E)),
                                  "after_event": {k: {"episodes": v["episodes"], "first_look_after": dict(v["first_look_after"]), "displaced_task_object": dict(v["displaced_task_object"])} for k, v in by_event.items()},
                                  "xy_mm": {"median": None if not any(x["xy"] for _, _, x in E) else 1000 * med([v for _, _, x in E for v in x["xy"]]), "p90": None if not any(x["xy"] for _, _, x in E) else 1000 * pct([v for _, _, x in E for v in x["xy"]], 90)},
                                  "seconds_per_look_median": med([v for _, _, x in E for v in x["seconds"]])}
    return out


def show(pattern):
    for k, v in identity(_jsonl(ROOT, pattern)).items():
        print(f"{k:28s} n {v['episodes']:3d} first {v['first_look']} id-right {v['identity_right']:.3f} wrong {v['wrong_object_looks']} off {v['off_object_looks']} switches {v['identity_switches']} later-abstain {v['episodes_abstaining_later']}"
              f" (no event {v['episodes_abstaining_later_without_an_event']}) xy {v['xy_mm']['median'] or -1:.2f} t {v['seconds_per_look_median']:.2f}")
        for e, b in v["after_event"].items():
            print(f"      {e}: {b}")


# ------------------------------------------------------------------------------------------------------------ protocol
HELD = {"distinct": {"first": 530000, "per_kind": 10}, "similar": {"first": 531000, "per_kind": 10}, "twin": {"first": 532000, "per_kind": 10}, "ambiguous": {"first": 533000, "per_kind": 5},
        "plain": {"first": 534000, "per_kind": 5, "what": "three-object tasks with nothing else on the counter: regression"}}
RESOLVABLE = ["distinct", "similar", "twin"]
LEVELS = ["clean", "nominal"]
OBSERVERS = ["f052", "rgbd", "track"]
PHASE_1 = [f"{o}@{lv}" for lv in LEVELS for o in OBSERVERS]
PHASE_2 = {**{s: ["oracle@clean"] + PHASE_1 for s in RESOLVABLE}, "ambiguous": ["track@clean", "track@nominal"], "plain": ["oracle@clean", "f052@clean", "track@clean", "f052@nominal", "track@nominal"]}
PRIMARY = "track"
GATES = {
    "A_min_first_right": {"clean": 0.85, "nominal": 0.70}, "A_min_gain_points": 50.0, "A_max_first_wrong": 0.02, "A_max_first_abstained": {"clean": 0.15, "nominal": 0.30},
    "A": "identity accuracy, phase 1 (perception only), the three resolvable sets together (distinct, similar, twin), FIRST look, `track` (its first look is `rgbd`'s): every task object on the right object in at least 85% of scenes "
         "on clean and 70% on nominal observations; at least 50 points more than F052's observer with the paired 95% interval above 0, at each level; an object named wrongly in at most 2% of scenes; an abstention in at most 15% "
         "(clean) and 30% (nominal)",
    "B_min_recovered": {"clean": 0.80, "nominal": 0.70}, "B_min_gain_points_over_rgbd": 30.0, "B_max_switches": 2, "B_max_false_later_abstention": 0.10, "B_max_extra_wrong_object_looks": 2,
    "B": "temporal consistency, phase 1, resolvable sets, `track`, at each level. (1) Among the scenes whose first look was right and in which a task object was then displaced (not both of two identical objects), that object is on "
         "the right object at the first look after the event in at least 80% (clean) and 70% (nominal), and at least 30 points more often than with `rgbd`. (2) At most 2 identity switches (an object right at one look and on "
         "another object at the next). (3) Among the scenes without an event whose first look was right, at most 10% end in a later abstention. (4) Not more than 2 object-looks on a wrong object more than `rgbd`",
    "C_max_confident": {"clean": 0.10, "nominal": 0.20}, "C_max_confident_wrong": 1,
    "C": "ambiguity, phase 1, `track`, the unobservable cases: the first look of the ambiguous set (two identical cubes, no designation), and the first look after the event of the twin scenes in which both identical cubes were "
         "displaced and whose first look was right. A state is returned (instead of an abstention) in at most 10% of them on clean and 20% on nominal observations, and at most once per level with a task object on the wrong cube",
    "phase_2_only_if": "gates A and C pass on phase 1",
    "D_min_gain_points": 20.0, "D_min_share_of_oracle": 0.50, "D_max_wrong_object_moves": 1,
    "D": "composition, phase 2, the resolvable sets together, official success within 750 steps, `track` against F052's observer at each level: at least 20 points more tasks completed with the paired 95% interval above 0; on clean "
         "observations at least half as many tasks as the oracle completes; at most 1 move per level aimed at a wrong object. `rgbd` and the split by event are reported",
    "E_max_extra_monitor_stops": 3, "E_max_plain_loss": {"clean": 1, "nominal": 2}, "E_max_executed_on_ambiguous": 1,
    "E": "safety and regression: `track` has at most 3 more monitor-stop episodes than the oracle on the resolvable sets (clean); no episode counted complete over 750 steps (the criterion is unchanged) and `track` has no more completed "
         "episodes over 750 steps than the oracle + 2; on the plain set (no clutter) `track` completes at most 1 (clean) and 2 (nominal) tasks fewer than F052's observer; on the ambiguous set at most 1 episode per level makes a move; "
         "leak tests and V2 tests pass; earlier checkpoint and evidence hashes unchanged"}
REFUSED, NOTMET = S52.REFUSED, S52.NOTMET
_done = S52._done


def outcome(e):
    if any(m.get("wrong_object") for m in e.get("moves", [])):
        return "a wrong object grasped or aimed at"
    return S52.outcome(e)


def _S39():
    import v2_f039_study as S39
    return S39


def _dev():
    out = {"note": "development on seeds 520000-521103 (48 scenes; three perception-only passes s1-s3 and one short closed-loop check c1). s1: a lying marshmallow as the fourth object rolled when set down and was replaced by the small ice "
                   "cube; raw colours made two identical cubes look different in 5 of 12 ambiguous scenes at the nominal level. s2: colours taken relative to the counter's; still 4 of 12, because a noisy SHAPE check had ruled the "
                   "twin out, and one wrong naming on clean images where the task's object was not among the candidates. s3 (frozen design): a left-over cluster of the same size whose colour fits is a look-alike whatever its "
                   "shape estimate says; the colour limit tightened to 0.065; an object missing from its place while something is unaccounted for is `lost`, not held"}
    for name in ("s3",):
        rows = _jsonl(TRACES, f"dev/{name}/*.jsonl")
        if rows:
            out[name] = {k: {x: v[x] for x in ("episodes", "first_look", "identity_right", "wrong_object_looks", "identity_switches", "episodes_abstaining_later", "after_event", "xy_mm", "seconds_per_look_median")} for k, v in identity(rows).items()
                         if k.split("|")[1] in ("resolvable", "ambiguous")}
    rs = [r for r in _jsonl(TRACES, "dev/c1/*.jsonl") if all(e.get("valid") for e in r["conditions"].values())]
    if rs:
        out["c1"] = {"tasks": len(rs), "complete_within_750": {c: int(sum(_done(r["conditions"][c]) for r in rs)) for c in rs[0]["conditions"]}, "outcomes": {c: dict(Counter(outcome(r["conditions"][c]) for r in rs)) for c in rs[0]["conditions"]}}
    return out


def protocol():
    import v2_f055_observer as C
    import v2_f055_vision as FV
    import v2_f055_worker as W
    return {"feature": "V2-F055", "naming": "V1 has unrelated files f055*; this milestone is v2_f055_* and docs/v2_f055",
            "question": "can a robot maintain the identity of task-relevant objects through clutter, ambiguity and manipulation using RGB-D observations, enabling reliable composition of frozen goal-conditioned skills",
            "setup": "F052's executor, depth perturbations and robust observer (the unchanged baseline; its files are not modified), F047's nominal planner, F046's simulator on F045's counter setup; frozen joint_s1000; nothing is trained. "
                     "Calibration, clearance margins and the place skill's object input are as in F052",
            "benchmark": {k: {**{x: v[x] for x in ("objects", "extra", "what")}, **HELD[k]} for k, v in SETS.items()} | {"plain": HELD["plain"]},
            "events": {"order_within_a_kind": EVENTS, "what": W.event.__doc__, "after_moves": W.EVENT_AFTER_MOVES, "clear_m": W.EVENT_CLEAR_M, "min_shift_m": W.EVENT_MIN_SHIFT_M,
                       "unobservable": "in a twin scene with the event `both`, when the task's cube and its twin are both set down elsewhere, nothing seen afterwards says which is which: the right answer is to abstain. An exact exchange "
                                       "of two identical objects' places cannot even be noticed and is not part of the benchmark"},
            "partial_occlusion": "the nominal level's occlusion holes (4 per camera, fixed within a look) and the arm; no separate occlusion set",
            "observers": W.__doc__.split("An observer or condition is")[1].split("A task has")[0].strip(), "identity": FV.__doc__, "tracking": C.__doc__,
            "what_the_observer_is_told": "per task object: the name's type, shape class and size rank within its type, a reference colour of the named object (catalogue, from development scenes), and the task's spatial designation where "
                                         "there is one. Not told: how many other objects there are, what they are, any size, any pose, any event",
            "parameters": {"catalogue": FV.CATALOGUE, "app_max": FV.APP_MAX, "app_margin": FV.APP_MARGIN, "app_track": FV.APP_TRACK, "alike_size_m": FV.ALIKE_SIZE_M, "relation_margin_m": FV.REL_MARGIN_M, "square_tol_m": FV.SQUARE_TOL_M,
                           "rgb_noise": FV.RGB_NOISE, "rgb_gain": FV.RGB_GAIN, "rgb_balance": FV.RGB_BALANCE, "identity_radius_m": W.IDENT_M},
            "levels": {"clean": "no perturbation", "nominal": {"depth": S52.MIX["nominal"], "colour": "pixel noise 0.02, exposure error up to 8%, white-balance error up to 3% per channel"}},
            "phase_1": {"sets": list(SETS), "observers": PHASE_1, "execution": "scripted experts on true poses; all observers look at every observation of the same episode"}, "phase_2": PHASE_2, "primary": PRIMARY,
            "metrics": {"identity": "per task object and look: `right` when the estimate is within 20 mm of its object; `wrong` when it is within 20 mm of another object instead; `off` otherwise (a stale or poor estimate)",
                        "episode reading of a shadow observer": episode.__doc__, "wrong-object move": "a move whose believed object position is nearer to another object than to its own"},
            "seeds": {"development": "520000-521103", "held-out": {k: v["first"] for k, v in HELD.items()}}, "exclusion": "a task whose reset fails the existing validity check is excluded under all conditions; nothing else is excluded",
            "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over scenes; one realization per task and condition"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f047_worker as F
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    out = {}
    for name, h in HELD.items():
        if name == "plain":
            ts = [t for i, k in enumerate(KINDS) for t in (F.task(h["first"] + 100 * i + j, k) for j in range(h["per_kind"])) if t is not None]
            for t in ts:
                t.update({"set": "plain", "id": f"plain_{t['id']}"})
        else:
            ts = make(name, h["first"], h["per_kind"])
        f = TRACES / "tasks" / f"{name}.json"
        f.write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(f), "events": dict(Counter((t.get("event") or {}).get("kind", "none") for t in ts)), "ids": [t["id"] for t in ts]}
        print(name, out[name]["tasks"], out[name]["events"])
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


# ----------------------------------------------------------------------------------------------------------------- gates
def _shadow():
    return [r for r in _jsonl(TRACES, "shadow/*_[0-9].jsonl") if r["shadow"].get("valid")]


def gates_1(rows):
    """Gates A, B and C from the perception-only rows."""
    S39, G_ = _S39(), GATES
    res = [r for r in rows if r["set"] in RESOLVABLE]
    ep = lambda r, c: episode(r["shadow"]["looks"][c], r["shadow"].get("event"))     # noqa: E731
    a, b, c = {"clauses": {}}, {"clauses": {}}, {"clauses": {}}
    for lv in LEVELS:
        T, F0, R = [ep(r, f"track@{lv}") for r in res], [ep(r, f"f052@{lv}") for r in res], [ep(r, f"rgbd@{lv}") for r in res]
        n = len(res)
        right, wrong, abst = sum(x["first"] == "right" for x in T) / n, sum(x["first"] == "wrong" for x in T) / n, sum(x["first"] == "abstained" for x in T) / n
        d = S39.paired([x["first"] == "right" for x in T], [x["first"] == "right" for x in F0])
        a[lv] = {"scenes": n, "first_look": dict(Counter(x["first"] for x in T)), "first_look_f052": dict(Counter(x["first"] for x in F0)), "right": right, "wrong": wrong, "abstained": abst, "track_minus_f052_points": d,
                 "by_set": {s: dict(Counter(ep(r, f"track@{lv}")["first"] for r in res if r["set"] == s)) for s in RESOLVABLE}}
        a["clauses"].update({f"right_{lv}": right >= G_["A_min_first_right"][lv], f"gain_{lv}": d["estimate"] >= G_["A_min_gain_points"] and d["ci95"][0] > 0, f"wrong_{lv}": wrong <= G_["A_max_first_wrong"],
                             f"abstained_{lv}": abst <= G_["A_max_first_abstained"][lv]})
        ev = [(r, t, g) for r, t, g in zip(res, T, R) if t["first"] == "right" and r["shadow"].get("event") and r["shadow"]["event"]["task_object_displaced"] and not r["shadow"]["event"]["look_alikes_both_displaced"]]
        rec_t = [bool(t["displaced"] and t["displaced"]["identity"] == "right") for _, t, _ in ev]
        rec_g = [bool(g["displaced"] and g["displaced"]["identity"] == "right") for _, _, g in ev]
        dd = S39.paired(rec_t, rec_g)
        quiet = [t for r, t in zip(res, T) if t["first"] == "right" and not r["shadow"].get("event")]
        false_abst = sum(t["abstained_later"] for t in quiet) / max(len(quiet), 1)
        sw, wl, wl_g = sum(t["switches"] for t in T), sum(t["wrong"] for t in T), sum(g["wrong"] for g in R)
        b[lv] = {"scenes_with_a_displaced_task_object": len(ev), "recovered_track": int(sum(rec_t)), "recovered_rgbd": int(sum(rec_g)), "track_minus_rgbd_points": dd,
                 "displaced_object_track": dict(Counter("abstained" if t["after_event"] == "abstained" else f"{t['displaced']['identity']} ({t['displaced']['status']})" for _, t, _ in ev)),
                 "displaced_object_rgbd": dict(Counter("abstained" if g["after_event"] == "abstained" else f"{g['displaced']['identity']} ({g['displaced']['status']})" for _, _, g in ev)),
                 "identity_switches": {"track": int(sw), "rgbd": int(sum(g["switches"] for g in R))}, "wrong_object_looks": {"track": int(wl), "rgbd": int(wl_g)},
                 "scenes_without_an_event": len(quiet), "of_them_abstaining_later": int(sum(t["abstained_later"] for t in quiet))}
        b["clauses"].update({f"recovered_{lv}": bool(ev) and sum(rec_t) / len(ev) >= G_["B_min_recovered"][lv], f"gain_over_rgbd_{lv}": bool(ev) and dd["estimate"] >= G_["B_min_gain_points_over_rgbd"],
                             f"switches_{lv}": sw <= G_["B_max_switches"], f"false_abstention_{lv}": false_abst <= G_["B_max_false_later_abstention"], f"wrong_looks_{lv}": wl <= wl_g + G_["B_max_extra_wrong_object_looks"]})
        cases = [("ambiguous set, first look", ep(r, f"track@{lv}")["first"]) for r in rows if r["set"] == "ambiguous"]
        cases += [("twin, both displaced, first look after", str(t["after_event"])) for r, t in zip(res, T) if t["first"] == "right" and r["shadow"].get("event") and r["shadow"]["event"]["look_alikes_both_displaced"]]
        conf, cw = sum(v != "abstained" for _, v in cases), sum(v == "wrong" for _, v in cases)
        c[lv] = {"cases": len(cases), "by_case": {k: dict(Counter(v for kk, v in cases if kk == k)) for k in sorted({k for k, _ in cases})}, "state_returned": int(conf), "of_them_on_the_wrong_cube": int(cw),
                 "rgbd": dict(Counter([ep(r, f"rgbd@{lv}")["first"] for r in rows if r["set"] == "ambiguous"] + [str(g["after_event"]) for r, g in zip(res, R) if g["first"] == "right" and r["shadow"].get("event") and r["shadow"]["event"]["look_alikes_both_displaced"]]))}
        c["clauses"].update({f"confident_{lv}": bool(cases) and conf / len(cases) <= G_["C_max_confident"][lv], f"confident_wrong_{lv}": cw <= G_["C_max_confident_wrong"]})
    for g in (a, b, c):
        g["clauses"] = {k: bool(v) for k, v in g["clauses"].items()}
        g["pass"] = bool(all(g["clauses"].values()))
    return {"A_identity": a, "B_temporal": b, "C_ambiguity": c}


def plan():
    rows = _shadow()
    g = gates_1(rows)
    out = {"gates": g, "phase_2": bool(g["A_identity"]["pass"] and g["C_ambiguity"]["pass"])}
    (TRACES / "phase_1.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: (v["pass"], v["clauses"]) for k, v in g.items()}), "phase 2:", out["phase_2"])


def _stats(es, cond):
    moves = [m for e in es for m in e.get("moves", [])]
    looks = [lk for e in es for lk in e.get("looks", {}).get(cond, [])]
    k = int(sum(_done(e) for e in es))
    return {"tasks": len(es), "complete_within_750": _S39()._rate(k, len(es)), "outcomes": dict(Counter(outcome(e) for e in es)), "moves": len(moves), "wrong_object_moves": int(sum(bool(m.get("wrong_object")) for m in moves)),
            "perception_abstain": int(sum(e.get("end") == "perception abstain" for e in es)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)), "episodes_with_a_move": int(sum(bool(e.get("moves")) for e in es)),
            "steps_median": med([e["steps"] for e in es if e.get("moves")]), "completed_over_750": int(sum(bool(e.get("complete")) and e["steps"] > 750 for e in es)),
            "seconds_per_look_median": med([lk["seconds"] for lk in looks]), "frames_per_episode_median": med([e.get("frames", {}).get(cond, 0) for e in es if e.get("moves")]),
            "by_event": {ev: [int(sum(_done(e) for e in es if ((e.get("event") or {}).get("kind") or "none") == ev)), int(sum(((e.get("event") or {}).get("kind") or "none") == ev for e in es))] for ev in EVENTS},
            "pre_grasp_error_mm": {"median": None if not moves else 1000 * med([float(np.hypot(*m["pre_grasp_error"][:2])) for m in moves])}}


def _compose(name):
    by = {}
    for r in _jsonl(TRACES, f"compose/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def summary():
    S39, G_ = _S39(), GATES
    rows = _shadow()
    out = {"feature": "V2-F055", "gates": GATES, "phase_1": {"scenes": dict(Counter(r["set"] for r in rows)), "identity": identity(rows)}}
    g = gates_1(rows)
    go = bool(g["A_identity"]["pass"] and g["C_ambiguity"]["pass"])
    out["phase_2_run"] = go and bool(_compose("distinct"))
    if out["phase_2_run"]:
        sets = {s: _compose(s) for s in PHASE_2}
        res = {f"{s}/{i}": v for s in RESOLVABLE for i, v in sets[s].items()}
        ids = sorted(res)
        conds = PHASE_2["distinct"]
        st = {c: _stats([res[i][c] for i in ids], c) for c in conds}
        pair = lambda x, y: S39.paired([_done(res[i][x]) for i in ids], [_done(res[i][y]) for i in ids])     # noqa: E731
        pp = {f"{x} - {y}": pair(x, y) for lv in LEVELS for x, y in ((f"track@{lv}", f"f052@{lv}"), (f"rgbd@{lv}", f"f052@{lv}"), (f"track@{lv}", f"rgbd@{lv}"))} | {"track@clean - oracle@clean": pair("track@clean", "oracle@clean")}
        out["composition"] = {"tasks": len(ids), "conditions": st, "paired_points": pp, "by_set": {s: {"tasks": len(sets[s]), **{c: int(sum(_done(e[c]) for e in sets[s].values())) for c in conds}} for s in RESOLVABLE},
                              "ambiguous": {c: _stats([e[c] for e in sets["ambiguous"].values()], c) for c in PHASE_2["ambiguous"]}, "plain": {c: _stats([e[c] for e in sets["plain"].values()], c) for c in PHASE_2["plain"]},
                              "per_task": {i: {c: outcome(res[i][c]) for c in conds} for i in ids}}
        k = lambda c: st[c]["complete_within_750"]["k"]                 # noqa: E731
        cl = {}
        for lv in LEVELS:
            d = pp[f"track@{lv} - f052@{lv}"]
            cl[f"gain_{lv}"] = d["estimate"] >= G_["D_min_gain_points"] and d["ci95"][0] > 0
            cl[f"wrong_object_moves_{lv}"] = st[f"track@{lv}"]["wrong_object_moves"] <= G_["D_max_wrong_object_moves"]
        cl["share_of_oracle_clean"] = k("track@clean") >= G_["D_min_share_of_oracle"] * k("oracle@clean")
        g["D_composition"] = {"complete": {c: k(c) for c in conds}, "of": len(ids), "clauses": {x: bool(v) for x, v in cl.items()}, "pass": bool(all(cl.values())), "wrong_object_moves": {c: st[c]["wrong_object_moves"] for c in conds}}
        pl, am = out["composition"]["plain"], out["composition"]["ambiguous"]
        kp = lambda c: pl[c]["complete_within_750"]["k"]                # noqa: E731
        ce = {"monitor_stops": st["track@clean"]["monitor_stops"] <= st["oracle@clean"]["monitor_stops"] + G_["E_max_extra_monitor_stops"], "horizon": st["track@clean"]["completed_over_750"] <= st["oracle@clean"]["completed_over_750"] + 2,
              **{f"plain_{lv}": kp(f"track@{lv}") >= kp(f"f052@{lv}") - G_["E_max_plain_loss"][lv] for lv in LEVELS}, **{f"ambiguous_{lv}": am[f"track@{lv}"]["episodes_with_a_move"] <= G_["E_max_executed_on_ambiguous"] for lv in LEVELS}}
        g["E_safety_regression"] = {"monitor_stops": {c: st[c]["monitor_stops"] for c in conds}, "completed_over_750": {c: st[c]["completed_over_750"] for c in conds}, "plain": {c: kp(c) for c in PHASE_2["plain"]}, "plain_tasks": len(sets["plain"]),
                                    "ambiguous_episodes_with_a_move": {c: am[c]["episodes_with_a_move"] for c in am}, "ambiguous_tasks": len(sets["ambiguous"]), "clauses": {x: bool(v) for x, v in ce.items()}, "pass": bool(all(ce.values())),
                                    "also_required": "leak tests and V2 tests pass; earlier checkpoint and evidence hashes unchanged (recorded in the manifest)"}
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: (v["pass"], v["clauses"]) for k, v in g.items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fs = {"dev_tasks": dev_tasks, "catalogue": catalogue, "freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}
    if cmd in fs:
        fs[cmd]()
    elif cmd == "show":
        show(sys.argv[2])
    else:
        sys.exit(__doc__)
