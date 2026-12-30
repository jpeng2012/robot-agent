"""V2-F062: post-acceptance failure attribution and execution variance (diagnostic only).

Nothing here changes a controller, planner, observer, policy, threshold or monitor. F057 (`fixed`) is the system
studied; F061's `sized` rows are a secondary comparison.

  audit     offline, from F061's recorded evaluation rows (traces/v2/f061/compose): what the recorded evidence
            already answers and which telemetry is missing -> docs/v2_f062/audit.json
  tasks     the stratified subset for the repeated rollouts (chosen from the audit's recorded outcomes)
  freeze    the protocol -> docs/v2_f062/protocol.json and traces/v2/f062/freeze_hashes.txt
  summary   the diagnostic runs (traces/v2/f062/runs) -> docs/v2_f062/summary.json

Definitions that the summary applies are constants of this module and are written into the protocol.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT, T61, T62 = ROOT / "docs" / "v2_f062", ROOT / "traces" / "v2" / "f061", ROOT / "traces" / "v2" / "f062"
RESOLVABLE, LEVELS, BASE, OTHER = ("distinct", "similar", "twin"), ("clean", "nominal"), "fixed", "sized"
SEED, BOOT = 62, 10000

# ---- definitions (frozen in the protocol)
YAW_FLIP_RAD = 0.3            # a deciding look whose yaw error (modulo the object's symmetry) exceeds this is a wrong action target
AIM_M = 0.010                 # so is a grasp aimed more than this from the object's true position (half the placement tolerance)
PLACED_M = 0.020              # the harness's placement tolerance (v2_f035: a placement within 2 cm counts)
UPRIGHT_Z = 0.9               # an object is upright when its vertical axis has at least this world-z component
MOVED_AFTER_M = 0.005         # an object "moved after the move" when it is this far from where the move left it
SETTLED_M_S, SETTLED_RAD_S = 0.01, 0.2   # an object is still moving at the end of a move above either speed
SEEN_MIN, SEEN_LOW = 0.25, 0.05          # share of an object's sample points a camera sees: "visible" at or above SEEN_MIN in some camera, "not visible" below SEEN_LOW in all
IN_IMAGE_MIN = 0.5            # below this share inside every image: outside the cameras' view
REPS, INNER_TASKS_PER_STRATUM = 3, 2
STRATA = {"identity": 8, "placement": 14, "later_look": 14, "near_boundary": 8, "ordinary_success": 12, "unstable_in_f061": 4}
IDENTITY_CASES = ("twin_swap_582031", "twin_cycle_582116", "twin_crowded_582218")
PLACEMENT_CLASSES = {
    "A": "feasible target, inaccurate policy execution",
    "B": "incorrect action target",
    "C": "inadequate feasibility modelling",
    "D": "post-action physical dynamics",
    "E": "verification or monitor mismatch",
    "F": "other or insufficient evidence"}
LOOK_CLASSES = ("identity ambiguity", "true geometric occlusion", "camera viewpoint limitation", "perception miss", "pose estimation failure", "unexpected object motion",
                "observation or recovery budget limitation", "other")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _q(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray([x for x in a if x is not None], float)
    return None if not len(a) else {"n": int(len(a)), **{f"p{p}": float(np.percentile(a, p)) for p in ps}}


def _f061():
    """{set/id: {condition: episode}} of F061's valid resolvable tasks, and the task definitions."""
    import v2_f061_study as S61
    sets = S61._sets("compose")
    tasks = {t["id"]: t for s in RESOLVABLE for t in json.loads((T61 / "tasks" / f"{s}.json").read_text())}
    return {f"{s}/{i}": v for s in RESOLVABLE for i, v in sets[s].items()}, tasks


def outcome(e):
    import v2_f059_study as S59
    return S59.outcome(e)


# -------------------------------------------------------------------------------------- per-move and per-look readings
def deciding_error(e, cd, m):
    """The harness's error record of the moved object at the look the move was decided on."""
    d = m.get("decided_on")
    looks = e["looks"][cd]
    if not d or d.get("look") is None or d["look"] >= len(looks):
        return None
    return next((x for x in looks[d["look"]].get("error") or [] if x["object"] == m["name"]), None)


def failed_move(m):
    return bool(m.get("stop") or not m.get("grasped") or not m.get("complete"))


def move_reading(e, cd, m):
    """What the recorded row says about one move (no telemetry needed)."""
    er, b, h = deciding_error(e, cd, m), m.get("skill_b") or {}, m.get("held") or {}
    yaw = None if er is None else er.get("yaw_rad_modulo_symmetry")
    return {"object": m["name"], "candidate": m["candidate"], "grasped": bool(m["grasped"]), "complete": bool(m["complete"]), "stop": m.get("stop"), "reason": b.get("reason"),
            "decided_on": (m.get("decided_on") or {}).get("status"), "aim_error_m": m.get("harness_aim_error_m"), "look_xy_error_m": None if er is None else er.get("xy_m"),
            "look_yaw_error_rad": yaw, "yaw_flip": bool(yaw is not None and abs(yaw) > YAW_FLIP_RAD), "held_yaw_error_rad": h.get("error_yaw_rad"), "moved_in_grasp_m": h.get("object_moved_in_grasp_m"),
            "final_xy_error_m": b.get("final_xy_err_m"), "final_yaw_error_rad": b.get("final_yaw_err_rad"), "upright": b.get("upright"), "steps": m.get("steps"),
            "true_scene_accepts": ((m.get("measured") or {}).get("true_scene") or {}).get("planner_accepts_the_move"),
            "robot_clearance_m": ((m.get("measured") or {}).get("clearance") or {}).get("robot_to_other_objects_m")}


def look_reading(e, cd, t):
    """What the recorded row says about the look an episode abstained at."""
    L, objs, ev = e["looks"][cd][-1], t["objects"], e.get("event") or {}
    seen = {h["true"] for h in L.get("harness_clusters") or []}
    displaced = {x["object"] for x in ev.get("moved", [])}
    carried = {m["name"] for m in e["moves"]}
    rows = []
    for i, o in enumerate(L.get("objects") or []):
        if o.get("status") in ("accepted", "reacquired", "held"):
            continue
        rows.append({"object": objs[i], "status": o.get("status"), "why": o.get("why"), "fits": o.get("fits"), "needed": i in (L.get("need") or []), "cluster_under_the_true_object": objs[i] in seen,
                     "displaced_by_the_event": objs[i] in displaced, "carried_before": objs[i] in carried})
    return {"why_abstain": L.get("why_abstain"), "after_moves": len(e["moves"]), "event": ev.get("kind"), "both_look_alikes_displaced": bool(ev.get("look_alikes_both_displaced")), "overviews": len(e.get("views") or []),
            "last_move_complete": bool(e["moves"] and e["moves"][-1]["complete"]), "objects": rows}


def look_class_recorded(r):
    """A class from the recorded row alone (the telemetry refines it): the first object not accepted that is needed, else the first."""
    if not r["objects"]:
        return "other"
    o = next((x for x in r["objects"] if x["needed"]), r["objects"][0])
    if r["both_look_alikes_displaced"] or o["status"] == "ambiguous":
        return "identity ambiguity"
    if not o["cluster_under_the_true_object"]:
        return "no cluster under the object (occlusion, view or perception miss: not separable from the row)"
    if set(o.get("why") or []) & {"footprint", "height", "few points"}:
        return "pose estimation failure"
    return "other"


# --------------------------------------------------------------------------------------------------------------- audit
def audit():
    res, tasks = _f061()
    out = {"feature": "V2-F062", "source": "traces/v2/f061/compose (F061's held-out evaluation, 437 valid resolvable tasks); `fixed` is F057", "tasks": len(res), "levels": {}}
    for lv in LEVELS:
        L = out["levels"][lv] = {}
        for arm in (BASE, OTHER):
            cd = f"{arm}@{lv}"
            E = {k: v[cd] for k, v in res.items()}
            mv = [(k, e, j, move_reading(e, cd, m)) for k, e in E.items() for j, m in enumerate(e["moves"])]
            bad = [x for x in mv if not x[3]["complete"]]
            box = [x[3] for x in mv if x[3]["grasped"] and not x[3]["stop"] and x[3]["look_yaw_error_rad"] is not None]
            late = {k: look_reading(e, cd, tasks[k.split("/")[1]]) for k, e in E.items() if outcome(e) == "perception abstain (later)"}
            A = L[arm] = {
                "outcomes": dict(Counter(outcome(e) for e in E.values())),
                "episodes_failed": int(sum(not e["complete"] for e in E.values())),
                "episodes_with_a_failed_move": int(sum(any(failed_move(m) for m in e["moves"]) for e in E.values())),
                "episodes_failed_after_a_failed_move": int(sum(not e["complete"] and any(failed_move(m) for m in e["moves"]) for e in E.values())),
                "episodes_complete_despite_a_failed_move": int(sum(e["complete"] and any(failed_move(m) for m in e["moves"]) for e in E.values())),
                "moves": len(mv), "moves_not_complete": len(bad),
                "moves_not_complete_by_reason": dict(Counter("no grasp: " + str(x[3]["stop"]) if not x[3]["grasped"] else str(x[3]["reason"]) for x in bad)),
                "moves_not_complete_by_object": dict(Counter(x[3]["object"] for x in bad)), "moves_by_object": dict(Counter(x[3]["object"] for x in mv)),
                "moves_not_complete_by_move_index": dict(Counter(x[2] for x in bad)),
                "box_moves_by_yaw_error_of_the_deciding_look": {f"{lo}-{hi} rad": {"moves": int(sum(lo <= abs(m["look_yaw_error_rad"]) < hi for m in box)), "not_complete": int(sum(lo <= abs(m["look_yaw_error_rad"]) < hi and not m["complete"] for m in box))}
                                                                for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, YAW_FLIP_RAD), (YAW_FLIP_RAD, 9))},
                "yaw_flip_moves": [{"task": k, "move": j, **{f: m[f] for f in ("object", "decided_on", "look_yaw_error_rad", "held_yaw_error_rad", "final_yaw_error_rad", "final_xy_error_m", "reason", "complete")}} for k, _, j, m in mv if m["yaw_flip"]],
                "quantiles_complete_vs_not": {f: {"complete": _q([m[f] for _, _, _, m in mv if m["complete"]]), "not_complete": _q([m[f] for _, _, _, m in mv if m["grasped"] and not m["stop"] and not m["complete"]])}
                                              for f in ("aim_error_m", "look_xy_error_m", "moved_in_grasp_m", "final_xy_error_m", "steps")},
                "later_look_abstentions": {"episodes": len(late), "class_from_the_row": dict(Counter(look_class_recorded(r) for r in late.values())), "why_abstain": dict(Counter(r["why_abstain"] for r in late.values())),
                                           "after_moves": dict(Counter(r["after_moves"] for r in late.values())), "event": dict(Counter(str(r["event"]) for r in late.values())),
                                           "both_look_alikes_displaced": int(sum(r["both_look_alikes_displaced"] for r in late.values())), "with_an_overview": int(sum(r["overviews"] > 0 for r in late.values())),
                                           "after_a_failed_last_move": int(sum(not r["last_move_complete"] for r in late.values()))},
            }
            if arm == BASE:
                A["failed_episodes"] = {k: {"outcome": outcome(e), "kind": tasks[k.split("/")[1]]["kind"], "moves": [move_reading(e, cd, m) for m in e["moves"]], "event": (e.get("event") or {}).get("kind"),
                                            "steps": e["steps"], **({"later_look": late[k]} if k in late else {})} for k, e in E.items() if not e["complete"]}
        L["paired"] = {"both_complete": int(sum(v[f"{BASE}@{lv}"]["complete"] and v[f"{OTHER}@{lv}"]["complete"] for v in res.values())), "only_fixed": int(sum(v[f"{BASE}@{lv}"]["complete"] and not v[f"{OTHER}@{lv}"]["complete"] for v in res.values())),
                       "only_sized": int(sum(not v[f"{BASE}@{lv}"]["complete"] and v[f"{OTHER}@{lv}"]["complete"] for v in res.values())), "neither": int(sum(not v[f"{BASE}@{lv}"]["complete"] and not v[f"{OTHER}@{lv}"]["complete"] for v in res.values()))}
    out["recorded_per_episode"] = ["task id, seed, set, kind, condition, reset hash", "the plan (objects, targets, grasp candidates) and every refusal with its checks",
                                   "per move: candidate, steps, grasp result, hand-to-object errors at the grasp, placement result and reason, final xy and yaw error, uprightness, monitor stop, the look it was decided on",
                                   "per move (F061): the planner's check on the true scene and the smallest true distances during the move",
                                   "per look: every object's status and reasons, the estimate's error against the true pose, identity scores, and at an abstaining look the true object under each cluster",
                                   "the harness event (which object, from where to where), overviews taken, goals met at the end"]
    out["missing_from_the_recorded_rows"] = ["robot and object trajectories (only start and end summaries)", "the policy's actions and its inputs", "object motion after the release and speed at the end of a move",
                                             "whether an object was physically visible to each camera at a look (only whether a cluster was found near it)", "the step at which each look and the event happened",
                                             "whether a repeated run of the same task gives the same result (each task was run once per arm)"]
    out["answerable_offline"] = ["which episodes fail after an accepted move and with which recorded reason", "whether a failed placement follows a wrong yaw or position estimate at the deciding look",
                                 "whether a later-look abstention follows a harness displacement of look-alikes (a mandated abstention)", "the identity scores of the three identity cases"]
    out["needs_new_runs"] = ["run-to-run variation", "trajectory-level classification of placement failures (release, motion after release, topple)", "visibility at an abstaining look", "a scripted reference for the same tasks"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for lv in LEVELS:
        a = out["levels"][lv][BASE]
        print(lv, a["outcomes"], "\n  moves not complete", a["moves_not_complete_by_reason"], "\n  yaw", a["box_moves_by_yaw_error_of_the_deciding_look"], "\n  later", a["later_look_abstentions"]["class_from_the_row"])


# --------------------------------------------------------------------------------------------------------------- tasks
def select():
    """The stratified subset, from F057's recorded outcomes at nominal noise in F061's evaluation. A task belongs to the
    first stratum (in STRATA's order) it qualifies for; within a stratum tasks are drawn at random (SEED)."""
    res, tasks = _f061()
    rng, taken, out = np.random.default_rng(SEED), set(), {}
    n, c = f"{BASE}@nominal", f"{BASE}@clean"

    def draw(name, pool, must=()):
        pool = sorted(k for k in pool if k not in taken and k.split("/")[1] not in must)
        first = [k for k in sorted(res) if k.split("/")[1] in must]
        pick = first + [pool[i] for i in sorted(rng.permutation(len(pool))[:max(0, STRATA[name] - len(first))])]
        taken.update(pick)
        out[name] = pick
    draw("identity", [k for k, v in res.items() if k.startswith("twin/") and (v[n].get("event") or {}).get("task_object_displaced") and not (v[n].get("event") or {}).get("look_alikes_both_displaced")], must=IDENTITY_CASES)
    draw("placement", [k for k, v in res.items() if any(m["grasped"] and not m["complete"] and not m["stop"] for m in v[n]["moves"])])
    draw("later_look", [k for k, v in res.items() if outcome(v[n]) == "perception abstain (later)"])
    draw("near_boundary", [k for k, v in res.items() if outcome(v[n]) == "monitor stop" or any((((m.get("measured") or {}).get("clearance") or {}).get("robot_to_other_objects_m") or 1) < 0.002 for m in v[n]["moves"])])
    draw("ordinary_success", [k for k, v in res.items() if all(v[f"{a}@{lv}"]["complete"] for a in (BASE, OTHER) for lv in LEVELS)])
    draw("unstable_in_f061", [k for k, v in res.items() if v[n]["complete"] != v[f"{OTHER}@nominal"]["complete"] and v[n]["plans"][0].get("steps") == v[f"{OTHER}@nominal"]["plans"][0].get("steps")])
    sub = [tasks[k.split("/")[1]] for s in out.values() for k in s]
    inner = [tasks[k.split("/")[1]] for s in out.values() for k in s[:INNER_TASKS_PER_STRATUM]]
    post = sorted(k for k, v in res.items() if any(outcome(v[f"{BASE}@{lv}"]) in ("placement", "monitor stop", "perception abstain (later)") for lv in LEVELS) and k not in taken)
    ref = [tasks[k.split("/")[1]] for k in post]
    d = T62 / "tasks"
    d.mkdir(parents=True, exist_ok=True)
    for name, x in (("subset", sub), ("inner", inner), ("reference_more", ref)):
        (d / f"{name}.json").write_text(json.dumps(x) + "\n")
    info = {"feature": "V2-F062", "source": "F061's held-out tasks (seeds 580000+), now development data: the strata are defined on F057's recorded outcome at nominal noise", "seed": SEED, "strata": STRATA,
            "subset": {s: [k.split("/")[1] for k in v] for s, v in out.items()}, "subset_tasks": len(sub), "inner_tasks": [t["id"] for t in inner],
            "reference_more": {"what": "every other task whose F057 episode ended in a placement failure, a monitor stop or a later-look abstention at either level: scripted reference only", "tasks": len(ref)},
            "recorded_outcome_of_the_subset": {lv: dict(Counter(outcome(res[k][f"{BASE}@{lv}"]) for v in out.values() for k in v)) for lv in LEVELS},
            "sha256": {f"{name}.json": sha(d / f"{name}.json") for name in ("subset", "inner", "reference_more")}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tasks.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "subset"}, indent=1))


# -------------------------------------------------------------------------------------------------------------- freeze
RUN_SH = r"""#!/bin/bash
# F062 frozen diagnostic runs (docs/v2_f062/protocol.json). F057's episode (`fixed`), unchanged, under read-only telemetry.
#   phase A  three policy workers, one per repetition (separate processes), the 60-task subset at clean and nominal
#   phase B  the scripted reference: two repetitions on the subset, one on the other post-acceptance failures; and the
#            in-process repetition (inner=2) of the learned policy on 12 subset tasks at nominal
# At most three policy servers at a time (16 GB GPU: measured capacity in F061). A watchdog aborts a worker that writes
# no row for 20 minutes (PYTHONFAULTHANDLER prints its stack to the log); a stopped shard is started again, up to three times.
cd /home/user/workspace/robot_policy/robot-agent
export MUJOCO_GL=egl OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1
PY=/home/user/miniconda3/envs/robocasa/bin/python; R=traces/v2/f062; C=fixed@clean,fixed@nominal
mkdir -p $R/runs
( while true; do sleep 120; for p in $(pgrep -f "[v]2_f062_worker.py compose"); do f=$(tr '\0' '\n' < /proc/$p/cmdline | sed -n 4p); [ -f "$f" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$f") )); up=$(ps -o etimes= -p $p | tr -d ' ')
    if [ "$age" -gt 1200 ] && [ "${up:-0}" -gt 1200 ]; then echo "$(date) ABORT $p $f age=$age" >> $R/watchdog.log; kill -ABRT $p; fi; done; done ) &
WD=$!
job() {  # name tasks conds extra...: rows wanted = tasks x inner
  local name=$1 T=$2 conds=$3; shift 3
  local inner=1; for x in "$@"; do case $x in inner=*) inner=${x#inner=};; esac; done
  local want=$(( $($PY -c "import json;print(len(json.load(open('$T'))))") * inner ))
  for try in 1 2 3; do
    have=$(cat $R/runs/$name.jsonl 2>/dev/null | wc -l); [ "$have" -ge "$want" ] && return 0
    echo "=== start $try $(date)" >> $R/runs/$name.log
    $PY v2_f062_worker.py compose $R/runs/$name.jsonl $T 0 100000 conds=$conds "$@" >> $R/runs/$name.log 2>&1
  done
}
pids=""
for k in 0 1 2; do job policy_rep$k $R/tasks/subset.json $C & pids="$pids $!"; sleep 60; done
wait $pids
pids=""
job scripted_rep0 $R/tasks/subset.json $C scripted=1 & pids="$pids $!"
job scripted_rep1 $R/tasks/subset.json $C scripted=1 & pids="$pids $!"
job scripted_more $R/tasks/reference_more.json $C scripted=1 & pids="$pids $!"
job policy_inner $R/tasks/inner.json fixed@nominal inner=2 & pids="$pids $!"
wait $pids
kill $WD
date > $R/done
"""


def freeze():
    (T62).mkdir(parents=True, exist_ok=True)
    (T62 / "run.sh").write_text(RUN_SH)
    (T62 / "run.sh").chmod(0o755)
    tk = json.loads((OUT / "tasks.json").read_text())
    P = {
        "feature": "V2-F062", "kind": "diagnostic only: F057's episode is run unchanged under read-only telemetry and analysed afterwards. No controller, planner, observer, policy, threshold, identity rule or monitor is changed; nothing is a candidate for adoption",
        "baseline": "F057 (`fixed`) remains the official baseline; F058, F059 and F061 are not adopted; F061's `sized` rows are a secondary comparison in the offline audit only",
        "question": "why do accepted actions fail to produce completion, especially at nominal noise, and how much does the outcome of an identical task vary from run to run",
        "phase_1_audit": {"source": "traces/v2/f061/compose, F061's held-out evaluation (437 valid resolvable tasks, each arm and level once)", "output": "docs/v2_f062/audit.json", "sha256": sha(OUT / "audit.json"),
                          "done_before_the_freeze": True},
        "pilot_before_the_freeze": {"what": "one seen task (similar_swap_581037) twice in one process with the learned policy, two seen tasks twice with the scripted experts, and the `inference` check; in traces/v2/f062/pilot, not part of the runs",
                                    "observed": ["with the learned policy the two repetitions have identical simulator states and an identical first look, but the two fixed policy cameras' images differ at the first inference (3 and 4 of 65536 pixels by one grey level), the action chunk differs (up to 0.004) and the runs diverge",
                                                 "an identical request gives a bit-identical reply, repeated and across two server processes: inference is already deterministic, so there is no deterministic-inference arm",
                                                 "with the scripted experts the two repetitions are identical step by step"]},
        "runs": {
            "tasks": tk, "conditions": ["fixed@clean", "fixed@nominal"], "worker": "v2_f062_worker.py compose (v2_f057_worker.run under taps)",
            "held_fixed": "policy checkpoint joint_s1000 (f038_joint_s1000/032000), planner, observer, monitors, the 750-step horizon, the task reset, the harness event, the perturbation seed (the task's seed) and the policy's sampling seeds (seed*100 + move, as every earlier evaluation) are the same in every repetition",
            "policy_repetitions": {"repetitions": REPS, "how": "three separate processes, each running the whole subset at both levels once", "episodes": tk["subset_tasks"] * 2 * REPS},
            "in_process_repetition": {"tasks": len(tk["inner_tasks"]), "how": "the first two tasks of each stratum, nominal, twice in the same process (same simulator objects and policy server)", "episodes": len(tk["inner_tasks"]) * 2},
            "scripted_reference": {"what": "the scripted experts in place of the learned policy, everything else F057: a reference for whether the same pipeline completes when manipulation is accurate. Not a prediction of what the learned policy can do",
                                   "episodes": tk["subset_tasks"] * 2 * 2 + tk["reference_more"]["tasks"] * 2},
            "concurrency": "at most three policy servers at a time; phase B runs three scripted workers and one policy worker (the same GPU memory as three policy workers)",
            "telemetry": "see v2_f062_worker.py: per step qpos, action, hand, fingers, object poses; per policy inference hashes of every input and output; per look true poses and ray-cast visibility per camera; per move true poses before and after and speeds; F061's true-scene planner check and true clearances",
            "source_of_truth": "the MuJoCo state of the episode's own simulator, read after the controller's decision; never returned to the controller",
            "incidents": "a worker that hangs is aborted by the watchdog after 20 minutes without a row and restarted by the script; every abort, crash and restart is reported with its log"},
        "definitions": {
            "failed_accepted_move": "a move the planner accepted that ends with a monitor stop, without a grasp, or with a placement the harness does not count (v2_f035's result)",
            "placement_classes": PLACEMENT_CLASSES,
            "placement_rules_in_order": [
                "E: the controller's record and the true state disagree: the move is recorded as failed but the object is upright within PLACED_M of the target at the end of the move, or recorded as complete but it is not",
                "B: the deciding look's yaw error exceeds YAW_FLIP_RAD, or the grasp was aimed more than AIM_M from the object's true position, or the object's true position at the start of the move is more than AIM_M from the estimate used",
                "C: a monitor stop, or contact measured (true distance <= 0), on a move that the planner rejects on the true scene or whose selected candidate has negative clearance on the true scene",
                "D: after the fingers opened the object was upright within PLACED_M of the target at some step and is not at the end of the move or of the episode; or it is displaced by more than MOVED_AFTER_M after the move that placed it without being moved again",
                "A: none of the above and the planner accepts the move on the true scene: sub-typed by the recorded reason (no grasp, slip, alignment, release timing, unstable final placement, monitor stop)",
                "F: anything else"],
            "supporting_evidence": "for A: whether the scripted reference completes the same move (same task, level, object and move number); a scripted success shows the target was executable, not that the learned policy could execute it",
            "look_classes": LOOK_CLASSES,
            "look_rules_in_order": [
                "identity ambiguity: both look-alikes were displaced by the event, or the observer's status of the object is `ambiguous` (genuinely unobservable when both look-alikes were displaced: a mandated abstention)",
                "unexpected object motion is recorded as a contributor whenever the object's true position is more than AIM_M from the controller's last accepted estimate; it is the class only when none of the rules below applies",
                "camera viewpoint limitation: less than IN_IMAGE_MIN of the object's samples are inside every camera's image",
                "true geometric occlusion: less than SEEN_LOW of the samples are seen by every camera (blocked by the robot or by another object: recorded)",
                "perception miss: at least SEEN_MIN seen by some camera and no cluster under the true object",
                "pose estimation failure: a cluster under the true object is rejected for its footprint, height or number of points",
                "observation or recovery budget limitation: the look was uncertain, no overview was taken and the step budget did not allow one",
                "other: none of these (partial occlusion between SEEN_LOW and SEEN_MIN is reported under this class with its share)"],
            "constants": {"YAW_FLIP_RAD": YAW_FLIP_RAD, "AIM_M": AIM_M, "PLACED_M": PLACED_M, "UPRIGHT_Z": UPRIGHT_Z, "MOVED_AFTER_M": MOVED_AFTER_M, "SETTLED_M_S": SETTLED_M_S, "SETTLED_RAD_S": SETTLED_RAD_S,
                          "SEEN_MIN": SEEN_MIN, "SEEN_LOW": SEEN_LOW, "IN_IMAGE_MIN": IN_IMAGE_MIN},
            "constants_chosen_from": "the offline audit of F061's recorded rows (yaw errors are bimodal: below 0.3 rad or near 1.5 rad) and the harness's own tolerances; none from the diagnostic runs"},
        "variance_plan": {
            "per_task_and_level": "outcomes of the three process repetitions: all complete, all fail, or mixed (unstable)",
            "reported": ["share of unstable tasks per level and stratum", "share of failures reproduced in all repetitions", "changes of the terminal category", "the first policy inference whose inputs differ and which input (state, goal, image), the first step at which simulator states differ, the first decision that differs (look status, plan, candidate)",
                         "between-repetition variance of completion; the within-task variance component", "the minimum detectable paired difference for a future evaluation of n tasks with one run per arm, and with k runs per arm"],
            "intervals": "bootstrap over tasks (the repetitions of a task stay together), 10000 resamples, seed 62",
            "caveat": "the subset is stratified toward failures, so its unstable share is reported per stratum and is not an estimate for the whole task distribution; F061's two arms on 437 tasks give a second, population-level bound (discordant pairs include any arm effect)"},
        "recoverability": "one primary category per failed F057 nominal episode of F061's evaluation (179 of 437), from the audit refined by the telemetry classes where a subset task shows them; theoretical bound (all recovered), evidence-supported bound (scripted reference or replay supports recovery), and no measured closed-loop gain (F062 changes nothing)",
        "identity_audit": {"cases": list(IDENTITY_CASES), "what": "the recorded identity scores and decisions, whether the wrong identity reached planning, a feasibility check or a move, and whether the three repetitions reproduce it"},
        "limits": ["the diagnostic episodes are new runs of the same tasks; a recorded failure of F061's evaluation is not replayed exactly (runs are not reproducible, which is itself measured)",
                   "the subset is chosen on recorded outcomes and is not a random sample", "scripted completion is a reference, never a claimed policy gain"],
        "statistics_seed": SEED, "bootstrap": BOOT,
        "exploratory": "the summary code (v2_f062_study.summary) is written after this freeze, on the definitions above; v2_f062_study.py is therefore not in the frozen file list. Any analysis added after the runs are read, and any change of a definition, is marked exploratory in the findings and the manifest",
    }
    (OUT / "protocol.json").write_text(json.dumps(P, indent=1) + "\n")
    files = ["v2_f062_worker.py", "v2_f061_worker.py", "v2_f057_worker.py", "v2_f057_observer.py", "v2_f058_worker.py", "v2_f035_train.py", "docs/v2_f062/protocol.json", "docs/v2_f062/audit.json", "docs/v2_f062/tasks.json",
             "traces/v2/f062/run.sh", "traces/v2/f062/tasks/subset.json", "traces/v2/f062/tasks/inner.json", "traces/v2/f062/tasks/reference_more.json"]
    (T62 / "freeze_hashes.txt").write_text("".join(f"{sha(ROOT / f)}  {f}\n" for f in files))
    print("protocol sha256", sha(OUT / "protocol.json"))


# ------------------------------------------------------------------------------------------ the diagnostic runs (F062)
RUNS = T62 / "runs"
POLICY, SCRIPTED = [f"policy_rep{k}" for k in range(REPS)], ("scripted_rep0", "scripted_rep1", "scripted_more")


def _rows(name):
    p = RUNS / f"{name}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _traj(name, tid, cd, inner=0):
    p = RUNS / f"{name}.jsonl.traj" / f"{tid}__{cd}__{inner}.npz"
    return np.load(p) if p.exists() else None


def _done(e):
    return bool(e.get("complete"))


def _boot(vals, f=np.mean, seed=SEED):
    """Percentile interval of f over tasks (each element of vals is one task's value or array of repetitions)."""
    if not len(vals):
        return None
    rng, n = np.random.default_rng(seed), len(vals)
    xs = [f([vals[i] for i in rng.integers(0, n, n)]) for _ in range(BOOT)]
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]


def events(e, cd):
    """The controller's decisions of an episode in order: looks (statuses), moves (object, candidate), the end."""
    ev = [(L["f062"]["step"], 0, "look", (tuple(o.get("status") for o in L.get("objects") or []), bool(L.get("abstain")))) for L in e["looks"][cd]]
    ev += [(m["f062"]["step_start"], 1, "move", (m["name"], m["candidate"])) for m in e["moves"]]
    ev.sort(key=lambda x: (x[0], x[1]))
    plan = tuple((x["object"], x["candidate"]) for x in (e["plans"][0].get("steps") or [])) if e["plans"] else None
    return [("plan", plan, 0)] + [(k, v, st) for st, _, k, v in ev] + [("end", e["end"], e["f062"]["steps_recorded"])]


def divergence(a, b, cd, za, zb):
    """Where two runs of the same task first differ: policy inputs, simulator state, decision."""
    out = {"same_end": a["end"] == b["end"], "same_completion": _done(a) == _done(b), "steps": [a["steps"], b["steps"]]}
    ca, cb = a["f062"]["policy_calls"], b["f062"]["policy_calls"]
    k = next((i for i, (x, y) in enumerate(zip(ca, cb)) if any(x[f] != y[f] for f in ("step", "state", "goal", "images", "first_action", "rest_of_chunk"))), None)
    if k is not None:
        x, y = ca[k], cb[k]
        out["first_policy_call_that_differs"] = {"call": k, "step": x["step"], "inputs_that_differ": [f for f in ("step", "state", "goal") if x[f] != y[f]] + [f"image:{c}" for c in x["images"] if x["images"][c] != y["images"].get(c)],
                                                 "output_differs": x["first_action"] != y["first_action"] or x["rest_of_chunk"] != y["rest_of_chunk"]}
    else:
        out["first_policy_call_that_differs"] = None if len(ca) == len(cb) else {"call": min(len(ca), len(cb)), "inputs_that_differ": ["number of calls"]}
    if za is not None and zb is not None:
        n = min(len(za["qpos"]), len(zb["qpos"]))
        d = np.abs(za["qpos"][:n] - zb["qpos"][:n]).max(1) if n else np.zeros(0)
        out["first_step_simulator_state_differs"] = int(np.argmax(d > 0)) if (d > 0).any() else (None if len(za["qpos"]) == len(zb["qpos"]) else n)
        out["identical_trajectory"] = bool(len(za["qpos"]) == len(zb["qpos"]) and not (d > 0).any())
        if "req_image_agentview" in za.files and "req_image_agentview" in zb.files:
            out["first_request_pixels_differing"] = {c[10:]: int((np.abs(za[c].astype(int) - zb[c].astype(int)).max(-1) > 0).sum()) for c in za.files if c.startswith("req_image_")}
            out["first_request_largest_pixel_difference"] = int(max(np.abs(za[c].astype(int) - zb[c].astype(int)).max() for c in za.files if c.startswith("req_image_")))
    ea, eb = events(a, cd), events(b, cd)
    j = next((i for i, (x, y) in enumerate(zip(ea, eb)) if x[:2] != y[:2]), None if len(ea) == len(eb) else min(len(ea), len(eb)))
    out["first_decision_that_differs"] = None if j is None else {"index": j, "kind": ea[j][0] if j < len(ea) else "end", "step": ea[j][2] if j < len(ea) else None,
                                                                 "a": str(ea[j][1])[:160] if j < len(ea) else None, "b": str(eb[j][1])[:160] if j < len(eb) else None}
    return out


def _stratum_of():
    T = json.loads((OUT / "tasks.json").read_text())
    return {i: s for s, v in T["subset"].items() for i in v}


def variance():
    strat, out = _stratum_of(), {}
    P = [{r["id"]: r for r in _rows(n)} for n in POLICY]
    ids = [i for i in strat if all(i in p for p in P)]
    out["tasks_with_all_repetitions"], out["tasks_missing_a_repetition"] = len(ids), sorted(set(strat) - set(ids))
    for lv in LEVELS:
        cd = f"{BASE}@{lv}"
        ok = [i for i in ids if all(p[i]["conditions"][cd].get("valid") for p in P)]
        y = {i: [int(_done(p[i]["conditions"][cd])) for p in P] for i in ok}
        cat = {i: [outcome(p[i]["conditions"][cd]) for p in P] for i in ok}
        pair = lambda v: float(np.mean([v[a] != v[b] for a in range(REPS) for b in range(a + 1, REPS)]))       # noqa: E731
        within = lambda v: float(np.var(v, ddof=1))                                                            # noqa: E731
        L = out[lv] = {"tasks": len(ok), "excluded_invalid_reset": sorted(set(ids) - set(ok)),
                       "completion_by_repetition": [int(sum(v[k] for v in y.values())) for k in range(REPS)],
                       "all_complete": int(sum(sum(v) == REPS for v in y.values())), "all_fail": int(sum(sum(v) == 0 for v in y.values())), "mixed": int(sum(0 < sum(v) < REPS for v in y.values())),
                       "unstable_share": float(np.mean([0 < sum(v) < REPS for v in y.values()])), "unstable_share_ci95": _boot([float(0 < sum(v) < REPS) for v in y.values()]),
                       "pairwise_disagreement": float(np.mean([pair(v) for v in y.values()])), "pairwise_disagreement_ci95": _boot([pair(v) for v in y.values()]),
                       "within_task_variance": float(np.mean([within(v) for v in y.values()])), "within_task_variance_ci95": _boot([within(v) for v in y.values()]),
                       "failures_in_repetition_0": int(sum(v[0] == 0 for v in y.values())), "of_those_failing_in_every_repetition": int(sum(sum(v) == 0 for v in y.values())),
                       "tasks_whose_terminal_category_changes": int(sum(len(set(c)) > 1 for c in cat.values())),
                       "tasks_failing_every_time_with_a_changing_category": int(sum(sum(y[i]) == 0 and len(set(cat[i])) > 1 for i in ok)),
                       "by_stratum": {s: {"tasks": int(sum(strat[i] == s for i in ok)), "all_complete": int(sum(strat[i] == s and sum(y[i]) == REPS for i in ok)), "all_fail": int(sum(strat[i] == s and sum(y[i]) == 0 for i in ok)),
                                          "mixed": int(sum(strat[i] == s and 0 < sum(y[i]) < REPS for i in ok)), "pairwise_disagreement": float(np.mean([pair(y[i]) for i in ok if strat[i] == s] or [0]))} for s in STRATA},
                       "per_task": {i: {"stratum": strat[i], "complete": y[i], "outcome": cat[i], "steps": [p[i]["conditions"][cd]["steps"] for p in P]} for i in ok}}
        dv = []
        for i in ok:
            for a, b in ((0, 1), (0, 2), (1, 2)):
                dv.append(divergence(P[a][i]["conditions"][cd], P[b][i]["conditions"][cd], cd, _traj(POLICY[a], i, cd), _traj(POLICY[b], i, cd)))
        fc = [d["first_policy_call_that_differs"] for d in dv]
        L["divergence_between_process_repetitions"] = {
            "pairs": len(dv), "identical_trajectory": int(sum(bool(d.get("identical_trajectory")) for d in dv)), "pairs_with_a_policy_call": int(sum(c is not None for c in fc)),
            "first_differing_call_is_the_first_call": int(sum(c is not None and c["call"] == 0 for c in fc)),
            "inputs_that_differ_at_the_first_differing_call": dict(Counter(",".join(sorted(x.split(":")[0] for x in set(c["inputs_that_differ"]))) for c in fc if c is not None)),
            "simulator_state_identical_until_that_call": int(sum(c is not None and d.get("first_step_simulator_state_differs") is not None and d["first_step_simulator_state_differs"] >= c.get("step", 0) for c, d in zip(fc, dv))),
            "first_request_pixels_differing": _q([sum(d["first_request_pixels_differing"].values()) for d in dv if "first_request_pixels_differing" in d]),
            "first_request_largest_pixel_difference": dict(Counter(d["first_request_largest_pixel_difference"] for d in dv if "first_request_largest_pixel_difference" in d)),
            "first_step_simulator_state_differs": _q([d.get("first_step_simulator_state_differs") for d in dv]),
            "first_decision_that_differs": dict(Counter((d["first_decision_that_differs"] or {}).get("kind", "none") for d in dv)),
            "step_of_the_first_decision_that_differs": _q([(d["first_decision_that_differs"] or {}).get("step") for d in dv])}
    # the same task twice inside one process
    I = {}
    for r in _rows("policy_inner"):
        I.setdefault(r["id"], {})[r["inner"]] = r["conditions"][f"{BASE}@nominal"]
    dv = [divergence(v[0], v[1], f"{BASE}@nominal", _traj("policy_inner", i, f"{BASE}@nominal", 0), _traj("policy_inner", i, f"{BASE}@nominal", 1)) for i, v in I.items() if len(v) == 2 and v[0].get("valid")]
    out["in_process_repetition_nominal"] = {"tasks": len(dv), "identical_trajectory": int(sum(bool(d.get("identical_trajectory")) for d in dv)), "same_completion": int(sum(d["same_completion"] for d in dv)), "same_end": int(sum(d["same_end"] for d in dv)),
                                            "first_differing_call_is_the_first_call": int(sum((d["first_policy_call_that_differs"] or {}).get("call") == 0 for d in dv)),
                                            "inputs_that_differ": dict(Counter(",".join(sorted(x.split(":")[0] for x in set((d["first_policy_call_that_differs"] or {}).get("inputs_that_differ", [])))) for d in dv)),
                                            "first_request_pixels_differing": _q([sum(d["first_request_pixels_differing"].values()) for d in dv if "first_request_pixels_differing" in d])}
    # the scripted reference twice (two processes)
    S0, S1 = ({r["id"]: r for r in _rows(n)} for n in SCRIPTED[:2])
    dv = [divergence(S0[i]["conditions"][f"{BASE}@{lv}"], S1[i]["conditions"][f"{BASE}@{lv}"], f"{BASE}@{lv}", _traj(SCRIPTED[0], i, f"{BASE}@{lv}"), _traj(SCRIPTED[1], i, f"{BASE}@{lv}"))
          for i in S0 if i in S1 for lv in LEVELS if S0[i]["conditions"][f"{BASE}@{lv}"].get("valid")]
    out["scripted_reference_two_processes"] = {"episodes": len(dv), "identical_trajectory": int(sum(bool(d.get("identical_trajectory")) for d in dv)), "same_end": int(sum(d["same_end"] for d in dv)), "same_completion": int(sum(d["same_completion"] for d in dv))}
    # what a future paired evaluation can detect
    res, _ = _f061()
    pop = {}
    for lv in LEVELS:
        disc = float(np.mean([v[f"{BASE}@{lv}"]["complete"] != v[f"{OTHER}@{lv}"]["complete"] for v in res.values()]))
        net = float(np.mean([int(v[f"{OTHER}@{lv}"]["complete"]) - int(v[f"{BASE}@{lv}"]["complete"]) for v in res.values()]))
        var = disc - net ** 2
        pop[lv] = {"f061_discordant_share_of_437": disc, "variance_of_a_paired_task_difference": var,
                   "minimum_detectable_difference_points (80% power, two-sided 5%)": {f"{n} tasks, {k} run(s) per arm": float(100 * 2.80 * np.sqrt(var / (n * k))) for n in (437, 900) for k in (1, 3)},
                   "tasks_needed_for_+3_points": {f"{k} run(s) per arm": int(np.ceil(var / k * (2.80 / 0.03) ** 2)) for k in (1, 3)}}
    out["future_evaluation"] = {"basis": "F061's two arms on 437 tasks: a discordant pair is run-to-run variation plus any arm effect (the net effect was 0.0 and +0.5 points), so this is an upper bound on pure run-to-run variation",
                                "repetitions_assumed_to_average": "k runs per arm divide the variance by k only if all of it is run-to-run; a between-arm effect that differs by task does not average out", **pop}
    return out


# ---------------------------------------------------------------------------------------------- placement / manipulation
def _release(z, s0, s1):
    """Step (absolute) at which the fingers reopened inside a move, or None."""
    f = z["finger"][s0:s1]
    if len(f) < 3:
        return None
    k = int(np.argmin(f))
    opened = np.nonzero(f[k:] >= f[k] + 0.6 * (f[0] - f[k]))[0]
    return None if f[0] - f[k] < 1e-4 or not len(opened) else int(s0 + k + opened[0])


def classify_move(e, cd, m, z, objects, later_moved=False):
    """One failed accepted move -> (class letter, sub-type, evidence). Rules of the protocol, in order."""
    r, f = move_reading(e, cd, m), m.get("f062") or {}
    o, tgt = m["name"], f.get("target")
    ev = {"reason": "no grasp" if not m["grasped"] else (r["stop"] and "monitor stop") or r["reason"], "yaw_error_of_the_deciding_look_rad": r["look_yaw_error_rad"], "aim_error_m": r["aim_error_m"]}
    after = (f.get("after") or {}).get(o)
    placed = None
    if after is not None and tgt is not None:
        ev["true_xy_error_at_the_end_m"] = float(np.hypot(after["pos"][0] - tgt[0], after["pos"][1] - tgt[1]))
        ev["upright_at_the_end"] = bool(after["up_z"] >= UPRIGHT_Z)
        placed = bool(ev["true_xy_error_at_the_end_m"] <= PLACED_M and ev["upright_at_the_end"])
        sp = (f.get("speed_after") or {}).get(o) or {}
        ev["still_moving_at_the_end"] = bool(sp.get("linear_m_s", 0) > SETTLED_M_S or sp.get("angular_rad_s", 0) > SETTLED_RAD_S)
    before = (f.get("before") or {}).get(o)
    est = f.get("estimate")
    start_gap = None if before is None or est is None else float(np.hypot(before["pos"][0] - est[0], before["pos"][1] - est[1]))
    ev["true_position_minus_estimate_at_the_start_m"] = start_gap
    meas = m.get("measured") or {}
    ts, cl = meas.get("true_scene") or {}, meas.get("clearance") or {}
    contact = bool(m.get("stop")) or min(cl.get("robot_to_other_objects_m", 1), cl.get("moved_object_to_other_objects_m", 1)) <= 0
    ev["planner_accepts_on_the_true_scene"], ev["contact_or_stop"] = ts.get("planner_accepts_the_move"), contact
    was_placed = None
    if z is not None and tgt is not None and o in objects and "step_start" in f:
        rel = _release(z, f["step_start"], f["step_end"])
        ev["release_step_in_move"] = None if rel is None else rel - f["step_start"]
        if rel is not None:
            tr = z["obj"][rel:f["step_end"], objects.index(o)]
            was_placed = bool(((np.hypot(tr[:, 0] - tgt[0], tr[:, 1] - tgt[1]) <= PLACED_M) & (tr[:, 4] >= UPRIGHT_Z)).any())
            ev["within_tolerance_and_upright_at_some_step_after_release"] = was_placed
            ev["object_travel_after_release_m"] = float(np.linalg.norm(tr[-1, :3] - tr[0, :3])) if len(tr) else None
    failed_rec = failed_move(m)
    if placed is not None and failed_rec and placed and not m.get("stop"):
        return "E", "recorded as failed, the object is upright within tolerance", ev
    if (r["look_yaw_error_rad"] is not None and abs(r["look_yaw_error_rad"]) > YAW_FLIP_RAD):
        return "B", "yaw estimate of the deciding look", ev
    if (r["aim_error_m"] or 0) > AIM_M or (start_gap or 0) > AIM_M:
        return "B", "position estimate", ev
    if contact and (ts.get("planner_accepts_the_move") is False or (ts.get("clearance_m") is not None and ts["clearance_m"] < 0)):
        return "C", "contact or stop on a move the true scene does not clear", ev
    if was_placed and placed is False:
        return "D", "within tolerance after release, not at the end of the move", ev
    if later_moved:
        return "D", "displaced after the move that placed it", ev
    if ts.get("planner_accepts_the_move"):
        return "A", str(ev["reason"]), ev
    return "F", str(ev["reason"]), ev


def placement():
    strat = _stratum_of()
    ref = {(r["id"], lv): r["conditions"][f"{BASE}@{lv}"] for n in (SCRIPTED[0], SCRIPTED[2]) for r in _rows(n) for lv in LEVELS}
    out = {"what": "every failed accepted move of the learned policy in the three process repetitions of the subset", "levels": {}}
    for lv in LEVELS:
        cd, rows, moves_all, grasped_all = f"{BASE}@{lv}", [], 0, 0
        for k, name in enumerate(POLICY):
            for r in _rows(name):
                e = r["conditions"][cd]
                if not e.get("valid"):
                    continue
                z = _traj(name, r["id"], cd)
                moves_all += len(e["moves"])
                grasped_all += sum(bool(m["grasped"]) for m in e["moves"])
                for j, m in enumerate(e["moves"]):
                    if not failed_move(m):
                        continue
                    c, sub, ev = classify_move(e, cd, m, z, e["f062"]["objects"])
                    rm = (ref.get((r["id"], lv)) or {}).get("moves") or []
                    same = rm[j] if j < len(rm) and rm[j]["name"] == m["name"] else None
                    rows.append({"task": r["id"], "stratum": strat.get(r["id"]), "repetition": k, "move": j, "object": m["name"], "class": c, "sub_type": sub, "episode_end": e["end"], "episode_complete": _done(e),
                                 "scripted_reference_same_move": None if same is None else {"complete": bool(same["complete"]), "stop": same.get("stop"), "candidate_same": same["candidate"] == m["candidate"]}, **ev})
        A = [x for x in rows if x["class"] == "A"]
        out["levels"][lv] = {"moves": moves_all, "failed_accepted_moves": len(rows), "by_class": {f"{c}: {PLACEMENT_CLASSES[c]}": int(sum(x["class"] == c for x in rows)) for c in PLACEMENT_CLASSES},
                             "by_class_and_sub_type": dict(Counter(f"{x['class']}: {x['sub_type']}" for x in rows)),
                             "episode_completes_despite_the_failed_move": int(sum(x["episode_complete"] for x in rows)),
                             "class_A_with_a_scripted_reference_of_the_same_move": int(sum(x["scripted_reference_same_move"] is not None for x in A)),
                             "class_A_reference_completed_the_move": int(sum(bool((x["scripted_reference_same_move"] or {}).get("complete")) for x in A)),
                             "true_xy_error_at_the_end_m": {c: _q([x.get("true_xy_error_at_the_end_m") for x in rows if x["class"] == c]) for c in PLACEMENT_CLASSES},
                             "not_upright_at_the_end": {c: int(sum(x.get("upright_at_the_end") is False for x in rows if x["class"] == c)) for c in PLACEMENT_CLASSES},
                             "still_moving_at_the_end": int(sum(bool(x.get("still_moving_at_the_end")) for x in rows)),
                             "by_object": dict(Counter(x["object"] for x in rows)), "failed_moves": rows}
    return out


# ------------------------------------------------------------------------------------------------------- later looks
def classify_look(e, cd, t):
    """An episode that ended at a later look without a state -> (class, mandated, evidence). Rules of the protocol."""
    import v2_f053_worker as W53
    import v2_f057_worker as W57
    L, objs, ev0 = e["looks"][cd][-1], t["objects"], e.get("event") or {}
    r = look_reading(e, cd, t)
    if not r["objects"]:
        return "other", False, {"why_abstain": r["why_abstain"]}
    o = next((x for x in r["objects"] if x["needed"]), r["objects"][0])
    vis = (L.get("f062") or {}).get("visibility", {}).get(o["object"], {})
    seen = {c: (n["seen_in_image"] / n["samples"] if n["samples"] else 0.0) for c, n in vis.items()}
    inimg = {c: (n["in_image"] / n["samples"] if n["samples"] else 0.0) for c, n in vis.items()}
    blk = Counter()
    for n in vis.values():
        blk.update(n["blocked_by"])
    tr = [(x["f062"]["step"], x["f062"]["truth"][o["object"]]["pos"]) for x in e["looks"][cd] if "f062" in x]
    carried_after_prev = any(m["name"] == o["object"] and m["f062"]["step_start"] >= tr[-2][0] for m in e["moves"]) if len(tr) >= 2 else False
    drift = float(np.linalg.norm(np.array(tr[-1][1][:2]) - np.array(tr[-2][1][:2]))) if len(tr) >= 2 else 0.0
    unexpected = bool(o["displaced_by_the_event"] or (not carried_after_prev and drift > AIM_M))
    budget = bool(L.get("uncertain") and len(e.get("views") or []) < W57.MAX_VIEWS and not L.get("after_overview") and e["steps"] + W53.OVERVIEW_MAX_STEPS + W57.G.PRED_STEPS_PER_MOVE > W57.OFFICIAL_HORIZON)
    ev = {"object": o["object"], "status": o["status"], "why": o["why"], "why_abstain": r["why_abstain"], "best_camera_share_seen": max(seen.values(), default=None), "share_seen_by_camera": seen, "share_in_image_by_camera": inimg,
          "blocked_by": dict(blk), "cluster_under_the_true_object": o["cluster_under_the_true_object"], "unexpected_motion": unexpected, "displaced_by_the_event": o["displaced_by_the_event"], "moved_since_the_previous_look_m": drift,
          "overviews": r["overviews"], "after_moves": r["after_moves"], "last_move_complete": r["last_move_complete"], "up_z": (L.get("f062") or {}).get("truth", {}).get(o["object"], {}).get("up_z")}
    mandated = bool(r["both_look_alikes_displaced"])
    if mandated or o["status"] == "ambiguous":
        return "identity ambiguity", mandated, ev
    if seen and max(inimg.values()) < IN_IMAGE_MIN:
        return "camera viewpoint limitation", False, ev
    if seen and max(seen.values()) < SEEN_LOW:
        return "true geometric occlusion", False, ev
    if seen and max(seen.values()) >= SEEN_MIN and not o["cluster_under_the_true_object"]:
        return "perception miss", False, ev
    if o["cluster_under_the_true_object"] and set(o.get("why") or []) & {"footprint", "height", "few points"}:
        return "pose estimation failure", False, ev
    if budget:
        return "observation or recovery budget limitation", False, ev
    if unexpected:
        return "unexpected object motion", False, ev
    return "other", False, ev


def later_looks():
    _, tasks = _f061()
    out = {"what": "every episode of the learned policy in the three process repetitions of the subset that ended at a later look without a state", "levels": {}}
    for lv in LEVELS:
        cd, rows = f"{BASE}@{lv}", []
        for k, name in enumerate(POLICY):
            for r in _rows(name):
                e = r["conditions"][cd]
                if e.get("valid") and outcome(e) == "perception abstain (later)":
                    c, mand, ev = classify_look(e, cd, tasks[r["id"]])
                    rows.append({"task": r["id"], "repetition": k, "class": c, "mandated_abstention": mand, **ev})
        out["levels"][lv] = {"episodes": len(rows), "by_class": dict(Counter(x["class"] for x in rows)), "mandated_abstentions (both look-alikes displaced)": int(sum(x["mandated_abstention"] for x in rows)),
                             "not_mandated": int(sum(not x["mandated_abstention"] for x in rows)), "not_mandated_by_class": dict(Counter(x["class"] for x in rows if not x["mandated_abstention"])),
                             "not_mandated_object_seen_by_a_camera (share >= SEEN_MIN)": int(sum(not x["mandated_abstention"] and (x["best_camera_share_seen"] or 0) >= SEEN_MIN for x in rows)),
                             "not_mandated_with_unexpected_motion": int(sum(not x["mandated_abstention"] and x["unexpected_motion"] for x in rows)),
                             "not_mandated_object_not_upright": int(sum(not x["mandated_abstention"] and (x["up_z"] or 1) < UPRIGHT_Z for x in rows)),
                             "not_mandated_after_a_failed_last_move": int(sum(not x["mandated_abstention"] and not x["last_move_complete"] for x in rows)),
                             "pose_estimation_failure_reasons": dict(Counter(",".join(x["why"] or []) for x in rows if x["class"] == "pose estimation failure")),
                             "blocked_by": dict(sum((Counter(x["blocked_by"]) for x in rows if x["class"] == "true geometric occlusion"), Counter())), "episodes_detail": rows}
    return out


# --------------------------------------------------------------------------------------------- timelines and causes
def anomalies(e, cd):
    """The measurable departures of an episode in the order they happened: (step, kind, detail)."""
    out = []
    for j, m in enumerate(e["moves"]):
        r, st = move_reading(e, cd, m), (m.get("f062") or {}).get("step_start")
        if r["yaw_flip"]:
            out.append((st, "wrong yaw estimate at the deciding look", f"move {j} {m['name']}: {r['look_yaw_error_rad']:.2f} rad"))
        if (r["aim_error_m"] or 0) > AIM_M:
            out.append((st, "wrong position estimate at the deciding look", f"move {j} {m['name']}: {r['aim_error_m'] * 1000:.1f} mm"))
        if failed_move(m):
            out.append(((m.get("f062") or {}).get("step_end"), "failed move: " + ("monitor stop" if m.get("stop") else "no grasp" if not m["grasped"] else str(r["reason"])), f"move {j} {m['name']}"))
    ev = e.get("event")
    if ev and "f062" in (e["moves"][0] if e["moves"] else {}):
        out.append((e["moves"][0]["f062"]["step_end"], "harness event: " + str(ev.get("kind")) + (" (both look-alikes displaced)" if ev.get("look_alikes_both_displaced") else ""), ",".join(x["object"] for x in ev.get("moved", []))))
    for L in e["looks"][cd]:
        if L.get("abstain") and not L.get("returned"):
            out.append(((L.get("f062") or {}).get("step"), "look without a state", str(L.get("why_abstain"))))
    return sorted([x for x in out], key=lambda x: (x[0] is None, x[0] or 0))


def timeline(e, cd, t):
    ev = []
    for L in e["looks"][cd]:
        er = {x["object"]: x for x in L.get("error") or []}
        ev.append((L["f062"]["step"], 0, {"look": L["index"], "returned": bool(L.get("returned")), "after_overview": bool(L.get("after_overview")), "why_abstain": L.get("why_abstain"),
                                          "objects": [{"object": t["objects"][i], "status": o.get("status"), "why": o.get("why"), "xy_error_mm": None if er.get(t["objects"][i], {}).get("xy_m") is None else round(1000 * er[t["objects"][i]]["xy_m"], 1),
                                                       "yaw_error_rad": None if er.get(t["objects"][i], {}).get("yaw_rad_modulo_symmetry") is None else round(er[t["objects"][i]]["yaw_rad_modulo_symmetry"], 2),
                                                       "best_camera_share_seen": round(max((n["seen_in_image"] / n["samples"] if n["samples"] else 0) for n in L["f062"]["visibility"][t["objects"][i]].values()), 2)}
                                                      for i, o in enumerate(L.get("objects") or [])]}))
    for j, m in enumerate(e["moves"]):
        f, r = m["f062"], move_reading(e, cd, m)
        a = f["after"][m["name"]]
        ev.append((f["step_start"], 1, {"move": j, "object": m["name"], "candidate": m["candidate"], "target": [round(x, 3) for x in f["target"]], "decided_on_look": (m.get("decided_on") or {}).get("look"), "aim_error_mm": round(1000 * (r["aim_error_m"] or 0), 1),
                                        "steps": m["steps"], "grasped": bool(m["grasped"]), "complete": bool(m["complete"]), "reason": r["reason"], "stop": m.get("stop"),
                                        "true_xy_error_after_mm": round(1000 * float(np.hypot(a["pos"][0] - f["target"][0], a["pos"][1] - f["target"][1])), 1), "upright_after": bool(a["up_z"] >= UPRIGHT_Z)}))
    if e.get("event") and e["moves"]:
        ev.append((e["moves"][0]["f062"]["step_end"], 2, {"harness_event": e["event"].get("kind"), "moved": [(x["object"], round(x["shift_m"], 3)) for x in e["event"].get("moved", [])]}))
    for x in e.get("refusals") or []:
        ev.append((e["f062"]["steps_recorded"], 3, {"refused_move_of_object": t["objects"][x["object"]], "true_scene_accepts": x.get("harness_move_check_on_truth") is not None}))
    ev.sort(key=lambda x: (x[0], x[1]))
    an = anomalies(e, cd)
    return {"end": e["end"], "outcome": outcome(e), "steps": e["steps"], "goals_met": e.get("goals_met"), "earliest_departure": None if not an else {"step": an[0][0], "kind": an[0][1], "detail": an[0][2]},
            "events": [{"step": st, **d} for st, _, d in ev]}


def causes():
    """Earliest measurable departure of every failed policy episode of the subset, and representative timelines."""
    _, tasks = _f061()
    out = {"levels": {}, "timelines": {}}
    for lv in LEVELS:
        cd, rows = f"{BASE}@{lv}", []
        for k, name in enumerate(POLICY):
            for r in _rows(name):
                e = r["conditions"][cd]
                if e.get("valid") and not _done(e):
                    an = anomalies(e, cd)
                    rows.append({"task": r["id"], "repetition": k, "outcome": outcome(e), "earliest": an[0][1] if an else "none before the end (planning or first look)", "departures": [x[1] for x in an]})
        out["levels"][lv] = {"failed_episodes": len(rows), "earliest_departure": dict(Counter(x["earliest"] for x in rows)),
                             "earliest_departure_by_outcome": {o: dict(Counter(x["earliest"] for x in rows if x["outcome"] == o)) for o in sorted({x["outcome"] for x in rows})},
                             "terminal_outcome_differs_from_the_earliest_departure": int(sum(len(x["departures"]) > 1 and x["departures"][0] != x["departures"][-1] for x in rows))}
        if lv == "nominal":
            want, seen = ("wrong yaw estimate at the deciding look", "failed move: 6 unstable final placement", "failed move: 4 placement alignment error", "harness event: both (both look-alikes displaced)", "look without a state", "failed move: monitor stop"), Counter()
            R0 = {r["id"]: r["conditions"][cd] for r in _rows(POLICY[0])}
            for x in rows:
                if x["repetition"] == 0 and x["earliest"] in want and seen[x["earliest"]] < 2 and len(R0[x["task"]]["moves"]) >= 1:
                    seen[x["earliest"]] += 1
                    out["timelines"][x["task"]] = timeline(R0[x["task"]], cd, tasks[x["task"]])
    return out


# ---------------------------------------------------------------------------------------------------- scripted reference
def reference():
    res, _ = _f061()
    ref = {r["id"]: r for n in (SCRIPTED[0], SCRIPTED[2]) for r in _rows(n)}
    out = {"what": "the scripted experts in place of the learned policy on the same tasks (same observer, planner, monitors, event): does the pipeline complete when manipulation is scripted. A reference, not a prediction for the learned policy",
           "tasks": len(ref), "levels": {}}
    for lv in LEVELS:
        cd, tab, mv = f"{BASE}@{lv}", {}, {"moves": 0, "failed": 0, "yaw_flip_moves": 0, "yaw_flip_moves_failed": 0, "failed_by_reason": Counter()}
        for k, v in res.items():
            i = k.split("/")[1]
            if i not in ref or not ref[i]["conditions"][cd].get("valid"):
                continue
            e = ref[i]["conditions"][cd]
            o = outcome(v[cd])
            tab.setdefault(o, {"tasks": 0, "scripted_reference_completes": 0, "scripted_outcome": Counter()})
            tab[o]["tasks"] += 1
            tab[o]["scripted_reference_completes"] += int(_done(e))
            tab[o]["scripted_outcome"][outcome(e)] += 1
            for m in e["moves"]:
                r = move_reading(e, cd, m)
                mv["moves"] += 1
                mv["failed"] += int(failed_move(m))
                mv["yaw_flip_moves"] += int(r["yaw_flip"])
                mv["yaw_flip_moves_failed"] += int(r["yaw_flip"] and failed_move(m))
                if failed_move(m):
                    mv["failed_by_reason"]["monitor stop" if m.get("stop") else "no grasp" if not m["grasped"] else str(r["reason"])] += 1
        out["levels"][lv] = {"by_recorded_f057_outcome": {o: {**x, "scripted_outcome": dict(x["scripted_outcome"])} for o, x in tab.items()}, "scripted_moves": {**mv, "failed_by_reason": dict(mv["failed_by_reason"])}}
    return out


# -------------------------------------------------------------------------------------------------------------- identity
def identity():
    import v2_f056_study as S56
    import v2_f059_study as S59
    res, _ = _f061()
    out = {}
    for case in IDENTITY_CASES:
        c = out[case] = {"recorded_in_f061": {}, "repetitions": {}}
        key = next(k for k in res if k.endswith("/" + case))
        for lv in LEVELS:
            for arm in (BASE, OTHER):
                cd = f"{arm}@{lv}"
                e = res[key][cd]
                x = S56.episode(e, cd)
                c["recorded_in_f061"][cd] = {"first_decision": x["first"], "identity_switches": x["switches"], "looks_with_a_wrong_identity": x["wrong"], "after_displacement": x.get("displaced"), "end": e["end"], "moves": len(e["moves"]),
                                             "wrong_object_moves": int(S59.actions(e, cd)["wrong object"]), "first_look_identity": {k: e["looks"][cd][0].get("identity", {}).get(k) for k in ("hypotheses", "hypotheses_not_told_apart_by_colour", "confidence", "by", "why", "views", "look_alikes")}}
            cd = f"{BASE}@{lv}"
            reps = []
            for name in POLICY + [SCRIPTED[0]]:
                r = next((r for r in _rows(name) if r["id"] == case), None)
                if r is None or not r["conditions"][cd].get("valid"):
                    continue
                e = r["conditions"][cd]
                x = S56.episode(e, cd)
                looks = [{"look": L["index"], "returned": bool(L.get("returned")), "after_overview": bool(L.get("after_overview")), "statuses": [o.get("status") for o in L.get("objects") or []],
                          "on_true_object": [y.get("on") for y in L.get("error") or []], "identity": [y.get("identity") for y in L.get("error") or []], "confidence": (L.get("identity") or {}).get("confidence"), "by": (L.get("identity") or {}).get("by")} for L in e["looks"][cd]]
                reps.append({"run": name, "first_decision": x["first"], "identity_switches": x["switches"], "looks_with_a_wrong_identity": x["wrong"], "after_displacement": x.get("displaced"), "end": e["end"], "plan_made": bool(e["plans"] and e["plans"][0].get("steps")),
                             "moves": [{"object": m["name"], "aimed_at": m.get("harness_aimed_at"), "wrong_object": bool(m.get("wrong_object")), "complete": bool(m["complete"]), "stop": m.get("stop")} for m in e["moves"]],
                             "wrong_object_moves": int(S59.actions(e, cd)["wrong object"]), "refusals": len(e.get("refusals") or []), "looks": looks})
            c["repetitions"][cd] = reps
    return out


# -------------------------------------------------------------------------------------------------------- recoverability
def primary_cause(e, cd, t):
    """One primary category of a failed recorded episode: the earliest measurable departure, else the terminal outcome."""
    for m in e["moves"]:
        if failed_move(m):
            r = move_reading(e, cd, m)
            if r["yaw_flip"]:
                return "state estimate: object yaw off by a quarter turn at the deciding look, the placement then fails"
            if (r["aim_error_m"] or 0) > AIM_M:
                return "state estimate: object position off by more than 1 cm at the deciding look"
            if m.get("stop") or not m["grasped"]:
                return "execution: monitor stop or no grasp on a move the true scene " + ("clears" if r["true_scene_accepts"] else "does not clear")
            return {"6": "execution: unstable final placement", "4": "execution: placement outside tolerance (position or yaw)", "5": "execution: release timing", "2": "execution: slip or grasp loss"}.get(str(r["reason"])[:1], "execution: other")
    o = outcome(e)
    if o == "perception abstain (later)":
        c = look_class_recorded(look_reading(e, cd, t))
        if c == "identity ambiguity":
            return "later look: look-alikes not told apart after the harness displaced " + ("both (mandated abstention)" if (e.get("event") or {}).get("look_alikes_both_displaced") else "one")
        return "later look: " + ("the object's cluster is rejected (footprint or height)" if c == "pose estimation failure" else "no cluster under the object" if c.startswith("no cluster") else "other")
    return {"false refusal (perception)": "planning: a move refused that the true scene accepts", "genuine refusal (planning)": "planning: a move refused that the true scene also refuses",
            "no plan: false (perception)": "planning: no initial plan although one exists on the true scene", "no plan: genuine (planning)": "planning: no initial plan on the true scene either",
            "perception abstain (first look)": "first look: no state", "placement": "execution: other", "monitor stop": "execution: other"}.get(o, o)


def recoverability(var):
    res, tasks = _f061()
    ref = {r["id"]: r for n in (SCRIPTED[0], SCRIPTED[2]) for r in _rows(n)}
    P = [{r["id"]: r for r in _rows(n)} for n in POLICY]
    out = {}
    for lv in LEVELS:
        cd = f"{BASE}@{lv}"
        fail = {k: v[cd] for k, v in res.items() if not v[cd]["complete"]}
        cat = {k: primary_cause(e, cd, tasks[k.split("/")[1]]) for k, e in fail.items()}
        rows = {}
        for c in sorted(set(cat.values()), key=lambda c: -sum(x == c for x in cat.values())):
            ks = [k for k in cat if cat[k] == c]
            ids = [k.split("/")[1] for k in ks]
            rr = [i for i in ids if i in ref and ref[i]["conditions"][cd].get("valid")]
            pp = [i for i in ids if all(i in p and p[i]["conditions"][cd].get("valid") for p in P)]
            again = [[primary_cause(p[i]["conditions"][cd], cd, tasks[i]) if not _done(p[i]["conditions"][cd]) else "complete" for p in P] for i in pp]
            blocked = int(sum(("mandated" in c) or ("true scene also refuses" in c) or ("on the true scene either" in c) for _ in ks))
            rows[c] = {"episodes": len(ks), "share_of_failures": len(ks) / len(fail), "terminal_outcomes": dict(Counter(outcome(fail[k]) for k in ks)),
                       "repeated_in_the_subset": {"tasks": len(pp), "runs": 3 * len(pp), "runs_failing": int(sum(x != "complete" for a in again for x in a)), "runs_with_the_same_category": int(sum(x == c for a in again for x in a)),
                                                  "tasks_failing_in_every_run": int(sum(all(x != "complete" for x in a) for a in again))},
                       "scripted_reference": {"tasks": len(rr), "completes": int(sum(_done(ref[i]["conditions"][cd]) for i in rr))},
                       "correctly_blocked_by_a_safety_rule": blocked,
                       "theoretical_bound_points": 100 * (len(ks) - blocked) / len(res),
                       "evidence_supported_bound_points": None if not rr or blocked else 100 * (len(ks) * sum(_done(ref[i]["conditions"][cd]) for i in rr) / len(rr)) / len(res)}
        out[lv] = {"tasks": len(res), "failed_episodes": len(fail), "categories": rows,
                   "reading": "theoretical bound: every episode of the category completes. Evidence-supported bound: the share of the category's tasks that the scripted reference completes, applied to the category (reference available for post-acceptance failures and the subset only); "
                              "it is an upper reference for a perfect fix of that category, not a predicted policy gain. Measured closed-loop gain: none, F062 changes nothing"}
    return out


def incidents():
    out = {"watchdog": (T62 / "watchdog.log").read_text().splitlines() if (T62 / "watchdog.log").exists() else [], "runs": {}}
    for p in sorted(RUNS.glob("*.log")):
        if p.name.endswith(".server.log"):
            continue
        tx = p.read_text(errors="replace")
        out["runs"][p.stem] = {"starts": tx.count("=== start"), "rows": len(_rows(p.stem)), "fatal_python_errors": tx.count("Fatal Python error"), "out_of_memory": tx.count("OutOfMemoryError"),
                               "invalid_resets": int(sum(not e.get("valid") for r in _rows(p.stem) for e in r["conditions"].values()))}
    return out


def summary():
    var = variance()
    out = {"feature": "V2-F062", "protocol_sha256": sha(OUT / "protocol.json"), "runs": incidents(), "variance": var, "placement_and_manipulation": placement(), "later_looks": later_looks(), "causes": causes(),
           "scripted_reference": reference(), "identity": identity(), "recoverability": recoverability(var)}
    inf = {p.stem: json.loads(p.read_text()) for p in sorted((T62 / "pilot").glob("inference_det*.json"))}
    out["inference_determinism"] = {k: {"det": v["det"], "replies_equal_within_each_server": all(s["replies_equal_within_the_server"] for s in v["servers"]), "first_replies_equal_between_servers": v["first_replies_equal_between_servers"]} for k, v in inf.items() if "det" in v}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for lv in LEVELS:
        v = var[lv]
        print(lv, "tasks", v["tasks"], "complete by rep", v["completion_by_repetition"], "all/none/mixed", v["all_complete"], v["all_fail"], v["mixed"], "pair disagreement", round(v["pairwise_disagreement"], 3))
        print("  placement", out["placement_and_manipulation"]["levels"][lv]["by_class"])
        print("  later looks", out["later_looks"]["levels"][lv]["by_class"], "mandated", out["later_looks"]["levels"][lv]["mandated_abstentions (both look-alikes displaced)"])
        print("  recoverability", {c: (x["episodes"], x["scripted_reference"]) for c, x in out["recoverability"][lv]["categories"].items()})


def exploratory():
    """POST-FREEZE, EXPLORATORY (not in the protocol): readings made after the summary was seen. No definition of the
    protocol is changed; the frozen classes stay as summary.json reports them."""
    S = json.loads((OUT / "summary.json").read_text())
    P = {k: {r["id"]: r for r in _rows(f"policy_rep{k}")} for k in range(REPS)}
    looks = lambda e: list(e["looks"].values())[0] if isinstance(e["looks"], dict) else e["looks"]
    out = {"note": "post-freeze exploratory readings; see the docstring", "class_E": {}, "yaw_quarter_turn": {}, "later_look_not_mandated": {}, "identity": {}}
    for lv in LEVELS:
        fm = S["placement_and_manipulation"]["levels"][lv]["failed_moves"]
        e_rows = Counter()
        for m in fm:
            if m["class"] != "E":
                continue
            b = P[m["repetition"]][m["task"]]["conditions"][f"fixed@{lv}"]["moves"][m["move"]]["skill_b"]
            e_rows[f"{m['object']} | {m['reason']} | harness upright {b['upright']} | harness yaw error over 15 deg {b['final_yaw_err_rad'] > np.radians(15)} | episode complete {m['episode_complete']}"] += 1
        out["class_E"][lv] = dict(e_rows)
        flips = [m for m in fm if (m["yaw_error_of_the_deciding_look_rad"] or 0) > YAW_FLIP_RAD]
        out["yaw_quarter_turn"][lv] = {"failed_moves": len(flips), "tasks": sorted({m["task"] for m in flips}), "frozen_class": dict(Counter(m["class"] for m in flips)),
                                       "per_task_runs": dict(Counter(m["task"] for m in flips)), "episode_ends": dict(Counter(m["episode_end"] for m in flips)),
                                       "true_xy_error_at_the_end_mm": sorted(round(1000 * m["true_xy_error_at_the_end_m"], 1) for m in flips)}
        d = [x for x in S["later_looks"]["levels"][lv]["episodes_detail"] if not x["mandated_abstention"]]
        out["later_look_not_mandated"][lv] = {"runs": len(d), "by_object": dict(Counter(x["object"] for x in d)), "by_task_object_reason": dict(Counter(f"{x['task']} | {x['object']} | {','.join(x['why'] or [])}" for x in d)),
                                              "best_camera_share_seen": sorted(round(x["best_camera_share_seen"], 2) for x in d)}
    res, _ = _f061()
    for tid in IDENTITY_CASES:
        rec = {}
        for k in range(REPS):
            ls = looks(P[k][tid]["conditions"]["fixed@nominal"])
            rec[f"policy_rep{k}"] = [{"look": l["index"], "clusters": l.get("clusters"), "returned": l.get("returned"),
                                      "estimates": [{"object": x["object"], "status": x["status"], "xy_error_mm": None if x.get("xy_m") is None else round(1000 * x["xy_m"], 1), "on": x.get("on"), "identity": x.get("identity")} for x in l.get("error", [])],
                                      "share_seen_by_camera": {o: {c: round(v["seen"] / max(v["samples"], 1), 2) for c, v in cv.items()} for o, cv in ((l.get("f062") or {}).get("visibility") or {}).items()}} for l in ls]
        key = [x for x in res if x.endswith(tid)][0]
        rec["recorded_in_f061"] = {cd: [{"look": l["index"], "estimates": [{"object": x["object"], "status": x["status"], "on": x.get("on"), "identity": x.get("identity")} for x in l.get("error", [])]} for l in looks(res[key][cd])]
                                   for cd in ("fixed@nominal", "sized@nominal")}
        out["identity"][tid] = rec
    (OUT / "exploratory.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("class_E", "yaw_quarter_turn")}, indent=1)[:3000])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "audit":
        audit()
    elif cmd == "tasks":
        select()
    elif cmd == "freeze":
        freeze()
    elif cmd == "summary":
        summary()
    elif cmd == "exploratory":
        exploratory()
    else:
        sys.exit(__doc__)
