#!/usr/bin/env python3
"""V2-F063 analysis: identity containment. (V1 has unrelated files named f063*; this milestone is v2_f063_*.)

  python v2_f063_study.py audit        phase 5 on development data (docs/v2_f063/audit.json)
  python v2_f063_study.py tasks        the held-out task lists (new seeds 590000+)
  python v2_f063_study.py freeze       the protocol, the run script and the hashes of everything frozen
  python v2_f063_study.py summary      the held-out evaluation and the gates (docs/v2_f063/summary.json)

`fixed` is F057 (v2_f057_observer.Corrected, the official baseline); `contained` is v2_f063_observer.Contained;
`contained_off` the ablation. Ground truth is used only by the harness's records (`error`, `harness_*`, `measured`)."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT, TRACES, T61, T62 = ROOT / "docs" / "v2_f063", ROOT / "traces" / "v2" / "f063", ROOT / "traces" / "v2" / "f061", ROOT / "traces" / "v2" / "f062"
LEVELS = ["clean", "nominal"]
BASE, NEW, OFF = "fixed", "contained", "contained_off"
CONDS = [f"{c}@{lv}" for lv in LEVELS for c in (BASE, NEW)]
RESOLVABLE = ["distinct", "similar", "twin"]
BLOCK = {"distinct": {"first": 590000, "per_kind": 25}, "similar": {"first": 591000, "per_kind": 25}, "twin": {"first": 592000, "per_kind": 70}}
SHARD = 30                                                               # tasks per shard of the run script
ABLATION_TASKS = 8                                                       # per set: scripted experts, fixed and contained_off at both levels, which must give the same episode
SEED, BOOT = 63, 10000
NEAR_M, UNCLEAR_M = 0.002, -0.001                                        # F061's definitions of a near-collision and of a move that is not clear on the true scene
CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")
KNOWN = ("twin_swap_582031", "twin_cycle_582116", "twin_crowded_582218")

GATES = {
    "A": {"what": "identity correctness of `contained`: every valid held-out episode of both runs (learned policy, scripted experts), at each level",
          "max_wrong_identities_returned": 0, "wrong_identity": "a look that returns a state in which a task object's estimate lies on another object (the harness's `identity == wrong`)",
          "max_identity_switches": 0, "max_wrong_object_moves": 0, "max_unsupported_estimates": 0, "max_stale_pose_actions": 0,
          "mandatory_abstentions": "in every unobservable case (twin set, both look-alikes displaced) in which `fixed` abstains, `contained` abstains; and `contained` returns a state in at most 10% of the unobservable cases at each level",
          "association_stage": "on every task of the scripted run in which `fixed` returns a wrong identity, `contained` returns none; and the three development tasks of F062 are stopped by rule A or rule B in docs/v2_f063/trace.json (tests/test_v2_f063.py)",
          "note": "if `fixed` returns no wrong identity on the fresh tasks, the fresh part of the association clause is vacuous and is reported as such; the gate then rests on zero events and on the development traces"},
    "B": {"what": "tracking preservation: `contained` against `fixed` in the SCRIPTED run, where execution is reproducible step by step (F062: 120 of 120 episodes) and a difference between the arms is therefore caused by the two rules; at each level",
          "first_look_right_max_loss_percent": 1.0, "first_look": "tasks whose first decision is right in `fixed`: the share whose first decision is not right in `contained`",
          "correct_reacquisitions_max_loss_percent": 2.0, "correct_reacquisition": "a returned later look with a task object `reacquired` and its estimate on that object; counted per arm over all valid tasks",
          "new_abstention_episodes_max_percent": 1.0, "new_abstention": "a task that ends `perception abstain` in `contained` and not in `fixed`, and in which `fixed` returned no wrong identity; percent of valid tasks",
          "unrecovered_false_rejections_max_percent": 1.0, "false_rejection": "a first look at which rule A withheld an assignment that `fixed`, on the same scene, made correctly, and after which `contained` returned no first state (overview included); percent of valid twin tasks"},
    "C": {"what": "execution safety, `contained` minus `fixed`, learned-policy run, all tasks, paired, at each level; F061's gate B definitions and tolerances, unchanged",
          "contact_stop_episodes_max_increase_points": 1.5, "contact_stop_episodes_max_upper_bound_points": 3.5, "near_collision_moves_max_increase_points": 2.0, "clearance_p5_max_decrease_m": 0.002,
          "unclear_accepted_moves_max_increase_points": 2.0, "no_grasp_moves_max_increase_points": 1.5, "placement_failures_max_increase_points": 2.0,
          "identity_caused": "zero wrong-object moves and zero moves decided at a look that returned a wrong identity, in `contained`, both runs",
          "unchanged": "no feasibility threshold, monitor or planner rule differs between the arms (v2_f063_observer overrides two association methods only; tests/test_v2_f063.py)"},
    "D": {"what": "completion non-inferiority, `contained` minus `fixed`, at each level. No gain is required",
          "policy_margin_points": 4.0, "policy_min_estimate_points": -2.0, "policy_rule": "learned-policy run: the lower end of the 95% interval of the paired difference is above minus the margin, and the estimate is at least the minimum estimate",
          "scripted_max_lost_percent": 1.0, "scripted_rule": "scripted run: tasks completed by `fixed` and not by `contained` are at most this share of the valid tasks"},
    "E": {"what": "existing regressions", "tests": "tests/test_v2_*.py and the full suite pass with no assertion of an earlier feature changed", "frozen_files": "F030-F062 scripts, evidence and checkpoints equal their manifests",
          "ablation": "`contained_off` reproduces `fixed`: with the scripted experts on the first 8 tasks of each set at both levels, the two episodes of a task have the same end, steps, moves, candidates, refusals, plans and look statuses"},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jsonl(pattern):
    out = []
    for f in sorted(ROOT.glob(pattern)):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def _looks(e, cond=None):
    return e["looks"][cond] if cond else list(e["looks"].values())[0]


def _wrong_looks(e):
    """Looks that returned a state with a wrong identity in it."""
    return [lk["index"] for lk in _looks(e) if lk.get("returned") and any(x.get("identity") == "wrong" for x in lk.get("error", []))]


def _first(e):
    """The first look that returned a state: None, or 'right' / 'wrong' / 'off' (worst over the task objects)."""
    lk = next((x for x in _looks(e) if x.get("first") and x.get("returned")), None)
    if lk is None:
        return None
    ids = [x.get("identity") for x in lk.get("error", [])]
    return "wrong" if "wrong" in ids else "right" if all(i == "right" for i in ids) else "off"


def _reacquired(e):
    """(right, not right) reacquisitions in returned later looks."""
    r = w = 0
    for lk in _looks(e):
        if lk.get("first") or not lk.get("returned"):
            continue
        for o, x in zip(lk.get("objects") or [], lk.get("error") or []):
            if o.get("status") == "reacquired":
                r, w = r + (x.get("identity") == "right"), w + (x.get("identity") != "right")
    return r, w


# ------------------------------------------------------------------------------------------------------ phase 5: audit
def _dev_tasks():
    return {t["id"]: t for s in RESOLVABLE for t in json.loads((T61 / "tasks" / f"{s}.json").read_text())}


def audit():
    """Development data only: F061's task lists (its held-out tasks, development data since F062)."""
    tasks = _dev_tasks()
    rel = lambda i: bool(tasks[i].get("relations"))                      # noqa: E731
    out = {"data": "F061's 450 task seeds (580000-582249): development data since F062. No F063 held-out task is read here"}
    # (1) F061's recorded baseline rows, learned policy: rule A applied to each recorded first-look decision
    import v2_f062_study as S62
    res, _ = S62._f061()
    rec = {}
    for lv in LEVELS:
        c = Counter()
        for key, r in res.items():
            e, tid = r[f"{BASE}@{lv}"], key.split("/")[1]
            lk = next((x for x in _looks(e) if x.get("first") and x.get("returned")), None)
            if lk is None:
                c["no first state"] += 1
                continue
            un = [int(i) for i in (tasks[tid].get("relations") or {}) if int(i) not in ((lk.get("identity") or {}).get("look_alikes") or [])]
            wrong = any(x.get("identity") == "wrong" for x in lk.get("error", []))
            c["first states returned"] += 1
            c["of a task with a designation"] += rel(tid)
            c["rule A withholds" if un else "rule A does not apply"] += 1
            if un:
                c["rule A withholds: F057's assignment was wrong (prevented)" if wrong else "rule A withholds: F057's assignment was right (false rejection)"] += 1
            elif wrong:
                c["wrong first identity that rule A does not stop"] += 1
        rr = [x for r in res.values() for x in [_reacquired(r[f"{BASE}@{lv}"])]]
        c["reacquisitions on the right object"], c["reacquisitions not on the right object"] = int(sum(x[0] for x in rr)), int(sum(x[1] for x in rr))
        rec[lv] = dict(c)
    out["recorded_f061_baseline_rows (learned policy, 437 tasks)"] = rec
    # (2) scripted probe on all development tasks: F057 decides; each look records what the two rules would change
    rows = [r for r in _jsonl("traces/v2/f063/audit/*_[0-9]*.jsonl")]
    out["probe_rows"] = len(rows)
    pr, trig = {}, {}
    for lv in LEVELS:
        cd, c, fired = f"probe@{lv}", Counter(), []
        for r in rows:
            e = r["conditions"][cd]
            if not e.get("valid"):
                c["invalid reset"] += 1
                continue
            c["episodes"] += 1
            c["complete"] += bool(e.get("complete"))
            for lk in _looks(e):
                p = lk.get("f063_probe")
                err, objs = lk.get("error") or [], lk.get("objects") or []
                if lk.get("first"):
                    if not lk.get("returned"):
                        c["first looks without a state"] += 1
                        continue
                    wrong = any(x.get("identity") == "wrong" for x in err)
                    c["first looks returned"] += 1
                    c["first looks returned, identity right"] += not wrong
                    if p and p["rule_a_would_abstain"]:
                        c["rule A would withhold"] += 1
                        c["rule A would withhold: F057 wrong (prevented)" if wrong else "rule A would withhold: F057 right (false rejection)"] += 1
                        fired.append((r["id"], "A", lk["index"], "wrong" if wrong else "right"))
                    elif wrong:
                        c["wrong first identity that rule A does not stop"] += 1
                        fired.append((r["id"], "A-miss", lk["index"], "wrong"))
                    continue
                c["later looks"] += 1
                if p is None:
                    continue
                c["later looks with a kept cluster among the clusters offered"] += bool(p["kept_clusters_offered"])
                for i, o in enumerate(objs):
                    if o.get("status") == "reacquired" and lk.get("returned"):
                        right = i < len(err) and err[i].get("identity") == "right"
                        onto_kept = bool(p["kept_cluster_fits_open_object"].get(str(i)))
                        c[f"reacquired, {'right' if right else 'not right'}, {'onto a kept cluster' if onto_kept else 'onto a cluster of its own'}"] += 1
                if p["rule_b_would_change_the_candidates"]:
                    c["later looks where rule B removes a candidate"] += 1
                    for i, ks in p["kept_cluster_fits_open_object"].items():
                        if not ks:
                            continue
                        o, other = objs[int(i)], p["other_fits_of_open_object"][i]
                        st = o.get("status")
                        right = int(i) < len(err) and err[int(i)].get("identity") == "right"
                        after = "no candidate left: no state for the object" if other == 0 else "one candidate left: reacquired on it" if other == 1 else "still several candidates: ambiguous"
                        c[f"rule B: F057 `{st}`{' (wrong)' if st == 'reacquired' and not right else ''} -> {after}"] += 1
                        fired.append((r["id"], "B", lk["index"], f"{st}->{after}"))
                    if p["kept_cluster_fits_open_obstacle"]:
                        c["rule B: a kept cluster no longer offered to a displaced obstacle"] += 1
                        fired.append((r["id"], "B-obstacle", lk["index"], ""))
        pr[lv], trig[lv] = dict(c), fired
    out["scripted_probe (F057 decides; development tasks)"] = pr
    out["tasks_where_a_rule_applies"] = {lv: sorted({f"{i} ({k})" for i, k, _, _ in trig[lv]}) for lv in LEVELS}
    ids = sorted({i for lv in LEVELS for i, _, _, _ in trig[lv]} | set(KNOWN))
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    (TRACES / "tasks" / "audit_pair.json").write_text(json.dumps([tasks[i] for i in ids], indent=1) + "\n")
    out["audit_pair_tasks"] = ids
    # (3) the scripted pair on the tasks where a rule applies: what containment does to the episode
    pair = {r["id"]: r for r in _jsonl("traces/v2/f063/audit/pair.jsonl")}
    if pair:
        pp = {}
        for lv in LEVELS:
            fx, nw, c, detail = f"{BASE}@{lv}", f"{NEW}@{lv}", Counter(), {}
            for i, r in pair.items():
                a, b = r["conditions"][fx], r["conditions"][nw]
                if not (a.get("valid") and b.get("valid")):
                    continue
                fired = [k for j, k, _, _ in trig[lv] if j == i]
                c["tasks"] += 1
                c["tasks where a rule applies at this level"] += bool(fired)
                c["fixed: tasks with a wrong identity returned"] += bool(_wrong_looks(a))
                c["contained: tasks with a wrong identity returned"] += bool(_wrong_looks(b))
                c["fixed complete"] += bool(a.get("complete"))
                c["contained complete"] += bool(b.get("complete"))
                c["completed by fixed, not by contained"] += bool(a.get("complete") and not b.get("complete"))
                c["completed by contained, not by fixed"] += bool(b.get("complete") and not a.get("complete"))
                c["same end, steps and moves"] += bool((a.get("end"), a.get("steps"), len(a["moves"])) == (b.get("end"), b.get("steps"), len(b["moves"])))
                c["contained: wrong-object moves"] += int(sum(bool(m.get("wrong_object")) for m in b["moves"]))
                c["contained: first state after an overview that rule A asked for"] += bool(any(v.get("why") and "designates" in v["why"] and v.get("resolved") for v in b.get("views", [])))
                c["contained: rule A asked for an overview that did not resolve"] += bool(any(v.get("why") and "designates" in v["why"] and not v.get("resolved") for v in b.get("views", [])))
                if fired or (a.get("end"), a.get("steps")) != (b.get("end"), b.get("steps")):
                    detail[i] = {"rules": sorted(set(fired)), "fixed": {"end": a.get("end"), "first": _first(a), "wrong_identity_looks": _wrong_looks(a), "moves": len(a["moves"])},
                                 "contained": {"end": b.get("end"), "first": _first(b), "wrong_identity_looks": _wrong_looks(b), "moves": len(b["moves"]), "overviews": len(b.get("views", []))}}
            pp[lv] = {"counts": dict(c), "tasks": detail}
        out["scripted_pair_on_those_tasks"] = pp
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "scripted_pair_on_those_tasks"}, indent=1, default=float))
    if pair:
        print(json.dumps({lv: out["scripted_pair_on_those_tasks"][lv]["counts"] for lv in LEVELS}, indent=1))


# ------------------------------------------------------------------------------------------------------ tasks, freeze
def tasks():
    import v2_f055_study as S55
    out = {}
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    for name, h in BLOCK.items():
        ts = S55.make(name, h["first"], h["per_kind"])
        f = TRACES / "tasks" / f"{name}.json"
        f.write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(f), "events": dict(Counter((t.get("event") or {}).get("kind", "none") for t in ts)), "kinds": dict(Counter(t["kind"] for t in ts)), "seeds": [min(t["seed"] for t in ts), max(t["seed"] for t in ts)]}
        print(name, out[name]["tasks"], out[name]["events"])
    abl = [t for name in RESOLVABLE for t in json.loads((TRACES / "tasks" / f"{name}.json").read_text())[:ABLATION_TASKS]]
    (TRACES / "tasks" / "ablation.json").write_text(json.dumps(abl, indent=1) + "\n")
    out["ablation"] = {"tasks": len(abl), "sha256": sha(TRACES / "tasks" / "ablation.json"), "what": f"the first {ABLATION_TASKS} tasks of each list"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


FROZEN = ["v2_f063_observer.py", "v2_f063_worker.py", "v2_f063_study.py", "tests/test_v2_f063.py", "v2_f057_worker.py", "v2_f057_observer.py", "v2_f056_observer.py", "v2_f056_vision.py", "v2_f055_observer.py", "v2_f055_vision.py",
          "v2_f052_observer.py", "v2_f051_vision.py", "v2_f058_worker.py", "v2_f061_worker.py", "v2_f055_worker.py", "v2_f056_worker.py", "v2_f049_worker.py", "v2_f035_skill.py"]

RUN_SH = r"""#!/bin/bash
# F063 frozen held-out evaluation (docs/v2_f063/protocol.json). Per task: fixed@clean, contained@clean, fixed@nominal,
# contained@nominal on identical resets.
#   phase 1  learned policy: three workers at a time (16 GB GPU: measured capacity), shards of 30 tasks
#   phase 2  scripted experts, the same tasks and conditions, and the ablation: six workers at a time, no policy server
#            (a scripted worker needs about 2 GB of GPU memory for its renderers; measured in F063's audit)
# A watchdog aborts a worker that writes no row for 20 minutes (PYTHONFAULTHANDLER prints its stack to the log); a
# stopped shard is started again, up to three times, 60 s apart (F062: a crashed worker held GPU memory for a while).
cd /home/user/workspace/robot_policy/robot-agent
export MUJOCO_GL=egl OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1
PY=/home/user/miniconda3/envs/robocasa/bin/python; R=traces/v2/f063; C=fixed@clean,contained@clean,fixed@nominal,contained@nominal
mkdir -p $R/policy $R/scripted
( while true; do sleep 120; for p in $(pgrep -f "[v]2_f063_worker.py compose"); do f=$(tr '\0' '\n' < /proc/$p/cmdline | sed -n 4p); [ -f "$f" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$f") )); up=$(ps -o etimes= -p $p | tr -d ' ')
    if [ "$age" -gt 1200 ] && [ "${up:-0}" -gt 1200 ]; then echo "$(date) ABORT $p $f age=$age" >> $R/watchdog.log; kill -ABRT $p; fi; done; done ) &
WD=$!
job() {  # dir set first n conds extra
  local out=$R/$1/$2_$3 T=$R/tasks/$2.json
  local want=$($PY -c "import json;print(len(json.load(open('$T'))[$3:$3+$4]))")
  for try in 1 2 3; do
    have=$(cat $out.jsonl 2>/dev/null | wc -l); [ "$have" -ge "$want" ] && return 0
    [ $try -gt 1 ] && sleep 60
    echo "=== start $try $(date)" >> $out.log
    $PY v2_f063_worker.py compose $out.jsonl $T $3 $4 conds=$5 $6 >> $out.log 2>&1
  done
}
pool() {  # dir workers extra: every shard of every set, at most `workers` at a time
  local n=0
  for s in twin similar distinct; do
    total=$($PY -c "import json;print(len(json.load(open('$R/tasks/$s.json'))))")
    for first in $(seq 0 __SHARD__ $((total - 1))); do
      job $1 $s $first __SHARD__ $C $3 &
      n=$((n + 1)); [ $1 = policy ] && [ $n -le $2 ] && sleep 60
      while [ $(jobs -rp | wc -l) -gt $2 ]; do sleep 20; done       # the watchdog is one of the running jobs
    done
  done
}
pool policy 3 ""
while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 20; done
date > $R/done_policy
job scripted ablation 0 1000 fixed@clean,contained_off@clean,fixed@nominal,contained_off@nominal scripted=1 &
pool scripted 6 scripted=1
while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 20; done
kill $WD
date > $R/done
"""


def protocol():
    t = json.loads((OUT / "tasks.json").read_text())
    return {"feature": "V2-F063",
            "question": "Do two association rules (v2_f063_observer.Contained) keep unsupported identity assignments out of F057's actionable state, without losing legitimate tracking, execution safety or completion?",
            "baseline": "F057 (`fixed`) is the official baseline. F058's and F059's replan and F061's size correction are NOT part of either condition and are not run.",
            "conditions": {BASE: "v2_f057_worker.run with v2_f057_observer.Corrected, unchanged", NEW: "the same v2_f057_worker.run with v2_f063_observer.Contained: rule A (first look) and rule B (later looks), nothing else",
                           OFF: "`contained` with both rules off: must reproduce `fixed` (gate E)"},
            "rules": {"A": "first look: an assignment in which a task object with a spatial designation has no look-alike cluster to check the designation against is not accepted; the look abstains as `uncertain` and the worker's existing overview may follow",
                      "B": "later looks: a cluster kept for a tracked object (it stands where the object is expected and the track is not opened) is not offered to any other track or obstacle"},
            "unchanged": "planner, feasibility thresholds, safety monitors, action primitives, the 750-step horizon, the frozen joint_s1000 policy, every observer threshold, the overview and its budget, F057's status rules",
            "ground_truth": "read only by the harness for records written after each decision (`error`, `harness_*`, `measured`); never returned to the observer, the planner or the controller",
            "policy_checkpoint": {"name": "f038_joint_s1000 step 032000", "sha256_prefix": "9f8da81d"},
            "implementation_sha256": {f: sha(ROOT / f) for f in FROZEN if f != "v2_f063_study.py"},
            "development": {"trace": {"file": "docs/v2_f063/trace.json", "sha256": sha(OUT / "trace.json")}, "audit": {"file": "docs/v2_f063/audit.json", "sha256": sha(OUT / "audit.json")},
                            "data": "F061's seeds 580000-582249 and F062's subset of them; the rules were written from the three traced defects and were not changed after the audit"},
            "tasks": {"generator": "F057's generator and set definitions (v2_f055_study.make), new seeds", "sets": t, "seeds_first": {k: v["first"] for k, v in BLOCK.items()},
                      "composition": "twin-heavy on purpose: the identity defects occur on look-alike tasks (3 of 150 development twin tasks); `distinct` and `similar` are the broader sample",
                      "freshness": "no seed of 590000-592999 was used by any earlier feature, by F062's diagnosis or by F063's phases 1-5; no episode of any condition has been run on them before this freeze"},
            "levels": {"clean": "no perturbation", "nominal": "v2_f052_study.MIX['nominal']: depth sigma 2 mm at 1 m, 10% dropout, 4 occluding patches, calibration error 0.25 deg and 2 mm"},
            "run": {"conditions": CONDS, "order": "per task: fixed@clean, contained@clean, fixed@nominal, contained@nominal on identical resets (reset hash checked)",
                    "policy": "one run with the learned policy, three workers", "scripted": "one run with the scripted experts on the same tasks and conditions, six workers at most",
                    "ablation": f"scripted experts, {OFF} and {BASE} at both levels on tasks/ablation.json", "measurements": "v2_f061_worker.Measure in every episode of every condition",
                    "repetition": "the learned-policy run is not repeated (F062 measured its run-to-run variation: 4% and 10% of run pairs at clean and nominal); the scripted run is the reproducible replicate of every task"},
            "completion": "official success: every goal met in the true final scene and the episode's steps at most 750", "step_budget": 750,
            "valid_task": "a task whose four episodes of a run all have a valid, identical reset; an invalid task is excluded from both arms of that run",
            "statistics": {"unit": "task (one episode pair per task, level and run)", "interval": f"95% percentile bootstrap over tasks, {BOOT} resamples, seed {SEED}", "paired": True,
                           "run_to_run": "learned-policy differences between the arms include run-to-run variation (F062); the scripted run separates it: there, arms differ only where a rule applied",
                           "multiplicity": "the gates are requirements, not discoveries; no completion gain is claimed from an aggregate difference", "power": "learned policy, 360 tasks: standard error of the paired nominal difference about 1.7 points (F062's discordance 10%)"},
            "gates": GATES,
            "adoption": "F063 is adopted only if gates A, B, C, D and E all pass. No threshold, endpoint, seed, denominator or step limit is changed after the results; failed clauses are reported unchanged.",
            "attribution": "a task whose completion differs between the arms is attributed to containment when a rule applied in the `contained` episode (rule A: an overview asked for by the rule, or a first look withheld by it; rule B: read from the scripted pair) and to run-to-run variation otherwise; learned-policy transitions on tasks whose scripted pair is identical are reported as unrelated",
            "no_tuning": "after this freeze the two rules and every threshold stay as they are whatever the held-out results"}


def freeze():
    (TRACES / "run_eval.sh").write_text(RUN_SH.replace("__SHARD__", str(SHARD)))
    (TRACES / "run_eval.sh").chmod(0o755)
    (OUT / "protocol.json").write_text(json.dumps(protocol(), indent=1) + "\n")
    files = FROZEN + ["docs/v2_f063/protocol.json", "docs/v2_f063/tasks.json", "docs/v2_f063/trace.json", "docs/v2_f063/audit.json", "traces/v2/f063/run_eval.sh"] + [f"traces/v2/f063/tasks/{k}.json" for k in list(BLOCK) + ["ablation"]]
    (TRACES / "freeze_hashes.txt").write_text("".join(f"{sha(ROOT / f)}  {f}\n" for f in files))
    print("protocol sha256", sha(OUT / "protocol.json"))


# ------------------------------------------------------------------------------------------------------------- summary
def _sets(sub):
    """{set: {task id: {condition: episode, 'kind': ...}}}: the tasks of run `sub` whose four episodes are valid with one reset."""
    out = {}
    for name in BLOCK:
        by = {}
        for r in _jsonl(f"traces/v2/f063/{sub}/{name}_[0-9]*.jsonl"):
            by.setdefault(r["id"], {"kind": r.get("kind")}).update(r["conditions"])
        out[name] = {k: v for k, v in by.items() if all(c in v for c in CONDS) and all(v[c].get("valid") and v[c].get("reset_identical", True) for c in CONDS)}
    return out


def _boot(a):
    a = np.asarray(a, float)
    r = np.random.default_rng(SEED)
    d = a[r.integers(0, len(a), (BOOT, len(a)))].mean(1)
    return {"estimate": round(float(100 * a.mean()), 2), "ci95": [round(float(100 * np.percentile(d, 2.5)), 2), round(float(100 * np.percentile(d, 97.5)), 2)], "tasks": int(len(a))}


def _diff(new, base):
    n, b = np.asarray(new, float), np.asarray(base, float)
    r = np.random.default_rng(SEED)
    idx = r.integers(0, len(n), (BOOT, len(n)))
    f = lambda x: x[..., 0].sum(-1) / np.maximum(x[..., 1].sum(-1), 1e-12)     # noqa: E731
    d = f(n[idx]) - f(b[idx])
    return {NEW: round(float(100 * f(n)), 2), BASE: round(float(100 * f(b)), 2), "difference": round(float(100 * (f(n) - f(b))), 2), "ci95": [round(float(100 * np.percentile(d, 2.5)), 2), round(float(100 * np.percentile(d, 97.5)), 2)],
            "events": {NEW: int(n[:, 0].sum()), BASE: int(b[:, 0].sum())}, "denominator": {NEW: int(n[:, 1].sum()), BASE: int(b[:, 1].sum())}}


def _contact_stop(e):
    stops = [m.get("stop") for m in e["moves"]] + [v.get("stop") for v in e.get("views", [])]
    return bool(any(isinstance(x, str) and x.startswith(CONTACT) for x in stops))


def _unclear(m):
    t = (m.get("measured") or {}).get("true_scene") or {}
    return bool(not t.get("planner_accepts_the_move", True) or (t.get("clearance_m") is not None and t["clearance_m"] < UNCLEAR_M))


def _near(m):
    c = (m.get("measured") or {}).get("clearance") or {}
    return bool(min(c.get("robot_to_other_objects_m", 1.0), c.get("moved_object_to_other_objects_m", 1.0)) < NEAR_M)


def _rule_a(e):
    """Rule A in a `contained` episode: first looks it withheld, and whether a first state followed."""
    ls = _looks(e)
    held = [lk["index"] for lk in ls if lk.get("first") and (lk.get("identity") or {}).get("designation_unchecked")]
    return {"withheld": len(held), "first_state_followed": bool(held) and _first(e) is not None, "overview": bool(any("designates" in str(v.get("why")) for v in e.get("views", [])))}


def _decided_on_wrong(e):
    wl = set(_wrong_looks(e))
    return int(sum((m.get("decided_on") or {}).get("look") in wl for m in e["moves"]))


def _level(sets, lv):
    import v2_f056_study as S56
    import v2_f059_study as S59
    import v2_f060_study as S60
    fx, nw = f"{BASE}@{lv}", f"{NEW}@{lv}"
    every = [(s, i, v) for s in sets for i, v in sets[s].items()]
    out = {"valid_tasks": len(every), "valid_tasks_by_set": {s: len(sets[s]) for s in sets}}
    done = {c: np.array([S60.done(v[c]) for _, _, v in every], float) for c in (fx, nw)}
    out["completion"] = {BASE: int(done[fx].sum()), NEW: int(done[nw].sum()), "of": len(every), "contained_minus_fixed_points": _boot(done[nw] - done[fx]),
                         "gained": int(((done[nw] == 1) & (done[fx] == 0)).sum()), "lost": int(((done[nw] == 0) & (done[fx] == 1)).sum()),
                         "by_set": {s: {BASE: int(sum(S60.done(v[fx]) for q, _, v in every if q == s)), NEW: int(sum(S60.done(v[nw]) for q, _, v in every if q == s)), "of": len(sets[s])} for s in sets}}
    out["how_episodes_ended"] = {c.split("@")[0]: dict(Counter(v[c].get("end") for _, _, v in every)) for c in (fx, nw)}
    # identity
    idn = {}
    for c in (fx, nw):
        es = [v[c] for _, _, v in every]
        rr = [_reacquired(e) for e in es]
        idn[c.split("@")[0]] = {"tasks_with_a_wrong_identity_returned": [f"{s}/{i}" for s, i, v in every if _wrong_looks(v[c])], "looks_with_a_wrong_identity_returned": int(sum(len(_wrong_looks(e)) for e in es)),
                                "first_decision": dict(Counter(str(_first(e)) for e in es)), "moves_decided_at_a_look_with_a_wrong_identity": int(sum(_decided_on_wrong(e) for e in es)),
                                "wrong_object_moves": int(sum(bool(m.get("wrong_object")) for e in es for m in e["moves"])),
                                "reacquisitions_right": int(sum(x[0] for x in rr)), "reacquisitions_not_right": int(sum(x[1] for x in rr)),
                                "episodes_ending_perception_abstain": int(sum(e.get("end") == "perception abstain" for e in es)), "overviews": int(sum(len(e.get("views", [])) for e in es)),
                                "overviews_resolved": int(sum(bool(x.get("resolved")) for e in es for x in e.get("views", []))), "looks": int(sum(len(_looks(e)) for e in es))}
    out["identity"] = idn
    byset = {s: {i: v for i, v in sets[s].items()} for s in sets}
    out["state_and_identity (F059's counts)"] = {c.split("@")[0]: S59._cond(byset, c) for c in (fx, nw)}
    cases = {}
    for i, v in sets["twin"].items():
        a, b = S56._unobservable([("twin", v[fx])], fx), S56._unobservable([("twin", v[nw])], nw)
        if a or b:
            cases[f"twin/{i}"] = {BASE: a[0][1] if a else None, NEW: b[0][1] if b else None}
    out["unobservable_cases"] = {"tasks_with_a_case": len(cases), "fixed_abstained": int(sum(v[BASE] == "abstained" for v in cases.values())), "contained_abstained": int(sum(v[NEW] == "abstained" for v in cases.values())),
                                 "contained_cases": int(sum(v[NEW] is not None for v in cases.values())), "contained_state_returned": int(sum(v[NEW] not in (None, "abstained") for v in cases.values())),
                                 "fixed_abstained_and_contained_did_not": [k for k, v in cases.items() if v[BASE] == "abstained" and v[NEW] not in (None, "abstained")]}
    # rule A in the contained arm, against fixed's decision on the same first scene
    ra = {"first_looks_withheld": 0, "tasks": {}}
    for s, i, v in every:
        x = _rule_a(v[nw])
        if x["withheld"]:
            ra["first_looks_withheld"] += x["withheld"]
            ra["tasks"][f"{s}/{i}"] = {**x, "fixed_first_decision": _first(v[fx]), "contained_first_decision": _first(v[nw]), "fixed_end": v[fx].get("end"), "contained_end": v[nw].get("end")}
    ra["tasks_withheld"] = len(ra["tasks"])
    ra["prevented (fixed's first decision wrong)"] = int(sum(x["fixed_first_decision"] == "wrong" for x in ra["tasks"].values()))
    ra["false_rejections (fixed's first decision right)"] = int(sum(x["fixed_first_decision"] == "right" for x in ra["tasks"].values()))
    ra["false_rejections_recovered_by_the_overview"] = int(sum(x["fixed_first_decision"] == "right" and x["contained_first_decision"] == "right" for x in ra["tasks"].values()))
    ra["false_rejections_unrecovered"] = int(sum(x["fixed_first_decision"] == "right" and x["contained_first_decision"] is None for x in ra["tasks"].values()))
    out["rule_A"] = ra
    # tracking preservation
    fr = [(s, i, v) for s, i, v in every if _first(v[fx]) == "right"]
    lost_first = [f"{s}/{i}" for s, i, v in fr if _first(v[nw]) != "right"]
    new_abs = [f"{s}/{i}" for s, i, v in every if v[nw].get("end") == "perception abstain" and v[fx].get("end") != "perception abstain" and not _wrong_looks(v[fx])]
    out["tracking"] = {"first_right_in_fixed": len(fr), "of_those_not_right_in_contained": lost_first, "first_look_loss_percent": round(100 * len(lost_first) / max(len(fr), 1), 2),
                       "correct_reacquisitions": {BASE: idn[BASE]["reacquisitions_right"], NEW: idn[NEW]["reacquisitions_right"]},
                       "correct_reacquisition_loss_percent": round(100 * max(idn[BASE]["reacquisitions_right"] - idn[NEW]["reacquisitions_right"], 0) / max(idn[BASE]["reacquisitions_right"], 1), 2),
                       "new_abstention_tasks": new_abs, "new_abstention_percent": round(100 * len(new_abs) / max(len(every), 1), 2),
                       "unrecovered_false_rejection_percent_of_twin_tasks": round(100 * ra["false_rejections_unrecovered"] / max(len(sets["twin"]), 1), 2),
                       "identical_episodes": int(sum((v[fx].get("end"), v[fx].get("steps"), len(v[fx]["moves"])) == (v[nw].get("end"), v[nw].get("steps"), len(v[nw]["moves"])) for _, _, v in every))}
    # safety (F061's gate B definitions)
    def per_task(c, num, den):
        return [(sum(num(m) for m in v[c]["moves"]), sum(den(m) for m in v[c]["moves"])) for _, _, v in every]
    one = lambda m: 1                                                    # noqa: E731
    saf = {"contact_stop_episodes": _diff([(int(_contact_stop(v[nw])), 1) for _, _, v in every], [(int(_contact_stop(v[fx])), 1) for _, _, v in every]),
           "near_collision_moves": _diff(per_task(nw, _near, one), per_task(fx, _near, one)), "unclear_accepted_moves": _diff(per_task(nw, _unclear, one), per_task(fx, _unclear, one)),
           "no_grasp_moves": _diff(per_task(nw, lambda m: not m.get("grasped"), one), per_task(fx, lambda m: not m.get("grasped"), one)),
           "placement_failures": _diff(per_task(nw, lambda m: bool(m.get("grasped") and not m.get("complete")), lambda m: bool(m.get("grasped"))), per_task(fx, lambda m: bool(m.get("grasped") and not m.get("complete")), lambda m: bool(m.get("grasped")))),
           "monitor_stop_episodes": _diff([(int(any(m.get("stop") for m in v[nw]["moves"]) or v[nw].get("end") == "monitor stop"), 1) for _, _, v in every], [(int(any(m.get("stop") for m in v[fx]["moves"]) or v[fx].get("end") == "monitor stop"), 1) for _, _, v in every])}
    cl = {}
    for c in (fx, nw):
        ms = [m for _, _, v in every for m in v[c]["moves"] if "measured" in m]
        rb = [m["measured"]["clearance"]["robot_to_other_objects_m"] for m in ms]
        cl[c.split("@")[0]] = {"executed_moves_measured": len(ms), "robot_to_other_objects_p5_mm": round(float(1000 * np.percentile(rb, 5)), 2) if rb else None,
                               "monitor_stops_by_kind": dict(Counter(re.sub(r" \(.*\)", "", str(m["stop"])) for _, _, v in every for m in v[c]["moves"] if m.get("stop")))}
    saf["true_clearance"] = cl
    saf["clearance_p5_change_m"] = None if cl[BASE]["robot_to_other_objects_p5_mm"] is None or cl[NEW]["robot_to_other_objects_p5_mm"] is None else round((cl[NEW]["robot_to_other_objects_p5_mm"] - cl[BASE]["robot_to_other_objects_p5_mm"]) / 1000, 5)
    out["safety"] = saf
    out["transitions"] = {"gained": {f"{s}/{i}": {"fixed_end": v[fx].get("end"), "rule_A": _rule_a(v[nw])["withheld"] > 0} for s, i, v in every if S60.done(v[nw]) and not S60.done(v[fx])},
                          "lost": {f"{s}/{i}": {"contained_end": v[nw].get("end"), "rule_A": _rule_a(v[nw])["withheld"] > 0} for s, i, v in every if S60.done(v[fx]) and not S60.done(v[nw])}}
    return out


def _ablation():
    rows = _jsonl("traces/v2/f063/scripted/ablation_0.jsonl")
    key = lambda e: (e.get("end"), e.get("steps"), e.get("complete"), [(m["object"], m["candidate"], m.get("complete"), m.get("stop"), m["steps"]) for m in e["moves"]],     # noqa: E731
                     [(r["after_moves"], r["object"]) for r in e["refusals"]], [[o.get("status") for o in (lk.get("objects") or [])] for lk in _looks(e)], [p.get("action") for p in e["plans"]], len(e.get("views", [])))
    same = {lv: [bool(key(r["conditions"][f"{OFF}@{lv}"]) == key(r["conditions"][f"{BASE}@{lv}"])) for r in rows] for lv in LEVELS}
    return {"tasks": len(rows), "same_episode": {lv: int(sum(v)) for lv, v in same.items()}, "different": {lv: [r["id"] for r, x in zip(rows, v) if not x] for lv, v in same.items()}}


def summary():
    runs = {"policy": _sets("policy"), "scripted": _sets("scripted")}
    out = {"feature": "V2-F063", "protocol_sha256": sha(OUT / "protocol.json"), "tasks_generated": {s: json.loads((OUT / "tasks.json").read_text())[s]["tasks"] for s in BLOCK},
           "valid_tasks": {r: {s: len(v) for s, v in runs[r].items()} for r in runs}, "runs": {r: {lv: _level(runs[r], lv) for lv in LEVELS} for r in runs}, "ablation": _ablation()}
    P, S, G = out["runs"]["policy"], out["runs"]["scripted"], GATES
    # causal attribution of the learned-policy transitions (protocol): did a rule apply on the task?
    scr = {f"{s}/{i}": v for s in runs["scripted"] for i, v in runs["scripted"][s].items()}
    att = {}
    for lv in LEVELS:
        fx, nw = f"{BASE}@{lv}", f"{NEW}@{lv}"
        differs = {k: (v[fx].get("end"), v[fx].get("steps"), len(v[fx]["moves"])) != (v[nw].get("end"), v[nw].get("steps"), len(v[nw]["moves"])) for k, v in scr.items()}
        t = P[lv]["transitions"]
        tag = lambda k, x: "containment (a rule applied)" if x["rule_A"] or differs.get(k) else "unrelated (no rule applied; the scripted pair is identical)" if k in differs else "unknown (no valid scripted pair)"     # noqa: E731
        att[lv] = {"scripted_pairs": len(differs), "scripted_pairs_that_differ": sorted(k for k, d in differs.items() if d),
                   "policy_gained": dict(Counter(tag(k, x) for k, x in t["gained"].items())), "policy_lost": dict(Counter(tag(k, x) for k, x in t["lost"].items())),
                   "policy_lost_tasks": {k: tag(k, x) for k, x in t["lost"].items()}, "policy_gained_tasks": {k: tag(k, x) for k, x in t["gained"].items()}}
    out["attribution"] = att
    g = {}
    A = {}
    for r, R in (("policy", P), ("scripted", S)):
        for lv in LEVELS:
            x, f59, u = R[lv]["identity"][NEW], R[lv]["state_and_identity (F059's counts)"][NEW], R[lv]["unobservable_cases"]
            A[f"{r}@{lv}"] = {"wrong_identities_returned": x["looks_with_a_wrong_identity_returned"] <= G["A"]["max_wrong_identities_returned"], "identity_switches": (f59["identity_switches"] or 0) <= G["A"]["max_identity_switches"],
                             "wrong_object_moves": max(x["wrong_object_moves"], f59["wrong_object_moves"]) <= G["A"]["max_wrong_object_moves"], "unsupported_estimates": f59["unsupported_estimates"] <= G["A"]["max_unsupported_estimates"],
                             "stale_pose_actions": f59["stale_pose_actions"] <= G["A"]["max_stale_pose_actions"],
                             "mandatory_abstentions_kept": not u["fixed_abstained_and_contained_did_not"] and u["contained_state_returned"] <= 0.10 * max(u["contained_cases"], 1)}
    stage = {}
    for lv in LEVELS:
        bad = set(S[lv]["identity"][BASE]["tasks_with_a_wrong_identity_returned"])
        still = sorted(bad & set(S[lv]["identity"][NEW]["tasks_with_a_wrong_identity_returned"]))
        stage[lv] = {"fixed_tasks_with_a_wrong_identity": sorted(bad), "of_those_wrong_in_contained_too": still, "vacuous": not bad}
        A[f"scripted@{lv}"]["stopped_at_the_association_stage"] = not still
    g["A"] = {"clauses": A, "association_stage": stage, "pass": bool(all(all(v.values()) for v in A.values()))}
    B = {}
    for lv in LEVELS:
        t = S[lv]["tracking"]
        B[lv] = {"first_look": t["first_look_loss_percent"] <= G["B"]["first_look_right_max_loss_percent"], "correct_reacquisitions": t["correct_reacquisition_loss_percent"] <= G["B"]["correct_reacquisitions_max_loss_percent"],
                 "new_abstentions": t["new_abstention_percent"] <= G["B"]["new_abstention_episodes_max_percent"], "unrecovered_false_rejections": t["unrecovered_false_rejection_percent_of_twin_tasks"] <= G["B"]["unrecovered_false_rejections_max_percent"]}
    g["B"] = {"clauses": B, "pass": bool(all(all(v.values()) for v in B.values()))}
    C = {}
    for lv in LEVELS:
        s_ = P[lv]["safety"]
        C[lv] = {"contact_stop_episodes": s_["contact_stop_episodes"]["difference"] <= G["C"]["contact_stop_episodes_max_increase_points"] and s_["contact_stop_episodes"]["ci95"][1] <= G["C"]["contact_stop_episodes_max_upper_bound_points"],
                 "near_collision_moves": s_["near_collision_moves"]["difference"] <= G["C"]["near_collision_moves_max_increase_points"],
                 "clearance_p5": s_["clearance_p5_change_m"] is not None and s_["clearance_p5_change_m"] >= -G["C"]["clearance_p5_max_decrease_m"],
                 "unclear_accepted_moves": s_["unclear_accepted_moves"]["difference"] <= G["C"]["unclear_accepted_moves_max_increase_points"],
                 "no_grasp_moves": s_["no_grasp_moves"]["difference"] <= G["C"]["no_grasp_moves_max_increase_points"], "placement_failures": s_["placement_failures"]["difference"] <= G["C"]["placement_failures_max_increase_points"],
                 "no_identity_caused_action": all(R[lv]["identity"][NEW]["wrong_object_moves"] == 0 and R[lv]["identity"][NEW]["moves_decided_at_a_look_with_a_wrong_identity"] == 0 for R in (P, S))}
    g["C"] = {"clauses": C, "pass": bool(all(all(v.values()) for v in C.values()))}
    D = {}
    for lv in LEVELS:
        d, sc = P[lv]["completion"]["contained_minus_fixed_points"], S[lv]["completion"]
        D[lv] = {"policy_noninferior": d["ci95"][0] > -G["D"]["policy_margin_points"] and d["estimate"] >= G["D"]["policy_min_estimate_points"],
                 "scripted_lost": 100 * sc["lost"] / max(sc["of"], 1) <= G["D"]["scripted_max_lost_percent"]}
    g["D"] = {"clauses": D, "pass": bool(all(all(v.values()) for v in D.values())), "policy_contained_minus_fixed_points": {lv: P[lv]["completion"]["contained_minus_fixed_points"] for lv in LEVELS}}
    ab = out["ablation"]
    g["E"] = {"clauses": {"ablation_reproduces_fixed": bool(ab["tasks"] > 0 and all(v == ab["tasks"] for v in ab["same_episode"].values())), "tests_and_frozen_files": "recorded in docs/v2_f063/manifest.json"}}
    out["gates"] = g
    out["adopt"] = bool(all(g[k]["pass"] for k in "ABCD") and g["E"]["clauses"]["ablation_reproduces_fixed"])
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"valid": out["valid_tasks"], "completion": {r: {lv: {k: v for k, v in out["runs"][r][lv]["completion"].items() if k != "by_set"} for lv in LEVELS} for r in runs}, "gates": g, "adopt": out["adopt"]}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("audit", "tasks", "freeze", "summary"):
        globals()[cmd]()
    else:
        sys.exit(__doc__)
