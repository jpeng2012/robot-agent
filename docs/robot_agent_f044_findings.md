# F044 — Autonomous grasp and approach planning (complete)

Status: closed. Development on seeds 0–39, one efficiency cycle, then a frozen paired evaluation against F043 on the
untouched seeds 40–59. Scratch simulation only; no production change.

**Headline (held-out seeds 40–59, one attempt per algorithm per scene):** F044 completes extraction on 5/20 scenes, all
within 750 steps; frozen F043 on 3/20, none within 750 steps. F044 keeps F043's three successes and adds seeds 53 and 59.

**Evidence kinds in this feature**

| Kind | What F044 has |
|---|---|
| Geometric feasibility | accessibility, grasp, approach and extraction-plan stages (posture-model kinematics, unchanged swept-path checker) |
| Scratch dynamic simulation | dynamic grasp and dynamic extraction (re-implemented controller and gripper on a scratch copy) |
| Registered simulation (`env.step`) | none |
| Native RoboCasa task success | none claimed: no placement was attempted and the native predicate was not evaluated |

The sections below are in chronological order: development report (pre-optimization baseline), efficiency cycle and freeze,
paired evaluation. The development table reports the pre-optimization baseline; the frozen algorithm is the one in
"Efficiency cycle".

## Development result on seeds 0–39 (pre-optimization baseline, `a2`)

| Stage | F043 frozen baseline | F044 planner (iteration 2 settings) |
|---|---|---|
| 1. Scene accessible (arm ≥ 3 cm from everything at reset) | 28 | 28 |
| 2. Valid grasp generated | 10 (top-down) | 22 |
| 3. Continuous collision-free approach | not tracked separately (seeds 9 and 35 failed here) | 22 |
| 4. Dynamic grasp established | not tracked separately | 14 |
| 5. Extraction plan feasible | not tracked separately | 14 |
| 6. Dynamic extraction complete | 5 (7, 15, 16, 18, 37) | 10 (0, 7, 9, 15, 16, 18, 21, 31, 35, 37) |

- Unconditional success: 10/40 against 5/40. Conditional on a valid grasp: 10/22 against 5/10.
- All five baseline scenes are retained. New: 0, 9, 21, 31, 35.
- Step counts: 624–846. Five completions are within the official 750-step limit (7, 9, 15, 18, 35); five are not
  (0: 779, 16: 772, 21: 785, 31: 768, 37: 846) and count only under the 1,050-step experimental horizon that F043 also used.
- Evidence kind: scratch dynamic simulation (the F042 re-implemented controller and gripper), one attempt per scene per
  iteration. Seeds 0–39 were used for tuning, so these numbers are development results, not a generalisation estimate.
- Baseline numbers are the recorded F043 results (`traces/f044/split_and_baseline.json`); the baseline was not rerun.

## Algorithm (`f044_worker.py`, imports the frozen F043 chain unchanged)

1. **Posture model.** The OSC controller's null-space term pulls the arm toward its initial joints, so at a given hand pose
   the arm settles at the posture closest to them in the mass metric. `Plan._ik` implements this and replaces the plain IK
   continuation inside the unchanged F042 swept-path checker. Against the recorded F043 dynamic traces of seeds 18 and 7 it
   predicts the joints within 0.02 / 0.012 rad on average (0.24 / 0.36 rad transient during fast motion); the plain
   continuation was off by up to 1.47 rad on seed 18. Cost 0.3–0.6 ms per pose.
2. **Grasp-first generation.** Grasp frames = the F042 grasp points (under-counter filter removed) × approach directions
   (top-down, tilt 15–60°, azimuth every 30°) × both wrist rolls. A floating-gripper test (hand, fingers, link 7 only)
   rejects about 97% of frames in milliseconds; survivors get multi-start IK relaxed to the posture model, the F042 closing
   sweep, and a retreat along the approach axis to a pre-grasp where the whole arm is 1 cm above the free-space limit.
3. **Approach route.** Proposals from the reset pose to the pre-grasp: joint-space interpolation toward the pre-grasp posture
   (converted to hand-pose waypoints, optionally through a hover point) and "turn at the reset position, then go" templates
   (short or long way round, direct / hover / in front of the lip). Each proposal is verified forward with the unchanged
   checker (3 cm free, 1.8 cm near, 0.05 rad joint margin). No RRT was needed for the scenes that have a grasp.
4. **Selection.** Up to 12 grasps spread over distinct directions; the frozen F043 extraction search for each; plans ranked
   by (secure pinch first: top-down or ≥ 15 mm deep, then margin, then pinch torque); the first plan that passes the
   whole-path joint-continuity and joint-speed preflight is executed.
5. **Execution.** The frozen F043 executor, monitors, lift-off guard and extraction controller; only the approach loop
   follows the planned waypoints (phase names `transit`, `pre_grasp`, `descend`, so the same thresholds apply).

No threshold, monitor, physics, robot geometry, task definition or success predicate was changed.

## Iterations (all in `traces/f044/`)

| Tag | Change | Outcome |
|---|---|---|
| `g0_smoke` | Dense frames + floating-gripper prefilter, plain IK | Reproduces the three F043 top-down grasps on seed 18 |
| (posture check) | Posture model vs recorded traces | Adopted (numbers above) |
| `g1` | Posture model + fixed task-space route templates | 20 scenes with grasp + approach |
| `g2_smoke`, `g3` | Multi-start goal postures, joint-interpolated proposals, roomier end of the free route, templates as fallback | 21 scenes |
| `a1_smoke` | First dynamic run, seed 18 | Stop: free phase ended 1 cm above the grasp, overshoot tripped the 3 cm monitor |
| `g4`, `a1` | Pre-grasp must be 1 cm above the free limit | 22 scenes with grasp + approach; 7 extractions; regressions on 7, 15, 18 |
| `g5`, `a2` | Secure-pinch tier, preflight inside planning, 12 diverse grasps, coarser waypoints | **10 extractions (adopted)** |
| `g6`, `a3` | Extra 10 mm pinch depth counted as secure | Rejected: 7 extractions, tilted 10 mm pinches slip |
| `final_check` | Final file, iteration 2 settings, seeds 0, 7, 18, 21 | Identical outcomes, step counts and paths to `a2` |

## Failure analysis (30 development scenes without an extraction)

- **Blocked at reset, 12 scenes** (3, 4, 5, 8, 10, 11, 13, 22, 27, 33, 36, 39): link 1 is 1.8–3.0 cm from the open drawer
  front before any motion. Measured on seed 22: the clearance does not improve with joint 1 and the fixed arm base link is
  1.5 mm from the drawer. An arm-only planner cannot clear this under the 3 cm rule; it needs base repositioning or a
  change to the safety contract.
- **No grasp, 6 scenes** (1, 14, 19, 25, 26, 28): the cup handle is almost entirely under the counter; on 1, 19, 26 no
  gripper placement fits at all, on 14, 25, 28 the few that fit are not reachable or have no route.
- **No extraction plan, 8 scenes** (2, 6, 12, 17, 23, 30, 32, 34): grasp and approach exist, mostly tilted, but the frozen
  F043 path family (lift, yaw, pitch-while-withdraw) breaks arm clearance or contact rules from those grasps. Three of
  these are the 30–32 g cups.
- **Slip, 4 scenes** (20, 24, 29, 38): only tilted 5 mm pinches had a plan, and those rotate in the hand at lift-off
  (about 0.15 rad). Tilted 15 mm pinches held on 21 and 31; tilted 10 mm did not.

## Limitations

- Development numbers only; nothing has been run on seeds 40–59 or in the registered environment.
- Half of the completions exceed the 750-step limit; the approach is stop-and-go between waypoints (140–313 steps).
- The posture model was checked on two traces; its transient error is largest during fast free motion.
- Grasp generation takes 10–280 s per scene and the full pipeline up to about 4.5 minutes.
- As in F043, the runtime uses simulator cup pose and geometry.

## Recommended frozen evaluation protocol (needs approval)

1. Freeze `f044_worker.py` and `f044.py` by sha256 together with the F042/F043 chain, simulator revisions and the default
   configuration (grasps settings `CFG`, selection settings `PLAN`, iteration 2 values).
2. Seeds 40–59, scratch dynamic simulation, one attempt per scene, 1,050-step horizon, no changes after the first run.
3. Run the frozen F043 baseline on the same 20 scenes for a like-for-like comparison.
4. Report all six stages, unconditional and grasp-conditional success, and completions within 750 steps separately.
5. Registered transfer of the successful scenes only after that, as in F043.

## Efficiency cycle (after the report above) and freeze v1

Pre-optimization baseline preserved in `traces/f044/baseline_v1/` (code copies, hashes, per-scene outcomes: 10 complete under
1,050 steps, 5 within 750). Grasp generation and plan selection were not changed; only approach execution was.

| Tag | Change | Complete (1,050) | Within 750 | Steps of the 10 successes |
|---|---|---|---|---|
| `a2` (baseline) | stop at every waypoint, slow descent | 10 | 5 | 624–846 |
| `e1` | free route tracked as one blended path; descent fast only where the posture model predicts ≤ 0.02 rad joint motion per step and > 4 cm from the grasp | 10 | 6 | 623–776 |
| `e2` (adopted) | `e1` + free-route command cap × 1.5 on stretches with the same posture criterion (last three sub-targets, rotation cap unchanged) | 10 | 10 | 575–742 |
| `final_v2` | final file, defaults, all 40 development scenes | 10 | 10 | identical to `e2` on every scene |

- Same grasp and extraction plan chosen on every scene as in the baseline; the four slip scenes and eight no-plan scenes are unchanged.
- No new monitor stop. Minimum carried-cup clearance is unchanged to within 0.3 mm and minimum arm clearance to within
  0.7 mm, except seed 9 (4.21 cm to 3.97 cm).
- Cost: the largest path-tracking error rose from 3–6 mm to 12–21 mm on the ten successes, because the blended route cuts
  corners between waypoints (this already appears in `e1`). The free-phase limit is 30 mm sustained for 10 steps, so the
  margin to that monitor is smaller than before (9 mm at worst, seed 0).
- Seed 0 finishes at 742 steps, 8 inside the limit; the others have 31–175 steps of reserve.
- No threshold, monitor, checkpoint hold or extraction-controller setting was changed. The F043 extraction phases still
  take about 350–400 steps.
- Regression suite: 625 passed, 3 skipped.

Freeze: `docs/f044/freeze_v1.json` (code and import-chain hashes, defaults, simulator revisions, pip-freeze hash, 448 raw
result hashes). Paired evaluation: `f044_eval.py` with `traces/f044_eval_v1/registration.json` (seeds 40–59, F043 and F044
on the same scenes, one attempt each, 750- and 1,050-step outcomes, full funnel). The registration is not approved and the
client refuses to run; a dry run on development scene 18 (`traces/f044_evaldry/`) completed for both algorithms.

## Paired frozen evaluation v1 (seeds 40–59, scratch dynamic simulation, one attempt per algorithm per scene)

Approved by the user; run once; no tuning, retry or substitution. Evidence: `traces/f044_eval_v1/` (F043),
`traces/f044/eval_v1_grasps`, `traces/f044/eval_v1_auto` (F044), hashes in `docs/f044/eval_v1_manifest.json` (93 files).
These are extraction results (cup carried clear of the counter lip and above the counter), NOT native RoboCasa task success:
no placement was attempted and the native predicate was not evaluated.

| Stage | F043 frozen | F044 frozen |
|---|---|---|
| Accessible at reset | 16 | 16 |
| Valid grasp | 7 (top-down) | 15 |
| Continuous collision-free approach | not a separate F043 stage | 15 |
| Extraction plan feasible | 4 | 7 |
| Dynamic grasp established | 3 | 5 |
| Dynamic extraction complete, 1,050 steps | 3 (46, 52, 55) | 5 (46, 52, 53, 55, 59) |
| Dynamic extraction complete, 750 steps | 0 (876–938 steps) | 5 (584–693 steps) |

- Unconditional: 5/20 against 3/20. Conditional on a valid grasp: 5/15 against 3/7.
- Recovered by F044: 53, 59 (F043 had top-down grasps but no extraction plan). Regressed: none.
- F044 failures: blocked at reset 4 (44, 51, 54, 58); no grasp 1 (47); no extraction plan 8 (41, 42, 43, 45, 48, 49, 56, 57);
  monitor stop 2 — seed 40 tracking error > 1 cm for 5 steps at the start of the slow descent (before the grasp), seed 50
  cup rotated 0.257 rad in a tilted 5 mm pinch at the grasp check. Both were soft stops ending in a settled latched hold.
- F043 failures: no top-down pre-grasp or grasp 13, no plan 3 (49, 53, 59), preflight joint discontinuity 1 (40).
- Safety: no robot-fixture contact and no whole-arm clearance below the limits (3 cm free, 1.8 cm near) in any of the 9
  recorded dynamic traces. On the F044 successes: minimum arm clearance 2.39–3.28 cm, carried-cup clearance 1.92–2.56 cm
  (limit 1.8 cm), peak tracking error 9.1–21.1 mm (free limit 30 mm). F043 successes: arm 2.47–3.14 cm, cup 2.10–2.61 cm,
  tracking 3.0–5.6 mm.
- Cost: 40 attempts; 984 s wall at 10 parallel workers; summed worker time 2,259 s (F043) and 3,261 s (F044).
- Not established: whether the seed 40 stop is related to the efficiency changes (no rerun was allowed); transfer to the
  registered environment; native task success.

## Closeout

- Evidence index: `docs/f044/trace_manifest.json` (freeze, evaluation manifest, pre-optimization baseline manifest and code
  copy, approved registration, summary, split, monitor-stop telemetry in `eval_v1_monitor_stops.json`).
- Integrity at closeout: 448/448 freeze files, 93/93 evaluation files, 104/104 baseline files, 647/647 F042 and 569/569 F043
  raw files match their recorded hashes. Regression suite: 625 passed, 3 skipped.
- Open items, none started: the reset-blocked scenes (12/40 development, 4/20 held-out) need base repositioning or a
  safety-contract decision; the F043 extraction path family has no plan from most tilted grasps (8/20 held-out); tilted
  shallow pinches slip; the seed 40 descent stop is unexplained; no registered transfer and no native task attempt.
