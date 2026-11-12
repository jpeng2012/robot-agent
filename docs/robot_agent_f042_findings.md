# F042 — Native RoboCasa cup retrieval from a drawer: first native task success

**Result.** One registered episode of the native RoboCasa task `PickPlaceDrawerToCounter` (measuring cup, seed 18, layout 1 /
style 1, PandaOmron, native base placement) reached native task success at step 911 of a registered **1,050-step
experimental horizon**, in one attempt, with a scripted and monitored executor. The task's original limit is 750 steps;
no success is claimed under that limit.

This is evaluation-only work. No production code (`src/`) changed. No model, policy or Swift call was involved.

## 1. What was run, and how to read it

Three kinds of evidence are used. They are kept apart throughout.

| Kind | Meaning | Where |
|---|---|---|
| **Registered episode** | The simulator environment was stepped (`env.step`). Configuration, thresholds and hashes were written to a registration file before the run. | E0b (free-space reach, 10 runs), E1a, E1c, E1e, E2 (one run each) |
| **Scratch simulation** | A copy of the simulator state was used; the registered environment was reset and inspected but never stepped. Kinematic (IK continuation, or a fitted response model) or dynamic (re-implemented controller, validated by replaying recorded episodes). | E0, E0c, E0d, E1b, E1d, E2 Phase 0, and every preflight |
| **Offline check** | Analysis of recorded telemetry, hash verification, source inspection. | E1b analysis, evidence manifests, evaluator hashes |

Setup common to all stages: RoboCasa 1.0.1 (`3443cdf3`), robosuite 1.5.2 (`5ce6643f`), MuJoCo 3.3.1. Composite controller
`HybridMobileBase`; arm `OSC_POSE` in delta mode, base frame, 20 Hz (25 physics substeps per policy step), base and torso
held. The drawer starts about 0.30 m open (RoboCasa fraction 0.909). The only task change is pinning the object group; the
drawer state, placement regions, distractor and success predicate are native.

## 2. Progression

### E0 – E0d: feasibility screening (scratch; E0b registered)

- **E0 (scratch, 20 seeds, dish brush).** Geometry and scratch-IK screen of a top-down grasp. The first plan (centroid grasp,
  straight-up retreat) hit the counter and the wall cabinet and was replaced (most-exposed grasp point, diagonal retreat).
  An initial "13/20 grasp-and-lift feasible" figure was **withdrawn**: it used the model's loose bounding box, whose bottom
  lies 5.6 cm below the drawer floor.
- **E0b (registered, free space only, 5 seeds).** The real controller followed lateral → transit → pre-grasp above the
  drawer. Attempt 1 had a monitor bug (orientation error measured against the segment's final orientation); it was fixed and
  the same five runs were repeated. Result: 4 of 5 reached the pre-grasp; seed 3 stopped validly at step 1 (arm link 2.4 cm
  from the drawer front, below the 3 cm free-space limit).
- **E1a plan check (scratch, dish brush).** With ray-based local geometry no grasp met the drawer-floor clearance. No
  motion was run.
- **E0c (scratch, 20 seeds × 8 native object groups).** Grasp feasibility from actual collision meshes, in four levels:
  L1 reachable pre-grasp, L2 collision-free open-gripper placement, L3 two-pad closing sweep, L4 plausible retention plus a
  collision-free extraction. v1 and v2 are preserved; v3 measures the real opening (counter-top lip at y = −0.65, drawer
  front panel inner face at y = −0.87).
  - Dish brush, whisk, tongs, peeler, pizza cutter, wooden spoon: L2 on 0/20 seeds. Aluminum foil cannot be initialised.
  - Measuring cup: L2 and L3 on 5/20 seeds (7, 9, 15, 16, 18; 5 mm handle pinch), **no extraction path** with a straight
    slide (the hand meets the drawer front panel).
- **E0d (scratch, the five L3 seeds).** Search over lift height, lateral shift and cup yaw with the grasp unchanged, then
  tilted grasps. Only **seed 18** (MeasuringCup005, 14 cm long) has complete L1–L4 solutions: 30 of 420 paths, all with a
  +30° yaw. Seeds 7, 15, 16 fail because the 21 cm cups cannot be lifted or turned out from under the lip; seed 9 fails on
  hand-to-counter clearance by fractions of a millimetre. The candidate used from here on: grasp 0, lift 4 cm, yaw +30°,
  lateral −6 cm, slide 7 cm, final lift 16.9 cm.

### E1a and E1c: two registered attempts that stopped before the grasp

| | E1a | E1c |
|---|---|---|
| Executor | 4 mm per-step command cap in all near phases | 15 mm cap until 4 cm above the grasp, and in the upper final lift |
| Stop | step 363, descent step budget (200) exhausted, 3.4 cm above the grasp | step 228, tracking error > 1 cm for 5 steps, 3.6 cm above the grasp |
| Safety state at the stop | no contact; clearance 2.95 cm; joint margin 0.334 rad | no contact; clearance 3.72 cm; joint margin 0.273 rad |
| Observed cause | the controller moves about 26% of each commanded delta per step (1.06 mm per step at a 4 mm cap) | below z ≈ 0.87 m the arm reconfigures (joints 2, 5, 7); at the fast cap the hand left the line by 11 mm |
| What the preflight missed | it assumed each commanded delta is reached within one step | its response model was isotropic and fitted in free space |

After the E1c stop the executor sent zero commands. The hand drifted a further 15.4 mm in 10 steps and was still moving.

**E1b (offline + scratch)** explained E1a: the response ratio is constant (0.25–0.26) in every phase regardless of the cap, so
the cap, not the controller, set the speed. A fitted response model reproduced the E1a step counts and predicted the horizon,
but not lateral tracking; that is what E1c then exposed.

### E1d: controller replay and the latched hold (scratch dynamic simulation)

- **Controller-level simulation.** The delta OSC was re-implemented from the installed robosuite source and run on a scratch
  copy with all parameters read from the live controller. It is accepted as evidence only through replay: the recorded E1a
  and E1c actions, replayed open-loop, reproduce the recorded hand trajectory within 0.85 mm and 1.64 mm, the post-stop drift
  (15.1 mm simulated, 15.4 mm recorded), and, closed-loop, both physical stops at the exact step (363 and 228).
- **Root cause of the drift.** In delta mode the goal is recomputed from the measured hand position at every policy step
  (`goal_update_mode = "achieved"`), so a zero command only damps velocity; nothing holds a position. Residual joint motion
  at the stop carried the hand. Removing the null-space posture term in simulation did not reduce the drift.
- **Latched hold.** The pose measured at the stop is latched and each hold step commands (latched − measured) through the
  existing delta interface. It returns the hand to within 0.5 mm in every tested state. After a fast stop inside the
  reconfiguration zone the transient peak is still 6–13 mm; along the adopted schedule it is at most 2.1 mm. Joints keep
  settling for up to about 3 s.
- **Descent schedule.** Fast-to-slow transitions at z = 0.94, 0.92 and 0.90 m all track like the slow descent (≤ 1.9 mm).
  z = 0.92 m was adopted. Without the two-speed final lift no candidate leaves a usable reserve under 750 steps.

### E1e: registered extraction success

One registered episode with three executor changes (latched hold on a soft stop, z = 0.92 m transition, two-speed final
lift). All five checkpoints passed at **step 669** of 750; no stop, no hold.

| Checkpoint | Step | Evidence |
|---|---|---|
| grasp | 367 | both pads on the cup 9 steps into the close; finger gap 1.86 cm; cup moved 0.7 mm |
| lift | 420 | cup rose 4.0 cm; touches only the gripper |
| yaw | 496 | cup yawed 28.8° (commanded 30°) |
| slide | 576 | cup's rearmost point 3.0 cm in front of the counter lip |
| extraction | 669 | cup's lowest point 2.9 cm above the counter top |

### E2 Phase 0: placement feasibility (scratch dynamic simulation)

The scratch simulation was extended with the gripper. Replaying the recorded E1e actions reproduces the whole run including
the grasp (hand ≤ 0.95 mm, cup ≤ 0.93 mm, finger gap ≤ 1.7 mm). From that restored state, four placement shifts (12, 16,
19.5, 22 cm) all reached native success in scratch; 19.5 cm is the smallest with no overhang. The continuation needs about
240 steps, so the task cannot finish within the 81 steps left under 750.

### E2: registered native task success

One registered episode: the E1e extraction unchanged, then carry (+19.5 cm in y) → 8-step settle → lower → settle →
release → clear (+3 cm) → withdraw → 20-step verification.

| Item | Value |
|---|---|
| Completion | step 911 of 1,050; 139 steps unused; no stop, no hold |
| Extraction | five checkpoints passed at step 669, identical to E1e step for step |
| Cup on the counter | step 779 |
| Pads off the cup | step 780 (4 steps into the release) |
| Native predicate first true | **step 873** |
| Native predicate during verification | true on all 20 steps and at the end; the re-implementation agreed on every step |
| Gripper to cup at the end | 0.308 m (threshold 0.25 m) |

## 3. Measurements from the E2 registered episode

| Quantity | Value | Limit |
|---|---|---|
| Minimum arm clearance | 2.73 cm (finger to drawer floor, during the close); 3.02 cm in the placement phases | 1.8 cm (3 cm in free phases) |
| Minimum carried-cup clearance | 2.82 cm (carry, to the counter top below) | 1.8 cm |
| Cup to non-target geometry while lowering | ≥ 3.14 cm | 1.8 cm |
| Minimum joint margin | 0.303 rad (joint 7, during the close); 0.559 rad in the placement phases | 0.05 rad |
| Peak tracking error | 5.2 mm (carry-settle hold); ≤ 3.3 mm elsewhere; 0.32 mm while lowering | 10 mm for 5 steps |
| Peak orientation error | **0.099 rad** during the yaw; ≤ 0.024 rad in the placement phases | 0.10 rad for 5 steps |
| Grasp retention | both pads in contact on every step from 332 to 779; drift ≤ 1.4 mm and 0.015 rad | 10 mm, 0.15 rad |
| Release | cup 1.4 mm above the counter before release; no gripper contact after step 780 | recontact is a hard stop |
| Cup stability | moved 2.0 mm and tilted 0.007 rad since placement; < 0.02 mm per step over the last 20 steps | 10 mm, 0.1 rad |
| Cup resting pose | (0.482, −0.557, 0.941) m, base on the counter top, 2.1 cm behind the lip | — |
| Robot contact with any fixture | none | hard stop |

Scratch versus registered: the closed-loop scratch run predicted 911 steps; the registered run took 911. Two phases differ by
one step in opposite directions (descent 126 predicted, 125 actual; lowering 27 predicted, 28 actual).

## 4. Safety monitors and allowances

Monitors evaluated on every policy step (registered thresholds, unchanged since E1a unless noted):

- arm clearance to all non-target geometry: 3 cm in free phases, 1.8 cm otherwise;
- arm joint margin 0.05 rad; base drift 2 mm;
- any robot contact with a fixture; any non-gripper robot contact with the cup;
- tracking: 3 cm / 0.15 rad for 10 steps (free), 1 cm / 0.10 rad for 5 steps (near, carried, holds);
- cup disturbed before the grasp (5 mm); grasp slip (1 cm, 0.15 rad); pad loss for 3 steps; finger gap < 2 mm;
- carried-cup clearance 1.8 cm (added in E1c);
- stall, per-phase step budgets, checkpoint criteria, horizon.

Stop handling (E1e onward): soft violations stop progression and invoke the monitored latched hold; hard violations (robot
contact, arm clearance, joint margin, base drift, horizon, gripper recontact after release) issue no further command. A stop
is reported as stabilised only if the hand and the joints settle with no hard violation.

Allowances, each explicit and registered:

1. Gripper–cup contact from the close onward (E1a).
2. The cup may touch what it rested on (the drawer floor) until the lift-off ends (E1a).
3. During lowering and release the cup may approach and touch **only** the target counter-top geom
   `counter_main_main_group_top_left_0`; its clearance to everything else stays ≥ 1.8 cm (E2).
4. Gripper–cup contact until the release has finished; afterwards any contact is a hard stop (E2).

Horizon override: the executor limit was raised from 750 to 1,050 steps for E2 only. The environment is built exactly as in
every earlier stage; robosuite uses `horizon` only for its `done` flag and RoboCasa does not read it, so control frequency,
physics and termination semantics are unchanged. The native predicate and its helpers were verified against recorded source
hashes, and the simulator checkouts against their commits.

## 5. Limitations

- **One seed, one fixed scene, one engineered path.** The grasp and extraction parameters came from a search on this scene;
  four other measuring-cup seeds have no extraction solution, and no other native object passes gripper placement.
- **The drawer was already open.** Drawer opening (F041) was not combined with this task.
- **Simulation only.** This is simulated manipulation, not real-robot execution. The executor uses privileged simulator
  state (object and fixture geometry, contacts).
- **No reusable skill is demonstrated**, and nothing here shows generalisation across objects, scenes or seeds.
- **No learned manipulation policy** is involved; the motion is scripted.
- **The latched stop behaviour was not exercised in the registered runs.** It passed the scratch preflight tests; E1e and
  E2 never triggered a stop.
- **The yaw orientation error peaked at 0.099 rad**, just under the 0.10 rad threshold. A small change in dynamics could
  trip it.
- **Native success is claimed only under the 1,050-step horizon.** The task completed at step 911 and the predicate first
  became true at step 873, both after the original 750-step limit.
- The scratch dynamic simulation holds the base and torso fixed and was validated on this seed and these motions only.
- Preflight checks written during a stage were revised twice after their first development run (E1e stabilisation check,
  E2 step-count match); both revisions are recorded in the registrations.

## 6. Provenance

- Scripts (19, committed): `f042_gate*.py`, `f042_e0d*.py`, `f042_e1a*.py`, `f042_e1b*.py`, `f042_e1c*.py`, `f042_e1d*.py`,
  `f042_e1e*.py`, `f042_e2p0*.py`, `f042_e2*.py`. Each worker imports the previous one unchanged.
- `docs/f042/`: registrations, summaries, evidence manifests and the small scratch results of every stage (byte-identical
  copies).
- `docs/f042/trace_manifest.json`: sha256 of all 647 raw F042 trace files (32 MB, gitignored), the script hashes and the
  simulator revisions. Pinned raw results: E2 `a04e1b94…`, E1e `d6349417…`, E1c `f4ed8c18…`, E1a `21b4c8ff…`.
- E2 registration `bba3708e…`, evidence manifest `be0a92c5…` (81 F040–F042 files), worker `338e6847…`.
- Full regression suite at closeout: 625 passed, 3 skipped.
