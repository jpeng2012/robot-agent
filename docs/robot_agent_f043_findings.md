# F043 — Measuring-cup extraction skill: generalisation audit, pitch-assisted extraction, registered transfer and a fresh-scene test

**Result in one paragraph.** The F042 method solved one scene. F043 turned it into a scene-independent extraction algorithm
that extracts long measuring cups by pitching them out of the drawer. Frozen, it completed extraction in registered RoboCasa
simulation on four scenes of the original block (seeds 18, 16, 15, 7; one attempt each; all monitors passing). On an
untouched block of 20 new scenes (seeds 20–39) it completed scratch extraction on **1 of 20**. The method does not generalise
well: most scenes offer no top-down grasp from the fixed base, and among the ones that do, three different things failed.
F043 evaluates **extraction only**; placement and native task success were not attempted.

Evaluation-only work. No production code (`src/`) changed. No model, policy or Swift call was involved.

## 1. Four kinds of evidence

| Kind | What it means | Where in F043 |
|---|---|---|
| **Geometric screening** | Scratch kinematics only: IK continuation and collision checks on a copy of the scene. Says a grasp or path exists under the sampled motions; says nothing about dynamics. | Phases 0–4, and the grasp screen of the fresh block |
| **Scratch dynamic extraction** | The F042 scratch simulation (re-implemented OSC and gripper, validated by replaying registered runs). The registered environment is reset but never stepped. | Phases 5–6, autonomous development, frozen evaluation, fresh block |
| **Registered extraction** | The registered environment was stepped, with the configuration frozen and registered beforehand. | Transfer validation only (4 episodes) |
| **Native task success** | RoboCasa's own predicate (cup on the counter, gripper withdrawn). | Not evaluated in F043 (F042 E2 did it for seed 18 only) |

Setup throughout: native `PickPlaceDrawerToCounter`, layout 1 / style 1, PandaOmron, native base placement, measuring-cup
group pinned, drawer already open; RoboCasa `3443cdf3`, robosuite `5ce6643f`, MuJoCo 3.3.1; delta OSC arm, base held.
All F042 monitors and thresholds unchanged: arm clearance 3 cm free / 1.8 cm near, carried-cup clearance 1.8 cm, joint margin
0.05 rad, tracking 1 cm / 0.10 rad for 5 steps, slip 1 cm / 0.15 rad, pad loss for 3 steps, contact rules.

## 2. Progression on the original block (seeds 0–19)

| Phase | Kind | Question | Outcome |
|---|---|---|---|
| 0 | geometric + scratch dynamic | Frozen F042 method on all 20 scenes | 1 of 20 (seed 18). 15 scenes fail before any extraction planning |
| 1 | geometric | Does an angled approach add grasps? | Two-pad grasps 5 → 7 scenes (adds 6, 12). 7 scenes fail at the reset pose (arm 2.1–3.0 cm from the drawer front, below the 3 cm limit); 6 fail on counter clearance in the descent |
| 2 | geometric | Extraction from the angled grasps, same search | Adds seed 9, but its paths keep the cup only 1.0 cm from the drawer (below the 1.8 cm monitor) |
| 3 | geometric | Coupled lift-and-withdrawal | Seed 9 becomes monitor-compatible with 1–2 mm margins; the five long cups do not fit level through the 22 cm opening |
| 4 | geometric | Pitch during withdrawal | Long cups 7, 15, 16 get monitor-compatible paths, also from top-down grasps; 10 cm tall cups (6, 12) do not |
| 5 | scratch dynamic | One frozen candidate per seed | Long cups stop right after lift-off: cup 1.73–1.76 cm above the floor (the waypoint tolerance is larger than the 2 mm path margin) |
| 6 | scratch dynamic | Lift-off completion guard | Guard works on all three; seed 16 extracts; 7 and 15 stop later on the same monitor (rotation ahead of lift; cup creeping in the pinch) |
| auto | scratch dynamic | Autonomous improvement, 9 iterations, 64 scene runs | All of 7, 15, 16, 18 extract (see section 3) |
| frozen | scratch dynamic | One attempt on the seven grasp-accessible scenes | 4 of 7: 7, 15, 16, 18. The three scenes not used in development (6, 9, 12) fail before dynamics |
| transfer | **registered** | Frozen algorithm in the registered environment | 4 of 4: 18, 16, 15, 7 |

Two corrections made along the way are part of the record:
- Phase 0 reported 15 scenes with a reachable pre-grasp; with the whole approach path checked (Phase 1) it is 12.
- "Near miss" clearance values reported in F042 E0d and Phase 0 were the first sub-threshold sample along a path and say
  nothing about distance to feasibility. They were withdrawn in the Phase 1 report.

## 3. The frozen algorithm

`f043_auto_worker.py` (sha256 `c9e5ea2a…`), default settings, built on the unchanged Phase 6 guarded executor and, through
it, the F042 executor, monitors and scratch simulation. No per-scene values.

1. **Lift-off height from measured geometry.** The level cup's clearance is scanned as it is raised; the height that balances
   floor and ceiling clearance is used. For the long cups the ceiling is a cabinet panel about 4.5 cm above the resting cup,
   which caps the lift at 2.2–2.4 cm and the static margin at about 4 mm.
2. **Margin-aware plan.** Top-down grasps from the Phase 1 screen × pitch-while-withdrawing paths (yaw, lateral shift, pitch
   20–40°, lift angle 20–50°), checked by the F042 swept-path checker. Kept only with ≥ 2 mm above the arm and carried-cup
   limits, joint margin ≥ 0.20 rad and a continuous extraction IK path. Ranked by clearance margin.
3. **Path-parameterised tracking.** Commanded orientation is a function of the hand's measured progress along the segment;
   translation speed is limited by the rotation cap; in-place rotations lead by a fixed 0.05 rad.
4. **Cup-frame compensation.** The hand target is corrected by the cup's measured pose in the hand (bounded at 0.08 rad and
   12 mm), so the cup follows the planned path while it creeps in the pinch.
5. **Lift-off completion guard** (Phase 6): 5 consecutive steps with hand error ≤ 1.5 mm and measured cup clearance ≥ 1.9 cm.

Rejected during development: lifting to half the gap under the counter lip (wrong ceiling), angled grasps ranked by pinch
torque (slips and approach clearance stops, also on seed 18), and requiring plans to survive a sagged cup (no plan exists).

## 4. Registered extraction (transfer validation)

One attempt per scene, in the order 18, 16, 15, 7, with a full preflight before each (hash manifest, live scene, plan
re-derivation, scratch replay with identical trace hash, four fault-injection tests). 1,050-step executor limit.

| | Seed 18 | Seed 16 | Seed 15 | Seed 7 |
|---|---|---|---|---|
| Cup | 14.3 cm, 4 g | 20.9 cm, 16 g | 21.1 cm, 14 g | 21.1 cm, 14 g |
| Outcome | complete | complete | complete | complete |
| Steps (scratch → registered) | 697 → 696 | 900 → 901 | 832 → 829 | 831 → 830 |
| Min carried-cup clearance (limit 1.8 cm) | 3.40 cm | 2.24 cm | 2.09 cm | 2.03 cm |
| Min arm clearance (limit 1.8 cm) | 2.73 cm | 2.95 cm | 3.25 cm | 3.17 cm |
| Max cup motion in the hand (stop at 10 mm / 0.15 rad) | 1.2 mm / 0.015 rad | 1.1 mm / 0.002 rad | 4.3 mm / 0.029 rad | 5.9 mm / 0.043 rad |
| Peak tracking error (limit 10 mm) | 3.3 mm | 3.6 mm | 5.2 mm | 5.7 mm |
| Peak orientation error (limit 0.10 rad sustained) | 0.088 rad | 0.095 rad | 0.071 rad | 0.089 rad |
| Min joint margin (limit 0.05 rad) | 0.30 rad | 0.30 rad | 0.40 rad | 0.70 rad |

No fixture contacts, no stops, no holds. Scratch and registered runs differ by at most one step per phase, 0.1 mm of
clearance and 0.001 rad of cup rotation.

## 5. Fresh-scene generalisation test (seeds 20–39, scratch only)

Registered before any of these scenes was built. Frozen Phase 1 grasp screen, then the frozen algorithm once per scene.
No retuning and no candidate substitution.

| Funnel stage | Scenes | Seeds |
|---|---|---|
| Generated | 20 | 20–39 |
| Built | 20 | all |
| Top-down pre-grasp reachable (whole approach checked) | 15 | 20, 21, 23–26, 28–32, 34, 35, 37, 38 |
| Top-down two-pad grasp | 5 | 20, 31, 35, 37, 38 |
| Plan found | 3 | 31, 35, 37 |
| Pre-dynamics checks passed | 2 | 31, 37 |
| **Scratch dynamic extraction complete** | **1** | **37** |

For comparison, the original block's funnel was 20 → 20 → 12 → 5 → 5 → 4 → 4 (with the algorithm developed on three of
those scenes).

Failures among the five scenes with a top-down grasp:

| Seed | Cup | Stage | First failing constraint |
|---|---|---|---|
| 20 | 20.9 cm | no plan | paths exist with 4.9 mm cup margin but none meets the planner's 0.20 rad joint-margin requirement |
| 38 | 21.1 cm | no plan | best path leaves the arm 1.83 cm from the drawer wall, under the planner's 2 mm margin requirement |
| 35 | 20.9 cm | pre-dynamics | IK discontinuity (0.11 rad in one substep) in the descent to the grasp |
| 31 | 18.4 cm | **dynamic stop** at step 717 | both pads lost contact during the hold after the pitched lift; the cup had moved 8 mm in the hand; tracking error peaked at 10.5 mm. A real retention failure |
| 37 | 14.3 cm | complete, 718 steps | carried-cup clearance 3.30 cm, arm clearance 2.78 cm, cup motion in the hand 1.4 mm / 0.013 rad |

The other 15 scenes have no top-down grasp: 5 fail at the reset pose (arm closer than 3 cm to the drawer front), 10 fail on
clearance during the descent to the cup. Six of those 15 have an angled grasp, which the frozen algorithm does not use.

The one success is MeasuringCup005, the same short cup as seed 18. No long cup of the fresh block was extracted.

## 6. Limitations

- **Generalisation is poor.** 4 of 20 on the block it was developed on, 1 of 20 on a fresh block; no fresh long cup.
- **Extraction only.** Placement, release and native task success were not attempted in F043.
- **Fixed base and top-down grasps.** About three quarters of the scenes offer no top-down grasp from the native base
  placement; nothing in F043 addresses that.
- **Thin margins on long cups.** The drawer cavity leaves about 4 mm of clearance margin at best; registered runs achieved
  2.3–4.4 mm.
- **The pinch is marginal for heavier cups.** A 5 mm handle pinch lets 14–16 g cups rotate slowly in the hand
  (0.03–0.04 rad on seeds 15 and 7), and on fresh seed 31 the pads lost the cup.
- **Runtime use of simulator object state.** Cup-frame compensation, the lift-off guard, the carried-cup and slip monitors
  and the checkpoints read the cup's pose from the simulator. A real system would need in-hand 6-DoF cup tracking at about
  1 mm / 0.005 rad, a registered model of the drawer cavity, and tactile sensing on the pads
  (`docs/f043/frozen_v1/sensor_dependence.md`).
- **Planner gap.** The continuity filter covers the extraction path only; an approach discontinuity is found late and there
  is no fallback (seeds 9 and 35).
- **Simulation only**, scripted motion, privileged geometry for planning, drawer already open, no learned policy.
- **The latched stop** passed fault-injection tests in every preflight but was never triggered in a registered run. In
  scratch it was invoked for real once (fresh seed 31) and settled.
- **Scratch simulation fidelity** was confirmed against registered runs on four scenes only; base and torso are held fixed.
- Development and the frozen and registered evaluations on the original block used overlapping scenes; only the fresh block
  is an unbiased estimate.

## 7. Provenance

- Scripts (27, committed): `f043_p0*` … `f043_p6*`, `f043_auto*`, `f043_frozen.py`,
  `f043_transfer*`, `f043_gen*`. Each worker imports the earlier ones unchanged.
- Frozen baseline: `traces/f043_frozen_v1/registration.json` (algorithm and 17-file import chain, default settings, inputs,
  simulator revisions, package list).
- `docs/f043/`: registrations, summaries, candidate lists, the iteration log, per-scene results of the frozen, transfer and
  fresh-block evaluations, the registered-validation plan and the sensor-dependence notes (byte-identical copies).
- `docs/f043/trace_manifest.json`: sha256 of all 569 raw F043 trace files (120 MB, gitignored), script hashes, and the pinned
  registered results and telemetry.
- F042 evidence was verified unchanged at every stage.
- Regression suite at closeout: 625 passed, 3 skipped.
