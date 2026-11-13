# F047 — Base-retreat recovery for reset-blocked scenes (complete; accepted: demonstrated held-out scratch extraction improvement)

Status: closed. Diagnosis and development on seeds 0–79, a registered-environment retreat-only bring-up on four development
scenes, then a frozen paired evaluation against frozen F046 on the untouched seeds 100–179. F042–F046 are unchanged; no
existing threshold or monitor was changed.

## Final conclusion

- **Development (seeds 0–79):** F047 33/80 scratch extractions against 26/80 for frozen F046 within 1,050 total steps
  (29/80 against 26/80 within 750).
- **Held-out (seeds 100–179):** F047 22/80 against 16/80 within 1,050 total steps.
- **Official 750-step horizon, held-out:** F047 19/80 against 16/80.
- **Paired, held-out:** six gains at 1,050 steps and three at 750; zero observed regressions; 74 ties.
- **Retreat outcomes, held-out:** 22 scenes blocked at reset; 19 recovered, three declined at preflight with zero steps, no
  monitor stop.
- **No robot–fixture contact and no monitor stop** (retreat or extraction) was observed in the held-out evaluation.
- **No placement and no native RoboCasa task success was measured.** These are scratch extraction results.
- **Classification:** accepted: demonstrated held-out scratch extraction improvement.

Total steps always include the retreat and its 20-step settle. Admission recovery is not task success: of the 19 held-out
scenes the retreat admitted, 6 completed extraction and 13 went no further (1 declined as predicted unstable, 6 without an
extraction plan, 6 without a grasp or approach).

**Evidence kinds**

| Kind | In F047 |
|---|---|
| Kinematic diagnosis | reset clearances, retreat directions, what-if grasp and plan screening (development) |
| Scratch dynamic simulation | every success count in this document; retreat, perturbation and stop runs |
| Registered simulation (`env.step`), retreat only | seeds 36, 54, 22, 51 and one forced stop on seed 54 |
| Registered extraction after a retreat | none |
| Native RoboCasa task success | none claimed |
| Physical validation | none |

## Limitations

1. **All performance results are scratch extraction results.** No registered episode contained a grasp, an extraction or a
   placement.
2. **Retreat, planning rollouts and execution share one simulator model.** Their agreement, and the agreement between the
   scratch and registered retreats, is simulator consistency, not independent physical validation.
3. **The low-speed base behaviour depends on simulated friction regularisation.** The base joints carry 250 N of dry
   friction. Below saturation the solver turns it into a viscous-like response (0.0204 m/s per unit command on the forward
   joint, 0.0375 on the side joint); the retreat moves at 4 mm/s entirely inside that regime. An ideal dry-friction joint
   would not move at these commands.
4. **Registered retreat-only bring-up passed; registered extraction following a retreat is untested.** In the bring-up the
   manipulation references were set as the frozen `begin` sets them and ten zero-delta steps ran through the unchanged
   frozen monitored step. `begin` itself, with a real plan after a registered retreat, has not been run.
5. **The recovery safety clause is simulator-specific and provisional.** It is not a validated safety policy for a physical
   robot, and nothing here supports a claim about a real base.
6. **Scope is a link 1 clearance deficit only.** Held-out seeds 153 and 164 were blocked by a different moving arm part
   (link 1 at 3.7–3.8 cm, another part below 3 cm); the skill declined them. This case did not occur among the 20 blocked
   development scenes.
7. **Horizon cost.** The retreat takes 83–173 steps. Three of the six held-out gains (and four of the seven development
   gains) finish after step 750.
8. **Torso** is held fixed in scratch; it moved less than 0.00002 mm in the registered runs.
9. **Friction margin.** The controller is insensitive to ±10% base friction or command gain; below roughly 80% of the nominal
   friction it relies on the speed monitor (stress run at 60%: 14 of 19 stopped by the speed limit, no contact).

## Travel bound: nominal 3 cm, effective 2.8 cm

Two parameters bound the travel, and they are different things:

| Parameter | Value | Role |
|---|---|---|
| `max_travel_m` | 0.030 m | monitor: observed travel above this stops the retreat |
| `max_target_m` | 0.028 m | preflight: the planned target may not exceed this; otherwise the scene is declined |

The 2 mm between them is the allowance for overshoot before the travel monitor would stop a retreat that was planned at the
cap. So the skill never plans more than 2.8 cm, and "at most 3 cm" in the review notes describes the monitor, not the
planner. Observed: planned targets 0.9–2.7 cm on development and 1.0–2.1 cm held-out; observed travel always ended
0.44–0.46 mm short of the target with no overshoot. Held-out seed 148 was declined because 3.6 cm of predicted arm
clearance was not reachable within 2.8 cm. The implementation is unchanged; a future revision of the clause should state
both numbers.

## Diagnosis (development seeds only)

- 20 of 80 development scenes are blocked at reset by the 3 cm free-space arm rule: link 1 sits 1.75–2.99 cm from the open
  drawer front. None is in contact. Arm motion cannot change link 1's clearance, so only the base can.
- The fixed arm base link, which the arm rule ignores, was within 3 mm of the drawer in six scenes (0.02 mm in seed 51).
- Every blocked scene has a straight base translation of at most 2.7 cm along which no robot part approaches a fixture.
- Kinematic screening predicted 7 scenes with a plausible extraction after the shift; the same 7 completed.

## The skill

`f047_worker.py` (imports F046 unchanged). One attempt, no retry, never continues into extraction by itself.

- **Preflight (kinematic).** No robot contact; link 1 below 3 cm; every fixed robot part at least 0.5 mm from any fixture;
  a direction chosen from 24 by the shortest shift along which no part's clearance decreases; target = first distance with
  predicted arm clearance of 3.6 cm, at most 2.8 cm.
- **Motion.** Base commands only, from bounded velocity feedback on the measured velocity: 4 mm/s cruise, 0.008 m/s² commanded
  ramp, command capped at 0.22 so both base axes stay below friction saturation. No friction offset, no sign switching, yaw
  never commanded. The arm holds its goal in the base frame; the gripper command is unchanged.
- **Monitors, every step (contacts every physics substep).** Any robot contact; link 1 clearance more than 1 mm below its
  best; any other part more than 0.5 mm (or half its reset value) below its reset clearance; lateral 2 mm; yaw 0.5°;
  arm-joint deviation 0.02 rad; overspeed 2 mm/s over the reference for two steps; speed 8 mm/s; travel 3 cm; stall; 220
  steps.
- **Stop.** Zero base command and hold. Protective stops are exempt from the 0.04 m/s² limit and bounded separately by
  measurement (below).
- **Completion.** Settled with measured arm clearance of at least 3.5 cm. Extraction then starts from the observed settled
  state, and the existing 2 mm base-drift monitor takes its reference there.

**First version, superseded.** A sign-based 0.25 friction offset recovered 20/20 development scenes but jolted the base at
breakaway (0.18 m/s² against the 0.04 limit), dithered up to 0.45 mm at arrival, and failed under ±10% friction mismatch
(4 and 0 of 20). Plant identification showed the base is a smooth two-regime map, not stick-slip; the revision stays in the
lower regime. Source kept in `docs/f047/superseded/`.

## Development results (scratch, seeds 0–79, revision 2)

| Measure | Result on the 20 blocked scenes |
|---|---|
| Recovered / declined / stopped | 19 / 1 (seed 51, fixed-part floor) / 0 |
| Contacts | 0 |
| Final arm clearance | 3.56–3.64 cm |
| Peak acceleration, control step / physics substep | 0.0075 / 0.037 m/s² |
| Peak lateral / yaw / arm-joint deviation | 0.01 mm / 0.01 mrad / 1.3 mrad |
| Largest clearance loss below a reset value | 0.009 mm |
| Duration including settle | 83–173 steps |

| Perturbation (20 scenes each, one attempt) | Recovered | Stops | Contacts | Max residual travel |
|---|---|---|---|---|
| Drive direction ±5°, ±10° | 19 each | 0 | 0 | – |
| Base friction ×0.9, ×1.1 | 19 each | 0 | 0 | – |
| Command gain ×0.9, ×1.1 | 19 each | 0 | 0 | – |
| Forced stop at cruise | 0 (by design) | 19 | 0 | 0.04 mm |
| Stress: base friction ×0.6 | 5 | 14 (speed) | 0 | 0.10 mm |

- The 60 accessible scenes: "not needed", zero steps, state unchanged.
- Downstream with F046 unchanged: 7 completed extractions (seeds 4, 22, 27, 36, 54, 58, 65), all within 1,050 total steps;
  three within 750 (36, 54, 65). Development total 33/80 against 26/80 at 1,050; 29/80 against 26/80 at 750.
- Bring-up of the command law used development seeds 22, 51, 54, 3 and 11 before the second registration.

## Registered-environment bring-up (retreat only, development seeds)

Interface, verified without any environment step: base action elements 7–9 map onto the forward, side and yaw actuators
(yaw scaled by 1.5 and never used); the last element switches the arm to hold its goal in the base frame (torque unchanged
after a kinematic base shift); gripper −1 gives the scratch model's open command; torso zero action holds position.

| | Seed 36 | Seed 54 | Seed 22 | Seed 51 |
|---|---|---|---|---|
| Outcome | recovered | recovered | recovered | declined, 0 steps |
| Observed travel (mm) | 10.54 | 26.54 | 20.54 | – |
| Contact substeps / sampled | 0 / 2,325 | 0 / 4,325 | 0 / 3,575 | – |
| Final arm clearance (cm) | 3.60 | 3.63 | 3.58 | – |
| Peak substep acceleration (m/s²) | 0.0391 | 0.0388 | 0.0390 | – |

- Against scratch: same outcome, direction and step count; position within 0.012 mm at every step; final clearance within
  0.003 mm. Registered substep acceleration is about 5% above scratch and 2% under the limit.
- Handover: ten zero-delta arm-mode steps through the unchanged frozen monitored step, no stop; base drift 0.000 mm from
  the settled reference while the base sat 10.5–26.5 mm from its reset pose.
- Forced stop on seed 54 at cruise: peak deceleration 0.376 m/s² at substep resolution (scratch 0.376), residual travel
  0.045 mm (scratch 0.036 for this scene), no contact, every clearance above its reset value, at rest within two steps, no
  reacceleration, no handover or retry.

## Frozen paired evaluation (seeds 100–179, scratch, one attempt per algorithm per scene)

| Stage | F046 | F047 |
|---|---|---|
| Accessible or admitted | 58 | 77 |
| Grasp and collision-free approach | 47 | 60 |
| Extraction plan selected | 16 | 22 |
| Completed scratch extraction, within 1,050 total steps | 16 | 22 |
| Completed scratch extraction, within 750 total steps | 16 | 19 |
| Planning declines (predicted unstable) | 8 | 9 |
| No extraction plan | 23 | 29 |
| No grasp or approach | 11 | 17 |
| Extraction monitor stops | 0 | 0 |
| Retreat declines / stops | – | 3 / 0 |

On the 58 accessible scenes the retreat was a zero-step no-op with unchanged state and the F046 result is the F047 result.

| Gain (F046: blocked at reset) | Retreat steps | Extraction steps | Total | Within 750 |
|---|---|---|---|---|
| 115 | 93 | 520 | 613 | yes |
| 117 | 93 | 512 | 605 | yes |
| 178 | 113 | 625 | 738 | yes |
| 171 | 93 | 662 | 755 | no |
| 167 | 143 | 670 | 813 | no |
| 122 | 93 | 734 | 827 | no |

In all six, base drift during extraction stayed at 0.000 mm from the settled reference and there was no robot–fixture
contact step. Seed-level records: `docs/f047/eval_v1_gains.json`.

| Retreat diagnostics, 22 blocked scenes | Result |
|---|---|
| Recovered / declined / stopped | 19 / 3 / 0 |
| Contacts | 0 |
| Final arm clearance | 3.56–3.64 cm |
| Smallest fixed-link gap at any time | 0.76 mm (seed 110, its reset value) |
| Largest clearance loss below a reset value | 0.012 mm |
| Peak speed / substep acceleration | 4.03 mm/s / 0.0374 m/s² |
| Protective stops | none occurred |

Declines: seed 148 (target clearance not reachable within the 2.8 cm planning cap); seeds 153 and 164 (deficit not on
link 1). No scene was declined by the 0.5 mm fixed-part floor.

Cost: 31 minutes wall time at 20 scenes in parallel, 8.0 compute-hours; retreat compute 5.5–11.6 s per blocked scene.

## Provisional additive clause (simulator-specific; not approved as a permanent contract)

Absolute requirements: attempted only with no robot contact, link 1 below 3 cm and every fixed robot part at least 0.5 mm
from any fixture; no robot contact at any physics substep; no part more than 0.5 mm (or half its reset clearance) below its
reset clearance; observed travel at most 3 cm (planned at most 2.8 cm); speed at most 8 mm/s; at most 220 steps;
manipulation starts only after settling with measured arm clearance of at least 3.5 cm, from which point the existing 2 mm
base-drift monitor and all existing limits apply unchanged.
Trajectory tolerances: lateral 2 mm; yaw 0.5°; arm-joint deviation 0.02 rad; overspeed 2 mm/s for two steps or 20 steps
without progress; link 1 clearance more than 1 mm below its best.
Normal motion is limited to 0.04 m/s² measured at physics-substep resolution; a protective stop is exempt and bounded by
measurement (0.39 m/s² and 0.04 mm from cruise; 1.21 m/s² and 0.10 mm in the low-friction stress case; 0.376 m/s² and
0.045 mm in the registered test).

## Evidence and integrity

- Freeze verified before and after the held-out run; only the three approval fields of the registration changed.
- `docs/f047/`: `freeze_v1.json` (candidate and F042–F046 hashes, written before the evaluation), `registrations/` (two
  development registrations, bring-up, stop test, approved evaluation, harness dry run), `dev_summary.json`, `bringup/`,
  `eval_v1_summary.json`, `eval_v1_manifest.json`, `eval_v1_gains.json`, `provenance.json`, `pip_freeze.txt`,
  `superseded/`, `trace_manifest.json` (pins all 1,902 raw files; raw traces are gitignored).
- Simulator: RoboCasa `3443cdf3`, robosuite `5ce6643f` (1.5.2), MuJoCo 3.3.1; package list identical to F046.

## Remaining engineering risks

- A registered extraction after a retreat (the real `begin` handover, the mode switch under a moving plan) is unverified.
- The retreat relies on a simulator friction artefact; a different base model would need a new controller and new evidence.
- Registered acceleration margin is thin (about 2% under the limit).
- Blocked scenes with a non-link-1 deficit, and scenes needing more than 2.8 cm, remain excluded.
- The 750-step horizon absorbs only half of the gains.
