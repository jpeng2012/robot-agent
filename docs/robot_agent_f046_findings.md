# F046 — Contact-aware manipulation (complete; evaluated, no demonstrated held-out success improvement)

Status: closed. Development on seeds 0–79, then a frozen paired evaluation against frozen F045 on the untouched seeds
80–99. Scratch simulation only; no production change; no threshold, monitor, physics, robot or task change.

## Final conclusion

- **Development (seeds 0–79):** F046 26/80 extraction successes against 24/80 for frozen F045.
- **Held-out (seeds 80–99):** both 2/20, with identical successful trajectories on seeds 90 and 99.
- **Held-out monitor stops:** F045 2, F046 0. F046 declined both failed candidates during planning (seeds 83, 86).
- **No demonstrated held-out extraction-success improvement.**
- **The mechanism F046 was built for was not tested out of sample.** The late pitched-carry slip of zero-skew grasps did not
  occur on the held-out scenes, so its mitigation remains unvalidated there. The development recoveries (seeds 61, 64) are
  the only evidence for it, on scenes that were used to design the method.
- **Rollout and execution share the same scratch simulator.** Agreement between prediction and execution is not independent
  validation of the physics and says nothing about a real gripper or the registered environment.
- **Fewer execution monitor stops is an observed benefit in this simulator, not a demonstrated improvement in physical
  safety.** Every stop avoided was a safe monitored stop to begin with.
- **These are scratch extraction results, not native RoboCasa task successes.** No placement was attempted and the native
  predicate was not evaluated; there was no registered episode.
- **Classification:** evaluated; no demonstrated held-out success improvement.
- **Next priority:** upstream feasibility. On the held-out block 16 of 20 scenes failed before contact stability mattered
  (8 blocked at reset, 2 with no grasp or approach, 6 with no collision-free extraction plan); on development 47 of 80.

**Evidence kinds**

| Kind | In F046 |
|---|---|
| Geometric feasibility | accessibility, grasp, approach, extraction plan |
| Scratch dynamic simulation | contact state, in-hand motion, rollouts, extraction — all success counts in this document |
| Registered simulation (`env.step`) | none |
| Native RoboCasa task success | none claimed |

The sections below are chronological: development report, then the paired evaluation, then closeout.

## Result on the 80 development scenes (one attempt per scene, same grasp files for both algorithms)

| | Frozen F045 | F046 (frozen `final`) |
|---|---|---|
| Accessible at reset | 60 | 60 |
| Grasp with continuous collision-free approach | 51 | 51 |
| Extraction plan selected | 33 | 27 |
| Dynamic grasp established | 30 | 26 |
| Dynamic extraction complete (all within 750 steps) | 24 | 26 |
| Monitor stops | 9 | 1 |
| Declined before motion (every candidate predicted to slip) | – | 6 |

- Unconditional success 26/80 against 24/80; conditional on a grasp with approach 26/51 against 24/51.
- Recovered: 61, 64 (late-slip stops under F045). Regressed: none; the other 24 completions are the same scenes.
- Declined: 38, 50, 57, 70, 71, 74 — all monitor stops under F045, so nothing is lost and nothing is gained there.
- The remaining stop is seed 40 (tracking error at the start of the descent, as in F044).
- By block: seeds 0–39 13 → 13; 40–59 5 → 5; 60–79 6 → 8. Seeds 0–79 were all seen before and used here for development.

## What was learned about pinch stability

1. **Scope of objects.** In this drawer task only the measuring cup can be grasped under the unchanged fingertip-to-floor
   rule (F042 screened the eight native groups). The work therefore covers 10 cup models and two conditions (pitched
   extraction; a close-lift-hold micro-rollout), not a second object category.
2. **The late rotation is a roll about the handle's long axis** (cup origin shifts about 3 mm sideways in the hand). It is
   not explained by sideways tilt of the gripper (correlation 0.05 over 40 carried runs) nor by gravity torque about that
   axis (about 0.1 mNm on the worst case).
3. **Simulator contact facts.** Each pad is a 16 mm square box; contacts have no torsional friction; the finger actuator is
   a position servo (1,000 N/m, limited to 20 N), so the squeeze is proportional to handle width (about 10 N on an 18–20 mm
   handle, 15 N on a 30 mm one).
4. **Contact state from a 5-second micro-rollout** (scratch dynamics started at the planned pre-grasp posture: close, lift,
   hold). On late-slip grasps the contact points lie on one line along the handle (0.3–0.5 mm spread across it); stable ones
   have 2 mm or more. The level-hold drift rate separates flagrant slips (≥ 0.5 mrad/step, mostly skewed grasps) from stable
   grasps (≤ 0.036), but not the late pitched-carry slips: on one cup model, with the same spread and squeeze, final
   rotation ranged from 0.012 to 0.15 rad. A static contact measure at lift-off is not enough.
5. **A deeper pinch is worse on that cup.** For MeasuringCup010 the 15 mm pinch rotates to the slip limit while a 5 mm
   pinch on the same handle stays at 0.013 rad. F045's "deeper pinch first" tie-break was wrong for it.
6. **Rotation accumulates with time under load.** Doubling the carried-speed cap halved seed 68's rotation (0.128 → 0.060
   rad) and cut the median run from 622 to 501 steps.

## Algorithm (`f046_worker.py`, imports frozen F045 unchanged; no threshold or monitor changed)

- F045 generates grasps, extraction plans and its ranking as before.
- **Predictive carried rollout.** Before a candidate (grasp + plan) is accepted, the scratch dynamics is started at the
  planned pre-grasp posture and runs descend, close, lift-off and the whole extraction with every monitor active (about
  14 s). It returns quantities a runtime could observe: in-hand rotation and translation, pad contact, clearances, and any
  monitor stop.
- **Selection.** The first candidate in F045's order whose rollout completes with in-hand rotation and translation within
  80% of the slip limits and no pad loss is executed. At most 8 rollouts per scene. If none qualifies the scene is declined
  and no motion is commanded.
- Reusable parts: the pinch contact model (`patch`, `utilisation`), the dynamic contact-state reader (`contact_state`), the
  grasp micro-rollout (`probe46`) and the rollout predictor (`rollout`) take a grasp and a path; nothing in them is
  specific to the cup.
- The static friction-utilisation model is implemented but not used for selection: it could not explain the observed roll.

**Prediction quality on the 26 completed runs:** completion predicted correctly on all 26; in-hand rotation error median
0.001 rad, 25 of 26 within 0.012 rad, worst 0.057 rad (seed 68: predicted 0.070, measured 0.128). 57 rollouts in total, 27
accepted. The rollout starts at the pre-grasp, so it cannot predict approach faults (seed 40).

## Iteration log (all under `traces/f046/`; failures and void runs kept)

| Tag | What | Outcome |
|---|---|---|
| `b45_grasps`, `b45_auto` | frozen F045 on seeds 40–59 (never run there) | 5/20; completes the 80-scene baseline (24/80) |
| trace analysis | rotation axis, sideways-tilt hypothesis | roll about the handle axis; hypothesis rejected (r = 0.05) |
| `c0_smoke` | static contact patch + friction utilisation | 1–2 points per pad; cannot explain the roll |
| `m0_smoke`, `m1_*` | grasp micro-rollout on about 50 executed grasps | separates flagrant slips, not late slips |
| `r0_smoke` | rollout selection, 4 scenes | 61, 64 recovered; seed 68 under-predicted |
| `r1` | rollout selection, 80 scenes | 26/80, 1 stop, 6 declined |
| `r2_fast` | faster carry | **void**: the setting was not applied |
| `r3_fast` | faster carry, 9 scenes | controls faster, seed 68 rotation halved, no declined scene recovered |
| `r4_fast` | faster carry, 80 scenes | 26/80: gains seed 40, loses seed 0 to an unpredicted pad loss — not adopted |
| `final` | final file, defaults, 80 scenes | identical to `r1` on every scene |

## Failure analysis of the frozen algorithm (54 scenes without an extraction)

- Blocked at reset 20; no grasp or approach 9; no extraction plan 18 — all upstream of contact stability and unchanged.
- Declined as predicted unstable 6: 38 and 74 (only skewed grasps have plans), 50 and 70 (few candidates), 57 (pad loss or
  slip on every candidate), 71 (eight zero-skew candidates all roll to the limit; 5 g cup).
- Monitor stop 1: seed 40, approach fault outside the predictor's scope.

## Safety and cost

- No robot–fixture contact and no clearance below a limit in any full run. On the 26 completions: arm clearance 1.96–3.97
  cm, carried-cup clearance 2.00–3.93 cm (limit 1.8), joint margin 0.14–0.75 rad, peak tracking error 10.5–26.3 mm (free
  limit 30), in-hand rotation 0.002–0.128 rad (limit 0.15).
- Planning: median 368 s, maximum 553 s per scene with rollouts (F045: up to about 400 s). Each rollout takes 11–30 s.
- Execution: 510–750 steps, median 622.

## Limitations and risks

- **The planner uses the evaluation simulator as its dynamics model.** Success in scratch evaluation is therefore partly
  self-confirming; outside this simulator the result depends on model fidelity, which scratch runs cannot measure. The
  rollout is exact physics here, yet it still missed by 0.057 rad once and missed a pad loss under the faster carry.
- The gain in completions is small (+2 of 80); the main effect is avoiding slip stops (9 → 1), not solving more scenes.
- No mechanism-level model: the roll is predicted by simulation, not explained. The static wrench model failed.
- One object category, 10 cup models; development scenes were all previously seen.
- The six declined scenes have no stable candidate with the current grasp set and path family; no alternative grasp
  strategy was found for them.
- Runtime uses simulator cup pose, geometry and contact dynamics; scratch simulation only.

## Frozen evaluation proposal (needs approval; nothing has been run)

- Freeze: `docs/f046/freeze_v1.json` (code, 24-file import chain, defaults, simulator revisions, package list, 526 raw
  result hashes). Regression suite at freeze: 625 passed, 3 skipped.
- `f046_eval.py` with `traces/f046_eval_v1/registration.json` (copy in `docs/f046/`): seeds 80–99, frozen F045 and frozen
  F046 from the same grasp files, one attempt each, 1,050-step horizon with 750-step completions reported separately; full
  funnel, monitor stops, in-hand motion, clearances, costs, declined scenes, and rollout prediction error. Unapproved; the
  client refuses to run. A dry run on development scene 18 (`traces/f046_evaldry/`) reproduced both algorithms exactly.

## Paired frozen evaluation v1 (seeds 80–99, scratch dynamic simulation, one attempt per algorithm per scene)

Approved by the user after verification (freeze, 24-file import chain, defaults, package list, simulator revisions, all
historical evidence, frozen worker hash equal to the 80 development results, rollout cap, independent execution, identical
grasp inputs, regression 625 passed / 3 skipped, client check on development seeds 18 and 64). Run once; no tuning, retry
or substitution. Evidence: `docs/f046/eval_v1_manifest.json` (90 files), `eval_v1_summary.json`,
`eval_v1_registration.json`, `eval_v1_stops_and_declines.json`.

**Planning and execution share the same scratch dynamics model.** Agreement between a rollout and the execution that
follows it is two runs of one simulator from slightly different starting conditions. It is not an independent validation of
the physics and says nothing about a real gripper or the registered environment.
These are extraction results, NOT native RoboCasa task success: no placement, the native predicate was not evaluated.

| Stage | Frozen F045 | Frozen F046 |
|---|---|---|
| Accessible at reset | 12 | 12 |
| Grasp found | 11 | 11 |
| Grasp with continuous collision-free approach | 10 | 10 |
| Extraction plan selected | 4 | 2 |
| Dynamic grasp established | 3 | 2 |
| Extraction complete, 1,050 and 750 steps | 2 (90, 99) | 2 (90, 99) |
| Declined in planning (predicted unstable) | – | 2 (83, 86) |
| Execution monitor stops | 2 (83, 86) | 0 |

- Unconditional success: 2/20 for both. Recovered: none. Regressed: none.
- Conditional on F046 accepting a candidate: 2/2. Conditional on F045 selecting a plan: 2/4.
- Identical for both: blocked at reset 8 (84, 85, 88, 89, 91, 93, 95, 97); no grasp or approach 2 (82, 96); no extraction
  plan 6 (80, 81, 87, 92, 94, 98). This block was dominated by upstream failures.
- Completed runs: 558 steps (seed 90) and 678 steps (seed 99), the same grasp, plan and trajectory for both algorithms.

**Declines versus stops.**
- Seed 83: F045 executed a skewed grasp (6.9°) and was stopped by the slip monitor during the withdraw (0.152 rad,
  5.5 mm). F046's rollout of that same candidate predicted exactly that (0.152 rad, 5.5 mm, withdraw); all 4 rollouts
  predicted slip; declined. No low-skew grasp exists on that scene.
- Seed 86: F045 was stopped in the descent (tracking error > 1 cm for 5 steps), before any grasp. F046's 3 rollouts
  (skew 13.6–24.2°) predicted slip at lift-off or a failed grasp check; declined. The rollout starts at the pre-grasp, so
  it did not predict the descent stop itself.

**Rollout predictions, where observable.**
- Accepted and executed: 2. False positives (accepted, then failed): 0.
- Rejected candidates: 7 on 2 scenes. One was also executed by F045 (seed 83, first candidate): the predicted slip
  occurred — a confirmed true negative. The other 6 were never executed, so false negatives cannot be observed.
- Predicted versus observed on the two executions:

| Seed | In-hand rotation (pred / obs) | In-hand translation | Carried-cup clearance | Arm clearance |
|---|---|---|---|---|
| 90 | 0.023 / 0.023 rad | 3.5 / 3.5 mm | 2.14 / 2.14 cm | 2.75 / 2.74 cm |
| 99 | 0.061 / 0.046 rad | 4.4 / 4.1 mm | 2.62 / 2.62 cm | 3.07 / 3.10 cm |

  Seed 99 was over-predicted by 0.015 rad (development had one under-prediction of 0.057 rad).

**Slip stage and contact pattern.** Every predicted or observed slip on this block is a skewed grasp (6.9–24.2°) slipping
at lift-off, the lift-off settle or the withdraw — the F045 skew mechanism. The late pitched-carry roll of zero-skew grasps
that motivated F046 did not occur on these 20 scenes, so this evaluation does not test F046's handling of it.

**Safety.** No robot–fixture contact and no clearance sample below a limit in any of the 6 recorded execution traces. F045:
two soft stops with settled holds (seeds 83, 86). F046: no execution stop. Completed runs: arm clearance 2.74 / 3.10 cm,
carried-cup clearance 2.14 / 2.62 cm, joint margin 0.22 / 0.51 rad, peak tracking error 8.8 / 18.0 mm, in-hand rotation
0.023 / 0.046 rad.

**Cost.** 40 attempts; 800 s wall at 10 parallel workers; summed worker time: shared grasp generation 1,141 s, F045 1,011
s, F046 1,065 s. 9 rollouts in total (4–11 s each); F046 planning 0–253 s per scene.

**What this evaluation shows.** No difference in extraction success (2/20 each). F046 converted F045's two execution stops
into planning declines. With 2 accepted candidates and no late-slip case, the held-out block neither confirms nor refutes
the development gain (26/80 against 24/80).

## Closeout

- Evidence index: `docs/f046/trace_manifest.json` (freeze, evaluation manifest, approved registration, summary, split and
  baseline, execution stops and declined-scene rollouts, package list).
- Integrity at closeout: F046 freeze 526/526 and evaluation 90/90 files; F045 539/539 and 113/113; F044 448/448 and 93/93;
  F043 569/569; F042 647/647 match their recorded hashes; frozen code and the 24-file import chain match. Regression: 625
  passed, 3 skipped.
- Not adopted, kept in the record: the faster carry (same 26/80, one unpredicted pad loss) and the static
  friction-utilisation model (could not explain the roll).
