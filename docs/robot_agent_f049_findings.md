# F049 — Conditional lattice-search fallback for extraction planning (complete; accepted: demonstrated held-out scratch extraction improvement)

Status: closed. Diagnosis and development on seeds 0–79, then a frozen paired evaluation against frozen F047 on the untouched
seeds 180–259. Scratch simulation only. F042–F048 are unchanged; no threshold, monitor, rollout budget or grasp-generation
rule was changed.

## Final conclusion

- **Development (seeds 0–79):** F049 34/80 completed scratch extractions against 29/80 for frozen F047 within 750 total
  steps; 38/80 against 33/80 within 1,050.
- **Held-out (seeds 180–259):** F049 **32/80** against **28/80** within 750 total steps (the official horizon); 34/80
  against 30/80 within 1,050.
- **Paired, held-out:** four gains (seeds 187, 214, 232, 242), zero regressions, 76 ties. The four gains hold at both
  horizons.
- **The fallback runs only after the primary planning pass ends before motion.** Previously successful primary-path
  executions are unchanged: on development the primary pass reproduced the existing F046/F047 results on all 80 scenes.
- **Budgets:** at most eight rollouts per scene, shared by both passes; at most one extraction execution per scene.
- **Classification:** accepted: demonstrated held-out scratch extraction improvement.

Total steps include any F047 retreat and its settle.

**Evidence kinds**

| Kind | In F049 |
|---|---|
| Scratch dynamic simulation | every count in this document |
| Registered simulation (`env.step`) | none |
| Placement / native RoboCasa task success | none |
| Physical validation | none |

## Limitations

1. **Rollout and execution share the same scratch simulator.** Four accepted candidates, four completions is internal
   consistency, not independent validation of the physics.
2. **No registered extraction, placement, native RoboCasa task success or physical safety validation.**
3. **Runtime.** Held-out fallback planning: median 82 s, maximum 642 s, about 92 minutes in total over 28 invocations;
   about 23 minutes of additional planning compute per extra completed extraction. Seven searches ran over 200 s without
   an accepted plan (185, 191, 192, 205, 210 found none or reached no rollout; 226, 252 had every rollout rejected).
4. **Thin arm-clearance margin in two gains.** Seeds 214 and 242 completed with a minimum arm clearance of 1.86 and
   1.88 cm against the 1.8 cm near-phase limit: less than 1 mm of margin. They passed the unchanged monitor.
5. **Skewed grasps can be admitted.** Two held-out gains (187: 19° skew; 232: 13°) and development seed 32 (21°) used
   grasps that the skew rule ranks last. The rollout filter, not the skew rule, admitted them; in-hand rotation stayed at
   0.010, 0.067 and 0.082 rad against the 0.15 limit.
6. **The gain is modest** (+4 of 80 held-out) and the design was shaped by the nine development scenes of the diagnosis,
   so the development gain (+5) is not an unbiased estimate.
7. **A spent rollout budget blocks the fallback.** Four held-out scenes (189, 197, 208, 219) and two development scenes
   (38, 71) used all eight rollouts in the primary pass.

## Diagnosis (development seeds only)

34 of 80 development scenes failed at extraction planning or stability under F047:

| Cause | Scenes | Count |
|---|---|---|
| Infeasible under the 1.8 cm carried-cup rule (tall cups, best static clearance 0.3–1.7 cm) | 6, 12, 23, 43, 44, 45, 49, 56, 66, 69 | 10 |
| No stable grasp exists (smallest pad-to-handle skew 4–39°) | 2, 8, 13, 17, 30, 32, 41, 42, 57, 63, 79 | 11 |
| Stable grasp with continuous approach exists; the path templates reject it | 5, 10, 11, 33, 38, 48, 70, 74, 78 | 9 |
| Stable grasps exist only with a discontinuous approach | 34, 50 | 2 |
| Stable grasp and plan exist; every rollout predicts a late in-hand slip | 71 | 1 |
| Tracking stop at the start of the descent | 40 | 1 |

The templates reject steep handle-aligned grasps because the vertical lift-off puts the arm inside its clearance, or the
reorientation violates arm clearance or joint margin. On the nine template-limited scenes the frozen pipeline with its
existing lattice search found a path for a stable grasp in six; four were predicted stable and completed (5, 48, 70, 74);
two were rejected dynamically (33, 78). A geometrically valid path is not a completed extraction.

## Method (`f049_worker.py`; imports the frozen F047 worker unchanged)

- **Primary pass:** frozen F046 with its defaults. If it selects a plan, that plan is executed and its result is final,
  whatever it is. The fallback is never reached after any motion, monitor stop, failed grasp or failed extraction.
- **Fallback pass**, only if the primary pass ended before motion with no extraction plan or with every candidate declined
  as predicted unstable, the simulation state is unchanged, and rollouts remain: frozen F046 again over the same grasp file
  and state with the frozen lattice search (`use_search`, the existing default-off option of F045) switched on. Only searched
  plans are candidates; template plans were already judged by the primary pass and are skipped without a rollout. The frozen
  rollout filter decides; an accepted plan is executed once by the frozen pipeline.
- **Rollouts:** one budget of eight for both passes; the fallback gets what the primary pass left.
- With F047: retreat if the scene is blocked at reset, F045 grasp generation from the resulting state, then the two passes.

## Development verification (seeds 0–79, one attempt per scene)

| Stage | F047 (primary pass) | F049 |
|---|---|---|
| Admitted | 79 | 79 |
| Grasp and collision-free approach | 67 | 67 |
| Extraction plan selected | 34 | 39 |
| Completed within 750 / 1,050 total steps | 29 / 33 | 34 / 38 |
| Extraction monitor stops | 1 | 1 |
| Declined as predicted unstable | 10 | 8 |
| No extraction plan | 23 | 20 |

- Gains: 5, 32, 48, 70, 74. No regression. The primary pass matched the existing results on all 80 scenes (outcome, steps,
  rollout count, clearances, in-hand motion); the 19 retreats and the seed-51 decline match F047.
- Fallback: 33 eligible, 31 invoked, searched plans in 16 scenes, 31 rollouts, 5 accepted, 5 completed, none failed in
  execution. Fallback planning 7–567 s, median 126 s.

## Frozen paired evaluation (seeds 180–259, one attempt per scene, approved registration)

Pairing is by construction: the F047 result of a scene is the primary pass of the same run.

| Stage | F047 | F049 |
|---|---|---|
| Admitted | 79 | 79 |
| Grasp and collision-free approach | 63 | 63 |
| Extraction plan selected | 31 | 35 |
| Completed within 750 total steps (official) | 28 | 32 |
| Completed within 1,050 total steps (extended) | 30 | 34 |
| Extraction monitor stops | 1 | 1 |
| Declined as predicted unstable | 19 | 15 |
| No extraction plan | 13 | 13 |
| No grasp or approach | 16 | 16 |
| Retreat declined | 1 | 1 |

20 scenes were blocked at reset: 19 recovered by the retreat, 1 declined (deficit not on link 1); no retreat contact.

| Held-out fallback funnel | Count |
|---|---|
| Eligible scenes | 32 |
| Fallback invoked | 28 (4 had spent the rollout budget) |
| Scenes with searched plans | 13 |
| Fallback rollouts | 18, across nine scenes |
| Candidates accepted and executed | 4 |
| Completed extractions | 4 |
| Fallback execution monitor stops | 0 |

| Gain | Fallback grasp | Rollouts primary + fallback | Total steps | In-hand rotation | Min cup clearance | Min arm clearance | Peak tracking error |
|---|---|---|---|---|---|---|---|
| 187 | 30° tilt, 19° skew | 5 + 1 | 657 | 0.010 rad | 2.16 cm | 2.33 cm | 19.3 mm |
| 214 | 10° tilt, aligned | 3 + 1 | 660 | 0.002 rad | 2.69 cm | 1.86 cm | 21.5 mm |
| 232 | 15° tilt, 13° skew | 1 + 1 | 601 | 0.067 rad | 2.39 cm | 2.04 cm | 14.3 mm |
| 242 | top-down | 3 + 1 | 602 | 0.012 rad | 2.56 cm | 1.88 cm | 13.8 mm |

In all four the primary pass had declined every template candidate as predicted unstable. None had a robot–fixture contact
step or a monitor stop. No scene used more than eight rollouts or executed more than once; the state between passes was
unchanged in all 79 planned scenes. The one monitor stop (seed 244, pad contact lost in a primary-path execution) is the
same in both arms and was not followed by a fallback. Across all 34 completions: zero contact steps, carried-cup clearance
at least 2.05 cm, tracking error at most 27 mm (limit 30 mm).

Cost: 40 minutes wall time at 20 scenes in parallel, 6.3 compute-hours.

## Evidence and integrity

- Freeze verified before and after the held-out run; the approved registration differs from the preserved unapproved copy
  only in the approval fields; 80 of 80 results, no error.
- `docs/f049/`: `freeze_v1.json` (candidate and 35 frozen F042–F048 hashes, written before the evaluation),
  `registrations/` (development, harness dry run, unapproved and approved evaluation), `dev_summary.json`,
  `eval_v1_summary.json`, `eval_v1_manifest.json`, `eval_v1_gains.json`, `provenance.json`, `trace_manifest.json` (pins
  all 495 raw files, including grasp files and execution traces; raw traces are gitignored).
- The held-out result files do not embed the worker hash (the evaluation client does not write it). The worker used is
  established by the freeze verification run immediately before and after the evaluation and by the registration hashes.
- Simulator: RoboCasa `3443cdf3`, robosuite `5ce6643f` (1.5.2), MuJoCo 3.3.1; package list identical to F047.

## Next

- **Investigation priority:** grasp generation and extraction-aware grasp selection. On development, 11 planning failures
  have no stable grasp at all, and the held-out block still has 15 scenes declined as predicted unstable and 16 with no
  grasp or approach.
- **Optimisation opportunity:** fallback planning latency; most of the added compute goes to searches that produce no
  accepted plan.
