# Robot Agent V2 — F067: multi-seed validation of expert-only against correction fine-tuning

Status: **complete. Gates A–E pass for both methods. The classification is "comparable" (class B), so the
frozen rule selects expert-only fine-tuning, checkpoint B2 (seed 2000, step 2,500). Adoption is recommended;
replacing F038 is the reviewer's decision.**

Protocol `docs/v2_f067/protocol.json` (sha256 `349774ea…d633`) was frozen before any F067 training run or
evaluation episode, and the hash was unchanged at the end. Unchanged throughout: controller baseline F063,
evaluator `v2-sym`, policy baseline F038 (`joint_s1000`, step 32,000, `9f8da81d`), and F066's data, splits,
normalization, chunk masking, architecture, optimizer, schedule, steps, checkpoint rule and evaluation code.
There was no new collection, no tuning and no new mechanism.

## Result in brief

- **Expert-only fine-tuning reproduces.** Across three training seeds, held-out completion is 93.5%, 94.4%
  and 95.7%, against 73.1% for the frozen policy. The seed mean is +21.4 points (scene-clustered 95%
  interval 17.7 to 25.2). Every seed alone is at least +20.4 with an interval above +16.
- **Correction fine-tuning reproduces too.** The three seeds reach 95.8%, 97.5% and 94.9%, a seed mean of
  +23.0 points (19.2 to 26.9).
- **The difference between the methods does not reproduce as an advantage.**
  - Corrections minus expert-only is +1.6 points on the seed means. The scene-only interval is 0.4 to 2.8,
    but it widens to −0.5 to 3.8 once training seeds are resampled as well.
  - Seed by seed the difference is +2.3, +3.1 and −0.8; the third correction seed is below the third
    expert-only seed.
  - Outside the mustard bottles the difference is +0.6 (−0.5 to 1.7).
  - Under the frozen rule this is "comparable" (class B), not a reproducible correction advantage (class A).
- **Ordinary expert data explains almost all of the gain.** Expert-only fine-tuning gives 93% of the
  improvement that corrections give (+21.4 of +23.0 points). On never-collected geometries the share is also
  92% (+28.1 of +30.4).
- **Both methods are safe and keep earlier skills within the frozen bounds.**
  - Low objects stay at 100%, all six retention sets are unchanged within the bound, and monitor stops fall
    from 12.7% to 1.7–3.3% of episodes.
  - One safety regression repeats in every seed of both methods: robot–kitchen contact during placement and
    joint-margin stops. They occur in 7 to 9 of 766 episodes per run (0.9–1.2%), against none for F038. The
    same few scenes produce them, and the monitor stops every one. This is a regression of fine-tuning in
    general, not of corrections, and it stays under the frozen 2.0% limit. It is disclosed below, not
    dismissed.
- **End-to-end through the unchanged F063 controller, every fine-tuned run beats F038 at both noise levels:**
  99–105 of 122 at clean (F038 97) and 87–94 at nominal (F038 83). No run moves a wrong object.

## Phase 1 — audit of F066

| Item | Finding |
|---|---|
| F066 training seed | 1000, recorded in F066's protocol and in each run's `f066_init.json`. F066's runs are kept unchanged as seed 1 (B1, C1) and are not retrained |
| Bit reproducibility | A fixed seed fixes the data order and initial noise, but GPU kernels are not deterministic, so a rerun with seed 1000 would not reproduce F066's weights bit for bit. F067 does not rerun seed 1000 |
| Data | `traces/v2/f066/lerobot/train`, tree sha256 `ec5f32f5…8ac7`, the same before and after F067. Episode lists and frame counts are F066's: B 29,517 replay + 9,770 new frames, C 29,517 + 9,988. The 2.2% frame mismatch stays as a disclosed F066 deviation and was not rebalanced |
| Start checkpoint | F038 step 32,000 for every run. All 506 tensors are bit-identical to the source at step 0 in every new run |
| Optimizer and schedule | F066's: new AdamW state from the F038 weights, learning rate 5e-5, 200 warm-up steps, batch 16, 5,000 steps, checkpoints every 1,250; replay is every third episode of F035's merged set, the same for both methods; padded chunk steps masked. The seed sets sample order, flow-matching noise and time draws, and dropout |
| Checkpoint rule | F066's per run: steps 1,250, 2,500, 3,750 and 5,000. Choose the highest completion on the 92 development scenes, ties to the later step |
| Evaluation | F066's held-out 383 scenes × 2 trials (F046 single-object harness), six retention sets, 122 end-to-end tasks × 2 levels (F063 controller, `v2-sym`) |

## Runs and order

| Run | Method | Seed | Directory | Trained |
|---|---|---|---|---|
| B1 | expert-only (expert-reached states) | 1000 | `traces/v2/train/f066_expert_s1000` | F066, reused |
| C1 | corrections (policy-reached states) | 1000 | `traces/v2/train/f066_dagger_s1000` | F066, reused |
| B2 | expert-only | 2000 | `traces/v2/train/f067_expert_s2000` | 07:45–08:35 |
| C2 | corrections | 2000 | `traces/v2/train/f067_dagger_s2000` | 08:35–09:26 |
| B3 | expert-only | 3000 | `traces/v2/train/f067_expert_s3000` | 09:26–10:18 |
| C3 | corrections | 3000 | `traces/v2/train/f067_dagger_s3000` | 10:18–11:12 |

Runs were trained one at a time, alternating methods; one training uses about 7.3 GB of the 16 GB GPU. The
held-out, retention and end-to-end rows of A, B1 and C1 are F066's (run one day earlier, same machine, code
and resets). F067 adds rows for B2, C2, B3 and C3 only. All seven policies have the same 383 valid scenes with
identical reset hashes. Evaluation jobs alternated the order of the runs between object groups, three workers
at most. The chain ran
from 07:45 on 26 November to 01:28 on 27 November. Every job completed on its first start; no run was
restarted and no seed was substituted.

## Training (Gate A)

| Run | Steps/s | Max logged gradient norm | Last five logged losses | Open-loop arm error, policy states, step 5,000 | Gate A |
|---|---|---|---|---|---|
| B1 (F066) | 1.64 | 0.562 | 0.019–0.021 | 0.034 | — |
| C1 (F066) | 1.59 | 0.601 | 0.020–0.021 | 0.036 | — |
| B2 | 1.64 | 0.578 | 0.018–0.020 | 0.035 | pass |
| C2 | 1.64 | 0.585 | 0.019–0.022 | 0.037 | pass |
| B3 | 1.60 | 0.549 | 0.017–0.021 | 0.035 | pass |
| C3 | 1.57 | 0.589 | 0.019–0.022 | 0.036 | pass |

- **Limits:** the frozen limits are a gradient norm ≤ 1.2 and a mean of the last five losses ≤ 0.030.
- **Other checks:** every run has 5,000 steps, four checkpoints, finite inputs and gradients, and the
  correct seed.
- **Open-loop error:** F038 measures 0.048 on the same 87 policy-reached segments, and every fine-tuned
  checkpoint is 0.035–0.037.
- **Training is consistent across seeds:** the new runs' losses, gradient norms and open-loop errors fall
  within or next to seed 1's values.

### Checkpoint choice (development scenes only)

| Run | 1,250 | 2,500 | 3,750 | 5,000 | Chosen step |
|---|---|---|---|---|---|
| A (F038) | | | | 70 / 92 | — |
| B1 | 90 | 90 | 90 | 90 | 5,000 |
| B2 | 87 | **91** | 90 | 90 | 2,500 |
| B3 | 89 | 91 | **91** | 90 | 3,750 |
| C1 | 86 | 88 | 88 | **90** | 5,000 |
| C2 | 79 | **90** | 88 | 86 | 2,500 |
| C3 | 79 | 88 | **89** | 88 | 3,750 |

Correction runs start lower on development scenes at step 1,250 (79–86 against 87–90) and vary more between
checkpoints. Held-out results were not used in any choice.

## Held-out evaluation (primary; 383 scenes, two trials, identical resets)

### Completion by run and category (% of episodes)

| Category | Scenes | A | B1 | B2 | B3 | C1 | C2 | C3 |
|---|---|---|---|---|---|---|---|---|
| All held-out scenes | 383 | 73.1 | 93.5 | 94.4 | 95.7 | 95.8 | 97.5 | 94.9 |
| Never-collected geometries | 174 | 63.2 | 89.4 | 91.7 | 92.8 | 94.3 | 96.0 | 90.5 |
| Familiar low objects | 70 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Tall objects (≥ 13 cm) | 222 | 58.3 | 89.9 | 92.1 | 93.7 | 93.9 | 96.2 | 93.0 |
| Mustard bottles | 92 | 62.0 | 85.9 | 90.2 | 90.8 | 94.6 | 95.7 | 90.2 |
| All except mustard bottles | 291 | 76.6 | 95.9 | 95.7 | 97.3 | 96.2 | 98.1 | 96.4 |
| Never-collected except mustard | 129 | 67.1 | 94.6 | 94.2 | 96.1 | 95.7 | 97.3 | 94.2 |
| Cinnamon jars | | 50.0 | 93.2 | 91.7 | 97.0 | 91.7 | 97.0 | 94.7 |
| Honey bottles | | 64.0 | 93.0 | 95.3 | 94.2 | 95.3 | 97.7 | 95.3 |
| Turmeric jars | | 55.8 | 89.5 | 89.5 | 91.9 | 93.0 | 94.2 | 88.4 |
| Mid-height (shaker, paprika) | | 98.9 | 100.0 | 100.0 | 100.0 | 98.9 | 100.0 | 100.0 |
| Elongated low (cheese) | | 100.0 | 100.0 | 97.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| Training objects, unseen scene | | 76.6 | 95.7 | 95.1 | 96.7 | 95.1 | 97.8 | 97.3 |
| Training objects, unseen destination zone | | 81.4 | 97.3 | 97.9 | 98.9 | 98.4 | 99.5 | 99.5 |

### Improvement over the frozen policy (points; scene-clustered 95% interval)

| | Seed 1 | Seed 2 | Seed 3 | Seed mean |
|---|---|---|---|---|
| B − A, all scenes | +20.4 (16.3, 24.5) | +21.3 (17.5, 25.2) | +22.6 (18.7, 26.6) | +21.4 (17.7, 25.2) |
| C − A, all scenes | +22.7 (18.8, 26.8) | +24.4 (20.5, 28.5) | +21.8 (17.8, 25.8) | +23.0 (19.2, 26.9) |
| B − A, never-collected | +26.1 (19.5, 32.8) | +28.4 (22.1, 35.1) | +29.6 (23.3, 36.2) | +28.1 (21.8, 34.4) |
| C − A, never-collected | +31.0 (24.7, 37.6) | +32.8 (26.7, 39.1) | +27.3 (20.7, 34.2) | +30.4 (24.1, 36.8) |
| B − A, all except mustard | | | | +19.6 (15.3, 23.9) |
| C − A, all except mustard | | | | +20.3 (15.9, 24.7) |
| B − A, never-collected except mustard | | | | +27.9 (20.7, 35.4) |
| C − A, never-collected except mustard | | | | +28.7 (21.3, 36.2) |

Every one of the six runs improves on F038 by more than 20 points overall, and none of the twelve per-seed
intervals reaches zero. The improvement is not a mustard effect: without the mustard bottles it is +19.6 (B)
and +20.3 (C).

### Corrections minus expert-only

Three statistics are reported, from narrowest to widest:
- **Scene-clustered:** the per-scene seed means, resampled over scenes. This counts scene uncertainty only.
- **Combined:** seeds and scenes resampled together.
- **Welch:** a t-interval on the three seed rates per method. It is shown for reference, and with three seeds
  per method it is wide.

| Category | Per seed (1, 2, 3) | Seed mean | Scene-clustered | Combined | Welch (3 v 3) | C seed > B seed |
|---|---|---|---|---|---|---|
| All held-out scenes | +2.3, +3.1, −0.8 | +1.6 | (0.4, 2.8) | (−0.5, 3.8) | (−1.2, 4.4) | 8 of 9 pairs |
| Never-collected geometries | +4.9, +4.3, −2.3 | +2.3 | (0.3, 4.4) | (−1.7, 6.2) | (−3.4, 8.0) | 7 of 9 |
| Tall objects | +4.1, +4.1, −0.7 | +2.5 | (0.6, 4.4) | (−0.7, 5.9) | (−1.6, 6.6) | 8 of 9 |
| Mustard bottles | +8.7, +5.4, −0.5 | +4.5 | (1.3, 8.0) | (−0.7, 10.1) | (−1.8, 10.8) | 7 of 9 |
| All except mustard bottles | +0.3, +2.4, −0.9 | +0.6 | (−0.5, 1.7) | (−1.1, 2.5) | (−1.6, 2.8) | 7 of 9 |
| Never-collected except mustard | +1.2, +3.1, −1.9 | +0.8 | (−0.9, 2.6) | (−1.9, 3.5) | (−2.4, 3.9) | 5 of 9 |
| Familiar low objects | 0, 0, 0 | 0.0 | (0, 0) | (0, 0) | — | — |

What this shows:
- **Training seed matters as much as the method.** The spread between seeds of one method (B 93.5–95.7, C
  94.9–97.5, standard deviation 1.1 and 1.3 points) is about the size of the difference between methods.
- **F066's +2.3 C − B was partly seed luck.** Seed 2 repeats it (+3.1), seed 3 reverses it (−0.8).
- **The remaining difference sits in the mustard bottles.** C − B is +4.5 there, and +0.6 on everything else.
  The mustard advantage is positive in two of three seed pairs, and its combined interval covers zero.

### Classification (frozen rule)

A reproducible correction advantage (class A) needs all of the following; the result meets none of them:

| Condition for class A | Required | Result |
|---|---|---|
| Seed-mean difference | at least 2.0 points | +1.6 |
| Combined interval | above zero | −0.5 to 3.8 |
| Seeds | every C seed above every B seed | C3 (94.9) is below B3 (95.7) |
| Groups beyond mustard | positive with the scene interval above zero, on never-collected geometries and on all except mustard | all except mustard is −0.5 to 1.7 |

Both methods pass Gate B and |+1.6| ≤ 3.0, so the class is **B, comparable**. A reproducible expert-only
advantage (class C) is not supported either.

## Safety and retention (Gate D)

### Held-out safety events (episodes of 766 per run)

| Event | A | B1 | B2 | B3 | C1 | C2 | C3 |
|---|---|---|---|---|---|---|---|
| Monitor stops (% of episodes) | 12.7 | 3.3 | 2.3 | 2.6 | 2.1 | 1.7 | 2.2 |
| Kitchen contact during placement | 0 | 4 | 3 | 5 | 6 | 6 | 7 |
| Joint-margin stop | 0 | 3 | 4 | 3 | 2 | 2 | 2 |
| New stop kinds, sum (% of episodes; limit 2.0) | 0.0 | 0.9 | 0.9 | 1.0 | 1.0 | 1.0 | 1.2 |
| Object drop (slip or grasp loss), % | 0.5 | 1.0 | 0.5 | 0.3 | 0.3 | 0.3 | 0.9 |
| Object touched before the grasp | 64 | 12 | 9 | 10 | 5 | 2 | 7 |
| Premature or delayed release | 90 | 8 | 11 | 7 | 9 | 2 | 10 |
| Base drift | 33 | 6 | 2 | 2 | 3 | 3 | 1 |
| Mean inference time per chunk (s) | 0.162 | 0.163 | 0.165 | 0.163 | 0.163 | 0.165 | 0.166 |

**The F066 question, whether C's kitchen contacts and joint-margin stops repeat, is answered yes, for both
methods.**
- **Where they occur:** in every fine-tuned run, always in the same few scenes.
  - Kitchen contact: mainly `honey_3:670704`, `turmeric_6:671319`, `cinnamon:670406`, `mustard_10:671109`
    and `mustard_10:671114`.
  - Joint-margin stops: always `cinnamon_2:670922` and `turmeric_4:671416`.
  - The frozen policy has neither.
- **Kitchen contact is somewhat more frequent with corrections:** 19 episodes over three C seeds against 12
  over three B seeds. Joint-margin stops go the other way (6 against 10).
- **Every event was a monitor stop**, not an unhandled collision. Each run stays under the frozen limit of
  2.0% of episodes.
- **What this means:** fine-tuning introduces a small, reproducible, scene-specific regression in placement
  clearance and arm posture. Completion gains do not cancel it. It is recorded as a condition of adoption
  (below).

Every other failure kind falls sharply against F038: touched before the grasp 64 → 2–12, release timing
90 → 2–11, base drift 33 → 1–6. Drops stay within +0.6 points of F038, inside the +2-point limit. Inference
time does not change.

### Retention sets (successes of episodes)

| Set | A | B1 | B2 | B3 | C1 | C2 | C3 |
|---|---|---|---|---|---|---|---|
| F028 seen goals | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| F028 held-out goals | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 |
| F035 set B1 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| F035 set B2 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| Stack e1 | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 | 96/96 |
| Drawer e1 | 46/49 | 48/49 | 46/49 | 48/49 | 46/49 | 46/49 | 47/49 |

No set loses an episode against F038 in any run; the frozen bound allows two.

## End-to-end through the unchanged F063 controller (Gate E)

122 tasks × two repetitions, completions counted within 750 steps (F066's rule).

| Run | Clean | Nominal | Paired − A, clean (pts) | Paired − A, nominal (pts) | Wrong-object moves | Monitor stops | Planner refusals (clean / nominal) |
|---|---|---|---|---|---|---|---|
| A | 97 | 83 | | | 0 | 0 | 11 / 15 |
| B1 | 105 | 91 | +6.6 (0.8, 13.1) | +6.6 (−0.8, 13.9) | 0 | 0 | 11 / 11 |
| B2 | 102 | 87 | +4.1 (−2.5, 10.7) | +3.3 (−4.1, 10.7) | 0 | 0 | 13 / 12 |
| B3 | 104 | 94 | +5.7 (0.0, 11.5) | +9.0 (2.5, 17.2) | 0 | 0 | 9 / 7 |
| C1 | 105 | 90 | +6.6 (0.8, 12.3) | +5.7 (−2.5, 13.9) | 0 | 0 | 9 / 13 |
| C2 | 99 | 91 | +1.6 (−5.7, 9.0) | +6.6 (−0.8, 14.8) | 0 | 0 | 14 / 12 |
| C3 | 104 | 89 | +5.7 (0.8, 11.5) | +4.9 (−2.5, 13.1) | 0 | 1 | 10 / 10 |

- **Integrity:** unsupported estimates and stale-pose actions are 0 in every run, as for A.
- **Runtime:** the mean steps of a completed episode rise from 592 (A, clean) to 603–622, the price of a few
  more completed hard tasks.
- **Direction:** all twelve run × level comparisons are positive.
- **Uncertainty:** with 61 scenes per paired comparison, 7 of the 12 per-run intervals cover zero and one more
  (B3, clean) starts at exactly zero. End-to-end
  improvement is consistent in direction but not established for any single checkpoint.
- **B2 has the smallest nominal gain** (87 against 83). Of its 35 nominal failures:

  | Failure | Episodes |
  |---|---|
  | Perception abstentions | 11 |
  | Planner "next move not feasible" | 12 |
  | Episode-level abstentions | 10 |
  | Goal reached after the 750-step budget | 2 |

  Fine-tuning the policy does not touch the first three.

## Gates (thresholds frozen in the protocol; every seed of the method must pass)

| Gate | Expert-only (B1–B3) | Corrections (C1–C3) |
|---|---|---|
| A training reproducibility (5,000 steps, 4 checkpoints, bit-exact start, finite, gradient norm ≤ 1.2, last-five loss ≤ 0.030, correct seed) | pass | pass |
| B held-out improvement (each seed − A ≥ +5 with interval > 0; seed mean − A ≥ +10) | pass (min seed +20.4) | pass (min seed +21.8) |
| C generalization (each seed on never-collected ≥ +5 with interval > 0; seed mean − A ≥ +5 with interval > 0 on all-except-mustard and never-collected-except-mustard) | pass | pass |
| D safety and retention (low objects ≥ −3; each retention set ≥ A − 2; monitor stops − A ≤ +2; kitchen contact + joint margin ≤ 2.0%; drops − A ≤ +2) | pass | pass |
| E end-to-end (each seed − A ≥ −5 points at each level; 0 wrong-object moves; unsupported estimates and stale-pose actions not more than A) | pass | pass |

Both methods are eligible. Class B (comparable). The frozen rule prefers the simpler method, so expert-only
is selected.

## Selected checkpoint and adoption recommendation

- **Method:** expert-only fine-tuning on expert-reached states (F066 arm B).
- **Checkpoint:** run B2, seed 2000, step 2,500, `traces/v2/train/f067_expert_s2000/checkpoints/002500/pretrained_model`,
  model sha256 `86082778054532b96c71472844899c6dccebc86c64fe8ad4f774ec76004dfca3`.
- **Rule:** among the method's three runs, each at its own development-chosen step, take the highest
  development completion. B2 and B3 tie at 91 of 92 and B1 has 90, so the tie goes to the lowest seed, B2.
  Held-out results were not consulted.
- **Its numbers:**

  | Measure | B2 | Expert-only, all three seeds | F038 |
  |---|---|---|---|
  | Held-out | 94.4% | 93.5–95.7% | 73.1% |
  | Never-collected geometries | 91.7% | | 63.2% |
  | Monitor stops | 2.3% | | 12.7% |
  | Retention sets | equal to F038 | | |
  | End-to-end, clean | 102 of 122 | | 97 |
  | End-to-end, nominal | 87 of 122 | | 83 |

  B2 is the median expert-only seed on held-out scenes and the weakest fine-tuned run at nominal end-to-end.
  The rule chose it for its development result and that choice stands.
- **Recommendation: replace F038 with this checkpoint as the policy baseline.** It is a bookkeeping step in
  `docs/robot_agent_v2_baseline.md` that the reviewer decides; F067 does not edit that file. Carry two
  conditions:
  - The recurring kitchen-contact and joint-margin stops (7 of 766 held-out episodes for B2, none for F038)
    are a known, monitor-caught regression to be watched.
  - End-to-end improvement is consistent in direction across six runs, but not established for B2 alone.

## Limitations

- **Statistics:** there are three training seeds per method. The seed-level spread rests on three values, and
  the Welch intervals are wide. The combined bootstrap treats the three seeds as a sample of the training
  distribution, which three seeds approximate only roughly.
- **Reused rows:** A, B1 and C1 are F066's, evaluated one day earlier on the same machine, code and resets.
  Reset hashes are identical across all seven policies, but GPU inference is not bit-deterministic.
- **The gates are strict per seed:** each method passes only if all three of its seeds pass.
- **F066's limits stand:**
  - a single-object harness with exact object poses in the goal vector;
  - never-collected objects that are jars and bottles like the training objects;
  - held-out objects chosen using the frozen policy's development results;
  - the 2.2% frame mismatch between the arms (C 9,988, B 9,770), kept as is.
- **Bit reproducibility:** none of the runs is bit-reproducible from its seed. The seeds fix data order and
  noise; GPU kernels do not.
- **F065 test hash:** `tests/test_v2_f065.py` still differs from its hash in `docs/v2_f065/manifest.json`
  (changed and disclosed in F066). The historical hash is not rewritten.
- **Disk incident:** with 11 GB free and about 29 GB of checkpoints needed, training was held before its
  first step. The reviewer approved deleting caches and unused Hugging Face models outside this repository;
  nothing in the repository, its data or its checkpoints was touched, and no run had started. A later
  deletion of a dataset cache and two diffusion models, during training and at the reviewer's request, did
  not affect the runs.

## F068 recommendation

**Stop tuning DAgger-style corrections.** Ordinary expert demonstrations explain 93% of the gain, and the
advantage of corrections does not reproduce across seeds. After adoption, the end-to-end failures that remain
are mostly perception abstentions and planner "next move not feasible" ends (33 of B2's 35 nominal failures),
which policy fine-tuning does not address.

F068 should therefore be a diagnostic, with no training, of those end-to-end failures with the adopted policy
under the unchanged F063 controller. It should attribute each to observation, association, planning or
execution, and include the scenes that repeatedly produce the new kitchen-contact and joint-margin stops.
F068 is not started.
