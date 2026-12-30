# Robot Agent V2 — F068: adopt B2 and diagnose the remaining system bottlenecks

Status: **complete. Diagnostic only: no controller, planner, observer, monitor, policy or evaluator was changed,
and nothing here is a candidate for adoption.**

- **System studied (the official baseline):** F063 controller, F067 B2 policy, `v2-sym` evaluator.
- **Adoption:** B2 was recorded as the policy baseline in a separate commit (`9e3ee63`, see
  `docs/robot_agent_v2_baseline.md`).
- **Protocol:** `docs/v2_f068/protocol.json` (sha256 `83ed4c14…b51e`), frozen before the diagnostic runs; the
  hash was unchanged at the end.
- **Recommendation: close Robot Agent V2** and move to action-conditioned world models (see the end of this
  document).

## Answer

- **The dominant remaining bottleneck is state information**, above all estimated object geometry at nominal
  observation noise.
  - Of B2's 35 nominal end-to-end failures, 23 are state-information failures (categories 1–3):
    - 14 estimation errors;
    - 5 missing observations after a harness event;
    - 4 correct abstentions, where both identical cubes were moved and identity cannot be observed.
  - Of the 17 failures that a counterfactual plan recovers within the step budget, 14 need the true state. Of
    the estimation errors, 8 need the true object sizes and 4 the true poses.
- **Planning and execution are not the bottleneck.**
  - Given a counterfactual plan from the copied simulator state, **the learned B2 policy completed 17 of 17
    within the budget**, exactly where the scripted experts did, and 31 of 32 ignoring the budget.
  - Planner search or missing recovery is the earliest cause in 3 failures, execution in 5, and the step budget
    in 4.
- **The failures do not depend on the policy.** F038 fails 29 of B2's 35 failed episodes, and all seven
  policies of F066 and F067 fail 24 of them. The 35 failures come from 19 tasks, 16 of which fail in both
  repetitions.
- **Bounds (diagnostic; no improvement measured):**

  | Bound | Episodes of 122 |
  |---|---|
  | Measured completion | 87 (71.3%) |
  | Theoretical: every failure except correct abstentions | 118 |
  | A feasible plan exists | 116 |
  | Scripted experts complete it within the budget | 104 (85.2%) |
  | Learned policy completes the same plans | 104 |

  Only one of the 17 budget-recoverable failures needs no oracle state: the bounded replan F059 tested and did
  not adopt.
- **The recurring safety stops are inherited from the scripted expert.**
  - On the seven scenes where fine-tuned runs stopped, the scripted experts themselves stop in six (kitchen
    contact in four, joint margin in two) and slip in the seventh. In five of the six they stop with the same
    kind of event as B2.
  - B2's joint margins (0.040–0.050 rad, limit 0.05) are close to the expert's (0.032 and 0.041). F038 keeps
    0.21–0.25 rad on the same scenes and candidates.
  - Fine-tuning moved the policy's arm motion toward the expert's, and for these candidates the expert's motion
    brushes a cabinet door with link 6 or drives joints 4 and 6 to the margin.
  - The monitor stopped every case. A different arm motion completes the same candidate within the monitors:
    F038 completes 5 of 5 draws on one joint-margin scene and 4 of 5 on one contact scene.

## Phase 0 — B2 adoption (committed separately, `9e3ee63`)

- **Checkpoint:** `traces/v2/train/f067_expert_s2000/checkpoints/002500/pretrained_model`, model sha256
  `86082778054532b96c71472844899c6dccebc86c64fe8ad4f774ec76004dfca3`, matching F067's evaluated artifact
  (`docs/v2_f067/checkpoints.json`).
- **Pointer:** `docs/v2_baseline_policy.json` holds the sha256 of all 10 files; `feature_list.json` meta
  `v2_policy_baseline` points to it.
- **Verification:** `python v2_baseline_policy.py verify` passes for all 10 files. `python v2_baseline_policy.py
  smoke 1` loads the policy from the canonical path and ran `distinct_swap_600001`, which completed at clean and
  nominal (673 and 673 steps) from F067's reset hash.
- **Storage:** the repository's checkpoint convention is the gitignored `traces/v2/train/`. The checkpoint was
  kept there, not copied, committed or uploaded; **it is not durably archived**.
- **Unchanged:** F038 is the historical policy, F063 the controller and `v2-sym` the evaluator. No historical
  record changed.

## Phase 1 — the 35 nominal failures

### Evidence

- **Recorded:** F067's B2 rows (`contained_sym@nominal`, 122 valid episodes) and the six other policies' rows on
  the same tasks.
- **Diagnostic:** one new episode of the unchanged system for each of the 33 failures that ended without
  meeting the goals. It uses the same task, repetition and policy seeds, with F060's read-only taps.
  - 33 of 33 tapped decisions reproduce the decision the episode took.
  - 32 of 33 diagnostic episodes end the same way as the recorded one. The exception is `twin_cycle_602101`
    repetition 0, which is classified from its recorded truth test.
- **Decision source:** 21 failures are decided by recorded evidence alone, 14 by the matched diagnostic.

### Taxonomy (primary = earliest causal failure; mutually exclusive; rules frozen in the protocol)

| # | Category | Failures | Share | Tasks (repetitions) |
|---|---|---|---|---|
| 1 | Missing object observation | 5 | 14% | `similar_crowded_601201` (2), `similar_crowded_601206`, `similar_cycle_601102`, `twin_cycle_602102` |
| 2 | Identity ambiguity, correct abstention | 4 | 11% | `twin_swap_602003` (2), `twin_cycle_602103` (2) |
| 3 | Object pose or geometry estimation | 14 | 40% | `distinct_swap_600000` (2), `similar_swap_601000` (2), `similar_swap_601006` (2), `twin_cycle_602105` (2), `distinct_crowded_600204` (2), `twin_cycle_602101` (2), `similar_swap_601001`, `similar_swap_601003` |
| 4 | Planner search or missing recovery | 3 | 9% | `twin_cycle_602104` (2), `similar_crowded_601206` |
| 5 | Over-conservative feasibility check | 0 | | |
| 6 | No feasible sequence | 0 | | |
| 7 | Manipulation-policy execution | 4 | 11% | `twin_swap_602002` (2, grasp slip), `similar_swap_601005` (2, unstable placement) |
| 8 | Post-action state mismatch | 1 | 3% | `similar_cycle_601105` |
| 9 | Harness event or budget | 4 | 11% | `similar_swap_601001` (758 steps), `twin_cycle_602102` (761 steps), `twin_swap_602006` (2, needs more moves than are left) |
| 10 | Insufficient evidence | 0 | | |

Grouped by the brief's three causes:

| Cause | Categories | Failures |
|---|---|---|
| A. State information | 1–3 | 23 (19 excluding correct abstentions) |
| B. Planning and recovery | 4, 6, and the move-bound half of 9 | 5 |
| C. Manipulation and execution | 7, 8 | 5 |
| Step budget alone | the over-budget half of 9 | 2 |

**What the categories contain:**
- **Category 3 by mechanism.** 8 failures need the true sizes: four no-initial-plan abstentions and four
  refusals that pass only with true sizes. 4 need the true poses. In 2 (`twin_cycle_602101`) the refused move
  passes on the true scene, but the rest of the sequence needs more moves than are left. This repeats F060's
  finding of over-estimated footprints at nominal noise, which F061's size correction did not turn into
  completion.
- **Category 1.** After the harness moved an object unannounced (a distractor or a task object), a task
  object is not recognised at its new place. The planner has a plan on the true final scene in all 5, and the
  scripted and learned executions complete it, but only beyond the steps left: they need 357–676 steps where
  212–568 remain.
- **Category 2** is the observer's mandated safety abstention and is not a defect.
- **Category 7.** In both cases the first move failed in execution: a grasp slip with the cookie, or an
  unstable final placement. F038 also fails `twin_swap_602002`.

## Phase 2 — state information against planning capability

Counterfactuals at each failure's terminal decision. The search settings are a finer placement grid, four
moves beyond those left, body gap 0, joint margin 0, and minimum carry 2 cm.

| Label | State | Planner |
|---|---|---|
| A | recorded estimate | unchanged |
| B1 / B3 / B2 | true poses / true sizes / true scene | unchanged |
| C | recorded estimate | stronger search (each setting in turn) |
| D | true scene | each setting in turn |

| Failure group (failures, matched) | A: plan on the estimate | C: stronger search, no oracle | B1, B2 or B3: oracle state | D: oracle state, stronger search | Scripted completes in budget | Learned completes in budget |
|---|---|---|---|---|---|---|
| No initial plan (10, 10) | 0 | 2 (`twin_cycle_602104`, only with body gap 0) | 10 | — | 10 | 10 |
| Refusal the true scene also rejects (4, 4) | 1 (replan, `similar_crowded_601206`) | 4 | 1 | 3 | 1 | 1 |
| Refusal the true scene accepts (6, 5) | 0 | 5 | 4 | 2 | 4 | 4 |
| Accepted move failed, then refusal (2, 2) | 0 | 0 | 0 | 2 (four moves) | 0 | 0 |
| Perception abstention (9, 9), plan on the true final scene | — | — | 9 | — | 0 | 0 |
| Accepted move failed, then perception abstention (2, 2), same | — | — | 2 | — | 2 | 2 |
| Goals met over the budget (2) | recorded only | | | | | |

Groups are by how the episode ended; categories (above) are by earliest cause. The perception-abstention row
includes the 4 correct abstentions.

- **Planning-level feasibility is not completion.**
  - Every one of the 32 matched failures with a counterfactual plan has one.
  - From the copied state, under the same monitors and without a harness event, the scripted experts complete
    it within the steps left in 17.
  - Ignoring the budget, they complete all 32.
- **The learned policy executes the same counterfactual plans as well as the experts.** It completes 17 of 17
  within the budget and 31 of 32 ignoring it. The exception is `similar_cycle_601105`: after B2's first move of
  that sequence, the true-scene check refuses the next move.
- **Missing capability, within the budget (17):**
  - true geometry or pose: 12;
  - recovery from the true scene after an execution failure: 2;
  - stronger search or replanning on the system's own estimate: 3. Two of these, `twin_cycle_602104`, are found
    only with body gap 0, and true poses also suffice for them. The one pure replan is `similar_crowded_601206`
    repetition 0, the bounded replan F059 tested and did not adopt.
- **Missing capability, beyond the budget:** observation of displaced objects (5, plus the 4 correct
  abstentions), more moves (4), and post-action placement (1).

## Phase 3 — the recurring kitchen-contact and joint-margin stops

- **Scenes:** the seven held-out scenes where any fine-tuned F066 or F067 run stopped on kitchen contact or
  joint margin.
- **Arms:** B2 and F038 with five policy draws each, draws 0 and 1 being F067's trial seeds, and the scripted
  experts once. All use the same selected grasp candidate.
- **Telemetry:** a read-only tap on the monitor at every step. It records joint margins, the end-effector path,
  the true distance between arm or gripper collision geometry and kitchen collision geometry (MuJoCo
  `mj_geomDistance`, 10 cm cutoff), and the touching pair.

| Scene | Expert | B2 (5 draws) | B2 margin or clearance | F038 (5 draws) | F038 margin or clearance |
|---|---|---|---|---|---|
| `cinnamon:670406` | kitchen contact (link 6 / cabinet door, −0.9 mm) | 1 contact, 4 complete | 0.1–5.5 mm | 0 contact, 0 complete (release timing) | 15–19 mm |
| `honey_3:670704` | kitchen contact | 1 contact, 4 complete | 0–4.6 mm | 1 contact, 4 complete | −0.1–3.9 mm |
| `turmeric_6:671319` | kitchen contact | **5 contact** | −1.1 to −0.2 mm | 0 contact, 4 complete | 7.8–13.4 mm |
| `mustard_10:671109` | slip, no stop | 4 complete, 1 slip | 0.5–2.6 mm | 3 complete | 9.8–11.4 mm |
| `mustard_10:671114` | kitchen contact | 2 complete, 3 slip | 2.1–6.9 mm | 5 complete | 5.2–10 mm |
| `cinnamon_2:670922` | joint margin, joint 6 (0.032 rad) | **5 joint margin** (joint 6 four times, joint 4 once) | 0.040–0.048 rad | 5 complete | 0.23–0.25 rad |
| `turmeric_4:671416` | joint margin, joint 6 (0.041 rad) | **5 joint margin** (joint 4) | 0.043–0.050 rad | 1 complete (release timing) | 0.21 rad |

Monitor limit 0.05 rad. Clearance is the minimum true distance; negative values are penetration.

**Cause.** The fine-tuned action distribution has moved toward the scripted expert's motion, and the expert's
motion for these candidates is not monitor-compliant.
- The experts stop in six of seven scenes, in five of them with the same kind of event as B2.
- B2's joint margins are within 0.02 rad of the expert's, while F038's are about five times larger on the same
  candidate.
- The pattern is not:
  - overshoot: B2 never goes past the expert's margins;
  - a simulation artifact: every contact, for the expert, B2 and F038 alike, is the same pair, link 6
    penetrating the main cabinet's right door by 0.01–1.14 mm during transport of a tall object;
  - a planner-target defect alone: F038 reaches the same targets with wider margins.
- **Training data:** F066's 378 expert collection episodes contain one kitchen-contact stop, with its segment
  stored, and one joint-margin stop, not stored. The stops themselves are nearly absent from the labels; the
  near-limit postures are not.
- **Recorded rule result:** the frozen attribution rule compares stop strings exactly. Under it, two scenes
  read "the learned policy" (`turmeric_4`, where B2 stops on joint 4 and the expert on joint 6) or "no B2 stop"
  (`mustard_10:671114`, `mustard_10:671109`). Comparing the stop kind instead, `turmeric_4` is the expert's
  pattern too. Both readings are reported, and the frozen code is unchanged.

**Risk.**
- **Frequency:** low, 0.9–1.2% of held-out episodes.
- **Location:** concentrated in two geometries, tall-object transport under an overhead cabinet door and two
  candidates whose wrist posture sits at the joint margin.
- **Reproducibility:** `turmeric_6:671319` 5 of 5, both joint-margin scenes 5 of 5, `cinnamon` and `honey_3` 1
  of 5.
- **Containment:** caught by the monitor in every case, at 0.01–1.14 mm of penetration in simulation.
- **Feasibility:** the same candidate can be executed within the monitors (F038 shows it), so these are
  avoidable stops.
- **The general lesson: behaviour cloning inherits the demonstrator's safety margins.** An expert that is not
  monitor-compliant everywhere teaches near-limit postures that pass most of the time.
- **Selection bias:** the scenes were chosen because fine-tuned runs stopped there. On them F038 completes 22
  of 35 draws and B2 14 of 35. This says nothing about the 383-scene set, where B2 is +21 points.

## Phase 4 — recoverability (35 nominal failures; no double counting)

| Category | Failures | Share | State sufficient for planning | Valid alternative exists | Policy executes it in budget | Correctly blocked by safety | Evidence-supported recoverable | Theoretical |
|---|---|---|---|---|---|---|---|---|
| 1 Missing observation | 5 | 14% | no | yes (true scene) | 0 (beyond the budget) | no | 0 | 5 |
| 2 Correct abstention | 4 | 11% | no, by design | — | — | **yes** | 0 | 0 |
| 3 Estimation | 14 | 40% | no | yes in 13 + 1 recorded | 12 | no | 12 | 14 |
| 4 Search or recovery | 3 | 9% | yes (estimate) | yes | 3 | no | 3 | 3 |
| 7 Execution | 4 | 11% | after the failure, no | yes (true scene) | 2 | no | 2 | 4 |
| 8 Post-action mismatch | 1 | 3% | no | yes (all settings) | 0 | no | 0 | 1 |
| 9 Budget | 4 | 11% | yes | yes, beyond the budget | 0 | no | 0 | 4 |
| **Total** | 35 | | | | | | **17** | **31** |

| Bound | Recovered failures | Completion of 122 |
|---|---|---|
| Measured | — | 87 (71.3%) |
| Theoretical (all but correct abstentions) | 31 | 118 (96.7%) |
| Reference planning (a feasible plan exists) | 29 | 116 (95.1%) |
| Scripted execution within the budget | 17 | 104 (85.2%) |
| Learned execution of the counterfactual plans within the budget | 17 | 104 (85.2%), diagnostic, not a system result |
| Without any oracle state (estimate plus replanning) | 1 to 3 | 88–90 |

The 1-to-3 range in the last row comes from `twin_cycle_602104`, discussed under the post-freeze corrections.
Of the 17 evidence-supported recoveries, 14 need the true state, so the realistic ceiling depends on better
state estimation. F061's size correction, the most direct attempt, changed nominal completion by 0.0 points.

## Phase 5 — retrospective of F035–F067

| Period | What was learned |
|---|---|
| F035–F038 | One goal-conditioned SmolVLA policy learns two skills and composes them; joint training plus downstream-aware grasp selection makes F038 |
| F039–F050 | Composition, abstention and recovery benchmarks in robosuite, then RoboCasa with scripted planning; grasp-search refinements stopped giving gains after F050 |
| F051–F057 | A non-privileged multi-camera observer replaces true state; calibration, identity and tracking defects found and fixed one by one (F057 baseline) |
| F058–F061 | Bounded replanning (F059): modest, uncertain gain. F060: the nominal bottleneck is estimated geometry. F061: geometry correction, no completion gain |
| F062–F065 | Execution variance and evaluation power (F062); identity containment (F063, adopted); a yaw-evaluation artifact found and corrected (F064–F065) |
| F066–F067 | Fine-tuning on diverse expert data: +21 points held-out, reproducible over three seeds; DAgger-style corrections add no reproducible advantage |
| F068 | The remaining end-to-end failures are state information and benchmark constructs; the learned policy executes counterfactual plans as well as the experts |

1. **The largest remaining generalizable limitation is state estimation under observation noise.** The system
   relies on explicit geometric estimates (poses, footprints, identities) from a hand-built point-cluster
   observer, and the conservative clearance planner turns millimetre errors into refusals. A narrower, secondary
   one: imitation inherits the demonstrator's safety margins.
2. **It is a state-representation problem, not data, policy capacity or planning.** Data and capacity were what
   F066 and F067 fixed. The planner finds plans whenever the state is right, and the policy executes them.
3. **Solving it on this benchmark would not demonstrate a new robot-learning capability.** The available levers
   are another calibration or size rule, larger step budgets, or rules for harness events. Each is a hand-tuned
   change to a bespoke observer or harness, and F061 shows they need not even convert to completion.
4. **The improvement would not mean much beyond this simulator.** Footprint inflation from camera displacement,
   the step budget, the harness's unannounced relocations, and the twin-cube identity events are constructs of
   this benchmark.
5. **Continued optimization is not worth the compute and engineering.** Even with oracle state the bound is +14
   points. The non-oracle part is 1 to 3 episodes (0.8–2.5 points), far below what a 122-episode evaluation can
   detect. F062 estimated that even 437 tasks detect only about 4.3 points.

## Phase 6 — recommendation

**Option B: close Robot Agent V2 and move to one new direction: action-conditioned world models for
manipulation.** In practice: learn a latent dynamics model of RoboCasa scenes from images and actions, then use
it for planning and policy evaluation.

- **Why it follows from the evidence.** F068 locates the bottleneck in hand-built explicit state estimation
  feeding a geometric planner. A learned, action-conditioned state representation addresses exactly that
  interface, together with planning under uncertainty, instead of adding another rule to the observer.
- **Why it fits the stated goal.** You already have hands-on SmolVLA fine-tuning, multi-seed evaluation and
  imitation-versus-DAgger experience from V2. World-model training (video prediction or latent dynamics,
  action conditioning, model-based planning) is a different and current set of architectures and training
  methods.
- **What carries over:**
  - the RoboCasa scenes and scripted experts as a data generator;
  - about 109,000 labelled frames (F035's 89,195 and F066's 19,758);
  - the frozen-protocol, paired-reset and multi-seed evaluation discipline;
  - V2's lesson that diverse demonstrations matter more than correction schemes.
- **Not started.** It needs your approval and a scoped brief.

## Limitations

- **Diagnostic draws:** one per failure. 32 of 33 match the recorded end. Counterfactual executions start from
  copied simulator states without a harness event.
- **Bounds:** these are planning-level and scripted- or learned-execution bounds, not measured improvements of
  the system.
- **Post-freeze corrections, reported here; the frozen code and `summary.json` are unchanged:**
  1. `summary.json`'s `reference_planning` bound (33) counts the 4 correct abstentions; the report uses 29.
  2. The frozen rule puts any stronger search on the estimated state (C) in category 4, including relaxed
     constraints. `twin_cycle_602104` (2 failures) is found by C only with body gap 0, and the unchanged
     planner on true poses also finds it. Read as state, category 3 would be 16 and category 4 would be 1.
  3. The safety attribution compares stop strings including the joint index (see Phase 3).
- **Safety telemetry:**
  - clearance excludes the static mobile base;
  - the path-gap figure in `safety.json` is biased by truncated, stopped paths and is not used;
  - five draws per arm on scenes selected for their stops.
- **Incident:** the F038 safety stream failed at start with CUDA out-of-memory. Each diagnose process holds
  about 6.4 GB of EGL memory. The stream was rerun unchanged after the diagnose streams finished, and the empty
  first file is kept as `a_oom_empty.jsonl`.
- **Pilot:** one pilot diagnostic episode and three pilot safety episodes developed the taps before the freeze.
  They found and fixed a clearance sentinel bug and visual-geom pairs, and are not used.
- **Standing limits:** the F065 test-hash mismatch from F066 remains disclosed, not rewritten. The B2
  checkpoint is stored only locally.
