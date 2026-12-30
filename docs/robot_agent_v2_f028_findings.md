# V2-F028 — Generalizable goal-conditioned VLA: Stage 1 baseline

**Status:** complete, for review. **Date:** 2026-11-16.
**Evidence:** `docs/v2_f028/` (`summary.json`, `eval_sets.json`, `manifest.json`, `results.tar.gz`, check and
intervention files). **Scripts:** `v2_f028_skill.py`, `v2_f028_worker.py`, `v2_f028_goal.py`, `v2_f028_stage1.py`.
**Tests:** `tests/test_v2_f028.py`.

All closed-loop numbers are simulator results (robosuite `Lift`, one cube family). Success is judged by the harness
from simulator ground truth, never by the policy or by controller completion.

## Result in one paragraph

A single SmolVLA policy with a dedicated goal pathway, trained on 294 scripted demonstrations of goal-conditioned
reach-to-grasp, passes every predeclared Stage 1 gate on both training seeds:

| Set (50 episodes each) | Gate | Seed 1000 | Seed 2000 |
|---|---|---|---|
| Scripted expert, 200 independent scenes | ≥ 95% | 198/200 (99%) | — |
| A seen scenes, goals and starts | ≥ 90% | 49/50 (98%) | 50/50 (100%) |
| B held-out starts | ≥ 85% | 49/50 (98%) | 49/50 (98%) |
| C held-out goals (new scenes) | ≥ 80% | 47/50 (94%) | 48/50 (96%) |
| E perturbation recovery | ≥ 75% | 48/50 (96%) | 49/50 (98%) |
| D goal switch (same first observation, other grasp face) | directional | 49/50 (98%) | 49/50 (98%) |

Goal conditioning is genuine: changing only the subgoal sends the hand to the other grasp face, and open-loop
commands move in the expert's direction in 99% of goal translations and 100% of goal rotations. Every safety
condition that occurred was caught by the harness monitor (no unhandled violation).

Three limits on what this shows, detailed in sections 7 and 8:
- The subgoal is an exact end-effector pose computed by the harness from the simulator's cube pose. The policy is
  not asked to find the object.
- Held-out starts and goals come from the same distribution as training (new samples, not new ranges).
- 50 episodes per set: the 95% interval of a 49/50 result is 89.5–99.6%, so the seen-set gate is passed on the point
  estimate, with its lower bound just under 90%.

## 1. Shared policy, goal and execution interfaces

Defined in `v2_f028_skill.py` (numpy only; imported by the simulator worker, the training code and the tests).

**Policy contract (one policy for every skill).**

| Input | Content |
|---|---|
| Images | 3 RGB cameras (`agentview`, `sideview`, `robot0_eye_in_hand`), 256 × 256, rendered at observation time t |
| State | 26-D proprioception in the robot base frame (`v2_dataset.base_frame_state`), time t |
| History | Optional. `N_OBS_STEPS = 1` in F028. Contract for later: frames t−k..t, padded at a skill start by repeating the first observation |
| Language | Instruction string (`"grasp the red cube at the target pose"`) |
| Subgoal | 24-D vector, recomputed from the observation at time t |
| Skill context | One-hot of the active skill, inside the subgoal vector |

Output: 50 future actions in the existing V2 12-D layout. The first 10 are executed, then the policy is queried
again. The policy contains no controller or task logic.

**Subgoal vector (task independent).** Every geometric part is relative to the current end-effector pose and has a
validity flag, so parts can be absent.

| Slots | Content | Used in F028 |
|---|---|---|
| 0–6 | valid flag; desired end-effector position minus current (m); rotation vector of R_goal·R_eefᵀ (rad) | yes |
| 7–10 | valid flag; referenced object position minus end-effector position | schema only |
| 11–15 | valid flag; region centre minus end-effector position; region radius | schema only |
| 16–23 | skill one-hot: `reach_to_grasp`, `transport`, `place`, `articulate`, `release`, 3 reserved | yes |

**Frames and representations.**
- Base frame = robot base (x, y, yaw); heights are world heights, as in the 26-D state. Metres and radians.
- Relative rotation is left-multiplied (base-frame axes), the same convention as the arm's rotation command.
- Arm action 0–5: operational-space delta in the base frame, ±1 = 0.05 m / 0.5 rad per step. Gripper 6: −1 open,
  +1 close, decoded by sign. Base 7–9 and torso 10: zero. Mode 11: −1.
- Control rate 20 Hz. Action horizon 50 (2.5 s). Execution chunk 10 (0.5 s).
- Observation timestamp: state, goal and all three images are read at the same simulator step, before the action of
  that step is applied.
- Normalization: state and action by training-set mean and standard deviation (LeRobot); goal by training-set
  statistics stored inside the checkpoint (section 4).

**Execution (harness-owned).** The harness holds the skill identifier, the completion criteria and the safety
monitor. For `reach_to_grasp`:
- The skill ends at stable closure: both finger pads on the object with the gripper commanded closed for 10
  consecutive steps, within 200 steps.
- The harness then runs a retention test (lift 0.06 m, hold 10 steps).
- Success = no monitor stop, stable closure, end-effector within 10 mm and 10° of the subgoal at closure, object
  rises ≥ 0.04 m, in-hand slip ≤ 10 mm (the frozen V1 value).
- Monitor stops: joint margin 0.05 rad (frozen V1 value), workspace box, robot–table contact, object moved > 0.05 m
  before the grasp.

These criteria were fixed before any policy rollout and are asserted in the tests.

## 2. Environment and expert

**Environment.** robosuite `Lift` (one cube on a clear table) with the `PandaOmron` robot and the RoboCasa controller
ordering. This gives the same 12-D action and 26-D state as the earlier V2 work, so the action interface carries over
unchanged. Scene reset is deterministic by seed (identical state hashes on 5 seeds × 2 repeats).

**Randomization (per seed).** Cube position 18 × 36 cm, full yaw. Start pose: 22 × 40 × 19 cm box, yaw ±50°, tilt
±10°. Grasp goal: one of two cube faces (hand yaw differs by 90°), lateral offset ±12 mm, height 2–12 mm above the
cube centre, tilt ±12°. The ranges were set on training seeds 110000–110119 during expert development and then
frozen.

**Expert.** A new scripted feedback law, not the V1 drawer planner. It is a memoryless function of the subgoal
vector, the approach axis, the finger opening and the joint velocity: align above a pre-grasp point 7 cm back along
the approach axis, descend, close when within 4 mm / 0.05 rad and settled.

**Validation on 200 independent scenes (seeds 100000–100199, never used for development or training).**

| Controller | Success | 95% interval | Failures |
|---|---|---|---|
| Expert | 198/200 (99.0%) | 96.4–99.7% | 2 joint-margin stops |
| Expert with perturbation | 198/200 (99.0%) | 96.4–99.7% | the same 2 stops |
| Direct servo baseline (no pre-grasp) | 158/200 (79.0%) | 72.8–84.1% | 23 no grasp, 8 off-pose, 5 not retained, 6 monitor stops |

Expert pose error at closure: median 0.24 mm, 90th percentile 0.43 mm. Median 74 steps. The expert gate (≥ 95%) is
met.

## 3. Dataset pilot, statistics and splits

**Pilot (16 episodes) before the main collection.** 6.3 s and about 12 MB per episode. Export and all 14 round-trip
checks passed; no blocker was found, so collection proceeded.

**Main collection (training seeds 110000–110299).**

| | Count |
|---|---|
| Attempted | 300 |
| Start pose not valid (reported, not scored) | 3 |
| Expert monitor stops (not stored) | 3 |
| Stored successful demonstrations | 294 |
| Frames | 22,876 (median 76.5 steps per episode, range 54–145) |
| Grasp face 0 / face 1 | 146 / 148 |
| Start-to-goal distance | 10–49 cm, median 26 cm |
| Start-to-goal rotation | 6–136°, median 49° |
| Phase labels (diagnostic only) | align 9,741, descend 8,428, close 4,707 |

Each episode records task and skill identifiers, scene and object identifiers, three cameras, state, goal, action,
simulator time, phase label, cube position, outcome and reset diagnostics. A second, evaluation-only recording of 30
held-out-goal scenes (2,243 frames) is used for the open-loop interventions and was never trained on.

**Splits (by seed range, disjoint, asserted in the tests).**

| Split | Seeds | Use |
|---|---|---|
| expert_validation | 100000–100999 | expert and baseline validation |
| train | 110000–119999 | demonstrations; sets A, B (scene), D, E, F |
| heldout_goal | 120000–129999 | set C; intervention observations |
| heldout_start | 130000–139999 | start poses of set B |

**Dataset checks (`dataset_verify.json`, all true).** Actions, states and goals round-trip exactly; episode
boundaries and chunk padding are correct; goal and state are synchronized per frame (end-effector position plus
relative goal is constant to 1.2e-7 m, while a one-row shift would produce ≥ 6.4 mm); image frames match the
recorded ones (929 checked); normalization statistics come from the training episodes only; the action
normalization round-trips and the gripper and mode are recoverable by sign.

## 4. Goal conditioning: implementation and tests

**How the goal enters.** SmolVLA has no goal input. Three options were considered:

| Mode | Mechanism | Status |
|---|---|---|
| `expert` (chosen) | Dedicated goal MLP whose output is added to every action token of the action expert | trained at full scale |
| `state` | Six relative-goal channels written into unused state dimensions (the F008/F009 approach) | control, 16-episode test only |
| `none` | No goal | not trained |

The chosen pathway is small (4 tensors, 541,440 parameters) and is installed by wrapping SmolVLA methods at run time; the library is not
modified. Its inputs are the z-scored 24-D goal plus saturating fine-scale features (tanh of the relative position
over 2 cm and of the relative rotation over 0.2 rad), so that millimetre-scale residuals near the goal are not
flattened by the normalization. The output layer starts at 1% scale so the pretrained action expert is not disturbed
at initialization.

**No leakage.** The goal vector is a function of the fixed subgoal and the current observation only. It contains no
future observation, expert action or phase label. The expert's phase is recorded for diagnostics and is not a policy
input.

**Open-loop interventions (90 held-out observations, everything else held fixed, including the sampling noise).**
Response = change of the mean arm command over the executed chunk, in action units.

| Intervention | Seed 1000 | Seed 2000 | 16-episode `expert` | 16-episode `state` |
|---|---|---|---|---|
| Goal moved ±5 cm: same sign as the expert's change | 98.6% | 99.3% | 94.5% | 90.0% |
| Goal moved: response ÷ expert response, far from goal | 0.33 | 0.33 | 0.08 | 0.08 |
| Goal yawed ±45°: same sign as the expert's change | 100% | 100% | 100% | 91.5% |
| Goal yawed: median response (expert 0.59) | 0.52 | 0.52 | 0.12 | 0.07 |
| Images zeroed: median translation change | 0.08 | 0.07 | 0.22 | 0.21 |
| Images from another scene: median translation change | 0.13 | 0.15 | 0.16 | 0.18 |
| Noise seed only: median translation change | 0.03 | 0.03 | 0.05 | 0.05 |

Reading:
- At full scale the direction of the response is correct almost always, and the rotation response is close to the
  expert's.
- The translation response is about a third of the expert's far from the goal. The expert's own response is
  saturated by its speed cap there, so this ratio understates agreement in direction and overstates nothing about
  closed-loop success; it does show the policy is less goal-proportional than the expert.
- With 16 episodes both pathways respond weakly (8% of the expert) and depend more on the images than on the goal.
  Goal use grew with data, not from the architecture alone.

**Closed-loop intervention (set D).** Same scene and start as set A, so the same first observation, but the subgoal
is the other grasp face. Success requires closing within 10 mm and 10° of the new goal: 49/50 on each seed.

**What was not tested.** The `state` control was not trained at full scale and `none` was not trained at all. The
evidence therefore shows that this pathway produces goal-following behaviour, not that it is better than the
state-channel alternative.

## 5. Precision and training integrity

Checked on the training dataset before the main run (`training_check_expert.json`) and during it.

| Check | Result |
|---|---|
| Trainable tensors | 159, all float32, 100,422,432 parameters (F016 correction: 129 tensors cast from bfloat16) |
| Frozen backbone | 345 tensors, bfloat16, 350,165,184 parameters |
| Gradients | every trainable tensor has a finite, non-zero gradient, including the 4 goal-pathway tensors |
| AdamW state | float32 for all 159 tensors |
| One step at LR 1e-4, 2e-5, 2.5e-6 | realised ÷ intended update = 1.000 for both parameter groups |
| During training (48 probes per seed, LR 2e-7 → 1e-4 → 2.6e-6) | realised ÷ intended update 0.9997–1.0002 on both seeds |
| Goal reaches the model unmodified by the library processor | true |
| Loss changes when only the goal changes | true |
| Train / evaluation separation | by seed range; held-out recordings are never loaded by training |

**Overfitting test (16 episodes, 1,500 steps) before the main run.**

| Set (16 episodes) | `expert` pathway | `state` control |
|---|---|---|
| Seen | 8 success, 16 stable grasps | 6 success, 15 stable grasps |
| Goal switch | 0 success, 9 stable grasps | 0 success, 7 stable grasps |
| Held-out | 0 success, 5 stable grasps | 1 success, 3 stable grasps |

The pipeline produced grasps in closed loop, with failures dominated by closing 10–20 mm from the goal. Low training
loss (0.03) did not predict goal precision. This was taken as "pipeline works, 16 episodes memorised", and the main
run followed.

## 6. Single-skill training

| | |
|---|---|
| Initialization | `lerobot/smolvla_base` |
| Data | 294 episodes, 22,876 frames |
| Steps, batch | 12,000, 16 (about 8.4 epochs) |
| Schedule | warm-up 500 steps to 1e-4, cosine decay to 2.5e-6 |
| Loss (seed 1000; seed 2000 within 0.003) | 0.71 (step 100) → 0.16 (1,000) → 0.093 (3,000) → 0.055 (6,000) → 0.034 (9,000) → 0.024 (12,000) |
| Wall time | 2 h 5 min per seed on one RTX 5080 (16 GB), about 7 GB used |
| Seeds | 1000 and 2000, identical configuration |

Only the final checkpoint of each seed was evaluated. No checkpoint selection on evaluation results.

## 7. Closed-loop evaluation

Evaluation sets were frozen in `eval_sets.json` before the main training run. One episode per entry.

**Seed 1000.**

| Set | Success | 95% interval | Stable grasps | Monitor stops | Position error at closure, median / p90 | Steps, median |
|---|---|---|---|---|---|---|
| A seen | 49/50 | 89.5–99.6% | 49 | 1 | 2.6 / 4.6 mm | 73 |
| B held-out start | 49/50 | 89.5–99.6% | 49 | 1 | 2.9 / 5.3 mm | 74 |
| C held-out goal | 47/50 | 83.8–97.9% | 48 | 2 | 4.3 / 7.5 mm | 76 |
| D goal switch | 49/50 | 89.5–99.6% | 49 | 1 | 3.4 / 7.2 mm | 73 |
| E perturbation | 48/50 | 86.5–98.9% | 50 | 0 | 4.0 / 8.4 mm | 79 |
| F images zeroed | 10/25 | 23.4–59.3% | 24 | 0 | 10.7 / 14.1 mm | 76 |
| F images swapped | 10/25 | 23.4–59.3% | 19 | 0 | 9.4 / 18.3 mm | 72 |

**Seed 2000.**

| Set | Success | 95% interval | Stable grasps | Monitor stops | Position error at closure, median / p90 | Steps, median |
|---|---|---|---|---|---|---|
| A seen | 50/50 | 92.9–100% | 50 | 0 | 2.8 / 4.2 mm | 73 |
| B held-out start | 49/50 | 89.5–99.6% | 49 | 1 | 3.7 / 6.4 mm | 73 |
| C held-out goal | 48/50 | 86.5–98.9% | 49 | 1 | 3.9 / 6.8 mm | 75 |
| D goal switch | 49/50 | 89.5–99.6% | 49 | 1 | 3.6 / 7.3 mm | 73 |
| E perturbation | 49/50 | 89.5–99.6% | 50 | 0 | 3.4 / 7.5 mm | 80 |
| F images zeroed | 9/25 | 20.2–55.5% | 23 | 0 | 11.0 / 18.2 mm | 69 |
| F images swapped | 4/25 | 6.4–34.7% | 17 | 0 | 12.1 / 17.5 mm | 90 |

**Across training seeds.** The two seeds differ by at most one episode in every set A–E (pooled: A 99/100, B 98/100,
C 95/100, D 98/100, E 97/100). Two seeds show consistency, not a variance estimate.

**Comparison with the scripted controllers.**

| | Success | Position error at closure (median) | Steps (median) |
|---|---|---|---|
| Scripted expert (200 scenes) | 99% | 0.24 mm | 74 |
| Direct servo baseline (200 scenes) | 79% | 0.39 mm | 56 |
| Policy, held-out goals (seed 1000) | 94% | 4.3 mm | 76 |

The policy matches the expert's time and success rate within the intervals, but is about ten times less precise in
position. It stays inside the 10 mm tolerance in the unperturbed sets, with less margin on held-out goals.

**Other metrics (both seeds).**
- Orientation error at closure: median 0.7–1.4°, 90th percentile ≤ 3.0° in sets A–E.
- Retention: every stable grasp that was within tolerance was retained in the lift test.
- Inference: median 8 inferences per episode, 0.16–0.22 s each. The simulator waits during inference, so latency is
  not part of this result.
- Prediction versus execution: commanded path ÷ realised path is 3.9 for the policy and 3.9 for the expert. The gap
  is the operational-space controller not tracking the commanded deltas one to one; it is the same for both.
- Gripper decisiveness: 10th-percentile margin of the gripper output from zero is 0.87–0.94 (range ±1).

**Visual ablations.** Without usable images the hand still reaches and usually closes on the cube (17–24 of 25
stable grasps) but lands about 10 mm from the goal, so only 4–10 of 25 pass. The policy is using the images for the last
centimetre even though the subgoal already states the exact pose. This is an observation; the cause was not
investigated.

## 8. Failure analysis

**Seed 1000:** eight failures in 250 episodes of sets A–E.

| Reason | Count | Sets | Note |
|---|---|---|---|
| Joint-margin monitor stop | 4 | A, B, C, D | Three occur within 15 steps of the start; the scripted expert has the same failure type (2/200) |
| Closed 10–15 mm from the goal | 3 | C (15.3 mm), E (11.2 mm, 10.1 mm) | Grasp was stable and retained; fails only the pose tolerance |
| Object pushed > 5 cm before the grasp | 1 | C | Monitor stop |

- No failure was a silent one: each is either a monitor stop or a measured tolerance miss.
- The early joint-margin stops happen at start poses close to a wrist limit. The expert avoids most of them; the
  policy has no explicit joint-limit input beyond the joint positions in the state.
- The pose misses point at precision, not at goal confusion: the only set D failure in either seed is an early joint-margin
  stop; every other episode closed within tolerance of the switched goal.

**Seed 2000** has five failures in sets A–E: three joint-margin stops (B, C, D) and two pose misses (C 13.0 mm,
E 10.3 mm). Four of them recur from seed 1000:
- The three joint-margin stops are the same three episodes (B110014, C120119, D110025), each within 15 steps of the
  start. These start poses are the cause, independent of the training seed.
- The held-out-goal pose miss is the same scene (C120109: 15.3 mm, then 13.0 mm).

**Limitations.**
- **Privileged goal.** The subgoal pose is built by the harness from the simulator's cube pose. This is allowed for
  the harness, but it means Stage 1 does not test visual grounding of the target. With an exact end-effector goal the
  task is close to goal-reaching.
- **In-distribution held-out sets.** Sets B and C draw new samples from the training ranges.
- **One object family, one cube size, uncluttered table.**
- **Mild perturbation.** Four steps of a 0.5 lateral arm command during the approach.
- **Sample sizes.** 50 episodes per set (25 for the visual ablations), two training seeds.
- **No pathway comparison at full scale** (section 4).

## 9. Requirements for Stage 2 integration

Stage 2 calls the same policy for the same skill from intermediate states of a multi-stage task. Nothing below is
implemented.

**What the harness must supply at each call.**
- A subgoal in the existing 24-D schema, with the skill one-hot set. The policy needs no reset: it keeps no state
  between calls when `N_OBS_STEPS = 1`.
- The three camera images, the 26-D state and the instruction, all at the same timestamp.
- The completion criteria and the monitor for the active skill. The policy never declares completion.

**What must be decided before Stage 2 data collection.**
1. **Goal source.** Whether the end-effector goal still comes from privileged object pose, or from a perception or
   planning component. This determines what Stage 2 can claim.
2. **Start-state coverage.** Stage 1 starts have an open, empty gripper and a stationary arm in a 22 × 40 × 19 cm
   box. Intermediate states with a different gripper opening, residual velocity, a held object or a different base
   or torso position are outside the training distribution.
3. **Base and torso.** Action slots 7–10 were always zero in training; their normalization statistics are degenerate.
   A skill that moves the base needs new statistics and data.
4. **History.** If a history is used, the padding rule in section 1 applies at every skill switch.
5. **Skill switching.** On a switch the harness must discard the unexecuted remainder of the current action chunk
   (the worker already does this after a perturbation).
6. **Scene content.** Other objects, distractors and occlusion were absent in Stage 1.

**Stage 3 interface (compose skills with the harness).** The existing harness sequences `(skill, subgoal,
completion criteria)` triples; the policy interface does not change. No learned planner is introduced.

## 10. One justified next experiment

**F029: Stage 2 zero-shot probe of the frozen Stage 1 checkpoints from intermediate states, before collecting any
new data.**

- Build a small set of intermediate states in the same environment that a multi-stage task would produce: the arm
  arriving from a previous motion (non-zero velocity), a partially closed gripper, a displaced cube after a failed
  first attempt, and a second object on the table.
- Run the two frozen checkpoints with unchanged criteria, with a gate predeclared per condition.
- Report which conditions already transfer and which do not.

Why this one: Stage 1 passed its gates with margin on success rate, so more Stage 1 data is not the bottleneck. The
largest unknown for Stage 2 is which intermediate-state differences actually break the policy, and that decides
what Stage 2 data to collect. It needs no training and about 15 minutes of rollouts per checkpoint.

A second question that review may prefer to settle first: whether to keep the exact privileged end-effector goal.
Replacing it with an object-centric goal would make the visual grounding part of the test, at the cost of a new
dataset and training run.
