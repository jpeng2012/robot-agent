# F034: Robosuite disturbance recovery with verified planning

Status: **complete**. One scripted preflight and one Swift episode, deterministic, Robosuite `two_cube` scene.

> **Methodological correction (added 2026-11-10, after F036; original text below is unchanged).**
> The Swift episodes recorded here received an **empty task instruction**: the F015/F017 `TaskSpec`s used for the
> Robosuite tasks have `instruction=""`, so every planning message began `Task: \n\n` (see the recorded
> `initial_planning_message` in this feature's manifests). Swift was never told the goals and learned them only from the
> checker's `GOAL_NOT_MET` feedback. Consequences:
> - The reported initial goal-binding errors (red bound to parking, swapped bindings) are **artifacts of the missing
>   instruction**, not model errors.
> - The initial-plan validity and plan-revision counts are **confounded** and should not be compared with tasks that
>   state the goals.
> - Unaffected: integration and safety results (every executed plan passed the checks before motion; no model-caused
>   physical rejections; monitoring, detection and replanning from actual states; goal verification), the physical
>   measurements and all scripted (no-model) episodes.
> - With the instruction present (F036, `docs/robot_agent_f036_findings.md`), the first plans failed on dependency order
>   (0/6 valid), not on goal binding.
> - Affected here: the initial cycle (v0 `GOAL_NOT_MET`, 1 revision). The replan message also began with an empty task line;
>   the recovery plan was found from the observation and the earlier goal feedback in the initial cycle's conversation was not
>   available to it (fresh conversation), so its first-attempt validity is notable but also confounded.

## Scenario and configuration (frozen before inference)
- **Task:** F015 CLEAR (`tests/test_robosuite_multi.TASK`), seed 0. Blue rests in target, red at (0.05, −0.05). Goals:
  red→target, blue→parking.
- **Disturbance:** the registered F017 C1 test-only move, `RobosuiteEnv.test_perturb_at = {2: ("cube_red", −0.05,
  −0.08)}`. The worker moves the resting red cube at the start of execute call 2, after client validation and grounding.
  The shadow checker stays fault-free.
- **Architecture:** reused from F033 without code changes.
  - The physical checker: bounds = backend reach (−0.15, 0.15, −0.12, 0.36); clearance 0.09 + 0.02 = 0.11 m.
  - `PlanFollower` with `PHYSICAL_TOLERANCES`.
  - Detection triggers: a failed result, or a returned state that differs from the prediction.
  - Budgets: at most 2 revisions per planning cycle and at most 1 execution-triggered replan.
- **Prompts:** the F033 Robosuite contracts (sha256 `9270f9b5…`) and the frozen initial planning message
  (`21690276…`, identical to F033 Phase 2). Replan messages use the F029 replan format: one factual line about why the
  plan stopped, then the current observation.
- **Model:** `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`, which is base `0cba1eee…` plus `num_ctx 16384`.
  - Temperature 0, thinking off (verified), P-call isolation.
  - 16K context verified by a load-only check, then on all 3 model starts; peak 1,799 tokens, 0 truncations, no
    `length` finishes.
- **Scripts:** the Swift episode ran the frozen `f033_swift.py` (`3079665f…`) unchanged, with the disturbance attached
  through an in-memory `RobosuiteEnv` subclass by `f034_eval.py` (`38c1d467…`), recorded in `wrapper.json`.
- **Unchanged:** the worker, controller, skills, planner, `AgentLoop`, `plan_check` and `PlanFollower`.

## Preflight (scripted plans, no model): passed
- The disturbance fired exactly once, at execute call 2 (the pick of red), after grounding had passed.
- The returned state showed red at exactly (−0.05, −0.08).
- The pick at the stale position failed with `OBJECT_NOT_AT_POSE` (`no_grasp_contact`, 84 control steps). It was
  detected on that action.
- The replan started from a state identical to the fresh observation. The hand-written recovery (pick red → place in
  target) verified and executed, and the goal was met.
- No later execute call carried a perturbation.

## Swift episode
| Metric | Result |
|---|---|
| **Initial planning cycle** | |
| Initial plan | v0 invalid: red→parking (`GOAL_NOT_MET`); **v1 valid after 1 revision**: blue→parking, red→target, 4 actions |
| **Disturbance** | |
| Trigger | execute call 2, the planned pick of red; red moved from (0.05, −0.05) to (−0.05, −0.08) |
| Observed state change | red seen at (−0.05, −0.08), exact; 0.104 m from where the gripper closed |
| Detection | **during the affected pick**: `EXECUTION_FAILURE` / `OBJECT_NOT_AT_POSE`; the prediction comparison also differs (expected red held, nothing held) |
| Detection latency | 0 actions; about 1.0 s for the failed pick |
| **Replanning** | |
| Replanning state | **the actual observed Robosuite state**: blue already in parking, red at (−0.05, −0.08), gripper empty |
| Recovery plan | pick red → place red in target → finish; **valid on its first attempt** |
| Recovery execution | **2 successful actions**: pick red at its new position, place in target (landed 2.4 mm away) |
| **Outcome** | |
| Final goal check | **met**, 0 unmet |
| Physical actions | 5: 4 successful plus 1 disturbance-induced failure, the minimum given the disturbance |
| Model-caused physical rejections | **0** |
| Disturbance-induced failures | 1 (the disturbed pick) |
| Divergence after the replan | none |
| LLM calls | **3**: 2 initial, 1 replan |
| Tokens, prompt / completion | 4,365 / 187 |
| Inference latency | 28.4 s |
| Episode wall time | **36.7 s** |
| Total wall time (including context check and Robosuite start-up) | 73.8 s |

**Attribution correction:**
- The raw summary written by `f033_swift.py` lists the injected pick failure under `model_caused_physical_rejections`,
  because that script has no notion of disturbances.
- The failure is **disturbance-induced**: the worker applied the registered perturbation to that same execute call.
- The corrected classification is `docs/f034/swift/attribution_correction.json`, derived from the trace and pinned to
  the raw results and trace by sha256. The raw results are preserved unchanged.

**Run checks, all passed:**
- the Ollama journal matched the 3 calls, with no foreign requests;
- thinking off and the model digest unchanged;
- no isolation violations or tool calls;
- the starting state equalled the reset state;
- source files unchanged.

## Findings
1. The F033 verified-planning setup recovers from a pre-pick object displacement on Robosuite, with no code changes.
   The disturbance was detected on the affected action, and the remaining plan was abandoned. Swift replanned from the
   actual state and kept blue's completed move. The minimal recovery plan was verified before any further motion.
2. Swift's initial plan repeated the F033 Phase 2 binding error, and the checker caught it before motion.

## Limitations
- One deterministic layout and seed, with one scripted preflight and one Swift episode.
- One disturbance type: a resting cube moved before its pick.
- No disturbance during carrying or placing; no slip or drop tested.
- No reactive comparison on Robosuite.
- Shadow verification does not predict physical control success.

## Reproducibility
- **Script:** `f034_eval.py`, sha256 `38c1d467…`. It depends on the committed `f033_swift.py`, `f033_eval.py` and
  helpers.
- **Artifacts:**
  - `docs/f034/preflight/`: manifest and results.
  - `docs/f034/swift/`: manifest with contracts, planning message, model identity, context check, backend info and
    hashes; results; `f034_analysis.json`; `attribution_correction.json`; `wrapper.json`; the pre-run journal.
- **Raw traces:** `traces/f034_preflight_v1` (3 files), `traces/f034_swift_v1` (13 files) and
  `traces/f034_swift_v1_wrapper.json` are gitignored and pinned by sha256 in `docs/f034/trace_manifest.json`.
