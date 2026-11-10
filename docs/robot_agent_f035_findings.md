# F035: Post-success state divergence in Robosuite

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
> - Affected here: the initial cycle (v0 `GOAL_NOT_MET`, 1 revision) and the recovery cycle's two revisions (v0 omitted blue's
>   goal, which the empty instruction never stated; v1 `ALREADY_HOLDING`).

## Scenario and configuration (frozen before inference)
- **Task:** F015 CLEAR (`tests/test_robosuite_multi.TASK`), seed 0. Goals: red→target, blue→parking.
- **Registered disturbance:** `RobosuiteEnv.test_perturb_at = {2: ("cube_blue", −0.05, −0.08)}`, the existing test-only
  hook, with no code change.
  - **Sequence:** blue's place into parking succeeds and is verified at execute call 1. At the start of call 2, the
    planned pick of red, the worker moves the resting blue cube out of parking.
  - **Target point:** (−0.05, −0.08), the F017 point registered as valid, free and reachable.
  - **Shadow prediction:** stays fault-free.
- **Hook limitation:** a move can only be applied at the start of an execute call, after client validation and
  grounding. So the disturbance happens during the next action, not between actions, and the divergence surfaces in
  that action's result.
- **Architecture:** reused from F033 without code changes.
  - The physical checker: bounds = backend reach (−0.15, 0.15, −0.12, 0.36); clearance 0.11 m.
  - `PlanFollower` with `PHYSICAL_TOLERANCES`.
  - Detection: the existing `STATE_DEVIATION` trigger on ok results.
  - Budgets: at most 2 revisions per planning cycle and at most 1 replan.
- **Prompts:** the F033 Robosuite contracts (sha256 `9270f9b5…`), the initial planning message (`21690276…`, identical to
  F033 Phase 2 and F034) and the F029 replan format.
- **Model:** `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`, which is base `0cba1eee…` plus `num_ctx 16384`.
  - Temperature 0, thinking off (verified), P-call isolation.
  - 16K context verified by a load-only check, then on all 5 model starts; peak 2,415 tokens, 0 truncations, no
    `length` finishes.
- **Scripts:** the Swift episode ran the frozen `f033_swift.py` (`3079665f…`) unchanged. The disturbance was attached in
  memory by `f035_eval.py` (`1352bdfc…`), recorded in `wrapper.json`.

## Preflight (scripted plans, no model): passed
- The disturbance was applied exactly once.
- The pick of red succeeded: environment ok, verify ok, lifted.
- `STATE_DEVIATION` was raised on that successful action.
- The replan started from a state identical to the fresh observation, with red held.
- The hand-written recovery verified and executed: 6/6 successful physical actions, goal met.

## Swift episode
| Metric | Result |
|---|---|
| **Initial planning** | |
| Initial plan | v0 invalid (red→parking, `GOAL_NOT_MET`); **v1 valid** after 1 revision: blue→parking, red→target |
| **Disturbance and detection** | |
| Disturbance | **During the next action, after blue's earlier successful placement**: blue was verified in parking at (−0.086, 0.201), then moved to (−0.05, −0.08) at the start of the pick of red |
| Skill result vs observation | **The pick of red succeeded** (environment ok, verify ok, `fsm_lifted`), but **its returned observation showed blue displaced**, 0.28 m from the prediction |
| Detection | **`STATE_DEVIATION` on that successful action** (step 2): "cube_blue at (−0.050, −0.080), expected (−0.080, 0.200)". Flagged under both the physical and the mock tolerances. |
| **Replanning** | |
| Replanning state | **The actual state, with red held**: the fresh observation, blue at (−0.05, −0.08) |
| Recovery planning | **2 revisions before verification passed** (the budget used up): |
| | v0: place red in target, finish. `GOAL_NOT_MET`, blue not in parking |
| | v1: pick blue, place in parking. `ALREADY_HOLDING` (`gripper_full`) |
| | v2: place red in target, pick blue, place blue in parking, finish. **Valid**, 3 actions, the minimum from that state |
| **Execution and outcome** | |
| Physical actions | **All 6 succeeded** (3 initial plus 3 recovery); **0 physical rejections**; landings within 7.7 mm |
| Final goal | **met** (independent goal check, 0 unmet) |
| LLM calls | **5**: 2 initial, 3 recovery |
| Tokens, prompt / completion | 8,540 / 297 |
| Inference latency | 47.6 s |
| Episode wall time | **58.6 s** |
| Total wall time (including context check and Robosuite start-up) | 95.9 s |

**Run checks, all passed:**
- the Ollama journal matched the 5 calls, with no foreign requests;
- thinking off and the model digest unchanged;
- no isolation violations or tool calls;
- the starting state equalled the reset state;
- source files unchanged.

## Findings
1. **The monitoring detects divergence that no action failure reveals.** A successful skill whose returned state
   contradicts the fault-free prediction stops the remaining plan.
2. **Replanning from a state with a held object works on Robosuite.** The grasp context remained valid, so the
   recovery's first action (place the held red) executed normally.
3. **Swift's recovery needed the full revision budget.** First it omitted the displaced cube, then it tried a second
   pick while holding. No margin was left; one more error would have ended the episode with no further motion.

## Limitations
- One deterministic episode and layout.
- The disturbance is injected at the start of an action, not between actions. Divergence is revealed by the next
  action's result.
- No reactive baseline.
- Recovery exhausted the fixed revision budget (2 of 2).
- Shadow verification does not predict physical control success.

## Reproducibility
- **Script:** `f035_eval.py`, sha256 `1352bdfc…`. It depends on the committed `f033_swift.py`, `f033_eval.py` and
  helpers.
- **Artifacts:**
  - `docs/f035/preflight/`: manifest and results.
  - `docs/f035/swift/`: manifest with contracts, planning message, model identity, context check, backend info, bounds,
    clearance, tolerances and hashes; results; `f035_analysis.json` (divergence report, both planning cycles with their
    messages, failed-action attribution, which is empty); `wrapper.json`; the pre-run journal.
- **Raw traces:** `traces/f035_preflight_v1` (3 files), `traces/f035_swift_v1` (17 files) and
  `traces/f035_swift_v1_wrapper.json` are gitignored and pinned by sha256 in `docs/f035/trace_manifest.json`.
