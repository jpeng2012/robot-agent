# F027–F029: Feasibility queries, verified planning, closed-loop replanning

Status: all three **complete** as experimental milestones (mock backend, deterministic, Swift 27B).

Common settings:
- **Model:** `swift15-27b:iq3xxs`, digest `0cba1eee…`, served by Ollama 0.40.2.
- **Request:** temperature 0, thinking off (verified on every call), P-call isolation (each call starts on an unloaded model).
- **Task:** the frozen F025 nominal task ("Put the red cube in the delivery region."). Red is inside a closed box and
  blue occupies delivery.
- **What the model is given:** no staging guidance, ordering, or blocker identity.

Everything below is **opt-in**:
- `AgentLoop(feasibility_tool=False)` is the default.
- `plan_check` is a separate module that only evaluation scripts use.
- Default behaviour and earlier evaluations are unchanged.

## F027: read-only feasibility query
**Implementation:**
- `src/robot_agent/feasibility.py`: `check(state, args)` answers pick, place or open with:
  - `feasible`: whether another object blocks the action;
  - `executable_now`: whether the robot's own state also allows it right now;
  - `reasons` and `blockers`.
- It reuses the skill preconditions and `world.placement_conflict`, never moves anything, and never suggests a fix.
- `AgentLoop(feasibility_tool=True)` adds a `check_feasibility` tool. It is answered from `env.observe()` and never
  reaches the environment.
- Tests: `tests/test_feasibility.py`, 17 passed.

**Experiment:** one nominal episode, with the tool's purpose stated only in its description. Swift made **0
feasibility queries**, although the tool was offered in all 11 requests. Its trajectory was the same as F025 reactive:

| Success | Invalid actions | Order violations | Physical actions (minimum 5) | LLM calls | Wall time |
|---|---|---|---|---|---|
| yes | 2 | 1 | 9 | 11 | 112 s |

**Finding:** Swift did not use an optional lookup. This tests whether it chose to use the tool, not whether it could
act on the answer.

## F028: plan verification in a shadow environment
**Implementation:** `src/robot_agent/plan_check.py`.
- **Plan format:** strict JSON with `open`, `pick`, `place` (to a region or to x/y) and `finish` steps.
- **`check_plan`:** simulates the plan in a fresh, fault-free `MockTabletopEnv`. Each step goes through
  `validate_call`, the environment's own transitions and `verify`; `finish` is judged by `check_goal` against the
  task's goals.
- **At the first failure** it reports the code and detail, the reasons and blockers from `feasibility.check`, and
  the state before that step.
- **`feedback`:** the F011d wording plus `reasons` and `blockers`. It states facts only.

Tests: `tests/test_plan_check.py`, 29 passed:
- hand-written F025 plans;
- parity with real `AgentLoop` execution (same verdict, failed step, code and final state);
- the shadow environment never touches the live one.

**Result 1, the frozen run (`f028_eval.py`), with one revision allowed: FAILED.**

| Plan | Steps | First violation |
|---|---|---|
| v0 | open → pick red → place red in delivery → finish | step 2: `DESTINATION_OCCUPIED`, blocker `cube_blue` |
| v1 | open → pick red → **pick blue** → place blue (0.3, 0.3) → pick red → place red in delivery → finish | step 2: `ALREADY_HOLDING`, reason `gripper_full` |

The frozen F028 protocol ends here, invalid: 2 LLM calls, 2,251 prompt and 185 completion tokens, 20.4 s model latency.

**Result 2, a separately approved continuation (`f028_repair2.py`): one more revision, v2.**
- **Inputs:** Swift's exact v1 reply and the checker's feedback for v1.
- **v2 plan, VALID:** open → pick red → place red (0.3, 0.3) → pick blue → place blue (0.3, 0.4) → pick red → place
  red in delivery → finish. That is 7 physical actions against a minimum of 5. It cost 1,816 prompt and 156 completion
  tokens and 14.0 s.
- **Planning totals:** 3 calls and 34.4 s.
- This result goes **beyond the frozen one-revision budget** and must not be reported as the F028 protocol outcome.

**Result 3, scripted replay of v2 (`f028_execute.py`):**
- Run through the unchanged `AgentLoop` on the mock: success, 0 rejected actions, 7 physical actions.
- The final state matched the checker's prediction exactly.
- Replay is not autonomous action selection. Compared with F025 reactive (9 physical actions, 2 invalid, 11 calls,
  106 s), this is not a controlled timing comparison.

## F029: verified planning with closed-loop replanning
**Implementation:** minimal additions to `plan_check.py`.
- **`shadow_env(task, state)`:** builds the shadow environment from any actual state. It keeps what is held,
  containment, open flags, poses, the gripper pose and the clock. It refuses states it cannot reproduce exactly.
- **`check_plan`:** now starts from that shadow and also returns `predicted_states`.
- **`PlanFollower`:** the F028 scripted client, moved from the tests.
  - Static mode is unchanged.
  - The opt-in closed-loop mode stops on an unexpected failure, or on a returned state that differs from the
    prediction. It then observes and asks for a new plan from that state.
  - It stops the episode when no plan verifies or the replan budget is used up. There is **no** symbolic or reactive
    fallback.

Tests:
- `tests/test_replan.py`, 21 passed: state preservation, mid-episode checker/execution parity, deviation and failure
  triggers, budgets, and the no-fallback stop.
- `tests/test_plan_check_regression.py`, 18 passed: the current checker matches the frozen F028 checker byte for byte
  on all hand-written cases and Swift's three F028 plans, including the feedback text. The only addition is
  `predicted_states`.

**Protocol (`f029_eval.py`, frozen before inference, run once each in the registered order):**
- at most 2 revisions per planning cycle and at most 1 replan per episode;
- the F028 planning message (N1's is byte-identical to F028's);
- replan messages add one factual line about why the previous plan stopped.

| | N1 (F025 N1) | N2 (N1, box already open, F021 C2) | N3 (N1 plus closed crate, F021 C6) | D1 (F025 D1) |
|---|---|---|---|---|
| Initial plan valid | no | no | no | no |
| Revisions per cycle | 2 | 2, budget used up | 2 | 2, then 1 |
| Verified plan obtained | yes | **no** | yes | yes, yes |
| Task success | yes | **no** | yes | yes |
| Unexpected execution failures | 0 | – | 0 | 1 (the injected disturbance) |
| Disturbance recovered | – | – | – | **yes** |
| Invalid physical actions | 0 | 0 | 0 | 0 (plus 1 induced refusal) |
| Physical calls, actual / minimum | 7 / 5 | 0 / 4 | 7 / 5 | 12 / 10 |
| LLM calls | 3 | 3 | 3 | 5 |
| Tokens, prompt / completion | 4,067 / 341 | 4,028 / 302 | 4,517 / 341 | 6,418 / 538 |
| Wall time | 34.9 s | 33.7 s | 36.3 s | 57.5 s |

**Summary:**
- Task success **3/4**. Initially valid plans **0/4**.
- Verified plans: 3/4 initial planning cycles and 1/1 replan cycle.
- **0 model-caused invalid physical actions.**
- **N2 failed on the verification budget:**
  - v2 put blue on the spot where it had just put red (overlap, blocker red).
  - The episode stopped with **no physical action and no fallback execution**.
- **N1 reproduced F028 exactly:** the same three plans and the same token counts.
- **D1 recovered:**
  - The disturbance caused the final place into delivery to be refused.
  - The follower replanned from the actual state: red held, blue back in delivery, box open.
  - The replan's first attempt placed blue while holding red (`PLACE_NOT_HELD`); its revision was valid and succeeded.
- **Comparison with F025 reactive** (autonomous action selection, so not a controlled comparison):
  - N1: 9 physical actions, 2 invalid, 11 calls, 106 s.
  - D1: 14 physical actions, 2 invalid, 16 calls, 166 s.

## Findings across F027–F029
1. Swift did not anticipate constraints from information it had to look up or interpret (F025–F027). It did use
   explicit feedback about its own proposed actions (F028–F029).
2. Checking plans in a shadow environment moved every constraint failure from execution to planning. The live
   environment saw no model-caused rejection, and replanning from the actual state handled the injected disturbance.
3. Swift's planning remains the bottleneck: no first plan was valid (0/4), every repair used the "put red down first"
   pattern (2 actions over the minimum), and a repeated overlap error used up the N2 budget.

## Limitations
- One deterministic run per condition, one mock layout family, hand-derived minimums.
- The checker uses mock behaviour, so a passing check is a prediction, not proof of success on Robosuite.
- The F028 second revision and the F029 two-revision budget were chosen after F028's result.
- Plan replay is not autonomous tool selection.
- No Robosuite run, and only one kind of disturbance.

## Reproducibility
- **Scripts:**
  - `f027_eval.py`;
  - `f028_eval.py`, `f028_repair2.py`, `f028_execute.py`;
  - `f029_eval.py`;
  - plus the already committed helpers `f011c_eval.py`, `f021_eval.py`, `f024_harness.py`, `f025_eval.py`,
    `f026_schema.py`.
- **Artifacts:**
  - `docs/f027/`: manifest and results.
  - `docs/f028/`: frozen manifest and results; `repair2/` and `execute/` results; `frozen_src/`, the F028 checker
    and tests, sha256 `928697f2…`.
  - `docs/f029/`: manifest with dry run, results, initial planning messages.
- **Raw traces:** gitignored, every file pinned by sha256 in each `docs/f02x/trace_manifest.json`:
  - `traces/f027_v1`: 27 files;
  - `traces/f028_v1`: 17 files;
  - `traces/f029_v1`: 43 files.
- **Compatibility:** the F028 scripts pin the F028 `plan_check.py` hash, so they refuse to run against the F029
  version. Use `docs/f028/frozen_src/plan_check.py`. Its behaviour equals the current checker, which
  `tests/test_plan_check_regression.py` verifies.
