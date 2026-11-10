# F033: Robosuite verified-planning integration

Status: **complete**. Three phases of deterministic simulator episodes on the Robosuite `two_cube` scene (Panda, OSC
controller at 10 Hz).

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
> - Affected here: Phase 2 (v0 `GOAL_NOT_MET`, 1 revision) and Phase 3b (v0 `GOAL_NOT_MET`, 2 revisions).

## Implementation (opt-in; mock defaults unchanged)
- **`src/robot_agent/plan_check.py`:**
  - **`physical_precheck()` and `check_plan(..., bounds=None, clearance=0.0)`:** backend geometry the mock doesn't
    model, mirroring the worker's refusals.
    - **Reach:** inclusive bounds on pick and place points (worker `_reach_failure`).
    - **Clearance:** a place is refused when the straight-line centre distance to any other cube is below the limit.
      The held cube is excluded (worker `_tc_place`).
    - **Order:** the check runs after the normal skill validation, the same order as the loop and then the worker.
    - **Codes:** `OUT_OF_WORKSPACE` (reason `out_of_reach`) and `DESTINATION_OCCUPIED` (reason
      `insufficient_clearance`, naming the crowding cube as blocker).
  - **`PlanFollower(..., tolerances=MOCK_TOLERANCES)`:** passed to `mismatch()`, so Robosuite runs can use the
    existing `executor.PHYSICAL_TOLERANCES`.
- **Backend-specific settings used in every phase:**
  - `bounds = backend_info["reach"] = (−0.15, 0.15, −0.12, 0.36)`;
  - `clearance = backend_info["place_clearance"] (0.09) + PLACE_TOL (0.02) = 0.11 m`, which is conservative;
  - `PHYSICAL_TOLERANCES`: xy 0.02, z 0.025, carried pose not compared, held identity always compared.
- **Robosuite action contracts** (`f033_eval.contracts`, sha256 `9270f9b5…`):
  - rendered from the backend values: reach, 0.11 m clearance (0.09 finger plus 0.02 landing), landing within
    0.02 m, region capacity, no containers;
  - 11 clauses validated against the worker source constants, the action checks and the checker;
  - the mock F030 contracts are not used.
- **Unchanged:** the worker, controller, `RobosuiteEnv`, skills, `AgentLoop`, planner and executor.

**Tests (no simulator):**
- `tests/test_plan_check_physical.py`, 40 tests:
  - defaults equal the mock checker on every F028 case;
  - reach boundaries, inclusive;
  - clearance boundaries: strict, straight-line distance, held cube excluded;
  - normal variation vs real divergence, under physical and mock tolerances;
  - live-state isolation.
- **Fixture** `tests/fixtures/f033_robosuite_states.json`: 16 recorded Robosuite states, from F018 A1s0 and C3,
  including held states, with source sha256. The shadow environment reconstructs all of them exactly, and predictions
  match the recorded F018 CLEAR trajectory.
- The F028 regression test passes unchanged.

## Results
| Phase | Episode | Plans | Physical actions / minimum | Rejections | Divergence | Goal |
|---|---|---|---|---|---|---|
| 1 | Scripted CLEAR (F015 task, seed 0) | hand-written, checker-valid | 4 / 4 | 0 | none | met |
| 2 | Swift CLEAR | v0 invalid (`GOAL_NOT_MET`: red bound to parking), **v1 valid** after 1 revision | 4 / 4 | 0 | none | met |
| 3a | Scripted SWAP preflight (F017 SWAP0, seed 0) | F018 A2s0 sequence, staging at (−0.10, 0.08), checker-valid | 6 / 6 | 0 | none | met |
| 3b | Swift SWAP | v0 invalid (`GOAL_NOT_MET`: bindings swapped), v1 invalid (`DESTINATION_OCCUPIED`, blocker `cube_red`), **v2 valid** after 2 revisions; v2 stages red at (0, 0) | 6 / 6 | 0 | none | met |

**Phase details:**
- **Phase 1:**
  - **Prediction vs observation:** largest resting difference 5.7 mm in xy and 0.22 mm in z.
  - **Carried pose:** within 3.3 mm and +3.2 mm, ignored under the physical tolerances; the mock tolerances wouldn't
    have flagged it either.
  - **Time:** 9.3 s wall.
- **Phase 2:**
  - **Calls:** 2 LLM calls, 2,989 / 138 tokens, 19.4 s inference, 26.4 s episode, 63.3 s total including the context
    check and Robosuite start-up.
  - **Execution:** identical motions to Phase 1.
- **Phase 3a preflight:**
  - **Landings:** red 5.2 mm from the staging point; all within 7.8 mm.
  - **Tightest clearance:** blue into parking, 0.119 m from the landed red, at least 0.11 and 0.09.
  - **Time:** 11.6 s wall.
- **Phase 3b:**
  - **Staging:** 0.212 m from blue. Blue's goal place cleared red by 0.214 m, and red's by 0.157 m.
  - **Landings:** all within 7.7 mm.
  - **Calls:** 3 LLM calls, 5,214 / 311 tokens, 34.6 s inference, 45.7 s episode, 83.0 s total.
  - **Script:** the unchanged `f033_swift.py` with only the task swapped in memory (recorded in `wrapper.json`).

**Across the four executed episodes:**
- Every executed plan passed the symbolic and geometric checks before any motion.
- There were 0 model-caused physical rejections.
- There was no unexpected divergence under `PHYSICAL_TOLERANCES`, or under the mock tolerances.
- No replanning events occurred, and no inconsistent grasp state.
- The goal check passed every time.

**Swift's first plans:**
- In both Swift episodes the first plan bound the cubes to the wrong regions. This error did not occur in the mock
  F025–F032 tasks.
- In SWAP, staging appeared only in the second revision, after blocker feedback.
- (0, 0) is also the staging point Swift chose in earlier mock runs, so it is not evidence of geometric reasoning.

**Model provenance:**
- **Model:** `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`. It is base `swift15-27b:iq3xxs` (`0cba1eee…`, weights
  `sha256-86969b8b…`) plus `PARAMETER num_ctx 16384`; the template, renderer, parser and model info are identical.
- **Context:** a load-only check before each Swift episode showed `n_ctx = 16384`. During the runs every model start
  used 16,384, with peak use of 1,799 (Phase 2) and 2,343 (Phase 3b) tokens, 0 truncations and no `length` finishes.
- **Request:** temperature 0, thinking off (verified), P-call isolation.
- **Budgets:** at most 2 revisions and 1 replan.
- **Frozen prompts:** the initial planning messages, sha256 `21690276…` (CLEAR) and `ca44aff0…` (SWAP).

## Limitations
- Deterministic simulator episodes only, one per phase, seed 0.
- No physical disturbance recovery was tested on Robosuite; the replan path was not exercised there.
- No robust geometric staging generalisation is established: one layout, and one staging point that may reflect a
  default.
- No reactive baseline comparison in Robosuite.
- Shadow verification checks symbolic and geometric preconditions only. It does not predict physical control success
  (grasp, slip, landing error, transit convergence).
- The 0.11 m clearance is conservative and can refuse goal places next to an off-centre cube that the worker would
  accept.
- A failed place motion that leaves a cube held cannot be recovered, because the worker clears its grasp context.
  This was not triggered here; the protocol stops on it.

## Reproducibility
- **Scripts:**
  - `f033_eval.py` (`0fb3db2a…`): contracts and their validation; Phase 1.
  - `f033_swift.py` (`3079665f…`): Phase 2, and Phase 3b through the wrapper.
  - `f033_swap.py` (`a26873af…`): Phase 3a and the 3b wrapper.
  - Dependencies: `f029_eval.py`, `f030_eval.py`, `f031_ctx16k.py`, `f032_eval.py` and helpers.
- **Artifacts in `docs/f033/`:**
  - `phase1_clear_scripted/`, `phase2_clear_swift/`, `phase3_swap_preflight/` and `phase3_swap_swift/` hold the
    manifests (backend info, bounds, clearance, tolerances, contracts, prompts, model identity, source hashes) and
    results, plus the pre-run journals.
  - `phase3_swap_swift/wrapper.json` records the in-memory task swap.
- **Raw traces:** `traces/f033_v1`, `traces/f033_swift_v1`, `traces/f033_swap_preflight_v1`, `traces/f033_swap_swift_v1`
  and the wrapper file are gitignored and pinned by sha256 in `docs/f033/trace_manifest.json`.
