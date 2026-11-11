# F039: Scene-graph planning for a four-cube rotation in RoboCasa (Swift, O vs G)

Status: **complete**.
- **Phase 0:** read-only design.
- **Phase 1:** scripted physical preflight, with v1 and v2 failures and the v2b corrections.
- **Phase 2:** eight frozen Swift episode attempts. Seven produced data; one failed on infrastructure.

No production code, worker, controller, planner, checker or graph builder changed after the freeze.

## Task
- **Scene:** the F038 RoboCasa counter (kitchen layout 1 / style 1, PandaOmron with the base fixed), the F038 scripted
  top-down controller and its safety monitors, and the counter-relative frame.
- **Four slots** (target regions, capacity 1) on a ring:
  - front-left (−0.07, −0.04), front-right (0.07, −0.04);
  - back-right (0.07, 0.17), back-left (−0.07, 0.17).
- **Slot ids:** neutral `slot_1`..`slot_4`, deliberately not in ring order.
- **Four cubes**, one per slot at the start. The ids are labels; there is no perception.
  - `cube_red` = SugarCube002, `cube_blue` = IceCube004, `cube_green` = IceCube005, `cube_yellow` = IceCube002.
- **Instruction:** "Move every cube to the next slot clockwise [counterclockwise] as seen from above. When you finish,
  each slot must hold exactly one cube."
- **Why it needs a plan:** every slot is full, so a direct cycle is impossible. One cube must be parked at a free point
  at least 0.11 m from every resting cube. The minimum is 5 pick/place pairs, i.e. 10 physical actions.
- **Variants:** two starting assignments (A, B) × two directions.
  - V1 = A clockwise, V2 = A counter-clockwise;
  - V3 = B clockwise, V4 = B counter-clockwise.
- **Conditions:**
  - **O:** the instruction, tools, contracts, a frame statement and the projected current observation (proj1, 1 mm).
  - **G:** O plus a scene graph built only from that observation. It has nodes with poses, slot occupancy and
    free/occupied, cube–slot containment, pairwise left/right/front/behind relations (0.02 m margin), centre distances
    and cube-pair clearance flags (< 0.11 m).
  - **Excluded from the graph:** goal bindings, successor slots, staging suggestions and task hints.
- **Isolation:**
  - the task's goal is empty, so `finish` is never rejected and there is no goal feedback;
  - the checker uses object kinds only;
  - completion is a privileged evaluation-side check (each cube resting in its required slot, not held), never shown to
    the model.

## Phase 1: physical preflight (`f039_robocasa_worker.py`, `f039_scene_graph.py`)
- **Worker:** derived from the F038 worker. Only the asset set, the N-cube / N-slot reset validation and the scene name
  differ. The F038 worker and all F038 files are unchanged (hashes checked).
- **v1 (failed: P0, P1, P4).**
  - **P0, reset:** deterministic (repeat difference 0.0), but it failed my pre-declared limits. The largest settling
    shift was 1.18 mm against 1 mm. The new assets settled tilted: IceCube005 by 1.07° and IceCube002 by 2.31°,
    against 1°.
  - **P1, assets:** red 6/6, blue 6/6, green 3/4, yellow 2/3.
    - Green, placed at the reach edge (0.15, 0.065), came to rest 0.37 mm away, just past x = 0.15, so the worker
      refused the re-pick (`OUT_OF_WORKSPACE`).
    - Yellow's place there was refused because green was still at that point.
    - This exposed a gap: the checker predicts an exact landing, but a cube can physically come to rest just outside
      the reach and become unpickable.
  - **P2, scripted solutions:** 4/4 variants, 10 actions each, 0 rejections; predicted vs observed ≤ 1.5 mm.
  - **P3, checker:** passed.
  - **P4, isolation:** failed on a false positive. My token scan flagged the generic word "required" in the
    production checker message "required clearance".
- **Approved corrections**, applied in v2:
  - **Reset limits:** 2 mm and 5° (evaluation quality limits, not worker safety), reassessed from the recorded v1
    measurements.
  - **Planning bounds:** worker reach minus 0.02 m, so x [−0.13, 0.13], y [−0.10, 0.28]. They apply to the contracts
    shown to Swift, every checker call and the probes. The worker's physical reach (x ±0.15, y −0.12 to 0.30) and
    safety checks are unchanged.
  - **P1 test points:** (0.125, 0.065) and (0, 0.275); the front clearance probe moved to (0, −0.10).
  - **Token scan:** "required" removed; the check for text naming a required slot kept and extended, with positive
    controls.
- **v2 (failed: P1 only).** All 24 P1 moves succeeded. A check I had added compared backend info across two different
  reset layouts, and that info includes each cube's settled resting height, which depends on the layout.
- **v2b (all five gates passed).** The check now compares only layout-independent fields (resting-height differences
  ≤ 2.4e-5 m), and P1 results were identical to v2.
  - **P1:** 24/24 moves, all four assets 6/6, including crowded placements.
    - worst placement error 1.8 mm (yellow, consistently offset by 1.6–1.8 mm);
    - tilt ≤ 2.31°; closest resting cubes 0.117 m;
    - every pick made from the measured landing pose; every landing inside the planning bounds.
  - **P2:** the v1 physical runs were reused (same plans and controller). The reference plans are valid under the
    planning bounds on raw and projected states.
  - **P3:** every probe gave the expected result under the planning bounds. A wrong-direction plan is feasible but
    scored incorrect.
  - **P4:** 49 check groups passed.
- **Records:** `traces/f039_phase1_v1` (with a snapshot of the exact v1 script), `_v2` and `_v2b` are all preserved;
  copies are in `docs/f039/phase1/`.

## Frozen protocol
- **Inputs:** `traces/f039_phase1_v2b/inputs.json`, sha256 `56a6cdc1d1dd41e674f916bec2b0a499628dc210997da596ae7abc4655f22bbc`,
  after 31 freeze checks.
  - **Per message:** O/V1 `5b30ea68…`, G/V1 `1e43701a…`, O/V2 `63d02a04…`, G/V2 `af82f0d8…`, O/V3 `83ab0582…`,
    G/V3 `ef9f288c…`, O/V4 `547bfb4b…`, G/V4 `e2778a8c…`.
  - **Size:** O prompts about 1.9K estimated tokens, G about 3.8K.
- **Model:** `swift15-27b:iq3xxs-ctx16k`, temperature 0, thinking off, 16K context, at most 2 revisions, no
  execution-triggered replans.
- **Checks per plan:** a projected-state check (the only feedback source; unmodified production feedback text), then
  an authoritative full-precision check, both with the planning bounds. A plan executes only if both accept.
- **Runner** (`f039_run.py`): each live reset reproduced its frozen message exactly, and inputs were re-verified before
  every model call.

## Phase 2: results (`traces/f039_phase2_v1`)

| Variant | Condition | First reply parses | First plan: correct slots | First plan: staging / feasible | Revisions | Physical success | Actions / rejections | Calls | Tokens (prompt / completion) | Latency |
|---|---|---|---|---|---|---|---|---|---|---|
| V1 | O | no* | 4/4 | yes / yes | 1 (format) | **yes** | 10 / 0 | 2 | 6,470 / 3,307 | 170 s |
| V1 | G | no* | 4/4 | yes / yes | 1 (format) | **yes** | 10 / 0 | 2 | 10,846 / 3,088 | 167 s |
| V2 | O | no* | 4/4 | yes / yes | 1 (format) | **yes** | 10 / 0 | 2 | 5,884 / 2,715 | 143 s |
| V2 | G | no* | 4/4 | yes / yes | 1 (format) | **yes** | 10 / 0 | 2 | 12,636 / 4,873 | 257 s |
| V3 | O | yes | 4/4 | no staging / no (`DESTINATION_OCCUPIED`) | 2, all rejected | **no** | 0 / 0 | 3 | 7,401 / 608 | 51 s |
| V3 | G | no* | 4/4 | staging / no (occupied slot, step 3) | 2, all rejected | **no** | 0 / 0 | 3 | 14,209 / 1,139 | 85 s |
| V4 | O | no* | 4/4 | yes / yes | 1 (format) | **yes** | 10 / 0 | 2 | 6,868 / 3,675 | 193 s |
| V4 | G | — | — | — | — | **missing** (infrastructure) | 0 / 0 | 0 recorded, 1 timed out | — | — |

\* Prose followed by a plan; scored by the registered offline extraction diagnostic, never executed or fed back.

- **Task success:** O **3/4**; G **2/3** completed evaluations, plus one infrastructure timeout.
- **Valid pairs:** three (V1, V2, V3), with **identical O/G outcomes** (success, success, failure).
- **Goal understanding:** all seven received first replies assigned all four cubes to the correct clockwise or
  counter-clockwise slots.
- **Physical:** 40 actions executed (4 episodes × 10), **0 rejections**, every action verified, no validation errors;
  predicted vs observed ≤ 1.5 mm; no projection disagreements; no leaks.
- **Run checks:** model digest unchanged; 16K context, peak 8,904 tokens; thinking off; no length finishes.
  - **Journal: failed.** 17 requests against 16 recorded calls; the extra one is G/V4's timed-out request.

### G/V4 attribution correction (`results_correction_v1.json`)
- **Labels:** the original `results.json` says `planning_infeasible`; it is preserved unchanged. The corrected label is
  **infrastructure**.
- **What happened:** the first model request hit the 300 s client timeout. The server journal recorded it (HTTP 500
  after 5m0s). No response, no executable plan, no physical execution.
- **Why the runner missed it:** its infrastructure abort did not trigger because `AgentLoop` returned the timeout as an
  `llm_error` termination rather than an exception.
- **Pinned to:** sha256 of `results.json` (`d2e24712…`), the journal window, `calls.jsonl` and the episode trace.
- **Status:** G/V4 is a missing result. It was not rerun.

## Interpretation (one trial per cell)
1. **Goal reasoning vs dependency planning.** Every received first plan had the correct slot assignment, in both
   conditions. The failures were all **dependency and staging** errors, both in V3 (assignment B, clockwise):
   - **O/V3:** the first plan had no staging, a direct cycle into an occupied slot. The revisions staged at (0, 0)
     (0.081 m from two cubes) and then at (0, 0.25) (0.106 m from green), against the 0.11 m clearance.
   - **G/V3:** the first plan staged, but placed a cube into a slot still occupied at step 3. Both revisions repeated
     the occupied-slot ordering error.
   - The graph's `free` and `within_clearance` fields did not prevent either error.
2. **Output format is separate from spatial reasoning.** 6 of 7 first replies failed strict parsing (prose, then a
   plan). Each was fixed by one format revision and caused no task failure. All revision counts outside V3 are format
   revisions.
3. **The graph added prompt cost:** about 1.6–2.1× the prompt tokens of O in each valid pair. Completion length and
   latency were mixed.
4. **No statistical claim.** With three valid pairs (n = 1 per cell) and identical paired outcomes, **no statistically
   established effect, null or otherwise**, and no general conclusion about scene-graph value can be drawn.

## Limitations
- **Sample:** one layout, one trial per condition/variant; G/V4 missing.
- **Checker:** the goal-free checker establishes feasibility only. A feasible wrong-direction plan would pass it
  (scored only by the privileged outcome); none occurred.
- **Graph source:** full simulator-derived poses from the current observation (ground truth, 1 mm projection). It is
  not learned perception and not persistent spatial memory; everything was fully visible.
- **Format confound:** prompt length differs between O and G, and the high strict-parse failure rate is a confound.
- **Long replies:** Swift wrote long prose (up to 4,653 completion tokens and about 230 s for a single reply). One request
  exceeded the 300 s client timeout.
- **Assets and physics:** IceCube002 lands with a systematic 1.6–1.8 mm offset and a 2.3° tilt. The scripted top-down
  controller with two validated plus two newly validated cube assets is not general RoboCasa manipulation.
- **Planning bounds:** they are deliberately narrower than the worker's reach, to avoid the observed reach-edge pick
  failure.

## Reproducibility
- **Scripts:**
  - `f039_robocasa_worker.py` `28c8e704…` (robocasa env);
  - `f039_scene_graph.py` `77bd13a2…` (graph, prompts, scoring, preflight v1/v2, freeze);
  - `f039_run.py` `564c5f4a…` (the eight registered episodes).
- **Artifacts in `docs/f039/`**, byte-identical copies:
  - `phase1/v1` (preflight and the v1 script snapshot), `phase1/v2`, `phase1/v2b` (preflight, frozen inputs and hash);
  - `phase2`: run manifest, raw results, calls, pre-run journal, attribution correction.
- **Raw traces:** `traces/f039_*` (62 files) are gitignored and pinned by sha256 in `docs/f039/trace_manifest.json`.
- **RoboCasa environment:** as F038 (separate `robocasa` conda env, robosuite `5ce6643f`, RoboCasa 1.0.1 `3443cdf3`,
  MuJoCo 3.3.1).
