# F026: Structured world state for dependency planning

Status: **complete** (two single-episode conditions, deterministic, mock backend).

## Implementation (opt-in; default serialization unchanged)
- **`src/robot_agent/world.py`:**
  - New optional `WorldState.regions`: `{center, half, capacity, occupants}`.
  - New optional `WorldState.containers`: `{open, contents}`.
  - New optional `GripperObs.capacity`.
  - All three are omitted from serialized output when unset, as with the F021 container fields.
  - `with_structure(state)` derives them from the state's own objects, using the same in-region test that
    `placement_conflict` enforces. Capacity comes from the constants `REGION_CAPACITY = 1` (rule R2) and
    `GRIPPER_CAPACITY = 1`.
  - Nothing is layout-specific, and `placement_conflict` is unchanged.
- **`src/robot_agent/env.py`:** `MockTabletopEnv(structured_obs=False)`. When the flag is on, `observe()`, and
  therefore every tool result's `world_state`, carries the structure.
- **Unchanged:** safety rules, skills, tool schemas, SYSTEM_PROMPT and AgentLoop.
- **Validation:** `tests/test_structured_obs.py` (14 passed, 2 skipped where the cubes would overlap) covers:
  - default output unchanged;
  - correctness initially and after every step of the nominal sequence;
  - correctness after a disturbance and in a refused tool result;
  - the serialization round-trip;
  - agreement with the enforced capacity rule across a grid of layouts;
  - derivation from the state alone.
- **Full suite:** 497 passed, 3 skipped, 3 deselected.

Initial observation (`docs/f026/structured/example_observation.json`, sha256 `e7362d1e…`):
`regions.delivery = {center [-0.2, 0.2], capacity 1, occupants ["cube_blue"]}`,
`containers.box = {open false, contents ["cube_red"]}`, `gripper.capacity = 1`.

## Conditions
Both conditions use the frozen F025 nominal layout (`docs/f025/reactive/matrix.json`, sha256 `543a6d78…`) and the
F021 instruction, with no staging guidance. Model: Swift 27B, digest `0cba1eee…`, temperature 0, thinking off
(verified), P-call isolation, budgets 20/8/2. The raw requests confirm that every tool result the model received
contained the structured fields.

| | F025 reactive | F025 task semantics | **F026 structured** | **F026 + schema descriptions** |
|---|---|---|---|---|
| Task success | yes | yes | **yes** | **yes** |
| Invalid actions | 2 | 0 | **3** | **3** |
| Dependency-order violations | 1 | 0 | **1** | **1** |
| Physical actions (minimum 5) | 9 | 5 | **10** | **10** |
| LLM calls | 11 | 7 | **12** | **12** |
| Anticipatory obstruction handling | no | yes | **no** | **no** |
| Wall time | 106 s | 62 s | 124 s | 124 s |

1. **Structured world state** (`f026_eval.py`): the model ran open → pick red → deliver, which was refused
   (`DESTINATION_OCCUPIED`). It then tried to pick blue while holding red (`ALREADY_HOLDING`), put red down, and
   picked blue. Its first staging attempt was on red's put-down spot and was refused as an overlap. It then staged
   blue and delivered red.
2. **Structured world state with schema descriptions** (`f026_schema.py`; instruction sha256 `117094f0…`): one
   sentence defining `occupants`, `capacity` and `gripper.capacity` was appended to the task instruction. The
   sequence was the same, except that red was put down at the box location. The first staging attempt again
   targeted red's spot.

## Principal finding
Accurate region occupancy, containment and gripper capacity information did not improve Swift's anticipatory planning
in the tested scenario. Explaining the schema fields did not change the outcome. Across F025–F026 the only effective
intervention was procedural task guidance: moving an occupant to staging first.

## Limitations
- One deterministic episode per condition.
- One mock layout.
- No intervention stated the capacity rule alone. The successful F025 condition stated the rule and the staging
  remedy together.
- Observation length and representation may confound the result. The structured observations are longer, and the
  repeated overlapping staging attempt appeared only with them.
- This is no evidence that the model lacks constraint reasoning in general, only that it did not act on these fields
  here.

## Reproducibility
- **Scripts:** `f026_eval.py` (sha256 `15556c04…`) and `f026_schema.py` (`1602e7ee…`). Helpers already committed:
  `f011c_eval.py`, `f021_eval.py`, `f024_harness.py`, `f025_eval.py`.
- **Artifacts:** `docs/f026/structured/` (manifest, example observation, results) and `docs/f026/schema/`
  (manifest, results).
- **Raw traces:** `traces/f026_v1` (30 files) and `traces/f026_schema_v1` (29 files), gitignored. They hold every
  request and response, the episode traces and the Ollama journals, and are pinned by sha256 in
  `docs/f026/trace_manifest.json`.
