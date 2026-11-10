# F030: Action-contract-aware planning

Status: **complete** (four pre-registered deterministic episodes, mock backend, compared against F029).

## Intervention
One block of general action contracts is inserted after the tool list in every planning message, initial and replan.
It covers `open`, `pick` and `place` (requires and effects) plus the resource rules (gripper capacity, region capacity
and membership, cube overlap, containment).
- **Derived from:** `skills._open_pre`, `_pick_pre`, `_place_pre`, `world.placement_conflict`, `validate_call` and
  `MockTabletopEnv._open`, `_pick` and `_place`.
- **Checked against the code** before inference: 17 clauses, all true (`docs/f030/manifest.json`,
  `contract_validation`). Two boundary checks first failed because of float rounding at the exact edge, so they were
  changed to probe 1 mm past each boundary. The contract text was unchanged, and no model had been called.
- **Frozen:** the contract text, sha256 `e9d211b4…`, is in the manifest. Each planning message is checked to differ
  from F029's by exactly this block.
- **What it leaves out:** no task-specific plan, blocker identity, or staging order.

Everything else is identical to F029:
- the episodes N1, N2, N3 and D1, with the same tasks and disturbance;
- Swift 27B (`swift15-27b:iq3xxs`, digest `0cba1eee…`), temperature 0, thinking off, P-call isolation;
- the checker and its feedback;
- at most 2 revisions per planning cycle and at most 1 replan;
- the `AgentLoop` budgets and the `PlanFollower`.

`f030_eval.py` reuses the unchanged `f029_eval.py`, swapping the planning-message function in memory only.

## Results (each episode run once, in the registered order)
| | F029 N1 | F030 N1 | F029 N2 | F030 N2 | F029 N3 | F030 N3 | F029 D1 | F030 D1 |
|---|---|---|---|---|---|---|---|---|
| Initial plan valid | no | no | no | no | no | no | no | no |
| Revisions per planning cycle | 2 | 2 | 2 (budget used up) | 1 | 2 | 2 | 2, 1 | 2, 1 |
| Task success | yes | yes | **no** | **yes** | yes | yes | yes | yes |
| Physical calls, actual / minimum | 7 / 5 | 7 / 5 | 0 / 4 | **4 / 4** | 7 / 5 | **5 / 5** | 12 / 10 | 12 / 10 |
| Model-caused invalid physical actions | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Disturbance recovered | | | | | | | yes | yes |
| LLM calls | 3 | 3 | 3 | 2 | 3 | 3 | 5 | 5 |
| Tokens, prompt / completion | 4,067 / 341 | 5,123 / 341 | 4,028 / 302 | 2,942 / 145 | 4,517 / 341 | 5,573 / 294 | 6,418 / 538 | 8,214 / 868 |
| Wall time | 34.9 s | 36.4 s | 33.7 s | 20.0 s | 36.3 s | 35.3 s | 57.5 s | 74.8 s |

| Summary | F029 | F030 |
|---|---|---|
| Initial-plan validity | 0/4 | 0/4 |
| Task success | 3/4 | 4/4 |
| Episodes at the minimum action count | 0/4 | 2/4 (N2, N3) |
| Model-caused invalid physical actions | 0 | 0 |
| LLM calls | 14 | 13 |
| Tokens, prompt / completion | 19,030 / 1,522 | 21,852 / 1,648 |
| Total wall time | 162 s | 166 s |

**Plan diagnostics:**
- **Initial plans:** every episode's was the same naive plan as in F029, delivering red without moving blue.
- **Occupant moved before delivery:** 0/4 initial plans in both conditions; 4/4 first revisions in both, after the
  checker named the blocker.
- **Pick while already holding, in the first revision:** F030 3/4, F029 4/4.
- **D1 formatting failure:**
  - The first reply in F030 D1's replan cycle was prose followed by JSON, so it was rejected as `json_invalid`.
  - This is the first format failure in the F028–F030 series.
  - It cost one revision, though the revision was valid and recovery succeeded.
  - The replan was also longer: D1 used 8,214 / 868 tokens and 74.8 s, against 6,418 / 538 and 57.5 s in F029.

**Run checks, all passed:**
- the Ollama journal matched the 13 calls, with 0 truncations;
- thinking off and the model digest unchanged;
- no isolation violations or tool calls;
- source files unchanged;
- the contracts were present in every planning request.

## Findings
1. **Explicit action contracts did not improve initial-plan generation.** Initial plans were 0/4 valid and identical
   to F029's. Even with the capacity rule stated, the model did not anticipate the occupied destination. This answers
   the open question from F026: the rule stated alone, without the F025 staging remedy, does not help.
2. **They may have improved validator-guided repair:**
   - task success went from 3/4 to 4/4;
   - 2/4 episodes reached the minimum action count;
   - N2 was repaired in 1 revision instead of failing.
   
   The evidence is limited to four deterministic episodes, one per condition, so these differences are single
   observations, not rates.
3. **There are costs:** the prompt is about 15% longer per call, and the contracts appear to have prompted one
   prose-wrapped reply (D1), which increased inference cost there.

## Limitations
- n=1 per episode and condition, one mock layout family, hand-derived minimums.
- The contracts were tested against the mock's rules only.
- No contract variant, ablation or repeat was run.
- The F029 budgets and protocol were chosen after F028.

## Reproducibility
- **Script:** `f030_eval.py`, sha256 `aec7c911…`. It depends on the committed `f029_eval.py`, `f028_eval.py` and
  helpers.
- **Artifacts in `docs/f030/`:**
  - `manifest.json`: contracts, their sha256, the contract validation, the unchanged F029 settings, source hashes and
    the scripted dry run;
  - `initial_planning_messages.json`;
  - `results.json`.
- **Raw traces:** `traces/f030_v1` (41 files) is gitignored and pinned by sha256 in `docs/f030/trace_manifest.json`.
  The F029 raw traces were re-verified against their manifest after the run (43/43).
