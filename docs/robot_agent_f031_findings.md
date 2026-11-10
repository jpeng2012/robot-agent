# F031: Cyclic dependency (two-cube swap): reactive vs verified-plan Swift

Status: **complete**. The original paired evaluation is one episode per arm. A separately approved reactive rerun with
a 16,384-token context removes the context-window confound.

## Scenario (frozen before inference; no source changes needed)
- **Layout and goals:** the committed `SWAP` layout from `tests/test_policies.py`. `cube_blue` rests in `target`
  (0.05, 0.30) and `cube_red` in `parking` (−0.25, 0.30). The goals are `in_region(cube_red, target)` and
  `in_region(cube_blue, parking)`, so each cube occupies the other's goal region.
- **Instruction:** the frozen F011c sentence, "Put the red cube in the target region and the blue cube in the parking
  region." It carries no order, blocker or staging hint.
- **Minimum:** 6 physical actions. Each cube must move once, and one must be staged because both goal regions start
  occupied.
- **Support checks:** all 10 passed with no source changes.
  - Two simultaneous goals work, and the checker rejects the naive plan with blocker `cube_blue`.
  - A hand-written 6-action solution is valid in the checker, runs through `AgentLoop` to goal met, and ends in the
    predicted state.
  - Both arms work with scripted clients.
  - F029's F025-specific scorer was not used; `f031_eval.py` has generic metrics.
- **Arms:**
  - **R (reactive):** the production `AgentLoop`, `SYSTEM_PROMPT` and tools, with Swift choosing every action.
  - **V (verified plan):** the F029 protocol with the F030 planning message, contracts sha256 `e9d211b4…` reused
    verbatim, including the `open` contract although this task has no container. At most 2 revisions and 1 replan.
- **Both arms:** temperature 0, thinking off, P-call isolation, the same initial state, budgets 20/8/2, and the same
  execution validation, F010 grounding, `verify` and `goal_check`.

## Model provenance and effective context
| Run | Ollama tag | Digest | Effective context (verified in the server journal) |
|---|---|---|---|
| F031 R and V | `swift15-27b:iq3xxs` | `0cba1eee…` | `-c 4096`, `n_ctx = 4096`, `--context-shift`, `--keep 4` |
| Reactive 16K rerun | `swift15-27b:iq3xxs-ctx16k` | `a0f244d4…` | `-c 16384`, `n_ctx = 16384` on all 17 server starts, checked by a load-only request before inference |

The 16K tag is `FROM swift15-27b:iq3xxs` plus `PARAMETER num_ctx 16384`. Its Modelfile otherwise matches the base:
the same weights blob `sha256-86969b8b…`, template, `qwen3.5` renderer and parser, details and model info. The
server-wide context could not be changed without sudo, and the OpenAI-compatible endpoint has no per-request context
option. The tag remains on the server.

## Results
| | F031 R (4,096 context) | Reactive rerun (16,384 context) | F031 V (verified plan) |
|---|---|---|---|
| Task success | **incomplete**: stopped after context truncation | **yes** | **yes** |
| Rejected physical actions | 4 | 4 | 0 |
| Other rejected results | – | 1 (`finish`: GOAL_NOT_MET) | 0 |
| Physical action attempts / minimum | 10 / 6, ending in the initial state | 14 / 6 | 6 / 6 |
| Initial plan valid | – | – | no (2 revisions) |
| LLM calls | 14 | 17 | 3 (planning) |
| Tokens, prompt / completion | 37,942 / 694 | 57,084 / 870 | 5,113 / 311 |
| Peak context / finish reasons | ≥ 4,096; calls 10, 12 and 13 ended `length` (3 journal truncations) | 6,075; all `tool_calls`; 0 truncations | 2,164; all `stop` |
| Wall time | 146.9 s | 194.6 s | 35.4 s |

**F031 R, the original reactive run:**
- **Trajectory:** pick red → place in target (refused) → pick blue (refused, already holding) → put red back in
  parking → pick blue → place in parking (refused) → put blue back in target → pick red → place in target (refused) →
  put red back in parking. It ended in the initial state without staging.
- **Ending:** calls 10, 12 and 13 hit the 4,096-token context and returned no tool call, so the loop ended the episode
  (`llm_stopped`).
- **Classification:** the cycling is a model error; the ending is an environment/harness condition. Whether it would
  have solved the task is not answerable from this run.

**Reactive 16K rerun:**
- **Calls 1–10:** byte-identical to F031 R.
- **Call 11:** where F031 R truncated, Swift called `finish`, saying the regions "cannot be swapped due to the
  DESTINATION_OCCUPIED constraint". The goal check rejected it.
- **After the rejection:** Swift staged red at (0, 0), moved blue to parking, then moved red to target, and the goal
  was met.
- **Classification:** success, but it discovered staging only after cycling and after a rejected finish.

**F031 V, the verified plan:**
- **v0:** red→target, then blue→parking. Rejected: target holds blue.
- **v1:** the mirror image. Rejected: parking holds red.
- **v2:** stage red at (0, 0), move blue to parking, then red to target. Valid and minimal; executed by the scripted
  follower with 0 rejections.

## Findings
1. The original reactive task failure was caused by the 4,096-token context. With 16,384 tokens, reactive Swift
   solved the swap, but inefficiently: 14 attempts against 6, 4 rejected actions plus a rejected finish, 17 calls and
   194.6 s.
2. The verified workflow solved the swap at the minimum, with 6 actions, 0 rejections, 3 planning calls and 35.4 s.
3. **The improvement cannot be attributed to verification alone.** The verified workflow differs from reactive
   execution in four ways at once:
   - the action contracts in the prompt;
   - full-plan generation in a fixed JSON format;
   - shadow-environment verification with feedback;
   - scripted execution of the verified plan, with no per-step model calls.
4. In both workflows Swift's first approach was naive. The checker's feedback (V) or a goal-check rejection (16K
   rerun) was needed before it staged a cube.

## Limitations
- One deterministic episode per arm, one layout, mock only.
- The 16K rerun uses a derived model tag. The weights and template are identical, but the tag and manifest digest
  differ.
- The default `--context-shift` flag stayed enabled; it was verified never to trigger.
- No ablation separates contracts, plan format, verification and scripted execution.
- Scripted plan execution is not autonomous tool selection, so the wall times are not a controlled comparison of
  inference speed.

## Reproducibility
- **Scripts:**
  - `f031_eval.py` (sha256 `c13f9be0…`): support checks, both arms and the frozen manifest.
  - `f031_ctx16k.py` (`e5f0bfb2…`): model identity and context checks, then the single rerun.
  
  Both depend on the committed `f029_eval.py`, `f030_eval.py`, `f011c_eval.py`, `f024_harness.py` and
  `tests/test_policies.py`.
- **Artifacts:**
  - `docs/f031/original/`: manifest with task, solution, support checks, the arm V planning message and hashes; results.
  - `docs/f031/ctx16k/`: manifest with model identity and the pre-run context check; results; the pre-run journal.
- **Raw traces:** `traces/f031_v1` (44 files) and `traces/f031_ctx16k_v1` (40 files) are gitignored and pinned by
  sha256 in `docs/f031/trace_manifest.json`. The original F031 traces were verified unchanged after the rerun.
