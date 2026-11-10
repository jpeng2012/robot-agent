# F032: Planning vs plan-verification ablation (three-cube dependency chain)

Status: **complete**. Three conditions, one registered deterministic episode each, mock backend.

## Task (frozen before inference; no source changes)
- **Layout:** `cube_blue` rests in `target` (0.05, 0.30) and `cube_green` in `parking` (−0.25, 0.30). `storage`
  (0.30, −0.30) is free, and `cube_red` rests outside every region at (0.10, −0.20).
- **Goals:** red→target, blue→parking, green→storage.
- **Instruction:** "Put the red cube in the target region, the blue cube in the parking region and the green cube in
  the storage region." This mentions the goals in the reverse of the dependency order, with no hint.
- **Dependency structure:** a transitive chain of **depth 2**. Red needs blue out of target, and blue needs green out
  of parking. It differs from F025, a single obstruction of depth 1, and from F031, a two-cube cycle that needs a
  staging move.
- **Hand-written validation:**
  - Of the six direct orderings, only green → blue → red is valid. It takes 6 actions with no staging, which is the
    minimum, since every cube must move once.
  - It runs through `AgentLoop` to goal met in 6 actions.
  - Scripted dry runs of all three arms passed.

## Conditions
| Arm | What runs |
|---|---|
| **A: reactive** | Production `AgentLoop`, `SYSTEM_PROMPT` and tools. The F030 action contracts are appended to the task message (the system prompt is not modified). Swift selects every tool call autonomously. |
| **B: plan only** | One planning call: the F030 planning message with contracts and plan format. The plan is executed as written by the static `PlanFollower` (scripted replay) through `AgentLoop` with normal validation. Execution stops at the first failure, with no fallback. |
| **C: verified plan** | **B's initial plan, reused byte-for-byte** (the request is asserted identical; no new call). It is checked by `plan_check`, the first failure is fed back, and at most **2 revisions** are allowed. Only a verified plan is executed, as scripted replay, with F029 budgets. |

**Frozen settings, common to all arms:**
- **Model:** `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`. It is base `swift15-27b:iq3xxs` (`0cba1eee…`, weights
  `sha256-86969b8b…`) plus `PARAMETER num_ctx 16384`; the template, renderer, parser and model info are identical.
- **Request:** temperature 0, thinking off (verified), P-call isolation.
- **Budgets:** `AgentLoop` 20/8/2.
- **Stop rule:** any `length` finish aborts the episode.
- **Contracts:** sha256 `e9d211b4…`.
- **Planning message:** sha256 `f55bd9fe…`.

**Effective context:**
- A load-only check before inference showed `-c 16384` and `n_ctx = 16384`.
- During the run, all 14 server starts used 16,384, with peak use of 6,044 tokens, 0 truncations and no `length`
  finishes.

## Results (observed deterministic counts, n = 1 per arm)
| | A: reactive | B: plan only | C: verified plan |
|---|---|---|---|
| Task completed | yes | **no** | **yes** |
| Initial plan valid | – | no | no (the same plan as B) |
| Valid repair produced | – | – | yes, after 2 revisions |
| Rejected physical attempts | 1 | 1 | **0** |
| Physical action attempts / minimum | 9 / 6 | 2 / 6 | **6 / 6** |
| Termination | goal met | stopped after the first refusal | goal met |
| LLM calls | 11 | 1 | 2 new (3 including B's shared plan) |
| Tokens, prompt / completion | 39,373 / 1,224 | 1,438 / 126 | 4,663 / 252 new (6,101 / 378 including B's) |
| Model latency / wall time | 158.1 s / 160.3 s | 12.4 s / 12.6 s | 26.6 s / 27.1 s new (about 39.4 s including B's call) |

- **A, autonomous tool selection:**
  1. Swift moved blue first, and the place into parking was refused because green was there.
  2. It staged blue at (0, 0).
  3. It moved green to storage, then blue to parking.
  4. It moved red to target, and the goal was met.

  That is 9 attempts, 1 rejection and 3 extra actions.
- **B, scripted replay of the model's plan:** the plan followed mention order (red, blue, green). Red's place into
  target was refused because blue was there, so execution stopped after 2 physical attempts.
- **C, the incremental repair sequence:**
  - **v0** (B's plan): step 1 rejected, `DESTINATION_OCCUPIED`, **blocked by blue**.
  - **v1:** blue first. Step 1 rejected, **blocked by green**.
  - **v2:** green → blue → red, which **resolves the chain**. It is valid, needs no staging, and was executed with 0
    rejections.

  Each revision fixed exactly the blocker the feedback named, one link of the chain per revision.

**Run checks, all passed:**
- the Ollama journal matched the 14 calls, with no foreign requests;
- thinking off and the model digest unchanged;
- no isolation violations;
- B and C shared a byte-identical initial plan;
- source files unchanged and no harness errors.

## Findings
1. **Plan-only failed from its initial plan. Verified-plan, starting from the identical plan, succeeded** after two
   validator-guided revisions. It reached the six-action minimum with no rejected physical action.
2. **Reactive control succeeded** but needed 9 action attempts, including one rejection, and 11 LLM calls.
3. **Attribution:**
   - **Verification combined with repair, not verification alone.** B against C isolates the *combined* effect of
     predictive verification plus feedback-driven repair. Verification without repair would only have refused B's
     plan; it would not have completed the task.
   - **Scripted replay against autonomous selection.** B and C execute plans by scripted replay with no per-step model
     calls. A selects every action autonomously, so the call counts and wall times are not a controlled comparison of
     inference speed.
   - **Single observations, not performance rates.** These are deterministic single-episode counts on one layout, not
     estimates of general performance.
4. **A possible scaling limitation: dependency depth against the revision budget.** Repair resolved one dependency
   per revision (depth 2 needed 2 revisions). If that pattern holds, a chain deeper than the revision budget (2 per
   planning cycle) would use up the budget before a valid plan is reached. This is not yet tested.

## Limitations
- n = 1 per arm, one layout, mock only, hand-derived minimum.
- A receives the contracts in its task message, and B and C in the planning message.
- The model tag is derived for the context size, so its tag and manifest digest differ from the base model.
- The `--context-shift` flag stayed enabled; it never triggered.
- No ablation of the contracts or the plan format.

## Reproducibility
- **Script:** `f032_eval.py`, sha256 `fab5073b…`. It depends on the committed `f029_eval.py`, `f030_eval.py`,
  `f031_eval.py`, `f031_ctx16k.py` and helpers.
- **Artifacts in `docs/f032/`:**
  - `manifest.json`: task, dependency structure, instructions, the planning message, the hand-written solution,
    validation, model identity, the context check, budgets and source hashes;
  - `results.json`;
  - `preload_journal.log`.
- **Raw traces:** `traces/f032_v1` (40 files) is gitignored and pinned by sha256 in `docs/f032/trace_manifest.json`.
