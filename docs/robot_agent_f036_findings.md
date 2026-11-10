# F036: Reactive vs verified-plan Swift on six paired Robosuite scenarios

Status: **complete**. Six registered scenarios, each run once per architecture, deterministic, Robosuite `two_cube`
scene.

## Frozen protocol (`docs/f036/matrix.json`, sha256 `3f67d73c…`, frozen before inference)
| ID | Layout | Seed | Disturbance | Minimum physical actions |
|---|---|---|---|---|
| N-CLEAR-1 | F017 A1s1 | 1 | – | 4 |
| N-CLEAR-2 | F017 A3 (shifted) | 3 | – | 4 |
| N-SWAP-1 | F017 A2s0 | 0 | – | 6 |
| N-SWAP-2 | F017 A4 (shifted) | 4 | – | 6 |
| D-PRE | CLEAR0 | 0 | red moved to (−0.05, −0.08) at the start of the first execute call that picks red (F017 C1 / F034 semantics) | 5 |
| D-POST | CLEAR0 | 2 | after a successful place leaves blue resting in parking, blue moved to (−0.05, −0.08) at the start of the next execute call not involving blue (F035 semantics) | 6 |

- **Goals and instruction:** red→target and blue→parking in every scenario. Both arms get the frozen F011c instruction,
  "Put the red cube in the target region and the blue cube in the parking region." This corrects the empty instruction
  of F033–F035; see their correction notes.
- **Disturbance alignment is semantic, not by execute index.** An evaluation-side `RobosuiteEnv` subclass
  (`SemanticDisturbanceEnv` in `f036_eval.py`) schedules the existing test-only worker hook for the current execute call
  when the registered event occurs. It checks the move with the worker's own validity rules first; an invalid or missing
  event would count as an alignment failure. No production change.
- **Scripted preflight, all 6 passed:** each scenario reached its minimum with 0 rejections. For D-PRE and D-POST, a
  reactive-style scripted run with an extra refused call fired the same event on the same action with the same move, at
  execute index 3 against 2.

**Model configuration, identical for both arms:**
- **Model:** `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`, which is base `0cba1eee…` plus `num_ctx 16384`.
- **Request:** temperature 0, thinking off (verified), P-call isolation; any `length` finish aborts.
- **Context:** a load-only check showed 16K before inference; all 82 model starts used 16,384, with peak 10,074 tokens,
  0 truncations and no `length` finishes.
- **Contracts:** the F033 Robosuite contracts, sha256 `9270f9b5…`.
- **Execution checks:** the same worker, skill validation, F010 grounding, `verify` and `goal_check`.

**Arms:**
| Arm | What runs |
|---|---|
| **R, reactive** | Production `AgentLoop`, `SYSTEM_PROMPT` and tools; the contracts appended to the task message; Swift selects every tool call. Budgets: 20 turns, 8 failures, 2 retries. |
| **V, verified plan** | `f033_swift.RobosuiteSource`: the F029 planning message with the contracts after the tool list; the physical checker (reach plus 0.11 m clearance). Closed-loop `PlanFollower` with `PHYSICAL_TOLERANCES`. At most 2 revisions per planning cycle and 1 execution-triggered replan; unverified plans are never executed. |

**Integrity checks, all passed:**
- the Ollama journal matched every call, with no foreign requests;
- the model digest was unchanged;
- no isolation violations;
- source unchanged (frozen hashes, re-checked at close);
- no abort.

## Results (deterministic single episodes)
| Scenario | Arm | Success | Physical attempts / min | Model-caused rejections | Disturbance-induced failures | LLM calls | Tokens (prompt / completion) | Model latency | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| N-CLEAR-1 | R | yes | 8 / 4 | 2 | – | 10 | 30,933 / 645 | 115.5 s | 128.3 s |
| | V | yes | 4 / 4 | 0 | – | 2 | 3,070 / 176 | 21.0 s | 30.3 s |
| N-CLEAR-2 | R | yes | 4 / 4 | 0 | – | 6 | 13,587 / 606 | 72.3 s | 82.5 s |
| | V | yes | 4 / 4 | 0 | – | 2 | 3,077 / 176 | 21.2 s | 30.8 s |
| N-SWAP-1 | R | yes | 9 / 6 | 1 | – | 11 | 37,563 / 915 | 138.5 s | 154.2 s |
| | V | yes | 6 / 6 | 0 | – | 3 | 5,317 / 311 | 34.0 s | 47.4 s |
| N-SWAP-2 | R | yes | 6 / 6 | 0 | – | 8 | 22,562 / 875 | 104.6 s | 118.7 s |
| | V | yes | 6 / 6 | 0 | – | 3 | 5,344 / 311 | 33.9 s | 47.7 s |
| D-PRE | R | **no** (`failure_budget`) | 17 / 5 | 5 (plus 2 rejected `finish`) | 1 | 20 | 109,226 / 1,033 | 277.4 s | 296.2 s |
| | V | yes | 7 / 5 | 0 | 1 | 3 | 4,463 / 264 | 32.1 s | 44.9 s |
| D-POST | R | yes | 9 / 6 | 1 | 0 | 11 | 37,361 / 962 | 139.6 s | 156.3 s |
| | V | yes | 6 / 6 | 0 | 0 | 3 | 4,477 / 250 | 30.1 s | 43.1 s |

**Aggregate** (`docs/f036/aggregate.json`, reviewed):
| | Reactive | Verified |
|---|---|---|
| Task completion | 5/6 | **6/6** |
| Physical attempts (minimum 31) | 53 | **33** |
| Model-caused physical rejections | 9 | **0** |
| LLM calls | 66 | **16** |
| Tokens, prompt / completion | 251,232 / 5,036 | 25,748 / 1,488 |
| Model latency | 847.9 s | 172.3 s |
| Episode wall time | 936.1 s | 244.3 s |

On the five scenarios both arms completed:
- physical attempts 36 (reactive) vs 26 (verified), against a minimum of 26;
- model-caused rejections 4 vs 0;
- LLM calls 46 vs 13.

## Corrected-goal findings (verified arm, with the instruction present)
- **0/6 initially valid plans.** Every first plan was the dependency-order error "red into target first", rejected
  with `DESTINATION_OCCUPIED`, blocker `cube_blue`. No goal-binding errors occurred once the goals were stated, unlike
  the empty-instruction F033–F035 episodes.
- **Successful bounded repairs in every case:**
  - CLEAR: 1 revision.
  - SWAP: 2 revisions. The first moved to the mirror-image order, blocked by `cube_red`; the second staged red at
    (0, 0).
  - Both execution-triggered replans (D-PRE and D-POST) verified on their first attempt.
- **D-PRE recovery had two unnecessary actions.** The disturbance was detected on the affected pick. The replan from
  the actual state (blue already in parking) re-picked and re-placed blue into parking before finishing: 7 attempts
  against a minimum of 5. The checker accepts this because it is valid, not because it is minimal.
- **D-POST:** a `STATE_DEVIATION` on the successful pick of red. The replan from the held-red state verified on its
  first attempt and executed at the minimum.

**Reactive arm:**
- N-CLEAR-1, N-SWAP-1 and D-POST each began with a refused place of red into the occupied target, then staged.
- In D-POST, Swift noticed the displaced blue and re-parked it.
- In D-PRE, the disturbance fired at the first action (red-first). The next action re-picked red at its new pose
  successfully, then the episode cycled cubes between target and parking until the failure budget ran out.

## Failure taxonomy
| Category | Reactive | Verified |
|---|---|---|
| Planning | 1 (D-PRE) | 0 |
| Verification | – | 0 |
| Physical control | 0 | 0 |
| Monitoring | – | 0 |
| Recovery | 0 | 0 |
| Infrastructure | 0 | 0 |

The automatic classifier labelled reactive D-PRE "recovery". On review it is "planning", because the disturbance was
handled on the next action; the reason is recorded in `aggregate.json`.

## Attribution: the improvement is not verification alone
The two architectures differ in more than plan verification:
1. **Planning granularity:** one full plan, against per-step tool selection.
2. **Prompt presentation:** the F029 planning message and plan format, with the contracts after the tool list, against
   the production system prompt with the contracts appended to the task message.
3. **Scripted against model-selected execution:** verified plans are replayed by `PlanFollower` with no per-step model
   calls. This accounts for much of the call, token and time difference.
4. **Shadow verification with bounded repair** before any motion.

F032's plan-only ablation, on the mock, separated item 4 from item 1. F036 does not separate any of them. The paired
comparison measures the combined architecture.

## Limitations
- One deterministic episode per scenario and architecture: these are counts, not rates.
- One layout family, two disturbance types, no carried-object or placing disturbance.
- The disturbance occurred at different points in the two arms' trajectories, although it was the same semantic event
  and move. In reactive D-PRE it fired at the first action, while blue was still in target.
- The minimums are hand-derived.
- Shadow verification does not predict physical control success.

## Reproducibility
- **Script:** `f036_eval.py`, sha256 `923f5755…`. It depends on the committed `f033_swift.py`, `f033_eval.py`,
  `f032_eval.py`, `f031_ctx16k.py`, `f030_eval.py`, `f029_eval.py` and helpers; their hashes are in the matrix.
- **Artifacts in `docs/f036/`:**
  - `matrix.json` and `matrix.sha256`: scenarios, solutions, instruction, contracts, budgets, model, source hashes and
    the preflight results;
  - `results.json`: every episode's actions, plans, cycles, metrics and provenance;
  - `aggregate.json`: aggregates and the reviewed taxonomy;
  - `preload_journal.log`.
- **Raw traces:** `traces/f036_v1` (193 files) is gitignored and pinned by sha256 in `docs/f036/trace_manifest.json`.
