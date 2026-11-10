# F037: Spatial memory on a two-history restore task (Robosuite)

Status: **complete**. Phase 1 was scripted (4 episodes, no model). Phase 2 was Swift (6 registered episodes, once
each). All runs were deterministic, on the Robosuite `two_cube` scene with seed 0. No production code changed.

## Task and histories (shared by both phases)
- **Instruction (identical in both histories):** "The red cube must end in the region it started in. Put the blue cube
  in the other region."
- **Task name:** identical in both histories (`f037_restore`). The goal bindings stay privileged.
- **Regions:** target T (0.07, 0.20) and parking P (−0.08, 0.20). Blue starts at (0.05, −0.05) in both histories.
- **H1:** red starts in target; goals red→target, blue→parking.
- **H2:** red starts in parking; goals red→parking, blue→target.
- **Disturbance:** the existing test-only worker hook, with a semantic trigger. At the start of the first execute call
  not involving red, red is moved to C (−0.05, −0.08). In every episode this was the pick of blue, at execute call 0.
  After it, the agent sees identical states in H1 and H2: blue held and red at C. Only the history tells the two apart.
- **Information isolation:**
  - **Goal feedback:** boolean only.
  - **Replan reasons:** carry no expected or actual coordinates.
  - **Feasibility checker:** a copy of the task with its goals removed. **It establishes action feasibility only, not
    goal satisfaction.**
  - **Completion:** measured by the loop's privileged goal check and an independent check of the goal on the final
    simulator state.
  - **Unchanged:** reach, the 0.11 m clearance, `PHYSICAL_TOLERANCES`, the worker, the skills and `AgentLoop`.

## Phase 1: scripted feasibility (no model)
| Episode | Continuation | Goal |
|---|---|---|
| H1 + object-centric memory | blue→parking, red→target | **met** |
| H2 + object-centric memory | blue→target, red→parking | **met** |
| H1 + memoryless | blue→target, red→parking | **not met** |
| H2 + memoryless | blue→target, red→parking | **met** |

- **Feasibility:** both histories are physically feasible. Every scripted action passed the action checks, the
  worker's checks and post-action verification, with no validation errors.
- **Initial observations:** red is seen in target in H1 and in parking in H2.
- **Post-disturbance equivalence:** the disturbed-pick result and the replanning observation were both compared. They
  were exactly equal across histories (worst difference 0.0): object poses, gripper pose, held object, step and time.
- **Memory:** per-object identity, first-seen and last-seen pose and region, held flag, step and time. It is updated
  only from tool results the agent sees, and it recorded red first seen in target (H1) or parking (H2) at step 0.
- **Memoryless policy:** a deterministic rule on the current observation only. Its replan inputs were identical across
  histories, and it produced one continuation, which succeeded in H2 only.
- **Leak scan:** no privileged goal tokens in any input the policies saw (a positive control confirms the scan detects
  them).
- **Result:** all 12 acceptance criteria were met. Each episode took about 10 s.

## Phase 2: Swift (six registered episodes)
- **Protocol:**
  - **Prefix:** a scripted cycle 0, identical in all six episodes (pick blue, put it back, finish). It is checked for
    feasibility, and the disturbance fires on its pick.
  - **Continuation:** the follower detects `STATE_DEVIATION` and observes. The common continuation point is blue held
    and red at C.
  - **Planning:** one fresh Swift conversation, with at most 2 checker-guided revisions. Only verified plans are
    executed.
  - **Ending:** any further unexpected result ends the episode with no model call, including `finish` rejected because
    the goal is not met. Swift therefore received **no goal feedback**, and repeated `finish` attempts could not be used
    to discover the goal.
- **Planning message:** the F029 replan layout, with the F033 Robosuite contracts (`9270f9b5…`) and a fixed
  interruption sentence that has no coordinates and no earlier plan. Conditions differ only in one block before the
  current observation:
  - **A current-only:** no history block.
  - **B raw-history:** the original step-0 observation, as verbatim JSON.
  - **C structured-memory:** the Phase 1 memory dump (first-seen and last-seen per cube), with no raw earlier
    observation.
- **Frozen inputs:** all six were frozen before any model call (`inputs.json`, sha256 `726f6e61…`) after 22 checks:
  - the continuation state was identical in all six scripted prefix runs;
  - the hidden bindings require history: the correct continuation meets the goal and the swapped one fails with
    `GOAL_NOT_MET`, checked on the evaluation side only;
  - A's inputs are byte-identical across histories;
  - B and C carry the correct fact for each history;
  - no leak tokens or task metadata;
  - A, B and C are identical outside the history block;
  - C's first-seen entries equal a summary of B's raw observation, and its last-seen entries equal the current
    observation;
  - the Phase 1 interfaces, sources and contracts are unchanged.

  Each input was re-checked against its hash just before its model call.
- **Model:**
  - `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`, unchanged at start and end;
  - the base model plus `num_ctx 16384`;
  - temperature 0, thinking off (verified), calls isolated from each other;
  - a `length` finish would abort the run.

### Results
| Condition | History | First reply | Destinations in first plan (red, blue) | Revisions | Goal (privileged) | Physical actions | LLM calls | Tokens (prompt / completion) | Latency | Episode wall time |
|---|---|---|---|---|---|---|---|---|---|---|
| A current-only | H1 | readable, feasible | red not moved, target | 0 | **not met** | 2 | 1 | 1,346 / 35 | 8.1 s | 14.7 s |
| A current-only | H2 | readable, feasible | red not moved, target | 0 | **not met** | 2 | 1 | 1,346 / 35 | 8.0 s | 14.7 s |
| B raw-history | H1 | **format error** (prose plus fenced JSON) | not scored | 1 | **met** | 4 | 2 | 4,522 / 705 | 47.8 s | 57.8 s |
| B raw-history | H2 | **format error** (prose plus fenced JSON) | not scored | 1 | **met** | 4 | 2 | 4,341 / 514 | 39.0 s | 49.3 s |
| C structured-memory | H1 | readable, feasible | target, parking (correct) | 0 | **met** | 4 | 1 | 1,802 / 74 | 10.5 s | 20.3 s |
| C structured-memory | H2 | readable, feasible | parking, target (correct) | 0 | **met** | 4 | 1 | 1,803 / 74 | 10.4 s | 20.4 s |

The physical-action counts include the shared scripted pick of blue.

- **Goal completion:** current-only **0/2**, raw history **2/2** (one format revision each), structured memory **2/2**
  (valid first plans, no revisions).
- **Physical:** 16 actions, all successful and verified. **Zero physical rejections**, zero validation errors.
- **Leakage:** none detected. The leak scan was clean on all planning messages and checker feedback. The only feedback
  Swift received was B's format message.
- **Current-only:** with identical inputs, Swift produced the same plan in both histories. It placed blue in target,
  never moved red and called `finish`. So it failed both histories, rather than the one a deterministic memoryless
  policy must fail.
- **Raw history:** both first replies reasoned correctly from the step-0 pose ("It started in target (at 0.07, 0.2)",
  and "It started in the parking region"). Both contained the correct plan inside a fenced JSON block after prose,
  which the strict parser rejects as `json_invalid`. After the format feedback, the bare plan was accepted unchanged.
  This first-reply recall comes from reading the reply text; it is not a scored metric.
- **Recall versus ordering:** every plan the checker could read was feasible first time. The failures were missing
  history in A and the output format in B, never manipulation ordering. This continuation, with blue already held, is
  short.
- **Run checks:**
  - the server journal matched all 8 chat calls, with no foreign requests and no truncations;
  - 8 model starts, all at 16,384 context; peak context 2,695 tokens;
  - no `length` finishes and no tool calls;
  - no isolation violations; sources unchanged; no abort.

## Interpretation
1. **History was necessary to tell the two histories apart.** The current-only inputs were identical across H1 and H2,
   and Swift completed neither.
2. **Swift interpreted the raw observation correctly**, mapping the step-0 pose to the right region in both histories.
   But it first violated the output format by wrapping the plan in prose.
3. **Structured memory reduced model calls and latency in this experiment:** 1 call instead of 2, and about 10 s
   instead of 39–48 s of inference.
4. **The improvement is not attributed only to the memory representation or to spatial reasoning.** B's extra revision
   was a format failure, possibly brought on by its longer prompt. C also provides region labels that B leaves to the
   model to derive. With one trial per cell, these effects cannot be separated.

## Limitations
- One deterministic trial per condition and history (n = 1 per cell). The figures are counts, not rates.
- Full visibility; no occlusion.
- Short action horizon: three operations from the continuation point.
- Structured memory precomputes region labels; raw history requires mapping a pose to a region.
- Raw history is one earlier observation, not a full LLM conversation history. No advantage over conversation history
  is claimed.
- Goal-free checking verifies feasibility, not goal achievement; completion comes only from the privileged check.
- One layout and one disturbance; the parser is strict (fenced JSON after prose is rejected).
- The revision feedback says "starting from the original world state", which is ambiguous when an earlier observation
  is shown. It caused no error here.
- Stop rule interpretation: an exhausted revision budget would have ended only that episode, while leakage, changed
  inputs and infrastructure failures would have aborted the run. None occurred.

## Reproducibility
- **Scripts:**
  - `f037_phase1.py`, sha256 `bdebfcfb…` (`selftest`, `run`);
  - `f037_phase2.py`, sha256 `f7905823…` (`selftest`, `freeze`, `F037_ALLOW=1 run`). It imports Phase 1 unchanged and
    checks Phase 1's script and source hashes against the Phase 1 manifest.
- **Artifacts in `docs/f037/`:**
  - `phase1/`: `manifest.json` (`70d9dce7…`) and `results.json` (acceptance, equivalence, leak scan, episodes).
  - `phase2/`:
    - `inputs.json` (frozen; sha256 in `inputs.sha256`), holding the six messages, system prompt, prefix, budgets,
      privileged binding check, freeze checks and source hashes;
    - `results.json` (run checks, episodes, provenance);
    - `calls.jsonl`;
    - `preload_journal.log`, the context check.
- **Raw traces:** `traces/f037_phase1_v1` (6 files), `traces/f037_phase2_v1` (36 files) and
  `traces/f037_phase2_v1_run.log` are gitignored. They are pinned by sha256 in `docs/f037/trace_manifest.json`.
