# F025: Multi-step dependency planning and environment semantics

Status: **complete** (four single-episode conditions, deterministic, mock backend).

## Scenario
- **Layout:** the red cube is inside a closed box at (0.10, −0.20). The delivery region at (−0.20, 0.20) is occupied
  by the blue cube.
- **Goal:** the red cube in the delivery region. The minimum is 5 physical actions: open, move blue to staging, pick
  red, place red.
- **Frozen spec:** `docs/f025/reactive/matrix.json`, sha256 `543a6d78…`.
- **Rules already in the mock:** region capacity is the existing `world.placement_conflict` rule, enforced before
  execution and again on the live scene inside `execute`. Any free spot is a valid staging location.
- **Only code change** (`src/robot_agent/env.py`, default off): `Faults.perturb_while_holding = (held, cube, x, y)`.
  On the first execute call while `held` is held, the resting `cube` is moved to (x, y), once. It fires only when the
  move changes the scene, the cube is not inside a container, and the move is physically valid. Tests are in
  `tests/test_perturb_while_holding.py` (5).
- **Unchanged and identical in every condition:** AgentLoop, SYSTEM_PROMPT, `tool_schemas(task)`, skills, safety
  checks, budgets (20/8/2), and the F021 instruction "Put the red cube in the delivery region.".
- **Model:** `swift15-27b:iq3xxs`, digest `0cba1eee…`, temperature 0, `reasoning_effort: "none"` (thinking off,
  verified with 0 reasoning characters), P-call isolation. No symbolic planner is exposed to the model.
- **Hand-written validation:** the nominal sequence succeeds in 5 actions. The disturbed sequence recovers. Picking
  red first is refused with `CONTAINER_CLOSED`; delivering without clearing is refused with `DESTINATION_OCCUPIED`.

## Outcomes
| # | Condition | Result | Physical actions | Invalid actions | Dependency-order violations | LLM calls | Wall time |
|---|---|---|---|---|---|---|---|
| 1 | Reactive, nominal | goal met | 9 | 2 (`DESTINATION_OCCUPIED`, `ALREADY_HOLDING`) | 1 | 11 | 106 s |
| 2 | Reactive, disturbed | goal met | 14 | 2 (before the disturbance) + 1 induced | 1 | 16 | 166 s |
| 3 | Plan-first, nominal | goal met | 8 | 1 (`DESTINATION_OCCUPIED`) | 1 | 11 (1 planning call) | 112 s |
| 4 | Task semantics, nominal | goal met | **5** | **0** | **0** | **7** | 62 s |

1. **Reactive, nominal.** The model opened the box, picked red, and tried to deliver it; the place was refused. It
   then tried to pick blue while holding red, which was also refused. It then put red down, moved blue, and delivered.
2. **Reactive, disturbed.** It started the same way as condition 1. Blue was put back into the delivery region while
   red was being carried, and the place was refused on the live scene. Recovery took the minimal 5 actions with no
   further invalid actions.
3. **Plan-first.** One planning call: the initial observation plus a request for preconditions, objects to move, and
   an ordered sequence. The plan (`docs/f025/plan_first/plan.txt`) listed opening the box, but named only `cube_red`
   as an object to move. Execution followed the plan until the refusal.
4. **Task semantics.** One sentence was appended to the instruction: the region holds one cube, move an occupant to a
   free staging spot first, and only one cube can be held at a time. It did not name blue, give coordinates, or give
   an order. The model ran open → move blue to (0.3, 0.3) → pick red → place, the minimal valid sequence. Its finish
   summary named blue as the occupant.

## Central finding
Explicit planning alone did not fix dependency ordering. The planning step reproduced the same blind spot. Stating
the environment's occupancy rule together with the staging guidance was enough for Swift to identify the blocker from
the observation and execute the minimal valid sequence. The limiting factor was missing environment semantics, not
missing deliberation.

## Limitations
- One deterministic episode per condition, so these are counts, not rates. Repetition consistency was not measured.
- Mock environment and one layout only.
- The capacity rule and the staging strategy were introduced together, so the run does not show which one was
  needed.
- Dynamic recovery (condition 2) was shown only after earlier tool feedback in the same episode had taught the
  clear-then-deliver pattern.
- A scoring bug was fixed after condition 2 ran. The recovery slice had started at the model's own earlier error
  instead of the induced refusal. Both episodes were re-scored from the saved traces
  (`docs/f025/reactive/results_rescored.json`), and the original `results.json` is kept.

## Reproducibility
- **Scripts:**
  - `f025_eval.py` (freeze / validate / run / rescore), sha256 `909f71bd…`. The `rescore` mode and the scoring fix
    were added after the run; the run path is unchanged.
  - `f025_planfirst.py` (`fbebf0de…`); its planning prompt sha256 is `9b47b6b7…`.
  - `f025_semantics.py` (`e2b8865a…`); its instruction sha256 is `56cab0de…`.
  - Helpers (already committed): `f011c_eval.py`, `f021_eval.py`, `f024_harness.py`.
- **Artifacts:** `docs/f025/{reactive,plan_first,semantics}/` holds the spec, manifests, plan, results and
  comparison.
- **Raw traces:** `traces/f025_v1`, `traces/f025_planfirst_v1` and `traces/f025_semantics_v1`, 121 files in total,
  gitignored. They hold every request and response, `calls.jsonl`, the episode traces and the Ollama journals, and
  are pinned by sha256 in `docs/f025/trace_manifest.json`.
