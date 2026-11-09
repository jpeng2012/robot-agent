# F024: Qwen3-8B vs Swift 1.5 27B on the symbolic agent harness

Status: **complete** (deterministic paired evaluation, one run per model, temperature 0). Mock backend only.

## Setup
- **Harness (unchanged production path):** AgentLoop, SYSTEM_PROMPT, `tool_schemas(task)` (observe, pick, place,
  finish, open), MockTabletopEnv, detailed failure feedback, budgets `max_turns=20, max_failures=8, max_retries=2`.
- **Requests (identical for both):** `/v1/chat/completions`, temperature 0, `reasoning_effort: "none"` (thinking
  off), no seed, Ollama default context; P-call isolation (`f011c_eval.PCallOllama`: model unloaded before every
  call), one model per process.
- **Models:**
  - `qwen3:8b`, digest `500a1f06…`, its own Ollama `TEMPLATE`.
  - `swift15-27b:iq3xxs`, digest `0cba1eee…`; GGUF sha256 `86969b8b…` (HF rev `d74895bb…`); Ollama built-in
    `qwen3.5` RENDERER/PARSER — the GGUF's embedded template is not applied.
  - Ollama 0.40.2.
- **Thinking off verified:** 0 reasoning characters and no `<think>` tags in every call of both arms.
- **Episodes** (`docs/f024/matrix.json`, sha256 `2a2d2222…`, frozen before any model call): F021 scenario
  semantics on three layouts.
  - 6 closed-container: C1 and C6 (with an irrelevant closed crate), on layouts L0–L2.
  - 3 open-container: C2 on L0–L2.
  - 3 recovery:
    - C4: the first open fails.
    - C5: the box closes before the pick.
    - E12: the cube lands at (0, 0); the place postcondition reports it.
  - Smoke test: C3. The reference policy solves all minimally (`docs/f024/dryrun.json`).
- **Scoring:** `f022_state_grounding.score`. First action is judged against the F021 reference policy on the delivered
  state. Failure categories are assigned mechanically: model-generation, malformed call, invalid plan, environment
  error, timeout.

## Results (k/n; `docs/f024/comparison.json`)
| Metric | Qwen3-8B | Swift 27B |
|---|---|---|
| First action correct | 3/12 | **12/12** |
| — closed / open / recovery | 0/6 · 3/3 · 0/3 | 6/6 · 3/3 · 3/3 |
| Blind picks from a closed box | 10 | 0 |
| Episodes with invalid actions (total) | 9/12 (13) | 0/12 (0) |
| Malformed tool calls | 0 | 0 |
| Task success | 12/12 | 12/12 |
| Rejection-free success | 3/12 | 9/12 (the other 3 are the injected faults) |
| Recovery success | 3/3 | 3/3 |
| LLM calls / tool calls | 80 / 77 | 62 / 62 |
| Prompt / completion tokens | 116,154 / 2,239 | 86,310 / 2,412 |
| Wall time per success, isolated (reload before every call) | 28.8 s | 42.5 s (**1.48×**) |
| Warm per-call latency, E01 replay | 0.57 s | 2.28 s (**4.0×**) |

- **Terminations:** all 24 episodes ended `goal_met`. No timeouts, environment errors or isolation violations.
  Journal counts matched and no request was truncated.
- **Warm check** (`docs/f024/warm_latency.json`): E01's exact recorded requests replayed in order with the model
  kept loaded. Tool calls were identical to the run for both models. Episode-level, warm: Qwen 3.4 s (6 calls),
  Swift 11.4 s (5 calls), 3.3×.

## Findings
1. **Precondition reasoning:** Swift opened the box before picking in every closed-container case, with thinking off.
   Qwen3-8B picked blind first, matching F021/F022.
2. **Planning:** Swift made no invalid actions and used 22% fewer LLM calls.
3. **Recovery:** both recovered 3/3. Swift did it in fewer calls (20 vs 32) and without Qwen's repeated
   `NOT_HOLDING` places and text-only stalls.
4. **Task success:** tied at 12/12. The harness's rejection feedback lets the smaller model succeed by trial and error.
5. **Efficiency:** Swift is better in calls and tokens and worse in time.
   - Under isolation it took 1.48× the wall time per success, which is dominated by per-call model reloads.
   - Warm, its per-call latency is about 4× Qwen's, so the isolated figure understates the compute gap.

## Limitations
- One deterministic run per model, so these are counts, not rates. Repetition consistency was not measured.
- Mock environment only, three layouts, one task family (containers).
- The two models' chat templates differ by necessity (see Setup).
- The warm check covers only E01.
- Swift's thinking-on and code-generation results are F023's (NO-GO in that configuration) and are not
  re-tested here.

## Reproducibility
Scripts (repo root):
- `f024_harness.py`: freeze, dry-run, smoke, run.
- `f024_compare.py`: aggregation.
- `f024_warm.py`: warm replay.
- Dependencies, unchanged experimental helpers: `f011c_eval.py`, `f021_eval.py`, `f022_state_grounding.py`.
- `f024_harness.py` sha256 `7d003725…`: identical for both paired runs and the Swift smoke rerun. The baseline smoke
  ran before the unload-all hygiene was added. Run provenance's `script_sha256` pins `f022_state_grounding.py`.

Raw traces: `traces/f024_harness_v1/` (gitignored, 382 files, 6.8 MB), pinned by sha256 in
`docs/f024/trace_manifest.json`. They contain every request and response, `calls.jsonl` and the episode trace.
The first Swift smoke attempt made 0 model calls: isolation refused to start because qwen3:8b was still resident from
the previous process. It is kept as `smoke_candidate_ABORTED_*`, and the harness now unloads all models at the start
and end of each process.
