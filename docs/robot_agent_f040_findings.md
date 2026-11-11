# F040: Frozen RoboCasa manipulation benchmark and Swift baseline (development + held-out)

Status: **complete**.

Evaluation-only work: no production code (`src/`), agent, prompt, parser, checker, controller, scorer or budget changed
after each freeze. Two separately frozen protocols:
- the **development** evaluation (42 episodes);
- the **held-out** evaluation (84 F1–F7 + 12 F8 episodes).

Each instance was run once, and none were rerun.

## Setup

**Scene and robot**
- The F038/F039 RoboCasa counter, in a separate conda env `robocasa` (robosuite master 5ce6643f, RoboCasa 1.0.1
  3443cdf3, MuJoCo 3.3.1).
- PandaOmron with a fixed base, a scripted top-down pick/place worker (`f040_robocasa_worker.py`, `0b917002…`) and its
  safety monitors.
- Cube ids are labels; there is no perception:
  - red = SugarCube002, blue = IceCube004;
  - green = IceCube005, yellow = IceCube002.
- Observations are simulator ground-truth poses, projected to 1 mm (proj1).

**Bounds and spacing**
- Planning bounds PB (−0.13, 0.13, −0.10, 0.28); worker reach (−0.15, 0.15, −0.12, 0.30).
- Generator bounds (−0.12, 0.12, −0.09, 0.27).
- Checker clearance 0.11 m; generator spacing ≥ 0.115 m.

**Families**
- F1 delivery (k goals), F2 clearing (blockers), F3 dependency chains (depth), F4 permutation cycles (cycle type);
- F5 restoration (milestones, then a return to the start), F6 spatial-relation selection, F7 zone placement (strict
  in-zone, at least 0.11 m from other cubes);
- F8 composition (held-out only: `select_clear`, `swap_deliver`), reported separately.

Each instance has a lower-bound-certified optimal scripted reference.

**Baseline agent (identical in both protocols)**
- Swift `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`: temperature 0, thinking off, 16K context.
- One verified full plan, checked by:
  - a goal-free feasibility checker on the projected state;
  - a full-precision authoritative check.
- Parsing: strict, with a conservative single-plan JSON fallback.
- Budgets: at most 2 checker-guided revisions, at most 1 execution-triggered replan, 600 s request timeout, at most 6
  requests per episode.
- Accounting: a durable fsync request ledger; a resumable runner keyed by input hash.

**Scoring**
- Privileged and independent of the checker.
- `full_success`, goal fraction, milestone fraction and undone goals, judged on the final simulator state.

## Benchmark versions (all preserved)

| Version | Instances sha256 | Outcome | Correction |
|---|---|---|---|
| v1 | `73fd9d77…` | preflight 7/8: dev-F4-001 generated an object on the planning boundary | generator bounds inside PB (v2) |
| v2 | `8f810a47…` | preflight 12/13: dev-F7-000 reference settled 0.03 mm outside its zone | F7 reference target ≥ 0.02 m inside the zone; strict scoring kept (v3) |
| v3 | `b9bc8b5a…` | pilot preflight 15/15; frozen seven-episode pilot. Invocation 1 died on a `NameError` before any request (setup event preserved); re-frozen as v3b `328af4b0…`, 7/7 success, 12 requests. Development preflight 16/17: dev-F3-004 gap of 0.1105 m settled to 0.109 m | generator spacing margin 0.005 m (v4) |
| v4 | `d453a2af…` | pilot 15/15, dev 42/42, held-out 96/96 preflight pass | none (frozen) |

Snapshots of every script version are in `docs/f040/v*/`.

## Development evaluation (frozen protocol 1)

**Inputs and code**
- Inputs `dev_inputs.json` `25774347…`, 42 episodes, budget 252.
- Script snapshot `f040_bench_v4dev_snapshot.py` (`a8e07163…`).

**Accounting**
- 68 requests in 3 batches (22, 31, 15); the ledger matched the server journal in every batch.
- 0 infrastructure failures; 36.9 min batch wall time.

**Reporting defect, preserved**
- `f040_bench.report_dev` raises `TypeError` on its imported-pilot-requests line.
- Development reporting uses the read-only `f040_dev_analysis.py`, which writes `dev_analysis.json` (`e0d12bd7…`).

**Results**
- **36/42 full success.**
- First plan feasible 25/42, of which 23 were goal-correct.
- 17 infeasible first plans; 13 repaired by revision.
- 170/170 physical actions verified; 0 rejections, 0 replans.

**The six development failures**

| Episode | Category | Cause |
|---|---|---|
| dev-F2-004 | planning | no checker-valid plan within 2 revisions |
| dev-F3-004 | planning | depth-4 chain |
| dev-F4-002 | planning | 3-cycle |
| dev-F4-005 | planning | 3-cycle |
| dev-F4-004 | goal | swap executed as a no-op: each cube put back in its own slot |
| dev-F6-003 | goal | "leftmost" bound to the wrong referent (red instead of green) |

## Held-out evaluation (frozen protocol 2)

**Inputs and provenance**
- Inputs `heldout_inputs.json` `ec96ebc1…`, 96 jobs (heldout 84, f8 12), budget 576.
- Built from the held-out preflight's observations; all 96 message hashes were re-verified, and each message rebuilds
  byte-identically from its preflight record.
- Configuration is identical field by field to the development freeze.
- Evaluator `f040_bench.py` `ca2f8d0a…`: the development script with held-out modes appended; earlier code is
  byte-identical to `a8e07163`.
- 18 source hashes recorded.

**Physical preflight**
- 96/96 references passed: 518 actions, 0 rejections, 0 verify failures, 0 deviation stops.
- Predicted vs observed ≤ 2.3 mm; landing ≤ 1.8 mm.

**Run**
- Seven resumable batches: six of 14 jobs and a final batch of 12.
- 181 requests, matching the journal in every batch; 0 request errors.
- Every later batch skipped the completed jobs on resume.
- Model digest and 16K context unchanged; thinking off; no length finishes; no leaks or isolation violations.
- 94.8 min batch wall time.

### Results (reported separately)

| | F1–F7 held-out (84) | F8 composition (12) | Combined (96) | Development (42) |
|---|---|---|---|---|
| Full success | **60** | **11** | **71** | 36 |
| Mean goal fraction | 0.767 | 0.917 | 0.786 | 0.865 |
| First plan feasible / goal-correct | 41 / 39 | 4 / 4 | 45 / 43 | 25 / 23 |
| First plan infeasible / repaired | 43 / 23 | 7 / 6 | 50 / 29 | 17 / 13 |
| Revisions | 72 | 13 | 85 | 26 |
| First reply via single-plan fallback | 10 | 3 | 13 | 6 |
| Failures: planning / goal / control | 20 / 4 / 0 | 1 / 0 / 0 | **21 / 4 / 0** | 4 / 2 / 0 |
| Replans | 0 | 0 | 0 | 0 |
| Episodes executed (accepted plans) | 64 | 11 | 75 | 38 |
| Physical actions verified / rejected | 288 / 0 | 60 / 0 | 348 / 0 | 170 / 0 |
| Efficiency vs reference, successes | 1.012 | 1.000 | 1.011 | 1.000 |
| Requests | 156 | 25 | 181 | 68 |
| Prompt / completion tokens | 298,113 / 24,941 | 51,759 / 13,261 | 349,872 / 38,202 | 116,885 / 10,898 |
| Model latency | 2,228.9 s | 786.5 s | 3,015.5 s | 963.6 s |

- **Failed first plans:** every infeasible first plan failed with `DESTINATION_OCCUPIED`, in both protocols.
- **Efficiency:** above 1.0 only in F2 (1.036) and F5 (1.05), from extra staging moves.

### By family

| Family | Held-out | Development | Held-out failures |
|---|---|---|---|
| F1 delivery | 12/12 | 6/6 | none |
| F2 clearing | 7/12 | 5/6 | 5 planning (F2-004, 007, 008, 010, 011) |
| F3 chains | 8/12 | 5/6 | 4 planning (F3-002, 004, 009, 011) |
| F4 cycles | 2/12 | 3/6 | 9 planning (F4-000, 001, 005–011), 1 goal (F4-002) |
| F5 restoration | 10/12 | 6/6 | 2 planning (F5-001, 010) |
| F6 spatial selection | 11/12 | 5/6 | 1 goal (F6-005) |
| F7 zone placement | 10/12 | 6/6 | 2 goal (F7-001, F7-011; zone boundary) |
| F8 composition | 11/12 | — | 1 planning (F8-010, swap_deliver) |

### Difficulty distributions and success by structure

The held-out set is structurally harder than the development set.

| Structure | Development: n (success) | Held-out: n (success) |
|---|---|---|
| F1 k = 2 / 3 / 4 | 3 (3), 3 (3), – | 6 (6), 5 (5), 1 (1) |
| F2 blockers = 1 / 2 | 6 (5), – | 8 (5), 4 (2) |
| F3 depth = 2 / 3 / 4 | 4 (4), 1 (1), 1 (0) | 5 (5), 2 (2), 5 (1) |
| F4 [2] | 3 (2) | 3 (2) |
| F4 [2,1] | 1 (1) | – |
| F4 [3] | 2 (0) | 2 (0) |
| F4 [3,1] / [2,2] / [4] | – | 3 (0), 2 (0), 2 (0) |
| F6 relations | 4 of 5 types (no rightmost) | all 5 types (11/12) |
| F7 cubes = 2 / 3 / 4 | 3, 3, – (6/6) | 3, 6, 3 (10/12) |
| Cubes = 2 / 3 / 4 (F1–F7) | 18 (17), 21 (17), 3 (2) | 27 (25), 30 (22), 27 (13) |
| Reference actions = 2 / 4 / 6 / 8 | 12 (11), 10 (10), 11 (9), 9 (6) | 24 (21), 16 (16), 13 (9), 27 (14) |
| Reference actions = 10 / 12 | – | 2 (0), 2 (0) |
| F8 templates | – | select_clear 7 (7), swap_deliver 5 (4) |
| F8 relations | – | farthest_from_robot 3 (3), leftmost 4 (4) |

**What the data shows:**
- Every held-out F4 cycle other than a single swap failed: 0/9.
- Depth-4 F3 chains succeeded 1/5; no episode needing more than 8 reference actions succeeded.
- Where the structure is matched, outcomes are similar: F4 single swaps 2/3 in both sets; F3 depth 2–3 7/7 held-out
  against 5/5 development.
- F2 with one blocker is lower on held-out: 5/8 against 5/6 development.

**Interpretation, not a tested claim:** most of the drop from 36/42 to 60/84 coincides with the shift to longer
dependency structures that development did not contain. The F2 difference and every per-structure cell come from 1–8
instances, from one run each, and support no rate claim.

### The 25 held-out failures

**21 planning failures (`planning_infeasible`)**
- Episodes: F2-004, 007, 008, 010, 011; F3-002, 004, 009, 011; F4-000, 001, 005, 006, 007, 008, 009, 010, 011; F5-001,
  010; F8-010.
- No checker-valid plan within the first attempt plus 2 revisions, so nothing was executed.
- Every first-attempt failure was `DESTINATION_OCCUPIED`: ordering into an occupied slot, or a placement within the
  0.11 m clearance.

**4 goal failures (an accepted plan was executed and the privileged final-state score failed)**
- **F4-002:** a 2-cube swap. The accepted plan staged yellow and placed red away from slot_2, then finished — 2 of the 3
  required moves. Neither goal holds. The goal-free feasibility checker cannot detect a goal-wrong plan.
- **F6-005:** "the cube closest to slot_1" bound to blue instead of yellow (a wrong referent, as in dev-F6-003).
- **F7-001 and F7-011, boundary-related:** the plans were goal-correct (`plan_goal_correct` true). The model commanded
  the cube onto the zone edge with 0 mm margin, and it settled just outside:
  - F7-001 by 0.1 mm, at (0.1194, 0.1801) against y ≤ 0.18;
  - F7-011 by 0.03 mm, at x −0.01003 against −0.01.

  Both count as failures under the registered strict in-zone scoring. Neither involved a rejection, verify failure or
  deviation. This is the edge case the v3 correction anticipated for references only; agent plans are not given an
  interior margin.

**0 control failures:** no rejections, verify failures, deviations or replans in any episode.

### F5 partial-score caveat

F5 goals are the final restored poses; the milestones are the intermediate moves.
- When an F5 plan fails, nothing moves, so the final-state goals still hold. F5-001 and F5-010 therefore score goal
  fraction 1.0 with milestone fraction 0.0 and `full_success` false.
- F5's mean goal fraction (1.0) overstates its partial credit. The milestone fraction (mean 0.833) is the meaningful
  partial measure.
- The same effect raises the aggregate goal fractions above.

### Scope of the physical-execution claims

- "348/348 verified physical actions, 0 rejections" covers only the 75 episodes whose plan was accepted and executed.
- The 21 planning failures executed nothing.
- Verified physical execution means each commanded pick/place passed the worker's safety checks and post-action verify.
  It is not task success: four executed episodes still failed their goals.
- The physical references (518 held-out preflight actions) validate instance feasibility, not the agent.

## Limitations

- **One scene:** one RoboCasa counter layout, four cube assets, one robot, a scripted top-down controller.
- **Observations:** simulator-derived ground-truth poses (1 mm projection). No perception, occlusion or pose noise.
- **One run per instance:** at temperature 0. No repeats, confidence intervals or statistical tests; per-structure cells
  have 1–12 instances.
- **No replan test:** no episode deviated, so the one-replan path was never exercised in a model episode; recovery
  behaviour is untested.
- **The checker checks feasibility, not goals.** It accepted the goal-wrong F4-002 and F6-005 plans; correct goals are
  judged only by the privileged scorer.
- **Strict F7 boundary scoring** penalises goal-correct edge placements by sub-millimetre settling.
- **F8 coverage is narrow:** 2 templates and 2 of 5 relations, 12 instances.
- **The development and held-out distributions differ structurally**, so the development result does not estimate
  held-out performance.
- **One model configuration;** no ablations (e.g. without the checker or the revisions).

## Artifacts

**Scripts (repo root, evaluation-only)**
- `f040_bench.py`, the generator / scorer / runner (`ca2f8d0a…`);
- `f040_robocasa_worker.py` (`0b917002…`);
- `f040_dev_analysis.py`;
- `f040_heldout_analysis.py`, a read-only copy of the development analysis adapted for the held-out splits.

**`docs/f040/`**
- per-version instance hashes, preflight summaries, comparisons, script snapshots and the v3 setup event;
- `v4/instances.json`, the frozen dev and held-out inputs with their sha256 files;
- both analyses;
- both request ledgers and the batch manifests;
- the held-out audit script and its output;
- `trace_manifest.json`, the sha256 of all 1,281 raw trace files (`traces/f040_bench_v1..v4`, `traces/f040_bench_v*.log`).

**Raw traces (gitignored, pinned by that manifest)**
- per-episode result records, with raw replies;
- run traces and preflight records;
- server journals and preload logs.
