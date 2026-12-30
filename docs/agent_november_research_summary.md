# November research campaign — summary (AG006 to AG013, VABAR-001 to VABAR-005)

Written for the project owner and later readers of the repository. Each experiment has its own findings file, frozen
protocol and manifest; this file joins them.

## Consolidated view at the close of November (2026-11-29)

Three complementary research tracks. Within each: what was demonstrated, what is exploratory, what was negative, what
is deferred, and what remains an unresolved hypothesis. Later analyses are kept apart from frozen original results;
each line names its record. **Causal recursive self-improvement has not been established and is not claimed.**

**The paid experimental campaign is closed (2026-11-29) at $69.7553 of the $75 ceiling.** $5.2447 is uncommitted and no
further paid experiment is authorized.

### Track 1 — Agent intelligence: capability acquisition, reuse, repair, operational knowledge, resource-aware improvement

| Kind | Finding | Record |
|---|---|---|
| Demonstrated | Autonomous acquisition of program capabilities from black-box skills: nine acquisitions on two KinDER families, none failed; held-out completion 66-100 by size | AG006-AG008 findings |
| Demonstrated | Reuse with retention through a registry run by local Qwen; a bounded executor completes the same tasks with about one-twentieth of the Qwen calls | AG008-O findings |
| Demonstrated | Failure-driven repair: a provider repaired from its incumbent and its failures, promoted through a gate, 294 against 229 of 300 on independent reserve seeds | AG007-R, AG011-Q findings |
| Demonstrated (accepted, limited) | Independently repeated autonomous acquisition of a 3D wrench-hanging program: two acquisitions, each 12 of 12 on the same 12 reserve configurations | `docs/vabar_002_phase_b_results.md` |
| Exploratory | Direct frontier-model execution against a persistent provider (AMP-inspired, not AMP1): 1 of 10 with 12 replies, 4 of 10 with a 36-reply allowance, against the provider's 10 of 10; break-even about 5 to 11 attempted tasks under complete-lineage accounting, wide uncertainty. AG012-B is the stronger baseline without memory; AG013 (below) is the strongest measured direct-execution alternative | AG012, AG012-B findings; `docs/agent_ag012_analysis.md` |
| Exploratory | Most direct skill requests have no physical effect (87% of completed picks held nothing with 12 replies, 54% with 36); "amortized operational knowledge acquisition" as a framing to test | `docs/agent_ag012_analysis.md` |
| Negative | Acquisition-procedure improvement not supported under the frozen rules (AG010); the improver's procedure cost about three times the simulator time | `docs/agent_ag010_findings.md` |
| Negative | Unadapted geometric transfer of the wrench programs fails (1 of 36) | `docs/vabar_004_results.md` |
| Reported separately | AG010-E: the same frozen candidates under a runtime with deadlines, 382 of 850; not merged with AG010 | `docs/agent_ag010e_results.md` |
| Omitted by decision | AG010's Qwen runtime-integration measure: unexecuted secondary measure, dropped | `docs/agent_ag010_findings.md` |
| Exploratory | AG013 D2-N, the strongest measured direct-execution alternative: with frozen descriptive notes from four practice scenes, direct execution completed 9 of 10 (AG012 1, AG012-B 4, provider 10) for $1.28 recurring plus $0.74 of practice, with reasoning time per task falling from 98.8 s to 43.1 s. One memory-development run, reused configurations, stochastic model, unmatched development budgets | `docs/agent_ag013_findings.md` |
| Exploratory | What the notes changed: their use is visible (learned shelf-pick parameters, placement depth, unloading first, no invalid request). Per-action reliability barely moved (completed picks that held: 46% to 50%; completed block-moving actions 69 against 67), while actions raising the stored count rose from 19 to 45: more productive composition of effective actions. Simulator steps rose from 605 to 726, so a lower step count alone is not better performance | same |
| Exploratory | Procedural descriptions in the notes were typed again as code inside individual episodes; no executable program persisted across episodes | same |
| Exploratory (conditional estimate) | Provider's complete-lineage API break-even: about 11 attempted tasks against AG012-B, about 54 against AG013. Not universal routing thresholds; API expenditure, local computation, simulator experimentation, physical latency and maintenance are separate, and only the first is priced | same |
| Deferred | VABAR-005 repair against fresh acquisition. Archived proposals after AG013: independent replication of memory development; transfer of frozen notes from Claude to local Qwen; applicability and negative-transfer detection; matched-budget comparison of notes, code-and-notes and executable providers; hybrid use; adaptive practice selection; promotion of useful procedures into validated capabilities. An operational-memory registry beside the capability registry is a planning proposal only | `docs/december_research_direction.md` |
| Unresolved | Whether persistent executable capabilities beat prior experience held as notes under equal development budgets (AG013 does not separate them); how reliably memory development works when the first practice scene fails (AG013's succeeded and supplied much of the essential knowledge); whether AG013's one failure was negative transfer (possible, not established); the hypothesis that descriptive memory suits infrequently recurring tasks and validated capabilities suit frequent, latency-critical or reliability-sensitive ones; recursive links R1 and R2 (never tested) | – |

### Track 2 — Physical perception: functional geometry, realistic observations, uncertainty

| Kind | Finding | Record |
|---|---|---|
| Demonstrated | Exposing the functional features the goal is stated over (ring, hook shank) is what made wrench hanging solvable through a black-box adapter | `docs/vabar_002_phase_a.md` |
| Exploratory | Observation sensitivity on 12 configurations: two of three programs complete everything, or nearly, with about 4 mm of relative ring-hook error; a common offset matters much less; 4 mm is not a general requirement | `docs/vabar_003_results.md` and its closeout clarifications |
| Exploratory | Program B's robustness is under partial observation corruption: the `encloses` flag stayed true | same |
| Deferred | PER001-PER006: simulated RGB-D through sensor-derived features for unchanged frozen programs; provisional targets (median below 2 mm, 95th percentile below 4 mm) are development targets, not established requirements | `docs/december_research_direction.md` |
| Deferred | `encloses`-channel ablation; orientation, radius, dropout and delay perturbations | same |
| Unresolved | The accuracy real perception can deliver here; how required accuracy depends on policy, control error and grasp stability | – |

### Track 3 — Physical execution: motion efficiency, physical modeling, verification, control

| Kind | Finding | Record |
|---|---|---|
| Demonstrated | The VABAR-004 grasp failures come from commanding the hand below its reachable height, not from an established thin-handle effect | `docs/vabar_005_preparation.md` |
| Demonstrated | A loaded hand settles 7-14 mm below its command, outside the 4 mm arrival ball; a separate 5-7 mm dynamic dip at the start of loaded moves | same |
| Demonstrated | In-hand object pose is a working hold check; the simulator's grasp query is not; a fixed slip threshold is task-specific | same |
| Demonstrated | Interface extensions built and tested: stall-ending move, per-move speed, goal contract; frozen programs A and B remain compatible (6 of 6 each) | same |
| Negative (accepted) | Readiness gate for VABAR-005: 3 of 6 generated layouts on the actual interface against the required 4; both rings reached their hooks in every evaluation; limited by step margin, recovery cost, hand clearance, settling and hold time | same |
| Kept separate | A what-if on a diagnostic server reached 5 of 6; it is not a result of the interface | same |
| Deferred | System identification, trajectory optimization, residual control, adaptive recovery; VABAR-005 itself | `docs/december_research_direction.md` |
| Unresolved | Why the 150 mm wrench's hold depends on carry speed; why the smaller wrenches jam under pressing and the original does not | – |

### Spending

Campaign closed at $69.7553 of the $75 cap; $5.2447 uncommitted. No paid work is authorized.
The closure is enforced, not only stated: the budget file's effective ceilings are empty (authorized ceilings kept as
`historical_ceilings_usd`), so the unchanged guard refuses every request, and `campaign_budget.py` refuses with an
explicit closure reason (`tests/test_campaign_budget.py`).

### Proposed unified architecture (planning only; nothing built, runtime and frozen V2 policies unchanged)

Three forms of persistent robotic knowledge are treated as first-class: **operational** (tool semantics, physical
effects, effective parameters, geometry, strategy, recovery), **executable** (validated programs, planners, learned
skills) and **improvement** knowledge (diagnostic evidence, useful experiments, acquisition procedures, repair
strategies). The local agent would eventually choose among retrieving operational knowledge, invoking a validated
capability, requesting frontier reasoning, acquiring a new program or improving an underlying tool. An improvement
would target whichever of operational knowledge, executable capabilities, perception, physical models, control or
improvement procedures the diagnosed deficiency points to. The table of deficiencies, targets and November evidence
is in `docs/december_research_direction.md`.

## What was asked and what was found

The campaign asked whether the robot agent — a local Qwen model that acts through typed skills and asks a coding
agent (Claude) for a program when its tools fall short — can keep acquiring capabilities across task families, reuse
what it learned, and whether any of this needs learned models.

1. **It acquires a missing capability reliably, and the quality of what it acquires varies a lot.** Nine of nine
   acquisitions in this campaign, on two new task families, produced a registrable program without human repair. On block
   storage, independent completion at seven blocks ranged from 66 to 98 of 100 under one unchanged procedure.
2. **It keeps earlier capabilities.** In five streams of mixed tasks the earlier capabilities completed 39 of 40
   button tasks and 4 of 4 one-block tasks, always through the right provider; no wrong-family proposal was executed.
3. **Research memory did not measurably help.** Three memory-conditioned and three fresh acquisitions of the same
   capability show neither benefit nor harm.
4. **An acquired capability can be inadequate, and the agent could not improve it** until a lifecycle was added:
   replacement by a validated alternative, and a harness-triggered re-synthesis from the incumbent and its failures.
5. **Contact dynamics did not require a learned model.** On the hook family a generated program reaches 93–96 of 100
   where the benchmark planner reaches 0–39, by acting, observing and retrying.
6. **Nothing here is recursive self-improvement.** The system improved learners (programs). It did not improve the
   procedure that produces them, and no improver was changed. AG010 tested the first of those and did not support it.

## Spending

| Experiment | Estimated spend | Ceiling | Paid operations |
|---|---|---|---|
| AG006 | $14.26 | $19 | 3 syntheses |
| AG007 | $13.99 | $16 | 3 syntheses |
| AG007-R | $4.93 | $8 | 1 synthesis |
| AG008 | $8.15 | $17 | 2 syntheses |
| AG009 | $0 | $15 | none (no-go) |
| AG010 | $13.21 | $19 (after a $1 transfer from AG011-Q) | 1 improver call; 8 syntheses |
| AG011-Q | $3.86 | $5 | 1 synthesis |
| VABAR-002 Phase B | $4.50 | $8 | 2 syntheses |
| AG012 | $1.76 | $6 | 10 direct-execution episodes |
| AG012-B | $3.08 | $6 | 10 direct-execution episodes (36-reply allowance) |
| AG013 | $2.02 | $6 | 4 practice episodes with notes consolidation; 10 direct-execution episodes with frozen notes |
| **Total booked** | **$69.7553** | **$75** | |

Remaining under the campaign cap: **$5.2447**, uncommitted; no further paid work is authorized (every paid experiment needs a new approval). Estimates are token usage at list prices, not billed amounts; the
ledger is `traces/campaign/ledger.json` (copied into each experiment's directory), and every paid run passed the
budget guard. The key is in no committed file or trace.

## Acquisition attempts in the campaign

| Run | Family | Condition | Cost | Registrable | Independent completion |
|---|---|---|---|---|---|
| AG006 fresh | block storage | fresh, standalone | $4.93 | yes | 96 / 78 / 66 (1 / 3 / 7 blocks) |
| AG006 memory | block storage | memory, standalone | $5.00 | yes | 100 / 93 / 98 |
| AG006 stream | block storage | memory, on demand | $4.32 | yes | 97 / 78 / 70 |
| AG007 fresh A | block storage | fresh, on demand | $4.43 | yes | 100 / 87 / 89 |
| AG007 fresh B | block storage | fresh, on demand | $4.57 | yes | 100 / 98 / 98 |
| AG007 memory C | block storage | memory, on demand | $4.98 | yes | 100 / 87 / 78 |
| AG007-R | block storage | from the incumbent and its failures | $4.93 | yes | 100 / 94 / 97 (reserve seeds) |
| AG008 fresh | hook | fresh, standalone | $3.53 | yes | 96 / 93 / 93 (0 / 1 / 5 obstructions) |
| AG008 stream | hook | memory, on demand | $4.63 | yes | 96 / 87 / 92 |

No acquisition failed and none was repeated. References on the same seeds: block storage — benchmark planner
97 / 60 / 0, source-informed reference 97 / 76 / 57; hook — planner 39 / 23 / 0, source-informed retry baseline
57 / 39 / 20. The references were written by the assistant with source access; they are not human baselines and not
upper bounds.

## Memory transfer

Fresh, held-out at 3 / 7 blocks: 78/66, 87/89, 98/98. Memory-conditioned: 93/98, 78/70, 87/78. The frozen
negative-transfer rule fires on the seven-block medians; the ranges overlap completely and the sign reverses between
the standalone pair and the on-demand runs. Memory-conditioned first candidates were stronger on the validation
suite (29, 37, 43 of 44 against 9, 13, 35) and then did not improve. An apparent earlier first program with memory
(AG006) did not survive the new fresh runs. Neither positive nor negative transfer is established; initialization,
anchoring, exploration and validation saturation are hypotheses the trajectories raise and do not test. The
experiment is not being repeated in search of a positive result.

## Cumulative performance and retention (Qwen with the registry)

| Stream | Tasks | Completed | Earlier capabilities | New capability |
|---|---|---|---|---|
| AG006 (buttons + blocks) | 20 | 14 | buttons 8 of 8 | blocks 6 of 12; used 11 of 11 times after acquisition |
| AG007 fresh A | 20 | 16 | buttons 8 of 8 | blocks 8 of 12 |
| AG007 fresh B | 20 | 19 | buttons 8 of 8 | blocks 11 of 12 |
| AG007 memory C | 20 | 14 | buttons 8 of 8 | blocks 6 of 12 |
| AG008 (buttons + blocks + hook) | 24 | 18 | buttons 7 of 8, one-block 4 of 4 | hook 7 of 12 |

Library states on a fixed 12-task suite (AG006): empty registry 2, button capability 7, both 9. Every stream acquired
its new capability exactly once. Proposal audits: 0 violations in every stream.

Failed tasks were attributed by running each program alone on the same scene. Of the 22 failed block and hook tasks
after acquisition across the streams, 15 are capability failures and 7 are integration failures: the acquisition
task itself, or Qwen's 40-turn limit with programs that need more than 20 skills (two Qwen turns per skill).

## Capability lifecycle (AG007-R)

- Replacement of the AG006 incumbent by an existing stronger program: the approved gate **refused** it (7 validation
  episodes gained, 2 lost); an exploratory second gate, frozen before inspection, passed (80 development episodes,
  24 gained, 0 lost). On independent reserve seeds the replacement completes 100 / 96 / 96 against 95 / 70 / 63.
  Mechanics verified on copies: stale proposal refused, incumbent preserved, rollback byte-identical.
- The incumbent's defect, confirmed by a one-line counterfactual patch: it treats a skill that ran to completion as
  a placement that worked (52 → 69 of 80 with the patch; the stronger program 76).
- Harness-triggered synthesis from the incumbent and its recorded failures: validation 44 of 44, both gates passed,
  reserve 100 / 94 / 97, half the skills per episode (9 against 19.7 on validation). Frozen classification: standalone
  synthesis with declared lineage (47% of incumbent lines retained, threshold 50%). In behaviour it is a
  failure-driven structural redesign: the agent named the defect unprompted, verified effects physically, and found
  the obstruction mechanism behind the ineffective placements.

## Dynamic findings (AG008) and the learned-capability decision (AG009)

Under contact, obstructions move in 66 and 75 of 80 pulls at 1 and 5 obstructions, and simple predictors of the
block's displacement are no better than the training mean. The generated programs do not predict; they push an
unreachable hook into reach, bring it to the block with their own move sequences, pull, look and retry (median 3,
5 and 7 skills per completed episode). **AG009 was not run**: no decision in these families waits on a prediction
the programs lack, actions are cheap to repeat, observation is exact. Nothing was trained. Reopening criteria:
partial observation, irreversible or stochastic dynamics, costly skills, control problems below the skill level.

## Negative findings and corrections

- Memory transfer: not established (above).
- AG006's "earlier first program with memory": not a memory effect.
- The approved promotion gate refused a clearly better provider.
- **The development validation suite overstated quality in AG005–AG008**: its seeds lay inside the range the coding
  agent could test on (43 of 44 on validation against 87 / 78 held-out). Historical results are kept as they are;
  `src/robot_agent/isolation.py` now separates development, private selection and reserve instances at the
  simulator-server boundary and freezes candidates before selection (tests included). It is used from AG010 on.
- Qwen's per-skill orchestration loses tasks to its turn limit.
- Infrastructure corrections, never counted as acquisition: a simulator angle defect worked around; two adapter
  parameter-passing defects (hook family, and the generic adapter for AG010) found by zero-cost smoke checks before
  paid runs; a server reset bug; a planner-settings record; a logger.

## What changed, by kind

| Kind | In this campaign |
|---|---|
| A. Acquired computational capabilities | 9 generated programs selected (7 block storage, 2 hook); 5 of them registered by the agent inside a stream and reused there |
| B. Learned policies or models | none |
| C. Runtime orchestration configuration | task-family tags, family-aware request gate, research memory in the prompt, capability lifecycle states, bounded executor and repair-request interface (prepared) |
| D. Infrastructure and evaluation corrections | listed above |

## Relation to prior work

- **RHO (arXiv 2606.16458)** evolves a repository of code under paired minibatch acceptance with protected evaluator
  files and reports 70.0% on CaP-Bench. Our gates are the same idea for one capability; we add execution-bound
  proposals and found that a strict paired gate can refuse a better provider.
- **ASPIRE (arXiv 2607.00272)** stores validated repair knowledge from attributed failures and reports transfer
  with and without it. Our memory of eight general lessons from one family did not transfer measurably; ASPIRE's
  entries are tied to failure signatures and verified on the source task, which ours are not.
- **ENPIRE (arXiv 2606.19980)** has coding agents modify behaviour-cloning and RL training code on physical
  stations. We did not train; our evidence says skill-level programs suffice in these simulated families, which is
  a statement about the families, not about ENPIRE's setting.
- **EmbodiRSI (arXiv 2609.38905)** refines the policy and the experience that trains it (corrections from
  policy-reached failure states, failure-driven reset mixtures) with π0.5 in a real-to-sim-to-real loop, and reports
  no component ablations and no first-attempt against recovery split. Its mechanisms presuppose a learned policy; we
  found no learning opportunity and kept its four-arm data-collection comparison as a design for a harder
  environment (Appendices B, D and E were read only through a summary).
- **RegenHarness (arXiv 2609.27612)** demonstrates a commit-gated execution harness in one quadruped warehouse
  deployment and only *proposes* a protocol for self-improving the harness configuration ("no ablation or RSI
  results are reported"). We implement the same separations in simulation — state-bound single-use proposals,
  provider status apart from verified effect, goal verified against the original task, bounded recovery — and the
  AG006 incumbent shows what a program without the status/effect separation does. We do not let a generated
  capability certify its own success. Missing here: a predicted outcome per proposal and role-specific contexts.
- **Controlled Study (arXiv 2611.09030)**, six findings: (1) model differences emerge during self-learning — we
  used one coding model; (2) expert skills bound weak models and scaffold strong ones — our skills are the
  benchmark's, and both hook programs left the shipped sequence; (3) per-skill feedback beats per-motion and
  per-episode — ours is per-skill; (4) richer spatial representations help — we give absolute poses and every
  program derives its own relative geometry, an untested lever; (5) collision geometry is a bottleneck — the
  blocked-approach mechanism the repair agent found is of this kind; (6) curricula can accelerate or constrain —
  consistent with memory-conditioned runs starting better and then stalling, which we did not test causally.
- **Graph-as-Policy (arXiv 2607.05369)** compiles typed computation graphs from a skill library with per-node
  checks and no agent at deployment, and reports that raw Python from a single model collapses. Our generated Python
  did not collapse at the skill level in 2D with black-box experimentation; our registry lacks typed input and
  output schemas, and Qwen's per-skill loop is the costly part of deployment (the bounded executor is the minimal
  step in GaP's direction; no graph compiler was built).
- **Toward Recursive Self-Improvement in Physical AI (arXiv 2610.29677).** In its terms: AG005–AG008 show
  behavioural improvement of the learner; AG006–AG007 test a later-learning benefit of a retained artifact and do
  not establish one; AG007-R improves a learner again; none tests procedure improvement, R1 or R2. The coding agent
  writes task programs, so it is part of the learning procedure, not an improver. (Table 13 and the bodies of
  Sections 3.2–3.4 and 4.4 could not be retrieved; Section 2.2, Table 3 and the Figure 9 caption were read.)

## After the four experiments: runtime, Qwen-initiated repair, VABAR, AG010

| Item | State | Spend |
|---|---|---|
| **AG008-O, runtime orchestration** | closed. The per-skill loop loses tasks to its turn budget (14 and 16 of 20 at 40 turns, 18 and 18 at 100). A bounded capability executor, in which every action is still an issued and consumed proposal, completes the same tasks with about one-twentieth of the Qwen calls; its second version passed frozen gates on new seeds (17 and 19 of 20 against 14 and 17) and is recommended as the default runtime. `docs/agent_ag008o_findings.md` | $0 |
| **AG011-Q, Qwen-initiated repair** | closed. Qwen asked three times; the harness validated the deficiency, authorized one synthesis, passed the original promotion gate and promoted; stream 17 of 20; tasks after promotion 8 of 8; the three earlier failures recovered on retry (20 of 20 eventually); independent reserve seeds 294 of 300 against 229 of 300 (both 227, promoted only 67, incumbent only 2), with about half the skills per episode. The three deficiency cases cost 240 skill executions before the repair was authorized. Not a replication of AG007-R (same incumbent). `docs/agent_ag011q_findings.md` | $3.86 of $5 |
| **VABAR / RoboSimStudio** | measured locally. Tool Hanging level 1 feasible on the 16 GB GPU; Gear Meshing's scripted routine fails at load; vision-based policies need credentials. `docs/vabar_feasibility.md` | $0 |
| **VABAR-001, adapter study** | closed, zero API. Level 1, 20 episodes each: the scripted routine completes scissors 20, pliers 20, wrenches 16, screwdrivers 0; the privileged reference graph completes no wrench episode. `docs/vabar_001_adapter_study.md` | $0 |
| **VABAR-002 Phase A, wrench hanging through a black-box adapter** | checks pass (Phase B has since run: see its row below). The source-informed witness went from 3 of 10 to 10 of 10 (twice) and 12 of 12 (twice) on new development indices once the adapter exposed the ring and hook geometry and the witness steered the ring. The adapter had let the simulator run while the client was idle; corrected. Split frozen. Three decisions are with the user. `docs/vabar_002_phase_a.md` | $0 |
| **AG010, acquisition-procedure improvement** | closed. Improvement not supported under the frozen rules. Retrieval: P0 runs 20.0 and 47.0, P1 runs 46.0 and 0 (one P1 run fell under the registration threshold; its program measured 36.0 on the reserve), so the frozen harm rule is met by half a point and the measured values point the other way. P1 used about three times the simulator time. Dynamic obstruction: P0 59.3 and a failed acquisition; both P1 runs blocked on an infrastructure defect and have no reserve result. `docs/agent_ag010_findings.md` | $13.21 of $19 |
| **AG010-E, evaluation-only rescoring** | closed, separate from AG010's record. The frozen candidates under a runtime with deadlines: 382 of 850 reserve episodes reached the goal; the two runs within a procedure differ by more than the procedures do. `docs/agent_ag010e_results.md` | $0 |
| **VABAR-002 Phase B, autonomous acquisition of wrench hanging** | accepted. Two independent acquisitions, each a program completing 12 of 12 reserve configurations (two programs on the same 12 configurations, not 24 independent ones). Limits: one wrench model, narrow position jitter, privileged functional-part geometry, task-specific constants, no shown superiority over the shipped routine or the witness, no general hanging competence. `docs/vabar_002_phase_b_results.md` | $4.50 of $8 |
| **VABAR-003, observation sensitivity** | protocol frozen; programs A and B run, witness running; results not yet reported. `docs/vabar_003/protocol.json` | $0 |
| **VABAR-004, geometric transfer** | accepted negative result. Unadapted, the programs fail on the two smaller wrenches: 1 of 36 aliased episodes hung (the witness). `docs/vabar_004_results.md` | $0 |
| **VABAR-005, adaptation to other wrench geometry** | zero-API preparation approved and in progress; paid synthesis blocked pending its results | $0 |
| **VABAR-003, observation sensitivity** (update) | closed. 936 episodes: completed A 231, B 261, witness 260 of 312. About 4 mm of relative ring-hook error is tolerated by B and the witness, not by A; a common offset matters much less. `docs/vabar_003_results.md` | $0 |
| **VABAR-005** (update) | deferred, accepted. Fourteen-tool interface built and tested; the actual interface met the official goal on 3 of 6 generated layouts against the required 4; both rings reached their hooks in every evaluation; limited by step margin, settling and hold time. `docs/vabar_005_preparation.md` | $0 |
| **AG012, direct frontier execution against an acquired provider** | pilot closed. Exploratory, AMP-inspired, not AMP1. Direct execution (fresh conversation and interpreter per episode) completed 1 of 10 storage configurations for $1.76; the AG011-Q promoted provider completed 10 of 10 at no API cost. Break-even at the measured values about 5 executions under complete-lineage accounting ($8.18), highly sensitive to the direct success rate. D1 was held to 12 replies. `docs/agent_ag012_findings.md` | $1.76 of $6 |
| **AG012-B, reply-budget sensitivity of the direct baseline** | closed. Paired on AG012's ten configurations, one change (36 replies instead of 12): direct execution completed 4 of 10 (2 and 2 of 5) for $3.08, against 1 of 10. No episode used its 36 replies; five failures were ended by the unchanged cost cap's pre-call bound. Break-even against the provider's complete lineage moves from about 5 to about 11 attempted tasks. `docs/agent_ag012b_findings.md` | $3.08 of $6 |
| **AG013, notes-only experience memory (D2-N)** | closed and accepted. Four practice scenes with notes consolidation, notes frozen, then AG012's ten configurations: 9 of 10 against AG012-B's 4 of 10; one success became a failure. `docs/agent_ag013_findings.md` | $2.02 |
| Remaining balance | $5.2447, uncommitted; campaign closed, nothing authorized | – |

Kinds of result, kept apart: autonomous capability acquisition (AG005–AG008); capability accumulation with
retention (the streams); failure-driven redesign (AG007-R, AG011-Q); runtime orchestration improvement (AG008-O);
learning-procedure improvement (AG010: not supported); causal recursive self-improvement (not tested, not claimed).

## Future direction: R1 and R2

- **R1** — give the same research agent an earlier knowledge snapshot and the full one, matched new failure
  histories, tools and budget; each constructs a procedure; compare the reserve completion of matched synthesis runs
  on new families. Reusing an old task solution does not count.
- **R2** — let the improved research agent revise itself with the acquired histories; compare the successor with
  its unrevised parent and with a successor revised from the frozen snapshot, on new failures and matched learners;
  keep parent and candidates. A fixed-improver control and a frozen-knowledge control answer different questions and
  are kept apart.
- Throughout: protected evaluator, safety enforcement, sandbox and budget accounting stay outside what can be
  changed, and cost, simulator requests, wall-clock, human interventions, quality and retention are all reported.

## Where to look

`docs/agent_ag006_findings.md`, `docs/agent_ag007_findings.md`, `docs/agent_ag007r_findings.md`,
`docs/agent_ag008_findings.md`, `docs/agent_ag009_decision.md`; protocols and manifests under `docs/agent_ag00N/`;
`docs/agent_ag012_findings.md`, `docs/agent_ag012_analysis.md`, `docs/agent_ag012b_findings.md`,
`docs/agent_ag013_findings.md` (frozen notes in `docs/agent_ag013/memory/`), `docs/december_research_direction.md`;
budget authorization and transfers in `docs/agent_campaign/budget.json`. Commits (local, not pushed): AG006
`4ee645c`, AG007 `88cfefa`, AG007-R `cbc70a3`, AG008 and the AG009 decision `b264940`, AG013 protocol `fe8df20` and
results `72fb265`.
