# DDCE mechanism maturity matrix (after ATT3-P1b)

2026-12-22. Desk update, CPU only. Replaces the matrices in [FOUNDATIONAL_MECHANISM_REVIEW.md](FOUNDATIONAL_MECHANISM_REVIEW.md) §2 and
[att2/P0_DESIGN.md](att2/P0_DESIGN.md) §7, which stay as history. Earlier figures are quoted from those records, not recomputed.

**Columns.** *Implemented*: tested code exists. *Development*: a run showed it on data its author could see. *Transferred*: it held on
cases the author had not seen. *Retained*: stored with evidence and used later. *Reused*: used in a different task.
*Autonomous*: happens inside the loop without a person deciding.

**Marks.** ● shown; ◐ partly, or in one narrow setting; ○ not shown; AG = shown only in the older 2D test domain.

| # | Mechanism | Implemented | Development | Transferred | Retained | Reused | Autonomous | Main remaining limitation |
|---|---|---|---|---|---|---|---|---|
| 1 | Detecting failure, verifying success | ● | ● in development, by the trusted scorer | ◐ stacking, V2 | ● | ◐ | ◐ | At run time, only stacking and V2 can check their own result |
| 2 | Attributing failures (ATT1) | ● | ◐ harness faults 14 of 14; task failures 20 of 82 | ○ | ● first stage | ○ | ◐ | Too little observable evidence for most task failures |
| 3 | Gathering diagnostic evidence (ATT2) | ● | ○ not qualified: +0.031 [−0.182, +0.230] over passive rules | ○ | ● probes and snapshots | ◐ in ATT3 | ○ | More looking did not improve the choice of fix |
| 4 | Testing fixes by executing them from the same state (ATT2-D2, ATT3) | ● | ● 13, 20 and 36 cases | n/a | ● | ● three studies, one test world | ● once authorized | One simulator; re-creating a state costs a replay |
| 5 | Identifying a missing capability | ◐ gap reports | ◐ **one correct diagnosis** (posture), one mostly wrong (opening) | ○ | ○ | ○ | ◐ proposed, never tested | ATT1 scored 0 of 5; no step checks a gap report |
| 6 | Generating interventions from existing actions (ATT3) | ● | ● 2 of 15 beyond every control tested | ◐ one fragile case of 16 | ○ | ○ | ● in session | A finer deterministic search would probably match it |
| 7 | Acquiring a new physical skill | ● program interface (M10 tasks) | ● stacking, switch turning | ◐ stacking 21 of 22 unseen scenes; switch 34 of 40 (p 0.0625) | ◐ stacking | ○ | ● within a session; target chosen by people | One session per task. Not possible in the V2 test world, where only fixed skills can run |
| 8 | Improving through revision | ● | ◐ one reproducible gain in nine (P1b); stacking 7 to 16 of 18 | ○ in P1b | n/a | n/a | ● | No control without feedback |
| 9 | Selecting and composing | ● | ● | ◐ | ● | ◐ | ◐ | Physical composition shown once |
| 10 | Keeping capabilities, promotion, rollback | ● | AG | AG | AG | ○ | AG once | Nothing promoted in M10. `p1b_artifact.retain` skips the paired gate and must be fixed first |
| 11 | Reuse that helps a later task | ● library, discovery | ○ | ○ | ● | ○ | ◐ when instructed | No benefit shown in M10 (K1: 9, 8, 9 of 12) |
| 12 | Independent evaluation | ● | ● | ● | ● | ● | ◐ | People choose panels and thresholds |
| 13 | End-to-end cycle | ○ | ○ | ○ | ○ | ○ | ○ | See below |

## What is missing for one useful autonomous cycle

A cycle is: fail → name the gap → acquire → verify independently → keep → reuse. Three links are missing; the rest exists at a basic level.

1. **A check on the gap claim** (row 5). Before acquiring anything, test the agent's stated reason with one cheap discriminating test.
   P1b shows why: of two specific claims, one was right and one mostly wrong.
2. **A guarded way to run a new action in the V2 test world** (row 7). Agents could propose new actions in P1b but never run one.
   This needs a motion interface with a declared envelope and an independent monitor.
3. **One retention followed by one measured reuse** (rows 10 and 11): qualify a capability on new cases, store it, then show it helps on another task.

[ATT4](att4/ATT4_P0_DESIGN.md) addresses 1 and 2 first; 3 only if something qualifies. The check for link 1 is designed in [GAP_DIAGNOSIS_FRAMEWORK.md](GAP_DIAGNOSIS_FRAMEWORK.md).

**Update, same day.** ATT4-P1 has run ([report](att4/p1/ATT4_P1_REPORT.md)): two hand-written actions recovered all four cases they were meant for. No mark above changes: they were written by hand, on exposed cases, and restored access or got round the planner's hand shape. No new physical skill was shown.

## Closed; not reopened

- ATT1 attribution rules and ATT2 active probes: limits are documented; the parts in use are kept.
- Structured against ordinary feedback (P1b's B against C): inconclusive with two sessions each, and studied at larger scale by others.
- Door-state estimation (OS1 to OS4) and object-size correction (F061).
- Tuning the P1b search programs.
