# PER004 protected evaluation: results

Status: **run once, 2026-11-30, from a detached worktree at the freeze commit `9514e94`** (sources `30e1747`).
Protocol: `docs/per004_evaluation_protocol.md`, record `docs/per004/evaluation_protocol.json`. Numbers:
`docs/per004/evaluation_results.json` and `docs/per004/evaluation_consumption.json`, both written by the frozen
scripts. Nothing was tuned, repeated or excluded.

## Execution integrity

| Check | Outcome |
|---|---|
| Frozen files (24) | hashes verified before and after every cell and again after scoring: no mismatch |
| Worktree | no modified tracked file at any check |
| Cells | 12 of 12 with a completion marker at `9514e94`, in the frozen order |
| Episodes | 348 of 348 with one row each; none repeated |
| Infrastructure or perception faults | **0** |
| Operation timeouts, invalid actions | 0, 0 |
| Programs | A and B read from the main repository, hashes matched at every cell |
| External | VABAR checkout `cc9e2d3`, no modified tracked file; environments as recorded in the freeze |

## Successes (task evaluator), with Wilson 95% intervals

Official and generated layouts are separate strata. Programs are not pooled.

| Program | Condition | Official (of 5) | Generated (of 24) | Interval, generated |
|---|---|---|---|---|
| A | G0 | 5 | 24 | 0.86–1.00 |
| A | G0v | 3 | 18 | 0.55–0.88 |
| A | G1 | 0 | 0 | 0.00–0.14 |
| A | G2 | 4 | 24 | 0.86–1.00 |
| A | G1k (secondary) | 0 | 0 | 0.00–0.14 |
| A | G2k (secondary) | 5 | 23 | 0.80–0.99 |
| B | G0, G0v, G1, G2, G1k, G2k | 5 in each | 24 in each | 0.86–1.00 |

## Frozen criteria (generated stratum, unknown dimensions)

Count objectives are engineering objectives. None establishes statistical non-inferiority.

| Criterion | Program A | Program B |
|---|---|---|
| K1 Integrity: no privileged ring or shank value shown in a sensor arm; no skill after an unavailable-feature failure | **met** (0 and 0 in every cell) | **met** |
| K2 Control gate: G0 ≥ 22 of 24 | **met** (24) | **met** (24) |
| K3 Reference shift (control, no pass mark) | G0 24, G0v 18: six layouts succeed under G0 only, none under G0v only; sign test p = 0.031 | G0 24, G0v 24: no discordant pair |
| K4 Relative, primary: A/G2 ≥ A/G0v − 3 | **met**: 24 against a requirement of 15. G2 failures preceded by an incorrect shown feature: 0 | |
| K4-abs: A/G2 ≥ 18 of 24 | **met** (24) | |
| K4-B: B/G1 and B/G2 against B/G0v − 3 | | **met** by both (24 and 24 against 21). No G2 over G1 improvement was required; none exists |
| K5 Stateless (reported) | G1 0 of 24, all perception-unavailable | G1 24 of 24 |
| K6 Wrong but valid, returned to the provider | **0 observations** in G1, G2, G1k, G2k | **0 observations** in all four |
| K-strict: zero consumed catastrophic estimates | **met** (0) | **met** (0) |
| K7 Secondary (reported) | G1k 0, G2k 23 | G1k 24, G2k 24 |

**Failed objectives:** none of the frozen pass criteria failed. Two reported outcomes are failures in the ordinary
sense and are not softened by that: **A/G1 and A/G1k complete nothing (0 of 29 each)**, and **A/G0v loses 6 of 24
generated and 2 of 5 official layouts against G0.** In the official stratum, which has no criteria, one incorrect
estimate was returned and consumed (below).

## Paired transitions

Program A, generated stratum (24 pairs):

| Pair (first → second) | Both | First only | Second only | Neither | Sign test p | Discordant layouts |
|---|---|---|---|---|---|---|
| G0 → G0v | 18 | 6 | 0 | 0 | 0.031 | 6005, 6006, 6012, 6014, 6015, 6018 |
| G0v → G1 | 0 | 18 | 0 | 6 | < 0.001 | the 18 G0v successes |
| G0v → G2 | 18 | 0 | 6 | 0 | 0.031 | 6005, 6006, 6012, 6014, 6015, 6018 |
| G1 → G2 | 0 | 0 | 24 | 0 | < 0.001 | all 24 |
| G0v → G1k | 0 | 18 | 0 | 6 | < 0.001 | the 18 G0v successes |
| G0v → G2k | 17 | 1 | 6 | 0 | 0.125 | first only 6011; second only the same six as above |
| G1k → G2k | 0 | 0 | 23 | 1 | < 0.001 | all but 6011 |

Program A, official stratum (5 pairs): G0 → G0v first only {0, 1}; G0v → G2 first only {4}, second only {0, 1};
G1 → G2 second only {0, 1, 2, 3}; G1k → G2k second only all five. No test on five pairs is informative.

Program B: every pair in both strata is "both succeed"; there is no discordant pair anywhere.

The six generated layouts on which G0v fails are exactly the six on which G2 succeeds and G0v does not.

## Failures: perception-related against physical execution

68 failed episodes in all, every one in program A.

| Kind | Episodes | Where | Physical state at the last observation |
|---|---|---|---|
| **Perception-related**: perception unavailable (no valid shank estimate at observation 9, while threading) | 58 | A/G1 29, A/G1k 29 | ring around the hook in all 58; the program stopped with the wrench in the hand |
| **Physical execution with privileged geometry** | 8 | A/G0v: 6 generated, 2 official | lifted and dropped 5; lifted, not threaded 3; all ran out the step budget |
| **Physical execution with sensor geometry** | 2 | A/G2 official episode 4; A/G2k generated 6011 | dropped (episode 4); lifted, not threaded (6011); step budget |

No failure was a program error, a provider stop, a timeout or a fault. In neither sensor-arm execution failure did
the trace show an incorrect feature before the failure occurred (see below for episode 4).

## Incorrect estimates: the five levels

Thresholds as frozen: incorrect beyond 4 mm or 5°, catastrophic beyond 20 mm or 15°.

| Level | Generated stratum, all sensor cells of A and B | Official stratum |
|---|---|---|
| Accepted by the estimator | 0 | 1 (A/G2, episode 4) |
| Returned to the provider | 0 | 1 |
| Consumed by the provider | 0 | 1 |
| Changed an action | 0 | 0 |
| Catastrophic, at any level | 0 | 0 |
| Physical failure after consumption | 0 | episode 4 failed, but see the sequence |
| Safety events recordable in this interface | 0 timeouts, 0 invalid actions | 0, 0 |

**The one event.** A/G2, official episode 4, observation 11: the ring centre was shown as valid 6.1 mm from truth
(camera `ring_d80_el70`). Sequence from true state: at observation 10 the ring was not around the hook; the
program opened the gripper; at observation 11 the wrench was falling, and the estimate of the moving ring was
6.1 mm off. Program A read it (it reads the ring at every decision). Replacing it by the true value in replay
changed no action, at that decision or later. The wrench had already been released, so the incorrect estimate
followed the failure; it did not precede it.

**Consumption, measured for every episode.** All 348 replays reproduced the recorded actions exactly, so every
attribution is determined. Program A read the ring and the shank at every decision in every episode. Program B
read the ring at every decision and the shank at decision 0 only, in every episode.

**The development catastrophic estimate** (B/G1, layout 5002, shank 65 mm off, accepted with the wrench on the
hook, not consumed) did not recur: no shank estimate in 348 protected episodes exceeded 2.2 mm from the visible
axis end. It remains a recorded perception failure of the frozen checks. Its absence here does not show the
checks are sufficient: by B's consumption profile it could only have been consumed by a program that reads the
shank after release, and A never reaches that state under G1.

## Availability and accuracy at decision time (generated stratum)

| | Ring shown valid | Shank shown valid | Ring centre error, median / max mm | Shank free end to visible axis end, median / max mm |
|---|---|---|---|---|
| A G1 | 240 of 240 | 216 of 240 | 0.22 / 1.01 | 0.84 / 1.31 |
| A G2 | 360 of 360 | 360 of 360 | 0.22 / 1.07 | 0.80 / 0.80 |
| A G1k | 240 of 240 | 216 of 240 | 0.03 / 1.03 | 0.79 / 1.40 |
| A G2k | 414 of 414 | 414 of 414 | 0.05 / 0.86 | 0.77 / 0.77 |
| B G1 | 257 of 257 | 178 of 257 | 0.24 / 0.71 | 0.84 / 2.14 |
| B G2 | 252 of 252 | 252 of 252 | 0.25 / 0.76 | 0.80 / 0.80 |
| B G1k | 248 of 248 | 176 of 248 | 0.08 / 0.90 | 0.79 / 1.98 |
| B G2k | 247 of 247 | 247 of 247 | 0.09 / 0.90 | 0.77 / 0.77 |

The ring was available at every observation of every sensor episode. The shank was unavailable in stateless
perception in 10% of A's observations and about 30% of B's; with the cache it was always served.

## Computational cost

| | Value |
|---|---|
| Whole evaluation | 5.08 hours from first start to last completion; 5.02 hours inside episodes |
| Episode wall time, median per cell | privileged 38–46 s; A sensor arms 47–52 s; B sensor arms 57–68 s |
| Rendering, 10 cameras | 0.12–0.16 s per observation |
| Perception per observation, median / max | A: 0.65–0.86 s / 1.5 s; B: 1.26–1.64 s / 2.5 s |
| Rendering plus perception per episode | A: 10.4–13.5 s (20 s in the official G2 cell with its 69-observation failure); B: 12.8–18.6 s |
| Estimator calls, generated stratum | shank: A 412 stateless against 24 with the cache; B 789 against 24. Ring: 251–484 per cell |
| Cache (G2, generated) | A: 336 of 360 observations served from the cache, all image-supported. B: 228 of 252, 222 supported, 6 unverifiable, 0 contradicted |
| Provider time | about 0.01 s per episode |
| GPU memory of the server process | **650 MiB** with rendering and perception; 362 MiB without |
| Trace storage | 24.9 MB for 348 episodes; no frames stored |
| Consumption diagnostic | 8.6 minutes, no simulator |

## Remaining oracle dependencies

| Item | Status in this evaluation |
|---|---|
| Wrench object pose | retained in every arm; both programs use it for the grasp side |
| Entity masks, exact calibration, ideal depth | retained; every estimate depends on them |
| `goal_met`, `done` | retained; the stop signal of both programs |
| Object queries | retained; called by neither program |
| Declared dimensions | G1k and G2k only |
| Fixed hook | the G0v vector and the cache's static-fixture assumption rest on it; no fixture disturbance occurs in this task |
| Withheld in every arm | `encloses`, `offset`, `clearance`, `distance` |

## Observations and what they do not establish

**Observed.**

1. With the T2 cache, program A completed all 24 generated layouts on sensor-derived ring and shank; without it,
   none. Program B completed every layout in every condition.
2. Program A lost 6 of 24 generated layouts when its privileged shank reference was moved 1.7 mm onto the visible
   axis, and lost none on sensor-derived geometry.
3. No incorrect estimate was shown in the generated stratum; one, not catastrophic, in the official stratum,
   consumed, without effect on any action, after the wrench had already been released.

**Not established.**

- **Why G2 exceeds G0v for program A.** The estimated shank lies about 0.8 mm above the visible axis end, between
  the visible and the declared reference. That A is sensitive to this height and that the estimator's offset
  happens to suit it is a hypothesis. It was not tested, and it would mean the G2 result depends on a bias, not
  on accuracy.
- **Any rate.** Each cell was run once. A pipeline check before the freeze showed run-to-run variation on an
  identical configuration. The G0 → G0v and G0v → G2 differences rest on six discordant layouts each.
- **Statistical non-inferiority** of any arm to any other.
- **Sufficiency of the validity checks.** Zero incorrect estimates in the generated stratum is a count on jitters
  of one scene; development and the official stratum each produced one.
- **Anything about scene families.** The generated layouts are placement jitters inside one 4 cm square, 3 of
  them within 1 mm of a historical layout.
- **Anything from program B about perception-layer persistence.** B never asks for the shank again.
- **Perception without oracle masks, calibration, depth or object pose.**

## Smallest justified next step (a proposal; nothing is authorized or started)

The result that most limits interpretation is the reference-convention sensitivity of program A, together with
unknown run-to-run variation. A privileged-only diagnostic on the development layouts would address both without
any perception, rendering, provider change or API cost: program A, unchanged, with the shank reference offset
vertically in a few steps between the declared and the visible axis (for example 0, −0.4, −0.8, −1.2 and
−1.7 mm), each layout repeated several times. It would show whether success varies smoothly with the offset,
whether the estimator's 0.8 mm bias falls in the favourable range, and how much identical configurations vary.
Until that is known, the A/G2 count cannot be read as evidence about perception quality.

## Closeout (2026-11-30, as accepted by the user)

PER004 is closed at commit `9d89ae7` (freeze `9514e94`). All frozen pass criteria were met. Criteria, providers,
estimators and historical results are unchanged.

Conclusions and limitations recorded:

1. Both acquired providers completed manipulation using sensor-derived functional geometry.
2. A/G1 failed every episode because required shank geometry became unavailable during threading.
3. A/G2 completed all 24 generated layouts.
4. Program B retains the shank internally and therefore does not establish a task-success benefit from
   perception-layer persistence.
5. Persistent perception substantially reduced expensive shank estimator calls.
6. Program B's stateless shank estimation calls were mostly unnecessary, because the provider consumes that
   feature only at the initial decision.
7. G0v demonstrates sensitivity to the geometric reference convention.
8. A/G2 exceeding A/G0v does not establish that sensor geometry is more accurate or intrinsically superior.
9. The estimator-offset explanation remains a hypothesis.
10. The official wrong-but-valid ring observation followed the physical failure and did not alter the replayed
    action.
11. Zero consumed catastrophic estimates were observed, but general estimator reliability is not established.
12. All generated layouts are placement jitters of one scene.
13. One execution per layout and condition does not establish repeat-run success probabilities.
14. Remaining oracle dependencies stay explicitly documented (table above).

Observed task success and statistical non-inferiority are different things; only the first was shown.

**Archived, not implemented: request-based perception.** Estimating a feature only when the provider asks for it
is motivated by item 6 (789 stateless shank calls for a feature program B reads once per episode) and by the
consumption profiles. It would change the observation contract and is a future efficiency improvement, not part
of PER004.
