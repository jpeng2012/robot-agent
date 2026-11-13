# F050 — Grasp generation and extraction-aware grasp selection (diagnosis only; closed — no justified grasp-generation or ranking implementation under current constraints)

Status: closed as a diagnosis-only milestone. Development seeds 0–79 only; scratch simulation only. Nothing was implemented.
F042–F049 are unchanged. No held-out seed (80–259) was inspected or used.

## Conclusion

- **Baseline:** frozen F049 completes 38/80 scratch extractions on development (within 1,050 total steps). 42/80 remain.
- **No demonstrated additional success** from increased grasp limits, larger rollout budgets or searched paths.
- **Expanded-limit test:** eight selected difficult scenes were rerun with the frozen pipeline and limits raised by
  configuration only (up to 60 grasps, 30 rollouts, path search for every grasp). All 115 additional rollouts were
  rejected; no scene was recovered; about 69 minutes of planning compute.
- **Grasp skew remains useful as a ranking signal, not as a hard rejection criterion.** Aligned grasps pass the rollout
  filter far more often than skewed ones, but skewed grasps occasionally pass, and the rollout filter already decides.
- **New grasp or approach generation has an uncertain and likely small benefit** under the current geometry and safety
  contract: an estimated 0–3 development scenes for new approach generation and 0–2 for denser grasp sampling, both
  low confidence and neither tested.
- **Classification:** closed — no justified grasp-generation or ranking implementation under current constraints.

## Safety contract

The existing 1.8 cm gripper and carried-object clearance rule and every other safety threshold are unchanged. Most of the
remaining failures hinge on that clearance rule against the counter; **relaxing the clearance contract was considered a
separate safety-contract question and was not approved.**

## Failure classification (the 42 unfinished development scenes, F049 arm)

| Mechanism | Scenes | Count |
|---|---|---|
| No valid grasp pose: the counter overhang blocks every gripper pose, or none is reachable | 1, 3, 14, 19, 25, 26, 47, 67, 73 | 9 |
| No continuous approach: gripper poses exist, every approach route fails | 28, 39, 77 | 3 |
| Carried-object clearance infeasibility: tall cup under the 1.8 cm carried-cup rule | 6, 12, 23, 43, 44, 45, 49, 56, 66, 69 | 10 |
| Skew-only grasps: aligned poses are blocked by the counter | 2, 8, 13, 17, 30, 41, 42, 57, 63, 79 | 10 |
| Planning: aligned grasp exists, no extraction path even with search | 10, 11, 38 | 3 |
| Planning: aligned grasps exist only with a discontinuous approach | 34, 50 | 2 |
| Dynamic instability: aligned grasp and path exist, rollouts predict slip or tracking failure | 33, 71, 78 | 3 |
| Execution monitor stop (tracking error at the start of the descent) | 40 | 1 |
| Retreat decline (fixed-part clearance floor) | 51 | 1 |

"Aligned" means pad faces within 1.5° of the handle's side faces. Scene-level records (cup model and height, depth under
the counter, generation funnel, pool sizes, aligned and continuous-approach counts, plans, rollouts, which limits bind) are
in `docs/f050/diagnosis.json`.

Notes on individual groups:

- **No valid grasp pose.** In all twelve no-grasp scenes the cup sits 4–11 cm under the counter overhang. In nine, no
  floating gripper pose clears the counter by 1.8 cm, or the few that do have no inverse-kinematics solution.
- **Skew-only grasps.** The generator tried 3,300–7,700 poses per scene, including handle-aligned tilts of 10–60°; 85–98%
  were rejected for gripper clearance to the counter or cabinet top.
- **Dynamic instability.** Seeds 33 and 71 share one cup model; their aligned grasps slip late in every rollout.

## Skew as a ranking signal (all 104 rollouts of the F049 development run)

| Grasp skew | Rollouts | Accepted |
|---|---|---|
| ≤ 1.5° | 51 | 36 |
| 1.5°–20° | 22 | 2 |
| > 20° | 31 | 1 |

35 of the 38 completed development extractions used an aligned grasp. The pipeline already orders by skew and lets the
rollout filter decide, so ranking by the full extraction sequence would mostly reorder candidates that the rollout rejects.

## Expanded-limit diagnostic (scratch, single pass, limits raised by configuration only)

The 12-grasp cap or the 8-rollout budget binds in seeds 10, 33, 38, 57, 71 and 78; seeds 13 and 50 were added as the other
declined scenes with sizeable pools.

| Seed | Grasps planned | Plans (template + searched) | Rollouts | Accepted |
|---|---|---|---|---|
| 10 | 30 | 12 + 3 | 14 | 0 |
| 13 | 11 | 4 + 2 | 4 | 0 |
| 33 | 13 | 3 + 9 | 7 | 0 |
| 38 | 35 | 27 + 2 | 28 | 0 |
| 50 | 3 | 2 + 1 | 2 | 0 |
| 57 | 7 | 1 + 5 | 6 | 0 |
| 71 | 47 | 41 + 4 | 30 | 0 |
| 78 | 36 | 10 + 22 | 24 | 0 |

115 rollouts, 0 accepted; rejections were mostly predicted in-hand slip. In the other unfinished scenes with a grasp pool
the limits never bind, so F049 already evaluated every candidate.

## Estimated recoverable development scenes

| Lever | Estimate (of 80) | Basis |
|---|---|---|
| Candidate reranking or rollout-budget reallocation | 0, at most 1 | measured: 0 of 8 where limits bind |
| Expanded search of existing grasp candidates | 0 beyond F049 | same measurement, search on for every grasp |
| New approach generation (aligned grasps removed by the approach-continuity filter; scenes 28, 39, 77) | 0–3, low confidence | not tested; no evidence a continuous route exists |
| Denser grasp sampling | 0–2, low confidence | not tested; the counter blocks most poses |

29 of the 42 unfinished scenes (no valid pose, tall cups, skew-only) are out of reach without a change to the clearance
rule or a different manipulation strategy.

## Limits of these conclusions

1. **Development scenes only.** Nothing was checked on any held-out block.
2. **The expanded-limit diagnostic is a single pass** with search enabled for every grasp, not the F049 two-pass fallback.
3. **Shared scratch simulator:** rollouts and the baseline results come from the same model.
4. **No proof of universal geometric infeasibility.** Grasp poses are sampled on a discrete grid; a finer sampling or a
   different approach strategy could find poses or routes that were not tested.
5. **No physical safety validation and no native task-success validation**; no registered episode.

## Unresolved opportunities (not started, not approved)

- **Approach generation:** continuous approach routes for aligned grasps that the continuity filter removes, and for the
  three scenes with gripper poses but no route.
- **Clearance-contract analysis:** whether the 1.8 cm rule against the counter is the right contract. This is a safety
  decision, not an engineering workaround.
- **Alternative manipulation strategies:** for cups under the overhang and tall cups (for example moving the cup before
  grasping it).

## Next engineering priority

Integrated verification, in the registered environment, of hard stops and carried-phase stops after an F047 retreat
(the open items from F048).

## Evidence

`docs/f050/diagnosis.json` (classification, scene records, rollout statistics, compact expanded-limit results) and
`docs/f050/expanded_limits_diagnostic.py.txt` (the diagnostic script: frozen pipeline, configuration overrides only). The
scene records are computed from results already pinned by `docs/f049/trace_manifest.json` and from the recorded development
grasp files (hashes in the scene records). The raw expanded-limit outputs stayed in the session scratchpad; only the
compact copy is kept.
