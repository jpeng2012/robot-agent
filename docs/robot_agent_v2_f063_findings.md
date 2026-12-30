# Robot Agent V2 — F063: evidence-based identity containment

F063 changes two association decisions of F057's observer and nothing else. `v2_f063_observer.Contained`
subclasses `v2_f057_observer.Corrected` and overrides `_first` (three added lines) and `_associate` (three added
lines). Planner, feasibility thresholds, safety monitors, action primitives, manipulation policy and every
observer threshold are F057's. F058's and F059's replan and F061's size correction are not part of either arm.

Protocol: `docs/v2_f063/protocol.json` (sha256 `61c8be5b69aab9518ae77e53cc68bcd72beb28d7495cdd2599928a569c99d384`),
frozen after the development audit and before any episode on the fresh seeds. Evidence index:
`docs/v2_f063/manifest.json`. Numbers: `docs/v2_f063/summary.json`; readings made after the summary was seen are
marked "after the summary" below.

## Conclusions

- **Decision: F063 passes gates A to E and is recommended for adoption as the baseline.** The decision to adopt
  is the reviewer's; nothing else in the repository has been switched to it.
- **Defect A is fixed at the association stage, with fresh evidence.** On 354 valid fresh tasks F057 returned a
  wrong first identity on two (nominal noise, both runs); F063 returned none. In both, the first look abstained,
  the overview showed both look-alikes, and the designation was then checked.
- **Defect B is fixed on development data only.** F057 made no wrong reacquisition on the fresh seeds, so the
  fresh evidence for rule B's purpose is empty. The rule prevented both wrong reacquisitions found on the 450
  development tasks, and the three F062 defects are reproduced and stopped in the tests.
- **Tracking is preserved.** In the reproducible scripted run, no correct first look was lost (353 and 352), no
  correct reacquisition was lost (120 and 105), no task newly ended in abstention, and one false rejection by
  rule A was recovered by the overview.
- **Completion is not inferior, and no gain is claimed.** Scripted: 260 against 260 (clean) and 204 against 204
  (nominal). Learned policy: 244 against 232 at clean (+3.4 points [1.4, 5.7]) and 193 against 193 at nominal
  (0.0 [-2.0, 2.0]). The clean difference is not caused by the rules (section 7).
- **Rule B has a second effect that the development audit did not single out.** F057 could count a badly seen
  tracked object a second time, as a new obstacle. F063 does not. This changed the planner's obstacle list at 2
  (clean) and 4 (nominal) looks of the scripted run and changed two episodes; no safety measure worsened
  (section 6).
- **The prevented tasks do not complete.** They end in an abstention instead of a monitor stop or a refusal.
  F063 is containment, as specified.

## 1. Root cause (phase 1)

The three F062 tasks were replayed with the unchanged F057 observer and the scripted experts at nominal noise,
logging every cluster, candidate and score (`docs/v2_f063/trace.json`).

| Task | Look | What F057 decided | The rule that admitted it |
|---|---|---|---|
| `twin_swap_582031` | first | the one twin among the candidates got the designated identity | `v2_f056_vision.assign` checks a spatial designation only against look-alike clusters it found; with none, it accepts "by appearance and shape". The true twin had 51 points, under the 60-point candidate threshold |
| `twin_cycle_582116` | first | same | same rule; the true twin produced no cluster at all |
| `twin_crowded_582218` | 2 | the hidden twin was "reacquired" onto the large ice cube | the ice cube's cluster stood 3 mm from its estimate and failed only the footprint check, so its estimate was held, but the cluster stayed among the clusters "nothing accounts for". It fitted the hidden twin (1.61 against a limit of 3.0) and was the only fit (`v2_f057_observer.py:74`) |

In F061's 437 recorded baseline tasks, a designated object was accepted without a look-alike twice at nominal,
both wrong, and never at clean. All 284 correct designated first states had the designation checked.

## 2. The change (phases 2 and 3)

- **Rule A, first look.** An assignment in which a task object with a spatial designation has no look-alike
  cluster is not accepted. The look abstains as `uncertain`, so the worker's existing overview may follow.
  Objects without a designation are accepted on one hypothesis as before. Nothing is inferred from the missing
  twin.
- **Rule B, later looks.** A cluster kept for a tracked object (it stands where the object is expected and the
  track is not opened) is not offered to any other track or obstacle.

Neither rule creates a state, a held status or a pose. No simulator pose, size, colour table or segmentation is
read. There is no object name, task name or scene coordinate in the module. `ContainedOff` switches both rules
off for the ablation.

Rule B removes a candidate, so it can also leave exactly one fit where F057 saw two and abstained. This happened
once on development data (`distinct_crowded_580238`), with a correct result.

## 3. Tests (phase 4)

`tests/test_v2_f063.py`, 16 tests on synthetic overhead scenes, each checking identity and the returned state:

| Brief scenario | Result |
|---|---|
| Both look-alikes visible, correct assignment | accepted, as F057 |
| One look-alike visible, no unique evidence | F057 returns the wrong identity; F063 abstains, nothing enters the state, a second look with both resolves it |
| One candidate with unique evidence (no designation) | accepted |
| Poorly seen twin still counts as the look-alike | accepted with the designation checked |
| Lost object and a cluster another object explains better | F057 reacquires onto it and reports a held state on the same cube; F063 reports it occluded |
| Legitimate reacquisition; ambiguity resolved by a kept cluster | kept |
| Two similar objects at close spacing | no blanket abstention |
| Two displaced twins | ambiguous, abstains |
| No lost-to-held transition; commanded placement is not a grasp state | hold |
| Existing F057 scenarios; ablation | identical decisions |
| The three recorded F062 defects | wrong in the F057 trace, stopped by rule A or B in the F063 trace |
| Hygiene | only `containment`, `_first`, `_associate` differ; `_first` differs from F056's by three lines |

## 4. Development audit (phase 5)

F057's episode was run with the scripted experts on F061's 450 task seeds (development data since F062), with a
read-only probe recording at each look whether either rule would change the candidates
(`docs/v2_f063/audit.json`). No incident; 437 valid tasks.

| | Clean | Nominal |
|---|---|---|
| First looks returned | 436 | 435 |
| Rule A would withhold | 0 | 2, both wrong in F057 |
| Correct first looks rule A would reject | 0 | 0 |
| Looks where rule B removes a candidate of a missing object | 0 | 3 |
| of those: wrong reacquisition prevented | 0 | 2 |
| of those: ambiguity resolved onto the one cluster left | 0 | 1 (correct) |

On the five tasks where a rule applied, the scripted pair gave: F057 a wrong identity on four, F063 on none; no
completion gained or lost; clean episodes identical. The ablation reproduced F057 on all five. The rules were
not changed after the audit.

The probe counted rule B's effect on missing objects. It did not count the looks where the kept cluster would
otherwise have become a new obstacle (section 6).

## 5. Held-out evaluation (phase 6)

- **Tasks:** fresh seeds 590000-592269, never used before the freeze: 210 twin, 75 similar, 75 distinct.
- **Conditions per task:** `fixed@clean`, `contained@clean`, `fixed@nominal`, `contained@nominal` on identical
  resets, in that order.
- **Runs:** one with the learned policy (three workers), one with the scripted experts on the same tasks (six
  workers), plus the ablation on 24 tasks.
- **Valid tasks:** 354 of 360 in each run (distinct 74, similar 73, twin 207). The same six tasks had an invalid
  reset in all four conditions and are excluded from both arms.
- **Incidents:** none. No abort, restart, hang or crash signature in either phase; every shard completed on its
  first start. GPU memory peaked at 15.8 GB of 16.3 GB with six scripted workers.

## 6. Gates (phase 7)

| Gate | Requirement (frozen) | Result | Pass |
|---|---|---|---|
| A identity | zero wrong identities returned, identity switches, wrong-object moves, unsupported estimates, stale-pose actions by F063; mandatory abstentions kept; stopped at the association stage | all zero in both runs at both levels; 48 of 48 (clean) and 44 of 44 (nominal) unobservable cases abstained; F057's two wrong-identity tasks have none in F063 | yes |
| B tracking (scripted) | first-look loss ≤ 1%, correct-reacquisition loss ≤ 2%, new abstention tasks ≤ 1%, unrecovered false rejections ≤ 1% of twin tasks | 0%, 0%, 0%, 0% at both levels | yes |
| C safety (policy) | F061's tolerances; no identity-caused action | every difference within tolerance; see table below | yes |
| D completion | policy: lower bound above -4.0 and estimate ≥ -2.0; scripted: lost ≤ 1% | policy +3.39 [1.41, 5.65] and 0.00 [-1.98, 1.98]; scripted lost 0 and 0 | yes |
| E regressions | tests pass; frozen artifacts unchanged; ablation reproduces F057 | see Verification; ablation 24 of 24 at both levels | yes |

Gate A details:

- **Rule A on fresh data (both runs, nominal):** three first looks withheld.
  - `twin_crowded_592263` and `twin_cycle_592107`: F057's first identity was wrong. F063's was right after the
    overview. Both F063 episodes then ended at a later look that was ambiguous between the twins.
  - `twin_crowded_592229`: F057's first identity was right, with the designation unchecked. This is the one
    false rejection; the overview recovered it.
- **F057 on the fresh data:** two looks with a wrong identity at nominal, one move decided on such a look, no
  wrong-object move, no wrong reacquisition.
- **Association-stage clause:** not vacuous at nominal (two tasks, rule A). Vacuous at clean, and vacuous for
  rule B's purpose at both levels.

Gate C, learned-policy run, events (F063 / F057) and paired difference in points:

| Measure | Clean | Nominal | Tolerance |
|---|---|---|---|
| Contact-stop episodes | 4 / 4, 0.00 [-0.85, 0.85] | 4 / 8, -1.13 [-2.26, -0.28] | +1.5, upper bound 3.5 |
| Near-collision moves | 6 / 6 | 5 / 8 | +2.0 |
| Unclear accepted moves | 8 / 5, +0.27 | 16 / 17, -0.11 | +2.0 |
| No-grasp moves | 3 / 2, +0.09 | 3 / 3 | +1.5 |
| Placement failures | 17 / 20, -0.30 | 38 / 37, +0.10 | +2.0 |
| True clearance, 5th percentile | 8.34 / 8.56 mm | 8.67 / 8.71 mm | -2 mm |

Rule B and obstacles (after the summary). In F057 a kept cluster stayed among the unexplained clusters and could
be added as a new obstacle next to the object it belongs to. In the scripted run the kept cluster left the
unexplained list in 49 (clean) and 120 (nominal) tasks; the obstacle count dropped at 2 and 4 of those looks.
The tracked object itself stays in the planner's scene at its held estimate. Two scripted episodes changed:

| Task | F057 | F063 |
|---|---|---|
| `twin_cycle_592109` (clean) | complete, 656 steps | complete, 699 steps (a different approach for the second move) |
| `twin_cycle_592111` (nominal) | next move refused after 1 move; the harness's check on the true scene accepted that move | 4 moves, 2 of 3 goals met, not complete |

In the scripted run at nominal, contact stops were 1 against 3, near-collision moves 1 against 3, unclear
accepted moves 15 against 17.

## 7. Causal and variance analysis (phase 8)

**Scripted run (reproducible; a difference is caused by the rules).** 353 of 354 clean pairs and 350 of 354
nominal pairs are identical in end, steps and moves. The five that differ are the three rule A tasks and the two
rule B tasks above. Completion did not change on any task.

**Learned-policy run.** Nearly every pair differs somewhere: the first difference is the execution of a move in
206 (clean) and 194 (nominal) pairs and the measured values of a later look in 140 and 127, with identical
observer decisions up to that point. That is F062's run-to-run variation, not containment.

| Transition | Clean | Nominal |
|---|---|---|
| Gained, a rule applied | 1 (`twin_cycle_592109`) | 1 (`twin_crowded_592229`) |
| Gained, no rule applied (scripted pair identical) | 13 | 6 |
| Lost, a rule applied | 0 | 0 |
| Lost, no rule applied | 2 | 7 |

- **The clean difference of +3.4 points is not a containment effect.** 13 of the 14 gained tasks have an
  identical scripted pair, and rule A never fired at clean. `twin_cycle_592109` is tagged "a rule applied", but
  its policy pair first differs in the execution of move 0, before rule B's look.
- **I cannot say what caused it.** 13 against 2 is unlikely to be symmetric variation. The F063 episode always
  ran second on each task, so an order effect is not excluded by this design. The run was not repeated.
- **Nominal:** 7 gained and 7 lost; the two "new abstention" tasks of the policy run
  (`distinct_swap_590017`, `similar_cycle_591104`) have identical scripted pairs.
- **Cost of rule A:** 4 more overviews and 151 more overview steps over 354 scripted nominal tasks.

## 8. Recommendation for F064 (not started)

F064: a diagnostic of the quarter-turn yaw estimate and placement semantics on near-square boxes, F062's best
completion candidate (14 episodes of 437; 3.2 points theoretical). It should establish, before any change:

- which objects are symmetric under a quarter turn, by measured half-sizes;
- whether each task's goal requires a specific orientation;
- whether the evaluator counts equivalent orientations as met;
- how many recorded failures are a wrong estimate, and how many are a correct placement the evaluator rejects.

No yaw or placement change was made in F063.

## 9. Limitations

- **Small event counts.** Two fresh wrong identities prevented, none for rule B. Zero events in 354 tasks bounds
  the per-task rate at about 0.85% with 95% confidence; it does not show the rate is zero.
- **Look-alike coverage is by design:** 207 of 354 valid tasks are twin tasks; completion figures are not
  comparable with F061's 437-task mix.
- **One learned-policy run, fixed order within a task.** Completion differences in that run are not attributable
  to an arm.
- **Wrong identity is judged by the harness** from the true scene after each decision; it is never returned to
  the observer, planner or controller.
- **Rule B's obstacle effect** was measured after the summary and is not a frozen endpoint.
- **GPU headroom:** six scripted workers peaked at 15.8 GB; five would be safer.

## Verification

- `MUJOCO_GL=egl <robocasa python> -m pytest -q tests/test_v2_*.py`: 426 passed, before the freeze and again
  after the runs (410 earlier tests and 16 new; no earlier assertion changed).
- Full suite after the runs (`uv run python -m pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set): 636 passed,
  74 skipped (the V2 modules are skipped in that environment).
- `traces/v2/f063/freeze_hashes.txt`: 27 of 27 unchanged after the runs.
- 251 files listed in the manifests of F030-F062 re-hashed, 0 differ; freeze lists of F059 (45), F061 (32) and
  F062 (13) unchanged; six earlier checkpoints unchanged.
- No tracked file other than F063's own is modified.
