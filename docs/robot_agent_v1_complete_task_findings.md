# V1 complete task — registered retreat → extraction → placement → native success on development seed 36 (accepted: successful development-scene demonstration)

Status: closed. One registered RoboCasa attempt on development seed 36, preceded by scratch development on seeds 36 and 18.
F042–F052 are unchanged; no monitor, threshold or controller was changed. No held-out scene was used.

**What this is.** A successful development-scene demonstration that the frozen pipeline can complete the native task end
to end. It is not a measured complete-task success rate and not a generalisation result.

## Final conclusion

- **Registered seed 36, one attempt, no retry:** base retreat → grasp → lift → extraction → lateral carry → forward
  carry → lowering → release → withdrawal → verification.
- **928 total control steps** against the extended 1,050-step horizon (retreat, extraction, placement and verification
  included). Outside the official 750-step horizon.
- **Native success:** the environment's own `_check_success()` was true on all 20 verification steps and on the final
  state.
- **Zero robot–fixture contacts** (per control step and per physics substep) **and zero execution monitor stops.**
- **Placement target:** +12 cm lateral offset, 24 cm shift, onto `counter_right_main_group_top_0`, chosen by a
  clearance-aware planner in the V1 adapter.
- **Scratch predicted the run:** 930 steps in scratch against 928 registered; clearances within 0.1 mm.
- **Recording did not affect execution:** retreat and extraction are identical, to the last recorded digit, to the
  camera-free F048 run of the same seed.
- **Classification:** accepted — successful development-scene demonstration.

**Evidence kinds**

| Kind | In this milestone |
|---|---|
| Registered simulation (`env.step`), native checker | one complete task, development seed 36 |
| Scratch simulation | seed 36 (two runs: straight carry, then clearance-aware) and seed 18 (two runs, control) |
| Held-out scenes | none |
| Physical validation | none |

## Pipeline (`v1_task_worker.py`; imports the frozen chain unchanged)

| Stage | Source |
|---|---|
| Base retreat | frozen F047, registered through the F047 bring-up backend |
| Handover (state gate, relative clock, total horizon) | frozen F048 adapter |
| Grasp generation, plan selection, extraction | frozen F045 / F046 |
| Placement (carry, lower, release, clear, withdraw, 20-step verification) and its monitors | frozen F042 `placement()` and `place_check` |
| Handover to placement | V1 adapter, below |

The V1 adapter adds only:

1. **Start condition.** Placement starts only if the grasp, lift and extraction checkpoints all passed, and never inside
   plan-selection rollouts.
2. **Placement shift and target geom** from the frozen F043 placement rule, applied to the cup as measured at the end of
   extraction (rear of the cup 2 cm behind the counter lip, 5 mm steps).
3. **Clearance-aware lateral offset.** Offsets 0, ±2, …, ±12 cm, smallest first. For each, the whole placement trajectory
   (lateral carry, forward carry, lowering, release with open fingers, clear, withdraw) is predicted kinematically with
   the frozen posture-model IK and clearance functions. Required of the prediction: carried-cup clearance ≥ 2.3 cm, arm
   clearance ≥ 2.0 cm, joint margin ≥ 0.10 rad, joint step ≤ 0.10 rad per checker sub-step, gripper ≥ 2 mm from the cup
   after release. The lateral leg is executed with the frozen carry tracker under the frozen carry monitors.
4. **The two attributes** the frozen `setup()` would set (carry-settle steps, cup-to-non-target geometry); `setup()` itself
   would re-plan.
5. **Budget gate.** Placement is declined if fewer than 260 of the 1,050 steps remain.

Execution thresholds are the frozen ones (carried-cup and arm clearance 1.8 cm, joint margin 0.05 rad, tracking, slip, pad
and contact rules). Stop handling is the frozen one. No retry, no replanning after motion.

Audit findings that shaped the adapter: placement targets are world-frame from the live hand pose and each action is
converted with the current base orientation, so the retreat does not enter; the base-drift reference is taken when
extraction begins, after the retreat; the reset-time base reference flagged in F048 (`base0_reset`) is used only by the
F042 restore-and-place helper and is not on this path.

## Development history (scratch, development seeds 36 and 18)

| Iteration | Adapter | Seed 36 | Seed 18 |
|---|---|---|---|
| 0 | straight carry (frozen placement as is) | monitored soft stop in the carry: cup 1.71 cm from a counter-top distractor (limit 1.8 cm); frozen latched hold settled, cup held | complete, 809 steps |
| 1 | clearance-aware placement target | **complete, 930 steps**, offset +12 cm | complete, 809 steps, offset 0, joint trajectory identical to iteration 0 |

One of the five approved iterations was used. Planner candidates on seed 36 (identical in scratch and registered):

| Offset | Outcome | Reason |
|---|---|---|
| 0, +2 cm | rejected | cup 1.43–1.53 cm from the distractor in the forward carry |
| +4 to +10 cm | rejected | cup 1.98–2.27 cm from the distractor (requirement 2.3 cm) |
| −2 to −12 cm | rejected | predicted joint margin 0.092–0.099 rad on the lateral leg (requirement 0.10 rad) |
| +12 cm | accepted | predicted cup clearance 2.51 cm, arm 3.62 cm, joint margin 0.141 rad, gripper to cup after release 2.26 cm |

## Registered run, seed 36

### Steps

| Stage | Phases | Steps |
|---|---|---|
| Base retreat and settle | retreat | 93 |
| Approach and grasp | transit, pre-grasp, descent, close, verify | 194 |
| Lift | lift-off, settle, checkpoint | 41 |
| Extraction | pitch-out withdrawal, lift, level, checkpoint | 307 |
| Lateral carry (+12 cm) | carry | 41 |
| Forward carry (24 cm) and settle | carry, carry settle | 83 |
| Lowering and settle | lower, settle | 33 |
| Release | release | 15 |
| Withdrawal | clear, withdraw | 101 |
| Verification | settle | 20 |
| **Total** | | **928 of 1,050** |

- Checkpoints: grasp, lift and extraction passed; placement sequence completed; released (pads off 5 steps into the
  release).
- Counters: true counter 928 at the end, extraction-relative 835, difference 93 (the retreat) throughout. The frozen
  horizon was set to the remaining 957 steps after handover. Handover gate bit-identical. Backstop guard not fired.
- Retreat: 1.05 cm, final arm clearance 3.60 cm.

### Predicted, scratch and registered

| Measure | Planner prediction | Scratch | Registered | Execution limit |
|---|---|---|---|---|
| Carried-cup clearance, placement | 2.51 cm | 2.79 cm | 2.79 cm | 1.8 cm |
| Cup to non-target geometry while lowering | 2.51 cm | 2.79 cm | 2.78 cm | 1.8 cm |
| Arm clearance, placement | 3.62 cm | 3.62 cm | 3.62 cm | 1.8 cm |
| Joint margin, placement | 0.141 rad | 0.125 rad | 0.125 rad | 0.05 rad |
| Arm clearance, extraction | – | 2.02 cm | 2.02 cm | 1.8 cm |
| Carried-cup clearance, extraction | – | 2.49 cm | 2.49 cm | 1.8 cm |
| Joint margin, extraction | – | 0.125 rad | 0.125 rad | 0.05 rad |
| Peak tracking error, extraction / placement | – | 6.8 / 3.0 mm | 7.1 / 3.0 mm | 30 mm free, 10 mm near |
| Peak in-hand rotation | – | 0.023 rad | 0.022 rad | 0.15 rad |
| In-hand drift while placing | – | 0.2 mm, 0.003 rad | 0.2 mm, 0.002 rad | 10 mm, 0.15 rad |
| Extraction steps | – | 543 | 542 | – |
| Placement steps | – | 294 | 293 | – |
| Total steps | – | 930 | 928 | 1,050 |

The planner's joint-margin figure covers the placement legs it predicts; the 0.125 rad minimum occurs at the start of the
carry, where extraction left the arm.

### Contacts, cup state and native success

| Item | Value |
|---|---|
| Robot–fixture contact | 0 control steps; 0 of 20,875 physics substeps |
| Monitor stops / holds | none |
| Base drift | at most 0.1 mm (limit 2 mm) |
| Cup above the counter before release | 1.7 mm |
| Cup on the counter | true step 797 |
| Cup contacts during verification | the target counter top only |
| Cup moved / tilted since placement | 2.7 mm / 0.009 rad (limits 10 mm / 0.10 rad); no motion on the last step |
| Final cup position | (3.932, −0.535, 0.952) m |
| Gripper to cup during verification | at least 0.317 m (threshold 0.25 m); no gripper–cup contact |
| Native checker evaluated on the live environment | 293 placement and verification steps |
| Native checker first true | true step 886 |
| Native checker during verification | true on each of the 20 steps |
| Native checker against the frozen re-implementation | agree on every step |
| Final state | `_check_success` true; counter contact true; gripper far true |
| Arm joint speed at the end of the run | up to 0.008 rad/s (still settling) |

## Camera recording

- **Isolation.** After each `env.step` the live state is read into a separate copy of the model with its own data,
  forwarded and rendered there. The live model, data and controller are never written. Collision geometry is hidden in
  the rendering copy only.
- **Non-moving check** at the reset state: live data and model bit-identical before and after rendering.
- **Executed-behaviour check** against the camera-free F048 integration run of the same seed: all 93 retreat rows
  identical; extraction 542 steps in both with the same phase at every step; zero difference in joint angles, hand pose,
  cup pose, finger positions, commanded actions, tracking and orientation error, arm and cup clearance and base drift.
  The only differing recorded field is the "steps remaining" bookkeeping (F048's integration run used the earlier
  backstop-only horizon form). No camera-free placement run exists for the last 293 steps; the scratch run agrees within
  two steps.
- **Output.** Three views (kitchen overview, drawer and counter close-up, wrist), 1280×720, 20 fps, H.264, 929 frames and
  46.45 s each: one frame at reset and one per control step, all three rendered from the same state. Each frame is indexed
  by true step and simulator time in the registered result. Recording overhead 18.5 s of wall time, outside control-step
  accounting.
- **Location.** `traces/v1_task/registered/video/{overview,closeup,wrist}.mp4` (gitignored; pinned by sha256 in
  `docs/v1_task/trace_manifest.json`).

## Limitations

1. **One development scene, one attempt.** This is not a success-rate evaluation.
2. **Outside the official 750-step horizon.** Success is claimed only under the extended 1,050 steps.
3. **The placement target was tuned on seeds 36 and 18** and evaluated nowhere else.
4. **The placement solution sits at the edge of the search.** +12 cm was the only feasible offset; +6 and +8 cm missed
   the 2.3 cm requirement by under a millimetre. With no feasible offset the adapter declines placement.
5. **The F049 lattice fallback was not exercised** in the registered hero run. The registered chain is built on F047 and
   F048; on seed 36 the primary planning pass selects a plan.
6. **End-of-run arm joint speed up to 0.008 rad/s.** The run ends after the 20 verification steps, not at verified rest.
7. **Frozen hard-stop behaviour remains in use.** A hard stop during carry or lowering would issue no further command
   (see F051). The F052 experimental protective hold was not used, and stop handling during placement was not exercised
   in the registered environment.
8. **Privileged simulator geometry and object state** (meshes, contacts, object poses) are used throughout.
9. **The retreat depends on simulated friction regularisation** (F047).
10. **No physical robot validation.**

## Evidence and integrity

- Frozen F042–F052 files (44) verified against `docs/f049/freeze_v1.json` and the F051 and F052 manifests before the
  scratch runs, before and after the registered run, and at closeout. F048, F049, F051 and F052 trace manifests intact.
- The registered run used the candidate frozen in `docs/v1_task/freeze_v1.json`; worker and client equal the freeze and
  the registration. The approved registration differs from the preserved unapproved copy in `approved`, `approval` and
  `approved_at` only.
- `docs/v1_task/`:
  - `freeze_v1.json`; `registrations/` (scratch, unapproved and approved registered);
  - `results_registered/seed_36.json` (complete result, native-checker summary, camera frame index);
  - `results_scratch_iter0/`, `results_scratch_iter1/` (seeds 18 and 36 each);
  - `checks/camera_check_final.jsonl` (non-moving camera check), `checks/v1_task_worker_iter0.py.txt` (the adapter before
    the clearance-aware target);
  - `stills/` (four reduced stills from the registered videos, for orientation only);
  - `trace_manifest.json` — pins every file under `traces/v1_task` (gitignored), including the full registered trace with
    the per-step native-checker records and the three videos.
- Implementation: `v1_task_worker.py`, `v1_task.py`.
- Disclosed: the scratch registration predates the clearance-aware target; iteration 1 ran in the client's development
  mode with frozen hashes verified and the worker snapshot kept. In the scratch report for seed 36 the native predicate's
  first true step was first given as 795; that was extraction-relative, the total was 888.
- Simulator: RoboCasa `3443cdf3`, robosuite `5ce6643f` (1.5.2), MuJoCo 3.3.1; environment unchanged since F047.
