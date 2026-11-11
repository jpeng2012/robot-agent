# F041: Scripted RoboCasa OpenDrawer skill (open(container_id)), horizon optimization and joint-limit monitor

Status: **complete**.

- **Scope:** evaluation-only workers and harnesses at the repo root. No production code (`src/`), agent, prompt or skill contract
  changed.
- **Excluded:** no Swift calls, policy training or dataset downloads. F040 is untouched.

| Phase | Content |
|---|---|
| 0 | Read-only compatibility audit |
| 1 | Scripted skill v1, physical validation |
| 2 | Official-horizon audit |
| 3 | v2 free-space lookahead |
| 4 | Joint-limit diagnostic |
| 5 | v3 joint-limit monitor and closeout |

## Task and configuration

- **Task:** RoboCasa native `OpenDrawer` (behavior "open", `TOP_DRAWER`).
  - Layout 1 / style 1, lightwheel objects, one seed per worker process.
  - RoboCasa's own robot placement beside the drawer; the left or right side is chosen by the task.
- **Robot and controller:**
  - PandaOmron, robosuite composite controller `HybridMobileBase`.
  - Arm: `OSC_POSE` delta in the base frame, kp 150, critically damped, null-space posture `joint_kp` 10 toward the reset posture,
    no joint-limit avoidance.
  - Base and torso: zero commands. 20 Hz, 12-D action.
  - Environment: robosuite 1.5.2, RoboCasa 1.0.1 (`3443cdf3`), MuJoCo 3.3.1, `robocasa` conda env.
- **Drawers seen:**
  - `stack_1_main_group_4` (0.50 m wide; "left" seeds).
  - `stack_4_main_group_2` (0.70 m; "right" seeds).
  - Both are 0.60 m deep, joint damping 10, no spring.
- **Native success:** RoboCasa `_check_success`, i.e. opening fraction ≥ 0.95 of 0.55 × depth (≥ 0.3135 m of travel).
- **Agent contract (unchanged):** the existing `open(container_id)` skill through `validate_call` / `verify`.
  - The drawer is one `kind="container"` object with `open = _check_success()`.
  - Its pose is the static housing centre in the robot-base frame; `holding` is always None.
  - Handle poses, joint values, fractions and trajectories are worker-internal.
  - Agent-visible failure details carry no joint, fraction or handle values (selftest-checked).
  - The leak scan was clean on every state.

## Skill (v1, `f041_drawer_worker.py`, `cd8aac2b…`)

The skill is a bounded state machine using privileged fixture geometry:

1. **Identify** the drawer, its slide joint (opening direction from the joint axis) and the handle bar (the handle collision geom
   farthest along the opening direction).
2. **Reach check.** Kinematic, on a scratch MjData copy: damped-least-squares IK continuation along the exact interpolated path
   (≤ 1 cm / 0.03 rad substeps), with joint-limit margins ≥ 0.05 rad and a contact check at every substep.
   - Both grasp rolls are tried; the feasible roll with the larger margin is chosen.
   - If neither is feasible: `OUT_OF_WORKSPACE` before any motion.
3. **Approach.** Lateral move (current orientation) → transit with slerped orientation → descend → approach.
4. **Close** and verify both finger pads on the handle.
5. **Pull** in commanded steps of ≤ 4 mm, monitoring pad contact (10 steps without contact = slip), bar-to-grasp distance
   (1.5 cm), stall (40 steps) and safety.
6. **Release:** open → back off → rise → settle 40 steps.
7. **Verify** from simulator state:
   - fraction ≥ 0.95 and `_check_success`;
   - gripper open with no contacts;
   - base drift ≤ 2 mm and counter objects ≤ 5 mm;
   - the drawer's object still inside.

**Contact policy.** Gripper geoms may touch the target handle's collision geoms only during the approach, close, pull, open and
back-off phases. Every other robot–fixture, robot–object or arm–base contact is a violation (stop, open, back off, rise;
`POSTCONDITION_FAILED: safety_abort`). No `set_door_state` or joint writes occur outside the isolated E0 diagnostic.

## Phase 1 results (v1)

**E0 (seeds 0–19, no motion)**

- **Threshold test:** passes on all seeds. My independent fraction, RoboCasa `_check_success` and the agent-visible `open` agree
  at 0, 0.5, 0.94, 0.949, 0.951, 0.96, 1.0 and after `set_door_state(1, 1)`.
- **First transit plan (preserved): infeasible.** "Rotate in place, then move straight" pinned a joint, although IK solutions
  exist for every waypoint.
- **Revised plan** (lateral move, then slerped transit; grasp roll chosen by the reach check): reachable on **17/20 seeds**.
  - Seeds 5 and 14: the lateral path hits the fridge door handle.
  - Seed 11: joint limit in transit.
  - All three are left-side placements at the wider drawer.

**E1 (seed 0; three attempts, each failure preserved with a worker snapshot and a registration amendment)**

| Attempt | Outcome | Cause | Fix |
|---|---|---|---|
| 1 | Fail at fraction 0.80 | A 260-step pull budget sized for the commanded 4 mm per step; the arm achieves ~1.0 mm per step | Budget = travel / 0.5 mm per step |
| 2 | Reported failure with the drawer open (0.999) | The pull's only exit was fraction ≥ 1.0; it plateaued at 0.9988 and the stall check aborted | Pull completes at 0.98 or on servo convergence |
| 3 | **Success** | — | — |

**E2 (seeds 13, 15, 1, 2, 3, registered before E1; controller frozen)**

- **5/5 successes**, final fraction 0.983–0.985, 0.3243–0.3249 m of joint travel.
- Both pads on the handle for the whole pull; 0 safety events.
- Base drift 0.20–0.39 mm, counter disturbance ≤ 1.2 mm.

## Phase 2: horizon audit (read-only)

- **No horizon inside the environment.** The environment itself never terminates: `Kitchen` defaults to `horizon=1000,
  ignore_done=True`.
- **Where 750 comes from.** It is RoboCasa's registered `OpenDrawer` task horizon (`get_task_horizon`). It is enforced by the
  official runner: LeRobot's `RoboCasaEnv` sets `_max_episode_steps` from the registry, `lerobot_eval.py` loops while
  `step < max_steps`, and success is checked after every policy action, ending the episode at the first success.
- **Units.** One policy action = one `env.step` = 0.05 s = 25 MuJoCo steps of 0.002 s.
- **v1 under that protocol.** The v1 worker ran with an unbounded horizon. First native success was at episode steps **777–805**
  (the 10 reset settle steps included), i.e. **not valid under the official protocol**. The fraction at step 750 was 0.79–0.87.
  - Pre-pull phases took 456–483 steps, of which lateral + transit were ~320–350.
  - The pull to 0.95 took 306–314 steps.

## Phase 3: v2 free-space lookahead (`f041_drawer_worker_v2.py`, `0b6fb079…`)

**What changed (only these):**

- **Bounded lookahead in `lateral` and `transit` only.** The commanded substep is at most 4 ahead (≤ 4 cm / 0.12 rad) of the
  reached one, along the same reach-checked substeps. Tracking falls back to v1 behaviour if the hand is > 2 cm from the planned
  line.
- **Official-style accounting:** robosuite `env.timestep` from reset (reset steps included), `_check_success()` after every
  action, and the motion stops at 750 if there is no success yet.
- **Diagnostics:** per-step joint and collision margins; the lost "grasp roll" event is fixed.

**Offline checks:**

- 10/10, after fixing a lookahead livelock found by the synthetic test.
- v2 E0 reach check, grasp roll, threshold test and agent state are byte-identical to v1 on all six test seeds.

**Results (seeds 0, 13, 15, 1, 2, 3; once each)**

| Seed | v1 first success | v2 first success | v2 skill end (episode step) | Final fraction |
|---|---|---|---|---|
| 0 | 780 | **670** | 828 | 0.9826 |
| 13 | 777 | **668** | 827 | 0.9843 |
| 15 | 787 | **676** | 834 | 0.9835 |
| 1 | 800 | **686** | 844 | 0.9827 |
| 2 | 805 | **696** | 855 | 0.9832 |
| 3 | 791 | **684** | 842 | 0.9845 |

- **Savings:** 107–114 steps per seed. Lateral saved 24–29 and transit 79–85; descend changed by −2 to +1; every other phase
  is unchanged.
- **Margin under the official criterion:** all six succeed by step 750, with 54–82 steps to spare.
- **Safety and disturbance:** 0 slips, stalls, fallbacks or safety events. Base drift 0.13–0.30 mm; counter disturbance
  matches v1.

**Benchmark success ≠ full skill completion.** Release, retreat and verification finish at episode steps **827–855**, after the
750 horizon, on every seed. The official runner ends the episode at the first success while the gripper still holds the handle,
so this does not affect benchmark success. A protocol that required the full skill within 750 steps would fail.

## Phase 4: joint-limit diagnosis

**Paired replay.** A logging-only wrapper (`f041_drawer_diag_worker.py`) replayed seeds 15, 1 and 3 once under v1 and once
under v2. All six replays are **bit-identical** to the original E2 records.

**What is at the limit:**

- Only **robot0_joint2** (shoulder) reaches its configured lower limit of −1.7628 rad, the standard Panda limit.
- It is enforced as a soft MuJoCo constraint (zero margin, solref 0.02, solimp width 0.001).
- Minimum margin −0.0004 to −0.0005 rad, i.e. the constraint is engaged under load (not a numerical artifact).
- Duration: 48–69 steps below 0.02 rad, in approach / close / early pull.
- All other joints stay ≥ 0.59 rad from their limits.

**Not caused by v2:**

- v1 and v2 have identical margins and durations.
- Their postures differ in free space (0.05–0.18 rad) but converge within 0.0003 rad by the end of the approach.

**Cause:**

- The low handle (z 0.785 m), close beside the base, plus OSC redundancy resolution (a weak posture term, no limit avoidance)
  drive the shoulder to its limit.
- The scratch-IK reach check has no posture term and predicted ≥ 0.09 rad. Its approach-end posture differs from execution by
  up to 0.64 rad, so **the reach check is optimistic about joint margins**.

**Effect on tracking: none measured.**

- Orientation error ≤ 0.010 rad.
- Off-axis deviation ≤ 1.5 mm during the pull.
- Bar to hand ≤ 3.3 mm, with two pads on the handle throughout.
- Arm/gripper clearance (mobile-base geoms excluded) ≥ 1.75 cm, hand to counter top.

**Diagnostic caveat.** The v2 collision metric included mobile-base geoms. Its "2 mm" reading was the base feet resting on
the floor; the Phase 4 wrapper excludes base geoms.

## Phase 5: v3 joint-limit monitor (`f041_drawer_worker_v3.py`, a subclass of the unchanged v2)

**Design.** v3 overrides only bookkeeping: `info`, `_track` / `_hold` (record the reference line before delegating), `_log`
(the monitor) and `open_drawer` (wrap and report). No motion, controller, grasp, pull, contact, reach or horizon code is
overridden.

**Thresholds** (registered before testing and derived from the six v2 runs' nominal tracking error: free-space max 14.7 mm,
near-handle max 3.9 mm, hold max 1.7 mm):

| Setting | Value |
|---|---|
| Warning | any arm joint margin < 0.05 rad. Recorded per joint and phase with duration and minimum; never a failure by itself |
| At limit | margin < 0.005 rad |
| Tracking error | distance of the grip site from the active segment's reference line |
| Abort | at limit **and** tracking error > 0.010 m (near-handle and hold phases) or 0.030 m (lateral, transit) for 10 consecutive monitored steps |

On abort: v2's recovery, then `POSTCONDITION_FAILED` "safety_abort: the arm reached a joint limit and could not follow the
planned motion" (no values in the detail).

**Offline checks: 17/17.**

- Normal margins give neither a warning nor an abort.
- The nominal F041 pattern (joint 2 at −0.0005 rad for 69 steps, error ≤ 3.9 mm) is warning-only.
- A sustained error at the limit aborts on the 10th step; transient spikes shorter than 10 steps do not.
- Large error without a limit, or in the warning band, does not abort.
- Free and near thresholds are applied separately; another joint or the upper-limit side is detected.
- Static: only bookkeeping is overridden.
- Worker-level positive control: a stubbed 39 mm deviation at the limit aborts with value-free recovery.
- Worker-level negative control: warning only.

**Physical check (same six seeds, once each):**

- Motion is **bit-identical to v2**: the same first-success steps (668–696), postconditions and final checks, and no aborts.
- Warnings fired only for joint 2:
  - seeds 15, 1, 3: approach / close / pull, 83–110 steps below 0.05 rad, minimum −0.0004 to −0.0005 rad;
  - seed 2: back-off / retreat, 32 steps, minimum 0.0041 rad.
- Tracking error while at the limit was ≤ 3.9 mm, with 0 steps over threshold.
- The worst error was always in free-space transit (≤ 14.5 mm, all margins ≥ 0.77 rad).
- **Gap:** the harness did not save the monitor summary block in the records; the statistics are recomputed from the per-step
  trace fields v3 did record (`docs/f041/v3/monitor_from_trace.json`).

## Limitations and remaining risks

- **One kitchen** (layout 1 / style 1), two drawer fixtures, one handle style; privileged fixture geometry and joint state; no
  perception.
- **Small samples:** six seeds, one run each; no rate claims.
- **Unreachable seeds:** 3/20 E0 seeds are unreachable from RoboCasa's placement with this path and are refused before motion.
- **Joint 2 saturates** at its lower limit on half the seeds during the grasp. Any harder target would exhaust the arm's
  redundancy:
  - a lower drawer, a farther handle, a different placement;
  - **reaching into the drawer for later cup retrieval.**

  The scratch-IK reach check does not predict this (it is optimistic), and the v3 monitor detects failure only *after* tracking
  degrades. A controller-aware reach prediction or a posture-target change needs a separately versioned and validated controller.
- **Untested physically:** the slip, stall, contact-abort and joint-limit-abort paths. Only the E1 attempt-2 abort path ran,
  and it worked.
- **The official runner is emulated** inside our worker (robosuite `env.timestep` plus a per-action `_check_success`), not run
  through LeRobot itself.
- **Partial opening:** a drawer pulled partway and released stays partly open (no spring); the skill reports failure but does
  not close it.

## Artifacts

**Code** (repo root, evaluation-only):

| File | Role |
|---|---|
| `f041_drawer_worker.py` | v1 |
| `f041_drawer_worker_v2.py` | v2 |
| `f041_drawer_worker_v3.py` | v3 (subclass of v2) |
| `f041_drawer_diag_worker.py` | Phase 4 logging wrapper |
| `f041_drawer.py` | client and harness: selftest, E0, E1, E2; `F041_WORKER=v2\|v3\|diag` |
| `f041_v2_offline.py` | v2 offline checks |
| `f041_v3_offline.py` | v3 offline checks |

**`docs/f041/`:**

- registrations with amendments;
- E0 and E2 summaries;
- offline-check results;
- the nominal-tracking derivation;
- the Phase 4 analysis;
- the v3 monitor statistics;
- the v1 attempt worker snapshots and the v1 harness snapshot;
- `trace_manifest.json`: sha256 of all 89 raw trace files and of every docs copy.

**Raw traces** (gitignored): `traces/f041_drawer_v1/`, `traces/f041_drawer_v2/`, `traces/f041_drawer_v3/`, `traces/f041_diag/`,
and `traces/f041_drawer_v1_*.log`.
