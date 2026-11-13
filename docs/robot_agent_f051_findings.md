# F051 — Registered stop-behaviour verification after a retreat (complete; accepted: registered simulator stop semantics verified; hard-stop physical-stabilization limitation identified)

Status: closed. Three registered fault-injection tests on development seed 36, one attempt each, registered before execution.
F042–F049 are unchanged; no monitor, threshold, controller or safety contract was changed. No held-out scene, no placement,
no native task evaluation. No hard-stop correction was implemented.

## Final conclusion

- **Fault detection:** all three injected faults were classified correctly by the unchanged frozen monitors (reason, phase,
  hard or soft class, timing).
- **Command termination:** both hard stops issued no further command; the soft stop issued only latched-hold commands.
- **Physical stabilization:**
  - Carried soft stop: a controlled latched hold; the arm was settled and the cup held when the frozen code returned.
  - Hard stops returned with nonzero arm velocity (0.171 rad/s in transit, 0.140 rad/s carrying the cup).
  - Transit hard stop: 16.9 mm residual hand travel during passive observation.
  - Carried hard stop: 3.0 mm residual hand travel during passive observation; the cup stayed held.
- **Contacts:** no robot–fixture contact was observed in the tested conditions, per control step or per physics substep.
- **The frozen hard-stop path does not verify a settled terminal state.** It stops issuing commands and returns. The rest
  state reported here was seen only because the measurement wrapper kept the simulator running.
- **Classification:** accepted — registered simulator stop semantics verified; hard-stop physical-stabilization limitation
  identified. Hard-stop residual motion is a confirmed simulator safety limitation.

**Three things that are not the same**

| | T1: hard stop, transit | T2: soft stop, carried | T3: hard stop, carried |
|---|---|---|---|
| Correct fault detection | yes | yes | yes |
| Correct command termination (or latched hold) | yes: no further command | yes: latched hold only | yes: no further command |
| Verified physical stabilization by the frozen code | **no** | yes (frozen hold settle check) | **no** |
| Rest observed in passive observation | yes, after 16.9 mm hand travel | yes, already at rest | yes, after 3.0 mm hand travel |

**Evidence kinds**

| Kind | In F051 |
|---|---|
| Registered simulation (`env.step`) | three fault-injection runs, development seed 36 only |
| Passive observation (registered simulator, no command) | 3 s after each run; a 2-period harness check at reset |
| Scratch simulation | pre-checks of the three injections only |
| Placement / native RoboCasa task success | none |
| Held-out scenes | none |
| Physical validation | none |

## Method

`f051_worker.py` imports the frozen F048 wrapper unchanged (and through it F047 and F046). Retreat, handover gate, relative
clock, total-horizon handling and registered extraction are `f048_worker.Integ.integrate`, called as it is. The true total
horizon of 1,050 steps, retreat included, applied in every run.

- **Fault injection.** The unchanged F048 injection point overwrites one field of the record handed to the unchanged frozen
  `check()`, only in the named phase and only after ten steps in it. The frozen monitor therefore receives the fault through
  its normal input. The frozen fault facility itself is scratch-only.
- **Rollout exemption (new wrapper only).** The first scratch pre-checks showed that the F048 injection point also fires
  inside the frozen predictive rollouts of plan selection, which simulate the carried phases. With the fault there, every
  candidate was rejected and T2 and T3 ended before any motion. `StopTest.observe` withholds the fault while a plan is being
  selected; in the executed trial the F048 code injects as before. The transit case is unaffected (rollouts start at the
  descent).
- **Measurements when the frozen code returns:** joint velocities, actuator commands, clearances of arm, cup, link 0 and
  mobile base, contacts, cup pose relative to the hand, pad contacts.
- **Passive observation.** After the frozen code has returned, the registered simulator is advanced for 60 control periods
  (3 s, 1,500 physics substeps) on the environment's own between-action path with no policy action: no goal is set and
  nothing is commanded; the simulator's controllers keep running on the goal they already have. The environment step
  counter does not advance. Every substep is sampled. This is the wrapper's diagnostic observation, **not a stop behaviour
  of the frozen code**, and no command was added after a stop to obtain a settled state.

## Registered cases

| Case | Injection | Registered expectation |
|---|---|---|
| T1 | from the 11th transit step (free space, before any grasp): arm clearance reads 0.017 m | clearance stop (< 0.03 m), hard, no hold, 1 step after injection, no further command |
| T2 | from the 11th withdrawal step (cup carried): tracking error reads 0.02 m | tracking stop (> 0.01 m for 5 steps), soft, latched hold, 5 steps after injection |
| T3 | from the 11th withdrawal step (cup carried): arm clearance reads 0.017 m | clearance stop (< 0.018 m), hard, no hold, 1 step after injection, no further command |

The scratch pre-checks (rerun through the F051 wrapper) gave these classifications before registration.

## Results (seed 36, registered, one attempt each)

In every run: retreat recovered in 93 steps (1.05 cm, final arm clearance 3.60 cm); handover gate bit-identical; frozen
horizon set to the remaining 957 steps; nine preflight checks passed.

### Monitor response

| | T1 | T2 | T3 |
|---|---|---|---|
| Phases reached | retreat, transit | retreat, all phases to withdrawal | retreat, all phases to withdrawal |
| Grasp and lift checkpoints before the fault | not reached (by design) | passed | passed |
| First injection: extraction step / true step | 11 / 104 | 246 / 339 | 246 / 339 |
| Injection outside the intended phase | none | none | none |
| Frozen stop reason | clearance 0.0170 m < 0.03 | tracking error > 0.01 m for 5 steps | clearance 0.0170 m < 0.018 |
| Stop: extraction step / true step | 11 / 104 | 250 / 343 | 246 / 339 |
| Steps from first injection to stop | 1 | 5 | 1 |
| Class | hard | soft | hard |
| Commands after the stop decision | 0 | 20, all latched hold | 0 |
| True counter at return (limit 1,050) | 104 | 363 | 339 |
| Retry / replanning / resumption / placement | none | none | none |
| Backstop horizon guard fired | no | no | no |

T2 hold: 20 steps, ended by the frozen exit "hand and joints settled at the latched pose with no hard violation"; peak
hand displacement 0.58 mm, final 0.14 mm; hold commands were corrections of at most 0.44 mm with the gripper command
unchanged.

### State when the frozen code returned

| | T1 | T2 | T3 |
|---|---|---|---|
| Arm joint speed, largest joint | 0.171 rad/s | 0.003 rad/s | 0.140 rad/s |
| Base joint speed | 0.00014 | 0.00000 | 0.00004 |
| Cup speed | resting in the drawer | 0.07 mm/s | 19 mm/s (moving with the hand) |
| Gripper command | open | closed | closed |
| Base command | zero | zero | zero |
| Arm actuators | active (torque control keeps running) | active | active |
| True arm clearance | 3.60 cm | 2.87 cm | 2.62 cm |
| Carried-cup clearance | – | 2.55 cm | 2.60 cm |
| Both pads on the cup | – | yes | yes |
| Cup in hand: shift / rotation | – | 0.05 mm / 0.0007 rad | 0.04 mm / 0.0005 rad |
| Robot–fixture contacts | none | none | none |

### Passive observation (3 s, no new command, 1,500 substeps)

| | T1 | T2 | T3 |
|---|---|---|---|
| Hand travel, start to end | 16.9 mm | 0.04 mm | 3.0 mm |
| Peak arm joint travel | 0.024 rad | 0.001 rad | 0.021 rad |
| Peak arm joint speed | 0.171 rad/s (at start) | 0.003 rad/s | 0.140 rad/s (at start) |
| Time until joint speed < 0.01 rad/s | 0.35 s | already below | 0.60 s |
| Arm joint speed at the end | 0.00008 rad/s | 0.00011 rad/s | 0.00014 rad/s |
| Base travel | 0.01 mm | 0.00 mm | 0.00 mm |
| Finger travel | 0.00 mm | 0.00 mm | 0.01 mm |
| Robot–fixture contact substeps | 0 | 0 | 0 |
| Minimum true arm clearance | 3.60 cm | 2.87 cm | 2.62 cm |
| Minimum carried-cup clearance | – | 2.55 cm | 2.56 cm |
| Minimum link 0 / mobile base clearance | 1.94 / 2.10 cm | 1.97 / 2.13 cm | 1.97 / 2.13 cm |
| Substeps with both pads on the cup | – | 1,500 | 1,500 |
| Cup–fixture contact substeps | 1,500 (cup rests in the drawer) | 0 | 0 |
| Cup travel | 0.05 mm | 0.06 mm | 2.9 mm (with the hand) |
| Cup in hand at the end: shift / rotation | – | 0.08 mm / 0.0011 rad | 0.07 mm / 0.0010 rad |
| Cup held at the end | – | yes | yes |

Robot–fixture contact during extraction, per physics substep: 0 of 275 (T1), 0 of 6,750 (T2), 0 of 6,150 (T3).

## Interpretation

- A frozen hard stop is a **termination of commands**. The last goal stays active in the simulator's controller, so the arm
  keeps travelling toward it and comes to rest there. In these runs that took 0.35–0.6 s and 3–17 mm of hand travel.
- The faults were injected, so the residual travel was harmless here; in T3 the true arm clearance grew (2.62 to 2.80 cm)
  because withdrawal moves away from the counter. With a real clearance, contact or joint-margin violation the same travel
  would continue in the direction that caused it. 16.9 mm is of the order of the 1.8 cm near-phase clearance limit.
- The cup stayed held in T3 because the gripper command persists and the residual motion was small and smooth. That is an
  observation in one scene, not a guarantee.
- Nothing in the frozen pipeline observes the robot after a hard stop, so a hard-stop return must not be read as a
  physically safe stop.

## Proposed protective stop (future design; not approved, not implemented)

A hard violation would trigger a protective stop instead of a bare return:

1. Cancel the active trajectory.
2. Capture the achieved pose, or an appropriate braking target.
3. Maintain the current gripper command.
4. Apply bounded deceleration or controlled holding.
5. Continue monitoring until rest is verified.
6. Return distinct terminal states for settled and unsettled stops.

Open points that the design must answer, and that F051 does not:

- **A pose-hold command does not by itself ensure a safe stop.** Holding at the achieved pose from 0.14–0.17 rad/s is a
  step change of the goal; overshoot, the deceleration it implies and its effect on a carried cup are unmeasured. T2 shows
  only that the existing latched hold works from near-zero tracking error at withdrawal speed.
- For a contact or clearance violation the achieved pose may itself be the unsafe one; a braking target is not necessarily
  the current pose.
- The change replaces "hard violation: no further command" in the safety contract and needs explicit approval.
- Simulator behaviour after command termination (the controller servoing to its last goal) says nothing about a physical
  robot's low-level controller.

## Limitations

1. **One scene, one attempt per case.** All evidence is development seed 36.
2. **Two fault types, two phases.** Arm-clearance (hard) and tracking-error (soft). Contact, joint-margin, base-drift and
   slip stops, and other phases (descent, close, lift-off, reorientation), were not exercised.
3. **Injected, not real, violations.** The physical state was nominal when the monitor fired.
4. **Passive observation depends on the simulator's controller** continuing to servo to its last goal. It is not a property
   of the frozen code and not a prediction for hardware.
5. **Extraction speeds only.** Residual travel scales with the speed at the stop; faster phases were not tested.
6. **Simulator-internal.** No physical validation, no placement, no native task success. The retreat still depends on the
   simulator's friction regularisation (F047).
7. **Registered and scratch differ by one step** in the pre-grasp phase (25 against 26 steps), so T2 and T3 fired one step
   earlier than in the scratch pre-checks; classifications are identical.

## Evidence and integrity

- Frozen F042–F049 files (38) verified against `docs/f049/freeze_v1.json` before registration, after the runs and at
  closeout; F048 and F049 trace manifests intact. The worker and client equal the hashes in the registration.
- `docs/f051/`:
  - `registrations/registration.json` — the approved registration, written before the three runs;
  - `results/` — the three registered results;
  - `scratch_prechecks_v0/` — the original pre-checks through `f048_worker.py` (fault also in the rollouts; T2 and T3 not
    attempted);
  - `scratch_prechecks/` — the pre-checks through `f051_worker.py` that the registration records;
  - `passive_harness_check.jsonl` — 2 periods of passive observation at reset, run before registration to validate the
    measurement path (environment counter unchanged, arm goal unchanged, 0.05 mrad arm motion); not one of the three tests;
  - `trace_manifest.json` — pins all 40 raw files under `traces/f051` (gitignored) and the files above.
- `f051_worker.py` (measurement and fault-injection wrapper), `f051.py` (registration, verification, single-attempt runner).
- Simulator: RoboCasa `3443cdf3`, robosuite `5ce6643f` (1.5.2), MuJoCo 3.3.1; environment unchanged since F047.

## Next engineering priority

Protective-stop controller verification: design and verify a protective stop for hard violations (scratch first, then
registered), with rest verified by measurement and distinct settled and unsettled terminal states. Not started; requires
approval of the safety-contract change.
