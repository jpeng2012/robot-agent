# F048 — Registered retreat-to-extraction integration (complete; accepted: registered simulator retreat-to-extraction integration verified)

Status: closed. One registered retreat-plus-extraction attempt and two registered fault-injection runs, all on development
seed 36. F042–F047 are unchanged; no threshold, monitor or controller was changed. No held-out scene, no placement.

## Final conclusion

- **Integration:** the frozen F047 retreat handed over to the frozen F046 extraction in the registered environment. Retreat
  93 steps, extraction 542 steps, **635 total** against the 1,050-step horizon; all three extraction checkpoints passed; no
  robot–fixture contact (per step or per physics substep), no monitor stop.
- **Agreement with scratch (F047 evidence, same seed):** 635 against 636 total steps; clearances within 0.1 mm; in-hand motion
  within 0.0001 rad. The only qualitative difference is base drift during extraction: 0.05 mm registered against 0.00 mm in
  scratch, which pins the base (limit 2 mm).
- **Post-retreat monitor stop:** an injected tracking fault was detected by the unchanged frozen monitor, which entered its
  latched hold; the hold settled in 20 steps with 3.2 mm peak hand displacement, no contact, no retry, no replanning, no
  return to extraction.
- **Total horizon during a latched hold:** with the total limit lowered to 121 steps for the test, the frozen hold ended
  with its own "horizon reached during the hold" exit after 8 hold steps; the true counter ended at exactly 121; the monitor
  stop and the horizon termination are reported separately.
- **Classification:** accepted: registered simulator retreat-to-extraction integration verified. This is not physical safety
  validation and not native RoboCasa task success.

**Evidence kinds**

| Kind | In F048 |
|---|---|
| Registered simulation (`env.step`) | one retreat + extraction, two fault-injection runs; development seed 36 only |
| Scratch simulation | pre-motion checks only |
| Placement / native RoboCasa task success | none |
| Held-out scenes | none |
| Physical validation | none |

## The lifecycle incompatibility

The frozen extraction preflight (`trial`, F043) contains `reset_state_untouched: int(env.timestep) == 0`. It assumes that
extraction begins at global environment step zero. After a registered retreat the counter is not zero, so the frozen pipeline
returns "preflight failed, no dynamics". F047's scratch evidence never met this because scratch moves the base without
stepping the environment.

Shown in scratch on seed 36 before any registered motion: with the true counter (93) the check fails and the other eight
pass; with a counter measured from the handover all nine pass and extraction completes in 543 steps, identical to the F047
evidence.

## The adapter (`f048_worker.py`; frozen code neither edited nor copied)

- **Backend switch.** Extraction runs on the registered environment by overriding `begin`, the mechanism of the frozen
  `f043_transfer_worker.py`. Plan selection and its rollouts stay in scratch; only the final trial is registered.
- **Relative clock.** During that trial the frozen code sees the environment through `SinceHandover`, whose step counter
  counts from the handover. Every use of the counter on the extraction path was enumerated; there are five: the reset check
  in the preflight, the horizon check before each step, the trace timestamp, the extraction start time, and the horizon
  check inside the latched hold. No safety monitor uses a clock. The only frozen call that steps the environment is the
  action function, so every step goes through the adapter.
- **Total horizon.** After the frozen preflight, the wrapper gives the frozen horizon setter the remaining budget (total
  minus retreat and settle steps), so the frozen step check and the frozen latched-hold exit act on the true total. A guard
  in `SinceHandover.step` remains as a backstop; it never fired. The frozen default is restored after the trial.
  The seed-36 integration run used an earlier form (backstop only); it was replaced before the stop tests because, by
  inspection, the backstop would have left a latched hold by exception and lost the frozen stop summary.
- **Handover gate.** After the frozen preflight and the frozen reference setup, before any extraction action: joint
  positions, velocities, actuator state, controls, simulation time and mocap state must equal the planning snapshot; the
  base-drift reference must equal the observed settled pose within 1 µm; the monitors must read the live state; the true
  counter must be unchanged since handover. Any failure aborts before motion.
- **Fault injection (verification only).** The frozen fault facility asserts scratch mode, so the registered tests inject in
  the wrapper with the same semantics: one field of the record handed to the unchanged frozen `check` is overwritten.

## Handover, by inspection

Plans are world-frame poses computed from the live post-retreat state. Each action converts world deltas to the base frame
with the current base orientation, so the base translation does not enter. In arm mode the arm goal is re-derived from the
achieved pose every step, so nothing stale survives the base-mode hold. Arm-mode actions carry zero base and torso elements.
The base-drift reference is taken when extraction begins. A reset-time base reference exists in frozen code but only on the
F042 placement path, which is not used. Geometry and planning caches are rebuilt from the live state before planning.

## Registered integration, seed 36 (one attempt)

| Boundary | True counter | Extraction-relative |
|---|---|---|
| Reset | 0 | – |
| Handover (after retreat and settle) | 93 | 0 |
| Grasp closed | 243 | 150 |
| Lift-off | 288 | 195 |
| Final checkpoint | 626 | 533 |
| End | 635 | 542 |

- Gate: physical state bit-identical between the planning snapshot and the first extraction action; zero environment steps
  during planning; base-drift reference minus settled pose 0.000 mm.
- All nine frozen preflight checks passed.
- First extraction action: zero base and torso elements, arm mode; no discontinuity.

| Measure | Registered | Scratch (F047) | Limit |
|---|---|---|---|
| Extraction steps | 542 | 543 | – |
| Minimum arm clearance | 2.021 cm | 2.017 cm | 1.8 cm (near) |
| Minimum carried-cup clearance | 2.494 cm | 2.488 cm | 1.8 cm |
| Minimum joint margin | 0.1253 rad | 0.1253 rad | 0.05 rad |
| Peak tracking error, free / near phases | 7.1 mm / 2.9 mm | 6.8 mm overall | 30 mm / 10 mm |
| Peak in-hand rotation | 0.0016 rad | 0.0017 rad | 0.15 rad |
| Base drift from the settled reference | 0.05 mm | 0.00 mm | 2 mm |
| Robot–fixture contact, steps / substeps | 0 / 0 of 13,550 | 0 | – |

Base yaw changed by 0.17 mrad and the torso by 0.013 mm during extraction.

## Control-flow tests, seed 36 (registered, one attempt each)

Fault: from the 11th transit step the tracking-error field read by the frozen monitor is 0.05 m (free-phase rule: above
0.03 m for 10 steps). The arm is in free space; no grasp has happened.

| | A: monitor stop | B: horizon during the hold |
|---|---|---|
| Total horizon | 1,050 | 121 (test parameter) |
| Frozen stop | tracking error > 0.03 m for 10 steps, transit step 20 | same |
| Stop class / hold | soft / latched hold invoked | soft / latched hold invoked |
| Hold end | settled after 20 steps | "horizon reached during the hold" after 8 steps |
| Peak hand displacement in the hold | 3.2 mm | 3.2 mm |
| Hold steps monitored / violations | 20 of 20 / none | 8 of 8 / none |
| True counter at end | 133 | 121 |
| Contacts, steps / substeps | 0 / 0 of 1,000 | 0 / 0 of 700 |
| Arm clearance, minimum | 3.60 cm | 3.60 cm |
| Base drift | 0.04 mm | 0.04 mm |
| Backstop guard fired | no | no |
| Phases after the stop | latched hold only | latched hold only |
| Arm joint speed at the end | 0.00008 rad/s | 0.0067 rad/s |

Scratch predicted case A: same stop at transit step 20, soft class, 20-step settled hold, 2.9 mm peak displacement.
In both cases the gate and the nine preflight checks passed, nothing was retried or replanned, and extraction did not resume.

## Limitations

1. **One scene.** All registered evidence is development seed 36.
2. **The stop tested is a soft stop in free space before the grasp.** Hard stops (contact, clearance, joint margin, base
   drift), which issue no further command, and stops while the cup is carried were not exercised after a retreat.
3. **A horizon termination ends commands without bringing the arm to rest.** In case B the frozen code stopped issuing
   commands while the arm was still settling (0.0067 rad/s). That is the frozen behaviour, not the adapter's, but it means a
   horizon exit is a termination of control, not a verified rest state.
4. **Planning preflight uses the full horizon.** The frozen "predicted steps within horizon" check compares against 1,050,
   not the remaining budget; a plan that fits 1,050 but not the remainder would be stopped at run time by the horizon.
5. **Extraction timestamps are extraction-relative** in the frozen trace; the true counter is recorded by the wrapper.
6. **Extraction only.** No placement; no native task success.
7. **Simulator-internal.** Registered and scratch runs use the same simulator model. Nothing here is physical validation,
   and the retreat still depends on the simulator's friction regularisation (see F047).

## Evidence

`docs/f048/`: `registrations/` (unapproved integration registration, approved integration registration, stop-test
registration), `results/` (integration and both stop tests), `scratch_checks.json`, `superseded/` (the wrapper as first
written and as used for the integration run; both match their registrations), `trace_manifest.json` (pins all 32 raw files
under `traces/f048`, which is gitignored). Frozen F042–F047 hashes verified against `docs/f047/freeze_v1.json` before and
after every run.

## Remaining risks

- Hard stops and carried-phase stops after a retreat are unverified in the registered environment.
- Coverage is one scene; a broader registered evaluation has not been run.
- The lifecycle assumption lives in frozen code; any other caller that runs something before extraction needs this adapter.
