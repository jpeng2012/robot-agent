# F052 — Experimental achieved-pose protective hold after a hard stop (complete; accepted: simulator-verified protective-hold improvement for the tested transit and carried hard-stop conditions)

Status: closed. Two scratch runs and two registered tests on development seed 36, one attempt each. F042–F051 are unchanged;
no monitor, threshold or controller was changed and the frozen safety contract is unchanged. No held-out scene, no
placement, no native task evaluation.

**Scope of the acceptance.** The experimental mechanism is accepted within the verified simulator scope. This is not a
general physical safety certification and not an authorization for hardware deployment. The protective hold is
experimental and is not a general replacement for the frozen hard-stop behaviour.

## Final conclusion

- **Transit hard stop (T1):** maximum hazard-directed hand travel 16.9 mm passive (F051, registered) against **3.23 mm**
  with the registered protective hold.
- **Carried hard stop (T3):** 3.0 mm passive against **0.58 mm** with the registered protective hold; the cup stayed held.
- **About 81% less hazard-directed travel in both cases.**
- **Zero observed** robot–fixture contacts, clearance violations, cup losses or actuator saturation, in scratch and
  registered.
- **Registered T1 and T3 both reached `stopped_and_settled`**, under the frozen hold-settle criteria and under the
  stricter velocity criterion.
- **Scratch and registered agree:** peak deceleration, joint acceleration and torque within about 3%; travel within 0.3 mm.
- **Classification:** accepted — simulator-verified protective-hold improvement for the tested transit and carried
  hard-stop conditions.

**Evidence kinds**

| Kind | In F052 |
|---|---|
| Registered simulation (`env.step`) | two fault-injection runs with the experimental hold, development seed 36 |
| Passive observation (registered simulator, no command) | after each hold, to the end of a 3 s window |
| Scratch simulation | two runs, passive and hold branches from the same stop boundary |
| Placement / native RoboCasa task success | none |
| Held-out scenes | none |
| Physical validation | none |

## The experimental exception

The frozen policy is "hard stop: no further command". F051 showed that this leaves the arm moving. F052 tests an
exception in wrappers only (`f052_worker.py` for scratch, `f052_reg_worker.py` for the registered environment); frozen
code is neither edited nor copied.

- The frozen stop handling runs first and returns its unchanged summary: original reason, class "hard".
- Only then the wrapper latches the achieved hand pose and commands a hold at it, each control step, through the frozen
  executor step and the existing controller interface. This is the call the frozen soft-stop latched hold uses: arm-mode
  action, zero base and torso elements, gripper command unchanged, command clipped at 0.05 m and 0.5 rad.
- No frozen monitor is bypassed. The frozen hard-rule hold monitor (contact, robot–cup contact, joint margin, clearance,
  base drift) is evaluated on every hold step, together with pad contact, in-hand motion and carried-cup clearance.
  A violation is recorded and does not end the hold.
- Fault injection is as in F051: the unchanged F048 injection point overwrites one field of the record handed to the
  unchanged frozen `check()`, in the named phase only, withheld from plan-selection rollouts.

## Terminal-state semantics

| Term | Meaning |
|---|---|
| Hard-stop reason and class | The frozen monitor's, preserved unchanged in the frozen summary |
| Frozen summary "no further command issued" | Describes the frozen code only. **It does not describe the wrapper's subsequent hold actions**, which are recorded separately |
| Protective-hold commands | Trace rows with phase `latched_hold` after the stop row, each flagged `f052_experimental_protective_hold`; summarized in the wrapper's own record (`f052_reg`), not in the frozen summary |
| `hold_settle_check_passed` | The frozen hold-settle criteria are met: at least 20 hold steps and 10 consecutive steps with hand step < 0.1 mm, joint step < 2 mrad and displacement from the latched pose < 1 mm. Recorded as `frozen_hold_settle.met` |
| Strict diagnostic criterion | Every arm joint speed below 0.001 rad/s at five consecutive control steps. Recorded as `strict_velocity_settle.met`. It does not redefine the frozen criterion |
| `stopped_and_settled` | Both of the above are met; the hold then ends |
| `stopped_unsettled` | Either is not met within 120 hold steps or the true total horizon of 1,050 steps (retreat and extraction included) |

The frozen criterion alone is loose on joints: in registered T3 it passed at hold step 20 with joints still at
0.0026 rad/s; the strict criterion passed at step 30. (The F052 scratch runs, made before the strict criterion was
specified, ended the hold at the frozen settle point and labelled that `stopped_and_settled`.)

## Provisional simulator-only protective-stop contract

Provisional, simulator-only, not a change to the frozen safety contract:

1. After a hard-stop decision, cancel extraction trajectory progression.
2. Latch the achieved arm pose.
3. Preserve the gripper command.
4. Hold base and torso stationary.
5. Continue monitoring during the protective hold.
6. Require verified settling, or report an unsettled terminal state.
7. Enforce the existing total horizon.
8. Never automatically retry, replan, resume extraction or begin placement.

## Method

- **Scratch (`f052_worker.py`).** The frozen pipeline runs in scratch with the F051 fault. At the frozen hard-stop decision
  the scratch simulation is snapshotted and two branches run from that bit-identical state: **A** passive (the controller
  keeps its existing goal; the frozen behaviour, observed) and **B** the hold. The state is then restored, so the frozen
  code returns what it returns without the wrapper. The scratch simulation pins base and torso.
- **Registered (`f052_reg_worker.py`).** F047 retreat, F048 handover gate, relative clock and total horizon as in F051; the
  hold runs through `env.step`. After the hold ends the simulator is observed with no new command (the F051 mechanism) to
  the end of a 60-period window from the stop boundary.
- **Sampling.** Every physics substep, read-only. In the registered environment the live state is read into a separate
  scratch buffer and forwarded there; a non-moving preflight confirmed the live state bit-identical before and after.
- **Hazard direction.** The unit hand velocity at the stop boundary: the fault is injected, so the hazard is taken to lie
  along the motion being executed.
- **Cases.** T1: arm clearance reads 0.017 m from the 11th transit step (free space, before any grasp). T3: the same from
  the 11th withdrawal step with the cup carried.

## Results (seed 36; 3 s window, 1,500 substeps)

### Monitor and control flow, registered

| | T1 transit | T3 carried |
|---|---|---|
| Frozen stop reason | clearance 0.0170 m < 0.03 | clearance 0.0170 m < 0.018 |
| Class in the frozen summary | hard (unchanged) | hard (unchanged) |
| Steps from injection to stop | 1 | 1 |
| Injection outside the intended phase | none | none |
| Stop boundary: true / relative step | 104 / 11 | 339 / 246 |
| Commands after the stop decision | 20, all experimental hold | 30, all experimental hold |
| Hold end: true / relative step | 124 / 31 | 369 / 276 |
| Within the 1,050-step total horizon | yes | yes |
| Hold actions with zero base and torso, arm mode, gripper unchanged | 20 of 20 | 30 of 30 |
| Retry, replanning, resumption, placement | none | none |
| Handover gate | bit-identical | bit-identical |
| Backstop horizon guard fired | no | no |

### Passive stop against protective hold

| T1 transit | F051 passive, registered | Scratch passive | Scratch hold | Registered hold |
|---|---|---|---|---|
| Arm joint speed at the boundary | 0.171 rad/s | 0.171 | 0.171 | 0.171 |
| Maximum hazard-directed hand travel | 16.9 mm (net travel) | 16.65 mm | 2.96 mm | 3.23 mm |
| Hand travel at the end | 16.9 mm | 16.65 mm | 0.31 mm | 0.31 mm |
| Hand path length | – | 16.7 mm | 5.7 mm | 6.0 mm |
| Hand rotation, maximum | – | 0.026 rad | 0.003 rad | 0.003 rad |
| Peak hand deceleration | – | 0.52 m/s² | 3.20 m/s² | 3.12 m/s² |
| Peak joint acceleration | – | 0.75 rad/s² | 4.79 rad/s² | 4.79 rad/s² |
| Peak torque, fraction of limit | – | 0.25 | 0.40 | 0.40 |
| Largest torque step in one substep | – | 0.08 Nm | 13.7 Nm (onset) | 13.7 Nm (onset) |
| Saturated substeps | – | 0 | 0 | 0 |
| Time to joint speed < 0.01 / < 0.001 rad/s | 0.35 s / 0.75 s | 0.35 / 0.71 s | 0.30 / 0.78 s | 0.32 / 0.78 s |
| Minimum arm clearance | 3.60 cm | 3.60 cm | 3.60 cm | 3.60 cm |
| Robot–fixture contact substeps | 0 | 0 | 0 | 0 |

| T3 carried | F051 passive, registered | Scratch passive | Scratch hold | Registered hold |
|---|---|---|---|---|
| Arm joint speed at the boundary | 0.140 rad/s | 0.140 | 0.140 | 0.140 |
| Maximum hazard-directed hand travel | 3.0 mm (net travel) | 2.92 mm | 0.54 mm | 0.58 mm |
| Hand travel at the end | 3.0 mm | 2.91 mm | 0.00 mm | 0.01 mm |
| Hand path length | – | 3.1 mm | 1.4 mm | 1.5 mm |
| Hand rotation, maximum | – | 0.009 rad | 0.002 rad | 0.002 rad |
| Peak hand deceleration | – | 0.09 m/s² | 0.60 m/s² | 0.59 m/s² |
| Peak joint acceleration | – | 0.70 rad/s² | 4.05 rad/s² | 4.05 rad/s² |
| Peak torque, fraction of limit | – | 0.22 | 0.52 | 0.52 |
| Largest torque step in one substep | – | 0.05 Nm | 5.4 Nm (onset) | 5.4 Nm (onset) |
| Saturated substeps | – | 0 | 0 | 0 |
| Time to joint speed < 0.01 / < 0.001 rad/s | 0.6 s / 1.9 s | 0.57 / 1.86 s | 0.53 / 1.31 s | 0.53 / 1.29 s |
| Minimum arm clearance | 2.62 cm | 2.63 cm | 2.63 cm | 2.63 cm |
| Minimum carried-cup clearance | 2.56 cm | 2.55 cm | 2.57 cm | 2.57 cm |
| Robot–fixture contact substeps | 0 | 0 | 0 | 0 |
| Substeps with both pads on the cup | 1,500 | 1,500 | 1,500 | 1,500 |
| Cup in hand, maximum shift / rotation | 0.07 mm / 0.0010 rad | 0.08 mm / 0.0010 rad | 0.08 mm / 0.0010 rad | 0.07 mm / 0.0010 rad |
| Cup retained at the end | yes | yes | yes | yes |

Notes on the comparison:

- F051 measured the passive stop per control period and as net hand travel, so its rows marked "–" were not measured; the
  scratch passive branch reproduces its travel (16.65 against 16.9 mm; 2.92 against 3.0 mm).
- Registered travel is measured from the hand pose the frozen code reads at the stop, which is one physics substep old in
  the registered environment (0.23 mm at T1's speed). The F051 passive figures carry the same offset, so the registered
  comparison (16.9 → 3.23 mm, 3.0 → 0.58 mm) is like for like. From the true boundary position the registered T1 maximum
  is 3.00 mm.

### Stopping trajectory with the registered hold (hazard-directed hand travel)

| Time | T1 | T3 |
|---|---|---|
| 0.05 s | 2.98 mm | 0.53 mm |
| 0.08 s (peak) | 3.23 mm | 0.58 mm |
| 0.20 s | 2.11 mm | 0.40 mm |
| 0.50 s | 0.55 mm | 0.13 mm |
| 1.00 s | 0.36 mm | 0.02 mm |

One reversal (the hand returns to the latched pose); no sustained oscillation.

### Terminal state, registered

| | T1 | T3 |
|---|---|---|
| `hold_settle_check_passed` (frozen criteria) | hold step 20 | hold step 20 |
| Strict velocity criterion | hold step 20 | hold step 30 |
| Terminal state | `stopped_and_settled` | `stopped_and_settled` |
| Arm joint speed at the end of the window | 0.00007 rad/s | 0.00010 rad/s |
| Hard-rule violations during the hold | none | none |
| Pad, in-hand motion or cup-clearance violations | not carried | none |
| Motion after the hold ended (passive observation) | none | none |

### Other registered measurements

- Base drift at most 0.01 mm, yaw change at most 0.07 mrad, torso unchanged, base commands zero throughout.
- Link 0 clearance at least 1.94 cm; mobile base at least 2.10 cm.
- Gripper command constant; finger travel 0.01 mm.
- Minimum joint margin during the holds: 0.698 rad (T1), 0.127 rad (T3); limit 0.05 rad.

## Unresolved safety limitations

1. **Secondary violations during the protective hold are not handled by a verified recovery policy.** A violation is
   recorded and the hold continues; none occurred, so that path is untested.
2. **Real clearance or contact violations were not tested.** Injected monitor values were used; the physical state was
   nominal when the monitor fired. With a real violation the latched pose may itself be the unsafe one.
3. **Sharp hold onset:** the torque command steps by up to 13.7 Nm in one 2 ms substep, and deceleration is about six times
   the passive case. No saturation at extraction speeds.
4. **Faster motion and heavier payloads are untested.**
5. **Only seed 36 and two hard-stop phases** (transit and withdrawal) were evaluated, with clearance faults only. Contact,
   joint-margin, base-drift and slip stops, and stops during descent, close and lift-off, were not exercised.
6. **Scratch and registered execution share the simulator model.** Their agreement is consistency, not independent
   validation.
7. **No physical safety validation, no placement and no native RoboCasa task success.**

Further points:

- The frozen summary still reads "no further command issued" for a run in which the wrapper issued 20–30 hold commands.
  A permanent mechanism would need its own terminal record instead of a wrapper-side flag.
- The frozen hold-settle criterion alone does not establish joint rest (T3); a contract must name the criterion that
  defines "settled".
- A pose-hold command is not claimed to ensure a safe stop in general.

## Evidence and integrity

- Frozen F042–F051 files (40) verified against `docs/f049/freeze_v1.json` and the F051 manifest before each registration,
  after each set of runs and at closeout. F048, F049 and F051 trace manifests intact. Workers and clients equal the hashes
  in their registrations; the registered registration also pins the scratch worker, client and results.
- `docs/f052/`:
  - `registrations/scratch_registration.json`, `registrations/registered_registration.json` — each written before its runs;
  - `results_scratch/`, `results_registered/` — the original results;
  - `checks/scratch_harness_check.jsonl` — both branches exercised for 25 periods at the reset state in scratch, with no
    stop case, before the scratch registration; not one of the runs;
  - `checks/registered_preflight.jsonl` — the non-moving preflight. A first preflight call failed on a missing MuJoCo
    binding before anything ran; the sampler was corrected and the preflight rerun (recorded in the registration);
  - `trace_manifest.json` — pins all 26 raw files under `traces/f052` (gitignored, including the per-substep series).
- Implementations: `f052_worker.py`, `f052.py` (scratch); `f052_reg_worker.py`, `f052_reg.py` (registered).
- The registered hold continued until the strict criterion was met; the scratch hold ended at the frozen settle point.
- Simulator: RoboCasa `3443cdf3`, robosuite `5ce6643f` (1.5.2), MuJoCo 3.3.1; environment unchanged since F047.

## Unresolved safety work

- A policy for secondary faults during a protective hold.
- Stop verification against a real obstacle (a physical clearance or contact violation, not an injected value).

Neither is started.
