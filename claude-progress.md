# Robot-Agent Development Progress

## Session 2026-11-13: V1 complete task — registered retreat → extraction → placement → native success on seed 36 (complete; accepted: successful development-scene demonstration)

- **Scope:** V1 publication track. Development seeds 36 and 18 only; frozen F042–F052 untouched; no monitor, threshold or
  controller change; no held-out seed. F053 (real-obstacle protective stop) is deferred.
- **Adapter (`v1_task_worker.py`):** frozen extraction chain, then the frozen F042 placement and its monitors. Adds only
  the handover: start condition, frozen placement rule on the measured cup, a clearance-aware lateral offset (0, ±2 … ±12
  cm, smallest feasible, whole trajectory predicted with the frozen IK and clearance functions; 2.3 cm predicted cup
  clearance) executed as a lateral carry leg under the frozen carry monitors, and a step-budget gate.
- **Scratch history:** iteration 0 (straight carry): seed 18 complete; seed 36 monitored soft stop in the carry, cup 1.71
  cm from a counter-top distractor. Iteration 1 (clearance-aware): seed 36 complete in 930 steps with +12 cm; seed 18
  complete in 809 steps with offset 0 and an unchanged trajectory.
- **Registered run, seed 36, one attempt:** complete in 928 of 1,050 steps (outside the official 750). Native
  `_check_success()` true on all 20 verification steps and at the end. Zero robot–fixture contacts, zero monitor stops.
  Carried-cup clearance at least 2.49 cm, arm at least 2.02 cm, joint margin at least 0.125 rad.
- **Cameras:** three synchronized 1280×720 views at 20 fps, rendered from a separate model copy; retreat and extraction
  identical to the camera-free F048 run. Videos in `traces/v1_task/registered/video/` (gitignored, pinned).
- **Status:** accepted as a development-scene demonstration, not a complete-task generalization result.
- **Limits:** one scene, one attempt; extended horizon only; placement tuned on seeds 36 and 18 and at the edge of the
  offset grid; F049 fallback not in the registered chain; arm still settling at the end (0.008 rad/s); frozen hard-stop
  behaviour in use, F052 hold not used; privileged simulator state; no physical validation.
- **Next:** V1 publication workflow (report, release packaging, video); not started.
- **Verification:** frozen F042–F052 (44 files) unchanged; F048, F049, F051, F052 manifests intact; candidate equals its
  freeze and registration; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `v1_task_worker.py`, `v1_task.py`, `docs/robot_agent_v1_complete_task_findings.md`, `docs/v1_task/`.

## Session 2026-11-13: F052 — experimental achieved-pose protective hold after a hard stop (complete; accepted: simulator-verified protective-hold improvement for the tested transit and carried hard-stop conditions)

- **Scope:** development seed 36 only. Two scratch runs (passive and hold branches from the same stop boundary), then two
  registered tests after the F047 retreat and F048 handover, one attempt each, registered before execution. Frozen
  F042–F051 untouched; no monitor, threshold, controller or safety-contract change; no held-out seed, placement or native
  task evaluation.
- **Mechanism (wrappers only):** after the frozen hard-stop classification, latch the achieved hand pose and command a
  hold at it through the frozen executor step; gripper command unchanged; base and torso stationary; monitors evaluated
  and recorded every hold step.
- **Result, registered:** maximum hazard-directed hand travel 16.9 mm passive (F051) against 3.23 mm with the hold in
  transit; 3.0 mm against 0.58 mm carrying the cup; about 81% less in both. Zero contacts, clearance violations, cup
  losses or actuator saturation. Both runs `stopped_and_settled`.
- **Scratch agrees:** 2.96 mm and 0.54 mm; deceleration, joint acceleration and torque within about 3% of registered.
- **Terminal semantics:** original hard-stop reason and class preserved; hold commands recorded separately; the frozen
  summary's "no further command issued" does not describe the wrapper's hold. `hold_settle_check_passed` (frozen
  criteria), `stopped_and_settled` (frozen and strict criteria: all arm joint speeds below 0.001 rad/s for five
  consecutive control steps) and `stopped_unsettled` are distinct. In T3 the frozen criteria passed ten steps before
  the strict one.
- **Status of the hold:** accepted within the tested simulator scope; experimental, not a general replacement for the
  frozen hard-stop behaviour; not a physical safety certification or hardware authorization. A provisional
  simulator-only protective-stop contract is documented in the findings.
- **Unresolved safety work (not started):** a policy for secondary safety violations during a protective hold; stop
  verification against a real obstacle (only injected monitor values were tested).
- **Other limits:** hold-onset torque step up to 13.7 Nm in one 2 ms substep; faster motion and heavier payloads untested;
  one scene, two hard-stop phases, clearance faults only; scratch and registered share the simulator model.
- **Verification:** frozen F042–F051 unchanged before each registration, after each set of runs and at closeout; F048,
  F049 and F051 manifests intact; F052 manifest pins 26 raw files; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set:
  625 passed, 3 skipped.
- **Files:** `f052_worker.py`, `f052.py`, `f052_reg_worker.py`, `f052_reg.py`, `docs/robot_agent_f052_findings.md`,
  `docs/f052/`.

## Session 2026-11-13: F051 — registered stop-behaviour verification after a retreat (complete; accepted: registered simulator stop semantics verified; hard-stop physical-stabilization limitation identified)

- **Scope:** three registered fault-injection tests on development seed 36, one attempt each, registered before execution,
  after the frozen F047 retreat and F048 handover. Frozen F042–F049 untouched; no threshold, monitor, controller or safety
  contract changed; no held-out seed, placement or native task evaluation. No hard-stop correction implemented.
- **Fault detection:** all three classified correctly by the frozen monitors. T1 clearance fault in transit: hard stop, 1
  step. T2 tracking fault while carrying the cup: soft stop, 5 steps. T3 clearance fault while carrying the cup: hard stop,
  1 step.
- **Command termination:** hard stops issued no further command; the soft stop issued 20 latched-hold commands only. No
  retry, replanning or resumption.
- **Physical stabilization:** the soft stop settled in its hold (0.58 mm peak hand displacement, cup held). The hard stops
  returned with the arm moving (0.171 and 0.140 rad/s); in 3 s of passive observation the hand travelled a further 16.9 mm
  (transit) and 3.0 mm (carried, cup retained) before resting.
- **Contacts:** no robot–fixture contact in any run, per step or per substep.
- **Confirmed simulator safety limitation:** a frozen hard stop terminates commands but does not stop the arm and does not
  verify a settled terminal state; with a real violation the residual travel would continue toward it.
- **Disclosures:** passive observation (simulator advanced with no new command) is the wrapper's diagnostic, not frozen
  behaviour. The F048 injection point also fires in plan-selection rollouts, so `f051_worker.py` withholds the fault there;
  the original pre-checks are kept. A 2-period passive harness check at reset preceded registration.
- **Protective stop:** documented as an unapproved future design (cancel trajectory, capture achieved pose or braking
  target, keep gripper command, bounded deceleration or controlled hold, monitor until rest is verified, distinct settled
  and unsettled terminal states). A pose-hold command is not claimed to ensure a safe stop.
- **Limits:** one scene, one attempt per case; two fault types, two phases; injected violations; simulator-internal.
- **Next engineering priority:** protective-stop controller verification (changes the safety contract; needs approval).
- **Verification:** frozen F042–F049 unchanged against `docs/f049/freeze_v1.json` before registration, after the runs and at
  closeout; F048 and F049 manifests intact; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `f051_worker.py`, `f051.py`, `docs/robot_agent_f051_findings.md`, `docs/f051/`.

## Session 2026-11-13: F050 — grasp generation and extraction-aware grasp selection (diagnosis complete; closed — no justified implementation under current constraints)

- **Scope:** diagnosis only, development seeds 0–79, scratch only. Nothing implemented; frozen F042–F049 untouched; no
  held-out seed inspected; no safety threshold changed.
- **Baseline:** frozen F049 completes 38/80 on development; 42 remain.
- **Classification of the 42:** 9 no valid grasp pose; 3 gripper poses but no continuous approach; 10 tall cups infeasible
  under the 1.8 cm carried-cup rule; 10 skew-only pools; 3 aligned grasp but no path; 2 aligned grasps only with a
  discontinuous approach; 3 dynamically rejected; 1 execution monitor stop; 1 retreat decline.
- **Skew:** aligned grasps were accepted by the rollout filter 36/51; skewed ones 3/53. A useful ranking signal, not a hard
  rejection; the rollout filter already decides.
- **Expanded-limit diagnostic:** eight difficult scenes with 60 grasps, 30 rollouts and search for every grasp: 115
  rollouts, 0 accepted, no scene recovered, about 69 minutes of planning compute.
- **Conclusion:** no demonstrated gain from reranking, larger budgets or wider search of existing grasps; new approach or
  grasp generation has an uncertain, likely small benefit (0–3 and 0–2 scenes, untested).
- **Safety contract:** the 1.8 cm clearance rule is unchanged; relaxing it was not approved.
- **Limits:** development only; single-pass diagnostic; shared scratch simulator; no proof of universal geometric
  infeasibility; no physical or native task-success validation.
- **Unresolved opportunities (not started):** approach generation; clearance-contract analysis; alternative manipulation
  strategies.
- **Next engineering priority:** integrated registered verification of hard stops and carried-phase stops after a retreat
  (open from F048).
- **Verification:** frozen F042–F049 unchanged against `docs/f049/freeze_v1.json`; F049 manifest intact; `pytest -q` with
  `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `docs/robot_agent_f050_findings.md`, `docs/f050/`.

## Session 2026-11-13: F049 — conditional lattice-search fallback (complete; accepted: demonstrated held-out scratch extraction improvement)

- **Scope:** a second extraction-planning pass using the existing, default-off lattice search, only when the frozen primary
  planner ends before motion. Scratch simulation only; frozen F042–F048 untouched; no threshold, monitor, rollout budget or
  grasp-generation change.
- **Diagnosis (seeds 0–79):** of 34 planning or stability failures under F047, 10 are infeasible under the carried-cup
  rule, 11 have no stable grasp, 9 have a stable grasp the path templates reject, 2 have a discontinuous approach, 1 slips
  late, 1 is a tracking stop. Only the 9 template-limited scenes are reachable by planning.
- **Implementation — complete:** `f049_worker.py`. Primary pass = frozen F046 defaults; fallback only after no plan or all
  candidates declined, with unchanged state; only searched plans are candidates; eight rollouts shared by both passes; at
  most one execution per scene; never after any motion.
- **Development verification — complete (seeds 0–79):** F049 34/80 against F047 29/80 within 750 total steps; 38/80
  against 33/80 within 1,050. Gains 5, 32, 48, 70, 74; no regression; the primary pass reproduced the existing results on
  all 80 scenes.
- **Frozen paired evaluation — complete (seeds 180–259, one attempt per scene):**
  - F049 **32/80** against F047 **28/80** within 750 total steps (official); 34/80 against 30/80 within 1,050.
  - Four paired gains (187, 214, 232, 242), zero regressions, 76 ties.
  - Fallback funnel: 32 eligible, 28 invoked, searched plans in 13 scenes, 18 rollouts across nine scenes, 4 accepted and
    executed, 4 completed, no fallback monitor stop, no contact.
- **Reading the result:** rollouts and execution share one simulator; no registered extraction, placement, native task
  success or physical validation. Two gains ran within 1 mm of the 1.8 cm arm-clearance limit; two used skewed grasps
  admitted by the rollout filter.
- **Runtime:** fallback planning median 82 s, maximum 642 s, about 92 minutes in total, about 23 minutes per extra
  completion; seven searches over 200 s gave no accepted plan. Latency is a remaining optimisation opportunity.
- **Next investigation priority:** grasp generation and extraction-aware grasp selection.
- **Verification:** freeze verified before and after the evaluation; `docs/f049/trace_manifest.json` pins 495 raw files,
  all matching, with the F047 and F048 manifests and the F044–F047 freeze verifiers; `pytest -q` with
  `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `f049_worker.py`, `f049.py`, `f049_eval.py`, `docs/robot_agent_f049_findings.md`, `docs/f049/`.

## Session 2026-11-12: F048 — registered retreat-to-extraction integration (complete; accepted: registered simulator retreat-to-extraction integration verified)

- **Scope:** verify that the frozen F047 retreat hands over to the frozen F046 extraction in the registered environment.
  Development seed 36 only; extraction only; frozen F042–F047 files untouched; no threshold or monitor changed.
- **Finding before motion:** the frozen extraction preflight requires the environment step counter to be zero, so it
  refuses to run after a registered retreat. Scratch never showed this because it moves the base without stepping.
- **Adapter (`f048_worker.py`):** the frozen code sees a step counter that counts from the handover; the frozen horizon
  setter gets the remaining budget so the 1,050-step total includes the retreat; a gate before the first extraction action
  requires the physical state to equal the planning snapshot and the base-drift reference to be the settled pose.
- **Registered integration (one attempt):** retreat 93 steps, extraction 542, **635 total**; nine preflight checks and three
  checkpoints passed; no contact (0 of 13,550 substeps), no monitor stop; base drift 0.05 mm; within one step and 0.1 mm of
  the F047 scratch evidence.
- **Post-retreat monitor stop (registered):** an injected tracking fault was caught by the unchanged frozen monitor; the
  latched hold settled in 20 steps; no contact, retry, replanning or return to extraction.
- **Total horizon during a latched hold (registered, total lowered to 121 for the test):** the frozen hold ended with its
  own horizon exit; true counter exactly 121; reported separately from the monitor stop.
- **Reading the result:** simulator-internal integration on one scene. Not physical safety validation, not native task
  success, no placement. Hard stops and carried-phase stops after a retreat, and other scenes, are not exercised.
- **Verification:** all runs registered before execution; frozen hashes checked before and after each;
  `docs/f048/trace_manifest.json` pins 32 raw files, all matching, with the F047 manifest and the F044–F047 freeze
  verifiers; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `f048_worker.py`, `f048.py`, `docs/robot_agent_f048_findings.md`, `docs/f048/`.

## Session 2026-11-12: F047 — base-retreat recovery for reset-blocked scenes (complete; accepted: demonstrated held-out scratch extraction improvement)

- **Scope:** a bounded pre-manipulation base retreat for scenes blocked at reset by the 3 cm free-space arm rule (link 1
  deficit only), followed by unchanged F046. Extraction only; all success counts are scratch simulation. No existing
  threshold or monitor changed; frozen F042–F046 files untouched.
- **Diagnosis:** 20/80 development scenes blocked with link 1 at 1.75–2.99 cm from the open drawer front, none in contact;
  each has a straight base shift of at most 2.7 cm along which no robot part approaches a fixture.
- **Implementation — complete:** `f047_worker.py`. Kinematic preflight (0.5 mm fixed-part floor, planned travel at most
  2.8 cm, monitor stop at 3 cm), bounded velocity-feedback base motion at 4 mm/s, monitors with contact checks at every
  physics substep, stop-and-hold with no retry, completion at measured arm clearance of at least 3.5 cm.
  - The simulated base has 250 N dry friction that the solver regularises; the retreat moves inside that regime.
  - A first controller with a sign-based friction offset was superseded (acceleration violation, dither, friction-sensitive).
- **Development (seeds 0–79, scratch):** 19/20 recovered, seed 51 declined by the floor, no contact; substep acceleration
  0.037 m/s² against the 0.04 limit; robust to ±10° direction, ±10% friction and gain. F047 33/80 against F046 26/80
  within 1,050 total steps (29/80 against 26/80 within 750).
- **Registered retreat bring-up — complete (retreat only, seeds 36, 54, 22, 51):** interface verified without motion; three
  recoveries with no contact, seed 51 declined with zero steps; within 0.012 mm of scratch at every step; the unchanged
  frozen monitored step ran from the settled pose with 0.000 mm base drift.
- **Protective-stop verification — complete (registered, seed 54):** 0.376 m/s² peak deceleration, 0.045 mm residual travel,
  no contact, at rest within two steps.
- **Frozen paired evaluation — complete (seeds 100–179, one attempt per algorithm per scene):**
  - F047 **22/80** against F046 **16/80** within 1,050 total steps; **19/80** against **16/80** within 750.
  - Six paired gains at 1,050 (115, 117, 122, 167, 171, 178), three at 750; zero regressions.
  - 22 blocked scenes: 19 recovered, 3 declined at preflight (148: beyond the 2.8 cm cap; 153, 164: deficit on another
    arm part). No robot–fixture contact, no monitor stop.
- **Reading the result:**
  - Admission is not task success: 13 of the 19 admitted held-out scenes went no further.
  - Retreat, planning and execution share one simulator; this is simulator consistency, not physical validation. The
    recovery clause is simulator-specific and provisional. No physical safety validation and no native task completion.
- **Future verification item:** registered retreat-to-extraction handover (a registered extraction after a registered
  retreat, through the frozen `begin`) is untested.
- **Verification:** freeze verified before and after the evaluation; `docs/f047/trace_manifest.json` pins 1,902 raw files,
  all matching, with the F042–F046 manifests and freeze verifiers; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set:
  625 passed, 3 skipped.
- **Files:** `f047_worker.py`, `f047.py`, `f047_reg_worker.py`, `f047_bringup.py`, `f047_eval_worker.py`, `f047_eval.py`,
  `docs/robot_agent_f047_findings.md`, `docs/f047/`.

## Session 2026-11-12: F046 — contact-aware manipulation, frozen paired evaluation (complete; no demonstrated held-out improvement)

- **Scope:** extraction only, scratch simulation only (no registered episode, no placement, no native task success). All
  monitors, thresholds, physics, robot base and task definition unchanged; frozen F042–F045 files untouched.
- **Split:** development seeds 0–79 (all previously seen); evaluation seeds 80–99 registered before tuning and first built
  in the approved run. One object category (the only one graspable under the fingertip-to-floor rule), 10 cup models.
- **Analysis:** the late in-hand rotation is a roll about the handle's long axis. Sideways gripper tilt, gravity torque
  about that axis and a static friction model do not explain it. A contact measure at lift-off does not predict it.
- **Method:** a predictive scratch-dynamics rollout of the carried phase for each candidate grasp and plan (at most 8 per
  scene); the first candidate within 80% of the slip limits is executed, otherwise the scene is declined.
- **Development (seeds 0–79):** 26/80 extractions against 24/80 for frozen F045 (61, 64 recovered, none lost); execution
  monitor stops 9 → 1; 6 scenes declined in planning.
- **Frozen paired evaluation (seeds 80–99, one attempt per algorithm per scene):**
  - Both **2/20**, identical trajectories on seeds 90 and 99. No demonstrated held-out success improvement.
  - Execution monitor stops: F045 2, F046 0; F046 declined both (83, 86) in planning.
  - The late pitched-carry slip did not occur on these scenes; its mitigation is unvalidated out of sample.
  - 16 of 20 scenes failed upstream: 8 blocked at reset, 2 no grasp or approach, 6 no extraction plan.
- **Reading the result:**
  - Rollouts and execution share one simulator; prediction agreement is not independent physics validation.
  - Fewer monitor stops is an observed benefit in this simulator, not a demonstrated improvement in physical safety.
- **Not adopted:** a faster carry (same 26/80, one unpredicted pad loss); the static friction-utilisation model.
- **Next priority:** upstream feasibility — reset accessibility, grasp generation, collision-free extraction planning.
- **Verification:** freeze and evaluation manifests in `docs/f046/`; 526 + 90 F046 evidence files and all F042–F045
  evidence match their hashes; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `f046_worker.py`, `f046.py`, `f046_eval.py`, `docs/robot_agent_f046_findings.md`, `docs/f046/`.

## Session 2026-11-12: F045 — joint grasp-and-manipulation planning, frozen paired evaluation (complete)

- **Scope:** extraction only, scratch simulation only (no registered episode, no placement, no native task success). All
  monitors, thresholds, physics, robot base and task definition unchanged; frozen F042–F044 files untouched.
- **Split:** development seeds 0–39; seeds 40–59 historical and unused; evaluation seeds 60–79 registered before development
  and first built in the approved run.
- **Finding:** a close-and-lift probe showed that in-hand rotation at lift-off follows the skew between the pad faces and
  the handle's side faces, not tilt angle, pinch depth, torque or mass. Tilts along the handle's own axis hold like top-down.
- **Planner:** handle-aligned tilted grasps, skew-based stability tiers, F043 path family per grasp at a 0.20 rad then
  0.10 rad planning joint margin, joint ranking of grasp and plan, preflight inside planning.
- **What did not work:** a lattice A* extraction search (built first) led to no completed extraction and caused tracking
  stops on scenes that already worked; it is disabled by default. Small tilts (5°, 10°) across the handle slipped.
- **Development (seeds 0–39):** 13/40 extractions against 10/40 for frozen F044, all within 750 steps; no F044 success lost.
- **Frozen paired evaluation (seeds 60–79, one attempt per algorithm per scene):**
  - F045 **6/20** (60, 62, 68, 72, 75, 76); F044 **4/20** (61, 62, 68, 72); all within 750 steps.
  - Recovered 60, 75, 76; regressed 61.
  - Lift-off slips: F044 2, F045 0. A second slip mode, progressive rotation while the cup is carried pitched, stopped
    F045 on 61, 64, 70, 71 and is not addressed.
  - The 0.10 rad fallback was never executed on held-out scenes.
  - Seed 68 completed at 26.3 mm tracking error (limit 30 mm) and 0.128 rad in-hand rotation (limit 0.15).
  - No robot–fixture contact; one hard clearance stop per algorithm on seed 74 (3.00 cm, pre-grasp); other stops soft.
  - Cost: 4,967 s summed worker time for F045 against 3,853 s for F044.
- **Limitations:** held-out n = 20, net +2; one object category; most scenes still fail upstream (blocked at reset, no
  grasp) or for lack of an extraction path; no registered transfer; no native task success.
- **Verification:** freeze and evaluation manifests in `docs/f045/`; 539 + 113 F045 evidence files and all F042–F044
  evidence match their hashes; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `f045_worker.py`, `f045.py`, `f045_eval.py`, `docs/robot_agent_f045_findings.md`, `docs/f045/`.

## Session 2026-11-12: F044 — autonomous grasp and approach planning, frozen paired evaluation (complete)

- **Scope:** extraction only, scratch simulation only (no registered episode, no placement, no native task success). All
  monitors, thresholds, physics, robot base and task definition unchanged; frozen F042/F043 files untouched.
- **Split:** development seeds 0–39; evaluation seeds 40–59 reserved before any tuning and first built in the approved run.
- **Posture model:** the controller's null-space term makes arm posture close to a function of hand pose. It matches
  recorded F043 dynamic traces within 0.01–0.02 rad on average; the plain IK continuation was off by up to 1.47 rad.
- **Planner:** grasp-first generation (floating-gripper prefilter, multi-start goal postures), pre-grasp by retreat with a
  1 cm margin above the 3 cm free limit, route proposals verified by the unchanged checker, frozen F043 extraction and
  executor. Selection prefers top-down or 15 mm-deep pinches.
- **Development (seeds 0–39, scratch dynamic):** 10/40 extractions against 5/40 for F043; 22/40 scenes with a grasp and a
  verified approach against 10 with a top-down grasp. A 10 mm tilted pinch variant was rejected (slips).
- **Efficiency cycle (execution only):** blended route tracking plus posture-scheduled speeds. Same 10/40; within 750 steps
  5 → 10. Cost: peak tracking error 3–6 mm → 12–21 mm (free limit 30 mm).
- **Frozen paired evaluation (seeds 40–59, one attempt per algorithm per scene):**
  - F044 **5/20** (46, 52, 53, 55, 59), all within 750 steps; F043 **3/20** (46, 52, 55), none within 750 steps.
  - F044 funnel: 16 accessible → 15 grasp → 15 approach → 7 plan → 5 dynamic grasp → 5 extraction.
  - Two F044 monitor stops, both soft with a settled hold: seed 40 (tracking error at the start of the descent, cause not
    established) and seed 50 (tilted 5 mm pinch slipped). Telemetry in `docs/f044/eval_v1_monitor_stops.json`.
  - No robot–fixture contact and no arm clearance below the limits in any recorded trace.
- **Limitations:** held-out n = 20; 4/20 held-out and 12/40 development scenes are blocked at reset by the base position;
  8/20 held-out scenes have a grasp and approach but no extraction plan; no registered transfer; no native task success.
- **Verification:** freeze and evaluation manifests in `docs/f044/`; 448 + 93 + 104 F044 evidence files and 647 F042 /
  569 F043 raw files match their hashes; `pytest -q` with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
- **Files:** `f044_worker.py`, `f044.py`, `f044_eval.py`, `docs/robot_agent_f044_findings.md`, `docs/f044/`.

## Session 2026-11-12: F043 — measuring-cup extraction skill, registered transfer and fresh-scene test (complete)

- **Scope:** extraction only (no placement, no native task success). Same task and setup as F042; all monitors and thresholds
  unchanged.
- **Generalisation audit (original 20 scenes):** the frozen F042 method solves 1/20 (seed 18). 15 scenes fail before any
  extraction planning.
- **Geometric studies (Phases 1–4, each registered before its screen):**
  - an angled approach adds two-pad grasps on seeds 6 and 12 (5 → 7 scenes);
  - coupled lift-and-withdrawal makes seed 9 monitor-compatible with 1–2 mm margins;
  - pitching the cup during withdrawal gives monitor-compatible paths for long cups 7, 15, 16 from top-down grasps;
  - 7 scenes fail at the reset pose (arm within 3 cm of the drawer front) and 6 on counter clearance in the descent.
- **Scratch dynamics (Phases 5–6):** long cups first stopped right after lift-off (cup 1.73–1.76 cm above the floor). A lift-off
  completion guard fixed that; seed 16 extracted, 7 and 15 stopped later on the 1.8 cm carried-cup monitor.
- **Autonomous improvement (9 iterations, 64 scene runs):** balanced lift-off height from a clearance scan, margin-aware
  planning, path-parameterised tracking and cup-frame compensation. Seeds 7, 15, 16, 18 extract in scratch.
- **Frozen scratch evaluation (7 grasp-accessible scenes, one attempt each):** 4/7. The three scenes not used in development
  (6, 9, 12) fail before dynamics.
- **Registered transfer (frozen algorithm, one attempt each):** extraction complete on **seeds 18, 16, 15, 7**, no stop.
  - Carried-cup clearance 3.40 / 2.24 / 2.09 / 2.03 cm (limit 1.8); arm clearance ≥ 2.73 cm; joint margin ≥ 0.30 rad.
  - Scratch and registered runs agree within one step per phase, 0.1 mm and 0.001 rad.
- **Fresh-scene test (seeds 20–39, scratch, registered before the scenes were built):** funnel 20 built → 15 pre-grasp → 5
  top-down grasp → 3 plan → 2 pre-dynamics → **1 extraction** (seed 37, the same short cup as seed 18).
  - Seed 31 stopped dynamically: the pads lost the cup after the pitched lift.
  - Seeds 20 and 38 have no plan (joint margin; arm clearance); seed 35 has an approach IK discontinuity.
- **Limitations:**
  - poor generalisation (4/20 development block, 1/20 fresh block, no fresh long cup);
  - about three quarters of scenes have no top-down grasp from the fixed base;
  - about 4 mm clearance margin at best for long cups; the 5 mm handle pinch is marginal for 14–16 g cups;
  - runtime compensation, guard and monitors read simulator cup pose;
  - the latched stop was never triggered in a registered run.
- **Verification:** frozen hashes checked before every evaluation run; F042 evidence unchanged. 625 passed, 3 skipped.
  No production changes.
- **Committed:** 27 F043 scripts, `docs/robot_agent_f043_findings.md`, `docs/f043/` (55 artifacts) and
  `docs/f043/trace_manifest.json` (569 raw files). Raw traces stay gitignored.

## Session 2026-11-11: F042 — native RoboCasa cup retrieval, first native task success (complete)

- **Task:** native `PickPlaceDrawerToCounter`, measuring cup, seed 18, layout 1 / style 1, PandaOmron with RoboCasa's placement,
  delta OSC arm with the base held. The drawer starts 0.30 m open. Scripted, monitored executor; no model or policy.
- **Result:** one registered episode reached **native task success at step 911 of a 1,050-step experimental horizon**.
  - The original task limit is 750 steps; no success is claimed under it.
  - The native predicate first became true at step 873 and held on all 20 verification steps.
- **Screening (scratch; E0b registered):**
  - The first feasibility figure (13/20) was withdrawn (loose bounding box).
  - Mesh-based screening: six native tool groups allow gripper placement on 0/20 seeds; the measuring cup on 5/20, with no
    straight-slide extraction.
  - E0d: complete grasp-and-extraction solutions only on seed 18 (30/420 paths, all with a +30° yaw).
- **Two registered attempts stopped before the grasp:**
  - E1a at step 363: descent budget exhausted. The controller moves about 26% of each commanded delta per step.
  - E1c at step 228: tracking error (11 mm) at the end of a fast descent through an arm reconfiguration zone. The
    zero-command stop then drifted 15.4 mm.
- **E1d (scratch dynamic simulation):** the delta OSC was re-implemented and validated by replaying E1a and E1c (hand within
  0.85 / 1.64 mm; both stops reproduced at the exact step).
  - Drift cause: the goal is re-latched to the measured pose every step, so a zero command holds nothing.
  - Fix: a latched hold through the delta interface (hand back within 0.5 mm), and a fast-to-slow descent transition at
    z = 0.92 m.
- **E1e (registered):** extraction success, five checkpoints passed at step 669 of 750.
- **E2 Phase 0 (scratch):** E1e reproduced including the grasp (within 1 mm); a +19.5 cm placement reaches native success but
  needs about 240 more steps.
- **E2 (registered):** extraction identical to E1e, then carry, lower, release, withdraw.
  - Cup on the counter at step 779, pads off at 780, no stop, no hold, no robot–fixture contact.
  - Min arm clearance 2.73 cm (limit 1.8), min joint margin 0.303 rad (limit 0.05), peak tracking error 5.2 mm (limit 10),
    peak orientation error 0.099 rad (limit 0.10).
  - Scratch predicted 911 steps; the registered run took 911.
- **Limitations:**
  - one seed, one fixed scene, one engineered path; drawer already open; simulation only, with privileged state;
  - no reusable skill, no generalisation, no learned policy;
  - the latched stop passed scratch tests but was never exercised in a registered run;
  - yaw orientation error peaked at 0.099 rad against a 0.10 rad threshold;
  - success only under the 1,050-step horizon.
- **Verification:** each registered run passed its in-run preflight (E2: 81-file evidence manifest and 39 checks).
  625 passed, 3 skipped. No production changes.
- **Committed:**
  - the 19 F042 scripts (each worker imports the previous one unchanged);
  - the findings;
  - `docs/f042/` (registrations, summaries, evidence manifests, small scratch results);
  - `docs/f042/trace_manifest.json` (647 raw files). Raw traces stay gitignored.
- **Proposed next (F043, not started):** how many of the 20 measuring-cup scenes the same method can solve in scratch without
  per-seed tuning, what limits the rest, and whether any plan fits 750 steps.

## Session 2026-11-11: F041 — scripted RoboCasa OpenDrawer skill, official horizon and joint-limit monitor (complete)

- **Task:** native `OpenDrawer`, layout 1 / style 1, PandaOmron with RoboCasa's placement, OSC arm with the base held.
  - The drawer is a `kind="container"` object; `open` is RoboCasa's `_check_success` (fraction ≥ 0.95).
  - It uses the existing `open(container_id)` skill through `validate_call` / `verify`, with no schema change and no
    handle/joint/fraction values visible to the agent.
- **v1 (`cd8aac2b…`):** scripted state machine using privileged fixture geometry.
  - Reach check: scratch-IK continuation along the exact path. Grasp verification, then a monitored pull, release and verify.
  - Contact allowance: gripper to target handle only, in the grasp, pull and release phases.
  - E0 reach 17/20.
  - E1 seed 0 succeeded on attempt 3 (pull-budget and pull-termination bugs, both preserved and amended).
  - **E2 5/5** (0.983–0.985, 0 safety events).
- **Horizon audit:** 750 is enforced by the official runner (first success after any action ends the episode), not by
  `Kitchen`. v1 first success came at steps 777–805, so it was **not** horizon-compatible.
- **v2 (`0b6fb079…`):** bounded lookahead in lateral/transit only, along the same reach-checked path.
  - **First success at steps 668–696 on six seeds** (54–82 steps of margin).
  - The full skill ends at steps 827–855, after 750: benchmark success is not full completion.
- **Joint-limit diagnosis:** joint 2 sits at its real lower limit (−1.7628 rad) during approach, close and pull on seeds 15, 1
  and 3.
  - Identical in v1 and v2 (paired logging replay, bit-identical).
  - No tracking or grasp effect was measured. The reach check is optimistic about joint margins.
- **v3** (a subclass of v2): warning below 0.05 rad, and an abort on sustained tracking error at the limit (thresholds
  registered from nominal v2 data).
  - Offline 17/17.
  - Six seeds bit-identical to v2: warnings only, no aborts.
- **Remaining risks:**
  - joint-2 saturation blocks harder reaches, including cup retrieval;
  - one kitchen, six seeds × one run, 3/20 seeds unreachable;
  - abort paths are untested physically;
  - the official runner is emulated in-worker.
- **Verification:** selftest 12/12; offline v2 10/10 and v3 17/17. 625 passed, 3 skipped. No production changes.
- **Committed:**
  - the F041 workers, harness, diagnostic wrapper and offline checks;
  - the findings;
  - `docs/f041/` (registrations, summaries, analyses, snapshots);
  - `docs/f041/trace_manifest.json` (89 raw files). Raw traces stay gitignored.

## Session 2026-11-11: F040 — frozen RoboCasa manipulation benchmark and Swift baseline (complete)

- **Benchmark:** the F038/F039 RoboCasa counter, scripted top-down worker (`0b917002…`), 1 mm projected ground-truth poses.
  - Families F1 delivery, F2 clearing, F3 chains, F4 cycles, F5 restoration, F6 spatial selection, F7 zone placement,
    and F8 composition (held-out only, reported separately).
  - Each instance has a lower-bound-certified scripted reference.
- **Versions (all preserved):**
  - **v1** `73fd9d77…`: object generated on the planning boundary → generator bounds.
  - **v2** `8f810a47…`: F7 reference settled 0.03 mm outside its zone → 0.02 m interior reference margin; strict scoring
    kept.
  - **v3** `b9bc8b5a…`: pilot invocation 1 hit a `NameError` before any request (setup event preserved). Re-frozen as
    v3b `328af4b0…`, 7/7. A development-preflight gap of 0.1105 m settled to 0.109 m → 0.005 m spacing margin.
  - **v4** `d453a2af…`: frozen. Physical preflight dev 42/42, held-out 84/84 + F8 12/12 (518 actions, 0 rejections).
- **Development protocol** (`dev_inputs.json` `25774347…`, budget 252):
  - **36/42 success.** 68 requests, ledger = journal.
  - Failures: dev-F2-004, F3-004, F4-002, F4-005 planning; dev-F4-004 (swap no-op) and dev-F6-003 (wrong referent)
    goal.
  - The `report_dev` `TypeError` is preserved; reporting uses `f040_dev_analysis.py`.
- **Held-out protocol** (`heldout_inputs.json` `ec96ebc1…`, budget 576, configuration identical to development):
  - **F1–F7 60/84, F8 11/12, combined 71/96.**
  - 7 batches, 181 requests; ledger = journal in every batch; resume verified.
  - 0 infrastructure, isolation or leak issues.
- **Held-out failures (25):**
  - **21 planning:** F2 ×5, F3 ×4, F4 ×9, F5 ×2, F8 ×1. Every first-attempt failure was `DESTINATION_OCCUPIED`.
  - **4 goal:**
    - F4-002: incomplete accepted swap plan;
    - F6-005: wrong referent;
    - F7-001 and F7-011: goal-correct plans commanded onto the zone edge, settled 0.1 / 0.03 mm outside under strict
      scoring.
  - **0 control.**
- **Physical execution:** 348/348 actions verified, 0 rejections, 0 replans. This covers only the 75 accepted and executed
  episodes; the replan path was never exercised.
- **Distribution shift:** held-out contains F4 [3,1], [2,2] and [4] cycles (0/7, absent from development), more depth-4
  F3 chains (1/5) and two-blocker F2 instances (2/4). Matched structures are similar (F4 single swap 2/3 in both).
- **F5 caveat:** a failed F5 plan leaves the start poses, so goal fraction is 1.0 with milestone 0.0; use the milestone
  fraction.
- **Limitations:** one counter, four assets, simulator-derived poses, one run per instance, no execution-replan test,
  feasibility-only checker.
- **Verification:**
  - `f040_bench.py` selftest 61/61;
  - per-batch audits clean (`docs/f040/v4/heldout/audit_final.txt`);
  - Full suite with ROBOT_AGENT_ROBOSUITE_PYTHON set (uv run python -m pytest -q): 625 passed, 3 skipped;
  - no production changes.
- **Committed:**
  - `f040_bench.py`, `f040_robocasa_worker.py`, `f040_dev_analysis.py`, `f040_heldout_analysis.py`;
  - `docs/robot_agent_f040_findings.md`;
  - `docs/f040/`: version summaries and snapshots, v4 instances, frozen inputs, analyses, ledgers, batch manifests,
    audit;
  - `docs/f040/trace_manifest.json`, pinning 1,281 raw trace files. Raw traces stay gitignored.

## Session 2026-11-10: F039 — RoboCasa scene-graph planning, four-cube rotation (complete)

- **Task:** on the F038 RoboCasa counter, four cubes in four full slots (neutral ids, not in ring order). "Move every cube
  to the next slot clockwise [counterclockwise] as seen from above."
  - A temporary place ≥ 0.11 m from all cubes is required; the minimum is 10 physical actions.
  - Variants V1–V4: two assignments × two directions.
  - **O:** projected observation only. **G:** O plus a task-independent scene graph (poses, occupancy, containment,
    directional relations, distances, clearance flags; no goals, successors or staging hints).
- **Phase 1 preflight:**
  - **v1 failed** P0 (settling 1.18 mm, tilt 2.31° vs my 1 mm / 1°), P1 (a cube placed at the reach edge rested just
    outside it and could not be re-picked) and P4 (a false-positive token, "required").
  - **Approved corrections:** 2 mm / 5° limits; planning bounds = worker reach minus 0.02 m (worker reach and safety
    unchanged); the token fix.
  - **v2 failed** P1 only, on my layout-dependent info check.
  - **v2b passed all gates:** P1 24/24, P2 4/4 reference solutions in 10 actions with 0 rejections.
  - Frozen inputs `56a6cdc1…`.
- **Phase 2 (eight frozen attempts):**
  - O 3/4 success; G 2/3 completed evaluations plus one infrastructure timeout.
  - **G/V4:** the request timed out after 300 s; `results.json`'s `planning_infeasible` label is preserved, corrected to
    infrastructure in `results_correction_v1.json`.
  - Three valid pairs, with identical outcomes.
  - All 7 received first replies had correct goal assignments. V3 failed in both conditions on dependency/staging
    feasibility.
  - 6 of 7 first replies failed strict parsing (format revision).
  - 40 physical actions, 0 rejections. G used about 1.6–2.1× the prompt tokens.
- **Interpretation:** the bottleneck was move ordering and staging, not goal reasoning. The graph changed no paired
  outcome. No statistical or general claim; ground-truth current-frame poses, not perception or memory.
- **Verification:** `f039_scene_graph.py` selftest passes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625
  passed, 3 skipped. No production changes.
- **Committed:** `f039_robocasa_worker.py`, `f039_scene_graph.py`, `f039_run.py`, the findings, the `docs/f039` artifacts
  (all preflight versions, the frozen inputs, the Phase 2 raw results and correction) and the raw-trace sha256 manifest
  (62 files). Raw traces stay gitignored.

## Session 2026-11-10: F038 — temporal-spatial memory in Robosuite and RoboCasa (complete)

- **Task:** "Put the red cube back where it was when the task began. Put the blue cube where the red cube was just before
  the robot first picked the red cube up."
  - H1: red starts at A1 (0.12, −0.07). H2: red starts at A2 (−0.12, −0.07).
  - The same six-action scripted history in both. A test-only disturbance moves red to S (0, −0.07) on the first pick of
    blue.
  - Answers: red → A_h, blue → S.
  - The goal is empty, so there is no goal feedback. A feasibility-only checker and a privileged 0.03 m outcome check.
- **Phase 1 (Robosuite, scripted):**
  - H1/H2 continuation states exactly equal;
  - the timeline recovers both facts, first/last only red's start, current-only nothing;
  - 10/10 criteria, after an offline correction of my criterion-10 check.
- **Phase 2 (Robosuite, Swift):**
  - frozen inputs `299a92ec`;
  - current-only 0/2, raw history 2/2, timeline 2/2;
  - 13 calls; 3 of 4 history first replies were prose + plan (format revision);
  - 0 physical rejections.
- **Phase 3 (RoboCasa):**
  - **Install:** a separate `robocasa` env (Python 3.11.18, robosuite master `5ce6643f`, RoboCasa 1.0.1 `3443cdf3`,
    MuJoCo 3.3.1); minimal assets only.
  - **Evaluation-only worker:** scripted pick/place.
    - Failures found and fixed: the SugarCube001 asset defect (transit slip); gripper contact with the wall at y = 0.36,
      so reach is now y ≤ 0.30; the default spawn in front of the sink.
    - Gate 1 17/17 (identical repeat).
  - **Gate 2:** adapter 9/9.
  - **Gate 3:** original run failed 2 criteria (H1/H2 0.17 mm vs 1e-6); preserved.
  - **proj1:** 1 mm pose rounding, 28/28 offline checks.
  - **Swift:**
    - frozen inputs `35686646` and a 9-check preflight;
    - current-only 0/2, raw history 2/2, timeline 2/2;
    - all 4 history first replies had correct destinations but failed strict parsing (one format revision each);
    - exactly 14 calls; 0 physical rejections; no projection disagreements; no leaks.
- **Interpretation:** history was necessary. Swift retrieved both temporal facts in 8/8 history-enabled episodes. The
  timeline used fewer prompt tokens but did not improve observed correctness; formatting was the main failure.
- **Limitations:** n = 1 per cell, one layout; scripted manipulation of two chosen cube assets, not general RoboCasa skill
  support; ground-truth poses, no perception; RoboCasa equivalence only after the 1 mm projection.
- **Verification:** both F038 selftests pass. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
  No source changes.
- **Committed:** the six F038 scripts, the findings, the `docs/f038` artifacts (byte-identical copies, including the
  failed Gate 3 run) and the raw-trace sha256 manifest (110 files). Raw traces stay gitignored.

## Session 2026-11-10: F037 — spatial memory on a two-history Robosuite restore task (complete)

- **Task:** "The red cube must end in the region it started in. Put the blue cube in the other region."
  - H1: red starts in target. H2: red starts in parking.
  - Same task name, blue start and semantic disturbance (red moved to C on the first execute call not involving red).
  - After the disturbance the agent sees exactly equal states in H1 and H2 (worst difference 0.0): blue held, red at C.
- **Isolation:**
  - boolean goal feedback;
  - no expected coordinates in replan reasons or planning messages;
  - a goal-free checker, which establishes feasibility only, not goal satisfaction;
  - a privileged outcome check;
  - a rejected `finish` ends the episode with no model call.
- **Phase 1 (scripted, `f037_phase1.py`):**
  - object-centric memory succeeded in both histories;
  - the deterministic memoryless policy succeeded only in H2;
  - all 12 acceptance criteria true.
- **Phase 2 (Swift, `f037_phase2.py`):**
  - **Frozen inputs:** six inputs frozen before any call (sha256 `726f6e61`) after 22 checks.
  - **Protocol:** the scripted prefix and disturbance were common to all six; one episode per condition and history;
    at most 2 revisions.
  - **Results:**
    - current-only 0/2: identical inputs and the same plan in both (blue to target, red never moved);
    - raw history 2/2: the correct recall in prose with fenced JSON, so one format revision each;
    - structured memory 2/2: valid first plans, no revisions.
  - **Execution:** 0 physical rejections; no detected leakage. LLM calls 2/4/2, inference latency 16.1/86.9/20.9 s
    for A/B/C.
  - **Model:** `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4`, 16K verified, peak 2,695 tokens.
- **Interpretation:** history was necessary. Structured memory reduced calls and latency here, but the gain is not
  attributed only to the representation: B's extra revision was a format failure, and C precomputes region labels.
  Single trials, full visibility, short horizon. Raw history is not full conversation history.
- **Verification:** both self-tests pass. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 625 passed, 3 skipped.
  No source changes.
- **Committed:** both scripts, the findings, the `docs/f037` artifacts (Phase 1 manifest and results; Phase 2 frozen
  inputs and their hash, results, calls, pre-run journal) and the raw-trace sha256 manifest. Raw traces stay
  gitignored.

## Session 2026-11-10: F036 — reactive vs verified-plan Swift on six paired Robosuite scenarios (complete), F033–F035 corrected

- **Matrix:** frozen (sha256 3f67d73c): 2 nominal CLEAR, 2 nominal SWAP, D-PRE (pre-pick displacement), D-POST
  (post-success divergence).
  - All six were validated by a scripted preflight.
  - Disturbances were aligned by semantic event through an evaluation-side `RobosuiteEnv` subclass using the existing
    test-only hook, demonstrated with shifted execute indices.
  - No production changes.
- **Setup, both arms:** `swift15-27b:iq3xxs-ctx16k`, with 16K verified (82 starts, peak 10,074 tokens, 0 truncations);
  the F011c instruction; identical contracts and execution checks; one episode each.
- **Results, verified vs reactive:**
  - task completion 6/6 vs 5/6;
  - physical attempts 33 vs 53 (minimum 31);
  - model-caused physical rejections 0 vs 9;
  - LLM calls 16 vs 66.
  - Reactive D-PRE failed; reviewed category planning.
- **Verified arm with stated goals:**
  - 0/6 initially valid plans, all dependency-order failures;
  - bounded repairs succeeded (CLEAR 1, SWAP 2, both replans valid first attempt);
  - the D-PRE recovery had 2 unnecessary actions.
- **Attribution:** the arms also differ in planning granularity, prompt presentation and scripted vs model-selected
  execution, so the improvement is not attributed to verification alone.
- **Correction:** F033–F035 Swift episodes received an empty task instruction (F015/F017 TaskSpecs), so their goal-binding
  errors and repair counts are confounded. Marked correction blocks were added to the three findings docs and a
  `correction` field to their tracker entries. The original text, results and artifacts are unchanged.
- **Verification:** no source changes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 622 passed, 3 skipped,
  3 deselected.
- **Committed:** `f036_eval.py`, the findings, `docs/f036` artifacts (matrix, results, reviewed aggregate, pre-run
  journal) and the raw-trace sha256 manifest. Raw traces stay gitignored.

## Session 2026-11-10: F035 — Robosuite post-success state divergence (complete)

- **Disturbance:** the existing test-only hook, no code change: `{2: (cube_blue, −0.05, −0.08)}`. It moved blue during
  the next action (the pick of red), after blue's earlier verified successful placement. The shadow prediction stayed
  fault-free. F033 was reused unchanged: the frozen `f033_swift.py`, with the disturbance attached in memory.
- **Preflight (scripted, no model):** passed. The disturbance was applied once, and `STATE_DEVIATION` was raised on
  the successful pick. The replan started from the fresh observation with red held. The hand-written recovery verified:
  6/6 actions, goal met.
- **Swift episode:**
  - initial plan valid after one revision;
  - the pick of red succeeded, but its returned observation showed blue displaced (0.28 m);
  - `STATE_DEVIATION` detected on that successful action;
  - replanning started from the actual state, with red held;
  - the recovery plan needed two revisions before verification passed (it omitted blue, then picked while holding);
  - all six physical actions succeeded, with zero physical rejections;
  - final goal met;
  - 5 LLM calls, 58.6 s episode wall time.
- **Limitations:**
  - one deterministic episode and layout;
  - the disturbance is injected at the start of an action, not between actions;
  - no reactive baseline;
  - recovery exhausted the fixed revision budget.
- **Verification:** no source changes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 622 passed, 3 skipped,
  3 deselected.
- **Committed:** `f035_eval.py`, the findings doc, `docs/f035` artifacts and the raw-trace sha256 manifest. Raw traces
  stay gitignored.

## Session 2026-11-10: F034 — Robosuite disturbance recovery with verified planning (complete)

- **Scenario:** F015 CLEAR, seed 0, with the registered F017 C1 test-only disturbance (red moved to (−0.05, −0.08) at
  execute call 2, after validation and grounding). The shadow checker stays fault-free. F033 was reused with no code
  changes: the frozen `f033_swift.py`, with the disturbance attached in memory and recorded in a wrapper manifest.
- **Preflight (scripted, no model):** passed. The disturbance was observable, detected on the affected pick and
  applied exactly once. The replan started from the fresh observation, and the hand-written recovery verified and met
  the goal.
- **Swift episode:**
  - initial plan valid after one revision (v0 bound red to parking);
  - disturbance detected during the affected pick (`OBJECT_NOT_AT_POSE`, 0 actions latency);
  - replanning from the actual observed Robosuite state;
  - recovery plan valid on its first attempt, with two successful recovery actions;
  - final goal met;
  - 0 model-caused physical rejections;
  - 3 LLM calls, 36.7 s episode wall time.
- **Attribution correction:** the raw `f033_swift` summary labels the injected pick failure as model-caused. The
  corrected, trace-derived classification (disturbance-induced) is in `docs/f034/swift/attribution_correction.json`;
  the raw results are unchanged.
- **Limits:** one deterministic layout, one pre-pick disturbance, no carried-object disturbance, no reactive
  comparison.
- **Verification:** no source changes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 622 passed, 3 skipped,
  3 deselected.
- **Committed:** `f034_eval.py`, the findings doc, `docs/f034` artifacts and the raw-trace sha256 manifest. Raw traces
  stay gitignored.

## Session 2026-11-10: F033 — Robosuite verified-planning integration (complete)

- **Implementation (opt-in, mock defaults unchanged):**
  - `plan_check.physical_precheck` and `check_plan(bounds, clearance)` mirror the worker's reach and
    finger-clearance refusals. `PlanFollower(tolerances=...)` takes `PHYSICAL_TOLERANCES`.
  - Settings come from the backend: reach (−0.15, 0.15, −0.12, 0.36); clearance 0.09 + 0.02 = 0.11 m.
  - Robosuite action contracts are rendered from backend values (11 clauses validated).
  - No worker, controller, skill, `AgentLoop` or planner changes.
- **Tests:** `test_plan_check_physical.py` (40), including 16 recorded Robosuite states (held ones too) reconstructed
  exactly. The F028 regression test is unchanged.
- **Phases (one deterministic episode each, seed 0):**
  - **1, scripted CLEAR:** 4/4 actions, goal met, no divergence.
  - **2, Swift CLEAR:** v0 bound red to the wrong region; v1 valid after 1 revision. 4/4 actions, goal met.
  - **3, scripted SWAP preflight:** 6/6 actions, tightest clearance 0.119 m.
  - **3, Swift SWAP:** v0 swapped bindings; v1 hit a blocker; v2 staged at (0, 0) and was valid after 2 revisions.
    6/6 actions, goal met.
- **Across all four:** every executed plan passed the checks before motion, with 0 model-caused rejections and no
  divergence.
- **Limitations:**
  - deterministic simulator episodes only;
  - no disturbance recovery and no reactive baseline on Robosuite;
  - no staging generalisation;
  - shadow verification does not predict control success.
- **Verification:** full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 622 passed, 3 skipped, 3 deselected.
- **Committed:** implementation, tests and fixture, `f033_eval.py`, `f033_swift.py`, `f033_swap.py`, the findings doc,
  `docs/f033` artifacts and the raw-trace sha256 manifest. Raw traces stay gitignored.

## Session 2026-11-09: F032 — planning vs plan-verification ablation, three-cube dependency chain (complete)

- **Task:** a depth-2 transitive chain (blue in target, green in parking, storage free; goals red→target,
  blue→parking, green→storage). Instruction in mention order, no hint. No source changes. Only green→blue→red of the
  six orderings is valid (6 actions, no staging); the hand-written solution was validated in the checker and through
  `AgentLoop`.
- **Setup:** `swift15-27b:iq3xxs-ctx16k`, with 16,384 tokens verified before and during the run (14 starts, peak
  6,044, 0 truncations). F030 contracts in every arm. One episode each.
- **Results:**
  - **A reactive:** success, 9 attempts (minimum 6), 1 rejection, 11 calls, 160.3 s.
  - **B plan-only:** failed at its second action; the mention-order plan put red into the occupied target.
  - **C verified**, from B's identical plan: v0 blocked by blue → v1 blocked by green → v2 valid. Success, 6 actions,
    0 rejections, 2 new calls (about 39.4 s including B's planning call).
- **Attribution:** B vs C isolates verification plus repair combined, not verification alone. B and C use scripted
  replay; A uses autonomous selection. These are deterministic single counts, not rates.
- **Potential scaling limit:** repair resolved one dependency per revision, against a budget of 2 revisions.
- **Verification:** no source changes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 582 passed, 3 skipped,
  3 deselected.
- **Committed:** `f032_eval.py`, the findings doc, `docs/f032` artifacts and the raw-trace sha256 manifest. Raw traces
  stay gitignored.

## Session 2026-11-09: F031 — cyclic dependency (two-cube swap), reactive vs verified-plan Swift (complete)

- **Scenario:** the committed SWAP layout (each cube in the other's goal region) with the frozen F011c instruction.
  No source changes were needed; 10 support checks passed, including a hand-written 6-action solution through
  `AgentLoop`.
- **Original reactive run:** INCOMPLETE. It cycled without staging (10 attempts, 4 rejections), then hit the
  4,096-token context: 3 `length` finishes and the loop ended it. 14 calls, 146.9 s.
- **Reactive 16K rerun (separately approved):**
  - Model tag `swift15-27b:iq3xxs-ctx16k` (base plus `num_ctx 16384`, same weights and template, digest a0f244d4).
  - The context was verified in the server journal before and during the run (`n_ctx` 16384 on all 17 starts, peak
    6,075 tokens, 0 truncations).
  - Result: success, 14 physical action attempts, 4 rejections plus a rejected finish, 17 LLM calls, 194.6 s. It
    staged only after a rejected finish.
- **Verified plan (F029 protocol plus F030 contracts):** success, 6 actions (minimum), 0 rejections, 3 planning calls
  (2 revisions), 35.4 s.
- **Attribution:** the verified workflow combines contracts, full-plan generation, verification and scripted
  execution, so its advantage is not attributable to verification alone. n=1 per arm, one layout, mock.
- **Verification:** no source changes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 582 passed, 3 skipped,
  3 deselected.
- **Committed:** `f031_eval.py`, `f031_ctx16k.py`, the findings doc, `docs/f031` artifacts and the raw-trace sha256
  manifest. Raw traces stay gitignored.

## Session 2026-11-09: F030 — action-contract-aware planning (complete)

- **Intervention:** general open/pick/place contracts and resource rules, derived from the skill preconditions,
  `placement_conflict` and the mock environment's effects. 17 clauses were validated against the code and frozen
  (sha256 e9d211b4) before inference. The block was added to every F029 planning message; nothing else changed.
- **Four frozen F029 episodes, one run each:**
  - initial-plan validity 0/4 in both F029 and F030, with identical initial plans;
  - task success 3/4 → 4/4;
  - minimum action count reached in 2/4 episodes, against 0/4;
  - 0 model-caused invalid physical actions in both;
  - 14 vs 13 LLM calls.
- **Finding:** the contracts did not improve initial planning. They may have improved validator-guided repair, but
  the evidence is four deterministic episodes.
- **Costs:** the D1 replan produced one prose-wrapped (`json_invalid`) reply and cost more (74.8 s vs 57.5 s); prompts
  are about 15% longer.
- **Verification:** no source changes. Full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 582 passed, 3 skipped,
  3 deselected.
- **Committed:** `f030_eval.py`, the findings doc, `docs/f030` artifacts and the raw-trace sha256 manifest. Raw traces
  stay gitignored.

## Session 2026-11-09: F027–F029 — feasibility query, verified planning, closed-loop replanning (complete)

- **F027:**
  - Opt-in read-only `check_feasibility` tool (`feasibility.py`, `AgentLoop(feasibility_tool=False)` default),
    17 tests.
  - Swift 27B made 0 queries in the nominal episode. The trajectory equalled F025 reactive: 2 invalid, 9 physical,
    11 calls.
- **F028:**
  - `plan_check.py` checks a JSON plan in a fresh fault-free shadow mock through `validate_call`, env transitions,
    `verify` and `check_goal`. The first failure is reported with feasibility reasons and blockers.
  - 29 tests, including `AgentLoop` parity and isolation.
  - **Frozen one-revision run: FAILED.** v0 `DESTINATION_OCCUPIED` (blocker blue); v1 `ALREADY_HOLDING`.
  - **Separate approved continuation (second revision, beyond the frozen budget):** v2 valid, 7 physical
    (minimum 5), 3 planning calls, 34.4 s.
  - Scripted replay of v2 through `AgentLoop`: success, 0 rejections, final state matched the checker's prediction.
- **F029:**
  - `shadow_env` from any actual state, `predicted_states`, and an opt-in closed-loop `PlanFollower` (replan after
    an unexpected failure or deviation, no fallback). 21 tests plus 18 regression tests against the frozen F028
    checker.
  - Four pre-registered episodes: success **3/4**, initially valid plans **0/4**, 0 model-caused invalid physical
    actions.
  - N2 used up the 2-revision budget and stopped with 0 physical actions, with no fallback.
  - D1 recovered from the disturbance through one replan from the actual state (12 physical, minimum 10).
- **Limitations:** n=1 per condition, mock only, hand-derived minimums, revision budgets chosen after F028, and plan
  replay is not autonomous tool selection.
- **Verification:** full suite with `ROBOT_AGENT_ROBOSUITE_PYTHON` set: 582 passed, 3 skipped, 3 deselected.
- **Committed:** code, tests, scripts, `docs/f027–f029` artifacts (including `docs/f028/frozen_src`) and the raw-trace
  sha256 manifests. Raw traces stay gitignored.

## Session 2026-11-09: F026 — structured world state for dependency planning (complete)

- Opt-in structured observations (region occupancy/capacity, container contents, gripper capacity) derived from the
  state alone; default serialization unchanged. tests/test_structured_obs.py 14 passed, 2 skipped; suite 497 passed.
- Swift 27B on the frozen F025 nominal layout, no staging guidance: structured state and structured state + schema
  descriptions both succeeded with 3 invalid actions, 1 dependency-order violation, 10 physical actions, 12 LLM calls,
  and no anticipatory obstruction handling.
- Finding: correct occupancy information, with or without field descriptions, did not improve anticipatory planning;
  only procedural guidance (F025) did. Limitations: n=1 per condition, one mock layout, no rule-only intervention,
  possible observation-length confound.
- Committed implementation, tests, scripts, docs/f026 artifacts and the raw-trace sha256 manifest.

## Session 2026-11-09: F025 — dependency planning, dynamic replanning and environment semantics (complete)

- Scenario: red cube in a closed box, delivery region occupied by blue (existing capacity rule). Only code change:
  Faults.perturb_while_holding (state-triggered, default off) + 5 tests. Hand-written validation passes.
- Swift 27B, thinking off, one deterministic episode each: reactive nominal (goal met, 9 actions, 2 invalid, 11 calls);
  reactive disturbed (goal met, clean 5-action recovery, same initial ordering failure); plan-first (goal met, 8 actions,
  1 invalid, plan missed the occupant); task semantics (goal met, 5 actions, 0 invalid, 7 calls).
- Finding: planning alone did not fix dependency ordering; the occupancy constraint plus staging guidance did.
  Limitations: n=1 per condition, mock, one layout, rule and strategy combined, recovery after earlier feedback.
- Suite 483 passed, 1 skipped. Committed code, tests, scripts, docs/f025 artifacts and the raw-trace sha256 manifest;
  raw traces stay gitignored.

## Session 2026-11-09: F024 — Qwen3-8B vs Swift 1.5 27B on the symbolic harness (complete)

- Paired, deterministic: 12 frozen episodes (6 closed, 3 open, 3 recovery; matrix sha 2a2d2222), identical production
  harness and requests, thinking off verified for both, P-call isolation, one model per process.
- First action correct: Swift 12/12 vs Qwen3-8B 3/12 (closed 6/6 vs 0/6). Invalid actions 0 vs 13. Task success 12/12
  both; recovery 3/3 both (Swift fewer calls). LLM calls 62 vs 80.
- Time: 1.48x wall per success for Swift under isolation (reload per call); warm E01 replay 4.0x per call (2.28 vs 0.57 s),
  identical tool calls to the run.
- Limitations: one run per model, mock only, three layouts, chat templates differ by necessity.
- Committed: f024 scripts + unchanged helper deps, docs/robot_agent_f024_findings.md, docs/f024/ (matrix, results, warm
  check, raw-trace sha256 manifest). Raw traces stay in traces/f024_harness_v1 (gitignored).

## Session 2026-11-09: F023 — AMP-style motion programming prototype and local Swift evaluation

- AMP1 (apple-aiml-research/ml-amp @ ba7035c2) inspected; design + implemented spec in f023_amp_design.md (uncommitted).
- Prototype (committed): robosuite motion API with worker-side swept-clearance checks and runtime
  monitors (6 mm margin = 6 mm off-path abort), bwrap+seccomp sandbox, host RPC validation, independent verify().
  Tests 478 passed, 1 skipped (128 new). Scripted expert 17/17 on frozen layouts; unsafe hand-written programs refused.
- Swift 1.5 27B IQ3_XXS (Ollama built-in template, thinking on, 6144 cap) on dev0: 0/1. Valid first program refused
  safely at grasp descent; both revision calls ran out of tokens in thinking without code. NO-GO in this configuration;
  native template / reduced reasoning / larger cap untested.
- Claude Opus arm frozen (traces/f023_opus_v1/frozen), not run. Experimental scripts and traces remain uncommitted.

## Session 2026-11-09: F022 — state-grounded skill selection with Qwen3 (evaluation only, INCOMPLETE)

- Frozen matrix traces/f022_eval_v1/matrix.json (sha 06ad0aad…4647): F021 C1–C6 × A baseline / B thinking /
  C generic feedback / D first-error stop × 3 repeats. qwen3:8b digest 500a1f06…, Ollama 0.40.2, temperature 0.
- Closed at 18/72 episodes: the harness aborted on llm_error (B/C5/rep0 timed out at the 300 s client timeout).
  Journal 92 vs 91 recorded rows, 1 truncation; otherwise isolation clean. Not resumed by decision.
- Observed (k/n, one repeat, not rates): closed-container first action opened first B 3/3 vs A 0/3, C 0/2, D 0/2,
  F021 0/12. Recovery after injected disturbance B 0/2 (gave up with repeated finish; timeout) vs A 2/2, C 1/1.
  B cost ~14× tokens (2376 vs 174) and ~4.5× wall time (121 vs 27 s) per episode.
- Not established: rates, repeat consistency, C6, whether thinking helps beyond the first action.
- No production changes. f022_state_grounding.py and traces remain uncommitted experimental artifacts.

## Session 2026-11-09: F021 — containers and the `open` skill (mock), controlled Qwen3 evaluation

- Production: optional container fields (serialized only when set), open skill + CONTAINER_CLOSED pick precondition,
  container skills offered only for container tasks (tool_schemas(task), validate_call), env containers/faults,
  1-line loop change. Rearrangement requests verified byte-identical to frozen F011c. tests/test_containers.py (20).
- Review (no blocking): fixed validate_call gating, reset validation of container specs, layout/containers consistency.
- Eval (f021_eval.py, traces/f021_eval_v2): reference 6/6; Qwen3 reactive 18/18, plan-first 18/18; repeats identical.
  Qwen3 never used container state proactively: first physical action was a blind pick in every closed-container case.
- Suite 313 passed; robosuite 56 passed; parity 756/756. Commit pending approval.

## Session 2026-11-09: F019–F020 — learned tool-level planning (evaluation only, closed)

- F019 (f019_*.py, traces/f019_*): MLP imitating the symbolic planner. Offline agreement 99.4% test / 92.4% shifted;
  closed loop learned 122/126 and 48/60 vs teacher 126/126 and 60/60 (naive 36/126, 15/60); Robosuite pilot 4/4.
  Failures: cycling on satisfied/goal-less cubes, repeated unsafe goal places stopped only by the clearance check.
- F020 (f020_dagger.py, traces/f020_v1, plan frozen first): NEGATIVE RESULT. On train scenes BC never deviated
  (420/420, 0 novel states of 2160), so the DAgger round added no information; the pre-registered retrain (51/60
  shifted) differs from BC only by reweighting/noise and added 4 unsafe-place failures. The no-progress guard alone
  reached 58/60 shifted (10 interventions) - deterministic enforcement, not learning.
- Decision: planner imitation is no longer a primary research objective; the symbolic planner stays the baseline.
  Next direction undecided. Scripts and traces remain uncommitted experimental artifacts.

## Session 2026-11-08: F018 — clearance-aware goal planning and held-object recovery

- policies/planner/executor: `_crowding` physical blockers at goal centres; held cube with a crowded goal is staged;
  `clearance` = physical place clearance (0.09) and new `staging_margin` (default 0.02); negatives rejected.
  F016 semantics superseded (F016 behaviour = clearance 0.09 + margin 0.02; f017_robustness.py uses F016-style values).
- Replay of the frozen F017 matrix (f018_replay.py, traces/f018_replay_v1): 19/20 goal_met; 17 prior successes
  unchanged; C3 recovers in 8 skills; B0.15nr succeeds in 6; B0.00 (clearance off) bounded livelock as before.
- Tests: 330 passed, 1 skipped, 3 deselected, 3 warnings (full suite, simulator); parity 756/756; F018 mutations (scratchpad) 7/7 caught.
- Review: no blocking; applied validation of negative values, record updates, stronger staging assertion, removal
  of a test-shaped branch (monkeypatch lambda now takes clearance). Limitation: off-centre satisfied cube crowding
  another goal -> CONFLICTING_GOALS (re-centring not planned).

## Session 2026-11-08: F016 — physically safe staging for two-cube SWAP (Robosuite)

- policies/planner/executor: optional `clearance` (default 0 keeps mock and CLEAR identical; parity 756/756).
- Worker/adapter: test-only `configure_test(transit_budget)` / `test_transit_budget`.
- tests/test_robosuite_multi.py: 2 unit + 6 simulator tests (SWAP nominal, no-clearance control, reproducibility,
  NO_STAGING, disturbance after staging, transit fail-closed); tests/test_executor.py signature list + `clearance`.
- Measured: SWAP goal_met in 6 skills, 0 failures/replans/refused places; control refused + LIVELOCK stop;
  disturbance -> STATE_DEVIATION -> 1 replan -> goal_met; transit budget 0 -> bounded fail-closed.
- Full suite with simulator: 324 passed, 1 skipped. Mutations (scratchpad): 7/7 caught.
- Consolidated review: no blocking; should-fix follow-ups recorded in feature_list.json F016 notes.

## Session 2026-11-08: F015 — two-cube Robosuite manipulation with planner + PlanExecutor

### Changes
- robosuite_worker.py: TwoCubeScene + TwoCubeBackend (scene="two_cube"); single-cube Backend unchanged.
- robosuite_env.py: `scene=` and test-only `test_perturb_at` (sent after each reset).
- executor.py: optional `tolerances` (PHYSICAL_TOLERANCES); mock default unchanged.
- tests/test_robosuite_multi.py (new, 20); tests/test_executor.py signature assertion includes `tolerances`.

### Verification
```bash
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python uv run python -m pytest tests/test_robosuite_multi.py -q  # 20 passed
ROBOT_AGENT_ROBOSUITE_PYTHON=... uv run python -m pytest tests/test_robosuite_env.py -q   # 22 passed
ROBOT_AGENT_ROBOSUITE_PYTHON=... uv run python -m pytest -q -m "not requires_server"       # 316 passed, 1 skipped
```
- Measured: nominal goal_met, 4 skills, 0 failures, 0 replans; perturbed run 5 skills, 1 failure
  (OBJECT_NOT_AT_POSE, no_grasp_contact), 1 replan, goal_met; same seed reproduced exactly.
- Mutation script (scratchpad): 10/11 caught; transit non-convergence guard survives (never triggered).
- Architecture + verification reviews: no blocking findings; should-fix items applied (subclass instead of
  setattr, fixed cube_b size, perturbation record kept on early refusals, transit fail-closed, reset
  clearance checks, non-vacuous reproducibility, independent ordering/displacement checks, more branches).

### Remaining limitations
- One layout; no staging/cycles/barrier; planner staging unaware of PLACE_CLEARANCE (would livelock-stop).
- Held-pose relaxation not exercised physically; reproducibility within one process/build only.

## Session 2026-11-08: F011–F014 consolidation and milestone closure (documentation only)

- Findings report: docs/robot_agent_f011_f014_findings.md (architecture evolution, result tables with denominators, failure examples,
  observed vs interpreted, limitations, future directions). Every number checked against its saved source.
- Closed: F012 end-to-end evaluation (complete), F013 and F014 (evaluation only; nothing promoted to src/).
  Experimental scripts and traces stay uncommitted in the repo root / traces/.
- Key results: trusted goals + planner + PlanExecutor solved every tested mock condition incl. one recovery;
  language grounding remains open (Qwen3 never abstained in F014; F014's gain came from the deterministic
  analysis, LLM added no measured value on the dev set).
- Tracking fix: feature_list.json had a duplicate top-level baseline_test_status (added during F012c);
  moved into meta.
- Next research direction: undecided (language grounding with confirmation / model learning / embodied execution).

## Session 2026-11-08: F014 evidence-grounded goal extraction (evaluation only, uncommitted)

- f014_evidence.py, f014_items.json (author-written dev set, frozen sha c3ca82e2 before verifier/inference);
  traces/f014_dryrun_v2 (150 gates), traces/f014_extract_v1 (66 Qwen3 calls, P-call isolation clean).
- 0 accepted-wrong in arms A/B/C (60 items). F014dev coverage: A 1/17, B 14/17, C 14/17. Qwen3 never abstained
  (0/18); every unauthorized proposal was blocked. Evidence spans always verbatim; bindings 67/92 supported.
- Known verifier defect (frozen, not fixed): modal "should end up in"/"needs to go into" -> UNCLEAR_STRUCTURE.
- Conclusion: coverage gain is from the deterministic analyser; the LLM adds no accepted coverage beyond arm C.

## Session 2026-11-08: F012 end-to-end evaluation and F013 grounding check (evaluation only, uncommitted)

- F012-eval (f012_e2e.py, traces/f012_e2e_v1, commit d253d73): 175 gates. PlanExecutor and the dependency-aware
  policy reach goal_met with 0 excess actions and 0 rejections on S1-S5, SWAP, NO_SUBGOAL; frozen Qwen3 fails S2
  and S3. Controlled valid recovery: STATE_DEVIATION -> new BFS-optimal plan -> gold goals met (1/3 replans);
  max_replans=0 stops with REPLAN_BUDGET_EXHAUSTED. Limits: gold goals vs language; mock only; one recovery case.
- F013 (f013_grounding.py, traces/f013_grounding_v1): closed restricted grammar + exact binding match; 104 gates.
  Frozen F012a replies: 0 accepted wrong, 0 false rejections (N1/N4/N2/N3 clarify, Q1 extra goal rejected,
  C1/C2 accepted then infeasible). Adversarial dev items: 0 accepted wrong, 2 contextual false rejections.
  Closed as an evaluation milestone; parser NOT promoted to src/. Development set only, no held-out claim.
- Rejected fault injections are not transactional (env step/t advance before InvalidFault); open.

## Session 2026-11-08: F012c — closed-loop symbolic plan execution and bounded replanning (mock), B006

### Changes
- src/robot_agent/executor.py (new): PlanExecutor, an LLMClient driven by the unchanged AgentLoop.
- src/robot_agent/planner.py: `_apply` -> public `simulate(state, step)` with explicit InvalidStep; plan() maps a
  rejection to PLANNER_INTERNAL/SIMULATE_REJECTED. Plans unchanged (parity 756 gates, same sequences).
- src/robot_agent/env.py (B006): InvalidFault for perturbations/silent drops that would overlap a cube, overfill
  a region, move a held, non-cube or unknown object; fail_once now honoured for place (as documented).
- tests/test_executor.py (new, 55 tests).

### Design decisions
- Coordinates always from the newest delivered state; expected post-state = simulate(delivered, issued step).
- Livelock = second replan from a physically identical state (deterministic planner => same plan), so every
  unchanged-state non-transient failure gets exactly one re-attempt; checked before a replan is counted.
- Missing/stale feedback costs one replan and an observe; never treated as success.
- Executor goals passed separately from TaskSpec.goal; AgentLoop goal_check stays the only success authority.

### Verification
```bash
uv run python -m pytest tests/test_executor.py -q            # 55 passed
uv run python -m pytest -q -m "not requires_server"          # 280 passed, 17 skipped, 3 deselected
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python uv run python -m pytest tests/test_robosuite_env.py -q  # 22 passed
uv run python f012b2_parity.py f012c_parity_v2               # 756 gates, all pass, sequences unchanged
```
- Mutation script (scratchpad, uncommitted): 26/26 mutants of executor/planner/env caught by test_executor.py.
- Independent architecture and verification reviews: no blocking findings; should-fix items addressed
  (position-dependent livelock, planner exception as llm_error, instance reuse, bounds on pick, weaker
  advancement invariant / self-referential assertions).

### Remaining limitations
- Mock only; MISSING/STALE and place/finish prechecks reachable only via synthetic messages / _ground.
- STATE_DEVIATION end-to-end only for a moved bystander cube; silent drop and moved-into-region surface as
  execution failures (verify / env refusal) before the executor's own detection.
- physical_violations oracle mirrors placement_conflict geometry; faults do not check WORKSPACE bounds.
- InvalidFault aborts the episode without episode_end; refused silent drop already advanced step/t.
- A stop emitted on the last allowed turn ends as max_steps.

## Session 2026-11-08: F011c–F012b-2 — Qwen3 multi-object evaluation, goal grounding, symbolic planner

### Evaluation-only work (uncommitted scripts in repo root; evidence gitignored under traces/)
- F011c Stage 1 (f011c_eval.py, traces/f011c_clear_target_v1/): Qwen3:8b, P-call isolation, 15/15 valid.
  S1/S4/S5 goal_met optimal; S2 (unhinted red-first) max_steps and S3 (rejected prefix) failure_budget,
  both context-limited after the decisive error. First harmful decision: red placed into parking (blue's goal).
- Plan-first (f011c_planfirst.py, traces/f011c_planfirst_v1/): the plan was emitted with the observe call
  (not_separate, unparseable prose) 3/3; failure_budget.
- Plan-only on the authoritative S2 state (f011c_planonly.py): invalid red-first plan 3/3. Goal order reversed
  (f011d_goalorder.py): optimal 3/3, no dependency stated. Validate-and-repair (f011d_repair.py): same invalid
  plan for 3 candidates, 0/3 repaired.
- F012a goal extraction (f012a_goals.py, f012a_items.json, traces/f012a_extract_v1/): 22 items + 6 repeats.
  Clear instructions 15/16 exact (pairs order-invariant, contradictions extracted and rejected as infeasible);
  0/4 abstentions (invented goals; 2 would pass validation); no-state items invent ids. Not safe to connect
  to execution.
- F012b-1 planner (f012b_planner.py, traces/f012b_planner_v4/): 703 gates; 109 feasible cases valid and equal
  to an independent BFS relaxation optimum (witness replayed); goal re-prioritisation fixed 4/30 suboptimal cases.

### F012b-2 production changes
- src/robot_agent/planner.py (new): plan(goals, state, bounds, max_physical) -> Plan | PlanningFailure.
- src/robot_agent/policies.py: bounded staging shared via _staging_points(bounds)/_staging(..., bounds)/
  decide(..., bounds); structured stop codes in meta["code"] (text unchanged); defaults preserve F011b-1.
- tests/test_planner.py (new): 53 tests (execution through AgentLoop, permutation invariance, chain and
  cycle ordering, structured failures, bound edges, tie-breaks, non-mutation of state/env).

### Verification
```bash
pytest tests/test_planner.py -q             # 53 passed
pytest tests/ -q -m "not requires_server"   # 225 passed, 17 skipped, 3 deselected
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python pytest tests/test_robosuite_env.py -q  # 22 passed
python f012b2_parity.py f012b2_parity_v2    # 109 + 54 bounded cases, 756 gates pass (eval-only)
python f011c_eval.py dry-run f011c_dryrun_f012b2   # reference metrics/trajectories identical to dryrun_v5
```
- 20 mutations (ordering, priority rules, tie-break, occupancy checks, staging clearance/bounds, failure
  classification, validation checks, bound default/off-by-one, edge comparisons, input mutation, canonical
  order) each caught; sources restored by hash.
- Independent architecture and verification reviews: GO; should-fix items applied (PLANNER_INTERNAL for
  internal faults and unknown stops, explicit stop-code check instead of assert, INVALID_STATE, Literal step
  fields, bound/tie-break/boundary tests, gated and bounded parity).

### Remaining limitations
- Plans are open-loop and carry no expected post-states; F012c must ground each step and re-plan.
- Optimality is empirical (cube-only, disjoint regions, <= 4 cubes); BFS ignores bounds.
- BLOCKER_NOT_FOUND / policy CONFLICTING_GOALS stops are unreachable through validated input (tested via
  monkeypatch / decide()). Robosuite: one cube and one region; reach and barrier not modelled.
- Rerunning frozen eval harnesses now records a different src diff hash (expected).

## Session 2026-11-08: F011b-1 — naive vs dependency-aware deterministic policies (mock)

### Changes (new files only)
- src/robot_agent/policies.py: NaivePolicy and DependencyAwarePolicy over one pure decide() on the latest
  delivered world_state; InRegion subgoals only, stateless, at most one tool call per turn. DA clears an
  occupied destination (blocker to its own free goal or a staging point outside every region), then resumes.
- tests/test_policies.py: 23 tests.

### Behaviour (clear_target unless noted)
- Naive correct: goal_met, 4 executes. Naive reversed: failure_budget after 8 validation-layer
  DESTINATION_OCCUPIED (10 turns, 1 execute).
- DA correct and reversed: goal_met in the optimal 4 executes, 0 rejections.
- Swap layout: DA stages red at (-0.35, 0.3), 6 executes. Naive: failure_budget.
- Blocker without subgoal: DA stages blue at (-0.05, 0.3), 4 executes. Naive: failure_budget.
- Free target, reversed order: both follow the supplied order (no false dependency).
- Recovery after a scripted rejected plan: DA puts red back, parks blue, places red; 1 rejected plan,
  reactively recovered, 6 executes, 2 unnecessary actions.

### Verification
```bash
pytest tests/test_policies.py -v            # 23 passed
pytest tests/ -q -m "not requires_server"   # 172 passed, 17 skipped, 3 deselected
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python pytest tests/test_robosuite_env.py -q  # 22 passed
```
- Mutations (each fails its targeted tests; policies.py restored by hash):
  - DA without the pre-check; staging inside regions; chained pick+place; hard-coded coordinates;
  - reading the first tool result; always reordering; naive resolving dependencies; hidden state;
  - changed staging tie-break; naive placing into another subgoal's region.
- All 10 recorded against the final 23-test suite: mutations_v2.txt (M1-M8) and
  mutations_followup.txt (M9-M10). mutations.txt holds the earlier run of M1-M8 against the 22-test
  version.
- Evidence (gitignored): traces/f011b1_v1/.

### Review findings and corrections
- First review: commit. Corrections applied, test-only:
  - staging points pinned;
  - the recovery test now checks grounding;
  - place checks require the held cube's own goal region;
  - unnecessary_actions is None on failed episodes;
  - violations_executed renamed to invalid_state_observations;
  - rejection grouping only when adjacent;
  - unknown-region rejections counted, not raised;
  - proactive clearance computed from the trace and reported next to the policy's meta.mode count.
- Deferred limitations:
  - The stop paths are untested: conflicting goals (needs overlapping regions), no valid staging
    location, blocked with no blocker, naive holding a cube with no subgoal, and the duplicate-object
    constructor check.
  - A subgoal object or region missing from the delivered state raises KeyError, which the loop reports
    as llm_error.
  - The _blocker/placement_conflict equivalence is tested only on states traced in four layouts.
  - On-goal tasks are unsupported; there is no evaluation harness yet.

## Session 2026-11-08: F011a — multi-object occupancy and clear-target task (mock)

### Changes
- world.py: FailureCode.DESTINATION_OCCUPIED; CUBE_HALF 0.02, REGION_HALF 0.045; pure
  placement_conflict(): R2 region capacity first (target_region box already holding another cube's
  centre, same strict test as InRegion), then R1 cube footprint non-overlap. Held cube ignored; only
  cubes are solid.
- skills.py: _place_pre runs the check after NOT_HOLDING. env.py: MockTabletopEnv._place runs it on the
  live scene before release; _pick refuses non-cube objects ("'<id>' is not graspable").
- goals.py: clear_target_task() (blue in target, red elsewhere, parking empty; goal blue in parking AND
  red in target). Order follows from region capacity; no ordering predicate.
- tests/test_clear_target.py: 21 deterministic ScriptedLLM tests with an overlap/capacity invariant on
  every traced state.
- Unchanged: F010 grounding, tool schemas, policy classes, SYSTEM_PROMPT, memory, robosuite worker.

### Verification
```bash
pytest tests/ -q -m "not requires_server"   # 149 passed, 17 skipped, 3 deselected
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python pytest tests/test_robosuite_env.py -q  # 22 passed
```
- Mutations (each fails its targeted tests; sources restored identically): env check off; precondition
  off; held cube not excluded; plates/regions as obstacles; R2 removed; release before check (first
  attempt never released at all, redone faithfully); code made transient (caught by a direct pin, since
  no scenario can expose a retry); non-cube picks allowed.
- Evidence (gitignored): traces/f011a_v1/ (mutations.txt, mutation_m6_redo.txt, nonserver.txt,
  robosuite.txt).

### Independent review
- Verdict: commit, with warnings; no correctness defects, within scope.
- Limitations:
  - DESTINATION_OCCUPIED pre-empts UNGROUNDED_ACTION for a place chained after a pick into an occupied
    spot (validation precedes grounding; rejected without motion; untested).
  - B006: silent_drop_on_place and perturb_at can still create overlapping cubes, region over-capacity
    or invalid held-object states. Must be resolved before F011b disturbance evaluations.
  - B004: DESTINATION_OCCUPIED originates from harness validation (validation_error, no motion) or env
    execution (env_outcome failure); memory treats both alike.
  - Untested: y-axis boundaries, R2-before-R1 ordering by mutation, gripper pose after a refused
    non-cube pick, env-side error text, plate inside a region.
- Deferred to F011b: MultiPickPlacePolicyLLM, planning comparison, evaluation harness, CLI task.

## Session 2026-11-08: Milestone 1 Phase B2 — robosuite rejection and recovery paths through AgentLoop

### Changes (tests/test_robosuite_env.py only; no production change)
- Test-local fixtures: CountingEnv (records RobotEnv.execute() calls, attributed at call time to the tool
  call being handled), HybridLLM (scripted failure prefix, then PickPlacePolicyLLM reading only the
  message list), failure_layer (classifies each failed call by event chain, since codes are shared
  between harness and worker), assert_rejected_without_motion, assert_recovery_grounded.
- Counters kept distinct: RobotEnv.execute() calls (client side), backend WorldState.step (incremented
  by the worker even when it rejects), simulator control_steps (env_outcome.info, absent on rejection).

### Coverage, by layer
- Harness rejection, no execute() call: T1 blind correct pick -> UNGROUNDED_ACTION; T2 pick 0.08 m off
  after observe -> OBJECT_NOT_AT_POSE (validate_call, no grounding_check); T3 premature finish ->
  GOAL_NOT_MET; T6 place chained after a physical pick in one turn -> UNGROUNDED_ACTION ("holding changed").
- Worker rejection before motion: T4 place at (0.30, 0.30) inside the ±0.5 schema bounds but outside
  robot reach (seed 0) and on the barrier at (0.0, 0.14) (seed 7) -> OUT_OF_WORKSPACE; T5 pick("target")
  -> UNKNOWN_OBJECT with the worker's "not graspable" detail. Shown by one execute() call, step +1,
  info == {}, and unchanged sim time, object and gripper poses and holding; the grasp survives a rejected
  place; no retry.
- Physical failure after motion: NOT tested (see B005).
- Every test recovers to goal_met; each recovery pick/place is grounded by the tool_result delivered
  just before its turn (source_seq, source_call_id, source_step) and its arguments equal that state.
- T7: reset after an episode ending while holding restores the seed-0 initial state.

### Verification
```bash
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python pytest tests/test_robosuite_env.py -v
# 22 passed (two full runs 50.7 s / 49.9 s, post-review run 49.8 s); T4 alone 2 passed, T5 alone 1 passed
pytest tests/ -q -m "not requires_server"   # 128 passed, 17 skipped, 3 deselected
```
- Per test ~4.3-4.9 s (T7 ~1.7 s).
- Mutations (all fail exactly the targeted tests):
  - classifier treats worker rejections as physical -> T4 x2, T5 fail;
  - loop grounding check disabled -> T1, T6 fail;
  - worker steps the sim 3 times before rejecting (worker restored, sha256 a6f2a01f...) -> T4 x2, T5
    fail on sim time (6.9 -> 7.2 s, 7.0 -> 7.3 s, 0.0 -> 0.3 s).
- Evidence (gitignored): traces/robosuite_phaseB2_v1/ (run1, run2, run3_after_review, t4_alone,
  t5_alone, mutation_layer, mutation_grounding, mutation_settle_before_reject, nonserver).

### Independent review findings
- Verdict commit. Applied: exact object-state comparison, worker-detail assertion in T5, corrected
  HybridLLM docstring.
- Limitations:
  - Place-argument checks cannot detect hard-coding, since the target pose is a layout constant; a
    hard-coded seed-0 pick fails only by a ~1.6e-19 settle residue.
  - Execute attribution reads the loop's own tool_call events.
  - No mutation guards the provenance fields, attribution, argument equality or T7 reset equivalence.
  - Only the default test order was run; T7 compares realized init, holding, step and t, not the full
    sim/controller state.
  - The robosuite module now takes ~50 s (was ~16 s).
- Uncovered on robosuite: B005 (physical failures after motion, retries, F010 "moved", loop terminations,
  worker-only branches, displaced-cube recovery).

## Session 2026-11-07: Milestone 1 Phases A and B1 — robosuite baseline and seeded resets

### Phase A (no code changes)
- First recorded run of the robosuite tests: 10/10 passed (4 @sim) with
  ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python. Only
  test_rule_based_agent_loop_succeeds goes through AgentLoop; the other @sim tests call the env directly.
- Evidence: traces/robosuite_phaseA_v1/ (pytest output + the single AgentLoop trace).
- Review finding: the worker's np.random.seed had no effect; robosuite 1.5.2 draws cube size and
  robot init-joint noise from env.rng, and the placement sampler has its own generator.

### Phase B1 changes
- robosuite_worker.py: every reset installs fresh generators for env.rng and the placement sampler
  (independent SeedSequence(seed).spawn(2) streams when seeded; unseeded default_rng() otherwise, so
  seed=None never replays an earlier seed). backend_info gains `init` (seed, installed RNG source and
  entropy, robot_init_qpos pre-settle, cube size, z_ref, post-settle cube/eef poses) and `versions`
  (python, robosuite, mujoco, numpy, sha256 of worker/env/expert sources).
- tests/test_robosuite_env.py: 4 @sim tests (same seed -> identical realized init; seeds vary joints
  and cube size; seed=None installs fresh unseeded generators, checked via recorded RNG metadata rather
  than sample differences; versions/hashes recorded). All 4 fail on the pre-change worker; the
  seed=None test fails when the None branch keeps the previous generators (mutation run recorded in
  traces/robosuite_phaseB1_v2/test_evidence.txt).

### Evidence (traces/robosuite_phaseB1_v2/; v1 superseded)
- init_repro/: same seed -> identical realized initial state and observed state across two fresh
  worker processes; seed 0 identical first or after seed 1; seeds 0 and 1 differ; seed=None differs
  across processes, including after seeded resets.
- baseline/results.json: 10 seeded AgentLoop episodes (PickPlacePolicyLLM, region_pick_place, one
  fresh worker per episode) + repeats of seeds 0 and 3. Worker sha256 a6f2a01f... recorded in every
  episode; `sha256sum src/robot_agent/robosuite_worker.py` and `git diff HEAD -- src/ | sha256sum`
  (27f7d45c...) were checked equal to the recorded values before commit. robot-policy-learning 2c9ec6a,
  tracked files clean. Harness robosuite_baseline.py (uncommitted) sha256 86dc33ad...; repro_check.py
  sha256 4e7fc74f....
- All 12 episodes (10 distinct seeds + repeats of 0 and 3): goal_met, one pick and one place attempt, 0 retries, 0 failures, 0 F007 rejections, both
  F010 checks ok. Over the 10 distinct seeds: pick gripper-cube XY 0.000796-0.001145 m (mean 0.000899); cube z after pick
  0.1017-0.1019 (agent frame); episode control steps 325-357.
- Same seed reproduces the observed initial state (seeds 0 and 1, two processes; seed 0 also after
  seed 1). For seeds 0 and 3 (one repeat each) it reproduces the recorded skill endpoints and every
  other recorded event except call ids and timing. Complete per-control-step trajectories were not
  compared, so full trajectory determinism is not claimed. One machine, mujoco 3.3.5.

### Verification
```bash
ROBOT_AGENT_ROBOSUITE_PYTHON=~/miniconda3/envs/robot_policy/bin/python pytest tests/test_robosuite_env.py -q  # 14 passed
pytest tests/ -q -m "not requires_server"   # 128 passed, 9 skipped, 3 deselected
```

### Limitations
- n=10, one fixed layout (layout fixes cube/target poses; seeds vary cube size and joint noise only),
  deterministic scripted policy; no statistical claim. No failure path exercised on robosuite.
- F007 z check cannot fire after a worker-ok pick; F010 checks passing do not show enforcement.
- Place-phase gripper-cube XY is post-release, not a grasp measurement.
- Worker log deleted on close; env exceptions not caught by AgentLoop; no worker RPC timeout.

## Session 2026-11-07: F010 Observation-grounding contract

### Changes
- world.py: FailureCode.UNGROUNDED_ACTION.
- skills.py: requires_grounding() (skills with coordinate args: pick, place) and pure grounding_failure().
- loop.py: Grounding record (state rebuilt from the delivered world_state, source tool_result seq and call
  id), reset per episode; snapshot taken once per llm.step turn; check in _handle after validate_call and
  before dispatch; grounding_check trace event; llm_turn records grounding_source_seq/grounding_step.
- Tests: 27 new loop tests and 2 skill unit tests; 7 older tests gained an initial observe or a restructured
  multi-call turn (tests/test_loop.py x5, tests/test_ollama_client.py x2), assertions unchanged.

### Design decisions
- Grounding comes only from world states the loop returned in tool results (incl. failure, rejection and
  SKIPPED results). Task text, memory and model output never ground.
- Per-turn snapshot: every call in a turn is judged on what the LLM had seen before that step.
- Object-specific freshness: pick needs the target in the delivered state and not moved > GRASP_TOL;
  place needs the delivered holding state to match live. Destination pose is out of scope.
- After validate_call (existing codes keep precedence); once per call (GRASP_SLIP retries unchanged).
- Rejections return fresh state, count toward max_failures; SYSTEM_PROMPT unchanged.
- Pre-implementation trace scan (151 real Qwen3 episodes): 0 multi-call turns; 21 pick/place calls before any
  delivered state, all in memory-on runs.

### Verification
```bash
pytest tests/ -q -m "not requires_server"   # 128 passed, 5 skipped, 3 deselected
pytest tests/ -q -rs                        # 131 passed, 5 skipped (Ollama 0.40.2 up)
# skips: robosuite x4 (ROBOT_AGENT_ROBOSUITE_PYTHON unset), RUN_OLLAMA x1
```
- Mutation check: grounding disabled -> all 9 original rejection tests fail.
- Independent verification review: PASS on all five contract points; commit approved.

### Review findings / remaining
- B004: UNGROUNDED_ACTION enters F009 memory failure codes and the next success is recorded as a recovery;
  separate harness/policy validation failures from environment experiences before memory-on evaluations.
- pick does not compare holding state (contrived same-turn place-then-pick passes); place destination not
  grounded; future coordinate skills need explicit rules; no max state age for real hardware.
- Recorded Qwen3 blind picks were at (0.5, 0.5) and still fail OBJECT_NOT_AT_POSE first; F010 fires only on
  blind-but-correct picks and same-turn chains.
- Robosuite tests not run.

## Session 2026-11-07: F009b Stage 2 — recovery-action fix, Ollama reproducibility audit

### Changes
- 0f73e9f: recovery_actions now list only calls whose own outcome succeeded, derived per call_id from
  validation_error, env_outcome, verify and tool_result. Episode success is never used. Tests for rejected
  placement after a failed pick, mixed sequences, tool_result-only success, retries, skipped calls, missing ids.
- Hardening commit: INDEX_VERSION=2 (older indexes rebuilt even with unchanged mtimes), duplicate call IDs
  treated as ambiguous, non-dict args tolerated, end-to-end AgentLoop trace test, failed-finish tests.
  Success eligibility now requires episode_end success/goal_met and a passing FINAL goal_check (was: first
  goal_check). Corpus eligibility unchanged (77/77 indexed, identical contents).
- Evaluation-only scripts (untracked): pilot_memory_eval.py, ablation_first_action.py,
  ablation_recovery_variants.py, ollama_repro_audit.py; scratch: compare_memory_fix.py, inspect_memory.py.

### Findings
- Old parser recorded rejected place() calls as recoveries; corrected memory removed NOT_HOLDING attempts.
- Memory-on runs then opened with an ungrounded pick(cube_red, 0.5, 0.5), always rejected by validation.
- Reproducibility audit (traces/ollama_repro_audit_v1): identical request bytes give observe (cold, repeat,
  turn-1 prime) or pick (after the B5 prompt); tool-name logprob gap +6.09 nats cold vs -0.09 after B5.
  Explicit seed has no effect. Mechanism unverified.
- All earlier memory-on/off comparisons are confounded by server cache history (traces/CONFOUNDED_COMPARISONS.md).

### Verification
```bash
pytest tests/ -q -rs
# Result: 104 passed, 5 skipped (robosuite x4, RUN_OLLAMA x1). The 3 requires_server Qwen3 tests in
# test_loop.py ran against the local Ollama (mark not registered, so they do not skip without a server).
```

### Remaining
- F009 behavioral evaluation remains partial/confounded. 30-pair memory-on/off evaluation not run; needs controlled server history per LLM call.
- Only the first success after a failure is recorded; observe can occupy the slot.
- BACKLOG — parser/loop divergence (present since 0f73e9f, not a regression, not fixed): an env SkillOutcome(ok=False,
  failure=None) is a success to the loop (verify returns None) but a failure to the parser, which can create
  a spurious pending failure. Mock backends are not known to emit it.
- BACKLOG — INDEX_VERSION=2 makes the version-1 traces/.memory_index_frozen.json stale: eval scripts that copy it now
  rebuild from live corpus dirs (exclude_patterns ["test_"]) and their frozen-index hash no longer proves a
  frozen corpus. Regenerate the frozen index at version 2 before any further evaluation.
- Observation-grounding contract: implemented as F010 (see next session entry).

## Session 2026-11-07: F008 Baseline Qwen3 Replanning Evaluation

### Changes
- Added test_failure_context_structure (deterministic infrastructure check)
- Added test_qwen3_nominal_pick_and_place (Eval 1: baseline)
- Added test_qwen3_recovers_from_moved_object (Eval 2: OBJECT_NOT_AT_POSE recovery)
- Added test_qwen3_recovers_from_postcondition_failure (Eval 3: POSTCONDITION_FAILED recovery)
- All live tests marked with @pytest.mark.requires_server

### Verification
```bash
# Deterministic infrastructure test (no Ollama required)
pytest tests/test_loop.py::test_failure_context_structure -v
# Result: 1/1 passed

# Live Qwen3 evaluations (requires Ollama at localhost:11434)
pytest tests/test_loop.py -k 'qwen3' -v -s --tb=short
# Result: 3/3 passed
```

### Design Decisions
- **Evaluation focus**: Measure baseline Qwen3 capability, not predetermined sequences
- **Minimal deterministic testing**: One infrastructure check, not scripted action sequences
- **Live LLM evaluations**: Three scenarios with trace analysis
- **No prompt enhancements**: Defer guidance/examples until after baseline measurements
- **Metrics collection**: Task success, recovery success, LLM turns, tool calls, termination reasons
- **Trace analysis**: Extract Qwen3's coordinate choices and recovery patterns from JSONL logs

### Baseline Measurements
```
Nominal execution: success=True, llm_turns=4, skills_executed=2, failures=0
Tool call sequence: observe → pick → place → finish

Moved-object recovery: success=True, llm_turns=5, skills_executed=3, failures=1, reason=goal_met
Pick coordinates: [(0.1, -0.2), (0.2, -0.2)]
Coordinate change: Δx=0.1000, Δy=0.0000

Postcondition-failure recovery: success=True, llm_turns=5, skills_executed=3, failures=1, reason=goal_met
Event sequence: observe → pick → FAIL(POSTCONDITION_FAILED) → pick → place → finish
```

### Observed Behavior
- ✅ Qwen3 interprets failure messages and updates coordinates after OBJECT_NOT_AT_POSE
- ✅ Qwen3 retries pick after POSTCONDITION_FAILED
- ✅ Baseline success rate in nominal execution: 100% (1/1 runs, seed=0)
- ✅ Recovery success rate: 100% (2/2 failure scenarios)
- ✅ Average recovery overhead: +1 LLM turn, +1 skill execution per failure

### Key Findings
1. **Replanning infrastructure works**: Qwen3 successfully receives and interprets structured failure messages
2. **Coordinate updating confirmed**: Δx=0.10m after SlipAndNudgeEnv nudge (expected ~0.10m from line 54)
3. **Postcondition recovery confirmed**: Qwen3 retries pick after false-success detection
4. **Efficient recovery**: Only +1 turn overhead for both moved-object and postcondition failures
5. **No prompt guidance needed**: Qwen3 achieves 100% success with minimal 9-line system prompt
6. **Functional validation passed**: All evaluations use seed=0; reliability under randomized disturbances not yet characterized

### Limitations
- **Single-seed evaluation**: All tests run with seed=0; statistical confidence across random seeds not established
- **Limited failure scenarios**: Only three failure types tested (GRASP_SLIP, POSTCONDITION_FAILED, OBJECT_NOT_AT_POSE)
- **No multi-failure sequences**: Recovery from consecutive different failure types not evaluated
- **No stress testing**: Behavior near budget limits (max_failures=8, max_turns=20) not measured

### Remaining Work
- None (F008 complete with documented limitations)

---

## Session 2026-11-07: F007 Spatial Consistency Verification

### Changes
- Added Pose.dist_xyz() method to world.py
- Added CARRY_XY_TOL and MIN_CARRY_Z constants to skills.py
- Enhanced _pick_post with spatial consistency checks (XY distance and Z height)
- Modified test_inconsistent_state_holding_without_contact to expect postcondition failure
- Added test_pick_postcondition_rejects_object_on_table
- Added test_pick_postcondition_accepts_minimal_carry_height
- Added test_pick_postcondition_accepts_max_carry_xy_error

### Verification
```bash
# F007 tests pass
pytest tests/test_loop.py::test_inconsistent_state_holding_without_contact \
  tests/test_loop.py::test_pick_postcondition_rejects_object_on_table \
  tests/test_loop.py::test_pick_postcondition_accepts_minimal_carry_height \
  tests/test_loop.py::test_pick_postcondition_accepts_max_carry_xy_error -v
# Result: 4/4 passed

# Full deterministic suite (no regressions)
pytest tests/ -v -k 'not requires_server and not requires_robosuite'
# Result: 44 passed, 5 skipped in 0.17s (was 41 passed before)

# F006 tests still pass
pytest tests/test_loop.py::test_pick_postcondition_catches_false_success \
  tests/test_loop.py::test_failed_pick_recovers_by_bounded_retry -v
# Result: 2/2 passed
```

### Design Decisions
- **Threshold selection**: CARRY_XY_TOL=0.05m (2.5x larger than GRASP_TOL) accommodates controller variance during lift
- **Z-height threshold**: MIN_CARRY_Z=0.05m (below typical 0.08-0.10m carry heights, catches z≈0.0 resting objects)
- **Coordinate frame**: Both backends use agent frame z=0 as resting height (MockTabletopEnv and RobosuiteEnv)
- **Reused existing utilities**: Pose.dist_xy pattern, similar to dist_xyz addition
- **No new failure codes**: Uses existing POSTCONDITION_FAILED

### Implementation Details
Enhanced _pick_post now performs three checks:
1. Gripper holding field matches expected object_id (existing check)
2. Object XY position within CARRY_XY_TOL of gripper (new spatial check)
3. Object Z height >= MIN_CARRY_Z (new elevation check)

Test coverage includes:
- XY inconsistency detection (object 0.5m away from gripper)
- Z inconsistency detection (object at z=0.0 while held)
- Boundary case: minimal carry height (z=0.051m, just above threshold)
- Boundary case: maximal XY error (0.049m, within tolerance)

### Observed Behavior Changes
test_inconsistent_state_holding_without_contact now detects spatial inconsistency:
- **Before F007**: Postcondition passes, error codes = ["GOAL_NOT_MET"]
- **After F007**: Postcondition fails, error codes = ["POSTCONDITION_FAILED", "GOAL_NOT_MET"]
- **Earlier detection**: Spatial violation caught at postcondition instead of goal check

### Remaining Work
- None (F007 complete)

### Robosuite Compatibility

**Verified by source analysis:**
- MIN_CARRY_Z (0.05m): Compatible with LIFTED_Z=0.08m requirement ([robosuite_worker.py:27,209](src/robot_agent/robosuite_worker.py#L27))
- Coordinate frame: Both backends use agent frame z=0 as resting ([robosuite_worker.py:9-11,73-74](src/robot_agent/robosuite_worker.py#L9-L11))
- Expert lifts to ~0.10m, providing 60% margin above MIN_CARRY_Z

**Empirically unverified:**
- CARRY_XY_TOL (0.05m): No live Robosuite data available
- Physical analysis suggests 0-0.03m typical offset (within threshold)
- Risk: LOW (2.5x GRASP_TOL margin)
- Mitigation: B003 backlog item for empirical validation

**Design decision:**
- Prioritize detecting false grasps (holding=True but incompatible pose) over Robosuite deployment risk
- Thresholds can be adjusted via one-line constant change if empirical data shows issues
- Test infrastructure exists in test_direct_pick_then_place_meets_goal to measure XY distance

---

## Session 2026-11-07: F006 Verification Gap Tests

### Changes
- Added test_pick_postcondition_catches_false_success to test_loop.py
- Added test_inconsistent_state_holding_without_contact to test_loop.py (characterization test)
- Both tests limited to test files only, no production code changes

### Verification
```bash
# New tests pass
pytest tests/test_loop.py::test_pick_postcondition_catches_false_success -v
pytest tests/test_loop.py::test_inconsistent_state_holding_without_contact -v
# Result: 2/2 passed

# Full deterministic suite
pytest tests/ -v -k 'not requires_server and not requires_robosuite'
# Result: 41 passed, 5 skipped in 0.16s (was 39 passed before)

# F006 referenced test still passes
pytest tests/test_loop.py::test_failed_pick_recovers_by_bounded_retry -v
# Result: PASSED
```

### Design Decisions
- Test 1 verifies postcondition catches false-positive grasp reports (env reports ok=True, gripper.holding=None)
- Test 2 characterizes spatial consistency limitation: verifier accepts gripper.holding="cube_red" even when object pose is 0.5m away
- Used test subclasses (FalseSuccessEnv, InconsistentStateEnv) to avoid modifying production code
- Both tests follow existing patterns (SlipAndNudgeEnv, test_silent_failure_cannot_produce_false_success)

### Observed Limitations
- **Postcondition validation works correctly**: Test 1 confirms _pick_post catches env false-positive reports
- **Spatial consistency not verified**: Test 2 reveals postcondition only checks gripper.holding field, NOT spatial relationship between gripper and object poses
- **Goal check is safety net**: When postcondition accepts inconsistent spatial state, goal verification still prevents false task completion
- **F006 acceptance criterion #3 now satisfied**: "Fault injection tests demonstrate postcondition catches execution failures"

### Remaining Work
- F006 not marked complete pending review of test evidence
- Spatial consistency limitation documented but not addressed (out of scope for F006)

### Test Evidence
Test 1 demonstrates postcondition correctly rejects false success:
- Env reports SkillOutcome(ok=True)
- Env does NOT set self.holding
- Postcondition detects after.gripper.holding != "cube_red"
- Returns POSTCONDITION_FAILED
- Error propagates to agent, task completion blocked

Test 2 documents spatial consistency gap:
- Env sets self.holding="cube_red" (postcondition field check passes)
- Object pose placed 0.5m from gripper (physically impossible)
- Postcondition accepts this (only checks holding field)
- Goal check fails (object on table, not on plate)
- Task correctly fails despite postcondition passing

---

## Session 2026-11-07: Harness Engineering Setup

### Changes
- Added feature_list.json with baseline feature inventory
- Created claude-progress.md for session continuity
- Added init.sh for automated startup verification
- Documented test commands and baseline verification results
- Added README.md with project documentation and onboarding guide

### Verification
```bash
# Baseline test status
.venv/bin/python -m pytest tests/ -v
# Result: 39 passed, 5 skipped in 0.16s
```

### Design Decisions
- Adopted Learn Harness Engineering framework (instructions, project state, task scope, verification, session continuity)
- Chose to track features via feature_list.json using existing test suite as acceptance criteria
- Decided NOT to create new tests; use existing 44 tests as baseline
- Kept CLAUDE.md focused on rules; moved feature tracking to feature_list.json
- Tracked F006 (Verified pick execution) as "planned" rather than "complete" - implementation exists but needs explicit acceptance test

### Remaining Work
- None (harness setup complete)

### Known Limitations
- 5 tests skipped due to external dependencies (1 Ollama server, 4 robosuite)
- Trace data (83 episodes) not version controlled

---

## Session 2026-10-08 23:29: Robosuite Integration

### Changes
- Added RobosuiteEnv backend via subprocess bridge (commit 45cd36b)
- Implemented Python 3.10 worker isolation (robosuite_worker.py)
- Added region-based goal checking for ConstrainedPickPlace scene
- Coordinate frame alignment (z=0 at rest matches mock convention)

### Verification
```bash
pytest tests/test_robosuite_env.py -v -k 'not requires_robosuite'
# Result: 7/11 pass, 4 skip
```

### Design Decisions
- Subprocess isolation chosen over conda env to maintain Python 3.11+ for main agent
- JSON-lines protocol for worker communication (stdin/stdout)
- OSC controller at 10Hz (robosuite default)

### Remaining Work
- Full robosuite testing requires installation
- Document setup process

---

## Session 2026-10-08 23:29: LLM Backend

### Changes
- Added OllamaLLMClient with OpenAI-compatible HTTP interface (commit 8a6d228)
- CLI options for model selection, base URL, thinking mode, temperature
- Repeated run support (--repeat N with seed offset)
- Collected 75 LLM episode traces (qwen, qwen2 directories)

### Verification
```bash
pytest tests/test_ollama_client.py -v -k 'not requires_server'
# Result: 6/7 pass, 1 skip
```

### Design Decisions
- Chose Ollama for local LLM hosting (no API keys, privacy-preserving)
- Disabled Qwen3 thinking by default (slower, not always beneficial)
- Temperature default 0.0 for reproducibility

### Remaining Work
- Document Ollama setup for future contributors
- Full integration testing requires live server

---

## Session 2026-10-08 21:38: Initial Implementation

### Changes
- Core architecture: RobotEnv protocol, typed skills, agent loop (commit 719d248)
- MockTabletopEnv with deterministic kinematics and fault injection
- PickPlacePolicyLLM (rule-based) and ScriptedLLM (fixed sequences)
- Goal verification independent of skill postconditions
- JSONL trace logging

### Verification
```bash
pytest tests/ -v
# Result: 26/26 pass (mock-only subset)
```

### Design Decisions
- Protocol-based backends (RobotEnv) for mock/simulator/real-robot extensibility
- Bounded retry only for transient failures (GRASP_SLIP)
- Separate goal checking from skill execution (controller success ≠ task success)
- Deterministic mock for reproducible testing

### Known Limitations
- Mock is 2D only (no z-axis dynamics)
- Retry logic assumes state freshness validation in skill preconditions
