# Registered-simulation validation plan (proposal; not started; needs its own frozen protocol)

Candidates: seeds 18, 16, 15, 7 (the four scenes that completed the frozen scratch evaluation). Seeds 6, 9, 12 are not candidates.

Frozen items (hashes in traces/f043_frozen_v1/registration.json): f043_auto_worker.py and its import chain, default settings, Phase 1
grasp records, simulator revisions, Python dependencies. Each scene's plan is the one recorded in traces/f043_frozen_v1/seed_N.json.

Order and gating (one registered attempt per scene, no retry, no replanning):
 1. Seed 18 (anchor: the only scene with registered ground truth, F042 E1e/E2). Proceed only if it completes.
 2. Seed 16 (steadiest long cup: no slip event, 2.24 cm carried-cup clearance in scratch).
 3. Seed 15, then seed 7 (cups that creep in the pinch; 2.10 and 2.03 cm).
 Stop the sequence at the first stop or mismatch and report.

Preflight inside each run (no env.step unless all pass):
 - evidence manifest: source, input, simulator and dependency hashes equal the frozen registration; git tree unchanged;
 - live reset equals the scene of the frozen scratch run (arm joints, cup extents, opening geometry);
 - the frozen plan is re-derived from the live scene and equals the recorded plan (grasp, path, margins) to 1e-9;
 - a closed-loop scratch run of the same executor reproduces the frozen scratch result step for step;
 - the fault-injection tests of F042 E1e/E2 (soft stop -> monitored latched hold; hard stop -> no further command) and the
   Phase 6 guard tests pass on the frozen executor.

Execution: extraction only (no placement), scratch horizon 1,050 steps carried over as an executor limit and stated as such;
all F042 monitors unchanged; latched-hold stop handling; full per-step telemetry.

Acceptance per scene: all six checkpoints pass with no stop. Reported alongside: steps vs the scratch prediction, carried-cup
and arm clearance, cup motion in the hand (first slip event, maximum), tracking and orientation error, joint margin and step.

Mismatch criteria to report (not to tune on): phase step counts differing by more than 1 per phase, carried-cup clearance lower
than scratch by more than 1 mm, cup rotation in the hand more than 0.02 rad above scratch.

Not covered: placement and native task success (needs the E2 placement appended and its own check of the extra horizon).
