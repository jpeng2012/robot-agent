# Robot Agent V2 — official baseline record

This file is the canonical statement of which V2 closed-loop configuration and which learned policy are the
official baselines. Findings documents, protocols and manifests of earlier features are historical records and keep
the baselines that were in force when they were written.

| Component | Official baseline | Since | Historical |
|---|---|---|---|
| Controller | F063, condition `contained` (commit `1f97ff8`) | 2026-11-25 | F057 |
| Learned policy | F067 B2: expert-only fine-tune, seed 2000, step 2,500 (`86082778…`) | 2026-11-27 | F038 `joint_s1000` step 32,000 (`9f8da81d…`) |
| Evaluator | `v2-sym` (F065) for new results | 2026-11-25 | `v1` |

## Current official baseline: F063 (since 2026-11-25)

- **Configuration:** F057's episode (`v2_f057_worker.run`) with the observer `v2_f063_observer.Contained`; frozen
  policy `f038_joint_s1000` step 032000. In run scripts this is the condition `contained`.
- **Code and evidence:** commit `1f97ff8`; `docs/robot_agent_v2_f063_findings.md`; `docs/v2_f063/manifest.json`;
  protocol sha256 `61c8be5b69aab9518ae77e53cc68bcd72beb28d7495cdd2599928a569c99d384`.
- **Adopted by:** the reviewer, on 2026-11-25, after F063 passed all five frozen gates (A identity, B tracking,
  C safety, D completion non-inferiority, E regressions).
- **Rationale:** on 354 valid fresh tasks F063 returned no wrong identity where F057 returned a wrong first
  identity on two tasks at nominal noise; no correct first look or reacquisition was lost; no safety measure
  worsened; completion was not inferior (scripted 260 against 260 and 204 against 204; learned policy 244 against
  232 at clean and 193 against 193 at nominal).

### Limitations recorded at adoption

1. **The clean completion difference is not a causal improvement.** The learned-policy run showed +3.4 points
   [1.4, 5.7] at clean. The rules did not cause it: 13 of the 14 gained tasks have identical scripted pairs and
   the first-look rule never fired at clean. It is unexplained (the F063 episode always ran second on a task; the
   run was not repeated) and must not be claimed as a gain of F063.
2. **The reacquisition rule was not exercised on fresh data.** F057 made no wrong reacquisition on the fresh
   seeds. The rule prevented both wrong reacquisitions on the development tasks and passes its tests; its fresh
   evidence is empty.

### Not part of the baseline

F058's and F059's bounded replan and F061's size correction remain unadopted.

## Current learned-policy baseline: F067 B2 (since 2026-11-27)

- **Checkpoint:** `traces/v2/train/f067_expert_s2000/checkpoints/002500/pretrained_model`, model sha256
  `86082778054532b96c71472844899c6dccebc86c64fe8ad4f774ec76004dfca3`. The sha256 of every file of the directory
  is in `docs/v2_baseline_policy.json`; `python v2_baseline_policy.py verify` checks them.
- **What it is:** F038 fine-tuned for 2,500 of 5,000 steps on F066's expert-state data (F066 arm B: 29,517
  replay frames and 9,770 expert frames from tall objects), training seed 2000. Architecture, action
  representation, skills and goal encoding are F038's.
- **How the controller uses it:** the F063 stack asks for its policy by the name `joint_s1000`
  (`v2_f038_study.CKPT`). That registry is historical and is not edited; a run that uses the adopted policy
  registers this path under that name in its own process, as `v2_f066_worker.e2e` and
  `v2_baseline_policy.py smoke` do.
- **Code and evidence:** commit `1b9d346`; `docs/robot_agent_v2_f067_findings.md`; `docs/v2_f067/manifest.json`;
  protocol sha256 `349774eacd483ae13bc9c7e83f456d70f35d3346ec7ad52fa835f325c871d633`.
- **Adopted by:** the reviewer, on 2026-11-27, after F067: gates A to E passed for every seed of both
  fine-tuning methods. The two methods were comparable (class B), and the frozen rule then prefers the simpler
  expert-only method. B2 was chosen among its three seeds on development scenes only (B2 and B3 tie at 91 of
  92, ties to the lowest seed).
- **Rationale:**
  - On F066's 383 held-out single-object scenes B2 completes 94.4%, against 73.1% for F038. Expert-only seeds
    range from 93.5% to 95.7%.
  - On never-collected geometries B2 completes 91.7%, against 63.2%.
  - Monitor stops fall from 12.7% of episodes to 2.3%, and the six retention sets are equal to F038's.
  - End-to-end through the unchanged F063 controller, B2 completes 102 of 122 tasks at clean (F038 97) and 87 at
    nominal (F038 83), with no wrong-object move.
- **Verified at adoption:**
  - every file hash matches;
  - one end-to-end task (`distinct_swap_600001`) was loaded and run from the canonical path, twice:
    - through `v2_f066_worker.e2e`: completed at both noise levels in 668 and 676 steps;
    - through `python v2_baseline_policy.py smoke 1`, which verifies all 10 files first: completed in 673 and
      673 steps;
    - both from the same reset hash as F067's recorded episode, which took 679 and 673 steps. Episodes are not
      bit-reproducible.

### Limitations recorded at adoption

1. **New stop kinds.**
   - Robot–kitchen contact during placement and joint-margin stops occur in 7 of B2's 766 held-out episodes,
     against none for F038.
   - They recur in every fine-tuned run of both methods, in the same few scenes. Every one was a monitor stop.
   - They stay under F067's frozen limit of 2.0%. They are a known safety limitation, not a passed check; F068
     examines them.
2. **End-to-end gain for B2 alone is not established.**
   - Paired against F038 on 61 tasks: +4.1 points at clean (interval −2.5 to 10.7) and +3.3 at nominal (−4.1 to
     10.7).
   - All six fine-tuned runs improve on F038 at both levels.
   - B2 has the smallest nominal gain of the six.
3. **Generalization is measured narrowly.** Held-out objects are jars and bottles like the training objects; the
   primary evaluation is F046's single-object harness with exact object poses in the goal vector.
4. **Storage is not durable.**
   - The checkpoint exists on this machine only, under the gitignored `traces/` directory. It is not
     committed, not uploaded and not copied elsewhere.
   - Losing that disk loses the adopted policy. It could be retrained from F066's data with seed 2000, but GPU
     non-determinism means the weights would not be bit-identical.

### Not part of the baseline

The other five F066 and F067 fine-tuned checkpoints (B1, B3, C1, C2, C3) are kept unchanged as evidence and are
not adopted.

## Evaluator versions

The baseline above is a controller configuration. Results are also tied to the placement evaluator that scored
them.

| Evaluator | Rule for yaw | Used by |
|---|---|---|
| `v1` (original) | every object within 15° of one goal yaw | every result of F035 to F064, including F063's adoption record |
| `v2-sym` (F065) | cubes judged modulo 90°; every other object as in `v1` | results that say so explicitly; none before F065 |

`v2-sym` is defined in `v2_f065_evaluator.py` and documented in `docs/robot_agent_v2_f065_findings.md`. It changes
no controller behaviour and does not replace `v1`: historical numbers stay `v1` numbers, and a `v2-sym` number
must not be compared with them. F063 remains the baseline under either evaluator.

## History

| Period | Baseline | Record |
|---|---|---|
| F057 to F063 (until 2026-11-25) | F057: `v2_f057_observer.Corrected` (condition `fixed`) | `docs/robot_agent_v2_f057_findings.md` |
| from 2026-11-25 | F063: `v2_f063_observer.Contained` (condition `contained`) | `docs/robot_agent_v2_f063_findings.md` |

F057 remains the historical accepted baseline for every feature from F058 to F063; their reports compare against
it and are unchanged.

| Period | Learned policy | Record |
|---|---|---|
| F038 to F067 (until 2026-11-27) | F038 `joint_s1000` step 32,000 | `docs/robot_agent_v2_f038_findings.md` |
| from 2026-11-27 | F067 B2 (`f067_expert_s2000` step 2,500) | `docs/robot_agent_v2_f067_findings.md` |

F038 remains the frozen historical policy: every result of F038 to F067 was produced with it (or compares
against it), and it is the comparison policy for later work.
