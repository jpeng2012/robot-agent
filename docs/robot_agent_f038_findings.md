# F038: Temporal-spatial memory ("undo the tidy-up") in Robosuite and RoboCasa

Status: **complete**.
- **Phase 1:** scripted Robosuite feasibility (6 episodes, no model).
- **Phase 2:** Swift A/B/C in Robosuite (6 registered episodes).
- **Phase 3:** RoboCasa integration (scripted gates), a separately versioned 1 mm observation projection, and Swift
  A/B/C in RoboCasa (6 registered episodes).

No production code changed in any phase. All runs used seed 0 and one fixed layout.

## Task (all phases)
- **Instruction**, identical in every history and condition: "Put the red cube back where it was when the task began.
  Put the blue cube where the red cube was just before the robot first picked the red cube up."
- **Layout** (counter or table frame, m):
  - target T (0.07, 0.20) and parking P (−0.08, 0.20);
  - blue starts at B0 (0.00, 0.08);
  - **H1:** red starts at A1 (0.12, −0.07). **H2:** red starts at A2 (−0.12, −0.07).
- **Scripted history**, the same six actions in both histories:
  1. pick blue;
  2. place blue in parking;
  3. pick red;
  4. place red in target;
  5. pick blue;
  6. place blue at F (−0.10, 0.06).

  Then the robot observes. A test-only disturbance moves red to S (0.00, −0.07) at the start of the first pick of blue.
- **Answers:** red → A_h, blue → S. Both answers require history.
- **Isolation:**
  - the task's goal is empty, so `finish` is never rejected and there is no goal feedback;
  - the plan checker uses object kinds only, with the backend's reach and 0.11 m clearance: it establishes feasibility
    only;
  - completion is a separate privileged check: each cube within 0.03 m of its answer, on the final simulator state;
  - planning inputs contain only the instruction, the action contracts, the condition's history block and the current
    observation.
- **Conditions:**
  - **A current-only:** no history.
  - **B raw history:** the 8 agent-visible states (initial observation, 6 action results, current observation), as
    verbatim JSON.
  - **C timeline:** per-cube pose and held-state transitions (5 mm change threshold) built from those same states.

  Prompts are identical outside the history block. The planning instruction says to plan from the CURRENT state, with
  history as reference only. Each episode allows at most 2 checker-guided revisions and no execution-triggered
  replans.

## Phase 1: Robosuite scripted feasibility (`f038_phase1.py`)
- **Episodes:** 6, {H1, H2} × {timeline, first/last, current-only} scripted policies, with one shared retrieval rule.
- **Acceptance:** all 10 criteria true after one correction.
  - Criterion 10 first failed because of a bug in my acceptance check. It compared the 8 decision-time states with every
    state of the episode.
  - It was recomputed offline from the unchanged `results.json` into `acceptance_reevaluated.json`, with no rerun.
  - The run manifest records the script hash from before the fix.
- **Equivalence:** H1/H2 continuation states were **exactly** equal (worst difference 0.0).
- **Policies:**
  - the timeline recovered both facts and met the outcome in both histories (red 2.1/4.7 mm, blue 1.6/1.8 mm);
  - first/last recovered only red's start (it has no held record);
  - current-only recovered neither.
- **Clearance:** red–blue distance ≥ 0.1196 m. The disturbance fired exactly once.

## Phase 2: Robosuite Swift A/B/C (`f038_phase2.py`)
- **Frozen inputs:** six inputs built offline from the Phase 1 states (sha256 `299a92ec…`). 27 freeze checks passed.
  Each run re-executed the history and had to reproduce the frozen message hash before its model call.
- **Revision feedback:** the production feedback's last sentence ("starting from the original world state") was
  replaced on the evaluation side by a CURRENT-state sentence. This was registered before inference.

| Condition | H1 | H2 | Notes |
|---|---|---|---|
| A current-only | not met | not met | identical inputs; both cubes sent to the target region, rejected by the checker (`DESTINATION_OCCUPIED`); the plan was unchanged through 2 revisions; no continuation executed; 3 calls each |
| B raw history | **met** | **met** | first replies: prose + plan (strict parse failed); destinations correct (diagnostic); 1 format revision each |
| C timeline | **met** | **met** | H1: valid first plan, 1 call; H2: prose + plan, 1 format revision |

- **Calls:** 13 in total, 3/3/2/2/1/2.
- **Prompt / completion tokens:**
  - A: 5,841 / 291 each;
  - B: 13,803 / 1,310 and 13,532 / 1,039;
  - C: 2,394 / 108 and 5,816 / 1,045.
- **Latency:** 34.4 / 34.8 / 89.5 / 75.0 / 12.5 / 65.5 s.
- **Physical:** 52 actions, all successful, 0 rejections.
- **Retrieval errors:** none. There were no identity, wrong-time or coordinate-grounding errors in B or C.

## Phase 3: RoboCasa integration
### Install (outside the repo)
- **Env:** a separate conda env `robocasa`, per the official RoboCasa 1.0.1 instructions:
  - Python 3.11.18;
  - robosuite 1.5.2, master commit `5ce6643f3092…`;
  - RoboCasa 1.0.1, commit `3443cdf3dd20…`;
  - MuJoCo 3.3.1, numpy 2.2.5.
- **Locations:** sources in `~/workspace/robot_policy/robocasa_src`. The `robot_policy` env is untouched (MuJoCo 3.3.5).
- **Assets:** only the textures, lightwheel fixtures and lightwheel objects (1.86 GB download); no datasets. One
  transient DNS failure was resolved by a single retry.

### Gate 1: scripted controller (`f038_robocasa_worker.py`, evaluation-only)
- **Scene:** kitchen layout 1 / style 1.
  - **Robot:** PandaOmron, with the base moved to x = 2.40 m in front of the clear stretch of counter. The default
    spawn was in front of the sink.
  - **Control:** the robosuite arm controller (delta position and orientation in the base frame, 20 Hz), with the base
    held in arm-only mode.
  - **Frame:** a counter-relative frame (origin (2.40, −0.45), counter top z = 0.92), so the F038 coordinates are reused.
- **Skills:** top-down pick and place.
  - **Monitoring every step:** robot contact with the kitchen, contact with or displacement (> 5 mm) of the uninvolved
    cube, held cube touching the other cube, and base drift (> 2 mm).
  - **Verification:** after settling — within 0.02 m, resting, upright within 15°, not held.
- **Failed trials, all kept on disk:**
  - **v0:** sugar cube SugarCube001 slipped in transit. The run crashed on an abort-path bug in my worker before writing
    results.
  - **v1:** slowing the carry (0.015 → 0.008 m per step) did not help; the asset itself was at fault.
    - SugarCube001's collision body is about 1.2 cm, against a 2.8 cm visual size: the fingers closed to 0.006
      instead of about 0.014.
    - A descent at y = 0.36 put the gripper body against the kitchen wall (`wall_room_g0`); the monitor aborted it.
  - **Fixes:**
    - assets replaced by SugarCube002 (2.8 cm) and IceCube004 (3.4 cm), whose finger closure matches their size;
    - IceCube001, initially chosen, turned out to be 5 cm;
    - the scene declares reach y ≤ 0.30 (the two_cube scene allows 0.36); all F038 positions are at y ≤ 0.20.
- **Final (v2, repeat, and v3 after renaming the ids):**
  - 17 of 17 moves physically successful in each run;
  - worst placement error 0.8 mm, resting height within 0.02 mm, tilt < 0.1°;
  - uninvolved cube moved at most 0.06 mm; base drift at most 21 µm;
  - the repeat run was identical (difference 0.0).
- **Ids:** `cube_red` = SugarCube002 and `cube_blue` = IceCube004, so the instruction is unchanged. The colours are only
  labels; there is no perception.
- **Data caveat:** the Gate 1 output's `finger_qpos` field was recorded after the place, when the fingers are open.
  Grasp widths come from the separate diagnostic runs.

### Gate 2: adapter (`f038_phase3.py`)
- **Client:** the unchanged production `RobosuiteEnv` client, launching the RoboCasa worker through the same JSON-lines
  protocol.
- **Checks:** all 9 passed.
  - **State:** declared reach and clearance in `info`; reset poses equal the commanded layout within 1 mm; correct asset
    mapping.
  - **Refusals:** all production failure codes (`NOT_HOLDING`, `UNKNOWN_OBJECT`, `OUT_OF_WORKSPACE` on pick and place,
    `ALREADY_HOLDING`, `DESTINATION_OCCUPIED`), and a refused place changes nothing.
  - **Checks:** successful results pass the production `verify`; the plan checker uses the backend's reach; the
    test-only disturbance hook works.

### Gate 3: paired histories (original run, kept unchanged)
- **Setup:** Phase 1's history client, representations, outcome and acceptance code were reused unchanged; only the
  environment class was replaced.
- **What passed:**
  - all 48 physical actions succeeded;
  - history places landed within 0.8 mm;
  - the disturbance fired once per episode;
  - the timeline met the outcome in both histories (red 0.5–0.6 mm, blue 0.2–0.3 mm);
  - first/last and current-only failed as designed;
  - the three policy runs within each history were identical.
- **What failed: 2 of 10 criteria.** The tolerance was declared before the run (1e-6), and both failures are recorded.
  - **Criterion 3:** H1/H2 continuation states differ by up to **0.17 mm**.
  - **Criterion 9:** the current-only inputs are not byte-identical, for the same reason.
- **Cause, diagnosed offline:**
  - The difference starts during reset: about 1e-7 m in the gripper and 1.3e-6 m in red's resting height.
  - The only reset difference is where red sits, and the shared contact solver couples it to the robot.
  - It grows to about 0.1 mm at the first place. A likely amplifier is the controller's tolerance-terminated servo.
- **Artifacts:** `results.json` `5de35fad…`, `manifest.json` `3fde04ac…`.

### Projection proj1 (`f038_phase3_projection.py`, offline, separately versioned)
- **Rule:** fixed before evaluation and independent of history, goal and answer. Every agent-visible pose coordinate is
  rounded to 3 decimals (1 mm), with −0.0 written as 0.0.
- **Scope:** applied to all 8 states before A/B/C and the timeline are built. The checker, and therefore the revision
  feedback, runs on the projected state. Execution, grounding and `verify` stay full precision.
- **Results:** 28 of 28 offline checks.
  - **Physical equivalence:** within 1 mm (0.17 mm).
  - **Projected states:** exactly equal, so A/H1 and A/H2 are byte-identical.
  - **Task information:** both facts recovered from B and C (error 0.0); timeline transitions preserved.
  - **Feasibility:** identical for 9 fixed plans on raw and projected states in both histories.
  - **Feedback:** identical across histories.
  - **Leak scans:** clean, with positive controls.
- **Margin:** the closest H1/H2 value pair sits 0.12 mm from a rounding boundary.
- **Artifacts:** `results.json` `8386131f…`, `manifest.json` `b3b14d83…`.

### RoboCasa Swift A/B/C (`f038_phase3_swift.py`)
- **Freeze:** inputs sha256 `35686646…`, built from the projected Gate 3 states; 22 checks.
  - One false failure came from my leak-probe fixture: two proposed destinations shared a dictionary key, so one was
    dropped. It was fixed before freezing; no input changed.
- **Preflight:** one scripted run per history; 9 checks.
  - physical states within 1 mm;
  - projected current observations byte-identical;
  - rebuilt inputs equal the frozen ones;
  - the correct continuation is feasible (projected and raw) and was executed with the outcome met;
  - execution checks unchanged.
- **Per candidate plan:**
  - **Projected check:** the only feedback source.
  - **Full-precision check:** authoritative.
  - **Execution:** only if both accept.
  - **Disagreement:** a projected accept with a full-precision reject ends the episode with no feedback. It never
    occurred.

| Condition | H1 | H2 | First reply | Revisions | Calls | Tokens (prompt / completion) | Latency |
|---|---|---|---|---|---|---|---|
| A current-only | not met | not met | strict JSON; both cubes to the target region (`DESTINATION_OCCUPIED`), unchanged through 2 revisions | 2 / 2 | 3 / 3 | 5,265 / 291 each | 34.1 / 34.0 s |
| B raw history | **met** | **met** | prose + fenced plan: strict parse failed; destinations exactly correct (diagnostic) | 1 / 1 | 2 / 2 | 11,125 / 930; 11,134 / 931 | 67.4 / 67.0 s |
| C timeline | **met** | **met** | prose + fenced plan: strict parse failed; destinations exactly correct (diagnostic) | 1 / 1 | 2 / 2 | 4,607 / 812; 4,751 / 952 | 53.0 / 59.5 s |

- **Completion:** current-only **0/2**, raw history **2/2**, timeline **2/2**.
- **First replies:** all four history-enabled replies had correct red and blue destinations and failed strict parsing.
  Each was fixed by one format revision with the plan unchanged.
- **Physical:** 52 actions (36 history, 16 continuation), all successful and verified; **0 physical rejections**; no
  validation errors.
- **Retrieval errors:** none. No identity, wrong-time or coordinate-grounding errors.
- **Model and run checks:** **exactly 14 model calls** across the six episodes.
  - `swift15-27b:iq3xxs-ctx16k`, digest `a0f244d4…`, unchanged;
  - every start at 16,384 context; peak 6,132 tokens;
  - thinking off; no length finishes; no tool calls;
  - the server journal matched all 14 calls; no foreign requests, truncations or isolation violations;
  - no leaks; sources unchanged.

## Interpretation
1. **History was necessary in both simulators.** The current-only inputs were identical (byte-identical in RoboCasa
   after the projection), and Swift failed both histories, repeating one infeasible plan.
2. **Retrieval:** with either raw observations or the timeline, Swift retrieved both temporal facts correctly in every
   history-enabled episode (8 of 8 across Phases 2 and 3). That includes the intermediate-time fact, red's pose just
   before its first pick.
3. **The timeline reduced prompt tokens** (about 1.9–2.4K versus 5.1–6.3K on the first call), and latency in all four
   paired cells. **It did not improve observed retrieval correctness**, which was already perfect for raw history.
4. **Output format was the main failure mode:** 7 of 8 history-enabled first replies were prose followed by a correct
   plan. That is a format failure, not a retrieval failure, and it was fixed by one revision each time.

## Limitations
- **Sample size:** one deterministic layout and one trial per condition and history (n = 1 per cell). The figures are
  counts, not rates.
- **Memory benefit:** structured memory reduced prompt tokens but did not improve observed retrieval correctness. The
  efficiency difference is confounded with prompt length and reply length.
- **RoboCasa skill support:** scripted top-down manipulation of two selected cube assets on one cleared counter stretch,
  with the base fixed, is **not general RoboCasa skill support**. It required:
  - excluding a defective asset;
  - shrinking the reach to avoid the wall;
  - moving the robot off its default spawn.
- **Perception:** object poses are simulator ground truth, not learned visual perception. "Red" and "blue" in RoboCasa
  are labels on a sugar cube and an ice cube.
- **Equivalence in RoboCasa:** exact only after the 1 mm projection (raw physical difference 0.17 mm, with a 0.12 mm
  rounding margin). A different scene or run could put a value pair across a rounding boundary.
- **Scope:** full visibility; a short continuation (two moves); the strict parser rejects prose around a plan. The
  planning request inherited from F028 still begins "Before any action is executed…".
- **Raw history** is the agent-visible observations, not a full LLM conversation history. No advantage over conversation
  history is claimed.

## Reproducibility
- **Scripts:**
  - `f038_phase1.py` `4ca3b00c…`;
  - `f038_phase2.py` `be00c1df…`;
  - `f038_robocasa_worker.py` `e6121cae…` (runs in the `robocasa` env);
  - `f038_phase3.py` `c224d76e…`;
  - `f038_phase3_projection.py` `b40503fe…`;
  - `f038_phase3_swift.py` `5bae2d93…`.
- **Artifacts in `docs/f038/`**, byte-identical copies:
  - `phase1/`: manifest, results, re-evaluated acceptance;
  - `phase2/`: frozen inputs and their hash, results, calls, pre-run journal;
  - `phase3/gate1/`: v1, v2, v2-repeat and v3;
  - `phase3/gate2/`;
  - `phase3/gate3_v1/`: the original failed run;
  - `phase3/proj1/`;
  - `phase3/swift/`: frozen inputs and their hash, preflight, results, calls, pre-run journal.
- **Raw traces:** `traces/f038_*` (110 files) are gitignored and pinned by sha256 in `docs/f038/trace_manifest.json`,
  which also verifies the copies.
