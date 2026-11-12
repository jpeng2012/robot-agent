# F045 — Joint grasp-and-manipulation planning (complete)

Status: closed. Development on seeds 0–39, then a frozen paired evaluation against frozen F044 on the untouched seeds 60–79.
Scratch simulation only; no production change; no threshold, monitor, physics, robot or task change.

**Headline (held-out seeds 60–79, one attempt per algorithm per scene):** F045 completes extraction on 6/20 scenes, frozen
F044 on 4/20; every completion is within 750 steps. F045 recovers 60, 75, 76 and regresses on 61. n = 20; the +2 net gain is
not statistically established.

**Evidence kinds — what F045 has and has not**

| Kind | In F045 |
|---|---|
| Geometric feasibility | accessibility, grasp, approach, extraction plan (posture-model kinematics, unchanged swept-path checker) |
| Scratch dynamic simulation | grasp holding, extraction (re-implemented controller and gripper on a scratch copy) — all success counts in this document |
| Registered simulation (`env.step`) | none |
| Native RoboCasa task success | none claimed: no placement was attempted, the native predicate was not evaluated |

**Five things to keep in mind when reading the numbers**

1. *Two slip modes.* Slip at lift-off is driven by the skew between the pad faces and the handle's side faces; F045's
   handle-aligned grasps and skew ranking remove it (held-out lift-off slips: F044 2, F045 0). A second mode, progressive
   in-hand rotation while the cup is carried pitched (withdraw, lift, levelling), is NOT addressed: it caused 3 of F045's 5
   held-out stops with zero-skew grasps (61, 64, 71), one more at 2.6° skew (70), and the seed 61 regression.
2. *The 0.10 rad planning joint-margin fallback was never executed on held-out scenes.* It produced two development
   successes (20, 24); on seeds 60–79 every executed plan was at the 0.20 rad level, so its robustness is untested there.
3. *Reduced tracking margin.* Seed 68 (F045, completed) peaked at 26.3 mm path-tracking error against the 30 mm free-phase
   limit, and at 0.128 rad in-hand rotation against the 0.15 rad limit.
4. *Computational overhead.* F045 used 4,967 s of summed worker time on the 20 held-out scenes against 3,853 s for F044
   (+29%); planning takes up to about 340–400 s per scene.
5. *The search-based extraction planner did not help* and is disabled by default; all completions use the F043 path family.

The sections below are chronological: development report, then the paired evaluation, then closeout.

## Development result (seeds 0–39, one attempt per scene, identical scenes for both algorithms)

| Stage | Frozen F044 | F045 (frozen `final`) |
|---|---|---|
| Accessible at reset | 28 | 28 |
| Grasp with continuous collision-free approach | 22 | 22 |
| Extraction plan feasible (passes whole-path preflight) | 14 | 14 |
| Dynamic grasp established | 14 | 14 |
| Dynamic extraction complete, 1,050 steps | 10 | 13 |
| Dynamic extraction complete, 750 steps | 10 | 13 |
| Monitor stops | 4 (slip) | 1 (slip) |

- Unconditional success 13/40 against 10/40. Every F044 success is retained (0, 7, 9, 15, 16, 18, 21, 31, 35, 37); added: 20, 24,
  29, which were slip stops in F044.
- The count of scenes with a plan is unchanged (14); what changed is which grasp and plan is chosen, and that it holds.
- These 40 scenes were used for tuning (9 full iterations): this is a development result, not a generalisation estimate.

## Main finding: what makes a pinch grasp hold

A close-and-lift probe (scratch dynamic, about 40 grasps on 5 scenes) measured how far the cup rotates in the hand after lift-off:

| Skew between pad faces and the handle's side faces | In-hand rotation after lift-off |
|---|---|
| 0° (top-down, or tilted along the handle's own axis, tilts 10–45°) | 0.001–0.004 rad |
| about 1–1.5° | 0.001–0.03 rad |
| 3.3–3.7° | 0.03–0.08 rad |
| 4.8–4.9° | 0.05–0.15 rad |
| 6.7–9.5° | beyond the 0.15 rad slip limit, rising to 0.22–0.26 rad |

Tilt angle, pinch depth, pinch torque and cup mass did not separate holds from slips; the skew did. F044's tilt directions
were on a fixed 30° world grid, so nearly all its tilted grasps were skewed. One cup model with a narrow handle tolerates
skew (seeds 0, 21, 31), which is why some F044 tilted grasps held.

## Algorithm (`f045_worker.py`, imports frozen F044 unchanged; no threshold or monitor changed)

1. **Grasp frames:** F044's frames plus tilts along the handle's own axis (both ways, 10–60°), where the pads stay parallel to
   the handle faces. F044's grasp checks and approach routes are reused as they are.
2. **Stability tiers:** skew ≤ 1.5° first; ≤ 3.5° second; more skewed grasps only as a last resort (a slip there ends in a
   safe monitored stop). Up to 12 grasps, filled tier by tier and spread over distinct directions.
3. **Extraction per grasp:** the F043 path family, with margins required of the extraction itself, tried at the F043
   planning joint margin (0.20 rad) and then at 0.10 rad. The joint-margin monitor (0.05 rad) is unchanged.
4. **Joint ranking:** plans are ordered by stability tier, joint-margin level, clearance margin, pinch depth, pinch torque;
   the first that passes the whole-path preflight (approach + extraction continuity and joint speed) is executed.
5. **Execution:** F044's approach execution and the F043 lift-off guard and monitors; one segment executor with a lift
   checkpoint and a final extraction checkpoint.

A lattice A* search over carried-cup motions (withdraw, rise, pitch, yaw, side shift) with widest-margin-first search and
lift-off options is implemented in the same file but **disabled by default**: it found plans on scenes where the family had
none, but none of them led to a completed extraction, and on scenes that already worked its paths caused orientation-tracking
stops. It is kept as a documented option (`use_search`).

## Iteration log (all under `traces/f045/`; failures kept)

| Tag | Change | Complete / 40 | Note |
|---|---|---|---|
| F044 `final_v2` | baseline | 10 | 4 slip stops |
| `j0`–`j3_smoke` | lattice search for extraction; widest-margin-first; lift-off options | – | first plan hugged the 2 mm margin and was stopped by the cup-clearance monitor at 1.79 cm |
| `j4` | search on all scenes with a grasp | 4 | 6 cm outward lift-offs exceeded the existing 60-step lift-off budget (not changed) |
| `g1`, `j5` | lift-off ≤ 4.5 cm; tilts of 5° and 10° | 6 | orientation-tracking stops on searched paths; a 10° tilt slipped like 15° |
| `p0`–`p9` | grasp-holding probe by tilt and direction | – | rotation follows pad-to-handle skew |
| `g2`, `q0`–`q5` | handle-aligned tilts; probe | – | 9 of 9 aligned tilted grasps that reached lift-off held (0.001–0.004 rad) |
| `j6` | skew filter; family first, search as fallback | 8 | seed 29 recovered; bookkeeping mismatch on 16, 37; seed 0 excluded by the filter |
| `j7` | fix; skewed grasps as last resort; joint-margin levels 0.20 / 0.10 | 12 | 20, 24 recovered; 31 lost pad contact with a 5 mm pinch |
| `j8` | pinch-depth tie-break, all 40 scenes | 12 | tie-break had no effect: the 15 mm grasp was displaced from the shortlist |
| `j9` | shortlist filled tier by tier | 13 | no regression against F044 |
| `final` | search disabled by default | 13 | identical to `j9` except seed 32: no plan instead of a slip stop |

## Failure funnel of the frozen algorithm (27 scenes without an extraction)

- Blocked at reset, 12 (3, 4, 5, 8, 10, 11, 13, 22, 27, 33, 36, 39): link 1 inside the 3 cm rule before any motion.
  Needs base repositioning or a safety-contract decision.
- No grasp or approach, 6 (1, 14, 19, 25, 26, 28).
- No extraction plan, 8:
  - 6, 12, 23, 30: no family plan from any grasp (6 and 12: the cup cannot be lifted to the required clearance under the
    panel above it; 23, 30: only skewed grasps, arm clearance or joint margin in the yaw step);
  - 2, 17, 34: a plan exists but fails the whole-path preflight (joint continuity or joint speed on the approach);
  - 32: only skewed grasps, and only the disabled search had a plan.
- Monitor stop, 1 (38): no low-skew grasp has a plan; the last-resort skewed grasp rotated 0.151 rad at lift-off (soft stop).

## Dynamic retention and safety (the 13 completed extractions; F044's 10 in brackets)

| Quantity | F045 | F044 |
|---|---|---|
| In-hand rotation, max | 0.003–0.050 rad (median 0.014) | 0.005–0.107 (0.014) |
| Minimum arm clearance | 1.96–3.97 cm | 1.96–3.97 cm |
| Minimum carried-cup clearance (limit 1.8 cm) | 2.00–3.93 cm | 2.03–3.39 cm |
| Minimum joint margin (limit 0.05 rad) | 0.14–0.58 rad | 0.21–0.70 rad |
| Peak path-tracking error (free limit 30 mm) | 11.7–21.0 mm | 11.7–21.0 mm |
| Steps | 547–750 (median 622) | 575–742 (median 656) |

- No robot–fixture contact and no clearance below a limit in any run. One monitor stop (seed 38, soft, settled hold).
- Thin margins: seed 7 carried-cup clearance 2.00 cm; seed 21 finishes at exactly 750 steps; seeds 20 and 24 run at
  0.14–0.15 rad joint margin (plans found only at the 0.10 rad planning level).

## Computation and execution cost

- Grasp generation: 3,838 s summed over 40 scenes (F044: 3,187 s), up to 339 s per scene.
- Planning (grasp states, extraction search, preflight): 4–403 s per scene with a grasp, median 231 s.
- Full pipeline per completed scene: about 55–400 s wall, median about 255 s (F044: 45–278 s, median 229 s).
- Execution: median 622 steps against 656.

## Limitations and generalisation risks

- Tuned on these 40 scenes over 9 iterations; +3 scenes is a small absolute gain and the held-out effect may be smaller.
- The skew rule rests on about 40 probes on 5 scenes and one object category; the 1.5° / 3.5° tier limits are read off that data.
- The 0.10 rad planning joint margin is supported by two scenes only.
- Three of the 13 completions sit close to a limit (above).
- Most scenes still fail upstream (reset-blocked, no grasp) or for lack of an extraction path; the search-based extraction
  planner did not solve that.
- Runtime uses simulator cup pose and geometry; scratch simulation only.
- The evaluation client's dry run (development scene 18, both algorithms completed) was done before the search was
  disabled by default; the final worker was validated separately on all 40 scenes (`final`).

## Frozen evaluation proposal (needs approval; nothing has been run)

- Freeze: `docs/f045/freeze_v1.json` (code and 21-file import chain hashes, defaults, simulator revisions, package list, 539
  raw result hashes). Regression suite at freeze: 625 passed, 3 skipped.
- `f045_eval.py` with `traces/f045_eval_v1/registration.json` (copy in `docs/f045/`): seeds 60–79, frozen F044 and frozen
  F045 on the same scenes, one attempt each, 1,050-step horizon with 750-step completions reported separately, full funnel,
  monitor stops, clearances, costs, unconditional success over all 20 scenes. The registration is unapproved and the client
  refuses to run.
- Seeds 40–59 stay historical and are not part of the evaluation.

## Paired frozen evaluation v1 (seeds 60–79, scratch dynamic simulation, one attempt per algorithm per scene)

Approved by the user after verification (freeze, 21-file import chain, defaults, package list, simulator revisions, all
historical evidence, regression 625 passed / 3 skipped, client check on development seed 18 reproducing both algorithms
exactly). Run once; no tuning, retry or substitution. Evidence: `docs/f045/eval_v1_manifest.json` (113 files),
`eval_v1_summary.json`, `eval_v1_registration.json`, `eval_v1_monitor_stops.json`.
These are extraction results, NOT native RoboCasa task success: no placement, the native predicate was not evaluated.

| Stage | Frozen F044 | Frozen F045 |
|---|---|---|
| Accessible at reset | 16 | 16 |
| Grasp with continuous collision-free approach | 14 | 14 |
| Extraction plan feasible | 9 | 11 |
| Dynamic grasp established | 8 | 10 |
| Extraction complete, 1,050 steps | 4 (61, 62, 68, 72) | 6 (60, 62, 68, 72, 75, 76) |
| Extraction complete, 750 steps | 4 (620–670 steps) | 6 (596–730 steps) |
| Monitor stops | 5 | 5 |

- Unconditional success 6/20 against 4/20. Recovered by F045: 60, 75 (F044 slipped on skewed grasps) and 76 (F044 had no
  plan). Regressed: 61 (F044 completed with a skewed grasp on the narrow-handle cup; F045 chose a top-down grasp that
  reached the final checkpoint and then crossed the slip limit at 0.150 rad).
- Other outcomes, identical for both: blocked at reset 4 (65, 77, 78, 79); no grasp 2 (67, 73); no extraction plan 3
  (63, 66, 69). F044 also had no plan on 70.

**Grasp skew and retention.** F045 executed 11 grasps: 8 with zero skew (5 completed, 3 slipped), 1 at 2.6° (slipped),
1 at 2.4° (stopped before the grasp), 1 last-resort at 13.6° (completed; narrow-handle cup). F044 executed 9: 4 skewed by
10–27° (2 slipped at lift-off, 2 completed on the narrow-handle cup), 3 with zero skew (1 completed, 2 slipped), 1 at
13.4° (completed), 1 at 2.4° (stopped before the grasp).
- The skew rule removed the lift-off slips (F044: 2; F045: 0) and that is where the two recovered slip scenes come from.
- It did **not** prevent a second slip mode that the lift-off probe never exercised: with zero-skew grasps the cup rotation
  grows steadily through the pitched withdraw, lift and levelling (seed 64: 0.065 → 0.11 → 0.15 rad) and crosses the limit
  late (seeds 61, 64, 71; seed 70 at 2.6° similarly). Seed 68 completed at 0.128 rad, close to the limit. This mode was
  rare on the development scenes.

**0.10 rad planning joint-margin fallback.** Plans existed only at the 0.10 level for some grasps on 4 scenes (13 grasps
in total: 61, 62, 64, 75), but every executed plan was at the 0.20 level, so the fallback was never used in execution and
this evaluation says nothing about its robustness.

**Safety.** No robot–fixture contact in any of the 20 recorded traces. One hard stop for each algorithm on the same scene
and grasp (seed 74): the hand reached 2.9999 cm from a fixture in the pre-grasp phase and the 3 cm free-space monitor
stopped it immediately; no other sample is below a limit. All other stops were soft slip stops ending in a settled hold.
On completed extractions:

| Quantity | F045 (6) | F044 (4) |
|---|---|---|
| Minimum arm clearance | 2.19–3.79 cm | 2.29–2.87 cm |
| Minimum carried-cup clearance (limit 1.8 cm) | 2.26–3.25 cm | 2.57–2.65 cm |
| Minimum joint margin (limit 0.05 rad) | 0.20–0.75 rad | 0.36–0.67 rad |
| Peak tracking error (free limit 30 mm) | 11.8–26.3 mm | 11.9–20.2 mm |
| In-hand rotation (limit 0.15 rad) | 0.003–0.128 rad | 0.006–0.101 rad |

**Cost.** 40 attempts; 1,445 s wall at 10 parallel workers; summed worker time 3,853 s (F044) and 4,967 s (F045). F045
planning time per scene with a grasp: 2–339 s.

**Not established.** Statistical significance (n = 20, +2 net); transfer to the registered environment; native task
success; behaviour of the 0.10 rad fallback; the cause of the progressive in-hand rotation during pitched carrying.

## Closeout

- Evidence index: `docs/f045/trace_manifest.json` (freeze, evaluation manifest, approved registration, summary, split and
  baseline, all ten monitor-stop records with telemetry, package list).
- Integrity at closeout: F045 freeze 539/539 and evaluation 113/113 files; F044 448/448 and 93/93; F043 569/569; F042
  647/647 match their recorded hashes; frozen code and the 21-file import chain match. Regression: 625 passed, 3 skipped.
- Open items, none started: progressive in-hand rotation during pitched carrying; scenes blocked at reset by the base
  position (12/40 development, 4/20 held-out); scenes with a grasp but no extraction path; registered transfer and a native
  task attempt; robustness of the 0.10 rad fallback.
