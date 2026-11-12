# F043 autonomous improvement: iteration log (scratch dynamic simulation only)

Per-run records: log.jsonl (one line per scene per run) and <label>/seed_N.json, trace_N.json. Seeds 7, 15, 16 = development, 18 = regression control.

| # | Label | Change | Result (7 / 15 / 16 / 18) | Decision |
|---|---|---|---|---|
| 1 | it1_adaptive_lift | Lift-off = half the gap between cup top and the counter-lip underside (3.7-4 cm); plan must keep margin above the monitors | no plan / no plan / no plan / complete | Rejected: the real ceiling is a cabinet panel ~4.5 cm above the resting cup, not the lip |
| - | diag_h0.02/0.03/0.04 | Planning-only diagnostics of achievable margin vs lift-off height | - | Showed the best static clearance is ~2.2 cm at a 2.2-2.4 cm lift |
| 2 | it2_balanced_sync | Lift-off from a measured clearance scan (balanced floor/ceiling); rotation command scaled by translation progress | stop (cup 1.79 cm) / complete / complete / complete | Partly accepted: lift rule kept; scaling made rotation lag, cup rose toward the ceiling |
| 3 | it3_path_param | Orientation as a function of measured progress along the segment (feed-forward + feedback); planning joint margin >= 0.20 rad | complete x4 (cup 1.86 / 2.10 / 2.24 / 3.42 cm) | Accepted; orientation error still touched 0.10 rad in in-place rotations |
| 4 | it4_rot_param_grid | In-place rotations lead-limited (0.05 rad); finer plan grid | complete x4; carried orientation error <= 0.07 rad | Accepted; seed 7 margin still 0.5 mm because the cup creeps in the pinch |
| 5 | it5_torque_rank_AB | Angled grasps allowed, ranked by lowest gravity torque on the pinch | stop (arm clearance in approach) / slip 0.15 rad / stop (arm clearance) / slip 0.15 rad | Rejected: angled grasps hold worse and approach closer to the drawer front |
| 6 | it6_sag_robust | Plan must also pass with the cup sagged 0.045 rad in the pinch | no plan x3 / complete | Rejected as a requirement: the window cannot absorb the observed creep passively |
| 7 | it7_cup_frame | Cup-frame compensation: hand target corrected by the measured in-hand cup pose (bounded 0.08 rad / 12 mm) | complete x4 (cup 2.03 / 2.10 / 2.24 / 3.40 cm) | Accepted |
| 8 | it8_rank1, it8_rank2 | Same algorithm forced onto its 2nd and 3rd ranked plans | 7 of 8 complete; seed 7 rank 1 stopped on orientation error (yaw + short lateral move saturated the rotation cap) | Exposed a tracker weakness |
| 9 | it9_rank0/1/2 | Translation speed limited by the rotation cap | 12 of 12 complete; worst carried-cup clearance 1.97 cm | Accepted |
| final | final_defaults | Settings of iteration 9 as defaults | complete x4 | Final |
| probe | probe_other_scenes | Final algorithm on seeds 9, 6, 12 (not development scenes) | 9: plan found, rejected before dynamics (approach IK discontinuity); 6, 12: no top-down grasp | Not solved |

One further run (first launch of iteration 5 with the full grid) was killed by the time limit before producing results.
