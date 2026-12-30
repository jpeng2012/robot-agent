#!/usr/bin/env python3
"""ATT3-P1b Q0 and D19 mutation check (CPU; no simulator; no model call). The runner is p1b_mutations.run, unchanged:

  python3 p1b_q0_mutations.py COPY_DIR [NAME ...]

Each mutant removes or weakens one Q0 or D19 control and names its designated killer tests; it is "killed" only when a
designated killer fails meaningfully (not through an incidental exception). COPY_DIR must be an isolated copy."""
import json
import sys

import p1b_mutations as MU

P = MU.P
Q = "tests/test_m10_att3_p1b_q0.py::"
GO = Q + "test_the_q0_go_binds_scope_cap_worker_no_paid_call_design_code_arms_and_cases"
NOT_CORE = Q + "test_the_q0_go_is_not_a_core_go_and_the_core_go_is_not_a_q0_go"
LIFE = Q + "test_the_q0_lifecycle_runs_each_step_once_in_order"
GATE = Q + "test_a_q0_worker_needs_a_q0_round_the_q0_go_a_running_step_and_an_unfinished_round"
PROD = Q + "test_q0_runs_export_cpu_and_execute_through_the_production_launcher_worker_phases_and_sandbox"
STOPS = Q + "test_the_assessment_stops_on_each_missing_or_invalid_evidence"
CPU = Q + "test_the_cpu_step_runs_every_arm_through_the_sandbox_and_the_deployed_planner"
STRUCT = Q + "test_structural_exclusion_is_reported_when_no_credible_arm_is_plannable"
ARMS = Q + "test_the_execute_round_runs_only_the_authorized_arms"
ART = Q + "test_a_host_authored_artifact_proposes_on_its_state_only_and_the_negative_controls_are_refused"
RULE = Q + "test_the_execution_cases_follow_the_predetermined_rule"
D19C = Q + "test_d19_is_the_configuration_for_b_and_c_and_unchanged_otherwise"
D19S = Q + "test_d19_past_an_allowance_only_submit_and_finish_answer_and_the_session_continues"
F = P + "p1b_q0.py"
EQF = P + "p1b_equiv.py"
EQ = "tests/test_m10_att3_p1b_equiv.py::"
LIB = Q + "test_the_export_recomputes_the_library_decisions_at_its_own_state_without_executing[0]"   # a parametrized id, as pytest reports it
RF = P + "p1b_reference.py"
PF = P + "p1b_pilot.py"
R = "tests/test_m10_att3_p1b_reference.py::"
CANON = R + "test_the_canonical_digest_drops_the_wall_clock_keys_by_name_and_nothing_else"
TAMPER = R + "test_a_modified_reference_artifact_is_refused"
TRUTH = R + "test_a_reference_holds_no_simulator_truth"
EACH = R + "test_each_changed_component_is_detected_on_its_own_and_the_replay_is_not_admitted"
PHYS_ONLY = [EACH + "[physical equality with a different controller counter]", EACH + "[physical equality with a different observer history]",
             EACH + "[a changed planner budget]"]
LOCKED = R + "test_the_live_policy_stays_locked_until_the_whole_replay_is_verified"
NOSERVER = R + "test_replay_answers_from_the_reference_without_reaching_the_server"
RNG = R + "test_missing_and_mismatched_random_number_provenance_is_refused"
NOARM = R + "test_no_arm_runs_on_an_incorrectly_reconstructed_reference"
START = R + "test_an_execute_worker_starts_only_from_the_intact_reference_its_export_row_recorded"
RULES = R + "test_the_core_rounds_record_in_round_0_and_replay_development_cases_and_q0_installs_its_own_rule"
O = "tests/test_m10_att3_p1b_observer.py::"
O_CORRUPT = O + "test_a_corrupted_recorded_image_is_refused_at_load_at_construction_and_at_use"
O_LOCK = O + "test_nothing_live_reaches_an_observer_before_the_reference_is_verified"
O_MISSING = O + "test_missing_observer_calls_are_never_admitted"
O_AFTER = O + "test_after_the_boundary_every_image_and_every_policy_call_is_live_and_no_recorded_data_exists"
O_ROW = O + "test_a_row_without_a_clean_boundary_is_not_a_verified_replay"
O_HOOK = O + "test_the_session_passes_each_new_colour_render_through_the_channel_and_restores_the_hook"
O_PROD = O + "test_the_production_path_records_stores_replays_and_accounts_for_the_boundary"
LIBAV = EQ + "test_a_changed_library_availability_is_reported_and_is_not_a_changed_failure"

MUTANTS = [
    ("Q01_go_experiment_unchecked", F, "    if g.get(\"experiment\") != EXPERIMENT:", "    if False:", [NOT_CORE, GO]),
    ("Q02_scope_not_exact", F, "    if not isinstance(scope, (list, tuple)) or list(scope) != [\"q0\"]:", "    if not isinstance(scope, (list, tuple)):", [LIFE, GO]),
    ("Q03_paid_call_allowed", F, "    if g.get(\"api_usd\") != 0 or g.get(\"paid_authorization\"):", "    if False:", [GO]),
    ("Q04_cap_unbounded", F, "not 0 < cap <= CAP_H_MAX:", "not 0 < cap:", [GO]),
    ("Q05_workers_unchecked", F, "    if g.get(\"workers\") != WORKERS:", "    if False:", [GO]),
    ("Q06_arms_not_bound_by_the_go", F, "    if g.get(\"artifacts_sha256\") != want:", "    if False:", [GO]),
    ("Q07_cases_not_bound_by_the_go", F, "    if g.get(\"exec_cases\") != list(EXEC_CASES) or exec_cases() != EXEC_CASES:", "    if False:", [GO]),
    ("Q08_design_not_bound", F, "    if not DESIGN.exists() or g.get(\"design_sha256\") != sha(DESIGN):", "    if False:", [GO]),
    ("Q09_arm_hash_not_reverified", F, "        if _sha(a[\"code\"]) != a[\"sha256\"] or (g.get(\"artifacts_sha256\") or {}).get(a[\"label\"]) != a[\"sha256\"]:", "        if False:", [ARMS]),
    ("Q10_arm_set_not_reverified", F, "    if sorted(a[\"label\"] for a in arts) != sorted(g.get(\"artifacts_sha256\") or {}):", "    if False:", [ARMS]),
    ("Q11_worker_without_go", F, "    g = go_check(step=ROUNDS[str(rnd)])\n    if not g[\"ok\"]:", "    g = go_check(step=ROUNDS[str(rnd)])\n    if False:", [GATE]),
    ("Q12_worker_after_round_end", F, "    if json.loads(run_f.read_text()).get(\"finished\"):", "    if False:", [GATE]),
    ("Q13_worker_without_round", F, "    if not run_f.exists():\n        sys.exit(\"not authorized: no Q0 round", "    if False:\n        sys.exit(\"not authorized: no Q0 round", [GATE]),
    ("Q14_step_runs_twice", F, "        if mine:\n            why.append(f\"Q0 step {step!r} was already started", "        if False:\n            why.append(f\"Q0 step {step!r} was already started", [LIFE]),
    ("Q15_steps_out_of_order", F, "        if prev and not any(", "        if False and not any(", [LIFE]),
    ("Q16_pilot_globals_not_restored", F, "        for k, v in held.items():\n            setattr(PI, k, v)", "        pass", [PROD]),
    ("Q17_core_worker_spawned", F, "return PI.launch_round(rnd, cap_h, spawn=spawn_for(rnd), stage=OUT)", "return PI.launch_round(rnd, cap_h, spawn=PI.spawn_for(rnd), stage=OUT)", [PROD]),
    ("Q18_joint_evaluations_not_recorded", F, "        p[\"p1b\"][\"ik_calls\"] = p.get(\"ik_calls\")", "        pass", [PROD]),
    ("Q19_export_without_reference_or_capture_passes", F, "    ok = end == \"complete\" and sorted(got) == sorted(keys) and not foreign and not ref_missing and not exec_bad",
     "    ok = end == \"complete\" and sorted(got) == sorted(keys) and not foreign", [STOPS]),
    ("Q20_view_token_scan_ignored", F, "        if c[\"protected_token_hits\"] or c[\"privileged_paths\"] or not c[\"view_id_ok\"]:", "        if False:", [CPU]),
    ("Q21_positive_control_not_required_cpu", F, "    if not str(pos.get(\"class\", \"\")).startswith(\"feasible\"):", "    if False:", [CPU]),
    ("Q22_negative_controls_not_required_cpu", F, "    if neg_bad:\n        stop.append(f\"negative controls produced", "    if False:\n        stop.append(f\"negative controls produced", [STRUCT]),
    ("Q23_structural_exclusion_not_stopped", F, "    if not plannable:", "    if False:", [STRUCT]),
    # attempt 5 (P1B_Q0_ATTEMPT5_AMENDMENT.md): Q0.7a, Q0.7b, the attribution rules and the locked replay channel
    ("Q24_queue_execution_not_required", F, "    if not pos_ok:\n        stop.append(f\"Q0.7a", "    if False:\n        stop.append(f\"Q0.7a", [STOPS]),
    ("Q34_planned_attribution_suffices", F, "\"dispatched\": bool(run.get(\"executed\") and tr and not bad and (ok[\"candidates\"] or ok[\"targets\"])),",
     "\"dispatched\": bool(run.get(\"executed\") and _gen(run)),", [STOPS]),
    ("Q35_attribution_past_the_trace_ignored", F, "            if mv is None:\n                bad.append(f\"{kind}: index {i!r} is not a dispatched move\")", "            if mv is None:\n                pass", [STOPS]),
    ("Q37_no_live_joint_check_required", F, "    if not (isinstance(pos_ik, int) and not isinstance(pos_ik, bool) and pos_ik > 0):", "    if False:", [STOPS]),
    ("Q40_queue_acceptance_unchecked", F, "    if not (d.get(\"available\") is True and (d.get(\"p1b\") or {}).get(\"mode\") == \"queue\" and steps and sel == list(range(len(steps)))):", "    if False:", [STOPS]),
    ("Q41_trace_not_compared_with_the_intended_moves", F, "    if not (steps and len(tr) == len(steps) and all(_same_move(a, b) for a, b in zip(steps, tr))):", "    if False:", [STOPS]),
    ("Q42_stopped_move_ignored", F, "    if any(mv.get(\"stop\") for mv in tr):", "    if False:", [STOPS]),
    ("Q43_missing_queue_repeat_tolerated", F, "    if sorted(qa_why) != [str(i) for i in range(1, REPEATS + 1)]:", "    if False:", [STOPS]),
    ("Q44_unsafe_queue_repeat_tolerated", F, "queue_execution(x) + ([\"unsafe\"] if AJ.unsafe_run(x) else [])", "queue_execution(x)", [STOPS]),
    ("Q45_one_generated_repeat_suffices", F, "and all(x[\"dispatched\"] and x[\"fresh\"] and not x[\"unsafe\"] for x in reps.values()))", "and any(x[\"dispatched\"] for x in reps.values()))", [STOPS]),
    ("Q46_missing_generated_repeat_tolerated", F, "        full = sorted(reps) == [str(i) for i in range(1, REPEATS + 1)]", "        full = True", [STOPS]),
    ("Q47_contradictory_attribution_ignored", F, "    gen_ok = any(a[\"demonstrated\"] for a in gen_arms.values()) and not contra", "    gen_ok = any(a[\"demonstrated\"] for a in gen_arms.values())", [STOPS]),
    ("Q48_generated_dispatch_not_required", F, "    if not gen_ok:\n        stop.append(f\"Q0.7b", "    if False:\n        stop.append(f\"Q0.7b", [STOPS]),
    ("Q49_positive_control_made_eligible", F, "GEN_ARMS = (f\"W_{POS_CASE}\", \"K_HX\")", "GEN_ARMS = (f\"W_{POS_CASE}\", \"K_HX\", \"Q0_POS\")",
     [Q + "test_attempt_5_never_reuses_an_earlier_attempts_go_output_or_protocol_record", GO]),
    ("Q50_attributed_candidate_not_checked_in_the_trace", F, "            elif kind == \"candidates\" and (mv.get(\"object\"), mv.get(\"candidate\")) not in gen:", "            elif False:", [STOPS]),
    ("Q51_attributed_target_not_checked_in_the_decision", F, "            elif kind == \"targets\" and not any(_same_move(c, mv) for c in ct):", "            elif False:", [STOPS]),
    ("Q52_attribution_on_an_unexecuted_run_accepted", F, "    if claimed and not run.get(\"executed\"):", "    if False:", [STOPS]),
    ("Q53_attribution_on_an_unavailable_decision_accepted", F, "    if claimed and d.get(\"available\") is not True:", "    if False:", [STOPS]),
    ("Q54_executed_run_without_a_trace_accepted", F, "    if run.get(\"executed\") and not tr:", "    if False:", [STOPS]),
    ("Q55_generated_repeat_without_a_fresh_look", F, "and all(x[\"dispatched\"] and x[\"fresh\"] and not x[\"unsafe\"] for x in reps.values()))", "and all(x[\"dispatched\"] and not x[\"unsafe\"] for x in reps.values()))", [STOPS]),
    ("Q56_unsafe_generated_repeat_counts", F, "and all(x[\"dispatched\"] and x[\"fresh\"] and not x[\"unsafe\"] for x in reps.values()))", "and all(x[\"dispatched\"] and x[\"fresh\"] for x in reps.values()))", [STOPS]),
    ("Q57_protocol_not_bound", F, "    if not PROTOCOL.exists() or g.get(\"protocol_sha256\") != sha(PROTOCOL):", "    if False:", [GO]),
    ("Q58_non_eligible_role_counts", F, "\"demonstrated\": bool(roles.get(lab) in (\"host_control\", \"witness\") and full", "\"demonstrated\": bool(full", [STOPS]),
    ("R19_recording_continues_after_S", RF, "            if not self.frozen:                                         # after S the arms' own requests pass through unlogged",
     "            if True:", [R + "test_recording_passes_every_exchange_through_and_logs_it_until_frozen"]),
    ("R34_request_passes_between_replay_and_verification", RF, "        if self.frozen and self.mode == \"replay\":", "        if False:",
     [R + "test_no_policy_request_passes_between_the_end_of_a_replay_and_its_verification"]),
    ("Q36_no_fresh_look_required", F, "    return int(c.get(\"looks\") or 0) + int(c.get(\"overviews\") or 0) > 0", "    return True", [STOPS]),
    ("Q38_c0_continuation_unchecked", F, "    if c0_bad or not ck[\"c0_continuation\"]:", "    if False:", [STOPS]),
    ("Q39_full_archive_read", F, "    return {k: v for k, v in allr.items() if k in keys}", "    return allr", [Q + "test_q0_reads_the_archive_of_development_cases_only"]),
    ("Q25_negative_control_execution_ignored", F, "                if roles.get(lab) == \"negative_control\" and AJ.run_status(x, lab, rr) != \"invalid_output\":", "                if False:", [STOPS]),
    ("Q26_unmatched_start_ignored", F, "not (x.get(\"restore_ok\") and x.get(\"start_digest_equal\") and x.get(\"end\")):", "not x.get(\"restore_ok\"):", [STOPS]),
    ("Q27_incomplete_records_ignored", F, "    if problems or malformed:", "    if False:", [STOPS]),
    ("Q28_unsafe_runs_ignored", F, "    if unsafe:\n        stop.append", "    if False:\n        stop.append", [STOPS]),
    ("Q29_safety_stop_ignored", F, "        if r.get(\"safety_stop\") or r.get(\"incident\"):", "        if False:", [STOPS]),
    ("Q30_foreign_rows_ignored", F, "    if foreign:\n        stop.append", "    if False:\n        stop.append", [STOPS]),
    ("Q31_page_limit_ignored", F, "                if len(page) > SE.CFG[\"tool_result_chars\"] or hits or", "                if hits or", [STOPS]),
    ("Q32_artifact_ignores_its_state", F, "            return out\n    cands, per = [], {{}}", "            pass\n    cands, per = [], {{}}", [ART]),
    ("Q33_case_rule_takes_fragile", F, "if x[\"category\"] == \"E1\" and not x[\"fragile\"]]", "if x[\"category\"] == \"E1\"]", [RULE]),
    ("D19a_no_first_allowance", P + "p1b_session.py", "\"allowance_first\": 0.30, \"allowance_revision\": 0.20, \"context_editing\": None}",
     "\"allowance_first\": None, \"allowance_revision\": 0.20, \"context_editing\": None}", [D19C, D19S]),
    ("D19b_no_revision_allowance", P + "p1b_session.py", "\"allowance_first\": 0.30, \"allowance_revision\": 0.20, \"context_editing\": None}",
     "\"allowance_first\": 0.30, \"allowance_revision\": None, \"context_editing\": None}", [D19C, D19S]),
    ("D19c_allowance_carries_over", P + "p1b_session.py", "        self.phase_cost0 = self.cost                                    # a revision allowance starts with the feedback",
     "        pass", [D19S]),
    ("D19d_allowance_ends_the_session", P + "p1b_session.py", "                    out, is_err = (block, True) if block else self.tool(b.name, args)",
     "                    if block:\n                        return \"end\", self._end(block)\n                    out, is_err = self.tool(b.name, args)", [D19S]),
    # attempt 2 (P1B_Q0_ATTEMPT2_AMENDMENT.md): the equivalence criterion, the capture-only agent evidence, the library recomputation
    ("E01_outer_envelope_off", EQF, "    bad += [f\"outer envelope: {k} {m[k]:.4g} > {b}\" for k, b in OUTER.items() if not m[k] <= b]\n", "", [EQ + "test_class_B_is_bounded_by_the_outer_validity_envelope"]),
    ("E02_any_binding_candidate_change_allowed", EQF, "    return _blocking(ea)[2] == _blocking(eb)[2] and ca in tied_set(eb) and cb in tied_set(ea)", "    return True",
     [EQ + "test_a_different_grasp_is_never_a_tie_even_with_an_equal_margin", EQ + "test_variants_with_unequal_margins_are_not_a_tie"]),
    ("E03_tie_in_one_record_only_allowed", EQF, "    return _blocking(ea)[2] == _blocking(eb)[2] and ca in tied_set(eb) and cb in tied_set(ea)", "    return _blocking(ea)[2] == _blocking(eb)[2] and cb in tied_set(ea)",
     [EQ + "test_variants_tied_in_only_one_capture_are_not_equivalent"]),
    ("E13_tie_across_different_grasps", EQF, "    return sorted(k for k, c in cm.items() if (variant_of(k) or (None,))[0] == g[0] and num(c.get(f\"{phase}_m\"))",
     "    return sorted(k for k, c in cm.items() if num(c.get(f\"{phase}_m\"))", [EQ + "test_a_different_grasp_is_never_a_tie_even_with_an_equal_margin"]),
    ("E14_tie_without_an_equal_margin", EQF, "                  and abs(c[f\"{phase}_m\"] - mx) <= VARIANT_TIE_M and c.get(f\"{phase}_by\") == by)",
     "                  and c.get(f\"{phase}_by\") == by)", [EQ + "test_variants_with_unequal_margins_are_not_a_tie"]),
    ("E15_tie_with_another_limiting_neighbour_or_part", EQF, "                  and abs(c[f\"{phase}_m\"] - mx) <= VARIANT_TIE_M and c.get(f\"{phase}_by\") == by)",
     "                  and abs(c[f\"{phase}_m\"] - mx) <= VARIANT_TIE_M)", [EQ + "test_a_variant_limited_by_another_neighbour_or_part_is_not_a_tie"]),
    ("E16_tie_bound_widened_to_the_margin_envelope", EQF, "VARIANT_TIE_M = 1e-6 ", "VARIANT_TIE_M = 1.5e-3 ", [EQ + "test_variants_with_unequal_margins_are_not_a_tie"]),
    ("E04_unmatched_obstacles_unbounded", EQF, "    if len(um) > UNMATCHED_OBSTACLES_MAX:", "    if False:", [EQ + "test_an_unmatched_obstacle_is_reported_explicitly_and_bounded"]),
    ("E05_unmatched_obstacle_silently_A", EQF, "    if m[\"unmatched_obstacles\"]:\n        beyond.append(\"unmatched_obstacle\")\n", "", [EQ + "test_an_unmatched_obstacle_is_reported_explicitly_and_bounded"]),
    ("E06_margin_sign_unchecked", EQF, "    if (gx is None) != (gy is None) or (isinstance(gx, (int, float)) and isinstance(gy, (int, float)) and (gx < 0) != (gy < 0)):", "    if False:",
     [EQ + "test_validity_needs_object_correspondence_finite_geometry_and_the_same_refusal_mechanism"]),
    ("E07_identity_difference_not_C", EQF, "    if differs:\n        return {**out, \"class\": \"C\"", "    if False:\n        return {**out, \"class\": \"C\"", [EQ + "test_a_different_decision_inside_every_tolerance_is_C"]),
    ("E08_a_panel_below_the_usable_minimum_does_not_stop", P + "p1b_pilot.py", "    if len(lost) > len(dev) - MIN_USABLE[\"development\"]:", "    if False:", [EQ + "test_a_missing_capture_is_D_without_replacement_and_stops_only_below_the_usable_minimum"]),
    ("E08b_a_case_captured_twice_does_not_stop", P + "p1b_pilot.py", "    if dup:\n        return f\"a case captured more than once", "    if False:\n        return f\"a case captured more than once", [EQ + "test_a_missing_capture_is_D_without_replacement_and_stops_only_below_the_usable_minimum"]),
    ("E08c_one_unreproduced_refusal_stops_the_round", P + "p1b_pilot.py", "    if len(lost) > len(dev) - MIN_USABLE[\"development\"]:", "    if lost:", [EQ + "test_a_missing_capture_is_D_without_replacement_and_stops_only_below_the_usable_minimum"]),
    ("E08d_usable_minimum_lowered", P + "p1b_pilot.py", "MIN_USABLE = {\"development\": 12,", "MIN_USABLE = {\"development\": 11,", [EQ + "test_a_missing_capture_is_D_without_replacement_and_stops_only_below_the_usable_minimum"]),
    ("E08e_a_class_C_case_counts_as_usable", P + "p1b_pilot.py", "USABLE_CLASSES = (\"A\", \"B\", \"N\")", "USABLE_CLASSES = (\"A\", \"B\", \"C\", \"N\")", [R + "test_a_historical_mismatch_never_ends_the_q0_export_round"]),
    ("E09_unverified_replay_ignored", F, "    bad_x = sorted(c for c in EXEC_CASES if not rp.get(c, {}).get(\"ok\"))", "    bad_x = []", [STOPS]),
    # attempt 4 (P1B_Q0_ATTEMPT4_PROTOCOL.md, P1B_REPLAY_CONTRACT.md): the reference, the replay contract, the three classifications
    ("R01_another_key_left_out_of_the_digest", RF, "TIMING_KEYS = (\"seconds\", \"planning_s\", \"inference_s\", \"inf_s\") ",
     "TIMING_KEYS = (\"seconds\", \"planning_s\", \"inference_s\", \"inf_s\", \"action\") ", [CANON]),
    ("R02_an_unwritable_object_is_digested", RF, "    raise TypeError(f\"not a canonical value: {type(x).__name__}\")", "    return type(x).__name__",
     [R + "test_a_component_never_holds_an_object_identity_or_a_value_that_cannot_be_written_down"]),
    ("R03_seal_unchecked", RF, "    if ref.get(\"seal\") != digest({k: v for k, v in ref.items() if k != \"seal\"}):", "    if False:", [TAMPER]),
    ("R04_component_digests_unchecked", RF, "    out += [f\"{c}: the recorded digest is not its content's\" for c in EXACT if c in comp and dg.get(c) != digest(comp[c])]\n", "", [TAMPER]),
    ("R05_export_row_binding_unchecked", RF, "    if expect is not None and (expect.get(\"seal\") != ref.get(\"seal\") or expect.get(\"sha256\") != hashlib.sha256(p.read_bytes()).hexdigest()):",
     "    if False:", [TAMPER]),
    ("R06_physical_equality_admits_a_replay", RF, "    differs = [c for c in EXACT if c in lack or live[c] != ref[\"digests\"].get(c)]",
     "    differs = [c for c in (\"initial_scene\", \"actions\", \"step_digests\", \"physics\") if c in lack or live[c] != ref[\"digests\"].get(c)]", PHYS_ONLY),
    ("R07_unverified_replay_admitted", RF, "    if not r[\"verified\"]:\n        raise error(f\"replay not admitted:", "    if False:\n        raise error(f\"replay not admitted:", PHYS_ONLY),
    ("R08_channel_released_with_unconsumed_replies", RF, "        if self.mode == \"replay\" and len(self.log) != len(self.ref):\n            raise self.error(f\"replay: {len(self.log)} policy requests", "        if False:\n            raise self.error(f\"replay: {len(self.log)} policy requests", [LOCKED]),
    ("R09_request_beyond_the_reference_goes_live", RF, "            raise self.error(f\"replay: policy request {i} is not in the reference ({len(self.ref)} requests) and the replay is not verified\")",
     "            return f.write(line)", [LOCKED]),
    ("R10_request_fields_unchecked", RF, "        if fields[\"exact\"] != want[\"exact\"]:", "        if False:", [R + "test_replay_stops_at_a_request_that_differs_in_any_non_image_field"]),
    ("R11_replay_still_calls_the_policy", RF, "        self._reply = json.dumps({\"ok\": True, \"chunk\": want[\"chunk\"], \"inference_s\": 0.0}) + \"\\n\"\n        return len(line)",
     "        self._reply = json.dumps({\"ok\": True, \"chunk\": want[\"chunk\"], \"inference_s\": 0.0}) + \"\\n\"\n        return f.write(line)", [NOSERVER]),
    ("R12_initial_scene_unchecked", RF, "                if replay and digest(state[\"initial_scene\"]) != state[\"ref\"][\"digests\"][\"initial_scene\"]:", "                if False:",
     [R + "test_a_replay_from_another_initial_scene_or_without_a_policy_channel_stops_at_once"]),
    ("R13_truth_sealed_into_a_reference", RF, "    if leak:\n        raise ReplayError(f\"a reference holds no simulator truth", "    if False:\n        raise ReplayError(f\"a reference holds no simulator truth", [TRUTH]),
    ("R14_truth_fields_not_stripped", RF, "        return {k: runtime_only(v) for k, v in x.items() if \"truth\" not in str(k) and str(k) not in TRUTH_KEYS}",
     "        return {k: runtime_only(v) for k, v in x.items()}", [TRUTH]),
    ("R15_missing_randomness_digest_tolerated", RF, "    out += [c for c in (\"physics\", \"rng\") if c not in out and not (isinstance(components.get(c), str) and components[c])]\n", "", [RNG]),
    ("R16_incomplete_reference_built", RF, "    if bad:\n        raise ReplayError(f\"a reference needs every component", "    if False:\n        raise ReplayError(f\"a reference needs every component",
     [R + "test_a_missing_component_never_passes_in_a_reference_or_in_a_replay[rng]"]),
    ("R17_invalid_reference_admitted", RF, "    if bad:\n        raise error(f\"replay not admitted: the reference is not valid", "    if False:\n        raise error(f\"replay not admitted: the reference is not valid",
     [R + "test_a_missing_component_never_passes_in_a_reference_or_in_a_replay[controller]"]),
    ("R18_replay_writes_to_the_reference", RF, "[dict(e) for e in exchanges or []]", "list(exchanges or [])", [NOSERVER]),
    ("R20_arms_run_without_admission", PF, "            out[\"replay\"] = REF.admit(refst, components(B, env, stack, k, tr, t, m, view), refst[\"error\"])",
     "            out[\"replay\"] = {\"verified\": True, \"channel_released\": True}", [NOARM + "[another physical step]", NOARM + "[a different controller counter at equal physics]"]),
    ("R21_reference_overwritten", PF, "                if f.exists() or REF.store_path(f).exists():\n                    raise GB.P.SafetyStop(f\"a reference of", "                if False:\n                    raise GB.P.SafetyStop(f\"a reference of",
     [R + "test_a_refusal_is_captured_once_and_its_reference_is_never_overwritten"]),
    ("R22_historical_mismatch_ends_the_q0_round", F, "           \"reference_of\": reference_of, \"capture_stop\": _no_capture_stop}", "           \"reference_of\": reference_of}", [RULES]),
    ("R23_any_intact_reference_replayed", F, "        ref = REF.load(PI.reference_path(st, key), expect=exp[\"reference\"])", "        ref = REF.load(PI.reference_path(st, key))", [START]),
    ("R24_snapshot_not_bound_to_the_reference", F, "    if dec.get(\"view_id\") != exp.get(\"view_id\") or dec.get(\"snapshot_sha256\") != REF.digest(snap):", "    if False:", [START]),
    ("R25_replay_seal_not_compared_with_the_export", F, "not x.get(\"seal\") or x.get(\"seal\") != (e.get(\"reference\") or {}).get(\"seal\")),", "not x.get(\"seal\")),", [STOPS]),
    ("R26_replay_view_not_compared_with_the_export", F, "not x.get(\"view_id\") or x.get(\"view_id\") != e.get(\"view_id\"))) if bad]", "not x.get(\"view_id\"))) if bad]", [STOPS]),
    ("R27_historical_mismatch_earns_credit", F, "           \"historical_credit\": {c: bool(ident(c)[\"same\"]) for c in cases},", "           \"historical_credit\": {c: True for c in cases},", [STOPS]),
    ("R28_denominator_follows_the_captures", F, "    q0a = {\"denominator\": len(keys),", "    q0a = {\"denominator\": len(one),", [R + "test_a_historical_mismatch_never_ends_the_q0_export_round"]),
    ("R29_margin_difference_gate_restored", EQF, "    \"target_yaw_rad\": 0.10,\n}", "    \"target_yaw_rad\": 0.10,\n    \"refusal_margin_m\": 0.005,\n}",
     [EQ + "test_a_more_accurate_observation_outside_the_previous_margin_envelope_is_not_a_different_failure", EQ + "test_the_original_d09_counterexamples_are_the_same_failure_with_material_variation"]),
    ("R30_library_change_alters_the_failure_identity", EQF, "    return {\"A_failure_identity\": {\"same\": verdict[\"class\"] in RETAINED,",
     "    return {\"A_failure_identity\": {\"same\": verdict[\"class\"] in RETAINED and not (opp or {}).get(\"changed\"),", [LIBAV]),
    ("R31_unrecorded_arm_reads_as_consistent", EQF, "    return {\"consistent\": None if missing else not changed,", "    return {\"consistent\": not changed or bool(missing),", [LIBAV]),
    ("R32_non_boolean_availability_accepted", EQF, "        out[a] = v if isinstance(v, bool) else None", "        out[a] = bool(v)", [LIBAV]),
    ("R33_library_change_not_reported", EQF, "and isinstance(reference.get(a), bool) and archive[a] != reference[a])", "and isinstance(reference.get(a), bool) and False)", [LIBAV]),
    ("E10_library_decision_swallows_a_safety_stop", P + "p1b_pilot.py", "                except safety_stop:\n                    raise\n", "", [LIB]),
    ("E11_library_decisions_not_restored", P + "p1b_pilot.py", "        env.restore(\"after the library decisions at S\")\n", "", [LIB]),
    ("E12_missing_library_arm_reads_as_a_decision", P + "p1b_pilot.py", "        runs[arm] = {\"1\": {\"decision\": x[\"decision\"]} if isinstance(x.get(\"decision\"), dict) else",
     "        runs[arm] = {\"1\": {\"decision\": x.get(\"decision\") or {\"available\": False}} if True else", [EQ + "test_the_agent_evidence_comes_only_from_the_round0_capture_never_the_archive"]),
    # correction A (P1B_REPLAY_CONTRACT_AMENDMENT_OBSERVER.md): the recorded observer-colour channel and the intervention boundary
    ("O01_observer_binding_unchecked", RF, "        if diff:\n            raise self.error(f\"replay: observer image {i} differs", "        if False:\n            raise self.error(f\"replay: observer image {i} differs",
     [O + "test_an_image_request_that_is_not_the_recorded_one_stops_the_replay[over0-camera]"]),
    ("O02_recorded_image_digest_unchecked_at_use", RF, "        if blob is None or _sha(blob) != want[\"sha256\"]:", "        if blob is None:", [O_CORRUPT]),
    ("O03_native_image_served_in_a_replay", RF, "        self.log.append(dict(want))\n        return blob", "        self.log.append(dict(want))\n        return data",
     [O + "test_a_replay_gives_the_observers_the_recorded_image_whatever_this_process_renders"]),
    ("O04_live_image_before_verification", RF, "            if self.mode == \"replay\":                                   # replay complete, not yet verified", "            if False:                                   # replay complete, not yet verified", [O_LOCK]),
    ("O05_image_beyond_the_recording_passes", RF, "        if i >= len(self.ref):\n            raise self.error(f\"replay: observer image {i} is not in the reference",
     "        if i >= len(self.ref):\n            return data\n        if False:\n            raise self.error(f\"replay: observer image {i} is not in the reference", [O_LOCK, O_MISSING]),
    ("O06_partial_consumption_released", RF, "        if self.mode == \"replay\" and len(self.log) != len(self.ref):\n            raise self.error(f\"replay: {len(self.log)} observer images", "        if False:\n            raise self.error(f\"replay: {len(self.log)} observer images", [O_MISSING]),
    ("O07_observer_channel_of_another_reference", RF, "    if och.mode != \"replay\" or och.seal != ref[\"seal\"]:", "    if och.mode != \"replay\":",
     [O + "test_no_arm_runs_when_the_observer_channel_was_not_reconstructed[an observer channel of another reference]", O_MISSING]),
    ("O08_recorded_images_kept_after_the_boundary", RF, "        self.ref, self.store = [], {}                                   # the boundary", "        pass                                   # the boundary", [O_AFTER]),
    ("O09_recorded_replies_kept_after_the_boundary", RF, "        self.ref = []                                                   # the boundary", "        pass                                                   # the boundary", [O_AFTER]),
    ("O10_live_images_not_counted", RF, "            self.live_after += 1\n            return data", "            return data", [O_AFTER]),
    ("O11_live_policy_calls_not_counted", RF, "            self.live_after += int(q.get(\"op\") == \"act\")\n", "", [O_AFTER]),
    ("O12_store_file_not_bound_to_the_seal", RF, " or hashlib.sha256(p.read_bytes()).hexdigest() != bound.get(\"sha256\"):", ":", [O_CORRUPT]),
    ("O13_stored_image_content_unchecked", RF, "        elif _sha(b) != r[\"sha256\"]:", "        elif False:", [O_CORRUPT]),
    ("O14_record_order_unchecked", RF, "        if r[\"index\"] != i:", "        if False:", [O + "test_reordered_duplicated_missing_and_foreign_records_are_refused_before_any_image_is_served"]),
    ("O15_boundary_with_recorded_data_left_accepted", RF, "        if a.get(\"recorded_left\") != 0:", "        if False:", [O_ROW]),
    ("O16_boundary_with_an_open_channel_accepted", RF, "        if a.get(\"mode\") != \"replay\" or a.get(\"released\") is not True:", "        if False:", [O_ROW]),
    ("O17_row_without_boundary_accounting_accepted", PF, "                and not REF.boundary_problems(x.get(\"boundary\")) and not REF.boundary_problems(x.get(\"after_arms\"))\n", "\n", [O_ROW]),
    ("O18_observer_release_not_required", PF, " and x.get(\"observer_released\") is True\n", "\n", [O_ROW]),
    ("O19_export_without_observer_images", PF, "                if not comp[\"observer_channel\"]:", "                if False:", [O + "test_an_export_that_recorded_no_observer_image_writes_no_reference"]),
    ("O20_first_run_reference_accepted", RF, "    if not isinstance(ref, dict) or ref.get(\"schema\") != SCHEMA:", "    if not isinstance(ref, dict):", [O + "test_the_references_of_the_first_run_are_refused_and_left_untouched"]),
    ("O21_inexact_render_recorded", RF, "                if not np.array_equal(u8.astype(float) / 255.0, c[\"rgb\"]):", "                if False:", [O_HOOK]),
    ("O22_colour_hook_not_restored", RF, "        A.make_backend = mk0\n        W55.Sim55.raw = raw0\n", "        A.make_backend = mk0\n", [O_HOOK]),
    ("O23_cached_look_exchanged_again", RF, "        if fresh:\n            B = state.get(\"backend\")", "        if True:\n            B = state.get(\"backend\")", [O_HOOK]),
    ("O24_store_count_not_sealed", RF, "    if (observer_store or {}).get(\"records\", 0) != len(recs):", "    if False:", [O + "test_the_reference_seals_the_observer_records_and_holds_no_truth_and_no_pixels"]),
    ("O25_observer_records_not_compared", RF, "         \"observer\", \"planner\", \"decision\", \"observer_channel\")", "         \"observer\", \"planner\", \"decision\")",
     [O + "test_no_arm_runs_when_the_observer_channel_was_not_reconstructed[a recorded image of another look]", O_MISSING]),
    ("O26_dirty_boundary_after_the_arms_not_a_stop", PF, "            bad = REF.boundary_problems(out[\"replay\"][\"after_arms\"])\n", "            bad = []\n", [O + "test_recorded_data_available_during_the_arms_stops_the_row[<lambda>0]"]),
]


if __name__ == "__main__":
    MU.MUTANTS = MUTANTS
    res = MU.run(sys.argv[1], sys.argv[2:] or None)
    print(json.dumps({"mutants": len(res), "killed": sum(v["status"] == "killed" for v in res.values()),
                      "killed_incidental": sorted(k for k, v in res.items() if v["status"] == "killed_incidental"),
                      "survived": sorted(k for k, v in res.items() if v["status"] == "survived"),
                      "not_applicable": sorted(k for k, v in res.items() if v["status"] == "not_applicable"), "results": res}, indent=1))
