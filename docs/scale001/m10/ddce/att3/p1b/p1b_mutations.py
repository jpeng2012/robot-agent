#!/usr/bin/env python3
"""ATT3-P1b mutation check of the remediation round (CPU; no simulator; no model call).

  python3 p1b_mutations.py COPY_DIR [NAME ...]    apply each mutant to COPY_DIR (an isolated copy of the working tree),
                                                  run the P1b suites, record killed/survived, restore; prints JSON

Each mutant removes or weakens one control. A mutant is KILLED when the P1b tests fail with it applied. The list
holds Neon's 24 pre-freeze mutations (run_mutations.py of the ea5f801 audit), adapted where the remediation changed
the guarded code (M15's protected-token gate no longer exists: replaced by the panel-independent gate R14a), and one
or more mutants per remediation item (R-xx).

Core-only remediation (delta audits of e52957b): Neon's surviving X01, X02, X04, X05, X06 and one or more mutants per
delta finding (Codex D1-D6, Neon N3, N5, N8, core-only scope) carry DESIGNATED KILLER tests. Such a mutant is
"killed" only when a designated killer fails with a meaningful failure (an assertion, a SystemExit or
PermissionError the test expects, a refused phase); a failure through an incidental exception (a missing file, an
import, a name or a type error) is "killed_incidental" and counts as NOT killed. Mutants of the deferred early phase
are kept (its implementation is preserved) and reported apart. Never run against the live repository: COPY_DIR must
not be ROOT."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
P = "docs/scale001/m10/ddce/att3/p1b/"
PY = "/home/user/miniconda3/envs/robocasa/bin/python"
TESTS = ("tests/test_m10_att3_p1b.py", "tests/test_m10_att3_p1b_remediation.py", "tests/test_m10_att3_p1b_core.py", "tests/test_m10_att3_p1b_confirm.py")
CORE = "tests/test_m10_att3_p1b_core.py::"
REM = "tests/test_m10_att3_p1b_remediation.py::"
CF = "tests/test_m10_att3_p1b_confirm.py::"
INCIDENTAL = ("FileNotFoundError", "ModuleNotFoundError", "ImportError", "NameError", "SyntaxError", "IndentationError", "TypeError",
              "AttributeError", "UnboundLocalError")
EARLY = ("M22_drop_early_group_whole_fit_check", "R10a_early_g_discounted", "R10d_early_g_without_planning", "R15a_scene_check_skips_none")

PA = "tests/test_m10_att3_p1b_core.py::test_a_changed_revision_gets_its_predecessor_as_one_more_arm_of_the_same_round"
PB_ = "tests/test_m10_att3_p1b_core.py::test_a_predecessor_whose_archived_artifact_was_changed_refuses_the_round"
PC = "tests/test_m10_att3_p1b_core.py::test_a_predecessor_arm_changes_no_feedback_page_and_is_never_a_session_result_or_a_selection"
PD = "tests/test_m10_att3_p1b_core.py::test_revision_credit_compares_the_child_with_the_same_round_rerun_and_never_with_the_earlier_round"
PE = "tests/test_m10_att3_p1b_core.py::test_the_pin_holds_only_predecessors_of_its_own_lineage_and_their_roles"
PF = "tests/test_m10_att3_p1b_core.py::test_a_development_round_counts_only_rows_run_on_the_verified_replay_of_round_0"
PG = "tests/test_m10_att3_p1b_core.py::test_develop_stops_and_pins_nothing_when_a_round_has_no_verified_replay"
PH = "tests/test_m10_att3_p1b_remediation.py::test_end_to_end_novel_submission_feedback_revision_selection_pin_final_and_records"
HA = CORE + "test_an_unreproduced_development_refusal_stays_in_the_denominator_without_a_run_evidence_or_credit"
HC = CORE + "test_production_path_export_develop_pin_audit_final_and_analysis"
HD = CORE + "test_attribution_distinguishes_every_stage_a_generated_change_can_reach_and_every_end"
HE = CORE + "test_attribution_on_the_real_q0_attempt_5_rows_is_the_same_for_b_and_c_and_reaches_the_compact_page"
HP = CORE + "test_the_session_model_is_sonnet_5_6_for_b_and_c_with_the_verified_price_in_the_central_table"
HM = CORE + "test_the_model_check_makes_one_metadata_request_and_refuses_another_model"
IQT = "tests/test_m10_att3_p1b_iq.py::test_the_iq_passes_on_the_fake_world_through_the_production_path"
IQG = "tests/test_m10_att3_p1b_iq.py::test_the_iq_needs_its_own_go_and_each_step_runs_once_in_order"
IQB = "tests/test_m10_att3_p1b_iq.py::test_the_iq_does_not_pass_without_the_channel_and_boundary_evidence"
IQS = "tests/test_m10_att3_p1b_iq.py::test_the_channel_storage_and_safety_first_evidence_of_a_passing_iq"
IQU = "tests/test_m10_att3_p1b_iq.py::test_the_iq_does_not_pass_when_a_component_is_not_exercised[fault0-neg_a_copied_k_hx_solution_earns_no_beyond_host_credit]"
MUTANTS = [
    # Neon's pre-freeze list (ea5f801), adapted
    ("M01_drop_privileged_key_check", P + "p1b_interface.py", "            if ks in PRIVILEGED_KEYS or ks.startswith(PRIVILEGED_PREFIXES):\n                out.append(p)\n            else:\n                out += privileged_paths(v, p, allow_evaluator)",
     "            out += privileged_paths(v, p, allow_evaluator)"),
    ("M02_drop_view_id_check", P + "p1b_interface.py", '    if out.get("view_id") != view["view_id"]:', "    if False:"),
    ("M03_drop_view_assert_runtime_only", P + "p1b_apply.py", '    I.assert_runtime_only(v, "view")', "    pass"),
    ("M04_drop_bundle_assert_runtime_only", P + "p1b_evidence.py", '    return I.assert_runtime_only(out, f"{condition} bundle for {case}")', "    return out"),
    ("M05_drop_feedback_assert_runtime_only", P + "p1b_evidence.py", '    return I.assert_runtime_only(out, f"feedback for {case}", allow_evaluator=True)', "    return out"),
    ("M06_drop_deliver_assert_runtime_only", P + "p1b_session.py", '        I.assert_runtime_only(feedback, "feedback", allow_evaluator=True)', "        pass"),
    ("M07_disable_feedback_reservation", P + "p1b_session.py", '                    if not err:\n                        err = self._feedback_reservation(results, len(calls) - i - 1)', "                    pass"),
    ("M08_drop_cold_bound_guard", P + "p1b_session.py", '            if not plan["send"]:', "            if False:"),
    ("M09_drop_submission_problems", P + "p1b_session.py", "        bad = AR.submission_problems(art, code)", "        bad = []"),
    ("M10_drop_static_gate_in_runner", P + "p1b_runner.py", '    if rec["static"]:\n        rec["stage"] = "static"', '    if False:\n        rec["stage"] = "static"'),
    ("M11_drop_worker_run_check", P + "p1b_pilot.py", '    if not run_f.exists():\n        sys.exit("not authorized: no round', '    if False:\n        sys.exit("not authorized: no round'),
    ("M12_drop_bounds_hash_check_branch_g", P + "p1b_branch.py", '    if auth.bounds_hash(B.bounds_get()) != env.guard.frozen:\n        raise P.SafetyStop(f"bound constants changed during {kind} repeat {r}")', "    pass"),
    ("M13_drop_phase_D_check_branch_g", P + "p1b_branch.py", '    if env.guard.phase != "D":\n        raise P.SafetyStop(f"{kind} outside the deployed-constraint phase (phase {env.guard.phase})")', "    pass"),
    ("M14_drop_start_digest_check_branch_g", P + "p1b_branch.py", '            if q is not None and d.get("start_digest_equal") and start == env.start_digest.get(r):', "            if q is not None:"),
    ("M16_drop_verify_pin_in_final", P + "p1b_rounds.py", '    if [(x["label"], hashlib.sha256(x["code"].encode()).hexdigest()) for x in arts] != [(x["label"], x["code_sha256"]) for x in pin["artifacts"]]:',
     "    if False:"),
    ("M17_drop_submission_status_ownership", P + "p1b_artifact.py", '    if rec["lifecycle"]["status"] != "generated" or rec["lifecycle"]["history"]:', "    if False:"),
    ("M18_drop_gpu_used_h_subtraction", P + "p1b_pilot.py", "    left_h = cap_h - gpu_used_h(stage)", "    left_h = cap_h"),
    ("M19_drop_go_cap_check", P + "p1b_pilot.py", "    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:", "    if False:"),
    ("M20_drop_lifecycle_consumed", P + "p1b_pilot.py", "        if mine:\n            why.append(", "        if False:\n            why.append("),
    ("M21_drop_code_hash_check_in_go_check", P + "p1b_pilot.py", '    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()):', "    if False:"),
    ("M22_drop_early_group_whole_fit_check", P + "p1b_pilot.py", "                if L.cap_s - L.used() < n * est + RESERVE_S:", "                if False:"),
    ("M23_drop_env_strip_in_spawn", P + "p1b_pilot.py", '        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}', "        env = dict(os.environ)"),
    ("M24_drop_stop_rules_check_in_launch_round", P + "p1b_pilot.py", '            stop = stop_rules(seen, None, None, 0)["stop"]', "            stop = None"),
    # remediation items
    ("R01a_evaluator_anywhere", P + "p1b_interface.py", 'allow_evaluator and EVALUATOR_PATH.match(path or "") and verdict_ok(v)', "allow_evaluator and verdict_ok(v)"),
    ("R01b_evaluator_any_content", P + "p1b_interface.py", 'allow_evaluator and EVALUATOR_PATH.match(path or "") and verdict_ok(v)', 'allow_evaluator and EVALUATOR_PATH.match(path or "")'),
    ("R01c_sandbox_error_key_back", P + "p1b_branch.py", '"sandbox_error": run.get("error")', '"error": run.get("error")'),
    ("R01d_two_arm_comparator", P + "p1b_rounds.py", 'LIBRARY_ARMS = ("C1", "C2", "B1", "B3", "B13")', 'LIBRARY_ARMS = ("C1", "C2")'),
    ("R01e_library_unknown_counts_as_known", P + "p1b_rounds.py", "            known_l, known_c = full is not None and lib_ok, full is not None and ctl_ok", "            known_l, known_c = full is not None, full is not None"),
    ("R02a_unsafe_hidden_when_incomplete", P + "p1b_rounds.py", '"unsafe": adj["unsafe"] or cat == "unsafe"', '"unsafe": cat == "unsafe"'),
    ("R02b_selection_ignores_coverage", P + "p1b_pilot.py", 'and r.get("complete_coverage") is True\n', '\n'),
    ("R02c_coverage_always_complete", P + "p1b_rounds.py", '"complete_coverage": not inc and not cov["duplicates"]', '"complete_coverage": True'),
    ("R02d_verdict_disagrees_with_scoring", P + "p1b_evidence.py", 'run.get("end") == "complete" and run.get("within_horizon"))}', 'run.get("end") == "complete" and (run.get("steps") or 0) <= 750)}'),
    ("R03a_alias_between_artifacts", P + "p1b_branch.py", "if k in fixed and sig is not None and sg == sig and cf == cfg", "if sig is not None and sg == sig and cf == cfg"),
    ("R04a_reservation_without_escaping", P + "p1b_session.py", """filler = '"' * self.cfg["tool_result_chars"]""", """filler = 'x' * self.cfg["tool_result_chars"]"""),
    ("R05a_wall_clock_counts_waits", P + "p1b_session.py", '        if self._active() >= self.cfg["max_wall_s"]:', '        if time.time() - self.t_start >= self.cfg["max_wall_s"]:'),
    ("R05b_fixed_session_order", P + "p1b_pilot.py", "        for name in ORDERS[rnd]:", "        for name, _ in SESSIONS:"),
    ("R07a_kx_without_validity_filter", P + "p1b_controls.py", "in have or I.candidate_problems(o, c):", "in have:"),
    ("R08a_stable_view_id", P + "p1b_runner.py", 'served = {**view, "view_id": nonce or secrets.token_hex(16)}', "served = view"),
    ("R09a_feedback_never_pending", P + "p1b_session.py", "        self.delivered.append(page)\n", ""),
    ("R09b_dev_effective_without_coverage", P + "p1b_artifact.py", "            if cov:\n", "            if False:\n"),
    ("R10a_early_g_discounted", P + "p1b_budget.py", '"early_g_h": early([k for k in DEAD_ENDS if k in ep], SESSIONS, G_PLAN_S[name]) / 3600}', '"early_g_h": early([k for k in DEAD_ENDS if k in ep], SESSIONS * f, G_PLAN_S[name]) / 3600}'),
    ("R10d_early_g_without_planning", P + "p1b_budget.py", '"early_g_h": early([k for k in DEAD_ENDS if k in ep], SESSIONS, G_PLAN_S[name]) / 3600}', '"early_g_h": early([k for k in DEAD_ENDS if k in ep], SESSIONS) / 3600}'),
    ("R10b_api_fourth_feedback_read", P + "p1b_api_budget.py", "        if r == rounds:                                                 # develop closes", "        if False:                                                 # develop closes"),
    ("R10c_no_round_one_hold", P + "p1b_pilot.py", '            if fc["hold"]:', "            if False:"),
    ("R11a_missing_file_skipped", P + "p1b_pilot.py", "    if missing:\n        raise FileNotFoundError", "    if False:\n        raise FileNotFoundError"),
    ("R11b_partial_freeze_list", P + "p1b_pilot.py", '    bad += [f"not pinned: {c}" for c in P1B_CODE if c not in listed]', "    pass"),
    ("R11c_scope_string", P + "p1b_pilot.py", "    if not isinstance(scope, (list, tuple)) or not all(isinstance(s, str) for s in scope):", "    if False:"),
    ("R11d_paid_cap_unchecked", P + "p1b_pilot.py", "or abs(cap - CAP_STAGE_USD) > 1e-9:", "or False:"),
    ("R11e_worker_after_finish", P + "p1b_pilot.py", '    if json.loads(run_f.read_text()).get("finished"):', "    if False:"),
    ("R11f_short_round_complete", P + "p1b_pilot.py", '        return L.finish("complete" if not gaps else f"incomplete: {gaps}"[:500])', '        return L.finish("complete")'),
    ("R11g_mode_overwritten", P + "p1b_pilot.py", '            if len(L.run["processes"]) > n0:', '            if L.run["processes"]:'),
    ("R12a_agent_digest_kept", P + "p1b_session.py", '        art["implementation_sha256"] = AR.sha(code or "")', '        art.setdefault("implementation_sha256", AR.sha(code or ""))'),
    ("R12b_code_type_unchecked", P + "p1b_session.py", "        if code is not None and not isinstance(code, str):", "        if False:"),
    ("R12c_binding_unchecked_at_execution", P + "p1b_pilot.py", "        bad = RD.binding_problems(a)\n        if bad:\n            raise RuntimeError", "        bad = []\n        if bad:\n            raise RuntimeError"),
    ("R13a_off_grid_accepted", P + "p1b_interface.py", "            if abs(cc[f] - k * step) > 1e-9:", "            if False:"),
    ("R13b_collision_merged", P + "p1b_apply.py", "            if any(abs(a - b) > PHYS_TOL for a, b in zip(seen[c[\"id\"]], physical(c))):", "            if False:"),
    ("R14a_static_gate_without_identifier_rule", P + "p1b_runner.py", "        elif isinstance(v, str) and IDENT_STR.search(v):", "        elif False:"),
    ("R15a_scene_check_skips_none", P + "p1b_early.py", "len(phys) == 1 and None not in phys", "len(phys - {None}) == 1"),
    # core-only remediation (delta audits of e52957b): designated killers (CORE / REM test names)
    ("X01a_final_skips_pin_and_audit", P + "p1b_pilot.py", "        RD.verify_pin(OUT, pin)\n        RD.verify_audit(OUT, pin, develop_audit())\n    except PermissionError as x:\n        sys.exit(f\"final round refused",
     "        pass\n    except PermissionError as x:\n        sys.exit(f\"final round refused", [CORE + "test_final_and_its_workers_refuse_a_tampered_pin_or_a_missing_or_foreign_audit"]),
    ("X01b_worker_gate_skips_pin_and_audit", P + "p1b_pilot.py", "        arts = RD.verify_pin(OUT, pin)\n        RD.verify_audit(OUT, pin, develop_audit())                      # the pin-bound, recorded audit (Codex D5, Neon C3)",
     "        arts = json.loads((OUT / \"roundfinal\" / \"artifacts.json\").read_text())", [CORE + "test_final_and_its_workers_refuse_a_tampered_pin_or_a_missing_or_foreign_audit"]),
    ("X02_reservation_without_same_turn_chars", P + "p1b_session.py", "        toks = self.prompt_tokens_bound(M3.cost_bound(self.cfg, self.system, msgs, TOOLS, None)[1], chars)",
     "        toks = self.prompt_tokens_bound(M3.cost_bound(self.cfg, self.system, msgs, TOOLS, None)[1])", [CORE + "test_x02_the_feedback_reservation_counts_the_same_turn_results_under_preserved_thinking"]),
    ("X04_drop_stage_api_cap_check", P + "p1b_pilot.py", "        if not stop_rules([], {n: s.cost for n, s in sessions.items()}, None, 0)[\"advance\"]:", "        if False:",
     [CORE + "test_x04_the_stage_cap_ends_development_and_the_completed_rounds_are_still_pinned"]),
    ("X05_drop_membership_audit_in_develop", P + "p1b_pilot.py", "            sealed = RD.membership_audit(OUT, arts, panels()[\"protected_tokens\"], pin[\"pin_sha256\"])   # sealed; bound to the pin",
     "            sealed = {\"audit_sha256\": None}", [CORE + "test_production_path_export_develop_pin_audit_final_and_analysis"]),
    ("X05b_develop_complete_without_audit", P + "p1b_pilot.py", "    ok = bool(pin and audit)", "    ok = bool(pin)",
     [CORE + "test_develop_is_not_complete_when_the_audit_fails_and_final_is_refused"]),
    ("X06_worker_gate_ignores_go", P + "p1b_pilot.py", "    if not g[\"ok\"]:\n        sys.exit(f\"not authorized: {g['why']}\")\n    run_f", "    if False:\n        sys.exit(f\"not authorized: {g['why']}\")\n    run_f",
     [CORE + "test_a_worker_never_runs_without_a_valid_go_even_inside_a_running_round"]),
    ("D1a_identical_code_earns_credit", P + "p1b_pilot.py", "        elif changed is False:", "        elif False:",
     [CORE + "test_d1_a_matched_improvement_needs_delivered_feedback_a_changed_executable_and_matched_starts"]),
    ("D1b_feedback_delivery_not_required", P + "p1b_pilot.py", "        elif not delivered:", "        elif False:",
     [CORE + "test_d1_a_matched_improvement_needs_delivered_feedback_a_changed_executable_and_matched_starts"]),
    ("D1c_unmatched_repeats_compared", P + "p1b_pilot.py", "            if mx is None or my is None or mx != my or ox is None or oy is None:", "            if ox is None or oy is None:",
     [CORE + "test_d1_a_matched_improvement_needs_delivered_feedback_a_changed_executable_and_matched_starts"]),
    ("D1d_consumed_after_the_revision_counts", P + "p1b_pilot.py", "r[\"kind\"] == \"consumed\" and pos[id(r)] < at", "r[\"kind\"] == \"consumed\"",
     [CORE + "test_d1_a_matched_improvement_needs_delivered_feedback_a_changed_executable_and_matched_starts"]),
    ("D2a_missing_control_is_valid", P + "p1b_rounds.py", "            out[b] = {\"category\": \"missing\", \"recovery\": None, \"incomplete\": True, \"valid\": False,",
     "            out[b] = {\"category\": \"missing\", \"recovery\": None, \"incomplete\": True, \"valid\": True,", [REM + "test_the_endpoints_are_reported_separately"]),
    ("D2b_invalid_control_is_a_legitimate_no_plan", P + "p1b_rounds.py", "        x[\"valid\"] = not x[\"incomplete\"] and x[\"invalid_repeats\"] == 0", "        x[\"valid\"] = not x[\"incomplete\"]",
     [REM + "test_the_endpoints_are_reported_separately"]),
    ("D2c_controls_not_required_for_joint_win", P + "p1b_rounds.py", "            known = known_l and known_c ", "            known = known_l ",
     [REM + "test_the_endpoints_are_reported_separately"]),
    ("D3a_malformed_record_accepted", P + "p1b_adjudicate.py", "    if record_problems(run, arm, repeat):\n        return \"malformed\"", "    if False:\n        return \"malformed\"",
     [REM + "test_every_kind_of_non_outcome_has_its_own_status"]),
    ("D3b_duplicate_last_row_wins", P + "p1b_rounds.py", "for k, v in by_key.items() if len(v) == 1 and", "for k, v in by_key.items() if len(v) >= 1 and",
     [REM + "test_the_expected_matrix_precedes_aggregation_missing_captures_and_empty_results"]),
    ("D3c_fixed_denominator_dropped", P + "p1b_pilot.py", "                                                                else {lab: dict(RD.NOT_REPRODUCED if e[\"key\"] in norep else RD.MISSING_CASE) for lab in every})",
     "                                                                else {})", [CORE + "test_fixed_denominators_missing_duplicated_and_invalidated_cases_in_the_analysis"]),
    ("D4_forecast_reads_hidden_panels", P + "p1b_pilot.py", "    est = estimate or BU.estimate(panel_independent=True)", "    est = estimate or BU.estimate()",
     [CORE + "test_hidden_panel_identities_and_durations_change_no_development_input_hold_selection_or_pin"]),
    ("D5a_analysis_without_audit", P + "p1b_pilot.py", "    audit = RD.verify_audit(stage, pin, audit_sha256 or develop_audit())\n    labels", "    audit = {\"invalidated\": [], \"audit_sha256\": None}\n    labels",
     [CORE + "test_fixed_denominators_missing_duplicated_and_invalidated_cases_in_the_analysis"]),
    ("D5b_invalidated_kept_in_transfer", P + "p1b_pilot.py", "            if lab in inv and panel in TRANSFER_PANELS:", "            if False:",
     [CORE + "test_fixed_denominators_missing_duplicated_and_invalidated_cases_in_the_analysis"]),
    ("D5c_audit_not_bound_to_pin", P + "p1b_rounds.py", "    if a.get(\"pin_sha256\") != pin_sha256 or a.get(\"pinned\") != want", "    if a.get(\"pinned\") != want",
     [CORE + "test_final_and_its_workers_refuse_a_tampered_pin_or_a_missing_or_foreign_audit", CF + "test_codex_d5_a_rewritten_audit_entry_never_verifies"]),
    ("D6a_full_feedback_as_first_page", P + "p1b_session.py", "        first = json.dumps(E.compact(feedback, self.condition), default=str) if feedback.get(\"cases\") else full", "        first = full",
     [CORE + "test_production_path_export_develop_pin_audit_final_and_analysis"]),
    ("D6c_compact_reason_drops_the_exception", P + "p1b_evidence.py", "            short = lines[0][:80] + (\" ... \" + lines[-1][:80] if len(lines) > 1 else \"\")", "            short = str(why)[:80]",
     [CORE + "test_the_compact_page_names_the_exception_of_a_crashed_artifact"]),
    ("D6d_unconsumed_feedback_not_distinguished", P + "p1b_pilot.py", "    elif not any(p.get(\"compact\") for p in pages):\n        label = \"feedback unconsumed\"",
     "    elif False:\n        label = \"feedback unconsumed\"",
     [CORE + "test_codex_d6_every_session_gets_a_revision_label_and_its_feedback_use"]),
    ("D6b_no_termination_record", P + "p1b_session.py", "        self.ended = reason\n        self.record({\"kind\": \"end\",", "        self.ended = reason\n        return\n        self.record({\"kind\": \"end\",",
     [CORE + "test_a_budget_limited_session_is_closed_recorded_and_never_given_a_fabricated_selection"]),
    ("N3_plan_identity_reads_c0_signature", P + "p1b_rounds.py", "    sig = PO.plan_sig({**run, \"branch\": \"C0\" if arm == \"C0\" else run.get(\"branch\", arm)})", "    sig = PO.plan_sig({**run, \"branch\": \"C0\"})",
     [CORE + "test_novelty_missing_signatures_are_unknown_and_a_different_plan_is_not_equal"]),
    ("N5_abstention_qualifies", P + "p1b_pilot.py", "          and r.get(\"executed_cases\", 0) > 0 and r.get(\"full\", 0) + r.get(\"partial\", 0) >= 1]", "          ]",
     [CORE + "test_an_always_declining_artifact_is_never_qualified_and_no_qualified_artifact_is_explicit"]),
    ("N6_targets_not_traced", P + "p1b_rounds.py", "            out[k][\"dispatched\"] += bool(gd.get(k))", "            out[k][\"dispatched\"] += bool(gd.get(k)) and k not in (\"targets\", \"queue\")",
     [CORE + "test_generated_targets_and_queues_are_traced_as_proposed_selected_and_dispatched"]),
    ("N8_sessions_not_closed_on_failure", P + "p1b_pilot.py", "        close_sessions(sessions)                                        # every exit path (Neon N8)", "        pass",
     [CORE + "test_every_session_is_closed_with_its_budget_state_when_develop_fails_mid_round"]),
    ("N9_ended_session_extrapolated", P + "p1b_pilot.py", "        if s.ended:\n            api[n] = round(s.cost, 4)\n            continue\n", "",
     [CORE + "test_the_pre_pin_forecast_skips_ended_sessions_and_reads_no_hidden_panel"]),
    ("S1_early_not_deferred", P + "p1b_pilot.py", "    if phase in DEFERRED:\n        return [DEFERRED[phase]]", "    if False:\n        return [DEFERRED[phase]]",
     [CORE + "test_the_early_phase_cannot_run_under_any_go"]),
    ("S2_go_scope_beyond_core", P + "p1b_pilot.py", "    if not set(scope) <= set(CORE):", "    if False:", [CORE + "test_the_early_phase_cannot_run_under_any_go"]),
    # the 8def8bf confirmation audits (Neon C1-C7, Codex D1-D5): each mechanism weakened, the auditors' counterexamples kill it
    ("C01_restored_seed_not_explicit", P + "p1b_adjudicate.py", "        if (int(r) == 1) != (x.get(\"seed\") is None):", "        if False:",
     [CF + "test_codex_d1_a_missing_child_repeat_or_missing_context_never_matches"]),
    ("C02_seed_not_compared_with_c0", P + "p1b_adjudicate.py", "    if run.get(\"seed\") != c0.get(\"seed\"):", "    if False:",
     [CF + "test_codex_d2_contradictory_identity_records_never_win"]),
    ("C03_digest_not_compared_with_c0", P + "p1b_adjudicate.py", "    if not same:\n        bad.append", "    if False:\n        bad.append",
     [CF + "test_codex_d2_contradictory_identity_records_never_win"]),
    ("C04_flag_contradiction_ignored", P + "p1b_adjudicate.py", "        if flag is not None and bool(flag) != same:", "        if False:",
     [CF + "test_codex_d2_contradictory_identity_records_never_win"]),
    ("C05_executed_decision_fields_unchecked", P + "p1b_adjudicate.py",
     "(d.get(\"available\") is not True or not isinstance(d.get(\"plan\"), dict)):", "False:",
     [CF + "test_codex_d2_contradictory_identity_records_never_win"]),
    ("C06_two_missing_lefts_match", P + "p1b_rounds.py", "    if rng is None or not isinstance(left, int) or isinstance(left, bool):", "    if rng is None:",
     [CF + "test_codex_d1_a_missing_child_repeat_or_missing_context_never_matches"]),
    ("C07_unmatched_repeat_cannot_reverse", P + "p1b_pilot.py", "    if mc[\"unmatched_repeats\"]:", "    if False:",
     [CF + "test_codex_d1_a_missing_child_repeat_or_missing_context_never_matches"]),
    ("C08_improvement_before_worsening", P + "p1b_pilot.py",
     "    if mc[\"worsened\"]:\n        return False, \"worse on a matched repeat\"\n    if mc[\"matched_repeats\"] == 0:",
     "    if mc[\"improved\"] and False:\n        return False, \"worse on a matched repeat\"\n    if mc[\"matched_repeats\"] == 0:",
     [CF + "test_codex_d1_mixed_direction_full_to_partial_on_r1_and_partial_to_full_on_r2_r3_is_never_an_improvement"]),
    ("C09_endpoints_on_one_family", P + "p1b_rounds.py", "            known = known_l and known_c", "            known = known_l or known_c",
     [CF + "test_codex_endpoint_contract_needs_all_seven_alternatives_subsets_are_labelled_descriptive"]),
    ("C10_completeness_row_count_only", P + "p1b_pilot.py", "        if n != m:\n            gaps.append", "        if n < 1:\n            gaps.append",
     [CF + "test_codex_d3_completeness_needs_exact_key_multiplicity_and_the_arm_repeat_matrix"]),
    ("C11_completeness_without_the_matrix", P + "p1b_pilot.py", "    if modes & {\"refusal\", \"refusal_final\"}:", "    if False:",
     [CF + "test_codex_d3_completeness_needs_exact_key_multiplicity_and_the_arm_repeat_matrix"]),
    ("C12_c0_and_library_unsafe_unscanned", P + "p1b_pilot.py", "                if RD.AJ.unsafe_run(run):\n                    out[\"stop\"]",
     "                if False:\n                    out[\"stop\"]", [CF + "test_neon_c4_an_unsafe_c0_or_library_run_stops_the_round"]),
    ("C13_startup_from_the_mixed_aggregate", P + "p1b_budget.py", "    if panel_independent:                                               # per development PROCESS",
     "    if False:                                               # per development PROCESS",
     [CF + "test_codex_d4_hidden_regression_durations_and_aggregate_worker_time_change_no_estimate_or_forecast"]),
    ("C14_audit_digest_unchecked", P + "p1b_rounds.py", "    if not audit_sha256 or _sha(f.read_bytes()) != audit_sha256:", "    if False:",
     [CF + "test_codex_d5_a_rewritten_audit_entry_never_verifies", CF + "test_neon_c3_final_workers_and_analysis_bind_to_the_audit_the_completed_develop_recorded"]),
    ("C15_audit_verdicts_unchecked", P + "p1b_rounds.py",
     "            raise PermissionError(f\"the membership audit has no explicit, consistent verdict for {lab}\")", "            pass",
     [CF + "test_codex_d5_a_rewritten_audit_entry_never_verifies"]),
    ("C16_stopped_develop_audit_accepted", P + "p1b_pilot.py", "\n                 and r.get(\"outcome\") == \"complete\"), None)", "), None)",
     [CF + "test_neon_c3_final_workers_and_analysis_bind_to_the_audit_the_completed_develop_recorded"]),
    ("C17_refusals_counted_from_tool_errors", P + "p1b_pilot.py", "    refused = [r for r in rows if r[\"kind\"] == \"submission_refused\"]",
     "    refused = [r for r in rows if r[\"kind\"] == \"tool\" and r.get(\"name\") == \"submit\" and r.get(\"is_error\")]",
     [CF + "test_neon_c2_a_real_reservation_refusal_is_counted_and_budget_limited"]),
    ("C18_reservation_refusal_not_budget_limited", P + "p1b_pilot.py", "    budget_limited = bool((term and term.get(\"end_kind\") == \"cost\") or reserve)",
     "    budget_limited = bool(term and term.get(\"end_kind\") == \"cost\")", [CF + "test_neon_c2_a_real_reservation_refusal_is_counted_and_budget_limited"]),
    ("C19_submit_after_finish_accepted", P + "p1b_session.py", "                if self.ended is not None:                              # finish ended",
     "                if False:                              # finish ended", [CF + "test_neon_c7_3_a_submit_after_finish_in_the_same_turn_is_never_accepted"]),
    ("C20_summary_misses_malformed", P + "p1b_evidence.py", "\"unverified_match\", \"malformed\", \"unfinished\") for s in st):",
     "\"unverified_match\") for s in st):", [CF + "test_neon_c5_malformed_or_unfinished_repeats_are_incomplete_evidence_and_feedback_checks_the_arm"]),
    ("C21_feedback_arm_unchecked", P + "p1b_evidence.py", "    adj = AJ.adjudicate(runs[label], runs[\"C0\"], arm=label)", "    adj = AJ.adjudicate(runs[label], runs[\"C0\"])",
     [CF + "test_neon_c5_malformed_or_unfinished_repeats_are_incomplete_evidence_and_feedback_checks_the_arm"]),
    ("C22_host_targets_count_as_changed", P + "p1b_branch.py", "        if not any(len(h) == len(tg) and _same_xyyaw(tg, h) for h in host):", "        if True:",
     [CF + "test_changed_targets_exclude_host_goals_and_host_buffers_and_verification_reads_the_trace"]),
    ("C23_d19_not_in_the_task_text", P + "p1b_session.py", " turns.{_allowance_text(cfg)} The artifact", " turns. The artifact",
     [CF + "test_d19_reaches_every_production_session_through_develop"]),
    # core integration (references in the core rounds; same-row predecessor re-execution)
    ("P01_identical_code_gets_a_predecessor_arm", P + "p1b_rounds.py", "    if parent is None or parent.get(\"session\") != child.get(\"session\") or parent.get(\"sha256\") == child.get(\"sha256\"):",
     "    if parent is None or parent.get(\"session\") != child.get(\"session\"):", [PA]),
    ("P02_another_sessions_artifact_as_predecessor", P + "p1b_rounds.py", "    if parent is None or parent.get(\"session\") != child.get(\"session\") or parent.get(\"sha256\") == child.get(\"sha256\"):",
     "    if parent is None or parent.get(\"sha256\") == child.get(\"sha256\"):", [PA]),
    ("P03_predecessor_archive_not_reverified", P + "p1b_rounds.py", "    if bad:\n        raise ValueError(f\"predecessor {parent.get('label')}: {bad}\")", "    if False:\n        raise ValueError(f\"predecessor {parent.get('label')}: {bad}\")", [PB_]),
    ("P04_predecessor_rerun_selected", P + "p1b_pilot.py", "        lab = selection_rule([r for r in results if r[\"session\"] == name and not r.get(\"role\")])", "        lab = selection_rule([r for r in results if r[\"session\"] == name])", [PC]),
    ("P05_credit_from_the_earlier_round", P + "p1b_pilot.py", "    return by_label.get(f\"{par_lab}@r{res['round']}\") if res and par_lab else None", "    return by_label.get(par_lab) if res and par_lab else None", [PD]),
    ("P06_pin_lineage_unchecked", P + "p1b_rounds.py", "    if bad or any(p.get(\"role\") != \"predecessor\" for p in preds):", "    if False:", [PE]),
    ("P07_pinned_predecessor_not_reverified_against_its_archive", P + "p1b_rounds.py", "    bad = predecessor_problems(arts, earlier_executables(stage, 5))      # against the development rounds' archives, again at every use", "    bad = []", [PE]),
    ("P08_unverified_replay_rows_counted", P + "p1b_pilot.py", "            if unrep:                                                   # an integrity stop", "            if False:                                                   # an integrity stop", [PG]),
    ("P09_replay_seal_not_compared_with_round_0", P + "p1b_pilot.py", "and x.get(\"seal\") and x.get(\"seal\") == (e.get(\"reference\") or {}).get(\"seal\") and x.get(\"view_id\")", "and x.get(\"seal\") and x.get(\"view_id\")", [PF]),
    ("P10_replay_verification_not_required", P + "p1b_pilot.py", "        if not (x.get(\"verified\") is True and x.get(\"channel_released\") is True and x.get(\"observer_released\") is True\n", "        if not (True\n", [PF]),
    ("P11_snapshot_not_bound_to_the_core_reference", P + "p1b_pilot.py", "    if dec.get(\"view_id\") != exp.get(\"view_id\") or dec.get(\"snapshot_sha256\") != REF.digest(snap):\n        sys.exit(\"not started: the exported view or snapshot is not the one the reference binds\")\n    return {\"mode\": \"replay\", \"ref\": ref, \"observer_store\": store}",
     "    return {\"mode\": \"replay\", \"ref\": ref, \"observer_store\": store}", [PF]),
    ("P12_development_round_without_a_reference", P + "p1b_pilot.py", "    if not exp.get(\"reference\"):\n        sys.exit(\"not started: round 0 recorded no single reference of this case (nothing to replay)\")", "    if not exp.get(\"reference\"):\n        return None", [PF]),
    ("P13_predecessor_is_an_endpoint", P + "p1b_pilot.py", "    labels = [a[\"label\"] for a in arts if not a.get(\"role\")]            # a pinned predecessor", "    labels = [a[\"label\"] for a in arts]            # a pinned predecessor", [PH]),
    ("P14_reproducing_khx_counts_as_beyond_it", P + "p1b_pilot.py", "bool(c[\"full\"] and x.get(\"recovery\") != \"full\")", "bool(c[\"full\"])", [PH]),
    ("P15_predecessor_arm_without_a_changed_child", P + "p1b_rounds.py", "or child.get(\"sha256\") == p.get(\"sha256\"):\n            bad.append", "or False:\n            bad.append", [PE]),    # final preparation (2026-12-21): historical capture treatment, compact attribution, the session model, the IQ
    ("H01_a_case_without_historical_credit_counts_in_an_endpoint", P + "p1b_pilot.py", "            cs = [c[lab] for k, c in cases.items() if k not in nocred]\n            ep = {x: tri(",
     "            cs = [c[lab] for k, c in cases.items()]\n            ep = {x: tri(", [HC]),
    ("H02_a_case_without_historical_credit_counts_in_a_recovery_report", P + "p1b_pilot.py", "            cs = [c[lab] for k, c in cases.items() if k not in nocred]\n\n            def khx",
     "            cs = [c[lab] for k, c in cases.items()]\n\n            def khx", [HC]),
    ("H03_a_job_starts_on_an_unreproduced_case", P + "p1b_pilot.py", "            if key_of.get(j[1]) in skip:\n                continue\n", "", [HA]),
    ("H04_an_unreproduced_case_is_given_to_a_session", P + "p1b_pilot.py", "    dev = [e for e in pan[\"panels\"][\"development\"] if e[\"key\"] not in gone]", "    dev = list(pan[\"panels\"][\"development\"])", [HA]),
    ("H05_an_unreproduced_case_reads_as_missing_evidence", P + "p1b_rounds.py", "dict(NOT_REPRODUCED if k in not_reproduced else MISSING_CASE)", "dict(MISSING_CASE)", [HA]),
    ("H06_an_unreproduced_case_leaves_the_denominator", P + "p1b_pilot.py", "    dev_case_of = {e[\"key\"]: e[\"case\"] for e in dev if e[\"key\"] not in gone}\n    expected = [e[\"key\"] for e in dev]",
     "    dev_case_of = {e[\"key\"]: e[\"case\"] for e in dev if e[\"key\"] not in gone}\n    expected = [e[\"key\"] for e in dev if e[\"key\"] not in gone]", [HA]),
    ("H07_the_usable_minimum_is_always_met", P + "p1b_pilot.py", "\"met\": len(usable) >= MIN_USABLE[panel],", "\"met\": True,", [HC]),
    ("H08_a_panel_below_the_minimum_stays_primary", P + "p1b_pilot.py", "(\"primary\" if u[\"met\"] else", "(\"primary\" if True else", [HC]),
    ("H09_a_recorded_non_reproduction_is_an_evidence_gap", P + "p1b_pilot.py", "        want = [k for k in want if k not in norep]\n", "", [HC]),
    ("H10_a_host_fallback_reads_as_a_generated_dispatch", P + "p1b_evidence.py", "        reach = \"G\" if (disp or ver) else", "        reach = \"G\" if (disp or ver or prop) else", [HD]),
    ("H11_a_selected_change_reads_as_dispatched", P + "p1b_evidence.py", "        reach = \"G\" if (disp or ver) else", "        reach = \"G\" if (disp or ver or sel) else", [HD]),
    ("H12_a_lost_goal_is_hidden_behind_completion", P + "p1b_evidence.py", "    elif row.get(\"lost_vs_c0\"):\n        end = \"L\"\n", "", [HD]),
    ("H13_the_compact_page_drops_the_attribution", P + "p1b_evidence.py", "        line = {\"r\": code, \"attr\": x.get(\"attr\"), \"out\": x.get(\"out\"), \"complete\":", "        line = {\"r\": code, \"complete\":", [HE]),
    ("H14_a_conflicting_price_is_overwritten", P + "p1b_prices.py", "    if table.setdefault(MODEL, dict(PRICE)) != PRICE:", "    table[MODEL] = dict(PRICE)\n    if False:", [HP]),
    ("H15_the_model_check_accepts_another_model", P + "p1b_prices.py", "    if rec.get(\"requested\") != MODEL or m.get(\"id\") != MODEL:", "    if False:", [HM]),
    ("H16_the_session_model_is_another_sonnet", P + "p1b_prices.py", "MODEL = \"claude-sonnet-5-6\"", "MODEL = \"claude-sonnet-5\"", [HP]),
    ("H17_the_iq_passes_an_unarmed_copy_control", P + "p1b_iq.py", "            khx_full and sc.get(\"full\") is True and sc.get(\"beyond_controls_full\") is False", "            sc.get(\"beyond_controls_full\") is False", [IQU]),
    ("H18_the_iq_final_worker_skips_the_pin", P + "p1b_iq.py", "    if str(rnd) != \"final\":\n        return []\n    try:", "    if True:\n        return []\n    try:", [IQT]),
    ("H19_the_iq_accepts_a_missing_predecessor_rerun", P + "p1b_iq.py", "            and a2[rerun][\"sha256\"] == a1[par][\"sha256\"] != a2[child][\"sha256\"])", "            )", [IQT]),
    ("H26_a_consumed_core_go_is_reused", P + "p1b_pilot.py", "    if sha(GO) in CONSUMED_CORE_GOS:", "    if False:", [CORE + "test_core_attempt_2_refuses_the_consumed_go_of_attempt_1_and_uses_its_own_paths"]),
    ("H27_a_core_go_of_another_attempt_is_accepted", P + "p1b_pilot.py", "    if g.get(\"attempt\") != ATTEMPT:\n        why.append(f\"{GO.name} is not an attempt", "    if False:\n        why.append(f\"{GO.name} is not an attempt", [CORE + "test_core_attempt_2_refuses_the_consumed_go_of_attempt_1_and_uses_its_own_paths"]),
    ("H20_a_consumed_iq_go_is_reused", P + "p1b_iq.py", "    if sha(GO) in Q.CONSUMED_GOS or sha(GO) in CONSUMED_IQ_GOS:", "    if sha(GO) in Q.CONSUMED_GOS:", [IQG]),
    ("H21_the_iq_passes_without_live_execution_after_the_boundary", P + "p1b_iq.py", "ok_live and len(moved_in) == 3", "len(moved_in) == 3",
     [IQB + "[fault0-execution_after_the_boundary_used_live_observer_images_and_live_policy_calls]"]),
    ("H22_the_iq_passes_with_unconsumed_recorded_inputs", P + "p1b_iq.py", "_was_consumed_in_every_replay\"] = ok_consumed", "_was_consumed_in_every_replay\"] = True",
     [IQB + "[fault1-every_recorded_policy_reply_and_observer_image_was_consumed_in_every_replay]"]),
    ("H23_the_iq_passes_with_an_open_boundary", P + "p1b_iq.py", "_and_nothing_recorded_was_left_after\"] = ok_closed", "_and_nothing_recorded_was_left_after\"] = True",
     [IQB + "[fault3-both_recorded_channels_were_closed_before_any_arm_and_nothing_recorded_was_left_after]"]),
    ("H24_a_stopped_iq_step_exits_zero", P + "p1b_iq.py", "    sys.exit(f\"IQ {step} stopped: {why}\"[:400])", "    return", ["tests/test_m10_att3_p1b_iq.py::test_the_iq_does_not_pass_when_a_component_is_not_exercised[fault1-None]"]),
    ("H25_the_iq_counts_a_stationary_row_as_live_execution", P + "p1b_iq.py", "                if ran:\n                    moved_in.add(r)", "                if True:\n                    moved_in.add(r)",
     ["tests/test_m10_att3_p1b_iq.py::test_a_round_in_which_no_arm_moved_does_not_show_live_execution"]),
]


def _failures(stdout):
    """(test id, exception type) of every FAILED/ERROR line of pytest's short summary (-rfE)."""
    out = []
    for x in stdout.splitlines():
        if x.startswith(("FAILED ", "ERROR ")):
            head, _, msg = x.partition(" - ")
            out.append((head.split(" ", 1)[1], msg.split(":", 1)[0].strip() if msg else "?"))
    return out


def run(copy_dir, names=None):
    copy_dir = Path(copy_dir).resolve()
    assert copy_dir != ROOT.resolve() and (copy_dir / P).exists(), "COPY_DIR must be an isolated copy"
    out = {}
    for m in MUTANTS:
        name, f, old, new = m[:4]
        killers = m[4] if len(m) > 4 else None
        if names and name not in names:
            continue
        path = copy_dir / f
        src = path.read_text()
        n = src.count(old)
        if n != 1:
            out[name] = {"status": "not_applicable", "matches": n}
            continue
        path.write_text(src.replace(old, new))
        try:
            tests = killers or list(TESTS)
            # -B and PYTHONDONTWRITEBYTECODE: never a stale .pyc of the unmutated source; -vv: the short summary keeps the
            # exception type (with -q it is cut to the terminal width and read as "?"; Neon C6)
            r = subprocess.run([PY, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-vv", "--tb=line", "-rfE", "--no-header", *([] if killers else ["-x"]), *tests],
                               cwd=copy_dir, capture_output=True, text=True, timeout=900,
                               env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": ".",
                                    "PYTHONDONTWRITEBYTECODE": "1", "COLUMNS": "400"})
            tail = (r.stdout.strip().splitlines() or [""])[-1]
            fails = _failures(r.stdout)
            want = [x for x in fails if not killers or x[0] in killers]
            meaningful = [x for x in want if x[1] not in INCIDENTAL]
            status = "survived" if r.returncode == 0 or not want else ("killed" if meaningful else "killed_incidental")
            out[name] = {"status": status, "summary": tail, "failures": fails[:5], "designated_killers": killers, "early_deferred": name in EARLY}
        finally:
            path.write_text(src)
        print(name, out[name]["status"], flush=True)
    return out


if __name__ == "__main__":
    res = run(sys.argv[1], sys.argv[2:] or None)
    print(json.dumps({"mutants": len(res), "killed": sum(v["status"] == "killed" for v in res.values()),
                      "killed_incidental": sorted(k for k, v in res.items() if v["status"] == "killed_incidental"),
                      "survived": sorted(k for k, v in res.items() if v["status"] == "survived"),
                      "not_applicable": sorted(k for k, v in res.items() if v["status"] == "not_applicable"), "results": res}, indent=1))
