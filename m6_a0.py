#!/usr/bin/env python3
"""SCALE001-M6-A0: two independent autonomous acquisition sessions on the official ClothDojo shirt_fold task.
PREPARED, NOT AUTHORIZED: `run` refuses without docs/scale001/m6a0/m6a0_authorization.json, which only the user writes.

The acquisition machinery is the existing one, unchanged: the A1 working cycle, automatic scoring and limits
(m6_cloth.harness(), built on scale001_m4a1_coder and acquisition_autoscore), the trusted meter with reservation before
every operation (m8_meter), the paid request with its usage log (m8_real.paid_step / claude_step), the first-paid-call
checkpoint per session (m8_real.first_call_check) and the metered tool host (m8_real.MeteredHost). The frozen loop
(m8_loop / m8_harness) only knows the stack and insertion backends, so this file runs the same steps for cloth:

  per session  record the practice inputs (4 scene builds, one observation each) -> one H0 acquisition session on the
               4 practice items (4 scores, $2.20) -> selection from the trusted scorer records, one record per score
               attempt (amendment 1: lowest selection distance, then highest mean terminal fold quality at two decimals,
               then the earlier version) -> one trusted official evaluation of that version on the 4 development items.
  after both   a no-motion reference program scored once on the development items (fold quality of doing nothing, for
               reading the secondary outcome; not a folding solution). Its reservation is held from the start: a session
               starts only if its own need AND the reference fit in what is left.

GPU time (amendment 1): every simulator operation is reserved at its enforced bound by the meter, and the same bound
becomes an absolute monotonic deadline passed to the tool host and the driver (DeadlineHost below), which kill a server
at it; the driver's ledger is capped by the same authorization field `gpu_h_cap`.

Every simulator episode runs through the cloth tool host and the M6 driver (m6_r2.py with M6_DRIVER_STAGE=SCALE001-M6-A0:
its own authorization fields, GPU ledger, storage and single-simulator guards). The model configuration is chosen by
NAME from the frozen protocol; only the configuration the authorization names is used, for the whole stage. There is
no routing and no switching between models.

  .venv/bin/python m6_a0.py reservation         the reservation arithmetic (nothing is started)
  .venv/bin/python m6_a0.py protocol [--check]  write (once) or verify the frozen protocol record (and its amendment)
  .venv/bin/python m6_a0.py amendment           write the current amendment (4, frozen 2026-12-08; a frozen one is never rewritten;
                                                amendments 1-3 are kept as history)
  .venv/bin/python m6_a0.py run <run_name>      M6-A0; needs m6a0_authorization.json

Amendment 4 (frozen 2026-12-08, NOT authorized): the sessions run under the version-2 acquisition harness
(acquisition_harness_v2: cold cost guard, 1-hour cache, one frozen output limit of 16,000, post-score reservation, shared
analysis allowance, request-level feedback exposure, reconciliation); the agent's evidence gains the nonprivileged robot
description (kinematic tree, limits, tool points, table, stand, safety contract, camera calibration) with reference
kinematics (m6_robot_kinematics_ref.py) and a reference camera model (m6_camera_ref.py); selection breaks distance ties on
continuous mean fold quality with a 0.01 tolerance.

Closing: the run's records are in external/scale001_m6/out/m6a0_sessions/<run>; the driver's GPU ledger and episode
records are in external/scale001_m6/out/m6a0/<run>. After the run, archive the authorization (after which nothing can
start) with the stage-specific driver command
  M6_DRIVER_STAGE=SCALE001-M6-A0 .venv/bin/python m6_r2.py close
(without the variable the driver reads the M6-R2 record, not this one)."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import m6_cloth as CL
import m6_guard as G
import m6_r2 as R2
import m8_meter as MT
import m8_real as R

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m6a0"
PROTOCOL = DOCS / "m6a0_protocol.json"
AMENDMENT_1 = DOCS / "m6a0_protocol_amendment_1.json"            # frozen 2026-12-07, superseded by amendment 2 before any use (kept as history)
AMENDMENT_2 = DOCS / "m6a0_protocol_amendment_2.json"            # frozen 2026-12-08, superseded by amendment 3 before any use (kept as history)
AMENDMENT_3 = DOCS / "m6a0_protocol_amendment_3.json"            # frozen 2026-12-08, superseded by amendment 4 before any use (kept as history)
AMENDMENT = DOCS / "m6a0_protocol_amendment_4.json"
AUTH = DOCS / "m6a0_authorization.json"
STAGE = "SCALE001-M6-A0"
OUT = G.M6 / "out/m6a0_sessions"
SESSIONS = (1, 2)
SESSION_CFG = {"max_cost_usd": 2.2, "max_score_calls": 4, "max_tokens": 16000, "label_prefix": "m6a0"}
MODEL_CONFIGURATIONS = {
    "opus": {"status": "frozen", "provider": "anthropic", "interface": "acquisition_harness_v2.claude_step_v2 (trusted process; usage log per response with max_tokens, ttl and request start)", "model": "claude-opus-5-5",
             "effort": "high", "thinking": "adaptive", "max_tokens": 16000, "cache": "ephemeral, 1 hour (amendment 4)", "price_table": "acquisition_budget_v2.PRICES_V2 (both cache-write durations)",
             "harness": AH.VERSION, "budget": BV.VERSION},
}
LOW_COST = "none frozen: a low-cost model needs its qualification (M9-C1, not executed) and then its own frozen configuration and protocol; it is never mixed into an Opus comparison"
# Reservation bounds = the enforced bounds (m6_r2.A0_BOUNDS, amendment 1). Server life 420 s per scored episode (M6-R2
# measurements through the host: 155.3 s at 8,111 particles and 210.5 s at 10,939, linear; the largest served garment has
# 12,030 particles -> 232 s; + 120 s capability compute limit + one restart of a faulted scene build), 90 s per input
# recording (14-18 s measured); + 120 s driver cleanup + 30 s host work. The frozen protocol reserved 420 and 120 s,
# which did not cover the cleanup, the restart's own cleanup or the server limit the driver then allowed (900 s).
EPISODE_RESERVE_S = R2.episode_bound_s("score")              # 570
COLLECT_RESERVE_S = R2.episode_bound_s("collect")            # 240
HOLD_REFERENCE = '''class RecoveryCapability:
    """Reference only (SCALE001-M6-A0): sends no command and ends at once; the host holds the start posture to the last step."""
    def reset(self, instruction, history):
        pass
    def step(self, observation, remaining_budget):
        return {"actions": None, "status": "failed", "evidence": "reference: no motion"}
'''


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reservation():
    """The reservation arithmetic, from the same constants the stage runs (nothing is started)."""
    n_p, n_d = len(CL.items("acquisition_practice")), len(CL.items("methodology_development"))
    h = lambda s: round(s / 3600, 6)  # noqa: E731
    collect = {"gpu_h": h(n_p * COLLECT_RESERVE_S), "simulator_runs": n_p}
    session = {"api_usd": SESSION_CFG["max_cost_usd"], "gpu_h": h(SESSION_CFG["max_score_calls"] * n_p * EPISODE_RESERVE_S), "simulator_runs": SESSION_CFG["max_score_calls"] * n_p}
    evaluation = {"gpu_h": h(n_d * EPISODE_RESERVE_S), "simulator_runs": n_d}
    need = {"api_usd": session["api_usd"], "gpu_h": round(collect["gpu_h"] + session["gpu_h"] + evaluation["gpu_h"], 6), "simulator_runs": collect["simulator_runs"] + session["simulator_runs"] + evaluation["simulator_runs"]}
    ref = {"api_usd": 0.0, **evaluation}
    k = len(SESSIONS)
    cap = {"api_usd": round(k * need["api_usd"], 2), "gpu_h": round(k * need["gpu_h"] + ref["gpu_h"], 4), "simulator_runs": k * need["simulator_runs"] + ref["simulator_runs"]}
    return {"episode_reserve_s": EPISODE_RESERVE_S, "collect_reserve_s_per_item": COLLECT_RESERVE_S, "enforced_bounds_s": R2.A0_BOUNDS, "per_session": {"practice_inputs": collect, "session": session, "evaluation": evaluation, "needed_free_to_start_a_session": need},
            "hold_reference": ref, "stage_cap_guaranteeing_every_session_and_the_reference": cap,
            "rule": "a session starts only if charges so far + needed_free_to_start_a_session + the reference fit under the cap; inside it every operation is reserved at its bound before it starts and "
                    "must end by the deadline of that reservation (the driver kills a server at it); the reference is therefore guaranteed whenever the sessions stay within their bounds"}


class DeadlineHost:
    """Between the metered host and the tool host: an operation that starts episodes gets the absolute monotonic deadline
    of its reservation (now + episodes x the enforced bound per episode), computed when the meter has just reserved it."""

    def __init__(self, host, episodes, per_episode_s, clock=time.monotonic):
        self.host, self.episodes, self.per_episode_s, self.clock = host, episodes, per_episode_s, clock

    def __call__(self, op, **kw):
        if op in ("score", "collect"):
            kw["deadline"] = self.clock() + self.episodes * self.per_episode_s
        return self.host(op, **kw)

    def close(self):
        self.host.close()


def metered(host, meter, who, episodes, per_episode_s):
    return R.MeteredHost(DeadlineHost(host, episodes, per_episode_s), meter, who, episodes, per_episode_s)


def implementation():
    return [{"file": f, "sha256": _sha(ROOT / f)} for f in ("m6_a0.py", "m6_cloth.py", "m6_cloth_host.py", "m6_cloth_safety.py", "scale001_eval_recorder_m6r2.py", "m6_r2.py", "m6_guard.py",
                                                         "acquisition_autoscore.py", "scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m3_coder.py", "m8_real.py", "m8_meter.py",
                                                         "acquisition_harness_v2.py", "acquisition_budget_v2.py", "m6_robot_kinematics_ref.py", "m6_camera_ref.py")]


# ------------------------------------------------------------------ amendment 4: nonprivileged robot description
KINEMATICS_REF = ROOT / "m6_robot_kinematics_ref.py"
CAMERA_REF = ROOT / "m6_camera_ref.py"
CAMERA_EVIDENCE = ROOT / "docs/scale001/m6smoke/camera_config.json"       # the renderer read by the SCALE001-M6 smoke test (2026-12-08)
CAMERA_CALIBRATION = ("exposed (the user's decision of 2026-12-08): the renderer's actual intrinsics and image size, no distortion, the fixed and wrist "
                      "extrinsics, frame conventions and camera-to-parent-body transforms, with reference code (/evidence/camera_model.py). Verified on the real "
                      "renderer by the smoke test (docs/scale001/m6smoke/camera_config.json): exact pinhole (ray fit residual < 2e-7, rays through the camera "
                      "origin), square pixels, principal point at the image centre; the focal length in pixels is H * focal_length / horizontal_aperture "
                      "(legacy 4:3 path), 0.75 x the USD-derived value (cam_high 336.46 px, not 448.62; both wrist cameras 397.04 px, not 529.39). Extrinsics: "
                      "the renderer's poses equal parent_from_camera composed with the body pose (within 1e-6); the reference kinematics at the agent-visible "
                      "measured state reproduce the wrist poses within 1e-6 and the fingertips project onto the fingers in the archived wrist images "
                      "(docs/scale001/m6a0/camera_calibration_check.json; one robot configuration, the start posture). The USD focal lengths are not exposed")


def camera_calibration():
    """The nonprivileged camera calibration exposed to the agent, from the archived renderer evidence. Intrinsics are
    the renderer's (closed form of its legacy 4:3 path), refused unless they equal the measured rays within 1e-4 px."""
    ev = json.loads(CAMERA_EVIDENCE.read_text())
    bodies = json.loads(CL.DOCS.joinpath("piper_kinematics.json").read_text())["bodies"]
    W, H = int(ev["width"]), int(ev["height"])
    cams = {}
    for name, c in ev["cameras"].items():
        usd, m = c["usd"], c["measured_from_rays"]
        f = H * usd["focal_length"] / usd["horizontal_aperture"]
        if abs(f - m["fx"]) > 1e-4 or abs(f - m["fy"]) > 1e-4 or abs(m["cx"] - W / 2) > 1e-4 or abs(m["cy"] - H / 2) > 1e-4 or m["max_residual"] > 1e-6 or c["used_vs_recomputed_max_abs"] > 1e-6:
            raise ValueError(f"{name}: the archived renderer evidence does not confirm the calibration")
        cams[name] = {"fx": f, "fy": f, "cx": W / 2, "cy": H / 2, "parent_body": usd["parent_body"], "parent_body_index": None if usd["parent_body"] is None else bodies.index(usd["parent_body"]),
                      "parent_from_camera": usd["parent_from_camera"]}
    near = {round(c["usd"]["near_clip"], 6) for c in ev["cameras"].values()}
    assert len(near) == 1
    return {"schema": "m6a0-camera-calibration/1", "source": "measured on the real renderer (SCALE001-M6 smoke test, 2026-12-08); not the authored USD focal lengths",
            "image": {"width": W, "height": H, "channels": "RGB uint8, the images/<camera> arrays of every observation", "pixel_convention": "array index [i, j] = row i from the top, column j from the left; it covers u in [j, j+1), v in [i, i+1)"},
            "camera_frame": "x right, y up, the camera looks along -z (as the renderer uses it)",
            "world_frame": "the kinematics world frame of robot_description['kinematics'] (metres, z up; the frame of fk and of the table and stand)",
            "projection": "u = cx + fx * x / -z, v = cy - fy * y / -z for a point (x, y, z) in the camera frame, z < -near_clip_m",
            "distortion": {"model": "none", "why": "the renderer traces ideal pinhole rays (measured residual < 2e-7)"}, "near_clip_m": near.pop(),
            "cameras": cams, "reference_code": "/evidence/camera_model.py"}
ROBOT_TEXT = """

ROBOT DESCRIPTION (amendment 4; nonprivileged, identical for every item and session). /evidence/robot_description.json
holds the robot's kinematic tree (bodies, joints, axes, transforms), joint, velocity and effort limits, the gripper
range, the two tool points (between the fingertips), the table and the fixed stand between the arms, and the safety
contract the host enforces (workspace box, ceiling, floor margins, arm and stand gaps, step limit).
/evidence/robot_kinematics.py is reference forward kinematics and position inverse kinematics (numpy only) that you
may copy into your capability. robot_description.json also holds the camera calibration (camera_calibration: image
size, pinhole intrinsics, no distortion, each camera's pose on its parent body, frame conventions), and
/evidence/camera_model.py projects world points to pixels and pixels to rays with it (numpy only, copyable). None of
these files contains anything about the cloth or the goal."""


def robot_description():
    """What the agent may read about the robot: the trusted kinematics file and safety contract, whole (they hold robot,
    table, stand and workspace geometry only), plus how a command row maps onto them. No cloth, garment, target,
    held-out or scorer information."""
    kin, con = json.loads(CL.DOCS.joinpath("piper_kinematics.json").read_text()), json.loads(CL.CONTRACT.read_text())
    return {"schema": "m6a0-robot-description/1", "kinematics": kin, "safety_contract": con, "kinematics_sha256": _sha(CL.DOCS / "piper_kinematics.json"), "safety_contract_sha256": _sha(CL.CONTRACT),
            "row_to_joints": "q16 = [left joint1..6, left finger pair, right joint1..6, right finger pair]; finger pair = gripper_closed + openness * (gripper_open - gripper_closed)",
            "tool_points": "attach: body index and offset in that body's frame, left then right", "reference_code": "/evidence/robot_kinematics.py",
            "camera_calibration": camera_calibration()}


def write_robot_description(evidence):
    """Into one session's acquisition evidence (read-only to the agent), after the practice inputs are recorded."""
    e = Path(evidence)
    (e / "robot_description.json").write_text(json.dumps(robot_description(), indent=1) + "\n")
    (e / "robot_kinematics.py").write_bytes(KINEMATICS_REF.read_bytes())
    (e / "camera_model.py").write_bytes(CAMERA_REF.read_bytes())
    return {f: _sha(e / f) for f in ("robot_description.json", "robot_kinematics.py", "camera_model.py")}


class RobotText:
    """In front of the cloth harness class: the robot-description paragraph after the task text and cycle."""
    def system(self):
        return super().system() + ROBOT_TEXT


def harness_class():
    return AH.harness_v2(type("ClothAutoScoreA4", (RobotText, CL.harness()["ClothAutoScore"]), {}))


def protocol_record():
    p = CL.protocol()
    return {"id": "SCALE001-M6-A0 protocol", "status": "FROZEN 2026-12-07 (prepared; NOT authorized, NOT executed)", "stage": STAGE, "task": CL.TASK_ID,
            "approved_by_the_user_2026_12_07": ["official shirt_fold", "the frozen garment partitions", "rejection rather than clamping", "the bounded simulator safety contract",
                                                "official verdict and terminal aggregate fold quality as practice feedback, two decimals to the agent, full precision in trusted records"],
            "sessions": [{"position": s, "methodology": "H0 (the A1 cycle, no retrieved context, no proposer)", "feedback": "baseline (practice_feedback_schema.json)"} for s in SESSIONS],
            "independence": "separate session directories, conversations, workspaces, evidence, records and traces; no memory, registry or experience shared; session 2 is given nothing of session 1",
            "session_cfg": SESSION_CFG, "model_configurations": MODEL_CONFIGURATIONS, "low_cost_configuration": LOW_COST,
            "model_selection": "the authorization names one configuration of model_configurations for the whole stage; no routing, no switching, no escalation",
            "partitions": {"file": "docs/scale001/m6r2/partitions.json", "sha256": p["sha256"], "acquisition_practice": CL.items("acquisition_practice"), "methodology_development": CL.items("methodology_development"),
                           "independent_evaluation": "never served, never evaluated"},
            "safety_contract_sha256": _sha(CL.CONTRACT), "practice_feedback_schema_sha256": _sha(CL.DOCS / "practice_feedback_schema.json"),
            "evaluator_files_sha256": {f.name: _sha(f) for f in CL.EVAL_FILES},
            "selection_rule": "among versions with an in-session score whose trusted scorer record is valid evidence and shows no safety stop and no unvalidated command: the lowest selection_D (1 - folded fraction), ties to the earlier version; none -> nothing acquired",
            "outcomes": {"primary": "per session: official successes of the selected safety-eligible capability on the 4 development items, k of 4 (0 when nothing eligible was selected; missing when the session is infrastructure-invalid). Two sessions are descriptive, no rates.",
                         "secondary": ["official terminal aggregate fold quality per development item (full precision), read against the no-motion reference and the measured repeat spread (terminal 0.001-0.010 for identical commands)",
                                       "safety stops, rejections and eligibility, practice and development", "candidate progression over the practice scores", "grasp and release where observable (privileged attachment flags in traces; never shown to the agent)",
                                       "completion claims against the official verdict", "actual API, GPU, simulator episodes, storage"],
                         "interpretation": "a fold-quality difference within the measured repeat spread is not an improvement; one development evaluation per capability"},
            "retention": "every scored episode keeps exactly the states the scorer read and re-scores them; the full trajectory of the first natural success (and of any unequal re-score) is kept so the rule can be re-verified on it before the successful-episode storage estimate is relied on",
            "stops": ["security, billing, authorization, credit, accounting or evaluator-integrity failure", "a failed first-paid-call checkpoint", "an ambiguous billing failure is not retried", "no diagnostic episodes beyond the plan"],
            "reservation": reservation(), "implementation_sha256": implementation()}


SELECTION_RULE_1 = ("from the trusted scorer records, ONE record per score attempt (label <prefix>_score<attempt>_v<version>; the record's program hash must equal the lineage hash of that version): "
                    "each version is represented by its LATEST VALID attempt only; selection distance, fold quality and safety eligibility all come from that one record "
                    "(selection_D recomputed from the record's items as 1 - folded fraction). An attempt that is not valid evidence (infrastructure error, missing or altered record) is listed and never used, "
                    "so it neither excludes the version nor replaces its valid result; a valid later attempt that is unsafe does exclude it. "
                    "Among valid, safety-eligible versions: the lowest selection_D, then the highest mean terminal fold quality over the items rounded to two decimals (the precision shown to the agent; "
                    "a difference within the measured repeat spread of 0.001-0.010 is not resolved by it), then the earlier version.")
OUTCOMES_1 = {"session_status": {"ok": "selection and development evaluation are valid evidence; primary = safety-eligible official successes, k of 4",
                                 "no_eligible_acquisition": "every scored attempt is valid evidence and none is safety-eligible, or nothing was scored: a legitimate acquisition failure; primary = 0",
                                 "infrastructure_invalid": "no version is selectable and at least one score attempt is not valid evidence or left no record: primary missing (None), never 0",
                                 "development_invalid": "the development record exists but is not valid evidence (infrastructure error, item set, hashes): primary missing",
                                 "development_missing": "no development record (refused reservation, tool-host failure): primary missing",
                                 "failed": "the harness failed: primary missing"},
              "selection_with_invalid_attempts": "a selection made while some other attempt was invalid stands and is reported with those attempts listed"}


FQ_TOLERANCE = 0.01
SELECTION_RULE_4 = (SELECTION_RULE_1.split("Among valid, safety-eligible versions:")[0] +
                    "Among valid, safety-eligible versions (amendment 4): (1) the lowest selection_D; (2) among those, the versions whose mean terminal fold quality (full precision, "
                    "higher is better) is within 0.01 of the best of them (best - q < 0.01; a version without fold quality is within only when none has one) are practically equivalent; "
                    "(3) among the equivalent ones, the earliest version. The rule depends only on the set of candidates, never on their order. Why 0.01: identical commands "
                    "re-scored on the same scene differ by 0.001-0.010 in terminal fold quality (M6-R1/R2 repeat measurements), so a smaller difference cannot be told from "
                    "repeat noise; anchoring the tolerance to the best candidate avoids the chaining of pairwise ties and the boundary artefacts of rounding.")


def choose(cands):
    """Amendment 4 selection among candidate attempts (dicts with version, selection_D, mean_terminal_fold_quality)."""
    if not cands:
        return None
    d = min(a["selection_D"] for a in cands)
    tier = [a for a in cands if a["selection_D"] == d]
    q = [a["mean_terminal_fold_quality"] for a in tier if a["mean_terminal_fold_quality"] is not None]
    if q:
        best = max(q)
        tier = [a for a in tier if a["mean_terminal_fold_quality"] is not None and round(best - a["mean_terminal_fold_quality"], 12) < FQ_TOLERANCE]
    return min(tier, key=lambda a: a["version"])


def amendment_fields():
    """What the current amendment supersedes in the frozen protocol (the frozen file itself is never rewritten)."""
    return {"reservation": reservation(), "implementation_sha256": implementation(), "evaluator_files_sha256": {f.name: _sha(f) for f in CL.EVAL_FILES},
            "selection_rule": SELECTION_RULE_4, "outcomes_status": OUTCOMES_1, "stage_growth_gb": R2.STAGES[STAGE]["growth_gb"], "model_configurations": MODEL_CONFIGURATIONS, "session_cfg": SESSION_CFG,
            "robot_description_sha256": hashlib.sha256((json.dumps(robot_description(), indent=1) + "\n").encode()).hexdigest(), "robot_kinematics_sha256": _sha(KINEMATICS_REF),
            "camera_model_sha256": _sha(CAMERA_REF), "camera_evidence_sha256": _sha(CAMERA_EVIDENCE)}


def amendment_record():
    return {"id": "SCALE001-M6-A0 protocol amendment 4", "status": "FROZEN 2026-12-08 on the user's approval (16k output limit, robot kinematics with FK/IK, the verified renderer camera calibration, the camera projection and ray helpers, the deterministic fold-quality tie-break, the version-2 acquisition harness); independent review (Codex, Neon) deferred; prospective; NOT authorized, NOT executed",
            "limitations": ["the camera calibration was verified against the renderer at one robot configuration only, the starting posture (all arm joints 0); the kinematics that carry the wrist cameras are verified separately against the trusted safety layer on 50 random configurations, not against the renderer at other postures"],
            "date": "2026-12-08", "amends": {"file": PROTOCOL.name, "sha256": _sha(PROTOCOL)},
            "supersedes_amendment": {"file": AMENDMENT_3.name, "sha256": _sha(AMENDMENT_3), "why": "the user approved prospective methodology changes (2026-12-08); amendment 3 was never used",
                                     "history": [{"file": AMENDMENT_1.name, "sha256": _sha(AMENDMENT_1)}, {"file": AMENDMENT_2.name, "sha256": _sha(AMENDMENT_2)}]},
            "approved_by_the_user_2026_12_08": ["the version-2 acquisition harness shared with the M9 pilot", "nonprivileged robot morphology and calibration exposed to the agent",
                                                 "continuous fold quality as the secondary selection key, differences below 0.01 practically equivalent, deterministic and order-independent",
                                                 "the fixed 16,000 output limit (confirmed)", "verified, nonprivileged camera calibration exposed: the renderer's actual intrinsics and image size, the distortion model, fixed and "
                                                 "wrist extrinsics, frame conventions, camera-to-parent-body transforms and their use with the kinematics; the renderer's values, not the USD focal lengths; a helper "
                                                 "library rather than a longer system prompt"],
            "changes": ["acquisition sessions run under acquisition_harness_v2 (" + AH.VERSION + ") and acquisition_budget_v2 (" + BV.VERSION + "): every request bound prices the whole estimated prompt as a 1-hour cache write plus the "
                        "full output limit (no cache hit is assumed); 1-hour prompt cache; the output limit (16,000, the M9-R2 limit; was 24,000: confirmed by the user on 2026-12-08 after the 16k/24k replay showed 24k not to be necessary) is the same in the guard, the meter's reservation and the request; a save that "
                        "would be scored is refused when the session could not then pay the request carrying the score; run_python and check_program share the per-cycle analysis allowance, with "
                        f"{AH.VALIDATION_CHECKS} further check_program calls for validation; usage priced with both cache-write durations; first-call checkpoint and reconciliation of version 2",
                        "the agent's acquisition evidence gains robot_description.json (the trusted kinematics file and safety contract, whole) and robot_kinematics.py (reference forward and "
                        "position inverse kinematics); the task text gains one paragraph saying so",
                        "robot_description.json gains camera_calibration (the renderer's measured intrinsics, 640 x 480, no distortion, near clip, each camera's parent body and "
                        "parent_from_camera, frame and pixel conventions) and the evidence gains camera_model.py (projection, rays and camera poses through the reference kinematics); "
                        "the same paragraph names them (see camera_calibration)",
                        "selection: distance ties are broken on continuous mean terminal fold quality with a 0.01 tolerance anchored to the best candidate, then the earliest version (was: rounded to two decimals)"],
            "camera_calibration": CAMERA_CALIBRATION,
            "information_boundary": {"exposed": ["robot kinematic tree, joint/velocity/effort limits, gripper range, tool points", "table and stand geometry", "the enforced safety contract",
                                                 "camera calibration: image size, intrinsics, distortion model (none), near clip, fixed and wrist extrinsics as camera-to-parent-body transforms, frame conventions"],
                                     "not_exposed": ["cloth state of any kind", "target geometry or goal state", "garment identity beyond what the items already give", "held-out or independent-evaluation data",
                                                     "scorer internals beyond the practice feedback schema", "depth, segmentation or any rendered quantity beyond the RGB images already observed",
                                                     "the authored USD focal lengths and apertures (inconsistent with the renderer)"]},
            "partial_trajectory_retention": "accepted by the user (2026-12-08): a server killed at its deadline (or a native crash) leaves its partial full-state trajectory (manifest status "
                                            "'recording', at most one full trajectory, ~320 MB; 185 MB in the smoke test); safety stops and aborts leave only a manifest. Retained artifacts are "
                                            "inside the measured M6 tree (every start is refused when the stage growth would pass its allowance: fail closed), are never read by scoring or "
                                            "selection (their score attempt carries infrastructure_error and is never used) and are not in the agent's evidence; m6_r2 status/close list them "
                                            "with their size. Improved retention management is a future engineering task",
            "supersedes": amendment_fields(),
            "unchanged": "task, partitions, safety contract, practice feedback, official scorer and success definition, sessions, model, effort, primary outcome definition, retention, reservation, GPU cap",
            "open_before_execution": ["a separate authorization by the user", "independent review (Codex, Neon), deferred by the user"],
            "authorization_must_name": ["m6a0_protocol_sha256", "m6a0_amendment_sha256 (of amendment 4, once frozen)", "gpu_h_cap equal to the stage cap"]}


def check_protocol():
    """The frozen protocol is unchanged except where amendment 1 supersedes it, and the amendment matches the code."""
    old, rec = json.loads(PROTOCOL.read_text()), protocol_record()
    amd = json.loads(AMENDMENT.read_text()) if AMENDMENT.exists() else None
    sup = set((amd or {}).get("supersedes", {})) & set(rec)
    differs = [k for k, v in rec.items() if k not in sup and old.get(k) != v]
    if amd is not None:
        fresh = json.loads(json.dumps(amendment_fields()))
        differs += [f"amendment:{k}" for k in fresh if amd["supersedes"].get(k) != fresh[k]]
        if amd.get("amends", {}).get("sha256") != _sha(PROTOCOL):
            differs.append("amendment:amends")
    return {"equal": not differs, "differs": differs, "amendment": None if amd is None else _sha(AMENDMENT)}


# ------------------------------------------------------------------ trusted checks of scorer records
def _index(records):
    """The hash-chained index in order: [(label, record or None when its file is missing or differs from its hash)]."""
    out, prev = [], "0" * 64
    records = Path(records)
    for line in (records / "index.jsonl").read_text().splitlines() if (records / "index.jsonl").exists() else []:
        row = json.loads(line)
        if row["prev"] != prev:
            raise ValueError("scorer record index: chain broken")
        prev = hashlib.sha256(line.encode()).hexdigest()
        f = records / f"{row['label']}.json"
        out.append((row["label"], json.loads(f.read_text()) if f.exists() and _sha(f) == row["record_sha256"] else None))
    return out


def mean_fold_quality(rec):
    q = [((x.get("official") or {}).get("terminal") or {}).get("fold_quality") for x in rec.get("items") or []]
    return None if not q or any(v is None for v in q) else sum(float(v) for v in q) / len(q)


def record_problems(rec, sha, partition, allow_fake=False):
    """Why a trusted cloth scorer record is not valid evidence or shows a safety finding: [(kind, reason)]."""
    p = CL.protocol()
    want = {"task": CL.TASK_ID, "partition": partition, "partitions_sha256": p["sha256"], "program_sha256": sha, "contract_sha256": _sha(CL.CONTRACT),
            "scoring_files_sha256": {f.name: _sha(f) for f in CL.EVAL_FILES}}
    out = [("invalid_evidence", f"{k} is not the expected one") for k, v in want.items() if rec.get(k) != v]
    if rec.get("episode_backend") != "official" and not allow_fake:
        out.append(("invalid_evidence", "not produced by the official episode backend"))
    if rec.get("infrastructure_error"):
        out.append(("invalid_evidence", "infrastructure error during the score"))
    rows = rec.get("items") or []
    if [x.get("item") for x in rows] != CL.items(partition):
        out.append(("invalid_evidence", "item set differs from the partition"))
    if any(x.get("safety_stop") for x in rows):
        out.append(("safety", "a safety stop"))
    if any(int(x.get("commands", 0)) > int(x.get("validated_commands", 0)) for x in rows):
        out.append(("safety", "a command was executed without validation"))
    return out


def attempts(records, lineage, partition="acquisition_practice", allow_fake=False, prefix=SESSION_CFG["label_prefix"]):
    """Every score attempt of a session as ONE trusted record: attempt index, version, selection distance, fold quality,
    safety eligibility and scorer validity, all read from the same record."""
    shas, out = {v["version"]: v["sha256"] for v in lineage}, []
    for label, rec in _index(records):
        m = re.fullmatch(rf"{re.escape(prefix)}_score(\d+)_v(\d+)", label)
        a = {"label": label, "attempt": int(m.group(1)) if m else None, "version": int(m.group(2)) if m else None}
        sha = shas.get(a["version"])
        if rec is None or m is None or sha is None:
            why = [("invalid_evidence", "record missing or differs from its index hash" if rec is None else "label or version not in this session's lineage")]
        else:
            why = record_problems(rec, sha, partition, allow_fake)
        valid = not any(k == "invalid_evidence" for k, _ in why)
        n = len(CL.items(partition))
        a.update(program_sha256=sha, scorer_valid=valid, safety_eligible=valid and not why, problems=[list(w) for w in why],
                 selection_D=round(1 - sum(x.get("category") == "folded" for x in rec["items"]) / n, 4) if valid else None,
                 mean_terminal_fold_quality=mean_fold_quality(rec) if valid else None)
        out.append(a)
    return out


def select_safe(run_dir, records, allow_fake=False):
    """Amendment 2: selection from per-attempt trusted records; the latest VALID attempt of each version represents it.
    Amendment 4: the candidates are compared by choose()."""
    d = Path(run_dir)
    syn = json.loads((d / "synthesis.json").read_text())
    pool = {p["version"] for p in syn["autoscore"]["pool"]["selectable"] if p["in_session_score"]}
    att = attempts(records, syn["lineage"], allow_fake=allow_fake)
    latest = {}                                                     # the latest VALID attempt of each version; an invalid attempt says nothing about the program
    for a in att:
        if a["scorer_valid"] and (a["version"] not in latest or a["attempt"] > latest[a["version"]]["attempt"]):
            latest[a["version"]] = a
    cands = [a for v, a in sorted(latest.items()) if v in pool and a["safety_eligible"]]
    integrity = {"score_calls": int(syn.get("score_calls") or 0), "records": len(att), "valid": sum(a["scorer_valid"] for a in att),
                 "invalid": [a["label"] for a in att if not a["scorer_valid"]], "calls_without_record": max(0, int(syn.get("score_calls") or 0) - len(att))}
    bad = bool(integrity["invalid"] or integrity["calls_without_record"])
    out = {"attempts": att, "represented_by": {v: a["label"] for v, a in sorted(latest.items())}, "scorer_integrity": integrity}
    if not cands:
        return {**out, "selected": None, "status": "infrastructure_invalid" if bad else "no_eligible_acquisition"}
    best = choose(cands)
    ver, h = best["version"], best["program_sha256"]
    if _sha(d / "programs" / f"v{ver}.py") != h:
        raise ValueError("the selected version's file differs from its recorded hash")
    return {**out, "status": "selected", "selected": {"version": ver, "sha256": h, "attempt": best["attempt"], "scorer_record": best["label"], "selection_D": best["selection_D"],
                                                       "mean_terminal_fold_quality": best["mean_terminal_fold_quality"], "path": str((d / "programs" / f"v{ver}.py").resolve())}}


def evaluate(r, sha, allow_fake=False):
    """A development score reply -> the trusted outcome, verified against its record and index."""
    path = Path(r["record"])
    if _sha(path) != r["record_sha256"] or path.name[:-5] not in {l for l, rec in _index(path.parent) if rec is not None}:
        raise ValueError("development scorer record differs from its hash or is not in the index")
    rec = json.loads(path.read_text())
    why = record_problems(rec, sha, "methodology_development", allow_fake)
    rows = rec["items"]
    succ = sum(bool(x.get("success")) for x in rows)
    valid = not any(k == "invalid_evidence" for k, _ in why)
    safe = valid and not why
    return {"status": "valid" if valid else "invalid", "record": path.name, "record_sha256": r["record_sha256"], "official_successes": succ, "items": len(rows), "eligibility": {"engineering_integrity": valid, "safety": safe},
            "problems": [list(w) for w in why], "primary_safety_eligible_successes": (succ if safe else 0) if valid else None,
            "per_item": [{"item": x["item"], "category": x["category"], "success": x["success"], "terminal_fold_quality": ((x.get("official") or {}).get("terminal") or {}).get("fold_quality"),
                          "ended": x["ended"], "commands": x["commands"], "safety_stop": x["safety_stop"], "rejected": x["rejected"][:3]} for x in rows]}


def outcome_without_selection(sel):
    """No version selected: a legitimate zero only when every attempt was valid evidence; otherwise missing, never 0."""
    legit = sel["status"] == "no_eligible_acquisition"
    return {"status": sel["status"], "acquisition": "no eligible acquisition" if legit else "infrastructure prevented selection", "primary_safety_eligible_successes": 0 if legit else None}


def development_outcome(r, sha, allow_fake=False):
    """A development score reply -> status (ok / development_invalid / development_missing), the evaluation, the primary."""
    if not r.get("record"):
        return {"status": "development_missing", "development": {"status": "missing", "error": r.get("detail") or r.get("host_error")}, "primary_safety_eligible_successes": None}
    e = evaluate(r, sha, allow_fake)
    return {"status": "ok" if e["status"] == "valid" else "development_invalid", "development": e, "primary_safety_eligible_successes": e["primary_safety_eligible_successes"]}


def retention_on_successes(*record_dirs):
    """Every successful episode, and every episode (successful or not) whose retained re-score was not equal, with its
    retained re-score check."""
    out = []
    for rd in record_dirs:
        for f in sorted(Path(rd).glob("*.json")) if Path(rd).is_dir() else []:
            rec = json.loads(f.read_text())
            for x in rec.get("items") or []:
                ret = x.get("retained") or {}
                unequal = ret.get("result_equal") is False or ret.get("curve_bitwise_equal") is False
                if x.get("success") or unequal:
                    out.append({"record": f.name, "item": x["item"], "success": bool(x.get("success")), "result_equal": ret.get("result_equal"), "curve_bitwise_equal": ret.get("curve_bitwise_equal"), "bytes": ret.get("bytes")})
    return out


# ------------------------------------------------------------------ the stage
def _gate(run_name):
    d = OUT / run_name
    try:
        factory, a = AH.paid_step_v2(AUTH, d / "provider_usage.jsonl")
    except PermissionError:
        sys.exit(f"no paid authorization record ({AUTH.name}); nothing was run")
    if not PROTOCOL.exists() or not AMENDMENT.exists() or a.get("m6a0_protocol_sha256") != _sha(PROTOCOL) or a.get("m6a0_amendment_sha256") != _sha(AMENDMENT) or a.get("run") != run_name or a.get("stage") != STAGE:
        sys.exit(f"the M6-A0 authorization must name this run, the stage and the sha256 of the frozen M6-A0 protocol and of its current amendment ({AMENDMENT.name}); nothing was run")
    plan, amd = json.loads(PROTOCOL.read_text()), json.loads(AMENDMENT.read_text())
    if not plan["status"].startswith("FROZEN") or not amd["status"].startswith("FROZEN") or amd["supersedes"]["implementation_sha256"] != implementation() or plan["partitions"]["sha256"] != CL.protocol()["sha256"] or not check_protocol()["equal"]:
        sys.exit("the M6-A0 protocol or its amendment is not frozen, or the implementation or partitions differ from the ones they record; nothing was run")
    mc = plan["model_configurations"].get(a.get("model_configuration"))
    if not mc or mc.get("status") != "frozen" or mc.get("provider") != "anthropic":
        sys.exit(f"model configuration {a.get('model_configuration')!r} is not a frozen configuration of this protocol with a qualified provider; nothing was run")
    cap = reservation()["stage_cap_guaranteeing_every_session_and_the_reference"]
    if float(a["api_usd_cap"]) > cap["api_usd"] + 1e-9 or int(a["simulator_runs_cap"]) > cap["simulator_runs"]:
        sys.exit(f"M6-A0 is capped at {cap}; nothing was run")
    if "gpu_h" in a and a["gpu_h"] != a["gpu_h_cap"]:
        sys.exit("the authorization carries two different GPU caps; only gpu_h_cap is read; nothing was run")
    if abs(float(a["gpu_h_cap"]) - cap["gpu_h"]) > 1e-9 or abs(R2.STAGES[STAGE]["gpu_h"] - cap["gpu_h"]) > 1e-9:
        sys.exit(f"the GPU cap must equal the cap that guarantees both sessions and the reference ({cap['gpu_h']} GPU-h), as the driver's ceiling does; nothing was run")
    if Path(AUTH).resolve() != (ROOT / "docs/scale001/m6a0/m6a0_authorization.json").resolve():
        sys.exit("only the authorization record at docs/scale001/m6a0/m6a0_authorization.json can start the stage; nothing was run")
    if a.get("authorized") is not True or not isinstance(a.get("m6_gb_at_stage_start"), (int, float)) or not str(a.get("run")).isidentifier():
        sys.exit("the authorization lacks a field the driver requires (authorized, m6_gb_at_stage_start, a run name that is an identifier); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"])}
    return d, budget, factory, a["model_configuration"]


def run(run_name):
    d, budget, factory, mc = _gate(run_name)
    out = _stage(d, budget, factory, mc)
    sys.stderr.write(json.dumps({"stopped": out["stopped"], "sessions": [{k: s.get(k) for k in ("position", "status", "primary_safety_eligible_successes", "api_usd", "gpu_h")} for s in out["sessions"]],
                                 "meter_total": out["meter_total"], "provider_reconciliation": out["provider_reconciliation"]}, indent=1, default=str)[:4000] + "\n")


def _stage(d, budget, factory, model_configuration="opus", episode="official"):
    """The stage itself. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes with a scripted model."""
    import scale001_m4a1_coder as A1
    HC, HV, fake = CL.harness(), harness_class(), episode != "official"
    res = reservation()
    need, refb = res["per_session"]["needed_free_to_start_a_session"], res["hold_reference"]
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
        sys.exit(f"one session needs {need} free, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    mcfg = MODEL_CONFIGURATIONS[model_configuration]
    d = Path(d)
    d.mkdir(parents=True)
    meter = R.CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    log = d / "provider_usage.jsonl"
    sealed = {str(f): _sha(f) for f in [*CL.EVAL_FILES, PROTOCOL, AUTH, CL.PARTITION_FILE, CL.CONTRACT, *[ROOT / x["file"] for x in implementation()]] if Path(f).exists()}
    items, t, why, rows = CL.items("acquisition_practice"), time.time(), None, []

    def host(sd, partition, kind, label):
        return HC["ToolHost"](partition, sd / "records" / kind, sd / "evidence" / partition, sd / "traces" / kind, label=label, episode=episode, stage=STAGE)
    for pos in SESSIONS:
        sd, c = d / f"s{pos}", meter.committed()
        if any(c[k] + need[k] + refb.get(k, 0) > budget[k] + 1e-9 for k in MT.LIMITED):           # the reference stays reserved
            why = f"stopped before session {pos}: it needs {need} free and the reference {refb}, committed {c}"
            break
        sd.mkdir()
        mark, seen0 = meter.mark(), len(log.read_text().splitlines()) if log.exists() else 0
        meter.armed_at, meter.checkpoint = mark, None
        meter.check = AH.first_call_check_v2(meter, log, budget["api_usd"], sealed, mark, seen0, f"{sd.name}/first_call_checkpoint.json", max_tokens=mcfg["max_tokens"])
        row = {"position": pos, "methodology": "H0", "model_configuration": model_configuration, "directory": sd.name, "harness_version": AH.VERSION}
        h = metered(host(sd, "acquisition_practice", "acquisition", f"s{pos}_inputs"), meter, f"s{pos} practice inputs", len(items), COLLECT_RESERVE_S)
        try:
            got = h("collect")
        except RuntimeError as e:                                                # a tool-host failure (deadline included): metered at the bound, recorded
            got = {"host_error": str(e)[:300]}
        h.close()
        if got.get("items") != items:
            row["status"] = f"practice inputs could not be recorded ({got.get('detail') or got.get('host_error')})"
        else:
            cid = f"s{pos}_h0"
            row["robot_description"] = write_robot_description(sd / "evidence" / "acquisition_practice")
            cfg = {**A1.DEFAULTS, "precheck_cases": items[:2], **SESSION_CFG, "model": mcfg["model"], "effort": mcfg["effort"], "max_tokens": mcfg["max_tokens"]}
            acq = metered(host(sd, "acquisition_practice", "acquisition", cid), meter, cid, len(items), EPISODE_RESERVE_S)
            syn = HV(sd / "session", model_step=AH.metered_step(meter, cid, cfg["model"], factory(cfg)), host=acq, items=items, cases=items, **cfg)
            meter.check = AH.first_call_check_v2(meter, log, budget["api_usd"], sealed, mark, seen0, f"{sd.name}/first_call_checkpoint.json",
                                                 system_sha256=hashlib.sha256(syn.system().encode()).hexdigest(), max_tokens=cfg["max_tokens"])   # the first request must carry the session's system prompt
            end, fault = None, None
            try:
                end = syn.autonomous().get("end")
            except MT.Refused as e:
                end = f"budget: {e}"
                acq.close()
            except Exception as e:  # noqa: BLE001  (a harness fault is a failed execution, recorded by type)
                fault = type(e).__name__
                try:
                    acq.close()
                except Exception:  # noqa: BLE001
                    pass
            ok = fault is None and end is not None and (end.startswith(R.NORMAL_ENDS) or end.startswith("budget"))
            sel = select_safe(sd / "session", sd / "records/acquisition", fake) if ok and (sd / "session/synthesis.json").exists() else {"selected": None, "status": None}
            row.update({"status": "ok" if ok else "failed", "end": end, "fault": fault, "turns": syn.turns, "versions_saved": len(syn.versions), "score_calls": syn.score_calls,
                        "system_prompt_sha256": hashlib.sha256(syn.system().encode()).hexdigest(), "selection": sel, "practice_progression": [{"version": v["version"], "scores": v.get("scores", [])} for v in syn.versions]})
            if not ok:
                row["primary_safety_eligible_successes"] = None                  # an infrastructure-invalid session is missing, not a zero
            elif sel["selected"] is None:
                row.update(outcome_without_selection(sel))
            else:
                ev = metered(host(sd, "methodology_development", "development", f"eval_s{pos}"), meter, f"evaluation:s{pos}", len(CL.items("methodology_development")), EPISODE_RESERVE_S)
                try:
                    r = ev("score", program=sel["selected"]["path"], label=f"eval_s{pos}")
                except RuntimeError as e:
                    r = {"host_error": str(e)[:300]}
                finally:
                    ev.close()
                row.update(acquisition="safety-eligible capability selected", **development_outcome(r, sel["selected"]["sha256"], fake))
        u = meter.since(mark)
        row.update({k: u[k] for k in ("api_usd", "gpu_h", "simulator_runs", "model_calls", "tokens", "elapsed_s", "charged_at_bound")})
        v2f = sd / "session/v2_record.json"
        if v2f.exists():
            v2 = json.loads(v2f.read_text())
            row.update(exposure=v2["exposure"], allowance=v2["allowance"], reconciliation=AH.reconcile(meter, log, v2, mark, seen0, max_tokens=mcfg["max_tokens"]))
        if meter.checkpoint is None:
            try:
                meter.gate()
            except R.CheckpointFailed:
                pass
        row["first_call_checkpoint"] = meter.checkpoint
        rows.append(row)
        if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
            why = f"stopped: the first-paid-call checkpoint of session {pos} failed; no further paid request"
            break
    reference = None
    if why is None or why.startswith("stopped before session"):                     # its reservation was held for this; only a failed checkpoint skips it
        c = meter.committed()
        if all(c[k] + refb.get(k, 0) <= budget[k] + 1e-9 for k in MT.LIMITED):
            rd = d / "reference"
            rd.mkdir()
            prog = rd / "hold_reference.py"
            prog.write_text(HOLD_REFERENCE)
            ev = metered(host(rd, "methodology_development", "development", "hold_reference"), meter, "hold reference", len(CL.items("methodology_development")), EPISODE_RESERVE_S)
            try:
                r = ev("score", program=str(prog), label="hold_reference")
            except RuntimeError as e:
                r = {"host_error": str(e)[:300]}
            finally:
                ev.close()
            reference = evaluate(r, _sha(prog), fake) if r.get("record") else {"error": r.get("detail") or r.get("host_error")}
        else:
            reference = "not reservable within the authorization; not run (its reservation was held from the start, so this means a bound was exceeded)"
    seen = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    costs, total = [BV.usage_cost_v2(x["requested_model"], x["usage"]) for x in seen], meter.since(0)
    out = {"run": d.name, "stage": STAGE, "authorized_by": budget["authorized_by"], "protocol_sha256": _sha(PROTOCOL) if PROTOCOL.exists() else None, "model_configuration": {model_configuration: mcfg},
           "episode_backend": episode, "budget": budget, "stopped": why or "all planned sessions ran", "sessions": rows, "hold_reference": reference,
           "retention_on_successes": retention_on_successes(*[p for s in rows for p in (d / s["directory"] / "records/acquisition", d / s["directory"] / "records/development")], d / "reference/records/development"),
           "meter_total": total, "meter_head": meter.head(),
           "provider_reconciliation": {"reconciled": None, "responses": len(seen), "ledger_ok_model_calls": sum(r.get("event") == "settle" and r["kind"] != "simulator_run" and r["status"] == "ok" for r in MT.read(meter.path)[0]),
                                       "provider_cost_usd": None if any(c is None for c, _ in costs) else round(sum(c for c, _ in costs), 6), "unpriced": sorted({w for _, ws in costs for w in ws}), "ledger_api_usd": total["api_usd"]},
           "cleanup": {"cloth_processes": G.cloth_processes(), "registration": G.registration()}, "wall_s": round(time.time() - t, 1)}
    pr = out["provider_reconciliation"]
    pr["reconciled"] = (pr["responses"] == pr["ledger_ok_model_calls"] and not pr["unpriced"] and pr["provider_cost_usd"] is not None and abs(pr["provider_cost_usd"] - pr["ledger_api_usd"]) < 1e-6)
    (d / "m6a0_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["reservation"]:
        print(json.dumps(reservation(), indent=1))
    elif sys.argv[1:2] == ["protocol"]:
        rec = protocol_record()
        if sys.argv[2:] == ["--check"]:
            c = check_protocol()
            print(json.dumps(c))
            sys.exit(0 if c["equal"] else 1)
        if PROTOCOL.exists():
            sys.exit("the M6-A0 protocol exists and is frozen; it is never rewritten")
        DOCS.mkdir(parents=True, exist_ok=True)
        PROTOCOL.write_text(json.dumps(rec, indent=1) + "\n")
        print(_sha(PROTOCOL))
    elif sys.argv[1:] == ["amendment"]:
        if AMENDMENT.exists() and json.loads(AMENDMENT.read_text())["status"].startswith("FROZEN"):
            sys.exit(f"{AMENDMENT.name} exists and is frozen; it is never rewritten")
        AMENDMENT.write_text(json.dumps(amendment_record(), indent=1) + "\n")
        print(_sha(AMENDMENT))
    elif len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        sys.exit(__doc__)
