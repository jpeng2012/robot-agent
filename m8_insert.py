#!/usr/bin/env python3
"""SCALE001-M8-R1: peg-insertion acquisition backend (the "Insert" task of the installed contact-rich benchmark,
external/scale001/m5). Pure Python: this file starts no simulator and makes no model call.

WHAT IS COMMON TO EVERY ARM (H0, H1, H2). The acquisition loop, tools, working cycle, automatic scoring, static check,
limits and cost guard are the frozen M4-A1 harness, unchanged and imported (scale001_m4a1_coder.Synthesis). This backend
replaces only what is task-specific, and the replacements are the same for every arm:
  task text      TASK below instead of the stacking text (interface facts only; NO insertion strategy: the benchmark's
                 own hand-written insertion skill prompt is deliberately not given to the coder)
  cycle text     the two stacking-specific phrases of the A1 cycle paragraph are reworded (CYCLE_EDITS); nothing else
  tool host      m8_insert_host.py in the policy environment (ops bounds / run_python / check / score), started
                 without credentials, holding ONE partition
  evaluation id  the hash of this backend's scoring files instead of the stacking scorer's
The capability protocol is H0's: one file, class RecoveryCapability with reset(instruction, history) and
step(observation, remaining_budget) -> {"actions", "status", "evidence"}; a chunk is validated as a whole BEFORE any of
it is executed (validate_chunk) and executed through the benchmark's own guarded motion server.

PARTITIONS come from a protocol file (docs/scale001/m8r1/insertion_protocol_proposal.json until one is frozen). The
official evaluation seeds 0-9 and the demonstration seed range are refused here whatever a protocol says.

  .venv/bin/python m8_insert.py manifests        write docs/scale001/m8r1/insert_{h0,h1}_config_manifest.json
  .venv/bin/python m8_insert.py check            stored manifests equal a fresh build
  .venv/bin/python m8_insert.py smoke            the simulator smoke test; REFUSES without docs/scale001/m8r1/smoke2_authorization.json"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import acquisition_autoscore as AS
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1
import scale001_m4r1_coder as R1

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001"
BENCH = EXT / "m5/Contact-Harness/contact4"
DOCS = ROOT / "docs/scale001/m8r1"
PROTOCOL = DOCS / "insertion_protocol_r3.json"           # r1 (insertion_protocol_proposal.json) is kept as the record of the first contract
SMOKE_RUN = "smoke2"                                              # "smoke" is the first attempt (failed closed on the observation layout); never reused
SMOKE_AUTH = DOCS / f"{SMOKE_RUN}_authorization.json"
TASK_ID, LINEAGE = "peg_insertion", "insert_peg"
OFFICIAL_SEEDS, DEMONSTRATION_SEEDS = range(0, 10), range(100, 1000)       # never served by an acquisition or development host
PARTITIONS = ("adapter_diagnostics", "acquisition_practice", "methodology_development", "independent_evaluation")
STATUSES = ("continue", "completed", "failed")
# Limits of one motion command are the benchmark's own published interface limits (prompts/agent_prompt.txt); the
# soft-force range and the per-episode budgets are this backend's choices and belong to the protocol to be frozen.
BOUNDS = {"action_dim": 8, "max_chunk": 16, "max_translation_m": 0.15, "max_rotation_rad": round(math.pi / 2, 6), "max_speed_m_s": 0.035, "max_rot_speed_rad_s": 0.08,
          "min_duration_s": 0.05, "max_duration_s": 120.0, "soft_force_n": [1.0, 25.0], "episode_commands": 120, "episode_wall_s": 300.0, "call_timeout_s": 10.0,
          "episode_compute_s": 120.0, "image_hw": [240, 320]}
ALLOWED = tuple(m for m in M3.ALLOWED if m != "scale001_m3_kin")
EVAL_FILES = [ROOT / f for f in ("m8_insert.py", "m8_insert_host.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py")]

TASK = """\
You are writing an execution capability, insert_peg, for a simulated 7-joint Franka Panda arm with a parallel-jaw
gripper (MuJoCo, Cartesian impedance control). At the start of an episode the gripper already holds a round peg
(diameter about 8 mm, length 50 mm) near its top, pointing down, somewhere above a metal block with a matching hole
(depth 25 mm). The task: insert the peg fully into the hole. The radial clearance is about 0.06 mm, and a press-fit
resistance of about 15 N acts once the peg is 3 mm in. The position and yaw of the block, the hand pose and the grasp
differ between episodes. An episode succeeds when the simulator's own check sees the peg seated at the bottom of the
hole (you cannot see that check). Nobody has given you a strategy; finding one is the task.

Deliverable: one Python file defining

    class RecoveryCapability:                           # the class name is fixed by the common harness
        def reset(self, instruction, history): ...      # once per episode, before the first step
        def step(self, observation, remaining_budget):  # whenever the previous chunk has been executed
            return {"actions": <array (k, 8) or None>, "status": "continue" | "completed" | "failed", "evidence": "<short text>"}

ACTIONS. Each action is ONE guarded motion command, a row of 8 numbers
    [dx, dy, dz, rx, ry, rz, duration_s, soft_force_n]
dx dy dz: translation of the tool centre point in metres, WORLD frame (z up). rx ry rz: rotation as an
axis-times-angle vector in radians, world frame, about the tool centre point (between the fingertips; the peg tip is
below it). duration_s: time for the move. soft_force_n: 0 keeps the current soft force limit, otherwise the limit is
set to this value before the move. The commands are executed in order under compliant control by a trusted motion
server. Each move starts from the previous COMMANDED reference, not from the measured pose: in contact the reference
can lead eef_pose, so a later move in the opposite direction may first only take up that lead. When the measured
contact force along an axis exceeds the soft limit, further translation into the contact along that axis is clipped
(this is not a force cap, rotation is not limited by it, and a clipped command still reports completion: check what
moved in the next observation). If a command fails (for example the force reaches the hard threshold of {hard_n} N,
or the target leaves the workspace or the joint limits) or a soft-force request is refused, the motion server stops
the arm and THE EPISODE ENDS THERE: the rest of the chunk is not executed, you get no further step, and the
simulator's check is read as the arm stands. There is no gripper command: the peg stays grasped. "continue" needs 1..{max_chunk} actions. Every chunk is checked before execution, and a violation REJECTS the
whole chunk and ends the episode (nothing is clipped):
  per command     |translation| <= {max_t} m, |rotation| <= {max_r} rad, duration {min_d}..{max_d} s,
                  speed |translation| / duration <= {max_v} m/s and |rotation| / duration <= {max_w} rad/s
  soft_force_n    0, or {f_lo}..{f_hi} N
  chunk length    <= remaining_budget; per episode at most {ep_cmds} commands and {ep_wall} s; at most {call_s} s per
                  call and {ep_cpu} s of your own compute per episode.

OBSERVATION (nested dict of numpy values, taken after the previous chunk finished; the motion server is idle, but
the arm can still be settling: see eef_pose):
  step            commands executed so far;  instruction (str);  elapsed_s;  soft_force_n (current soft limit, N)
  wrench          (6,) [Fx, Fy, Fz, Mx, My, Mz] in N and N m: the robot's ESTIMATED external wrench at the tool
                  centre point, WORLD axes. A baseline averaged over one second at episode start (peg held still,
                  no contact) is subtracted. It is an estimate and can be non-zero without contact.
  eef_pose        (6,) [x, y, z, rx, ry, rz]: tool centre point, metres and xyz Euler angles in radians, in the
                  robot's NATIVE BASE coordinates, which are NOT the world axes of the commands. A base vector
                  (x, y, z) is the world vector (x, z, -y): world height is -eef_pose[1]. Base and world share an
                  origin. The angles are extrinsic xyz (R = Rz Ry Rx) and do not convert by reordering components.
                  MEASURED ONCE, NOT A CALIBRATION: a 5 mm world +z move commanded over 2 s, without contact and
                  with no force limit involved, showed 3.4 mm in the observation that followed and 3.9 mm at the
                  end of that episode a few seconds later; whether it settles at 5 mm was not measured. The
                  measured pose can trail the command and can still be changing when you observe: keep what
                  you COMMANDED apart from the PHYSICAL PROGRESS you measure, and judge progress from
                  observations.
                  The angles WRAP at +-pi: in the same episode eef_pose[5] read -3.1403 before the move and
                  +3.1395 after it, a real change of about 0.003 rad. Subtracting Euler components directly can
                  jump by about 2 pi; take angular differences as periodic (wrapped into -pi..pi).
  joint_angles    (7,) radians
  tip/force_n     (3,) N: calibrated force from the two fingertip tactile pads, WORLD axes, referred to the finger
                  ends (12.85 mm beyond the pad centres); zeroed at episode start for the current grasp
  tip/torque_available   bool. False means NO calibrated tip torque exists (the sensor's torque scale is unverified);
                  tip/torque_nm (3,) is present only when it is True
  tip/torque_native/left, tip/torque_native/right   (3,) each: the pads' measured torque in the sensor's own
                  UNSCALED units (not N m), world axes: a qualitative loading cue only
  tip/lever_arm_torque_nm   (3,) N m: COMPUTED from the pad forces and their lever arms about the reference point;
                  it is not an independent torque measurement and must not be added to the native torque
  tip/pad_gap_m   distance between the two pads;  tip/sample_skew_s   time between the oldest and newest sample
                  that went into the tip values (the sensors are not synchronized; a reading older than 0.5 s is
                  never delivered, the episode ends as an infrastructure error instead)
  motion/ready, motion/homed (bool), motion/mode (str), motion/fault (str, "" = none)
  images/head, images/left_wrist, images/right_wrist   ({img_h}x{img_w}x3 uint8 RGB, resized from the cameras'
                  {src_w}x{src_h}; no camera calibration is provided)
There are no timestamps other than elapsed_s and tip/sample_skew_s. Cameras: left_wrist is on the hand and looks
along the gripper's approach axis (straight down at the initial pose); right_wrist is a fixed side camera beside the
block at the height of the hole, looking along world +Y (image right = world +X, image up = world +Z); head is a fixed
camera above and in front of the block, looking down at it. No depth, no object poses, no segmentation, no simulator
state. Units, frames and camera placement are as documented by the benchmark. Live episodes WITHOUT contact have
confirmed the shapes, that the tip torque is unavailable, that world +z is base -y, and the two measured behaviours
under eef_pose. The Euler convention, the wrench under load and everything in contact are unverified: check the
conventions against what you observe.
HISTORY (dict): instruction; limits (the numbers above); frames (always empty: observe through step()).

AVAILABLE TO THE CAPABILITY: imports {imports}. The capability runs in a sandbox with no network, no files other than
its inputs, no simulator access and no other process.

YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per acquisition item with history.npz and
trigger_obs.npz (the exact inputs of reset() and of the first step() of that episode); load_npz(path) returns the
nested dict; /evidence/index.json lists the items. show(img) returns an image to you (at most 4 per call). Every
version you save that passes the static check is SCORED AUTOMATICALLY on all acquisition items while the score budget
lasts ({max_score} scores; score_program re-scores the latest version and is charged the same way). A score runs your
capability in the simulator on each item from its start state under the real limits. You get per item only a category
(inserted / partly_inserted / not_inserted / motion_stopped / rejected_action / capability_error / time_limit), how
your episode ended, for motion_stopped the motion server's reason (such as hard_force_limit or cartesian_boundary),
the commands you used, how the last chunk ended, the peak contact-force band and your own last evidence string; plus
totals. You never get coordinates. At most {max_saves} saves, {max_turns} turns, ${max_cost} of model usage
(estimated before each request). Your capability will later be evaluated on DIFFERENT episodes, so do not tune it to
the items you can see. When you are done, call finish with a summary of how the capability works and what you
verified."""

CYCLE_EDITS = (("(case = a directory name in /evidence, e.g. acq_n01)", "(case = a directory name in /evidence, as listed in /evidence/index.json)"),
               ("that check on two fixed cases (one disrupted, one intact)", "that check on the fixed pre-check cases"))


OBS_REQUEST = ["force", "tactile_tip_world.wrench", "eef_pose", "joint_angles", "left_wrist.rgb", "right_wrist.rgb", "head.rgb", "motion_status"]
CAMERAS = {"head": "head.rgb", "left_wrist": "left_wrist.rgb", "right_wrist": "right_wrist.rgb"}
SOURCE_IMAGE_HW = [480, 640]
HARD_FORCE_N = 50.0                                               # the benchmark motion server's default hard threshold (read back at episode start)
TIP_REQUIRED = {"force_n", "torque_nm", "torque_scale_verified", "torque_native_by_pad", "lever_arm_torque_nm", "frame", "reference", "pad_gap_m", "status", "sample_skew_s"}
TIP_KNOWN = TIP_REQUIRED | {"lever_arm_torque_nm_by_pad", "torque_nm_per_native", "origin_in_flange_m", "calibration_id", "frame_numbers", "sample_times_monotonic_s", "timestamp_basis"}
MOTION_KEYS = {"ready", "homed", "active_mode", "active", "queued", "fault", "stop_requested", "stopping"}
PADS = ("tactile_left", "tactile_right")


class ObservationError(ValueError):
    """The observation client's output is not the layout this adapter was written for. Never repaired, never sliced."""


def _vec(v, n, where):
    if not isinstance(v, list) or len(v) != n or not all(type(x) in (int, float) and math.isfinite(x) for x in v):
        raise ObservationError(f"{where}: expected {n} finite numbers, got {type(v).__name__}" + (f" of {len(v)}" if isinstance(v, list) else ""))
    return [float(x) for x in v]


def _num(v, where, lo=None):
    if type(v) not in (int, float) or not math.isfinite(v) or (lo is not None and v < lo):
        raise ObservationError(f"{where}: expected a finite number" + (f" >= {lo}" if lo is not None else ""))
    return float(v)


def project_observation(raw):
    """The ALLOWLISTED, validated numeric projection of one get_observation.py result (images are named, not loaded).
    Everything a capability receives from the simulator passes through here; a field that is not named below never
    reaches it. Layout: the observation recorded by the first smoke attempt (docs/scale001/m8r1/smoke1) and the
    benchmark's stack/docs/agent_prompt.txt. Any deviation raises ObservationError."""
    if not isinstance(raw, dict) or set(raw) != {"observations", "errors"} or not isinstance(raw["observations"], dict) or not isinstance(raw["errors"], dict):
        raise ObservationError("result: expected exactly 'observations' and 'errors'")
    if raw["errors"]:
        raise ObservationError(f"the observation server reported errors for {sorted(map(str, raw['errors']))[:8]} (missing, invalid or stale readings)")
    o = raw["observations"]
    if set(o) != set(OBS_REQUEST):
        raise ObservationError(f"fields: missing {sorted(set(OBS_REQUEST) - set(o))}, unexpected {sorted(map(str, set(o) - set(OBS_REQUEST)))[:8]}")
    tip, mo = o["tactile_tip_world.wrench"], o["motion_status"]
    if not isinstance(tip, dict) or not TIP_REQUIRED <= set(tip) or not set(tip) <= TIP_KNOWN:
        raise ObservationError(f"tip wrench: expected a dict; missing {sorted(TIP_REQUIRED - set(tip)) if isinstance(tip, dict) else '-'}, "
                               f"unexpected {sorted(map(str, set(tip) - TIP_KNOWN))[:8] if isinstance(tip, dict) else '-'}")
    if tip["frame"] != "world" or tip["reference"] != "connector":
        raise ObservationError("tip wrench: not in world axes at the connector reference")
    if type(tip["torque_scale_verified"]) is not bool or (tip["torque_nm"] is not None) != tip["torque_scale_verified"] \
            or tip["status"] != ("ready" if tip["torque_scale_verified"] else "force_ready_torque_scale_unverified"):     # the only two states the sensor code produces
        raise ObservationError("tip wrench: torque_nm, torque_scale_verified and status disagree, or the force is not ready")
    nat = tip["torque_native_by_pad"]
    if not isinstance(nat, dict) or set(nat) != set(PADS):
        raise ObservationError("tip wrench: torque_native_by_pad must name both pads")
    if not isinstance(mo, dict) or set(mo) != MOTION_KEYS or not all(type(mo[k]) is bool for k in ("ready", "homed", "stop_requested", "stopping")) \
            or not isinstance(mo["queued"], list) or not (mo["active_mode"] is None or isinstance(mo["active_mode"], str)) or not (mo["active"] is None or isinstance(mo["active"], str)):
        raise ObservationError(f"motion status: expected exactly {sorted(MOTION_KEYS)} with boolean flags")
    files = {}
    for cam, key in CAMERAS.items():
        if not isinstance(o[key], str) or Path(o[key]).name != f"{key}.png":
            raise ObservationError(f"{key}: expected the path of {key}.png")
        files[cam] = f"{key}.png"
    return {"wrench": _vec(o["force"], 6, "force"), "eef_pose": _vec(o["eef_pose"], 6, "eef_pose"), "joint_angles": _vec(o["joint_angles"], 7, "joint_angles"),
            "tip": {"force_n": _vec(tip["force_n"], 3, "tip force_n"), "torque_available": tip["torque_nm"] is not None,
                    **({"torque_nm": _vec(tip["torque_nm"], 3, "tip torque_nm")} if tip["torque_nm"] is not None else {}),      # absent, never zero-filled
                    "torque_native": {"left": _vec(nat["tactile_left"], 3, "native torque left"), "right": _vec(nat["tactile_right"], 3, "native torque right")},
                    "lever_arm_torque_nm": _vec(tip["lever_arm_torque_nm"], 3, "lever-arm torque"), "pad_gap_m": _num(tip["pad_gap_m"], "pad_gap_m", 0.0),
                    "sample_skew_s": _num(tip["sample_skew_s"], "sample_skew_s", 0.0)},
            "motion": {"ready": mo["ready"], "homed": mo["homed"], "mode": mo["active_mode"] or "", "fault": "" if mo["fault"] is None else str(mo["fault"])[:80]},      # the client answers only when nothing is active, queued or stopping
            "image_files": files}


START_TIMEOUT_S, STOP_TIMEOUT_S = 270, 180                         # the start script's own waits add up to 241 s plus a 5 s check
EPISODE_RESERVE_S = BOUNDS["episode_wall_s"] + START_TIMEOUT_S + 60 + STOP_TIMEOUT_S     # what the meter reserves per episode: wall limit + start + calibration + stop ceilings


class ProtocolError(Exception):
    pass


def protocol(path=PROTOCOL):
    """The partition file, checked: disjoint seed lists, none official, none in the demonstration range."""
    raw = Path(path).read_bytes()
    p = json.loads(raw)
    parts = p["partitions"]
    seen = {}
    for name in PARTITIONS:
        seeds = parts[name]["seeds"]
        if not seeds or not all(type(s) is int for s in seeds) or len(set(seeds)) != len(seeds):
            raise ProtocolError(f"{name}: a non-empty list of distinct integer seeds")
        for s in seeds:
            if s in OFFICIAL_SEEDS or s in DEMONSTRATION_SEEDS:
                raise ProtocolError(f"{name}: seed {s} is an official evaluation seed or in the demonstration range")
            if s in seen:
                raise ProtocolError(f"seed {s} is in both {seen[s]} and {name}")
            seen[s] = name
    if set(parts) - set(PARTITIONS) - {"official_benchmark"} or p.get("task") != TASK_ID:
        raise ProtocolError("unknown partition or task")
    return {**p, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(Path(path).resolve())}


def items(partition, proto=None):
    """Opaque item ids of one partition (a coder sees these names, never the seeds)."""
    proto = proto or protocol()
    if partition not in PARTITIONS:
        raise ProtocolError(f"partition {partition!r} is not served")
    return [f"{partition[:3]}{i + 1:02d}" for i in range(len(proto["partitions"][partition]["seeds"]))]


def validate_chunk(actions, remaining, time_left=None):
    """Violations of one chunk (empty = accepted). Pure function of the chunk; nothing is clipped or repaired.
    `time_left` is what remains of the episode's wall limit: a chunk whose commanded durations exceed it is refused."""
    B = BOUNDS
    if not isinstance(actions, list) or not actions or not all(isinstance(r, list) and len(r) == B["action_dim"] for r in actions):
        return [f"actions must be k rows of {B['action_dim']} numbers, k >= 1"]
    if len(actions) > B["max_chunk"] or len(actions) > remaining:
        return [f"chunk of {len(actions)} commands exceeds max_chunk {B['max_chunk']} or the remaining budget {remaining}"]
    bad = []
    for i, r in enumerate(actions):
        if not all(type(v) in (int, float) and math.isfinite(v) for v in r):
            bad.append(f"command {i}: non-finite value")
            continue
        t, w, d, f = math.sqrt(sum(v * v for v in r[:3])), math.sqrt(sum(v * v for v in r[3:6])), r[6], r[7]
        if not B["min_duration_s"] <= d <= B["max_duration_s"]:
            bad.append(f"command {i}: duration {d:.3f} s outside {B['min_duration_s']}..{B['max_duration_s']}")
            continue
        if t > B["max_translation_m"] or w > B["max_rotation_rad"]:       # the motion server's own comparisons (no tolerance on displacement, 1e-12 on speed)
            bad.append(f"command {i}: translation {t:.4f} m or rotation {w:.4f} rad above the per-command limit")
        if t / d > B["max_speed_m_s"] + 1e-12 or w / d > B["max_rot_speed_rad_s"] + 1e-12:
            bad.append(f"command {i}: speed {t / d:.4f} m/s or {w / d:.4f} rad/s above the limit")
        if f != 0 and not B["soft_force_n"][0] <= f <= B["soft_force_n"][1]:
            bad.append(f"command {i}: soft_force_n {f:.2f} not 0 and outside {B['soft_force_n'][0]}..{B['soft_force_n'][1]}")
    if not bad and time_left is not None and sum(r[6] for r in actions) > time_left:
        bad.append(f"chunk lasts {sum(r[6] for r in actions):.1f} s, more than the {max(0.0, time_left):.1f} s left of the episode")
    return bad[:8]


class ToolHost(M3.ToolHost):
    """m8_insert_host.py in the policy environment, started with an allowlisted environment (no credential variable)
    and exactly one partition. `episode` is 'official' (the installed simulator) or 'fake' (CPU protocol stand-in)."""

    def __init__(self, partition, records, evidence, episode="official", proto=PROTOCOL, label="insert"):
        import m8_boundary as B
        if partition not in PARTITIONS:
            raise ProtocolError(f"partition {partition!r} is not served")
        env = {**B.scrub_env(), "M8_INSERT_PARTITION": partition, "M8_INSERT_RECORDS": str(records), "M8_INSERT_EVIDENCE": str(evidence), "M8_INSERT_EPISODE": episode,
               "M8_INSERT_PROTOCOL": str(proto), "M8_INSERT_LABEL": label}
        self.partition, self.episode = partition, episode
        self.p = subprocess.Popen([str(M3.POLICY_PY), str(ROOT / "m8_insert_host.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


class FakeHost(A1.FakeHost):
    """Dry-run host for manifests and loop tests: no sandbox, no simulator, no numpy. Scores are invented."""

    def __call__(self, op, **kw):
        if op == "bounds":
            self.calls.append({"op": op})
            return {"bounds": dict(BOUNDS)}
        if op == "score":
            self.calls.append({"op": op, **kw})
            n = sum(c["op"] == "score" for c in self.calls)
            return {"result": {"criteria": {"inserted": {"value": 0.0}}, "selection_D": round(1 - 0.05 * n, 3), "eligible": True, "outcomes": {"counts": {"not_inserted": 2}}}, "wall_s": 0.0, "episodes": 0}
        return super().__call__(op, **kw)


class Synthesis(A1.Synthesis):
    """The A1 working cycle on the insertion task. Only system() differs from A1."""

    def system(self):
        B, c = self.bounds, self.cfg
        kw = dict(max_chunk=B["max_chunk"], max_t=B["max_translation_m"], max_r=f"{B['max_rotation_rad']:.2f}", min_d=B["min_duration_s"], max_d=f"{B['max_duration_s']:.0f}", max_v=B["max_speed_m_s"],
                  max_w=B["max_rot_speed_rad_s"], f_lo=f"{B['soft_force_n'][0]:.0f}", f_hi=f"{B['soft_force_n'][1]:.0f}", ep_cmds=B["episode_commands"], ep_wall=f"{B['episode_wall_s']:.0f}",
                  call_s=f"{B['call_timeout_s']:.0f}", ep_cpu=f"{B['episode_compute_s']:.0f}", img_h=B["image_hw"][0], img_w=B["image_hw"][1], src_h=SOURCE_IMAGE_HW[0], src_w=SOURCE_IMAGE_HW[1], hard_n=f"{HARD_FORCE_N:.0f}", imports=", ".join(ALLOWED),
                  max_score=c["max_score_calls"], max_saves=c["max_saves"], max_turns=c["max_turns"], max_cost=f"{c['max_cost_usd']:.2f}")
        text = TASK
        for k, v in kw.items():
            text = text.replace("{" + k + "}", str(v))
        cycle = A1.CYCLE.replace("{cycle}", str(c["max_analysis_per_cycle"]))
        for a, b in CYCLE_EDITS:
            assert a in cycle, "the A1 cycle text changed; the backend adaptation no longer applies"
            cycle = cycle.replace(a, b)
        return text + cycle


class InsertAutoScore(AS.AutoScore, Synthesis):
    """A1AutoScore for this backend: same mixin, same selection rule; the evaluation hash names this backend's files."""

    def __init__(self, run_dir, model_step=None, host=None, items=(), cases=None, max_saves=None, selection_rule="scored_in_session", **cfg):
        Synthesis.__init__(self, run_dir, model_step=model_step, host=host, cases=cases if cases is not None else [], **cfg)
        self.autoscore_setup(AS.evaluation_hash(EVAL_FILES, list(items), {"condition": R1.COND, "harness": "m8_insert"}),
                             max_saves if max_saves is not None else self.cfg["max_saves"], selection_rule, condition=R1.COND)


def smoke():
    """The smallest simulator check of the adapter (docs/scale001/m8r1/smoke_test_request.json). Needs the GPU, so it
    refuses unless a person has written the authorization file; nothing in this milestone runs it."""
    a = json.loads(SMOKE_AUTH.read_text()) if SMOKE_AUTH.exists() else None
    if not a or a.get("authorized") is not True or not str(a.get("authorized_by", "")).strip() or float(a.get("gpu_h_cap", 0)) <= 0:
        sys.exit(f"no smoke-test authorization ({SMOKE_AUTH.relative_to(ROOT)} with authorized, authorized_by, gpu_h_cap); nothing was run")
    out = EXT / "out/m8r1" / SMOKE_RUN
    if out.exists():
        sys.exit(f"{out} exists; a smoke directory is never reused")
    import m8_meter as MT
    import m8_real as REAL
    meter = MT.Meter(out / "meter.jsonl", {"authorized_by": str(a["authorized_by"]), "api_usd": 0.0, "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": 3}, disk_paths=[out])
    host = REAL.MeteredHost(ToolHost("adapter_diagnostics", out / "records", out / "evidence", episode="official", label="smoke"), meter, "smoke", 3, EPISODE_RESERVE_S)
    try:
        print(json.dumps(host("smoke", gpu_h_cap=float(a["gpu_h_cap"]), work=str(out / "work")), indent=1))
    finally:
        host.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        smoke()
    elif sys.argv[1:] in (["manifests"], ["check"]):
        import m8_harness as H
        sys.exit(H.cli(sys.argv[1], "insert"))
    else:
        sys.exit(__doc__)
