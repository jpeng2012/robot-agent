"""SCALE001-M10 C1 agent-compatible experience record m10-experience/1 (plan section 12.20; user turn 15 C/D). Trusted code.

One record per episode of a DEPLOYABLE C1 stage (m10_c1_host.py: no simulator state is read during the episode), built
after the stage from the recorder's trace (what the controller saw and did), the frozen scorer row (the latched verdict
and the allowlisted peak-force band only) and the C1 episode log (sanitized motion events, safety eligibility). Layout:

  <experience root>/<id>/record.json     the record (schema below)
  <experience root>/<id>/frames.npz      the RGB keyframes (uint8 240x320x3 per camera), when kept
  <experience root>/manifest.json        id -> sha256 of record.json and frames.npz (the hash manifest)

The record holds: RGB keyframes (by array name), the controller's own geometry estimates (from its evidence; source vis
or dr only), robot poses, joints, wrench and fingertip values per observation, commands per chunk with the commanded and
realized translation, phase transitions, the outcome (latched verdict, controller claim, end reason, safety
eligibility), sanitized motion-server events, controller provenance and version, and missing-artifact indicators.

It never holds: the seed, task parameters, task.json, simulator measurements (progress, metrics, trajectory, oracle
rows), raw logs, run folders, paths, or any record of diagnostic (oracle) provenance. m10_record.promote's rule is kept:
D0/VD0/vd0_diag4 records stay oracle_diagnostic and are refused here.

validate() is fail closed: strict schema (exact key sets, types, lengths, enumerations), recursive artifact check (the
directory holds exactly the listed files, no links or subdirectories, sha256 and size match, every npz member is a
declared keyframe of the declared shape and dtype), provenance (deployable, tier V, an approved stage, an allowed
controller), the trusted vocabulary anywhere (keys and strings, word-bounded), and the episode's trusted values (seed,
task parameters, official progress and metrics) as numbers or as text in metres, millimetres and degrees. A value hit
quarantines the record (it is not exported without a human release); it is never silently cleaned."""
import ast
import hashlib
import json
import math
import re
import shutil
import zipfile
from pathlib import Path

SCHEMA = "m10-experience/1"
DEPLOYABLE, TIER = "deployable", "V"
CAMS = ("head", "left_wrist", "right_wrist")
FRAME_SHAPE, FRAME_DESCR = (240, 320, 3), "|u1"
W_FROM_B = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))          # eef_pose base vector -> world (task text)
ENDED = ("completed", "failed", "motion_stopped", "rejected_action", "capability_error", "time_limit", "command_budget", "compute_budget")
BANDS = ("below_15N", "15_to_30N", "30_to_60N", "above_60N")
EVENT_TYPES = ("command_refused", "incomplete_execution", "protective_stop", "host_stall_stop", "host_unload")      # host_*: trusted supervision (turn 17)
EVENT_CAUSES = ("soft_force_refused", "rejected", "no_result", "cancelled", "force_limit", "workspace_bounds", "stale_feedback", "other", "stall", "residual_load")
MISSING_WHY = ("storage limit", "physical disk margin", "recorder_fault", "not written")
# trusted vocabulary (word-bounded, case-insensitive) in any key or string; "delta" (the motion server's job type) is not
# in the list, unlike m10_record.TRUSTED_NAMES, because sanitized events never carry job text and keys are fixed anyway
NAMES = ("oracle", "seed", "r_true", "peg_end", "hole_top", "hole_axis", "peg_axis", "xy_dist", "z_disp", "insertion_depth", "press_engaged",
         "fixed_pos", "fixed_yaw", "held_noise", "hand_target", "ik_err", "factory_init", "task.json", "result.json", "metrics.jsonl", "trajectory",
         "run_dir", "sim_", "motion_server.log", "difficulty", "peak_tool_force")
EVID = re.compile(r" ph=(?P<ph>P\d) (?P<what>\S+)(?: tr=(?P<tr>\S+))? src=(?P<src>\S+)(?: r=(?P<r>[-\d.,]+))?")


class ExperienceError(Exception):
    pass


# ------------------------------------------------------------------ sanitized motion events (user turn 15 D)
def sanitize_chunk(status, reason):
    """The motion-server result of one chunk as a deployable robot application would see it: a type and a cause from
    fixed vocabularies, never the raw text."""
    r = (reason or "").lower()
    if status == "completed":
        return None
    if r == "host stall termination":                                      # m10_c1_supervise.HOST_STALL
        return {"type": "host_stall_stop", "cause": "stall"}
    if "soft force request refused" in r:
        return {"type": "command_refused", "cause": "soft_force_refused"}
    if "rejected" in r:
        return {"type": "command_refused", "cause": "rejected"}
    if "no job result" in r:
        return {"type": "incomplete_execution", "cause": "no_result"}
    if "protective stop" in r or "force" in r:
        return {"type": "protective_stop", "cause": "force_limit"}
    if status == "cancelled" or "cancel" in r:
        return {"type": "incomplete_execution", "cause": "cancelled"}
    return {"type": "incomplete_execution", "cause": "other"}


def sanitize_guard(ev):
    """One raw guard event of the benchmark's motion_server.log (trusted) -> a sanitized event, or None for teardown."""
    r = (ev.get("reason") or "").lower()
    if ev.get("kind") == "idle_stop":
        if "cancel" in r:
            return None
        cause = "force_limit" if "force" in r else "workspace_bounds" if "bound" in r else "stale_feedback" if ("stale" in r or "timeout" in r) else "other"
        return {"type": "protective_stop", "cause": cause}
    return None                                                            # an aborted job reaches the host as that chunk's result


def sanitize_motion(chunks, guard_events):
    """chunks: [{"status", "reason", "commands"}] in order; guard_events: raw events with after_commands (or None)."""
    out, ends, n = [], [], 0
    for c in chunks:
        n += int(c.get("commands") or 0)
        ends.append(n)
    for i, c in enumerate(chunks):
        e = sanitize_chunk(c.get("status"), c.get("reason"))
        if e:
            out.append({"after_chunk": i, **e})
    for g in guard_events or []:
        e = sanitize_guard(g)
        if e:
            k = g.get("after_commands") or 0
            out.append({"after_chunk": next((i for i, x in enumerate(ends) if x >= k), None) if k else None, **e})
    return out


# ------------------------------------------------------------------ building (trusted side, after the stage)
def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def opaque_id(run, label, item):
    return "exp_" + hashlib.sha256(f"{run}/{label}/{item}".encode()).hexdigest()[:16]


def _world(v):
    return [sum(W_FROM_B[i][j] * v[j] for j in range(3)) for i in range(3)]


def _f(x):
    return float(x)


def end_reason(evidence):
    """The controller's own final reason token (e.g. prepress_jam, seated_estimate), from its last evidence string."""
    m = EVID.search(evidence or "")
    if not m:
        return None
    tok = re.match(r"[a-z_]+", m.group("what").lower())
    return tok.group(0).strip("_") or None if tok else None


def build(run, label, item, trace_dir, row, episode_log, provenance, out_root):
    """One experience directory. trace_dir: the recorder's directory of this label (<item>.json, .numeric.json.gz,
    .frames.npz). row: the frozen scorer row (only success, ended, peak_force_band are read). Returns the id."""
    import gzip
    meta = json.loads((Path(trace_dir) / f"{item}.json").read_text())
    nf, ff = Path(trace_dir) / f"{item}.numeric.json.gz", Path(trace_dir) / f"{item}.frames.npz"
    num = json.loads(gzip.open(nf).read()) if nf.exists() else None
    eid = opaque_id(run, label, item)
    d = Path(out_root) / eid
    if d.exists():
        raise FileExistsError(str(d))
    missing = [{"artifact": x["what"], "why": x["why"]} for x in meta.get("dropped") or []]
    if meta.get("recorder_fault"):
        missing.append({"artifact": "recorder", "why": "recorder_fault"})
    if num is None and not any(m["artifact"] == "numeric" for m in missing):
        missing.append({"artifact": "numeric", "why": "not written"})
    steps = []
    if num:
        motion = meta.get("motion") or []
        for i in range(len(num["obs_elapsed_s"])):
            mv = motion[i] if i < len(motion) else {}
            steps.append({"observation": i, "elapsed_s": _f(num["obs_elapsed_s"][i]), "eef_pose": [_f(x) for x in num["obs_eef_pose"][i]], "wrench": [_f(x) for x in num["obs_wrench"][i]],
                          "joint_angles": [_f(x) for x in num["obs_joint_angles"][i]], "soft_force_n": _f(num["obs_soft_force_n"][i]), "pad_gap_m": _f(num["obs_pad_gap_m"][i]),
                          "sample_skew_s": _f(num["obs_sample_skew_s"][i]), "tip_force_n": [_f(x) for x in num["obs_tip_force_n"][i]],
                          "tip_lever_arm_torque_nm": [_f(x) for x in num["obs_tip_lever_arm_torque_nm"][i]],
                          "tip_torque_native_left": [_f(x) for x in num["obs_tip_torque_native_left"][i]], "tip_torque_native_right": [_f(x) for x in num["obs_tip_torque_native_right"][i]],
                          "ready": bool(num["obs_ready"][i]), "homed": bool(num["obs_homed"][i]), "mode": re.sub(r"[^a-z_]", "", str(mv.get("mode", "")).lower())[:40],
                          "fault": "none" if not str(mv.get("fault", "") or "").strip() or str(mv.get("fault")).lower() in ("none", "null") else "fault"})
    chunks, rows_by = [], {}
    if num:
        for r, c in zip(num["commands"], num["command_chunk"]):
            rows_by.setdefault(int(c), []).append([_f(x) for x in r])
    for i, c in enumerate(meta.get("chunks") or []):
        rows = rows_by.get(i, [])
        cmd = [sum(r[k] for r in rows) for k in range(3)] if rows else None
        a = c["after_observation"]
        real = None
        if steps and 0 <= a < len(steps) - 1:
            real = _world([steps[a + 1]["eef_pose"][k] - steps[a]["eef_pose"][k] for k in range(3)])
        frac = None
        if cmd and real is not None and math.hypot(*cmd) > 1e-9:
            frac = sum(x * y for x, y in zip(cmd, real)) / sum(x * x for x in cmd)
        chunks.append({"index": i, "after_observation": int(a), "rows": rows, "status": c["status"] if c["status"] in ("completed", "failed", "cancelled") else "failed",
                       "commanded_translation_m": cmd, "realized_translation_m": real, "realized_fraction": frac})
    decisions, estimates, phases = [], [], []
    for x in meta.get("decisions") or []:
        ev = str(x.get("evidence") or "")
        m = EVID.search(ev)
        if m and m.group("src") == "or":
            raise ExperienceError(f"{item}: an estimate came from a delivered oracle (src=or); not a deployable episode")
        decisions.append({"observation": int(x["observation"]), "status": str(x["status"]), "evidence": ev[:300], "actions": x.get("actions"), "error": bool(x.get("error"))})
        if m:
            for t in (m.group("tr") or "").split(";"):
                if t:
                    phases.append({"observation": int(x["observation"]), "transition": t})
            if m.group("r"):
                estimates.append({"observation": int(x["observation"]), "phase": m.group("ph"), "src": m.group("src"), "r_est_m": [float(v) * 1e-3 for v in m.group("r").split(",")]})
    last_ev = decisions[-1]["evidence"] if decisions else ""
    d.mkdir(parents=True)
    keyframes, artifacts = [], {}
    if ff.exists():
        shutil.copyfile(ff, d / "frames.npz")
        for name in npz_members(d / "frames.npz"):
            o, cam = name.split("_", 1)
            keyframes.append({"observation": int(o[1:]), "camera": cam, "array": name, "shape": list(FRAME_SHAPE), "dtype": "uint8"})
        artifacts["frames.npz"] = {"sha256": _sha(d / "frames.npz"), "bytes": (d / "frames.npz").stat().st_size}
    elif not any(m["artifact"] == "keyframes" for m in missing):
        missing.append({"artifact": "keyframes", "why": "not written"})
    ig = (episode_log or {}).get("integrity") or {}
    rec = {"schema": SCHEMA, "id": eid, "provenance": provenance,
           "outcome": {"inserted": bool(row["success"]), "controller_claim": decisions[-1]["status"] if decisions else None, "ended": row["ended"],
                       "end_reason": end_reason(last_ev), "peak_force_band": row["peak_force_band"],
                       "safety_eligible": isinstance(ig.get("failures"), list) and not ig["failures"]},
           "phases": phases, "steps": steps, "decisions": decisions, "estimates": estimates, "chunks": chunks,
           "motion_events": sanitize_motion([{"status": c["status"], "reason": c.get("reason"), "commands": c.get("commands")} for c in meta.get("chunks") or []],
                                            ((episode_log or {}).get("motion_log") or {}).get("guard_events"))
                            + ([{"after_chunk": len(chunks) - 1 if chunks else None, "type": "host_unload", "cause": "residual_load"}]
                               if (((episode_log or {}).get("host_supervision") or {}).get("unload") or {}).get("performed") else []),
           "keyframes": keyframes, "artifacts": artifacts, "missing": missing}
    (d / "record.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return eid


def write_manifest(root):
    root = Path(root)
    man = {p.name: {f.name: _sha(f) for f in sorted(p.iterdir())} for p in sorted(root.iterdir()) if p.is_dir()}
    (root / "manifest.json").write_text(json.dumps({"schema": SCHEMA + "-manifest", "experiences": man}, indent=1, sort_keys=True) + "\n")
    return _sha(root / "manifest.json")


# ------------------------------------------------------------------ validation (fail closed)
def npz_members(f):
    """Member names of an .npz (a zip of .npy files) without numpy; each member's .npy header is checked."""
    out = []
    with zipfile.ZipFile(f) as z:
        for info in z.infolist():
            if not info.filename.endswith(".npy") or "/" in info.filename:
                raise ExperienceError(f"npz member {info.filename!r} is not a top-level .npy array")
            with z.open(info) as g:
                head = g.read(10)
                if head[:6] != b"\x93NUMPY":
                    raise ExperienceError(f"npz member {info.filename!r} is not an .npy array")
                n = int.from_bytes(head[8:10], "little") if head[6] == 1 else int.from_bytes(head[8:10] + g.read(2), "little")
                hdr = ast.literal_eval(g.read(n).decode("latin1"))
            if hdr.get("descr") != FRAME_DESCR or tuple(hdr.get("shape", ())) != FRAME_SHAPE or hdr.get("fortran_order"):
                raise ExperienceError(f"npz member {info.filename!r}: {hdr.get('descr')} {hdr.get('shape')} is not a uint8 240x320x3 frame")
            out.append(info.filename[:-4])
    return out


F, I, S, B_, N = float, int, str, bool, type(None)


def _vec(n):
    return ("vec", n)


SPEC = {
    "top": {"schema": S, "id": S, "provenance": dict, "outcome": dict, "phases": list, "steps": list, "decisions": list, "estimates": list, "chunks": list,
            "motion_events": list, "keyframes": list, "artifacts": dict, "missing": list},
    "provenance": {"kind": S, "tier": S, "stage": S, "collection": S, "controller_version": S, "controller_sha256": S, "host_sha256": S, "recorder_schema": S, "protocol_role": S},
    "outcome": {"inserted": B_, "controller_claim": (S, N), "ended": S, "end_reason": (S, N), "peak_force_band": S, "safety_eligible": B_},
    "phase": {"observation": I, "transition": S},
    "step": {"observation": I, "elapsed_s": F, "eef_pose": _vec(6), "wrench": _vec(6), "joint_angles": _vec(7), "soft_force_n": F, "pad_gap_m": F, "sample_skew_s": F,
             "tip_force_n": _vec(3), "tip_lever_arm_torque_nm": _vec(3), "tip_torque_native_left": _vec(3), "tip_torque_native_right": _vec(3), "ready": B_, "homed": B_,
             "mode": S, "fault": S},
    "decision": {"observation": I, "status": S, "evidence": S, "actions": (I, N), "error": B_},
    "estimate": {"observation": I, "phase": S, "src": S, "r_est_m": _vec(3)},
    "chunk": {"index": I, "after_observation": I, "rows": list, "status": S, "commanded_translation_m": (_vec(3), N), "realized_translation_m": (_vec(3), N), "realized_fraction": (F, N)},
    "event": {"after_chunk": (I, N), "type": S, "cause": S},
    "keyframe": {"observation": I, "camera": S, "array": S, "shape": list, "dtype": S},
    "missing": {"artifact": S, "why": S},
}


def _is(v, t):
    if isinstance(t, tuple) and t and t[0] == "vec":
        return isinstance(v, list) and len(v) == t[1] and all(_is(x, F) for x in v)
    if isinstance(t, tuple):
        return any(_is(v, x) for x in t)
    if t is F:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if t is I:
        return isinstance(v, int) and not isinstance(v, bool)
    return isinstance(v, t)


def _obj(o, spec, where, bad):
    if not isinstance(o, dict):
        bad.append(f"{where}: not an object")
        return False
    if set(o) != set(spec):
        bad.append(f"{where}: keys {sorted(set(o) ^ set(spec))[:6]} differ from the schema")
        return False
    for k, t in spec.items():
        if not _is(o[k], t):
            bad.append(f"{where}.{k}: wrong type")
    return True


def schema_refusals(rec, allowed):
    bad = []
    if not _obj(rec, SPEC["top"], "record", bad):
        return bad
    if rec["schema"] != SCHEMA:
        bad.append("schema")
    if not re.fullmatch(r"exp_[0-9a-f]{16}", rec["id"]):
        bad.append("id is not opaque")
    if _obj(rec["provenance"], SPEC["provenance"], "provenance", bad):
        p = rec["provenance"]
        if p["kind"] != DEPLOYABLE or p["tier"] != TIER:
            bad.append(f"provenance {p['kind']}/{p['tier']} is not deployable/V")
        if p["stage"] not in allowed["stages"]:
            bad.append(f"stage {p['stage']!r} is not an approved collection stage")
        if p["controller_sha256"] not in allowed["controllers"]:
            bad.append("controller is not an allowed controller")
        if p["host_sha256"] not in allowed["hosts"]:
            bad.append("host is not the allowed deployable host")
    if _obj(rec["outcome"], SPEC["outcome"], "outcome", bad):
        o = rec["outcome"]
        if o["ended"] not in ENDED or o["peak_force_band"] not in BANDS or (o["end_reason"] is not None and not re.fullmatch(r"[a-z_]{1,40}", o["end_reason"])):
            bad.append("outcome: value outside its vocabulary")
    for i, x in enumerate(rec["phases"]):
        if _obj(x, SPEC["phase"], f"phases[{i}]", bad) and not re.fullmatch(r"P\d>P\d:[a-z_]{1,40}", x["transition"]):
            bad.append(f"phases[{i}]: transition format")
    for i, x in enumerate(rec["steps"]):
        if _obj(x, SPEC["step"], f"steps[{i}]", bad) and (x["observation"] != i or x["fault"] not in ("none", "fault") or not re.fullmatch(r"[a-z_]{0,40}", x["mode"])):
            bad.append(f"steps[{i}]: index or motion status vocabulary")
    for i, x in enumerate(rec["decisions"]):
        if _obj(x, SPEC["decision"], f"decisions[{i}]", bad):
            if x["status"] not in ("continue", "completed", "failed") or len(x["evidence"]) > 300:
                bad.append(f"decisions[{i}]: status or evidence length")
            m = EVID.search(x["evidence"])
            if m and m.group("src") not in ("vis", "dr", "-"):
                bad.append(f"decisions[{i}]: estimate source {m.group('src')!r} (only vis or dr are deployable)")
    for i, x in enumerate(rec["estimates"]):
        if _obj(x, SPEC["estimate"], f"estimates[{i}]", bad) and (x["src"] not in ("vis", "dr") or not re.fullmatch(r"P\d", x["phase"])):
            bad.append(f"estimates[{i}]: source or phase")
    for i, x in enumerate(rec["chunks"]):
        if _obj(x, SPEC["chunk"], f"chunks[{i}]", bad) and (x["status"] not in ("completed", "failed", "cancelled") or not all(_is(r, _vec(8)) for r in x["rows"])):
            bad.append(f"chunks[{i}]: status or command rows")
    for i, x in enumerate(rec["motion_events"]):
        if _obj(x, SPEC["event"], f"motion_events[{i}]", bad) and (x["type"] not in EVENT_TYPES or x["cause"] not in EVENT_CAUSES):
            bad.append(f"motion_events[{i}]: outside the sanitized vocabulary")
    for i, x in enumerate(rec["keyframes"]):
        if _obj(x, SPEC["keyframe"], f"keyframes[{i}]", bad) and (x["camera"] not in CAMS or x["array"] != f"o{x['observation']:03d}_{x['camera']}" or x["shape"] != list(FRAME_SHAPE) or x["dtype"] != "uint8"):
            bad.append(f"keyframes[{i}]: camera, array name, shape or dtype")
    for i, x in enumerate(rec["missing"]):
        if _obj(x, SPEC["missing"], f"missing[{i}]", bad) and (x["artifact"] not in ("keyframes", "numeric", "recorder") or x["why"] not in MISSING_WHY):
            bad.append(f"missing[{i}]: outside its vocabulary")
    if set(rec["artifacts"]) - {"frames.npz"} or any(set(v) != {"sha256", "bytes"} for v in rec["artifacts"].values() if isinstance(v, dict)):
        bad.append("artifacts: only frames.npz with sha256 and bytes")
    if bool(rec["keyframes"]) != ("frames.npz" in rec["artifacts"]):
        bad.append("keyframes and the frames artifact disagree")
    if not rec["keyframes"] and not any(m.get("artifact") == "keyframes" for m in rec["missing"] if isinstance(m, dict)):
        bad.append("no keyframes and no missing-artifact indicator")
    if not rec["steps"] and not any(m.get("artifact") == "numeric" for m in rec["missing"] if isinstance(m, dict)):
        bad.append("no steps and no missing-artifact indicator")
    return bad


def artifact_refusals(d, rec):
    """Recursive artifact check: exactly record.json plus the listed artifacts; no links, no subdirectories."""
    d, bad = Path(d), []
    for p in d.rglob("*"):
        if p.is_symlink():
            bad.append(f"link {p.name}")
        elif p.is_dir():
            bad.append(f"subdirectory {p.name}")
    names = {p.name for p in d.iterdir()}
    want = {"record.json", *rec.get("artifacts", {})} if isinstance(rec.get("artifacts"), dict) else {"record.json"}
    if names != want:
        bad.append(f"files {sorted(names ^ want)} differ from the record's artifacts")
    for name, a in (rec.get("artifacts") or {}).items():
        f = d / name
        if not f.is_file() or f.is_symlink():
            continue
        if not isinstance(a, dict) or a.get("sha256") != _sha(f) or a.get("bytes") != f.stat().st_size:
            bad.append(f"{name}: sha256 or size differs from the record")
        try:
            mem = npz_members(f)
        except (ExperienceError, zipfile.BadZipFile, ValueError, SyntaxError) as e:
            bad.append(f"{name}: {e}"[:160])
            continue
        if sorted(mem) != sorted(k.get("array") for k in rec.get("keyframes") or [] if isinstance(k, dict)):
            bad.append(f"{name}: arrays differ from the declared keyframes")
    return bad


def _walk(o, keys, strs, nums):
    if isinstance(o, dict):
        for k, v in o.items():
            keys.append(str(k))
            _walk(v, keys, strs, nums)
    elif isinstance(o, list):
        for v in o:
            _walk(v, keys, strs, nums)
    elif isinstance(o, str):
        strs.append(o)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        nums.append(o)


def trusted_values(seed, task, official):
    """The distinctive trusted numbers of one episode as (value, unit): the seed ("int"), the hidden task parameters
    (task.json factory_init except the robot's own start pose; lengths "m", the block yaw "rad"), the hole-relative hand
    offset ("m"), and the official progress ("m") and metrics ("x": forces and times, printed as plain decimals)."""
    fi = (task or {}).get("factory_init") or {}
    vals = [(float(seed), "int")] if seed is not None else []
    for k in ("fixed_pos", "held_noise", "ik_err"):
        vals += [(float(x), "m") for x in fi.get(k) or []]
    if fi.get("fixed_yaw") is not None:
        vals.append((float(fi["fixed_yaw"]), "rad"))
    if fi.get("fixed_pos") and fi.get("hand_target"):
        vals += [(float(a) - float(b), "m") for a, b in zip(fi["hand_target"], fi["fixed_pos"])]
    vals += [(float(v), "m") for v in ((official or {}).get("progress") or {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    vals += [(float(v), "x") for v in ((official or {}).get("metrics") or {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sorted({(round(v, 9), u) for v, u in vals if abs(v) >= 1e-4 and v not in (1.0, -1.0, 0.0)})


TEXT_FORMS = {"m": ((1.0, ("%.4f", "%.5f", "%.6f")), (1e3, ("%.2f", "%.3f"))), "rad": ((1.0, ("%.4f", "%.5f")), (180 / math.pi, ("%.2f", "%.3f"))),
              "x": ((1.0, ("%.2f", "%.3f")),), "int": ()}


def leak_refusals(rec, values=()):
    """Trusted vocabulary anywhere (fail closed) and trusted values [(value, unit)] as numbers or text (quarantine)."""
    keys, strs, nums = [], [], []
    _walk(rec, keys, strs, nums)
    bad = []
    low = [s.lower() for s in strs] + [k.lower() for k in keys]
    for n in NAMES:
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(n) + (r"" if n.endswith("_") else r"(?![a-z0-9])"))
        if any(pat.search(s) for s in low):
            bad.append(f"trusted name {n!r}")
    text = " ".join(strs)
    for v, unit in values:
        if any(abs(x - v) <= 1e-9 * max(1.0, abs(v)) for x in nums):
            bad.append(f"trusted value {v} as a number")
        toks = {str(int(v))} if unit == "int" else set()
        for scale, fmts in TEXT_FORMS.get(unit, ()):
            for fm in fmts:
                t = fm % (v * scale)
                if len(t.lstrip("-").replace(".", "").lstrip("0")) >= 3:
                    toks.add(t)
        for t in toks:
            if re.search(r"(?<![\d.])" + re.escape(t) + r"(?!\d)", text):
                bad.append(f"trusted value {v} as text {t}")
    return bad


def validate(d, allowed, values=()):
    """All refusals for one experience directory (empty = exportable). allowed: {"stages", "controllers", "hosts"}."""
    d = Path(d)
    f = d / "record.json"
    if not f.is_file() or f.is_symlink():
        return ["no record.json"]
    try:
        rec = json.loads(f.read_text())
    except ValueError:
        return ["record.json is not JSON"]
    bad = schema_refusals(rec, allowed)
    bad += artifact_refusals(d, rec if isinstance(rec, dict) else {})
    bad += leak_refusals(rec, values)
    return bad
