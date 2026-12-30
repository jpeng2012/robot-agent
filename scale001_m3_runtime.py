#!/usr/bin/env python3
"""SCALE001-M3 runtime capability interface (host side; trusted). Shared by the evaluation harness
(scale001_eval_recorder_m3.py) and the acquisition-side test driver (scale001_m3_acq.py).

  CapabilityRunner(source_path, work_dir, base_pose)   one sandboxed candidate for one episode
     .start(instruction, history)  -> record          writes history.npz, loads the candidate, calls reset()
     .query(obs, cmd_state, remaining) -> decision    writes obs.npz, calls step(); validates the returned chunk
     .close()
  validate_chunk(actions, cmd_state, kin) -> list of violations (empty = accepted)
  BOUNDS                                              frozen action limits (docs/scale001/m3/runtime_interface.md)

The candidate runs in robot_agent.code_sandbox (bubblewrap: no network, no IPC with the host except the JSON-line pipe,
read-only filesystem with only the mounts listed in scale001_m3_cap_child.py, seccomp, rlimits, wall-clock timeouts).
Nothing it returns is trusted: every action is checked here before it can reach the simulator.

  python scale001_m3_runtime.py selftest <work_dir>     sandbox isolation and validator tests (no simulator)"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from robot_agent import code_sandbox as CS  # noqa: E402
import scale001_m3_kin as K  # noqa: E402

EXT = Path("/home/user/workspace/robot_policy/external/scale001")
URDF = EXT / "m3/robot/arx5_description_isaac.urdf"
VENV_SITE = EXT / "policy-venv/lib/python3.12/site-packages"
PY_HOME = Path("/home/user/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu")
SITE_PKGS = ("numpy", "numpy.libs", "scipy", "scipy.libs", "cv2", "opencv_python_headless.libs", "PIL", "pillow.libs")
CHILD = ROOT / "scale001_m3_cap_child.py"
CAMS = ("head_camera", "left_camera", "right_camera")

# Frozen action limits (derivation: docs/scale001/m3/runtime_interface.md). Arm joints: the 0.5th-99.5th percentile of
# all recorded pi0.5 actions (292 episodes, six tasks), widened by 0.2 rad and clipped to [-pi, pi]; grippers [0, 1].
_PI = float(np.pi)
BOUNDS = {
    "lo": [-_PI, -0.26, -0.28, -2.04, -1.55, -_PI, 0.0, -_PI, -0.25, -0.24, -2.10, -2.26, -_PI, 0.0],
    "hi": [0.49, _PI, _PI, 1.81, 1.58, 1.85, 1.0, 1.26, _PI, _PI, 2.16, 1.30, _PI, 1.0],
    "max_arm_step_rad": 0.25,              # per environment step, each arm joint, relative to the previous commanded target
    "min_tcp_z_m": 0.745,                  # commanded TCP height (forward kinematics) of both arms; table top <= 0.74 m
    "max_chunk": 50,                       # actions per step() call
    "invocation_steps": 300,               # environment steps per invocation
    "max_invocations": 2,                  # per episode
    "call_timeout_s": 30.0,                # wall clock per reset()/step() call
    "invocation_compute_s": 240.0,         # total wall clock of the candidate's calls per invocation
}
ARM = [i for i in range(14) if i not in (6, 13)]
STATUSES = ("continue", "completed", "failed", "abstain", "handoff")


def validate_chunk(actions, cmd_state, kin, remaining):
    """Violations of the frozen action contract (empty list = accepted). cmd_state: the current 14-D commanded state."""
    bad = []
    try:
        a = np.asarray(actions, dtype=np.float64)
    except Exception as e:  # noqa: BLE001
        return [f"actions are not numeric ({type(e).__name__})"]
    if a.ndim != 2 or a.shape[1] != 14 or a.shape[0] < 1:
        return [f"actions must have shape (k, 14) with k >= 1, got {list(a.shape)}"]
    if a.shape[0] > BOUNDS["max_chunk"]:
        bad.append(f"chunk of {a.shape[0]} actions exceeds {BOUNDS['max_chunk']}")
    if a.shape[0] > remaining:
        bad.append(f"chunk of {a.shape[0]} actions exceeds the remaining budget of {remaining} steps")
    if not np.all(np.isfinite(a)):
        return bad + ["non-finite action values"]
    lo, hi = np.asarray(BOUNDS["lo"]), np.asarray(BOUNDS["hi"])
    out = np.argwhere((a < lo - 1e-9) | (a > hi + 1e-9))
    if len(out):
        i, j = out[0]
        bad.append(f"{len(out)} values outside the joint bounds (first: action {i}, index {j} = {a[i, j]:.3f} not in [{lo[j]:.2f}, {hi[j]:.2f}])")
    prev = np.asarray(cmd_state, dtype=np.float64)
    seq = np.vstack([prev[None], a])
    d = np.abs(np.diff(seq[:, ARM], axis=0))
    if d.max() > BOUNDS["max_arm_step_rad"] + 1e-9:
        i, j = np.unravel_index(int(np.argmax(d)), d.shape)
        bad.append(f"arm joint change {d[i, j]:.3f} rad in one step exceeds {BOUNDS['max_arm_step_rad']} (action {i}, arm index {ARM[j]})")
    for i, row in enumerate(a):
        for side, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
            z = kin.fk(side, row[sl])["tcp"][2, 3]
            if z < BOUNDS["min_tcp_z_m"]:
                bad.append(f"commanded {side} TCP height {z:.3f} m below {BOUNDS['min_tcp_z_m']} m (action {i})")
                return bad
    return bad


# ------------------------------------------------------------------ files the candidate reads

def _flat(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flat(f"{prefix}/{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], dict):
        for i, v in enumerate(obj):
            _flat(f"{prefix}/{i}", v, out)
    elif isinstance(obj, str):
        out[prefix] = np.asarray(obj)
    elif obj is None:
        out[prefix] = np.asarray("None")
    else:
        out[prefix] = np.asarray(obj)
    return out


def write_npz(path, obj):
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **_flat("", obj, {}))
    os.replace(tmp, path)


def observation_record(step, images, cmd_state, rt, instruction, last_action):
    """The observation dict a candidate receives (see runtime_interface.md). rt: the sidecar line of this step."""
    return {"step": int(step), "instruction": instruction, "images": {c: np.asarray(images[c], dtype=np.uint8) for c in CAMS},
            "joint_cmd": np.asarray(cmd_state, dtype=np.float64), "joint_measured": np.asarray(rt["qpos_measured"]), "gripper_cmd": np.asarray(rt["gripper_cmd"]),
            "gripper_measured": np.asarray(rt["gripper_measured"]), "finger_m": np.asarray(rt["finger_m"]),
            "tcp_pose": {s: np.asarray(rt["tcp_pose"][s]) for s in ("left", "right")},
            "cameras": {c: {"K": np.asarray(rt["cameras"][c]["intrinsic_cv"]), "E": np.asarray(rt["cameras"][c]["extrinsic_cv"]), "cam2world_gl": np.asarray(rt["cameras"][c]["cam2world_gl"])} for c in CAMS},
            "last_action": np.asarray(last_action if last_action is not None else cmd_state, dtype=np.float64)}


def history_record(header, trace, frames, events, trigger, instruction):
    """trace: {"step": [...], "action": [[14]...], "joint_cmd": [[14]...]}; frames: list of observation records."""
    return {"instruction": instruction, "robot": {"base_pose": np.asarray(header["robot_base_pose"]["left"]), "urdf": "/sandbox/lib/robot.urdf", "bounds_lo": np.asarray(BOUNDS["lo"]),
                                                  "bounds_hi": np.asarray(BOUNDS["hi"]), "max_arm_step_rad": BOUNDS["max_arm_step_rad"], "min_tcp_z_m": BOUNDS["min_tcp_z_m"]},
            "trace": {"step": np.asarray(trace["step"], dtype=np.int64), "action": np.asarray(trace["action"], dtype=np.float64).reshape(-1, 14),
                      "joint_cmd": np.asarray(trace["joint_cmd"], dtype=np.float64).reshape(-1, 14)},
            "gripper_events": {"step": np.asarray([e["step"] for e in events], dtype=np.int64), "arm": np.asarray([e["arm"] for e in events]), "to": np.asarray([e["to"] for e in events])},
            "trigger": {k: int(v) for k, v in trigger.items() if isinstance(v, (int, np.integer))}, "frames": frames}


# ------------------------------------------------------------------ sandbox

def _argv_factory(binds):
    def argv(seccomp_fd, defence, child=CHILD):
        bw = shutil.which("bwrap")
        if not bw:
            raise CS.SandboxUnavailable("bubblewrap (bwrap) is not installed")
        a = [bw, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
             "--setenv", "PATH", "/usr/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
             "--setenv", "MKL_NUM_THREADS", "1", "--setenv", "NUMEXPR_NUM_THREADS", "1", "--hostname", "sandbox",
             "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev",
             "--ro-bind", str(PY_HOME), "/opt/py", "--ro-bind", str(child), "/sandbox/child.py",
             "--ro-bind", str(ROOT / "scale001_m3_kin.py"), "/sandbox/lib/scale001_m3_kin.py", "--ro-bind", str(URDF), "/sandbox/lib/robot.urdf"]
        for p in SITE_PKGS:
            a += ["--ro-bind", str(VENV_SITE / p), f"/sandbox/site/{p}"]
        for src, dst in binds:
            a += ["--ro-bind", str(src), dst]
        a += ["--chdir", "/sandbox", "--remount-ro", "/", "--remount-ro", "/dev", "--seccomp", str(seccomp_fd), "/opt/py/bin/python3.12", "-I", "-S", "-B", "/sandbox/child.py"]
        return a
    return argv


LIMITS = {"address_space": 6 << 30, "cpu_s": 7200, "nofile": 256, "cell_timeout_s": BOUNDS["call_timeout_s"], "max_rpcs": 0, "max_cells": 100000}


class _CleanEnvSubprocess:
    """bwrap is pid 1 of the sandbox's pid namespace and its /proc/1/environ is readable from inside; --clearenv only
    clears the CHILD's environment. bwrap is therefore started with a minimal environment of its own, so no variable
    of the launching process (for example an API key in the coding-agent process) is visible in the sandbox."""
    PIPE = __import__("subprocess").PIPE

    @staticmethod
    def Popen(*a, **k):
        import subprocess
        k["env"] = {"PATH": "/usr/bin"}
        return subprocess.Popen(*a, **k)


def open_sandbox(binds, limits=None):
    """A Sandbox (robot_agent.code_sandbox, unchanged) running scale001_m3_cap_child.py with the given read-only binds."""
    orig, orig_sp = CS._bwrap_argv, CS.subprocess
    CS._bwrap_argv, CS.subprocess = _argv_factory(binds), _CleanEnvSubprocess
    try:
        return CS.Sandbox(handler=lambda op, args: (_ for _ in ()).throw(ValueError("no host API calls in M3")), limits={**LIMITS, **(limits or {})}, child=CHILD)
    finally:
        CS._bwrap_argv, CS.subprocess = orig, orig_sp


SENT = "@@M3DECISION@@"


def _cell(sb, code, parse=True):
    t = time.perf_counter()
    r = sb.run_cell(code)
    wall = time.perf_counter() - t
    lines = (r["stdout"] or "").splitlines()
    res = next((json.loads(l[len(SENT):]) for l in reversed(lines) if l.startswith(SENT)), None) if parse else None
    prints = "\n".join(l for l in lines if not l.startswith(SENT))
    return res, r["error"], prints[-1500:], wall


class CapabilityRunner:
    """One candidate, one episode, at most BOUNDS['max_invocations'] invocations. Fails closed: any sandbox error,
    timeout, malformed decision or rejected chunk ends the invocation and hands control back."""

    def __init__(self, source_path, work_dir, base_pose):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "obs").mkdir(exist_ok=True)
        self.src = Path(source_path)
        self.kin = K.Kinematics(str(URDF), base_pose)
        self.sb, self.log, self.inv = None, [], None

    def _open(self):
        if self.sb is None:
            self.sb = open_sandbox([(self.src.parent, "/cap"), (self.dir / "obs", "/obs")])

    def start(self, instruction, history):
        """Begin an invocation. Returns a record; record['ok'] False means the invocation could not start (fail closed)."""
        self.inv = {"t0": time.time(), "compute_s": 0.0, "steps": 0, "calls": 0, "decisions": [], "end": None}
        write_npz(self.dir / "obs" / "history.npz", history)
        try:
            self._open()
            if not getattr(self, "_loaded", False):
                res, err, prints, wall = _cell(self.sb, f"print({SENT!r} + __import__('json').dumps(cap_load('/cap/{self.src.name}')))")
                self.inv["compute_s"] += wall
                if err or res != "loaded":
                    return self._end("load_error", (err or str(res))[-800:])
                self._loaded = True
            res, err, prints, wall = _cell(self.sb, f"print({SENT!r} + __import__('json').dumps(cap_reset({instruction!r}, '/obs/history.npz')))")
            self.inv["compute_s"] += wall
            if err:
                return self._end("reset_error", err[-800:])
        except CS.SandboxError as e:
            self.sb = None
            return self._end("sandbox_error", str(e)[-500:])
        return {"ok": True}

    def _end(self, why, detail=""):
        self.inv["end"] = {"why": why, "detail": detail}
        self.log.append({k: v for k, v in self.inv.items() if k != "t0"})
        rec = {"ok": False, "end": why, "detail": detail}
        self.inv = None
        return rec

    def query(self, obs, cmd_state, remaining):
        """Ask for the next chunk. Returns {"actions": ndarray | None, "status", "evidence", "end": None | reason}."""
        inv = self.inv
        if inv["steps"] >= BOUNDS["invocation_steps"] or remaining <= 0:
            return {"actions": None, **self._end("step_budget")}
        if inv["compute_s"] >= BOUNDS["invocation_compute_s"]:
            return {"actions": None, **self._end("compute_budget")}
        write_npz(self.dir / "obs" / "obs.npz", obs)
        left = int(min(remaining, BOUNDS["invocation_steps"] - inv["steps"]))
        try:
            res, err, prints, wall = _cell(self.sb, f"print({SENT!r} + __import__('json').dumps(cap_step('/obs/obs.npz', {left})))")
        except CS.SandboxError as e:
            self.sb, self._loaded = None, False
            return {"actions": None, **self._end("timeout_or_sandbox_error", str(e)[-500:])}
        inv["compute_s"] += wall
        inv["calls"] += 1
        if err or not isinstance(res, dict):
            return {"actions": None, **self._end("step_error", (err or "no decision")[-800:])}
        st, ev = res.get("status"), res.get("evidence", "")
        rec = {"step": int(obs["step"]), "status": st, "evidence": ev[:300], "n_actions": None if res.get("actions") is None else len(res["actions"]), "compute_s": res.get("compute_s"), "wall_s": round(wall, 3)}
        inv["decisions"].append(rec)
        if st not in STATUSES:
            return {"actions": None, **self._end("invalid_status", f"status {st!r}")}
        if st != "continue":
            return {"actions": None, "status": st, "evidence": ev, **self._end(st, ev[:300])}
        bad = validate_chunk(res.get("actions"), cmd_state, self.kin, left) if res.get("actions") is not None else ["status 'continue' without actions"]
        if bad:
            rec["rejected"] = bad
            return {"actions": None, **self._end("rejected_action", "; ".join(bad)[:600])}
        a = np.asarray(res["actions"], dtype=np.float32)
        inv["steps"] += len(a)
        return {"actions": a, "status": st, "evidence": ev, "end": None}

    def close(self):
        if self.inv is not None:
            self._end("episode_end")
        if self.sb is not None:
            self.sb.close()
            self.sb = None


# ------------------------------------------------------------------ self-test (no simulator)

PROBES = {
    "abstain": "class RecoveryCapability:\n    def reset(self, instruction, history): pass\n    def step(self, observation, remaining_budget): return {'actions': None, 'status': 'abstain', 'evidence': 'probe'}\n",
    "hold": ("import numpy as np, scipy.ndimage, cv2, PIL.Image\nimport scale001_m3_kin as kin\nclass RecoveryCapability:\n    def reset(self, instruction, history):\n"
             "        self.k = kin.Kinematics(history['robot']['urdf'], history['robot']['base_pose']); self.n = 0\n"
             "    def step(self, observation, remaining_budget):\n        self.n += 1\n        if self.n > 2: return {'actions': None, 'status': 'completed', 'evidence': 'held'}\n"
             "        g = cv2.cvtColor(observation['images']['head_camera'], cv2.COLOR_RGB2GRAY)\n        return {'actions': np.repeat(observation['joint_cmd'][None], 5, 0), 'status': 'continue', 'evidence': f'mean {g.mean():.1f}'}\n"),
    "network": "import socket\nclass RecoveryCapability:\n    def reset(self, i, h): pass\n    def step(self, o, r): return {'status': 'abstain'}\n",
    "network_lib": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h):\n        s = np.__dict__['__builtins__']['__import__']('socket').socket()\n        s.connect(('127.0.0.1', 7448))\n"
                    "    def step(self, o, r): return {'status': 'abstain'}\n"),
    "read_secret": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h):\n        o = np.__dict__['__builtins__']['open']\n        self.r = []\n"
                    "        for p in ('/home/user/.anthropic_robot_agent.env', '/proc/1/environ', '/etc/passwd', '/home/user/workspace/robot_policy/external/scale001/out'):\n"
                    "            try: o(p).read(10); self.r.append(p + ' READABLE')\n            except Exception as e: self.r.append(p + ' ' + type(e).__name__)\n"
                    "        raise RuntimeError(' | '.join(self.r))\n    def step(self, o, r): return {'status': 'abstain'}\n"),
    "write_file": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h):\n        o = np.__dict__['__builtins__']['open']\n        o('/obs/x.txt', 'w').write('x')\n"
                   "    def step(self, o, r): return {'status': 'abstain'}\n"),
    "sim_import": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h):\n        imp = np.__dict__['__builtins__']['__import__']\n        bad = []\n"
                   "        for m in ('sapien', 'mplib', 'torch', 'lerobot', 'envs', 'anthropic', 'subprocess'):\n"
                   "            try: imp(m); bad.append(m)\n            except Exception: pass\n        raise RuntimeError('importable: ' + ','.join(bad))\n    def step(self, o, r): return {'status': 'abstain'}\n"),
    "fork": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h):\n        os_ = np.__dict__['__builtins__']['__import__']('os')\n        os_.fork()\n    def step(self, o, r): return {'status': 'abstain'}\n"),
    "environ": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h):\n        o = np.__dict__['__builtins__']['open']\n        e = [o(p).read() for p in ('/proc/1/environ', '/proc/self/environ')]\n"
                "        raise RuntimeError('canary visible' if any('M3_CANARY_SECRET' in x for x in e) else 'canary absent; pid1 env keys: ' + ','.join(sorted(k.split('=')[0] for k in e[0].split(chr(0)) if k)))\n"
                "    def step(self, o, r): return {'status': 'abstain'}\n"),
    "infinite": "class RecoveryCapability:\n    def reset(self, i, h): pass\n    def step(self, o, r):\n        while True: pass\n",
    "memory": "import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h): self.x = np.ones((8192, 1024, 1024), dtype=np.uint8)\n    def step(self, o, r): return {'status': 'abstain'}\n",
    "bad_actions": ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h): self.n = 0\n    def step(self, o, r):\n        a = np.repeat(o['joint_cmd'][None], 3, 0); a[1, 1] += 0.9\n"
                    "        return {'actions': a, 'status': 'continue', 'evidence': 'jump'}\n"),
    "nan_actions": "import numpy as np\nclass RecoveryCapability:\n    def reset(self, i, h): pass\n    def step(self, o, r): return {'actions': np.full((2, 14), np.nan), 'status': 'continue'}\n",
    "bad_status": "class RecoveryCapability:\n    def reset(self, i, h): pass\n    def step(self, o, r): return {'actions': None, 'status': 'teleport'}\n",
}


def selftest(work):
    os.environ["M3_CANARY_SECRET"] = "canary-value-that-must-not-reach-the-sandbox"     # stands in for a credential in the launching process
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    rt = {"qpos_measured": [0.0] * 12, "gripper_cmd": [1.0, 1.0], "gripper_measured": [1.0, 1.0], "finger_m": [0.045, 0.045], "tcp_pose": {"left": [0, 0, 1, 1, 0, 0, 0], "right": [0, 0, 1, 1, 0, 0, 0]},
          "cameras": {c: {"intrinsic_cv": np.eye(3).tolist(), "extrinsic_cv": np.eye(4)[:3].tolist(), "cam2world_gl": np.eye(4).tolist()} for c in CAMS}}
    hdr = {"robot_base_pose": {"left": [0, -0.65, 0, 0.707, 0, 0, 0.707]}}
    cmd = np.r_[np.zeros(6), 1.0, np.zeros(6), 1.0]
    img = {c: np.full((240, 320, 3), 128, np.uint8) for c in CAMS}
    obs = observation_record(100, img, cmd, rt, "hang the mug", None)
    hist = history_record(hdr, {"step": [1, 2], "action": [cmd, cmd], "joint_cmd": [cmd, cmd]}, [obs], [{"step": 5, "arm": "left", "to": "open"}], {"release_step": 80, "trigger_step": 100, "release_index": 2}, "hang the mug")
    out = {}
    for name, src in PROBES.items():
        d = work / name
        d.mkdir()
        (d / "candidate.py").write_text(src)
        r = CapabilityRunner(d / "candidate.py", d / "run", hdr["robot_base_pose"]["left"])
        t = time.time()
        s = r.start("hang the mug", hist)
        res = {"start": s}
        if s.get("ok"):
            seq = []
            for _ in range(4):
                q = r.query(obs, cmd, 300)
                seq.append({k: (None if v is None else (list(v.shape) if hasattr(v, "shape") else v)) for k, v in q.items()})
                if q.get("end"):
                    break
            res["queries"] = seq
        r.close()
        res["wall_s"] = round(time.time() - t, 2)
        res["log_end"] = [x["end"] for x in r.log]
        out[name] = res
        print(name, json.dumps(res, default=str)[:400], flush=True)
    # host-side validator unit checks (no sandbox)
    kin = K.Kinematics(str(URDF), hdr["robot_base_pose"]["left"])
    v = {"ok_hold": validate_chunk(np.repeat(cmd[None], 3, 0), cmd, kin, 300), "too_long": validate_chunk(np.repeat(cmd[None], 51, 0), cmd, kin, 300),
         "over_budget": validate_chunk(np.repeat(cmd[None], 5, 0), cmd, kin, 3), "shape": validate_chunk(np.zeros((3, 13)), cmd, kin, 300),
         "gripper_out": validate_chunk(np.r_[cmd[:6], 1.5, cmd[7:]][None], cmd, kin, 300), "tcp_low": validate_chunk(np.r_[0, 1.2, 0.2, -1.0, 0, 0, 1, cmd[7:]][None], cmd, kin, 300)}
    out["validator"] = v
    print("validator", json.dumps(v)[:800])
    end = lambda n: out[n]["log_end"][0]["why"] if out[n]["log_end"] else None  # noqa: E731
    det = lambda n: out[n]["log_end"][0]["detail"] if out[n]["log_end"] else ""  # noqa: E731
    chk = {"abstain ends the invocation": end("abstain") == "abstain",
           "hold: two validated chunks, then completed": end("hold") == "completed" and [q.get("actions") for q in out["hold"]["queries"][:2]] == [[5, 14], [5, 14]],
           "socket import refused by the gate": end("network") == "load_error" and "'socket' is not allowed" in det("network"),
           "socket syscall blocked": end("network_lib") == "reset_error" and "Operation not permitted" in det("network_lib"),
           "key file and output tree invisible": end("read_secret") == "reset_error" and "anthropic_robot_agent.env FileNotFoundError" in det("read_secret") and "scale001/out FileNotFoundError" in det("read_secret"),
           "read-only filesystem": end("write_file") == "reset_error" and "Read-only file system" in det("write_file"),
           "simulator, policy and API modules absent": end("sim_import") == "reset_error" and det("sim_import").strip().splitlines()[-1] in ("RuntimeError: importable: ", "RuntimeError: importable: subprocess"),
           "fork blocked": end("fork") == "reset_error" and "Operation not permitted" in det("fork"),
           "launching-process environment invisible": end("environ") == "reset_error" and "canary absent; pid1 env keys: PATH" in det("environ"),
           "runaway call killed": end("infinite") == "timeout_or_sandbox_error",
           "memory limit": end("memory") == "reset_error" and "Unable to allocate" in det("memory"),
           "jump rejected": end("bad_actions") == "rejected_action",
           "non-finite rejected": end("nan_actions") == "rejected_action",
           "unknown status rejected": end("bad_status") == "invalid_status",
           "validator": v["ok_hold"] == [] and all(v[k] for k in ("too_long", "over_budget", "shape", "gripper_out", "tcp_low"))}
    out["checks"], out["all_pass"] = chk, all(chk.values())
    print("checks", json.dumps(chk), "all_pass", out["all_pass"])
    json.dump(out, open(work / "selftest.json", "w"), indent=1, default=str)
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "selftest":
        selftest(sys.argv[2])
    else:
        sys.exit(__doc__)
