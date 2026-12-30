#!/usr/bin/env python3
"""SCALE001-M3-P1 offline runner for `localize_object` providers (policy-venv; no simulator, no GPU, no model call).

  python scale001_p1_runner.py stage <collection_dir> [...]
        -> out/p1/views/<partition>/<collection>/<episode tag>/s<step>.npz : exactly the provider inputs of each
           keyframe (rgb_/depth_/K_/E_<cam>, step, qpos/gripper/tcp proprioception from the runtime record of the same
           step), the partition looked up by scene in docs/scale001/p1/diagnostic_scenes.json. Built only from the
           RGB-D sensor stream and the runtime record; the label stream is never read. Episodes of undeclared scenes
           are not staged.
  python scale001_p1_runner.py run <provider.py> <out.jsonl> <condition> <view_dir> [<view_dir> ...] [--items items.json]
        (a view_dir is views/<partition>/<collection>; item ids are "<collection>/<episode tag>/s<step>")

The provider runs in the M3 capability sandbox (scale001_m3_runtime.open_sandbox: bwrap + seccomp, clean environment,
no network, read-only binds of /cap = the provider's directory and /view = one agent_view directory; numpy, scipy,
cv2, PIL only). One cell per keyframe; the latency of an item is the host-side wall clock of its cell (includes loading
the keyframe). An exception, timeout or malformed output is recorded as a runner error for that item and the sandbox
is re-opened (history is lost, as it would be at run time). reset() is called at the start of each episode; keyframes
of an episode are given in step order, so `history` is whatever the provider keeps between calls.

Provider contract (localize_object interface 1, docs/scale001/p1/localize_object_interface.md):
    class ObjectLocalizer:
        CAPABILITIES = {...}                     # declared reliable outputs
        def reset(self): ...
        def localize(self, observation, query) -> dict
CONDITIONS (declared; the frozen protocol names the primary one):
    rgbd             all three cameras, RGB + depth as recorded               (primary)
    rgb              all three cameras, RGB only (depth None)
    head_rgbd        head camera only, RGB + depth
    depth_noise      as rgbd, depth + N(0, (0.001 + 0.002 z^2) m), axial, per pixel
    depth_edges      as rgbd, pixels within 1 px of a depth discontinuity > 2 cm set to 0 (flying-pixel removal)
    depth_holes      as rgbd, 8 % random pixel dropout plus 3 random rectangular holes per image (10-40 px)
Perturbations are seeded by (item id, camera) so every candidate sees the same perturbed inputs."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402

CAMS = ("head_camera", "left_camera", "right_camera")
CONDITIONS = {"rgbd": (CAMS, "raw"), "rgb": (CAMS, "none"), "head_rgbd": (("head_camera",), "raw"), "depth_noise": (CAMS, "noise"),
              "depth_edges": (CAMS, "edges"), "depth_holes": (CAMS, "holes")}
CELL_S = 10.0
QUERY = {"description": "mug"}
SENT = RT.SENT

PRELUDE = r'''
import json as _j
_P = {}
def p1_load(path):
    src = open(path).read()
    g = {"__name__": "__provider__", "__builtins__": __builtins__}
    exec(compile(src, "provider.py", "exec"), g)
    cls = g.get("ObjectLocalizer")
    if cls is None:
        raise RuntimeError("the provider defines no class ObjectLocalizer")
    _P["obj"] = cls()
    return {"capabilities": _j.loads(_j.dumps(getattr(_P["obj"], "CAPABILITIES", None), default=str))}
def p1_reset():
    r = getattr(_P["obj"], "reset", None)
    if r is not None:
        r()
    return "reset"
def _perturb(np, d, mode, seed):
    if mode == "raw":
        return d
    rng = np.random.default_rng(seed)
    d = d.copy()
    v = d > 0
    if mode == "noise":
        d[v] = d[v] + rng.normal(0.0, 1.0, int(v.sum())) * (0.001 + 0.002 * d[v] ** 2)
    elif mode == "edges":
        p = np.pad(d, 1, mode="edge")
        jump = np.zeros(d.shape, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                jump |= np.abs(p[1 + dy:1 + dy + d.shape[0], 1 + dx:1 + dx + d.shape[1]] - d) > 0.02
        d[jump] = 0.0
    elif mode == "holes":
        d[rng.random(d.shape) < 0.08] = 0.0
        for _ in range(3):
            h, w = rng.integers(10, 41, 2)
            y, x = rng.integers(0, d.shape[0] - h), rng.integers(0, d.shape[1] - w)
            d[y:y + h, x:x + w] = 0.0
    return d.astype(np.float32)
def _num(np, x, n):
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    return [float(v) for v in a] if a.shape == (n,) else None
def p1_item(path, cams, depth_mode, seeds, query):
    np = __import__("numpy")
    z = np.load(path)
    obs = {"step": int(z["step"]), "frame": "world", "cameras": {},
           "proprio": {k: np.array(z[k]) for k in ("qpos", "gripper", "tcp_left", "tcp_right") if k in z.files}}
    for c in cams:
        obs["cameras"][c] = {"rgb": np.array(z["rgb_" + c]), "depth": None if depth_mode == "none" else _perturb(np, np.array(z["depth_" + c]), depth_mode, seeds[c]),
                             "K": np.array(z["K_" + c]), "E": np.array(z["E_" + c])}
    out = _P["obj"].localize(obs, dict(query))
    if not isinstance(out, dict):
        return {"error": "localize() returned %s, not a dict" % type(out).__name__}
    r = {"status": str(out.get("status")), "frame": str(out.get("frame", "world"))}
    if out.get("position") is not None:
        r["position"] = _num(np, out["position"], 3)
        if r["position"] is None:
            r["status_note"] = "position is not a 3-vector"
    if out.get("uncertainty_m") is not None:
        try:
            r["uncertainty_m"] = float(out["uncertainty_m"])
        except Exception:
            pass
    kp = out.get("keypoints")
    if isinstance(kp, dict) and kp.get("handle") is not None:
        h = _num(np, kp["handle"], 3)
        if h is not None:
            r["keypoints"] = {"handle": h}
    if out.get("axis") is not None:
        r["axis"] = _num(np, out["axis"], 3)
    r["note"] = str(out.get("note", ""))[:200]
    return r
'''


# ------------------------------------------------------------------ staging (no labels)
VIEWS = Path("/home/user/workspace/robot_policy/external/scale001/out/p1/views")
DECL = ROOT / "docs/scale001/p1/diagnostic_scenes.json"


def partition_of():
    d = json.load(open(DECL))
    return {sc: part for part, scenes in d["partitions"].items() for sc in scenes}


def stage(coll):
    coll, part_of = Path(coll), partition_of()
    n, skipped = {}, []
    for sd in sorted((coll / "sensor").glob("sensor_*")):
        tag = sd.name[len("sensor_"):]
        task, rest = tag.split("_seed")
        part = part_of.get(f"{task}|{int(rest.split('_ep')[0])}")
        if part is None:
            skipped.append(tag)
            continue
        rtf = coll / "rt" / f"rt_{tag}.jsonl"
        rt = {}
        if rtf.exists():
            for r in map(json.loads, open(rtf)):
                if "step" in r:
                    rt[r["step"]] = r
        od = VIEWS / part / coll.name / tag
        od.mkdir(parents=True, exist_ok=True)
        for f in sorted(sd.glob("s*.npz")):
            z = dict(np.load(f))
            r = rt.get(int(z["step"]))
            if r is not None:
                z["qpos"] = np.asarray(r["qpos_measured"], np.float64)
                z["gripper"] = np.asarray(r["gripper_measured"], np.float64)
                z["tcp_left"], z["tcp_right"] = (np.asarray(r["tcp_pose"][a], np.float64) for a in ("left", "right"))
            for c in CAMS:
                z.pop(f"c2w_gl_{c}", None)
            np.savez_compressed(od / f.name, **z)
            n[part] = n.get(part, 0) + 1
    for p in n:
        write_index(p)
    print(json.dumps({"collection": coll.name, "staged_keyframes": n, "undeclared_scene_episodes_skipped": skipped}))
    return [VIEWS / p / coll.name for p in n]


def write_index(part):
    """views/<partition>/index.json: item ids per collection and episode (no labels; the analysis sandbox cannot list
    directories because its import gate has no os module)."""
    idx = {}
    for v in sorted(p for p in (VIEWS / part).iterdir() if p.is_dir()):
        idx[v.name] = {ep.name: [f.stem for f in sorted(ep.glob("s*.npz"))] for ep in sorted(p for p in v.iterdir() if p.is_dir())}
    (VIEWS / part / "index.json").write_text(json.dumps({"layout": "/data/<collection>/<episode>/<step>.npz", "collections": idx}))


ALLOWED_KEYS = {"step", "qpos", "gripper", "tcp_left", "tcp_right"} | {f"{k}_{c}" for k in ("rgb", "depth", "K", "E") for c in CAMS}


def audit_view(view_dir):
    """Information boundary of one agent_view directory (what a sandbox can see): only whitelisted arrays, no file
    other than keyframe .npz files, and no path naming labels, masks, poses or segmentation."""
    bad, n = [], 0
    for f in Path(view_dir).rglob("*"):
        if f.is_dir():
            continue
        low = str(f.relative_to(view_dir)).lower()
        if f.suffix != ".npz" or any(w in low for w in ("label", "mask", "priv", "pose", "seg")):
            bad.append(f"unexpected file {low}")
            continue
        keys = set(np.load(f).files)
        n += 1
        if keys - ALLOWED_KEYS:
            bad.append(f"{low}: keys {sorted(keys - ALLOWED_KEYS)}")
    return {"view": str(view_dir), "files": n, "violations": bad}


def item_id(view_dir, tag, step_file):
    return f"{Path(view_dir).name}/{tag}/{Path(step_file).stem}"


def _seed(item, cam):
    return int(hashlib.sha256(f"scale001-p1|perturb|{item}|{cam}".encode()).hexdigest()[:8], 16)


class Runner:
    def __init__(self, provider, view_dir, condition):
        self.provider, self.view, self.cond = Path(provider).resolve(), Path(view_dir).resolve(), condition
        self.sb, self.capabilities, self.reopened = None, None, 0

    def _open(self):
        self.sb = RT.open_sandbox([(self.provider.parent, "/cap"), (self.view, "/view")], limits={"cell_timeout_s": CELL_S})
        r = self.sb.run_cell(PRELUDE)
        if r["error"]:
            raise RuntimeError("runner prelude failed: " + r["error"][-300:])
        res, err, prints, wall = RT._cell(self.sb, f"print({SENT!r} + _j.dumps(p1_load('/cap/{self.provider.name}')))")
        if err:
            raise RuntimeError("provider load failed: " + err[-600:])
        self.capabilities = res["capabilities"]

    def close(self):
        if self.sb is not None:
            self.sb.close()
            self.sb = None

    def episode(self, tag, only=None):
        cams, mode = CONDITIONS[self.cond]
        out = []
        files = sorted((self.view / tag).glob("s*.npz"))
        first = True
        for f in files:
            iid = item_id(self.view, tag, f)
            if only is not None and iid not in only:
                continue
            rec = {"item": iid, "condition": self.cond}
            try:
                if self.sb is None:
                    self._open()
                    first = True
                if first:
                    _, err, _, _ = RT._cell(self.sb, f"print({SENT!r} + _j.dumps(p1_reset()))")
                    if err:
                        raise RuntimeError("reset failed: " + err[-400:])
                    first = False
                seeds = {c: _seed(iid, c) for c in cams}
                res, err, prints, wall = RT._cell(self.sb, f"print({SENT!r} + _j.dumps(p1_item('/view/{tag}/{f.name}', {list(cams)!r}, {mode!r}, {seeds!r}, {QUERY!r})))")
                rec["latency_s"] = round(wall, 4)
                if err:
                    rec["error"] = err.strip().splitlines()[-1][:300] if err.strip() else "error"
                elif not isinstance(res, dict):
                    rec["error"] = "no result"
                else:
                    rec.update(res)
            except RT.CS.SandboxError as e:
                rec["error"] = f"sandbox: {e}"[:300]
                self.sb, self.reopened = None, self.reopened + 1
            except RuntimeError as e:
                rec["error"] = str(e)[:300]
                self.close()
                self.reopened += 1
            out.append(rec)
        return out


def run(provider, out_path, condition, views, items=None):
    only = set(json.load(open(items))) if items else None
    t0 = time.time()
    n, caps = 0, None
    with open(out_path, "w") as fo:
        for v in views:
            v = Path(v)
            rn = Runner(provider, v, condition)
            try:
                for ep in sorted(p.name for p in v.iterdir() if p.is_dir()):
                    for rec in rn.episode(ep, only):
                        fo.write(json.dumps(rec) + "\n")
                        n += 1
                caps = rn.capabilities
            finally:
                rn.close()
    summary = {"provider_sha256": hashlib.sha256(Path(provider).read_bytes()).hexdigest(), "condition": condition, "items": n, "wall_s": round(time.time() - t0, 1), "capabilities": caps}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "stage":
        for c in a[1:]:
            for v in stage(c):
                print(json.dumps(audit_view(v)))
    elif a and a[0] == "run":
        items = None
        if "--items" in a:
            k = a.index("--items")
            items, a = a[k + 1], a[:k] + a[k + 2:]
        run(a[1], a[2], a[3], a[4:], items)
    else:
        sys.exit(__doc__)
