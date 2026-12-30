#!/usr/bin/env python3
"""SCALE001-M3-P2 offline runner for `detect_object_rgbd` providers (policy-venv; CPU; no simulator, no model call).

  python scale001_p2_runner.py run <provider.py> <partition> <condition> <out.jsonl> [--items items.json] [--reverse]

The provider runs in the M3 capability sandbox (scale001_m3_runtime.open_sandbox, unchanged: bwrap + seccomp, clean
environment, no network, read-only binds): /cap = the provider's directory and /src/<collection> = the partition's
provider-input directories ONLY (P1 / D1 agent views or P2 inputs/; never a label directory). STATELESS by
construction: the provider source is compiled once and EXECUTED AFRESH FOR EVERY ITEM (new module globals, new
ObjectDetector instance), so no previous output, position or observation can be carried over. One cell per item;
latency = host wall clock of the cell (loading the image + executing the module + detect()). Exceptions, timeouts and
malformed outputs are runner errors (the sandbox is reopened). Masks leave the sandbox run-length encoded. Sandbox
peak memory = max VmHWM over the sandbox process tree, read by the host before close.

Observation: {"camera": "head_camera", "rgb", "depth" (None under rgb), "K", "E"}; query {"description": "mug"}.
Conditions: rgbd, rgb (no depth), depth_noise, depth_edges, depth_holes (the frozen P1 perturbations, seeded by item)."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402
import scale001_p1_runner as RN  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402

CAM = "head_camera"
CONDITIONS = {"rgbd": "raw", "rgb": "none", "depth_noise": "noise", "depth_edges": "edges", "depth_holes": "holes"}
CELL_S = 10.0
QUERY = {"description": "mug"}
SENT = RT.SENT
PRELUDE = RN.PRELUDE + r'''
_D = {}
def p2_load(path):
    src = open(path).read()
    _D["code"] = compile(src, "provider.py", "exec")
    g = {"__name__": "__provider__", "__builtins__": __builtins__}
    exec(_D["code"], g)
    cls = g.get("ObjectDetector")
    if cls is None:
        raise RuntimeError("the provider defines no class ObjectDetector")
    return {"capabilities": _j.loads(_j.dumps(getattr(cls, "CAPABILITIES", None), default=str))}
def _rle(m):
    np = __import__("numpy")
    f = np.asarray(m).astype(bool).reshape(-1)
    ch = np.flatnonzero(f[1:] != f[:-1]) + 1
    b = np.concatenate([[0], ch, [f.size]])
    return [int(f[0])] + [int(x) for x in np.diff(b)]
def p2_item(path, depth_mode, seed, query):
    np = __import__("numpy")
    z = np.load(path)
    obs = {"camera": "head_camera", "rgb": np.array(z["rgb_head_camera"]), "K": np.array(z["K_head_camera"]), "E": np.array(z["E_head_camera"]),
           "depth": None if depth_mode == "none" else _perturb(np, np.array(z["depth_head_camera"]), depth_mode, seed)}
    g = {"__name__": "__provider__", "__builtins__": __builtins__}
    exec(_D["code"], g)                                   # fresh module and instance for every item: stateless
    out = g["ObjectDetector"]().detect(obs, dict(query))
    if not isinstance(out, dict):
        return {"error": "detect() returned %s, not a dict" % type(out).__name__}
    r = {"status": str(out.get("status"))}
    b = out.get("bbox")
    if b is not None:
        try:
            b = [int(round(float(v))) for v in np.asarray(b, dtype=np.float64).reshape(-1)]
            r["bbox"] = [max(0, min(319, b[0])), max(0, min(239, b[1])), max(0, min(319, b[2])), max(0, min(239, b[3]))] if len(b) == 4 else None
        except Exception:
            r["bbox"] = None
    m = out.get("mask")
    if m is not None:
        m = np.asarray(m)
        r["mask_rle"] = _rle(m) if m.shape == (240, 320) else None
    if out.get("confidence") is not None:
        try:
            r["confidence"] = float(min(1.0, max(0.0, float(out["confidence"]))))
        except Exception:
            pass
    r["note"] = str(out.get("note", ""))[:160]
    return r
'''


def tree_hwm_kb(pid):
    """Peak resident memory (VmHWM, kB) of the largest process in the sandbox tree rooted at pid, read by the HOST
    from /proc (the sandbox's import guard forbids `resource`; nothing is added to the sandbox)."""
    best, todo = 0, [pid]
    while todo:
        q = todo.pop()
        try:
            for ln in open(f"/proc/{q}/status"):
                if ln.startswith("VmHWM:"):
                    best = max(best, int(ln.split()[1]))
            for t in Path(f"/proc/{q}/task").iterdir():
                todo += [int(c) for c in (t / "children").read_text().split()]
        except (OSError, ValueError):
            pass
    return best


def seed_of(item):
    return int(hashlib.sha256(f"scale001-p2|perturb|{item}".encode()).hexdigest()[:8], 16)


class Runner:
    def __init__(self, provider, part):
        self.provider, self.part = Path(provider).resolve(), part
        self.roots = {coll: inp for _, coll, inp, _ in S.roots(part)}
        self.sb, self.capabilities, self.reopened, self.rss_kb = None, None, 0, 0

    def _open(self):
        binds = [(self.provider.parent, "/cap")] + [(inp, f"/src/{coll}") for coll, inp in self.roots.items()]
        self.sb = RT.open_sandbox(binds, limits={"cell_timeout_s": CELL_S})
        r = self.sb.run_cell(PRELUDE)
        if r["error"]:
            raise RuntimeError("runner prelude failed: " + r["error"][-300:])
        res, err, _, _ = RT._cell(self.sb, f"print({SENT!r} + _j.dumps(p2_load('/cap/{self.provider.name}')))")
        if err:
            raise RuntimeError("provider load failed: " + err[-600:])
        self.capabilities = res["capabilities"]

    def close(self):
        if self.sb is not None:
            self.rss_kb = max(self.rss_kb, tree_hwm_kb(self.sb.proc.pid))
            self.sb.close()
            self.sb = None

    def item(self, iid, cond):
        src, coll, ep, step = iid.split("/")
        rec = {"item": iid, "condition": cond}
        try:
            if self.sb is None:
                self._open()
            res, err, _, wall = RT._cell(self.sb, f"print({SENT!r} + _j.dumps(p2_item('/src/{coll}/{ep}/{step}.npz', {CONDITIONS[cond]!r}, {seed_of(iid)}, {QUERY!r})))")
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
        return rec


def run(provider, part, cond, out_path, only=None, reverse=False):
    ids = S.items(part)
    if only is not None:
        ids = [i for i in ids if i in only]
    if reverse:
        ids = ids[::-1]
    t0 = time.time()
    rn = Runner(provider, part)
    try:
        with open(out_path, "w") as fo:
            for iid in ids:
                fo.write(json.dumps(rn.item(iid, cond)) + "\n")
    finally:
        rn.close()
    summary = {"provider_sha256": hashlib.sha256(Path(provider).read_bytes()).hexdigest(), "partition": part, "condition": cond, "items": len(ids), "wall_s": round(time.time() - t0, 1),
               "capabilities": rn.capabilities, "sandbox_reopened": rn.reopened, "sandbox_peak_rss_mb": round(rn.rss_kb / 1024, 1), "host_peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(json.dumps(summary))
    return summary


def determinism_items(part, n=24):
    return sorted(S.items(part), key=lambda i: hashlib.sha256(f"scale001-p2|determinism|{i}".encode()).hexdigest())[:n]


def determinism(provider, part, work):
    """Re-run 24 frozen items in reverse order in a fresh sandbox; status and bbox must equal the forward run."""
    ids = determinism_items(part)
    a, b = Path(work) / "det_fwd.jsonl", Path(work) / "det_rev.jsonl"
    run(provider, part, "rgbd", a, set(ids))
    run(provider, part, "rgbd", b, set(ids), reverse=True)
    A = {e["item"]: (e.get("status"), e.get("bbox"), e.get("error") is not None) for e in map(json.loads, open(a))}
    B = {e["item"]: (e.get("status"), e.get("bbox"), e.get("error") is not None) for e in map(json.loads, open(b))}
    diff = [i for i in ids if A.get(i) != B.get(i)]
    return {"items": len(ids), "differences": diff, "ok": not diff}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run" and len(a) >= 5:
        only = set(json.load(open(a[a.index("--items") + 1]))) if "--items" in a else None
        run(a[1], a[2], a[3], a[4], only, "--reverse" in a)
    else:
        sys.exit(__doc__)
