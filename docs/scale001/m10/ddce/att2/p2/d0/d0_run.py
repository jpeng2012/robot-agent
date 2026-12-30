#!/usr/bin/env python3
"""ATT2-P2 D0 (turn 153): live determinism diagnostic. Decision rules: d0_criterion.json (frozen before any live data).

  python3 d0_run.py preflight                 static checks + GPU idle (CPU; no simulator)
  python3 d0_run.py launch                    Part 1, the frozen D3 verdict, then (only if it allows) the pilot
  python3 d0_run.py worker PART MODE OUTDIR   one process (robocasa interpreter; started by `launch` only)
  python3 d0_run.py analyze                   re-derive every verdict from the rows (CPU)

PART part1 (MODE D): list indices 0 and 10 under the frozen P2 stack + F060 Tap; at the first diagnosed refused move:
  D3 (R0, O x20, C x5, F x3, H1-H4 x3), D2 (action replay A, A', B after the probe chain), and at the first two policy
  requests D1 (identical request x3, a previous request again) and the action effect of re-rendered images.
PART pilot (MODE U1 | U2 | T): list indices 10 then 0, one process per mode, in that order. U1 records; U2 and T
  substitute U1's fixed-camera images under the frozen exact matching rule; T runs as the Stage 0 T worker (stack, Tap,
  references).

The frozen P2 files, the V2 workers and F060 are imported unchanged. The GO record GO_d0.json (written on the user's
instruction) pins this file's and the criterion's hashes. One worker at a time; worker-hours are summed process wall time."""
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
ATT2 = P2.parent
ROOT = ATT2.parents[4]
sys.path.insert(0, str(ATT2))
sys.path.insert(0, str(P2))
import att2p2_run as RUN  # noqa: E402  (frozen-run helpers: preflight checks, episodes, comparator; imported unchanged)

CRIT_FILE = HERE / "d0_criterion.json"
CRIT = json.loads(CRIT_FILE.read_text())
GO = HERE / "GO_d0.json"
OUT = ROOT / "out/att2p2_d0"
FIXED = tuple(CRIT["substitution"]["fixed_cameras"])
PART1_KEYS, PILOT_KEYS = (0, 10), (10, 0)                               # list indices, in run order
N_O, N_C, N_F, N_H = 20, 5, 3, 3
REPLAY_STEPS = 150
D1_CALLS, D1_REPEATS, RERENDERS = 2, 3, 5
CAP_H_DEFAULT = 0.5
GPU_IDLE_MAX_USED_MB = 2000
META_FIELDS = ("call", "step", "digest", "camcfg", "state", "goal", "seed", "client_seed", "client_calls", "skill", "task")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def asha(a):
    a = np.ascontiguousarray(np.asarray(a))
    return sha(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())


# ------------------------------------------------------------------ pure rules (tested on CPU; d0_criterion.json)
def img_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return {"pixels": -1, "max_grey": 256, "positions": [], "pre_max_abs": float("inf"), "shape_mismatch": [list(a.shape), list(b.shape)]}
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    px = d.max(-1) > 0 if d.ndim == 3 else d > 0
    pre = np.abs(a.astype(np.float32) / np.float32(255.0) - b.astype(np.float32) / np.float32(255.0))
    return {"pixels": int(px.sum()), "max_grey": int(d.max()) if d.size else 0, "positions": np.argwhere(px)[:64].tolist(),
            "pre_max_abs": float(pre.max()) if pre.size else 0.0}


def d3_verdict(states):
    """states: {name: {"reached": bool, "O"|"C"|"F"|"H1".."H4": [ {cam: img_diff vs R0} per render ]}}."""
    out, contamination, inconclusive = {"per_state": {}}, [], []
    reached = [n for n, s in states.items() if s.get("reached")]
    if not reached:
        return {**out, "verdict": "inconclusive", "why": ["no state reached"]}
    for name in reached:
        s = states[name]
        base = (s.get("O") or []) + (s.get("C") or []) + (s.get("F") or [])
        if not base:
            inconclusive.append(f"{name}: no baseline renders")
            continue
        cams = sorted(base[0])
        E = {c: max(r[c]["pixels"] for r in base) for c in cams}
        G = {c: max(r[c]["max_grey"] for r in base) for c in cams}
        ps = out["per_state"][name] = {"E": E, "G": G, "conditions": {}}
        for h in ("H1", "H2", "H3", "H4"):
            rs = s.get(h) or []
            exc = [any(r[c]["pixels"] > E[c] or r[c]["max_grey"] > G[c] for c in cams) for r in rs]
            ps["conditions"][h] = {"renders": len(rs), "exceeding": int(sum(exc)),
                                   "max_pixels": {c: max([r[c]["pixels"] for r in rs] or [0]) for c in cams},
                                   "max_grey": {c: max([r[c]["max_grey"] for r in rs] or [0]) for c in cams}}
            if h == "H1":
                continue
            if len(rs) != N_H:
                inconclusive.append(f"{name}: {h} ran {len(rs)} of {N_H}")
            if sum(exc) >= 2:
                contamination.append(f"{name}: {h} {sum(exc)}/{len(rs)} exceed")
            elif sum(exc) == 1:
                inconclusive.append(f"{name}: {h} 1/{len(rs)} exceeds")
    if contamination:
        return {**out, "verdict": "contamination_channel", "why": contamination + inconclusive}
    if inconclusive:
        return {**out, "verdict": "inconclusive", "why": inconclusive}
    return {**out, "verdict": "intrinsic_only", "why": []}


def match_for_substitution(u1_key, u1_call, key, meta, missed_before):
    fails = []
    if missed_before:
        fails.append("an earlier request of this episode missed")
    if key != u1_key:
        fails.append("episode")
    if u1_call is None:
        fails.append("call absent in U1")
        return False, fails
    fails += [f for f in META_FIELDS if u1_call.get(f) != meta.get(f)]
    return not fails, fails


def first_index(a, b):
    """First index where two sequences of hashable items differ (length counts)."""
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_episode(a, b):
    """a, b: {"steps": [(qpos_sha, action_sha)], "calls": [meta (+ chunk sha)], "episode": record, "final_digest": str}.
    Returns the earliest difference by kind; identical only if every part is."""
    step = first_index(a["steps"], b["steps"])
    ca = [tuple(c.get(f) for f in META_FIELDS + ("chunk",)) for c in a["calls"]]
    cb = [tuple(c.get(f) for f in META_FIELDS + ("chunk",)) for c in b["calls"]]
    call = first_index(ca, cb)
    field = None
    if call is not None and call < min(len(ca), len(cb)):
        field = [f for f, x, y in zip(META_FIELDS + ("chunk",), ca[call], cb[call]) if x != y]
    dk, dkind = RUN.first_divergence(RUN._decisions(a["episode"] or {}), RUN._decisions(b["episode"] or {}))
    final = a.get("final_digest") == b.get("final_digest")
    return {"identical": step is None and call is None and dk is None and final, "first_step": step, "first_call": call,
            "call_fields": field, "first_decision": dk, "decision_kind": dkind, "final_digest_equal": final,
            "steps": [len(a["steps"]), len(b["steps"])], "calls": [len(ca), len(cb)]}


def exercise_check(t_row):
    trs = t_row.get("traces") or []
    moves = len(((t_row.get("episode") or {}).get("moves")) or [])
    hits = [tr for tr in trs if tr.get("caller") == "replan" and moves > int(tr.get("moves_before", 10 ** 9))]
    return {"replanned_refusal_continued": bool(hits), "callers": [tr.get("caller") for tr in trs], "moves": moves,
            "moves_before": [tr.get("moves_before") for tr in trs]}


# ------------------------------------------------------------------ authorization and preflight
def impl_hashes():
    return {"d0_run.py": RUN.sha(HERE / "d0_run.py"), "d0_criterion.json": RUN.sha(CRIT_FILE),
            **{f: RUN.sha(P2 / f) for f in RUN.IMPL}}


def go_check(worker=False):
    if not GO.exists():
        return {"ok": False, "why": ["no GO_d0.json: D0 is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != "ATT2-P2-D0":
        why.append("GO_d0.json is not an ATT2-P2-D0 record")
    if g.get("frozen_sha256_file_sha256") != RUN.sha(ATT2 / "p2_frozen.sha256"):
        why.append("p2_frozen.sha256 differs")
    have = impl_hashes()
    if any((g.get("sha256") or {}).get(f) != h for f, h in have.items()):
        why.append("code or criterion differs from the authorized hashes")
    run = OUT / "RUN.json"
    if worker:
        if not run.exists() or "finished" in json.loads(run.read_text()):
            why.append("no D0 run in progress (workers are started by launch)")
    elif run.exists():
        why.append("D0 already ran (RUN.json exists): the GO is consumed")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_DEFAULT:
        why.append("no valid hard cap")
    return {"ok": not why, "why": why, "cap_h": cap}


def gpu_apps():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def preflight():
    g = RUN.gpu()
    apps = gpu_apps()
    c = {"frozen": RUN.check_frozen(), "deployed_code": RUN.check_code(), "archives": RUN.check_archives(), "episodes": RUN.check_episodes(),
         "ssd": RUN.check_ssd(), "checkpoint": RUN.check_checkpoint(), "interpreter": RUN.check_interpreter(),
         "gpu_idle": {"ok": "error" not in g and not apps and g.get("used_mb", 10 ** 6) <= GPU_IDLE_MAX_USED_MB, "gpu": g, "compute_apps": apps},
         "other_simulators": {"ok": not RUN.other_simulators(), "processes": RUN.other_simulators()},
         "p2_live_go_absent": {"ok": not RUN.GO.exists()}, "sha256": impl_hashes()}
    c["ok"] = all(v.get("ok") for v in c.values() if isinstance(v, dict) and "ok" in v)
    return c


# ------------------------------------------------------------------ live taps (worker only)
class Tee:
    """Pass-through of the policy pipe that keeps the last line written or read (the exact request and reply)."""

    def __init__(self, f):
        self.f, self.last = f, None

    def write(self, x):
        self.last = x
        return self.f.write(x)

    def readline(self):
        self.last = self.f.readline()
        return self.last

    def __getattr__(self, k):
        return getattr(self.f, k)


class Rec:
    """Per-episode recorder and (U2, T) substituter. Steps are recorded only on the deployed path: never inside a P2
    diagnostic context and never while D0's own block runs."""

    def __init__(self, mode, sim, key, B, W45, pol, u1=None, part1=False):
        self.mode, self.sim, self.key, self.B, self.W45, self.pol, self.u1, self.part1 = mode, sim, key, B, W45, pol, u1, part1
        self.active, self.paused, self.missed = True, False, False
        self.qpos, self.act, self.calls, self.chunks, self.native, self.sent = [], [], [], [], {c: [] for c in W45.CAMERAS}, {c: [] for c in W45.CAMERAS}
        self.d1 = []

    def md(self):
        s = self.sim.env.sim
        return s.model._model, s.data._data

    def camcfg(self):
        m, d = self.md()
        h = hashlib.sha256()
        for name in self.W45.CAMERAS.values():
            i = m.camera(name).id
            for a in (m.cam_pos[i], m.cam_quat[i], m.cam_fovy[i:i + 1], d.cam_xpos[i], d.cam_xmat[i]):
                h.update(np.ascontiguousarray(a).tobytes())
        r = getattr(self.sim, "_renderer", None)
        h.update(json.dumps([list(self.W45.K.IMAGE_HW), int(m.vis.quality.offsamples), getattr(r, "width", None), getattr(r, "height", None)]).encode())
        return h.hexdigest()

    def recording(self):
        import att2p2_auth as auth
        return self.active and not self.paused and not auth.FLAGS["DIAGNOSTIC_ACTIVE"] and not auth.FLAGS["RELAXED_ACTIVE"]

    def on_step(self, a):
        if self.recording():
            self.qpos.append(self.sim.env.sim.data._data.qpos.copy())
            self.act.append(np.asarray(a, float).copy())

    def meta(self, client, obs):
        m, d = self.md()
        return {"call": len(self.calls), "step": len(self.qpos), "digest": self.B.physics_digest(self.sim), "camcfg": self.camcfg(),
                "state": asha(obs["state"]), "goal": asha(obs["goal"]), "seed": int(client.seed * 1000 + client.calls), "client_seed": int(client.seed),
                "client_calls": int(client.calls), "skill": getattr(client, "skill_id", None), "task": str(getattr(client, "task", ""))}

    def before(self, client, obs):
        """A fresh request: record; in U2/T substitute U1's fixed-camera images when the frozen rule matches."""
        meta = self.meta(client, obs)
        imgs = {c: np.asarray(v).copy() for c, v in obs["images"].items()}
        for c in self.native:
            self.native[c].append(imgs[c])
        if self.mode in ("U2", "T"):
            k = meta["call"]
            u1c = self.u1["calls"][k] if k < len(self.u1["calls"]) else None
            ok, fails = match_for_substitution(self.u1["key"], u1c, self.key, meta, self.missed)
            meta["substituted"], meta["miss"] = bool(ok), fails
            if u1c is not None:
                meta["native_vs_u1"] = {c: {x: y for x, y in img_diff(imgs[c], self.u1["images"][c][k]).items() if x != "positions"} for c in imgs if c in self.u1["images"]}
            if ok:
                obs = {**obs, "images": {**obs["images"], **{c: self.u1["images"][c][k].copy() for c in FIXED}}}
            else:
                self.missed = True
        for c in self.sent:
            self.sent[c].append(np.asarray(obs["images"][c]).copy())
        self.calls.append(meta)
        return obs

    def after(self, client):
        rep = json.loads(client.proc.stdout.last)
        chunk = np.asarray(rep["chunk"], float)
        self.chunks.append(chunk)
        meta = self.calls[-1]
        meta["chunk"] = asha(chunk)
        line = client.proc.stdin.last
        if self.mode in ("U2", "T") and meta.get("substituted") and any(meta["native_vs_u1"][c]["pixels"] for c in FIXED):
            native = {c: self.native[c][-1] for c in FIXED}
            cf = self.side(client, line, native)
            meta["native_counterfactual"] = {"chunk_max_abs_vs_sent": float(np.abs(cf - chunk).max())}
        if self.part1 and meta["call"] < D1_CALLS:
            self.d1_block(client, line, chunk)

    def side(self, client, line, imgs):
        """One extra request on the stateless server (the client's own state is not touched)."""
        req = json.loads(line)
        import base64
        cams = self.W45_K28().CAMERAS
        for c, v in imgs.items():
            req["images"][cams[c]] = base64.b64encode(np.ascontiguousarray(v).tobytes()).decode()
        p = client.proc
        p.stdin.write(json.dumps(req) + "\n")
        p.stdin.flush()
        rep = json.loads(p.stdout.readline())
        assert rep["ok"], rep.get("error")
        return np.asarray(rep["chunk"], float)

    def W45_K28(self):
        import v2_f028_worker as W28
        return W28.K

    def resend(self, client, line):
        p = client.proc
        p.stdin.write(line)
        p.stdin.flush()
        rep = json.loads(p.stdout.readline())
        assert rep["ok"], rep.get("error")
        return np.asarray(rep["chunk"], float)

    def d1_block(self, client, line, chunk):
        """D1: the identical serialized request again (x3), and the first request again at the second call (server history);
        D3 action effect: the fixed cameras re-rendered at the same state (x5, plus a fresh renderer), sent when they differ."""
        out = {"call": self.calls[-1]["call"], "client": {"seed": int(client.seed), "calls": int(client.calls), "queue_after": len(client.queue),
                                                          "skill": getattr(client, "skill_id", None), "task": str(getattr(client, "task", ""))},
               "repeats_max_abs": [float(np.abs(self.resend(client, line) - chunk).max()) for _ in range(D1_REPEATS)]}
        if out["call"] == 1 and self.d1:
            out["first_request_again_max_abs"] = float(np.abs(self.resend(client, self.d1[0]["_line"]) - self.d1[0]["_chunk"]).max())
        self.paused = True
        try:
            sent = {c: self.sent[c][-1] for c in self.sent}
            variants = [self.sim.observe(images=True)["images"] for _ in range(RERENDERS)] + [fresh_render(self.sim, self.W45)]
            out["rerenders"] = []
            for k, v in enumerate(variants):
                dd = {c: {x: y for x, y in img_diff(v[c], sent[c]).items() if x != "positions"} for c in sent}
                r = {"fresh_renderer": k == RERENDERS, "diff_vs_sent": dd}
                if any(dd[c]["pixels"] for c in dd):
                    r["chunk_max_abs_vs_live"] = float(np.abs(self.side(client, line, {c: v[c] for c in v}) - chunk).max())
                out["rerenders"].append(r)
        finally:
            self.paused = False
        out["_line"], out["_chunk"] = line, chunk
        self.d1.append(out)

    def summary(self):
        return {"steps": [(asha(q), asha(a)) for q, a in zip(self.qpos, self.act)], "calls": self.calls,
                "d1": [{k: v for k, v in x.items() if not k.startswith("_")} for x in self.d1]}

    def save(self, path):
        np.savez_compressed(path, qpos=np.array(self.qpos), action=np.array(self.act), chunks=np.array(self.chunks) if self.chunks else np.zeros((0,)),
                            **{f"native_{c}": np.array(v) for c, v in self.native.items()}, **{f"sent_{c}": np.array(v) for c, v in self.sent.items()})


def fresh_render(sim, W45):
    import mujoco
    s = sim.env.sim
    r = mujoco.Renderer(s.model._model, *W45.K.IMAGE_HW)
    try:
        out = {}
        for c, name in W45.CAMERAS.items():
            r.update_scene(s.data._data, camera=name)
            out[c] = np.ascontiguousarray(r.render()).copy()
        return out
    finally:
        r.close()


def ctl_digest(sim):
    h = hashlib.sha256()
    for r in getattr(sim.env, "robots", []) or []:
        cc = getattr(r, "composite_controller", None)
        objs = [cc] + list((getattr(cc, "part_controllers", None) or {}).values())
        for o in objs:
            for k in sorted(vars(o)) if o is not None else []:
                v = vars(o)[k]
                if isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
                    h.update(k.encode() + np.ascontiguousarray(v).tobytes())
                elif isinstance(v, (bool, int, float)) and not isinstance(v, type):
                    h.update(k.encode() + repr(v).encode())
    return h.hexdigest()


def install(B, sim, rec_ref):
    """Class-level policy tap (as F062) and an instance-level step tap. Returns an undo function."""
    import v2_f028_worker as W28
    call0, step0 = W28.PolicyClient.__call__, sim.step

    def call(self_, obs, t_):
        r = rec_ref.get("rec")
        if r is None or not r.active or self_.queue:
            return call0(self_, obs, t_)
        obs = r.before(self_, obs)
        out = call0(self_, obs, t_)
        r.after(self_)
        return out

    def step(a):
        step0(a)
        r = rec_ref.get("rec")
        if r is not None:
            r.on_step(a)
    W28.PolicyClient.__call__, sim.step = call, step

    def undo():
        W28.PolicyClient.__call__ = call0
        sim.step = step0
    return undo


def replay_window(acts, events):
    """The most recent deployed move's first REPLAY_STEPS actions (steps after it: deployed overviews), else the last ones."""
    n = len(acts)
    mv = [k for k, e in enumerate(events) if e["event"] == "move"]
    if mv:
        after = sum(int(e.get("steps", 0)) for e in events[mv[-1] + 1:] if e["event"] == "overview")
        start = n - after - int(events[mv[-1]]["steps"])
        if 0 <= start < n:
            return start, acts[start:start + REPLAY_STEPS], "last deployed move"
    start = max(0, n - REPLAY_STEPS)
    return start, acts[start:], "last recorded actions"


def make_d0_stack(P, state, W45):
    class D0Stack(P.Stack):
        """The frozen stack; at the first diagnosed refused move only, D0's D3/D2 block runs around the frozen probe chain
        (which runs 3 times inside it, as H4). The deployed loop then continues from the restored S."""
        d0, rec, npz = None, None, None

        def _diagnose(self, m, i, st, tgt, kind, site):
            if kind != "refused_move" or self.d0 is not None:
                return super()._diagnose(m, i, st, tgt, kind, site)
            self.d0 = {"reached": True, "moves_before": self.n_moves, "caller": "replan" if site is self.B.plan_sites[1] else "terminal",
                       "infrastructure": None}
            self.rec.paused = True
            S = state.Snapshot(self.B, m.sim, self._roots(m))
            try:
                self._d0_block(S, m, i, st, tgt, kind, site)
            except P.SafetyStop:
                raise
            except Exception as e:                                      # recorded; the final restore below still runs
                import traceback
                self.d0["infrastructure"] = f"{type(e).__name__}: {e}"[:300]
                self.d0["traceback"] = traceback.format_exc()[-1500:]
            finally:
                ok, bad = S.restore()
                self.d0["final_restore"] = {"hash_equal": bool(ok), "problems": bad}
                self.rec.paused = False
                if not ok or bad:
                    raise P.SafetyStop(f"D0 final restore failed: {bad}"[:500])

        def _restore_or_stop(self, S, what):
            ok, bad = S.restore()
            if not ok or bad:
                raise P.SafetyStop(f"D0 restore failed after {what}: {bad}"[:500])

        def _d0_block(self, S, m, i, st, tgt, kind, site):
            B, sim, t, d0 = self.B, m.sim, self.t, self.d0
            imgs = {}

            def render():
                return {c: np.ascontiguousarray(v).copy() for c, v in sim.observe(images=True)["images"].items()}

            def diff(r):
                return {c: img_diff(r[c], R0[c]) for c in R0}
            R0 = render()
            imgs["R0"] = [R0]
            d0["d3"] = res = {}

            def cond(name, renders):
                imgs[name] = renders
                res[name] = [diff(r) for r in renders]
            cond("O", [render() for _ in range(N_O)])
            cr = []
            for _ in range(N_C):
                self._restore_or_stop(S, "C")
                cr.append(render())
            cond("C", cr)
            cond("F", [fresh_render(sim, W45) for _ in range(N_F)])
            # D2: A and A' (restore S, replay), compared below with B (after the frozen probe chain)
            start, acts, src = replay_window(self.rec.act, self.events)
            d0["d2"] = {"window_start": start, "window_steps": len(acts), "window_source": src}
            branches = {}
            for b in ("A", "A2"):
                self._restore_or_stop(S, f"D2 {b} start")
                branches[b] = self._replay(sim, acts)
            self._restore_or_stop(S, "D2 A2")
            # H1: the policy renderer draws every other camera (and the free camera), then an ordinary render
            mm = sim.env.sim.model._model
            others = [mm.camera(k).name for k in range(mm.ncam) if mm.camera(k).name not in W45.CAMERAS.values()]
            h1 = []
            for _ in range(N_H):
                for name in others + [None]:
                    sim._renderer.update_scene(sim.env.sim.data._data, camera=name if name is not None else -1)
                    sim._renderer.render()
                h1.append(render())
            cond("H1", h1)
            d0["h1_other_cameras"] = others
            # H2: the observer's diagnostic look sequence (every object, k_looks times), restore, render
            vo = self.obs[-1][0]
            h2 = []
            for _ in range(N_H):
                for _ in range(int(self.defs["k_looks"])):
                    sim.new_look()
                    vo.look(tuple(range(m.n)))
                self._restore_or_stop(S, "H2")
                h2.append(render())
            cond("H2", h2)
            # H3: overview movement, restore, render
            h3, ov = [], []
            for _ in range(N_H):
                sim.activate(t["objects"][i if i is not None else 0])
                r = self.raw["goto_overview"](sim)
                ov.append({"steps": int(r[0]), "stop": r[1], "reached": bool(r[2])})
                self._restore_or_stop(S, "H3")
                h3.append(render())
            cond("H3", h3)
            d0["h3_overview"] = ov
            # D2 B: the frozen probe chain (own snapshot, probes, exact restore + NI checks), then the same replay
            self._restore_or_stop(S, "D2 B start")
            d0["b_trace"] = len(self.traces)
            P.Stack._diagnose(self, m, i, st, tgt, kind, site)
            branches["B"] = self._replay(sim, acts)
            # H4: the frozen probe chain again, then an ordinary render
            h4 = []
            for _ in range(N_H):
                self._restore_or_stop(S, "H4 start")
                d0.setdefault("h4_traces", []).append(len(self.traces))
                P.Stack._diagnose(self, m, i, st, tgt, kind, site)
                h4.append(render())
            cond("H4", h4)
            d0["d2"]["compare"] = {"A_vs_A2": self._cmp(branches["A"], branches["A2"]), "A_vs_B": self._cmp(branches["A"], branches["B"])}
            d0["d2"]["end_digests"] = {b: v["end"] for b, v in branches.items()}
            np.savez_compressed(self.npz, **{f"{k}_{c}": np.array([r[c] for r in v]) for k, v in imgs.items() for c in v[0]},
                                **{f"d2_{b}_{f}": np.array(v[f]) for b, v in branches.items() for f in ("qpos", "qvel", "ctrl")})

        def _replay(self, sim, acts):
            mj = self.B.mj
            mm, dd = sim.env.sim.model._model, sim.env.sim.data._data
            out = {"qpos": [], "qvel": [], "ctrl": [], "rows": []}
            for a in acts:
                sim.step(a)
                out["qpos"].append(dd.qpos.copy())
                out["qvel"].append(dd.qvel.copy())
                out["ctrl"].append(dd.ctrl.copy())
                out["rows"].append({"mj": P.mj_digest(mj, mm, dd), "act": asha(dd.act), "warm": asha(dd.qacc_warmstart), "ctl": ctl_digest(sim),
                                    "contacts": json.dumps(P.mj_contact_bodies(mj, mm, dd))})
            out["end"] = state.Snapshot(self.B, sim, self._roots(self.m)).hash
            return out

        def _cmp(self, a, b):
            fields = ("mj", "act", "warm", "ctl", "contacts")
            first = {f: first_index([r[f] for r in a["rows"]], [r[f] for r in b["rows"]]) for f in fields}
            for f in ("qpos", "qvel", "ctrl"):
                first[f] = first_index([asha(x) for x in a[f]], [asha(x) for x in b[f]])
            return {"identical": all(v is None for v in first.values()) and a["end"] == b["end"], "first_differing_step": first,
                    "end_snapshot_equal": a["end"] == b["end"], "steps": [len(a["rows"]), len(b["rows"])],
                    "max_abs_qpos": float(max([np.abs(x - y).max() for x, y in zip(a["qpos"], b["qpos"])] or [0.0]))}

    return D0Stack


# ------------------------------------------------------------------ worker
def _seed_all(s):
    np.random.seed(s)
    random.seed(s)
    t = sys.modules.get("torch")
    if t is not None:
        t.manual_seed(s)


def load_u1(outdir, key):
    rows = {json.loads(x)["key"]: json.loads(x) for x in (Path(outdir) / "U1.jsonl").read_text().splitlines() if x.strip()}
    r = rows[key]
    z = np.load(Path(outdir) / f"U1__{key.replace('@', '_')}.npz")
    return {"key": key, "calls": r["rec"]["calls"], "images": {k[7:]: z[k] for k in z.files if k.startswith("native_")}}


def worker(part, mode, outdir):
    g = go_check(worker=True)
    assert g["ok"], g
    import att2p2_probe as P
    import att2p2_reference as R
    import att2p2_state as state
    B = P.RealBackend()
    import v2_f045_worker as W45
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    eps = RUN.episodes()[0]
    idx = PART1_KEYS if part == "part1" else PILOT_KEYS
    rows_path = outdir / f"{mode}.jsonl"
    ctl_a, ctl_b, switch, pol = B.H._controllers(str(outdir / f"{mode}.out"), False)
    sa, sb, _, _ = B.H._controllers(str(outdir / f"{mode}.out"), True)
    pol.proc.stdin, pol.proc.stdout = Tee(pol.proc.stdin), Tee(pol.proc.stdout)
    sims, ref = {}, {}
    D0Stack = make_d0_stack(P, state, W45)
    with open(rows_path, "a") as f:
        for li in idx:
            e = eps[li]
            t, key = e["task"], f"{e['task']['id']}@{e['level']}"
            t0 = time.time()
            sim = B.W55._sim_for(t, sims)
            ctl_a.seed = t["seed"] * 100
            ctl_a.cnt["n"] = 0
            _seed_all(t["seed"])
            u1 = load_u1(outdir, key) if mode in ("U2", "T") else None
            rec = Rec(mode, sim, key, B, W45, pol, u1=u1, part1=part == "part1")
            ref["rec"] = rec
            undo = install(B, sim, ref)
            row = {"key": key, "list_index": li, "part": part, "mode": mode, "seed": t["seed"], "level": e["level"]}
            stop = refused = None
            ep = None
            try:
                if mode in ("D", "T"):
                    stack = (D0Stack if mode == "D" else P.Stack)(B, RUN.DEFS, e["level"], key, t, ctl=(ctl_a, ctl_b, switch), di_attempts=True)
                    if mode == "D":
                        stack.rec, stack.npz = rec, outdir / f"D__{key.replace('@', '_')}__d3.npz"
                    tap = B.F60.Tap(sim, t)
                    with tap.installed():
                        stack.install(stack.current_below())
                        try:
                            ep = B.W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
                        except P.SafetyStop as x:
                            stop = str(x)
                        except P.auth.Refused as x:
                            refused = str(x)
                        finally:
                            stack.uninstall()
                    rec.active = False
                    final = B.physics_digest(sim)
                    if mode == "T" and stop is None and refused is None:
                        stack.record_check(ep)
                        if stack.m is not None:
                            try:
                                R.build(B, stack, tap, ep, (sa, sb), t, RUN.DEFS)
                            except P.SafetyStop as x:
                                stop = str(x)
                            except Exception as x:
                                row["reference_infrastructure"] = repr(x)[:300]
                    row.update({"traces": stack.traces, "events": stack.events, "auth_log": stack.reg.log})
                    if mode == "D":
                        row["d0"] = stack.d0 or {"reached": False}
                else:
                    ep = B.W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
                    rec.active = False
                    final = B.physics_digest(sim)
            finally:
                undo()
                ref["rec"] = None
            row.update({"episode": RUN._episode(ep), "final_digest": final if ep is not None else None, "safety_stop": stop,
                        "gate_refused": refused, "rec": rec.summary(), "seconds": time.time() - t0})
            rec.save(outdir / f"{mode}__{key.replace('@', '_')}.npz")
            f.write(json.dumps(row, default=RUN._jsonable) + "\n")
            f.flush()
            print(key, mode, (row["episode"] or {}).get("end"), "calls", len(rec.calls), "steps", len(rec.qpos), round(row["seconds"]), flush=True)
            if stop or refused:
                print("STOP:", stop or refused, flush=True)
                pol.close()
                sys.exit(3)
    pol.close()


# ------------------------------------------------------------------ analysis (CPU)
def rows(outdir, mode):
    p = Path(outdir) / f"{mode}.jsonl"
    return {json.loads(x)["key"]: json.loads(x) for x in p.read_text().splitlines() if x.strip()} if p.exists() else {}


def part1_verdict():
    r = rows(OUT / "part1", "D")
    states = {}
    for li in PART1_KEYS:
        key = RUN.DEFS["episodes"]["keys"][li]
        d0 = (r.get(key) or {}).get("d0") or {"reached": False}
        ok = d0.get("reached") and not d0.get("infrastructure")
        states[key] = {"reached": bool(ok), **({k: d0["d3"][k] for k in ("O", "C", "F", "H1", "H2", "H3", "H4") if k in d0.get("d3", {})} if ok else {})}
        if d0.get("reached") and d0.get("infrastructure"):
            states[key]["reached"] = True                               # reached but not fully run: conditions missing -> inconclusive by the rule
            states[key].update({k: d0.get("d3", {}).get(k, []) for k in ("O", "C", "F", "H1", "H2", "H3", "H4")})
    return d3_verdict(states)


def episode_view(row):
    return {"steps": [tuple(x) for x in row["rec"]["steps"]], "calls": row["rec"]["calls"], "episode": row["episode"], "final_digest": row["final_digest"]}


def pilot_compare(mode):
    d = OUT / "pilot"
    u1, other = rows(d, "U1"), rows(d, mode)
    out = {}
    for li in PILOT_KEYS:
        key = RUN.DEFS["episodes"]["keys"][li]
        if key in u1 and key in other:
            c = compare_episode(episode_view(u1[key]), episode_view(other[key]))
            calls = other[key]["rec"]["calls"]
            c["substituted"] = sum(bool(x.get("substituted")) for x in calls)
            c["misses"] = [(x["call"], x["miss"]) for x in calls if not x.get("substituted")][:3]
            c["native_differs_at_calls"] = [x["call"] for x in calls if any((x.get("native_vs_u1") or {}).get(cm, {}).get("pixels") for cm in FIXED)]
            cf = [x["native_counterfactual"]["chunk_max_abs_vs_sent"] for x in calls if "native_counterfactual" in x]
            c["native_counterfactual_max"] = max(cf) if cf else None
            out[key] = c
    return out


def analyze():
    res = {"part1": part1_verdict() if (OUT / "part1/D.jsonl").exists() else None}
    if (OUT / "pilot/U2.jsonl").exists():
        res["u2_control"] = pilot_compare("U2")
    if (OUT / "pilot/T.jsonl").exists():
        res["t_compare"] = pilot_compare("T")
        t10 = rows(OUT / "pilot", "T").get(RUN.DEFS["episodes"]["keys"][10])
        res["exercise"] = exercise_check(t10) if t10 else None
    return res


# ------------------------------------------------------------------ launch (one worker at a time)
def launch():
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit("preflight failed: see out/att2p2_d0/preflight.json")
    cap_s = float(g["cap_h"]) * 3600
    run = {"head": RUN.head(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cap_h": g["cap_h"], "processes": [], "peak_gpu_used_mb": 0}
    runf = OUT / "RUN.json"
    runf.write_text(json.dumps(run, indent=1) + "\n")
    env = {**os.environ, **RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)}
    py = RUN.DEFS["resources"]["interpreter"]

    def used():
        return sum(p["seconds"] for p in run["processes"])

    def proc(part, mode):
        if used() >= cap_s:
            return {"ok": False, "why": "cap reached before start"}
        g1 = RUN.gpu()
        if "error" in g1 or g1["free_mb"] < RUN.GPU_FREE_MIN_MB * 2:
            return {"ok": False, "why": f"GPU before start: {g1}"}
        (OUT / part).mkdir(parents=True, exist_ok=True)
        log = open(OUT / part / f"{mode}.log", "a")
        t0 = time.time()
        p = subprocess.Popen([py, str(HERE / "d0_run.py"), "worker", part, mode, str(OUT / part)], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        why = None
        while p.poll() is None:
            time.sleep(5)
            g2 = RUN.gpu()
            run["peak_gpu_used_mb"] = max(run["peak_gpu_used_mb"], g2.get("used_mb", 0))
            if used() + time.time() - t0 >= cap_s:
                why = "hard cap reached"
            elif "error" in g2 or g2["free_mb"] < RUN.GPU_FREE_MIN_MB:
                why = f"GPU memory low: {g2}"
            if why:
                p.terminate()
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    p.kill()
                break
        rec = {"part": part, "mode": mode, "returncode": p.returncode, "seconds": time.time() - t0, "stopped": why}
        run["processes"].append(rec)
        runf.write_text(json.dumps(run, indent=1, default=str) + "\n")
        print(f"{part} {mode}: rc {p.returncode}, {rec['seconds']:.0f} s, peak GPU {run['peak_gpu_used_mb']} MB, used {used() / 3600:.3f} h", flush=True)
        return {"ok": p.returncode == 0 and why is None, "why": why or (None if p.returncode == 0 else f"returncode {p.returncode}")}

    def finish(why):
        run.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "end": why, "gpu_worker_hours": used() / 3600})
        try:
            run["analysis"] = analyze()
        except Exception as e:
            run["analysis_error"] = repr(e)[:300]
        runf.write_text(json.dumps(run, indent=1, default=str) + "\n")
        print("END:", why, flush=True)
        sys.exit(0)
    r = proc("part1", "D")
    if not r["ok"]:
        finish(f"part 1 stopped: {r['why']}")
    v = part1_verdict()
    (OUT / "d3_verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print("D3 verdict:", v["verdict"], v["why"], flush=True)
    if v["verdict"] != "intrinsic_only":
        finish(f"D3 verdict {v['verdict']}: substitution pilot skipped")
    for mode in ("U1", "U2"):
        r = proc("pilot", mode)
        if not r["ok"]:
            finish(f"pilot {mode} stopped: {r['why']}")
    c = pilot_compare("U2")
    if not all(x["identical"] for x in c.values()) or len(c) != len(PILOT_KEYS):
        finish("U2 control not bit-identical to U1: T not run")
    r = proc("pilot", "T")
    finish("all steps complete" if r["ok"] else f"pilot T stopped: {r['why']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["preflight"]:
        print(json.dumps(preflight(), indent=1, default=str))
    elif a[:1] == ["launch"]:
        launch()
    elif a[:1] == ["worker"]:
        worker(a[1], a[2], a[3])
    elif a[:1] == ["analyze"]:
        print(json.dumps(analyze(), indent=1, default=str))
    else:
        sys.exit(__doc__)
