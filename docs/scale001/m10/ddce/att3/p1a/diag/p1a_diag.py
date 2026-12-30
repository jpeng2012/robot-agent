#!/usr/bin/env python3
"""ATT3-P1a incident diagnosis (attempt 1, candidate-context SafetyStop): an instrumented reproduction of ONE panel
episode outside the pilot. Never scored, never used for intervention selection, no GO consumed.

  python p1a_diag.py LIST_INDEX TAG      (robocasa interpreter, cwd = repo root, PYTHONPATH=.)

It repeats p1a_pilot.worker's steps (episode regeneration under the branch stack, deferred diagnosis, capture, the P1a
branch phases) with observation-only wrappers. The wrappers only read state and record it. They change no decision,
candidate, restore or guard: the frozen candidate_context, decision_check, branch_b, branch and restore are called
unchanged inside them. Output: out/att3p1a/diag/<TAG>/ (events.jsonl, summary.json, row.json)."""
import contextlib
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p1a_pilot as PP  # noqa: E402  (puts the frozen attempt-4, D2 and P1a code on the path)

A, BR, PB, RUN = PP.A, PP.BR, PP.PB, PP.RUN
CTX = {"label": None, "B": None, "t": None, "seq": 0}
EVENTS = []


def _sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _f(x):
    try:
        return [round(float(v), 6) for v in x]
    except TypeError:
        return x


def snap(where, sim, m):
    """Everything the candidate digest reads, each component separately, plus identities and planner state."""
    Bn = PB._bench()
    objs = list(m.objs)
    s = {"where": where, "label": CTX["label"], "id_m": id(m), "id_sim": id(sim), "id_m_cands": id(m.cands),
         "id_m_cands_inner": [id(x) for x in m.cands], "m_objs": objs, "sim_type": type(sim).__name__,
         "sim_has_cands_attr": "cands" in vars(sim), "sim_obj": getattr(sim, "obj", None),
         "sim_geometry_set": getattr(sim, "geometry", None) is not None}
    m_part = [[c["id"] for c in cs] for cs in m.cands]
    sim_part, per = [], {}
    for o in objs:
        key = sim.key(o)
        bound = [c["id"] for c in sim.cands(o, expanded=True)]
        clsv = [c["id"] for c in type(sim).cands(sim, o, expanded=True)]
        sim_part.append(bound)
        geo = (getattr(sim, "geometry", None) or {}).get(o)
        per[o] = {"key": key, "sim_cands_expanded_ids": bound, "class_cands_expanded_ids": clsv,
                  "OBJECTS_entry": Bn.OBJECTS.get(key), "half_extents": _f(Bn.half_extents(key)), "sim_half": _f(sim.half.get(o)) if hasattr(sim, "half") else None,
                  "geometry": {k: (_f(v) if k == "half" else v) for k, v in geo.items()} if isinstance(geo, dict) else geo}
    s["m_part_ids"] = m_part
    s["m_part_full_sha"] = _sha(m.cands)
    s["sim_part_ids"] = sim_part
    s["digest_m_part"] = hashlib.sha256(json.dumps(m_part).encode()).hexdigest()
    s["digest_sim_part"] = hashlib.sha256(json.dumps(sim_part).encode()).hexdigest()
    s["digest"] = PB.cands_digest(m, sim)
    s["objects"] = per
    s["OBJECTS_f05x"] = {k: v for k, v in Bn.OBJECTS.items() if k.startswith(("f046:", "f051:"))}
    s["globals"] = {"MAX_GRASP_WIDTH_M": Bn.MAX_GRASP_WIDTH_M, "CYL_AXES_DEG": list(Bn.CYL_AXES_DEG)}
    ik = getattr(m, "ik", None)
    s["m_ik"] = {"n": len(ik), "keys_sha": _sha(sorted(map(str, ik)))} if isinstance(ik, dict) else repr(type(ik))
    if CTX["B"] is not None:
        try:
            s["truth"] = {o: _f(v) for o, v in CTX["B"].truth(sim, CTX["t"]).items()}
        except Exception as e:                                          # recording only
            s["truth"] = f"truth unavailable: {e!r}"
    return s


def emit(kind, **kw):
    CTX["seq"] += 1
    EVENTS.append({"seq": CTX["seq"], "kind": kind, "time": time.time(), **kw})


def diff(a, b, path=""):
    """Field-level differences between two snapshots (paths into the dicts)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            out += diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append({"path": path, "before": a, "after": b})
    return out


IGNORE = {"where", "label", "truth"}


def _strip(s):
    return {k: v for k, v in s.items() if k not in IGNORE}


# ------------------------------------------------------------------ observation-only wrappers
ORIG_CTX = PB.candidate_context


@contextlib.contextmanager
def observed_context(sim, m, on, bench=None, **kw):
    lab = CTX["label"]
    s0 = snap("context entry", sim, m)
    emit("context_entry", on=on, snap=s0)
    ok = False
    try:
        with ORIG_CTX(sim, m, on, bench, **kw) as added:
            emit("context_inside_start", added=added, snap=snap("inside, after extension", sim, m))
            try:
                yield added
            finally:
                emit("context_inside_end", snap=snap("inside, end of body (before the context's restoration)", sim, m))
        ok = True
    except PB.P.SafetyStop as x:
        s1 = snap("after exit (guard raised)", sim, m)
        emit("context_stop", error=str(x), label=lab, evidence=getattr(x, "evidence", None), snap=s1, diff=diff(_strip(s0), _strip(s1)))
        raise
    finally:
        if ok:
            s1 = snap("after exit", sim, m)
            emit("context_exit", snap=s1, diff=diff(_strip(s0), _strip(s1)))


def labelled(name, fn, kind_pos=1, r_pos=2):
    def w(*a, **kw):
        env = a[0]
        prev = CTX["label"]
        CTX["label"] = f"{name}:{a[kind_pos]}:r{a[r_pos]}"
        sim, m = env.L["refs"]["sim"], env.L["refs"]["m"]
        emit("arm_before", snap=snap("before " + CTX["label"], sim, m))
        try:
            return fn(*a, **kw)
        finally:
            emit("arm_after", snap=snap("after " + CTX["label"], sim, m))
            CTX["label"] = prev
    return w


ORIG_RESTORE = BR.Env.restore


def observed_restore(self, why):
    try:
        return ORIG_RESTORE(self, why)
    finally:
        emit("restore", why=why, snap=snap("after restore: " + why, self.L["refs"]["sim"], self.L["refs"]["m"]))


def install():
    PB.candidate_context = observed_context
    PB.decision_check = labelled("decision_check", PB.decision_check)
    PB.branch_b = labelled("branch_b", PB.branch_b)
    BR.branch = labelled("branch", BR.branch)
    BR._decision_only = labelled("decision_only", BR._decision_only)
    BR.Env.restore = observed_restore


# ------------------------------------------------------------------ one episode (p1a_pilot.worker's steps, no GO, own output)
def run(li, tag):
    import att2p2_probe as P
    out_dir = PP.ROOT / "out/att3p1a/diag" / tag
    out_dir.mkdir(parents=True, exist_ok=False)
    target = next(p for p in json.loads(PP.MANIFEST.read_text())["panel"] if p["list_index"] == li)
    B = A.make_backend()
    e = RUN.episodes()[0][li]
    t, key = e["task"], f"{e['task']['id']}@{e['level']}"
    assert key == target["key"], (key, target["key"])
    CTX["B"], CTX["t"] = B, t
    out = out_dir / "row.jsonl"
    ctl_a, ctl_b, switch, pol = B.H._controllers(str(out), False)
    sim = B.W55._sim_for(t, {})
    ctl_a.seed = t["seed"] * 100
    ctl_a.cnt["n"] = 0
    A._seed_all(t["seed"])
    rec = B.recorder = A.StepRecorder(sim, B.physics_digest)
    t0 = time.time()
    row = {"key": key, "list_index": li, "diagnostic": True, "tag": tag}
    stop = None
    install()
    try:
        stack = BR.BranchStack(B, RUN.DEFS, e["level"], key, t, ctl=(ctl_a, ctl_b, switch), di_attempts=True)
        stack.actions, stack.step_count, stack.live_digests = (lambda: rec.actions), (lambda: rec.counts["deployed"]), (lambda: rec.digests)
        stack.fidelity = A.make_fidelity()
        tap = B.F60.Tap(sim, t)
        with tap.installed():
            stack.install(stack.current_below())
            try:
                ep = B.W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
            finally:
                stack.uninstall()
        rec.active = False
        row["episode_end"] = (ep or {}).get("end")
        raw_move = B.H.move
        stack.run_deferred()
        stack.record_check(ep)
        try:
            br = PP.branch_phase(B, stack, target, t, (ctl_a, ctl_b, switch), raw_move, can_start=None)
            row["branches_summary"] = {k: br.get(k) for k in ("capture", "candidates_unchanged", "registry_unchanged", "order", "not_run_groups")}
            row["runs"] = {b: {r: {k: x.get(k) for k in ("executed", "restore_ok", "start_digest_equal", "alias_of", "end")} for r, x in v.items()}
                           for b, v in br["refusal"]["runs"].items()} if br.get("refusal") else None
        except P.SafetyStop as x:
            stop = str(x)
            row["traceback"] = traceback.format_exc()[-4000:]
            row["incident"] = PP.incident(x)
    finally:
        rec.undo()
        B.recorder = None
        row.update({"safety_stop": stop, "seconds": time.time() - t0, "steps": dict(rec.counts)})
        with open(out_dir / "events.jsonl", "w") as f:
            for ev in EVENTS:
                f.write(json.dumps(ev, default=str) + "\n")
        (out_dir / "row.json").write_text(json.dumps(row, indent=1, default=str) + "\n")
        bad = [ev for ev in EVENTS if ev["kind"] in ("context_stop", "context_exit") and ev.get("diff")]
        (out_dir / "summary.json").write_text(json.dumps({"safety_stop": stop, "seconds": row["seconds"], "n_events": len(EVENTS),
                                                          "contexts_with_differences": [{"seq": ev["seq"], "kind": ev["kind"], "label": ev["snap"]["label"],
                                                                                         "diff": ev["diff"][:40]} for ev in bad]}, indent=1, default=str) + "\n")
        if pol is not None:
            pol.close()
    print("DIAG", key, "stop:", stop, "seconds:", round(row["seconds"]), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
