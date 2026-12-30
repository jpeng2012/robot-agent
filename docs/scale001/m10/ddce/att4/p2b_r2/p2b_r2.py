"""ATT4-P2B, attempt 2: the frozen bench of attempt 1 with amendment 1 laid over it. No file of attempt 1 is changed; every line of it that is not named here runs as it was.

  python p2b_r2.py status | go-template | verify          CPU only
  python p2b_r2.py launch                                  once, one worker; needs GO_att4_p2b_r2.json
  python p2b_r2.py worker K | starts FILE                  started by the launcher only

What amendment 1 lays over it (`amended`):
  selected     every scene's start from p2b_starts.json (rule B); everything else from the registered panel
  preflight    the frozen one, then every start of the run is looked at in the real kitchen, unmoved (start_preflight.py). One that is missing, moved or refused, and nothing begins
  sim_class    the first look: right after the arm has been placed, before the first control step, contacts and distances are taken and the whole state is compared with the one
               the preflight verified (state hash: positions, speeds, controls, clock). Another state, and no step is made
  play         every trial's row gets that look (`start_seen`), also when no step was made
  verifier     the same is asked for again from the records
  its own folder, authorization, results. Attempt 1's stay where they are and are never read here."""
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p2b"), str(HERE.parent / "p2"), str(HERE.parent / "p1"), str(HERE.parent / "hand_model"), str(HERE.parent / "start_check")]
import p2b_bench as B  # noqa: E402
import p2b_verify as V  # noqa: E402
import start_check as C  # noqa: E402
import start_preflight as SP  # noqa: E402

FIRST = B.HERE                                                          # attempt 1: read, never written
EXPERIMENT, GO, OUT = "ATT4-P2B attempt 2", HERE / "GO_att4_p2b_r2.json", B.ROOT / "out/att4_p2b_r2"
AMENDMENT, STARTS = HERE / "ATT4_P2B_AMENDMENT_1.md", HERE / "p2b_starts.json"
CAP_H, START_H = 0.70, 0.05                                             # together the 0.75 GPU-worker-hours of the protocol: trials, and the look at the starts
CLEAR_M = 0.020                                                         # asked of a REPLACED start only
Q = "docs/scale001/m10/ddce/att4/"
OWN = [Q + "p2b_r2/" + f for f in ("p2b_r2.py", "start_rule.py", "p2b_starts.json", "p2b_selected.json")] + [Q + "start_check/" + f for f in ("start_check.py", "start_preflight.py", "start_diag.py")]
KEPT = [Q + "p2b/" + f for f in ("ATT4_P2B_PROTOCOL.md", "ATT4_P2B_FREEZE_MANIFEST.json", "att4_p2b_frozen.sha256")]
TESTS = ["tests/test_m10_att4_p2b_r2.py", "tests/test_m10_att4_start_check.py"]


class StartDiffers(Exception):
    """What stands there is not the start the preflight has verified. No control step is made from it."""


# ------------------------------------------------------------------ the starts
def selected():
    """The registered panel, each scene with the start rule B gives it. Fails closed: an unknown, missing or otherwise changed start stops everything."""
    t = (HERE / "p2b_selected.json").read_bytes()
    if t != (FIRST / "p2b_selected.json").read_bytes():
        raise ValueError("the panel is not the registered one")
    starts, out = json.loads(STARTS.read_text())["starts"], []
    panel = json.loads(t)["scenes"]
    if set(starts) != {str(x["scene"]["seed"]) for x in panel}:
        raise ValueError("not every registered scene has a start, or there are others")
    for x in panel:
        s, r = x["scene"], starts[str(x["scene"]["seed"])]
        back = s["start"]["pos"][0] - r["start"][0]
        if r["registered"] != s["start"]["pos"] or r["start"][1:] != s["start"]["pos"][1:] or (r["accepted"] and r["start"] != s["start"]["pos"]) or (not r["accepted"] and not 0 < back <= r["limit_mm"] / 1000 + 1e-9) or not math.isclose(1000 * back, r["shift_mm"], abs_tol=1e-6):
            raise ValueError(f"the start of {s['seed']} does not follow from the registered one")
        out.append({**x, "scene": {**s, "start": {**s["start"], "pos": list(r["start"])}}})
    return out


def moved():
    return {int(s) for s, r in json.loads(STARTS.read_text())["starts"].items() if not r["accepted"]}


def wanted():
    """[(name, [scene], alone?)]: every start the run will use, from the run's own plan."""
    out = {}
    for e in B.expected():
        s = next(x["scene"] for j in B.jobs() if j["job"] == e["job"] for x in j["scenes"] if x["scene"]["seed"] == e["seed"])
        out[f"{e['seed']}|{e['world']}"] = [s], e["world"] == "alone"
    return [(k, *v) for k, v in out.items()]


def start_problems(rows):
    """start_preflight.verdict, and for a replaced start the distance rule B asks of it."""
    why = SP.verdict(rows, [w[0] for w in wanted()])
    for r in rows:
        if r.get("seed") in moved() and "error" not in r:
            for what in ("nearest_kitchen", "nearest_object"):
                near = r.get(what)
                if near is None or (near and not near[0]["dist_m"] >= CLEAR_M):
                    why.append(f"{r.get('configuration')}: the replaced start keeps less than {1000 * CLEAR_M:.0f} mm ({what})")
    by = {r.get("configuration"): r for r in rows}
    for name, scenes, _ in wanted():                                    # what was looked at is this start, not merely one the look itself calls right
        r = by.get(name) or {}
        if "error" not in r and r and (list(r.get("wanted_pos") or []) != list(scenes[0]["start"]["pos"]) or not isinstance(r.get("state_hash"), str)):
            why.append(f"{name}: another start was looked at")
    return why


def verified():
    """{configuration: record} of the starts this run's preflight has verified, or an exception."""
    p = json.loads((OUT / "preflight.json").read_text())["starts"]
    t = (OUT / p["file"]).read_bytes()
    rows = [json.loads(x) for x in t.decode().splitlines()]
    if p["ok"] is not True or hashlib.sha256(t).hexdigest() != p["sha256"] or (why := start_problems(rows)):
        raise ValueError(f"the starts are not verified: {p.get('why') or (why if p['ok'] is True and hashlib.sha256(t).hexdigest() == p['sha256'] else 'their record has changed')}")
    return {r["configuration"]: r for r in rows}


# ------------------------------------------------------------------ the first look
def sim_class(frozen, known):
    """known(): {configuration: record}, or None while the preflight itself looks."""
    def make(on_latch=None):
        Base = frozen(on_latch)

        class Seen(Base):
            """The frozen simulator, looked at once per set-up: after the arm is placed and before anything is stepped."""
            start_seen = wants = None

            def look(self):
                self.start_seen = r = {**SP.seen(self), "state_hash": self.state_hash()}
                v = None if self.wants is None else self.wants.get(self.config)
                r["as_verified"] = None if self.wants is None else bool(v and v["state_hash"] == r["state_hash"])
                return r

            def step(self, a):
                if self.setup and self.start_seen is None:
                    r = self.look()
                    if r["as_verified"] is False or "error" in r:
                        raise StartDiffers(r.get("error") or "the start is not the one the preflight has verified")
                return super().step(a)

            def reset_task(self, scene):
                self.start_seen, self.wants, self.config = None, known(), f"{scene['reset_seed']}|{'scene' if scene.get('others') else 'alone'}"
                try:
                    out = super().reset_task(scene)
                except StartDiffers as x:                               # written down by `play` as an invalid start, with what was seen; nothing has moved
                    return {"start_reached": False, "prelude_steps": 0, "valid": False, "monitor_at_start": str(x), "state_hash": self.start_seen["state_hash"]}
                finally:
                    if self.start_seen is None:                         # the set-up refused it by itself: no step was asked for
                        self.look()
                return out
        return Seen
    return make


def play(frozen):
    def run(j, sims, ctls, hand, raw, rec, write, allowed=None, watch=None):
        def noted(r):
            if r.get("record") == "trial" and not r.get("skipped"):
                r = {**r, "start_seen": sims[r["world"] == "alone"].start_seen}
            write(r)
        return frozen(j, sims, ctls, hand, raw, rec, noted, allowed, watch)
    return run


# ------------------------------------------------------------------ the preflight
def look_at_starts():
    """A process of its own builds the kitchens. Its time has its own part of the cap."""
    import p1a_pilot as PP
    OUT.mkdir(parents=True, exist_ok=True)
    f, t0 = OUT / "starts.jsonl", time.time()
    if f.with_suffix(".log").exists():                                  # one look per authorization: its part of the cap is spent
        return "already looked at under this authorization", f, 0.0
    env = {**{k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}, **PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(B.ROOT)}
    with open(f.with_suffix(".log"), "w") as log:
        p = subprocess.Popen([PP.RUN.DEFS["resources"]["interpreter"], str(HERE / "p2b_r2.py"), "starts", str(f)], stdout=log, stderr=subprocess.STDOUT, cwd=B.ROOT, env=env)
        try:
            rc = p.wait(timeout=START_H * 3600 - 5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = "timeout"
    return rc, f, round(time.time() - t0, 1)


def starts():
    rc, f, seconds = look_at_starts()
    try:
        t = f.read_bytes()
        why = start_problems([json.loads(x) for x in t.decode().splitlines()])
    except Exception as x:
        t, why = b"", [f"the look at the starts cannot be read: {type(x).__name__}"]
    why = ([] if rc == 0 else [f"the look at the starts ended with {rc}"]) + why
    return {"ok": not why, "why": why, "file": f.name, "sha256": hashlib.sha256(t).hexdigest(), "seconds": seconds}


def preflight(frozen):
    def run():
        pf = frozen()
        pf["starts"] = starts() if pf["ok"] else {"ok": False, "why": ["not looked at: an earlier check failed"], "seconds": 0.0}
        pf["ok"] = bool(pf["ok"] and pf["starts"]["ok"])
        return pf
    return run


def go_problems(frozen):
    return lambda g: frozen(g) + ([] if g.get("start_check_gpu_worker_hours") == START_H else [f"the look at the starts needs its own {START_H} GPU-worker-hours"])


def go_template(frozen):
    return lambda: {**frozen(), "start_check_gpu_worker_hours": START_H}


def write_starts(f):
    """The process behind `look_at_starts`. It looks only for a GO that has not been used."""
    if (why := B.go_check()["why"]):
        sys.exit(f"not authorized: {why}")
    with open(f, "x") as out:
        SP.look_at_all(wanted(), lambda r: (out.write(json.dumps(r, default=float) + "\n"), out.flush()))


# ------------------------------------------------------------------ the verifier
def seen_problems(job, known=None):
    """What the records of one worker say about its starts. A robot that touched something at the start is a safety incident, also without a single step."""
    rows, _ = V.EV._lines(B.OUT / f"w{job:02d}.jsonl")
    try:
        known, bad = known or verified(), []
    except Exception as x:
        known, bad = {}, [f"job {job}: the verified starts cannot be read: {type(x).__name__}: {x}"[:300]]
    for r in rows:
        if r.get("record") != "trial" or r.get("skipped"):
            continue
        p, s, v = r.get("path"), r.get("start_seen"), known.get(f"{r.get('seed')}|{r.get('world')}")
        for c in s["contacts"] if isinstance(s, dict) and isinstance(s.get("contacts"), list) else []:      # an incident first, whatever else of the look is missing or damaged
            if isinstance(c, dict) and c.get("kind") not in ("robot", "other"):
                bad.append(f"job {job}: SAFETY: at the start, {c.get('robot')} touches {c.get('partner')} ({p})")
        if not isinstance(s, dict) or "error" in s or not isinstance(s.get("contacts"), list) or not s.get("nearest_kitchen"):
            bad.append(f"job {job}: {p}: what the robot touched at the start is not recorded")
            continue
        try:
            bad += [f"job {job}: at the start, {x} ({p})" for x in C.refused({**s, "contacts": []})]      # a posture near a joint limit is an invalid start, not an incident
            if v is None or s["as_verified"] is not True or s["state_hash"] != v["state_hash"] or s["q_rad"] != v["q_rad"]:
                bad.append(f"job {job}: {p}: it did not start from the verified state")
        except (KeyError, TypeError, ValueError) as x:
            bad.append(f"job {job}: {p}: the look at the start cannot be read: {type(x).__name__}")
    return bad


def begun_there(job, got, known):
    """The recorded path begins where the arm was placed: after the first settling step the hand is within the set-up's own tolerance of it."""
    import numpy as np
    from p2_safe import POSE_TOL
    bad = []
    for r in V.EV._lines(B.OUT / f"w{job:02d}.jsonl")[0]:
        v = known.get(f"{r.get('seed')}|{r.get('world')}")
        if r.get("record") == "trial" and isinstance(r.get("path"), str) and r["path"] in got and v:
            z, st = got[r["path"]]
            p = np.array(st["world_to_skill"]["R"]) @ z["grip_pos"][0] + np.array(st["world_to_skill"]["t"])
            if not np.linalg.norm(p - v["eef_pos_skill"]) <= POSE_TOL[0]:
                bad.append(f"job {job}: {r['path']}: the path does not begin at the verified start")
    return bad


def job_problems(frozen):
    def run(job, got, allowed):
        bad = seen_problems(job)
        try:
            bad = frozen(job, got, allowed) + bad
        except Exception as x:                                          # what was seen at the starts stays known
            bad.append(f"job {job}: the records cannot be read: {type(x).__name__}: {x}"[:300])
        with contextlib.suppress(Exception):                            # an unreadable path or start is already reported
            bad += begun_there(job, V.paths(B.OUT, job)[0], verified())
        return bad
    return run


def run_problems(frozen):
    def run():
        try:
            bad = frozen()
        except Exception as x:                                          # RUN.json, say, cannot be read: what the workers saw at the starts is still asked for
            bad = [y for j in B.jobs() for y in seen_problems(j["job"]) if V.is_safety(y)] + [f"the records cannot be read: {type(x).__name__}: {x}"[:300]]
        try:
            verified()
        except Exception as x:
            bad.append(f"the verified starts cannot be read: {type(x).__name__}: {x}"[:300])
        return bad
    return run


# ------------------------------------------------------------------ laid over
def hashes(frozen):
    return lambda: {**frozen(), **{f: B.sha(B.ROOT / f) for f in OWN + KEPT + TESTS}}


@contextlib.contextmanager
def amended(known=verified):
    """For the length of the block the frozen modules are attempt 2's."""
    new = {B: {"EXPERIMENT": EXPERIMENT, "GO": GO, "PROTOCOL": AMENDMENT, "OUT": OUT, "CAP_H_MAX": CAP_H, "TESTS": (*B.TESTS, *TESTS), "selected": selected, "impl_hashes": hashes(B.impl_hashes), "go_problems": go_problems(B.go_problems), "go_template": go_template(B.go_template),
               "sim_class": sim_class(B.sim_class, known), "play": play(B.play), "preflight": preflight(B.preflight)},
           V: {"HERE": HERE, "_job_problems": job_problems(V._job_problems), "_run_problems": run_problems(V._run_problems)}}
    held = {m: {k: getattr(m, k) for k in x} for m, x in new.items()}
    for m, x in new.items():
        for k, v in x.items():
            setattr(m, k, v)
    try:
        yield
    finally:
        for m, x in held.items():
            for k, v in x.items():
                setattr(m, k, v)


def spawn(job, log):
    import p1a_pilot as PP
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(B.ROOT)})
    return subprocess.Popen([PP.RUN.DEFS["resources"]["interpreter"], str(HERE / "p2b_r2.py"), "worker", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd=B.ROOT, env=env)


def worker(job):
    """The frozen worker, with the verified starts read before anything is loaded: without them it does not begin."""
    with amended():                                                     # the starts are attempt 2's only in here
        known = verified()
    with amended(lambda: known):
        B.worker(job)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "worker":
        with amended():
            B.worker_gate(int(argv[2]))
        return worker(int(argv[2]))
    with amended(lambda: None) if cmd == "starts" else amended():
        if cmd == "status":
            print(json.dumps(B.go_check(), indent=1))
        elif cmd == "go-template":
            print(json.dumps(B.go_template(), indent=1))
        elif cmd == "starts":
            write_starts(Path(argv[2]))
        elif cmd == "launch":
            B.launch(spawn=spawn)
        elif cmd == "verify":
            V.main()
        else:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
