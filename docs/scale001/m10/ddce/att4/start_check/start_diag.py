"""ATT4-P2B diagnostic: the 16 registered starting configurations in the real kitchen, looked at and never moved.

  python start_diag.py status          CPU only
  python start_diag.py launch          once, one worker; needs GO_att4_p2b_start.json
  python start_diag.py worker          started by the launcher only

For each registered scene the FROZEN bench builds its simulator and runs its own set-up (p2b_bench.sim_class, p2_safe.reset) up to the point where the arm has been placed and
checked. The first control step it then asks for is refused here, so the arm is never commanded: `Still`. What stands there is recorded (start_check.of_sim) together with the
compiled model, for the CPU analysis afterwards. Permitted by the authorization: building the kitchen, the kitchen's own reset (with its internal physics), looking.
No policy server, no controller, no camera image, no trial."""
import contextlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p2b"), str(HERE.parent / "p2")]
import p2b_bench as B  # noqa: E402

ROOT, sha = B.ROOT, B.sha
EXPERIMENT, GO, OUT = "ATT4-P2B-START-DIAGNOSTIC", HERE / "GO_att4_p2b_start.json", ROOT / "out/att4_p2b_start"
CAP_H_MAX, TIMEOUT_S = 0.25, 840                                        # 840 s and 20 s to end: within 0.25 h
CODE = [HERE / "start_check.py", HERE / "start_diag.py", ROOT / "tests/test_m10_att4_start_check.py"]
FROZEN = B.HERE / "att4_p2b_frozen.sha256"


class Still(Exception):
    """A control step was asked for. It is not made."""


def configurations():
    """[(name, scene, alone?)]: every start the frozen bench would make: each scene without its surroundings, and the eight scenes of jobs 1 to 8 with them; then the refused one again,
    freshly built, and once more right after another scene in the same simulator, as it came in the run."""
    s = [(x["kind"], x["scene"]) for x in B.selected()]
    out = [(f"{x['seed']}|alone", [x], True) for _, x in s] + [(f"{x['seed']}|scene", [x], False) for k, x in s if k != "alone"]
    bad, before = next(x for _, x in s if x["seed"] == 760003 or x is s[3][1]), s[2][1]
    return out + [(f"{bad['seed']}|alone|again", [bad], True), (f"{bad['seed']}|alone|after {before['seed']}", [before, bad], True)]


def kind_of(seed):
    return next(x["kind"] for x in B.selected() if x["scene"]["seed"] == seed)


@contextlib.contextmanager
def still(counts):
    """No control step can be made: not by the simulator class, not by the robosuite environment. The kitchen's own reset is let through, and its physics steps are counted."""
    import v2_f028_worker as W28
    from robosuite.environments.base import MujocoEnv
    held, env0 = W28.Sim.step, MujocoEnv.step

    def step(self, a):
        counts["refused"] += 1
        raise Still("a control step was asked for")

    def env_step(self, a):
        counts["env_step_refused"] += 1
        raise Still("an environment step was asked for")
    W28.Sim.step, MujocoEnv.step = step, env_step
    try:
        yield
    finally:
        W28.Sim.step, MujocoEnv.step = held, env0


def one(name, scenes, alone, keep):
    """The record of one configuration. `keep(model, data, name)` stores the compiled model."""
    import p1_actions as AC
    import p2_safe as SF
    import p2b_scenes as S
    import start_check as C
    counts, log, t0 = {"refused": 0, "env_step_refused": 0}, [], time.time()
    s = scenes[-1]
    AC.MARKS["stop"] = None
    B.register(s.get("pocket_m"))
    sim = B.sim_class()([S.TARGET] if alone else list(S.OBJECTS[kind_of(s["seed"])]))      # a new class: the frozen latch of an earlier configuration does not carry over
    with still(counts), SF.start_state(log):
        for x in scenes:
            r0 = None
            try:
                r0 = sim.reset_task(B.scene_of(x, alone))               # returns only if the frozen set-up refused the start; otherwise it asks for its first settling step
            except Still:
                pass
    d = sim.env.sim.data._data
    out = {"configuration": name, "seed": s["seed"], "kind": kind_of(s["seed"]), "alone": alone, "frozen_setup": log[-1], "frozen_setup_accepts": r0 is None, "monitor": sim.fault or sim.monitor(True), "state_hash": sim.state_hash(),
           "steps_asked_for_and_refused": counts, "qvel_arm_max": float(abs(d.qvel[sim.vadr]).max()), **C.of_sim(sim)}
    out["refused_by_start_check"] = C.refused(out)
    out["model_file"] = keep(sim.env.sim.model._model, d, name)
    out["frames"] = {"to_skill": {"R": sim.Rt.tolist(), "t": sim._to_skill([0.0, 0.0, 0.0]).tolist()}, "kitchen": list(sim.scene_geoms), "objects": {o: list(g) for o, g in sim.ogeoms.items()}, "qadr": sim.qadr.tolist(), "vadr": sim.vadr.tolist(), "fadr": sim.fadr.tolist(),
                     "site": int(sim.site), "jrange": sim.jrange.tolist(), "q_ref": sim.q_ref.tolist(), "start": {"pos": list(s["start"]["pos"]), "R": S.start_pose(s)[1].reshape(-1).tolist()}}
    out["seconds"] = round(time.time() - t0, 1)
    with contextlib.suppress(Exception):
        sim.env.close()
    return out


def go_problems(g):
    why = [] if g.get("experiment") == EXPERIMENT else ["not a record of this diagnostic"]
    if g.get("sha256") != {str(f.relative_to(ROOT)): sha(f) for f in CODE} or g.get("frozen_list_sha256") != sha(FROZEN):
        why.append("code differs from the authorized hashes")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or not 0 < cap <= CAP_H_MAX or g.get("workers") != 1 or g.get("api_usd") != 0:
        why.append("one worker, no paid call, at most 0.25 GPU-worker-hours")
    return why


def check(worker=False):
    if not GO.exists():
        return ["no authorization record"]
    why, run = go_problems(json.loads(GO.read_text())), OUT / "RUN.json"
    if run.exists() != worker:
        why.append("no run in progress" if worker else "already started: the record is used once")
    if worker and (OUT / "starts.jsonl").exists():
        why.append("a worker has already written records")
    return why


def template():
    return {"experiment": EXPERIMENT, "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": 1, "api_usd": 0, "frozen_list_sha256": sha(FROZEN), "sha256": {str(f.relative_to(ROOT)): sha(f) for f in CODE}}


def worker(gate=check):
    if why := gate(worker=True):
        sys.exit(f"not authorized: {why}")
    import mujoco
    import numpy as np

    def keep(m, d, name):
        f = OUT / "models" / (name.replace("|", "_").replace(" ", "_") + ".mjb")
        f.parent.mkdir(exist_ok=True)
        mujoco.mj_saveModel(m, str(f), None)
        np.savez(f.with_suffix(".npz"), qpos=d.qpos, qvel=d.qvel, mocap_pos=d.mocap_pos, mocap_quat=d.mocap_quat)
        return f.name

    def write(r):
        with open(OUT / "starts.jsonl", "a") as f:
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
    bad = 0
    for c in configurations():
        try:
            write(one(*c, keep))
        except Exception as x:                                          # the others are still looked at
            bad += 1
            write({"configuration": c[0], "error": f"{type(x).__name__}: {x}"[:400]})
            traceback.print_exc()
    write({"end": True, "errors": bad})
    sys.exit(4 if bad else 0)


def launch():
    if why := check():
        sys.exit(f"not authorized: {why}")
    frozen = subprocess.run(["sha256sum", "--quiet", "-c", str(FROZEN)], cwd=ROOT, capture_output=True, text=True)
    import p1a_pilot as PP
    if frozen.returncode or not B.space()["ok"] or (host := B.BN.wait_for_host()):
        sys.exit(f"preflight failed: {frozen.stdout[-300:]} {B.space()} {host if not frozen.returncode else ''}")
    OUT.mkdir(parents=True)
    run = {"experiment": EXPERIMENT, "go_sha256": sha(GO), "end": "incomplete", "rc": None, "seconds": None}
    save = lambda: (OUT / "RUN.json").write_text(json.dumps(run, indent=1) + "\n")      # noqa: E731
    save()
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
    t0, held, B.BN.OUT = time.time(), B.BN.OUT, OUT
    try:
        with open(OUT / "worker.log", "w") as log, B.BN.sampling(0):
            p = subprocess.Popen([PP.RUN.DEFS["resources"]["interpreter"], str(HERE / "start_diag.py"), "worker"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
            try:
                run["rc"] = p.wait(timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                run["rc"] = "timeout"
        run["end"] = "complete" if run["rc"] == 0 else f"worker ended with {run['rc']}"
    finally:
        B.BN.OUT = held
        run["seconds"] = round(time.time() - t0, 1)
        save()
    print(json.dumps(run))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"status": lambda: print(check() or "authorized"), "template": lambda: print(json.dumps(template(), indent=1)), "worker": worker, "launch": launch}[cmd]()
