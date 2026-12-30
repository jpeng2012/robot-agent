"""CPU test harness (policy interpreter): the C1 host's SafetyProxy (S1 stall termination, S2 safe unloading, every
existing check) in the loop of a candidate running in the M3 sandbox against the CPU contact plant of the admission
check. Mirrors the frozen episode loop: observe -> cap_step -> validate -> execute; a chunk that is not completed ends
the episode (motion_stopped); stop() runs the host's S2 and writes the trusted episode log.

  python tests/m10_host_plant.py <candidate.py> <scenario> <work_dir> <out.json>"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


class PlantEpisode:
    """The episode interface over the CPU plant: observations gain a ready, homed impedance motion state (the plant
    has no motion server); a motion_server.log exists (empty: the plant has no idle guard)."""
    backend = "plant"

    def __init__(self, plant, run_dir, faults=None):
        self.p, self.run, self.last, self.faults, self.sent = plant, str(run_dir), {"status": "completed", "reason": ""}, faults or {}, []
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "motion_server.log").write_text("")

    def start(self, seed, work):
        return {}

    def observe(self):
        import numpy as np
        o = self.p.observe(None)
        fault = self.faults.get("fault_after_rows") is not None and len(self.sent) >= self.faults["fault_after_rows"]
        o["motion"] = {"ready": np.bool_(True), "homed": np.bool_(True), "fault": "joint fault" if fault else "", "mode": "cartesian_impedance"}
        return o

    def execute(self, rows):
        self.sent.append([list(map(float, r)) for r in rows])
        if self.faults.get("guard_after_rows") is not None and sum(len(c) for c in self.sent) >= self.faults["guard_after_rows"]:
            with open(Path(self.run) / "motion_server.log", "a") as f:                # the motion server's idle guard stops the arm
                f.write("2026-12-09 01:00:00.000 WARNING Idle protection stopped motion: hard_force_limit. Communication remains open.\n")
            self.faults["guard_after_rows"] = None
        self.p.execute(rows)
        self.last = {"status": "completed", "reason": ""}
        return self.last

    def stop(self):
        return {"success": bool(self.p.latched), "progress": {}, "metrics": {"peak_tool_force_n": float(self.p.m_["peak_n"])}, "ended_by": "host"}

    def abort(self):
        return {"cleanup_ok": True}


def run(candidate, scenario, work, faults=None):
    import numpy as np
    import m10_acq_admit as AD
    import m10_c1_host as H
    import m10_plant_check as PC
    import scale001_m3_runtime as RT
    work = Path(work)
    kw, seed = AD.SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    hole = np.zeros(3)
    o = np.array([rng.uniform(-0.002, 0.002), rng.uniform(-0.002, 0.002), -0.035])
    tcp0 = hole - o + np.r_[rng.uniform(-0.008, 0.008, 2), rng.uniform(0.006, 0.015)]
    plant = PC.Plant(hole, o.copy(), tcp0.copy(), images=True, **kw)
    base = PlantEpisode(plant, work / "run", faults)
    cfg = {"soft_force_cap_n": 18.0, "halt_file": str(work / "trusted" / "HALT.json"), "episode_log_dir": str(work / "trusted" / "episodes"),
           "storage": {"cap_bytes": 10 ** 10, "root": str(work / "root"), "episode_worst_bytes": 1, "record_reserve_bytes": 1}}
    ep = H.SafetyProxy(base, cfg)
    ep.start(1, str(work / "lab" / scenario))
    prog = Path(candidate).resolve()
    (work / "obs").mkdir(parents=True, exist_ok=True)

    def cell(sb, call):
        return RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps({call}))")
    sb = RT.open_sandbox([(prog.parent, "/cap"), (work / "obs", "/obs")], limits={"cell_timeout_s": H.IN.BOUNDS["call_timeout_s"]})
    ended, commands, evidence = None, 0, []
    try:
        RT.write_npz(work / "obs" / "history.npz", {"none": np.zeros(1)})
        res, err, _, _ = cell(sb, f"cap_load('/cap/{prog.name}')")
        if not err:
            res, err, _, _ = cell(sb, "cap_reset('insert', '/obs/history.npz')")
        while not err and ended is None:
            left = H.IN.BOUNDS["episode_commands"] - commands
            if left <= 0 or plant.t >= H.IN.BOUNDS["episode_wall_s"]:
                ended = "time_or_budget"
                break
            obs = ep.observe()
            RT.write_npz(work / "obs" / "obs.npz", {"step": commands, "instruction": "insert", **{k: v for k, v in obs.items() if k != "motion"}})
            res, err, _, _ = cell(sb, f"cap_step('/obs/obs.npz', {left})")
            plant.idle(PC.OVERHEAD["obs_s"])
            if err or not isinstance(res, dict):
                ended = "capability_error"
                break
            ep.note_decision(str(res.get("status")))
            evidence.append(str(res.get("evidence", ""))[:160])
            if res.get("status") != "continue":
                ended = res.get("status")
                break
            acts = res.get("actions")
            bad = H.IN.validate_chunk(acts, left, H.IN.BOUNDS["episode_wall_s"] - plant.t) if acts is not None else ["no actions"]
            if bad:
                ended = "rejected_action"
                break
            r = ep.execute(acts)
            commands += len(acts)
            if r["status"] != "completed":
                ended = "motion_stopped: " + r["reason"]
        if err:
            ended = ended or "capability_error"
    finally:
        sb.close()
    final_before, sent_before = round(abs(float(plant.F[2])), 2), sum(len(c) for c in base.sent)
    ep.stop()
    log = json.loads((work / "trusted" / "episodes" / "lab" / f"{scenario}.json").read_text())
    return {"ended": ended, "latched": bool(plant.latched), "final_force_before_stop_n": final_before, "final_force_n": round(abs(float(plant.F[2])), 2),
            "peak_force_n": round(float(plant.m_["peak_n"]), 2), "plant_t": round(plant.t, 1), "commands": commands, "host_rows": sum(len(c) for c in base.sent) - sent_before, "host_lift_m": sum(c[0][2] for c in base.sent[len(base.sent) - (sum(len(c) for c in base.sent) - sent_before):]) if sum(len(c) for c in base.sent) > sent_before else 0.0,
            "log": log, "halt": (work / "trusted" / "HALT.json").exists(), "last_evidence": evidence[-1] if evidence else None}


if __name__ == "__main__":
    faults = json.loads(sys.argv[5]) if len(sys.argv) > 5 else None
    out = run(sys.argv[1], sys.argv[2], sys.argv[3], faults)
    Path(sys.argv[4]).write_text(json.dumps(out, default=str, indent=1) + "\n")
