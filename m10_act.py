#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_act8 (user turns 39 and 40): observation-only episodes, ten gripper poses each.
run() launches the four EXPLORATORY episodes only, one host session each, and stops at the first safety or integrity violation.
It needs the user's written authorization record; nothing here writes one. There is no command for the confirmation episodes.
No model, no API, no training.

It runs docs/scale001/m10/c1/active/act_obs.py under the unchanged C1 host through m10_c1.execute. Two recorder settings differ
from the other stages, in this process only: all ten observations keep their images, and the byte limits are raised for that.

  .venv/bin/python m10_act.py prepare | manifest | request | run"""
import contextlib
import json
import shutil
import sys
from pathlib import Path

import m10_c1 as C

ROOT = Path(__file__).resolve().parent
DOCS = C.DOCS / "active"
STAGE, RUN, PARTITION = "c1_act8", "m10c1_act8x", "acquisition_practice"
PROTOCOL, SEEDS, PROGRAM, AUTH = DOCS / "protocol.json", DOCS / "seeds.json", DOCS / "act_obs.py", DOCS / "c1_act8_authorization.json"
EPISODES, OBSERVATIONS = 4, 10
LABEL = "c1_act8_base"                                                     # the label the frozen scorer reads
PREFLIGHT, COMPAT = DOCS / "preflight.json", DOCS / "COMPATIBILITY.md"
TRACE = {"keyframe_observations": list(range(OBSERVATIONS)), "episode_bytes": 8_000_000, "disk_margin_gb": 20.0}     # 10 x 3 images = 6.9 MB before compression
TRACE_DIR_EPISODE = 3_000_000
EPISODE_HARD = 11_350_000                                                  # trace 8.05 MB + meta 0.11 + benchmark folder 2.06 + work 1.0 + log 0.05 + slack
STAGE_SPEC = {"protocol": "act8", "partition": PARTITION, "episodes": 1, "experience": False}


EPISODE_STORAGE = EPISODE_HARD + C.STORAGE["record_reserve_bytes"] + C.STORAGE["after_bytes"] + C.STAGE_FILES_BYTES      # one host session per episode
CAPS = {"simulator_runs_cap": EPISODES, "gpu_h_cap": round(EPISODES * C.GPU_H_EPISODE, 6), "storage_bytes_cap": EPISODES * EPISODE_STORAGE, "api_usd_cap": 0.0, "model_calls": 0, "training": False, "downloads": 0}


@contextlib.contextmanager
def limits():
    """The recorder settings of this stage, in this process only."""
    keep = C.TRACE_LIMITS, C.TRACE_DIR_EPISODE_BYTES, C.STORAGE
    C.TRACE_LIMITS, C.TRACE_DIR_EPISODE_BYTES, C.STORAGE = TRACE, TRACE_DIR_EPISODE, {**C.STORAGE, "episode_worst_bytes": EPISODE_HARD}
    C.STAGES[STAGE] = STAGE_SPEC
    try:
        yield
    finally:
        C.TRACE_LIMITS, C.TRACE_DIR_EPISODE_BYTES, C.STORAGE = keep
        del C.STAGES[STAGE]


def protocol_doc():
    order = json.loads(SEEDS.read_text())["order"]
    rest = [p for p in C.IN.PARTITIONS if p != PARTITION]
    parts = {PARTITION: order, **{p: C.PLACEHOLDER[i * 3:(i + 1) * 3] for i, p in enumerate(rest)}}
    return {"id": "SCALE001-M10 C1 act8 protocol (observation only; seeds never served to an agent)", "m10_role": C.ROLE, "task": C.IN.TASK_ID, "date": "2026-12-10",
            "partitions": {p: {"seeds": parts[p]} for p in C.IN.PARTITIONS}, "seed_record_sha256": C._sha(SEEDS),
            "note": "seeds by seeds.py (parameter rule and seed order); only the served partition is used; the others hold never-served placeholders"}


def prepare():
    doc = protocol_doc()
    if PROTOCOL.exists() and json.loads(PROTOCOL.read_text()) != doc:
        sys.exit(f"{PROTOCOL.name} exists with other content; a protocol is never rewritten")
    PROTOCOL.write_text(json.dumps(doc, indent=1) + "\n")
    C.IN.protocol(PROTOCOL)
    return {"protocol_sha256": C._sha(PROTOCOL)}


def episode_protocol(k):
    """Exploratory episode k (0-3): the protocol of the prepared experiment with that one seed served."""
    doc, seed = json.loads(PROTOCOL.read_text()), json.loads(SEEDS.read_text())["exploratory"][k]
    doc["partitions"][PARTITION] = {"seeds": [seed]}
    return {**doc, "id": f"SCALE001-M10 C1 act8 exploratory episode {k + 1} (observation only; seeds never served to an agent)"}


def manifest():
    """Everything the run and its scoring depend on, by hash."""
    comp = C.DOCS / "comp1/run"
    files = [Path(__file__), PROGRAM, PROTOCOL, SEEDS, DOCS / "score.py", DOCS / "estimate.py", DOCS / "SCORING.md", DOCS / "preflight.py", PREFLIGHT, COMPAT, C.HOST_FILE, C.SUPERVISE_FILE, C.CONTROLLER,
             *(ROOT / f for f in ("m10_c1.py", "m8_insert.py", "m8_insert_host.py", "m8_real.py", "m8_meter.py", "m9_trace_host.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py", "m10_comp_tools.py", "m10_comp_score.py", "m10_comp.py")),
             *(comp / f"session_{k}/v2.py" for k in (1, 2, 3)), *(C.DOCS / "stage_a" / f for f in ("common.py", "lines.py", "linegeom.py"))]
    return {str(f.relative_to(ROOT)): C._sha(f) for f in files}


def refusal(a):
    if not a:
        return ["no authorization record"]
    want = {**CAPS, "stage": STAGE, "run": RUN, "partition": PARTITION, "part": "exploratory", "manifest": manifest()}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        bad.append("authorized, authorized_by")
    if json.loads(PROTOCOL.read_text()) != protocol_doc():
        bad.append("the protocol differs from the seed record")
    if json.loads(PREFLIGHT.read_text()).get("pass") is not True:
        bad.append("the collision preflight did not pass")
    return bad


def execute(d, authorized_by, k, episode="official", project=None):
    """One exploratory episode in its own host session. Never reads or serves a confirmation seed."""
    budget = {"authorized_by": authorized_by, "api_usd": 0.0, "gpu_h": C.GPU_H_EPISODE, "simulator_runs": 1, "storage_gb": EPISODE_STORAGE / 1e9}
    d = Path(d)
    d.mkdir(parents=True)
    proto = d.parent / f"{d.name}_protocol.json"
    proto.write_text(json.dumps(episode_protocol(k), indent=1) + "\n")
    d.rmdir()
    with limits():
        return C.execute(d, STAGE, budget, proto_path=proto, episode=episode, project=project, program_src=PROGRAM.read_text(), label=LABEL)


def violations(d, out):
    """Safety and integrity of one finished episode. Anything here ends the run."""
    bad = []
    if out["halt"]:
        bad.append("host halt: " + out["halt"][:300])
    if out["stopped"] != "all episodes ran" or out["episodes_scored"] != 1:
        return bad + [f"episode not completed: {out['stopped'][:200]}"]
    row = json.loads((d / f"records/{LABEL}.json").read_text())["items"][0]
    t = json.loads((d / f"traces/{LABEL}/{row['item']}.json").read_text())
    if t["observations"] != OBSERVATIONS or t["dropped"] or t["recorder_fault"]:
        bad.append(f"trace: {t['observations']} observations, dropped {t['dropped']}, fault {t['recorder_fault']}")
    if t["decisions"][-1]["status"] != "completed":
        bad.append("the program stopped: " + t["decisions"][-1]["evidence"])
    if any(c["status"] != "completed" for c in t["chunks"]):
        bad.append("a motion was not completed")
    off = row.get("official") or {}
    if off.get("success") or float((off.get("progress") or {}).get("insertion_depth_m") or 0) > 0 or float((off.get("metrics") or {}).get("arm_collision_s") or 0) > 0:
        bad.append("insertion or collision in an observation-only episode")
    return bad


def merge(root, n):
    """The n finished episodes in the one-run layout the frozen scorer reads. Copies; item names become e1..e4."""
    out = root / "scored"
    (out / "records").mkdir(parents=True)
    (out / "traces" / LABEL).mkdir(parents=True)
    items = []
    for k in range(n):
        d = root / f"e{k + 1}"
        row = json.loads((d / f"records/{LABEL}.json").read_text())["items"][0]
        for f in (d / "traces" / LABEL).glob(row["item"] + ".*"):
            shutil.copy2(f, out / "traces" / LABEL / f.name.replace(row["item"], f"e{k + 1}", 1))
        items.append({**row, "item": f"e{k + 1}"})
    (out / f"records/{LABEL}.json").write_text(json.dumps({"items": items}, default=str) + "\n")
    return out


def run():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else None
    bad = refusal(a) + C.certificate_refusal()                             # used only as a byte check: the host and supervisor are the reviewed files (COMPATIBILITY.md)
    if bad:
        sys.exit(f"no valid {STAGE} authorization ({'; '.join(bad)}); nothing was run")
    root = C.OUT / RUN
    if root.exists():
        sys.exit(f"{root} exists; a run directory is never reused")
    root.mkdir(parents=True)
    rep = {"run": RUN, "part": "exploratory", "authorized_by": a["authorized_by"], "episodes": [], "stopped": None}
    for k in range(EPISODES):
        d = root / f"e{k + 1}"
        try:
            out = execute(d, a["authorized_by"], k, project=C._project())
            bad = violations(d, out)
            rep["episodes"].append({"episode": k + 1, "violations": bad, "meter": out["meter_total"], "wall_s": out["wall_s"]})
        except Exception as e:  # noqa: BLE001  (an unexpected fault is an integrity violation)
            bad = [f"{type(e).__name__}: {e}"[:300]]
            rep["episodes"].append({"episode": k + 1, "violations": bad})
        rep["stopped"] = "; ".join(bad) or None
        rep["storage_bytes"] = C._dir_bytes([root])
        (root / "run_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        print(f"episode {k + 1}: {rep['stopped'] or 'no violation'}", file=sys.stderr, flush=True)
        if bad:
            break
    ok = sum(not e["violations"] for e in rep["episodes"])
    if ok:
        merge(root, ok)
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["prepare"]:
        print(json.dumps(prepare(), indent=1))
    elif cmd == ["manifest"]:
        print(json.dumps(manifest(), indent=1))
    elif cmd == ["request"]:
        print(json.dumps({"stage": STAGE, "run": RUN, **CAPS}, indent=1))
    elif cmd == ["run"]:
        print(json.dumps(run(), indent=1, default=str))
    else:
        print(__doc__)
