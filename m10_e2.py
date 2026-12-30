#!/usr/bin/env python3
"""SCALE001-M10 E2 (turn 77): capability-transition intervention experiment. TRUSTED SIDE. $0, no model request.
Protocol (frozen before any launch): docs/scale001/m10/handover/compat/e2/E2_PROTOCOL.md.

Question: after a physically successful recovery whose end state the frozen E1 joint rule flags, does a fixed joint-space
transition into pi0.5's natural joint range change pi0.5's continuation? Six situations (2 handover, 4 stacking), two
conditions each, one stochastic run per condition:
  A  replay the recorded episode to the hand-back step T, then return control to pi0.5 (its queue is cleared, as at the
     recorded hand-back);
  B  the same replay, then the fixed transition below (run as a capability under the unchanged trusted runtime and its
     action validator), then return control to pi0.5.

  ../external/scale001/policy-venv/bin/python -B m10_e2.py inputs <extracted archive root>   CPU: pinned replay inputs
  ../external/scale001/policy-venv/bin/python -B m10_e2.py prepare     CPU: transition programs, instruction subsets, plans
  ../external/scale001/policy-venv/bin/python -B m10_e2.py check       CPU: pre-launch validation (no simulator)
  ../external/scale001/policy-venv/bin/python -B m10_e2.py manifest    what the authorization must repeat
  ../external/scale001/policy-venv/bin/python -B m10_e2.py run         two launches, once, under the written authorization
  ../external/scale001/policy-venv/bin/python -B m10_e2.py finish      CPU: per-pair evaluation -> e2/result.json

The transition rule (CORE, below) is the only new motion. It is shared verbatim by the trusted side (tests, evaluation) and
the generated capability programs; it is not tuned against outcomes and is never retried."""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

COMPAT = ROOT / "docs/scale001/m10/handover/compat"
E2 = COMPAT / "e2"
PROTOCOL = E2 / "E2_PROTOCOL.md"
EXT = ROOT.parent / "external/scale001"
ARCHIVE = EXT / "archive"
OUT = EXT / "out"
RUNS = OUT / "m4r1"
WORK = OUT / "m10e2"
INPUTS = WORK / "inputs"
AUTH = E2 / "e2_authorization.json"
LEDGER = WORK / "gpu_ledger_e2.jsonl"
LAUNCHER = E2 / "run_e2.sh"
ABSTAIN = ROOT / "docs/scale001/m4r1/fixtures/abstain.py"
HO, ST = "handover_block", "stack_blocks_three"
LABELS = {HO: "e2_ho", ST: "e2_stack"}                     # launch order: handover, then stacking
ORDER = (HO, ST)

# ------------------------------------------------------------------ the six situations (E1 events.json; flagged, physically recovered)
SITUATIONS = [
    {"id": "ho_3116", "task": HO, "unit": "m10ho_closed", "run": "ho_res_score1_v1", "episode": 10, "seed": 3116, "policy_seed": 0, "T": 466, "end_at": 885},
    {"id": "ho_3113", "task": HO, "unit": "m10ho_closed", "run": "ho_res_score1_v1", "episode": 14, "seed": 3113, "policy_seed": 0, "T": 471, "end_at": 881},
    {"id": "st_10364", "task": ST, "unit": "m4v1", "run": "v1_b02", "episode": 29, "seed": 10364, "policy_seed": 1, "T": 491, "end_at": None},
    {"id": "st_10828", "task": ST, "unit": "rcv1", "run": "rcv1_p05", "episode": 14, "seed": 10828, "policy_seed": 0, "T": 497, "end_at": None},
    {"id": "st_10841", "task": ST, "unit": "rcv1", "run": "rcv1_p08", "episode": 6, "seed": 10841, "policy_seed": 0, "T": 488, "end_at": None},
    {"id": "st_10847", "task": ST, "unit": "rcv1", "run": "rcv1_p09", "episode": 10, "seed": 10847, "policy_seed": 0, "T": 1038, "end_at": None},
]
INSTR_SRC = {HO: ROOT / "docs/scale001/m10/handover/instructions_ho.json",
             ST: [ROOT / "docs/scale001/m4v1/instructions_v1.json", ROOT / "docs/scale001/m4rc/v1/instructions_rcv1.json"]}

# ------------------------------------------------------------------ frozen parameters
UPRIGHT_MAX_DEG = 30                       # = E1 R8 (handover physical label)
GATE_WINDOW = 5                            # stacking label over steps T-4..T (= E1 R8); handover: the row at T
BLOCK_M, FINGER_M, LYING_DEG = 0.01, 0.002, 60.0          # = m10_ho_fidelity (reconstruction comparability)
EPISODE_STEPS = 1200
CAP_S = 3400                               # process timeouts and episode guard: total wall of both launches (1.0 GPU-h authorized; cleanup margin)
EP_WORST_S = {HO: 280, ST: 420}            # 885 x 0.30 s, 1200 x 0.34 s (slowest recorded steps of the source runs)
START_S = 300
STORAGE_CAP_GB = 0.15
PEAK_GB, CEILING_GB, MARGIN_GB = 0.5, 45.0, 20.0           # = the acquisition tool host's disk guard
CLAIM = "one stochastic run per condition and situation: a paired difference is an observation, not a causal estimate"

CORE = r'''
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
STEP_RAD, INWARD_RAD, HOLD_STEPS, OPEN, MAX_CHUNK = 0.10, 0.05, 5, 0.5, 50


def phase(q):
    return "L%s_R%s" % ("open" if q[6] >= OPEN else "closed", "open" if q[13] >= OPEN else "closed")


def transition_plan(q, support):
    """Fixed E2 transition. q: 14-D commanded state at hand-back; support: phase -> 12 x [lo, hi] (E1 joint support).
    Only arm joints outside the support move, each to its nearest support bound moved INWARD_RAD inside; every other
    entry (other joints, both grippers) is held at q. Straight line in joint space, all moving joints arriving together,
    at most STEP_RAD per step, then HOLD_STEPS steps holding the target."""
    q = [float(x) for x in q]
    ph = phase(q)
    box = support.get(ph)
    if box is None:
        return {"phase": ph, "undetermined": True, "moved": [], "target": None, "rows": []}
    target, moved = list(q), []
    for k, j in enumerate(ARM):
        lo, hi = box[k]
        if q[j] < lo:
            target[j], _ = lo + INWARD_RAD, moved.append(j)
        elif q[j] > hi:
            target[j], _ = hi - INWARD_RAD, moved.append(j)
    if not moved:
        return {"phase": ph, "undetermined": False, "moved": [], "target": target, "rows": []}
    n = max(1, int(math.ceil(max(abs(target[j] - q[j]) for j in moved) / STEP_RAD - 1e-9)))
    rows = [[q[i] + (target[i] - q[i]) * k / n for i in range(14)] for k in range(1, n + 1)] + [list(target) for _ in range(HOLD_STEPS)]
    return {"phase": ph, "undetermined": False, "moved": moved, "target": target, "rows": rows}
'''
exec(compile(CORE, "m10_e2.CORE", "exec"), globals())

PROGRAM = '''"""SCALE001-M10 E2 fixed compatibility transition for {task} (generated by m10_e2.programs; never edit by hand).
Not an acquired capability: a fixed framework primitive. It sees only the declared runtime observation."""
import math

SUPPORT = {support}
{core}

class RecoveryCapability:
    def reset(self, instruction, history):
        self.rows = None

    def step(self, observation, remaining_budget):
        if self.rows is None:
            plan = transition_plan(observation["joint_cmd"].tolist(), SUPPORT)
            self.rows, self.moved = plan["rows"], plan["moved"]
        if not self.rows:
            return {{"actions": None, "status": "completed", "evidence": "transition done; moved joints %s" % self.moved}}
        a, self.rows = self.rows[:MAX_CHUNK], self.rows[MAX_CHUNK:]
        return {{"actions": a, "status": "continue", "evidence": "transition"}}
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p)] if p.exists() else []


def support(task):
    s = json.loads((COMPAT / "support.json").read_text())["tasks"][task]["phases"]
    return {ph: v["joint_support"] for ph, v in s.items() if "joint_support" in v}


def program_path(task):
    return E2 / f"program_{task}" / "transition.py"


def program_source(task):
    return PROGRAM.format(task=task, support=json.dumps(support(task), sort_keys=True), core=CORE.strip("\n"))


# ------------------------------------------------------------------ trusted-side labels and monitoring
def movable(hdr):
    return sorted(k for k, v in hdr.get("task_entities", {}).items() if "PhysxRigidDynamicComponent" in v)


def tilt(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, abs(1 - 2 * (x * x + y * y))))))


def recovered(task, row, hdr):
    """Physical recovery label of one privileged row (E1 R8): handover block upright; stacking b2_on_b1. None if unknown."""
    if row is None or hdr is None:
        return None
    if task == HO:
        return tilt(row["objects"]["box"][3:7]) < UPRIGHT_MAX_DEG
    import scale001_m1b2_labels as LB
    v = LB.relations(ST, row, hdr).get("b2_on_b1")
    return None if v is None else bool(v)


def gate_rows(task, T):
    return list(range(T - GATE_WINDOW + 1, T + 1)) if task == ST else [T]


def decide_at_T(task, condition, rows, hdr, q, sup):
    """What happens at the hand-back step T. rows: step -> privileged row. Returns the decision record."""
    labs = [recovered(task, rows.get(k), hdr) for k in gate_rows(task, max(rows) if rows else 0)]
    rec = None if None in labs or not labs else all(labs)
    plan = transition_plan(q, sup)
    d = {"condition": condition, "recovered_at_T": rec, "phase": plan["phase"], "moved": plan["moved"], "planned_steps": len(plan["rows"])}
    if condition == "A":
        return {**d, "action": "direct", "why": "condition A"}
    if rec is not True:
        return {**d, "action": "direct", "why": "not physically recovered at T (or no privileged record): no transition"}
    if plan["undetermined"] or not plan["moved"]:
        return {**d, "action": "direct", "why": "no incompatible joint (or undetermined phase): no transition"}
    return {**d, "action": "transition", "why": "incompatible joints " + str(plan["moved"])}


def contact_pairs(row, objs):
    """(left, right) contact category against movable objects (E1 R5) and the raw robot-object contact pairs."""
    cat, raw = {"fl": set(), "fr": set()}, []
    for c in (row or {}).get("contacts", []):
        a, b = c[0], c[1]
        for x, y in ((a, b), (b, a)):
            if y in objs and x[:2] in cat and x[2:3] == "_":
                cat[x[:2]].add("fingers" if x.endswith(("link7", "link8")) else "arm")
                raw.append([x, y])
    f = lambda s: "arm" if "arm" in s else ("fingers" if s else "none")  # noqa: E731
    return f"{f(cat['fl'])}|{f(cat['fr'])}", sorted(raw)


def monitor(task, row, hdr):
    """One transition step: recovery label, contacts, object poses, wrist cameras. stop = the transition must end here."""
    rec = recovered(task, row, hdr)
    objs = movable(hdr or {})
    pair, raw = contact_pairs(row, objs)
    return {"recovered": rec, "stop": rec is not True, "why": None if rec is True else ("e2_recovery_lost" if rec is False else "e2_monitor_unavailable"),
            "contact_pair": pair, "contacts": raw, "objects": {k: (row or {}).get("objects", {}).get(k) for k in objs},
            "wrist_cameras": (row or {}).get("wrist_cameras")}


def compare(r1, r2, hdr, task):
    """Reconstruction comparability of two privileged rows at T (frozen; the m10_ho_fidelity thresholds for every movable object)."""
    if r1 is None or r2 is None:
        return False, {"missing": True}
    objs = movable(hdr)
    d = {k: math.dist(r1["objects"][k][:3], r2["objects"][k][:3]) for k in objs}
    lying = {k: (tilt(r1["objects"][k][3:7]) > LYING_DEG) == (tilt(r2["objects"][k][3:7]) > LYING_DEG) for k in objs}
    f1 = {f["joint"]: f["qpos"] for s in ("left", "right") for f in r1["gripper_fingers_measured"][s]}
    f2 = {f["joint"]: f["qpos"] for s in ("left", "right") for f in r2["gripper_fingers_measured"][s]}
    fe = max((abs(f1[j] - f2[j]) for j in f1 if j in f2), default=0.0)
    p1, p2 = contact_pairs(r1, objs)[0], contact_pairs(r2, objs)[0]
    det = {"max_object_m": round(max(d.values()), 5), "object_m": {k: round(v, 5) for k, v in d.items()}, "tilt_class_same": all(lying.values()),
           "contact_pair": [p1, p2], "finger_err_m": round(fe, 6), "recovered": [recovered(task, r1, hdr), recovered(task, r2, hdr)]}
    ok = max(d.values()) <= BLOCK_M and det["tilt_class_same"] and p1 == p2 and fe <= FINGER_M and set(f1) == set(f2)
    return ok, det


# ------------------------------------------------------------------ inputs (CPU, once)
def members(s):
    r, ep, seed, t = s["run"], s["episode"], s["seed"], s["task"]
    return {"steps": f"m4r1/{r}/record/ep{ep:02d}_seed{seed}/steps.jsonl", "summary": f"m4r1/{r}/record/ep{ep:02d}_seed{seed}/summary.json",
            "priv": f"m4r1/{r}/privileged/priv_{t}_seed{seed}_ep{ep:02d}.jsonl", "rt": f"m4r1/{r}/rt/rt_{t}_seed{seed}_ep{ep:02d}.jsonl"}


def manifest_sha(unit, member):
    for line in open(ARCHIVE / f"{unit}.manifest.tsv"):
        p, _, h = line.rstrip("\n").split("\t")
        if p == member:
            return h
    raise KeyError(member)


def inputs(src_root):
    """From archive members extracted under src_root (verified against the archive manifests): replay files (executed
    actions of steps 1..T) and the reference record (source rows around T, outcome, provenance)."""
    src_root = Path(src_root)
    INPUTS.mkdir(parents=True, exist_ok=True)
    (E2 / "inputs").mkdir(parents=True, exist_ok=True)
    out = {}
    for s in SITUATIONS:
        m = members(s)
        for k, p in m.items():
            if sha(src_root / p) != manifest_sha(s["unit"], p):
                raise SystemExit(f"{s['id']}: {p} differs from the archive manifest")
        steps, summ, priv, rt = jl(src_root / m["steps"]), json.loads((src_root / m["summary"]).read_text()), jl(src_root / m["priv"]), jl(src_root / m["rt"])
        T, hdr, rows = s["T"], priv[0], {r["step"]: r for r in priv[1:] if "step" in r}
        acts = [r for r in steps if "action" in r and 1 <= r["step"] <= T]
        if [r["step"] for r in acts] != list(range(1, T + 1)):
            raise SystemExit(f"{s['id']}: recorded actions 1..T incomplete")
        inv = summ["capability"]["invocations"]
        last = max((c for c in inv if c.get("steps")), key=lambda c: c["end_step"])
        if last["end_step"] != T or summ["plan"]["env_seed"] != s["seed"] or summ["plan"]["policy_seed"] != s["policy_seed"]:
            raise SystemExit(f"{s['id']}: hand-back step or seeds differ from the source")
        if s["end_at"] is not None and summ["steps"] != s["end_at"]:
            raise SystemExit(f"{s['id']}: source episode end {summ['steps']} != {s['end_at']}")
        rp = INPUTS / f"{s['id']}_replay.jsonl"
        with open(rp, "w") as f:
            for r in acts:
                f.write(json.dumps({"step": r["step"], "action": r["action"]}) + "\n")
        state = {r["step"]: r.get("state") for r in steps}
        first = next((r for r in steps if r["step"] == T + 1), None)
        ref = {"situation": s, "provenance": {"archive_unit": s["unit"], "members_sha256": {k: manifest_sha(s["unit"], p) for k, p in m.items()}},
               "instruction": summ["instruction"], "source_plan": summ["plan"], "source_invocations": inv,
               "source_outcome": {"success_signal_seen": summ["success_signal_seen"], "closed_by": summ["closed_by"], "steps": summ["steps"],
                                  "first_success_step": next((r["step"] for r in steps if r.get("is_success")), None)},
               "state_at_T": state.get(T), "first_action_after_T": first.get("action") if first else None, "first_source_after_T": first.get("source") if first else None,
               "header": {k: hdr.get(k) for k in ("task", "seed", "task_entities", "finger_links", "task_attribute_entities")},
               "priv_rows": {str(k): rows.get(k) for k in range(T - GATE_WINDOW + 1, T + 1)},
               "robot_base_pose": rt[0]["robot_base_pose"], "rt_at_T": next((x for x in rt[1:] if x.get("step") == T), None),
               "replay_sha256": sha(rp)}
        (E2 / "inputs" / f"{s['id']}_ref.json").write_text(json.dumps(ref, indent=1) + "\n")
        out[s["id"]] = {"T": T, "replay_sha256": ref["replay_sha256"], "source_success": summ["success_signal_seen"]}
    return out


def ref(sid):
    return json.loads((E2 / "inputs" / f"{sid}_ref.json").read_text())


# ------------------------------------------------------------------ programs, instructions, plans (CPU)
def instructions(task):
    srcs = INSTR_SRC[task] if isinstance(INSTR_SRC[task], list) else [INSTR_SRC[task]]
    pairs = {}
    for p in srcs:
        pairs.update(json.loads(Path(p).read_text())["pairs"])
    want = {f"{task}|{s['seed']}": pairs[f"{task}|{s['seed']}"] for s in SITUATIONS if s["task"] == task}
    for s in SITUATIONS:
        if s["task"] == task and want[f"{task}|{s['seed']}"]["instruction"] != ref(s["id"])["instruction"]:
            raise SystemExit(f"{s['id']}: manifest instruction differs from the recorded one")
    return {"kind": "E2 subset of the recorded scenes' frozen instructions", "sources": [str(Path(p).relative_to(ROOT)) for p in srcs], "pairs": want}


def instr_path(task):
    return E2 / f"instructions_{task}.json"


def plans(task):
    """A then B per situation. The two plans differ only in "e2.condition" and B's "capability"."""
    out = []
    for s in [x for x in SITUATIONS if x["task"] == task]:
        for cond in ("A", "B"):
            out.append({"env_seed": s["seed"], "policy_seed": s["policy_seed"], "rollout": len(out) + 1, "arm": "A", "situation": s["id"],
                        "replay": {"steps": str(INPUTS / f"{s['id']}_replay.jsonl"), "until": s["T"]},
                        "e2": {"task": task, "condition": cond, "handback_step": s["T"], "end_at": s["end_at"]},
                        **({"capability": str(program_path(task))} if cond == "B" else {})})
    return out


def plan_path(task):
    return E2 / f"plans_{task}.json"


def prepare():
    out = {}
    for task in ORDER:
        program_path(task).parent.mkdir(parents=True, exist_ok=True)
        program_path(task).write_text(program_source(task))
        instr_path(task).write_text(json.dumps(instructions(task), indent=1) + "\n")
        plan_path(task).write_text(json.dumps(plans(task), indent=1) + "\n")
        out[task] = {"program_sha256": sha(program_path(task)), "plans": len(plans(task))}
    return out


# ------------------------------------------------------------------ resources
def steps_bound(task):
    return sum(2 * (s["end_at"] or EPISODE_STEPS) for s in SITUATIONS if s["task"] == task)


def worst_s(task):
    return steps_bound(task) * EP_WORST_S[task] / (max(s["end_at"] or EPISODE_STEPS for s in SITUATIONS if s["task"] == task)) + START_S


def caps():
    return {"launches": 2, "episodes": 2 * len(SITUATIONS), "gpu_h": 1.0, "enforced_wall_s": CAP_S, "api_usd": 0, "model_requests": 0,
            "extra_storage_gb": STORAGE_CAP_GB, "simulation_only": True, "training": False, "downloads": 0}


def used_storage_gb():
    """Storage added by E2: the inputs and both launch directories."""
    tot = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file()) if WORK.exists() else 0
    for lab in LABELS.values():
        d = RUNS / lab
        if d.exists():
            tot += sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and not p.is_symlink())
    return tot / 1e9


def guard(task, used_s, footprint_gb, free_gb, storage_gb, busy, projected_gb):
    """Before a launch (pure; inputs measured by the caller). None = may launch."""
    if used_s + min(worst_s(task), EP_WORST_S[task] + START_S) > CAP_S:
        return f"GPU limit: {used_s:.0f} s used of {CAP_S} s"
    if footprint_gb + PEAK_GB > CEILING_GB or free_gb - PEAK_GB < MARGIN_GB:
        return f"disk guard: footprint {footprint_gb:.3f} GB (+{PEAK_GB}) vs {CEILING_GB}, free {free_gb:.1f} GB vs {MARGIN_GB}"
    if storage_gb + projected_gb > STORAGE_CAP_GB:
        return f"storage limit: {storage_gb:.3f} GB used + {projected_gb:.3f} GB projected > {STORAGE_CAP_GB} GB"
    return busy or None


def projected_gb(task, done):
    """Size of the next launch at its step bound: bytes per simulated step of the launches done so far; before any, 8 KB per
    step (the largest measured: ho_v3c_sF 7.3 KB, ho_res_score1_v1 6.1 KB, rcv1_p05 about 3.5 KB)."""
    per_step = 8e-6
    if done:
        b = sum(sum(p.stat().st_size for p in (RUNS / LABELS[t]).rglob("*") if p.is_file()) for t in done) / 1e9
        st = sum(sum(e["steps"] for e in jl(RUNS / LABELS[t] / "record/episodes.jsonl")) for t in done)
        per_step = b / max(st, 1)
    return per_step * steps_bound(task)


# ------------------------------------------------------------------ manifest, authorization, run
MODULES = ["m10_e2.py", "m10_e2_client.py", "m10_e2_eval.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py",
           "scale001_eval_recorder_m4.py", "scale001_m4rc_provenance.py", "m10_ho_calling.py", "m10_ho_cont.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py",
           "scale001_m4_simguard.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_kin.py", "scale001_serve_m3.py", "scale001_m3_sidecar.py",
           "scale001_priv_recorder_b2b.py", "scale001_m1b2_labels.py", "src/robot_agent/code_sandbox.py"]


def manifest():
    files = [PROTOCOL, LAUNCHER, COMPAT / "support.json", COMPAT / "E1_RULES.md"] + [program_path(t) for t in ORDER] + [instr_path(t) for t in ORDER] + \
            [plan_path(t) for t in ORDER] + [E2 / "inputs" / f"{s['id']}_ref.json" for s in SITUATIONS] + [INPUTS / f"{s['id']}_replay.jsonl" for s in SITUATIONS]
    return {"stage": "m10_e2", "caps": caps(), "labels": LABELS, "order": list(ORDER), "situations": SITUATIONS,
            "transition": {"step_rad": STEP_RAD, "inward_rad": INWARD_RAD, "hold_steps": HOLD_STEPS, "open": OPEN},
            "modules_sha256": {m: sha(ROOT / m) for m in MODULES},
            "files_sha256": {str(Path(p).relative_to(ROOT) if str(p).startswith(str(ROOT)) else Path(p).relative_to(EXT)): sha(p) if Path(p).exists() else "missing" for p in files},
            "policy": {"checkpoint": str(EXT / "checkpoints/pi05_robotwin_m0a2")}}


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no E2 authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if (WORK / "run.json").exists() or any((RUNS / lab).exists() for lab in LABELS.values()):
        return "E2 has already run; it runs once"
    return None


def configure(task):
    """The existing driver (scale001_m4rc_v1_driver.run_process: one simulator, guards, cleanup, ledger) with E2's task,
    configuration, instructions and launcher."""
    import m10_ho_cont as HC
    import scale001_m4r1_driver as DRV
    import scale001_m4rc_v1_driver as V
    V.TASK, V.CFG = task, (HC.CFG if task == HO else DRV.CFG)
    V.INSTR, V.LAUNCHER, V.V3 = str(instr_path(task)), str(LAUNCHER), str(ABSTAIN)
    V.LEDGER = V.DRV.LEDGER = str(LEDGER)
    V.CAP_S = V.DRV.CAP_S = CAP_S
    V.EP_WORST_S = EP_WORST_S[task]
    return V


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    WORK.mkdir(parents=True, exist_ok=True)
    log, done = {"end": "complete", "launches": []}, []
    try:
        for task in ORDER:
            V = configure(task)
            free = shutil.disk_usage(DRV.OUT).free / 1e9
            why = guard(task, DRV.gpu_used_s(), DRV.footprint_gb(), free, used_storage_gb(), SG.busy(), projected_gb(task, done))
            if why:
                log["end"] = f"stopped before {LABELS[task]}: {why}"
                return log
            timeout = CAP_S - DRV.gpu_used_s()
            wall, rc, cl = V.run_process(LABELS[task], json.loads(plan_path(task).read_text()), timeout, "m10_e2")
            done.append(task)
            log["launches"].append({"label": LABELS[task], "wall_s": wall, "rc": rc, "cleanup": cl, "gpu_used_s": DRV.gpu_used_s(), "storage_gb": round(used_storage_gb(), 4)})
            if rc != 0:
                log["end"] = f"stopped after {LABELS[task]}: rc {rc}"
                return log
    finally:
        log["storage_gb"] = round(used_storage_gb(), 4)
        (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


# ------------------------------------------------------------------ pre-launch validation (CPU)
def check():
    """Everything that can be validated without a simulator."""
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    res, bad = {"situations": {}}, []
    for s in SITUATIONS:
        r = ref(s["id"])
        if sha(INPUTS / f"{s['id']}_replay.jsonl") != r["replay_sha256"]:
            bad.append(f"{s['id']}: replay file changed")
        q, sup, hdr = r["state_at_T"], support(s["task"]), r["header"]
        rows = {int(k): v for k, v in r["priv_rows"].items()}
        dA, dB = decide_at_T(s["task"], "A", rows, hdr, q, sup), decide_at_T(s["task"], "B", rows, hdr, q, sup)
        plan = transition_plan(q, sup)
        viol = validate(plan["rows"], q, r["robot_base_pose"]["left"])
        steps = [max(abs(b[j] - a[j]) for j in ARM) for a, b in zip([q] + plan["rows"], plan["rows"])]
        held = all(row[i] == q[i] for row in plan["rows"] for i in range(14) if i not in plan["moved"])
        res["situations"][s["id"]] = {"recovered_at_T_source": dA["recovered_at_T"], "decision_A": dA["action"], "decision_B": dB["action"], "moved": plan["moved"],
                                      "steps": len(plan["rows"]), "max_step_rad": round(max(steps), 4), "others_and_grippers_held": held, "validator": viol}
        if dA["action"] != "direct" or dB["action"] != "transition" or viol or not held or max(steps) > STEP_RAD + 1e-9:
            bad.append(f"{s['id']}: pre-launch check failed")
    for t in ORDER:
        if program_path(t).read_text() != program_source(t):
            bad.append(f"{t}: program differs from the generated source")
        p = json.loads(plan_path(t).read_text())
        if p != plans(t):
            bad.append(f"{t}: plans differ")
    free = shutil.disk_usage(DRV.OUT).free / 1e9
    fp = DRV.footprint_gb()
    res["resources"] = {"footprint_gb": round(fp, 3), "headroom_to_44_5_gb": round(44.5 - fp, 3), "free_gb": round(free, 1), "simulator_busy": SG.busy(),
                        "gpu_used_s": sum(x["wall_s"] for x in jl(LEDGER)), "worst_wall_s": {t: round(worst_s(t)) for t in ORDER},
                        "projected_storage_gb": {t: round(projected_gb(t, []), 3) for t in ORDER}, "storage_used_gb": round(used_storage_gb(), 4)}
    res["guard_first_launch"] = guard(ORDER[0], 0.0, fp, free, used_storage_gb(), SG.busy(), projected_gb(ORDER[0], []))
    res["bad"] = bad
    res["ok"] = not bad and res["guard_first_launch"] is None
    return res


def validate(rows, q, base_pose):
    """The unchanged runtime validator on a planned transition, chunk by chunk as the runtime sees it (empty list = accepted)."""
    import scale001_m3_kin as K
    import scale001_m3_runtime as RT
    if not rows:
        return []
    kin = K.Kinematics(str(RT.URDF), base_pose)
    out = []
    for i in range(0, len(rows), MAX_CHUNK):
        prev = q if i == 0 else rows[i - 1]
        out += RT.validate_chunk(rows[i:i + MAX_CHUNK], prev, kin, EPISODE_STEPS)
    return out


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"inputs": lambda: inputs(sys.argv[2]), "prepare": prepare, "check": check, "manifest": manifest, "run": run}.get(cmd)
    if cmd == "finish":
        import m10_e2_eval as EV
        f = EV.finish
    print(json.dumps(f(), indent=1, default=str) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
