#!/usr/bin/env python3
"""SCALE001-M6-R2: ClothDojo shirt_fold acquisition backend (standard library only; starts no simulator, makes no model
call). The cloth counterpart of m8_insert.py: the acquisition loop, tools, working cycle, automatic scoring, static
check, limits and cost guard stay the frozen M4-A1 harness (scale001_m4a1_coder.Synthesis), unchanged and imported.
This backend replaces only what is task-specific, and the replacements are the same for every arm:
  task text      TASK below: interface facts only. No folding strategy, no grasp point, no fold line, no
                 reference shape, no fold-quality features, no success threshold.
  tool host      m6_cloth_host.py in the policy environment (ops bounds / run_python / check / collect / score),
                 started without credentials, holding ONE partition; episodes run in the cloth simulator process
                 through the trusted driver
  safety         m6_cloth_safety.py with the frozen contract docs/scale001/m6r2/safety_contract.json
  evaluation     upstream's official fold scorer, unchanged; the evaluation hash names this backend's files

PARTITIONS are by GARMENT (docs/scale001/m6r2/partitions.json, frozen prospectively): no garment is in two
partitions; the two M6-R1 diagnostic garments are the diagnostics; practice and development come from the seen pool
in a salted-hash order fixed before any of their files was fetched; the independent evaluation is the unseen pool,
whose files are not on this machine. An acquisition host serves only practice items, as opaque names.

  .venv/bin/python m6_cloth.py partitions        write docs/scale001/m6r2/partitions.json from the trusted inventory
  .venv/bin/python m6_cloth.py check             the partition file is valid and equals a fresh build"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m6r2"
M6 = ROOT.parent / "external/scale001_m6"
INVENTORY = M6 / "hf/benchmark/conditions/nocs-fold/states/meta.json"          # trusted; never served
PARTITION_FILE = DOCS / "partitions.json"
CONTRACT = DOCS / "safety_contract.json"
TASK_ID = "clothdojo/shirt_fold@ba4cf0b8/nocs-fold@a0628f42"
PARTITIONS = ("adapter_diagnostics", "acquisition_practice", "methodology_development", "independent_evaluation")
SERVED = ("adapter_diagnostics", "acquisition_practice", "methodology_development")    # a host may hold one of these; never the independent evaluation
SALT = "scale001-m6r2-partition-2026-12-07"
DIAGNOSTICS = ("rand_00A7LZGTAJ", "rand_00GEDVLKJJ")                               # chosen in M6-R1: first two of the seen pool in recorded order
SIZES = {"acquisition_practice": 4, "methodology_development": 4}
STATES_PER_GARMENT = 4
STATUSES = ("continue", "completed", "failed")
INSTRUCTION = "Fold the shirt."
BOUNDS = {"action_dim": 14, "max_chunk": 50, "episode_steps": 2000, "control_hz": 50, "step_limit_rad": 0.03, "call_timeout_s": 10.0, "episode_compute_s": 120.0, "image_hw": [480, 640]}
EVAL_FILES = [ROOT / f for f in ("m6_cloth.py", "m6_cloth_host.py", "m6_cloth_safety.py", "scale001_eval_recorder_m6r2.py", "m6_r2.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py",
                                 "src/robot_agent/code_sandbox.py")]


class ProtocolError(Exception):
    pass


# ------------------------------------------------------------------ partitions
def _order(asset_id):
    return hashlib.sha256(f"{SALT}|{asset_id}".encode()).hexdigest()


def build_partitions(inventory=INVENTORY):
    """The partition file's content from the trusted inventory. Items are (garment, initial-state index); within a
    partition the state index cycles 0..3 over the garments in their hash order, so every heading appears."""
    raw = Path(inventory).read_bytes()
    assets = json.loads(raw)["assets"]
    seen = [a for a in assets if a["split"] == "seen"]
    unseen = [a for a in assets if a["split"] == "unseen"]
    if [a["asset_id"] for a in seen[:2]] != list(DIAGNOSTICS):
        raise ProtocolError("the diagnostic garments are no longer the first two of the seen pool")
    rest = sorted((a for a in seen if a["asset_id"] not in DIAGNOSTICS), key=lambda a: _order(a["asset_id"]))
    parts, k = {}, 0
    parts["adapter_diagnostics"] = {"garments": list(DIAGNOSTICS), "items": [[DIAGNOSTICS[0], 0], [DIAGNOSTICS[1], 1]]}
    for name in ("acquisition_practice", "methodology_development"):
        g = [a["asset_id"] for a in rest[k:k + SIZES[name]]]
        k += SIZES[name]
        parts[name] = {"garments": g, "items": [[x, i % STATES_PER_GARMENT] for i, x in enumerate(g)]}
    ids = sorted(a["asset_id"] for a in unseen)
    parts["independent_evaluation"] = {"garments_count": len(ids), "garments_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "pool": "unseen",
                                       "items": "not drawn; every garment and initial state of the unseen pool, scored only at a final evaluation that is separately authorized",
                                       "files_on_this_machine": False}
    info = {a["asset_id"]: {"particles": a["particle_count"], "states_sha256": a["sha256"]} for a in seen}
    return {"schema": "m6-cloth-partitions/1", "task": TASK_ID, "rule": f"garment-level; diagnostics fixed in M6-R1; practice and development = the seen pool without the diagnostics, ordered by sha256('{SALT}|<garment>'), first {SIZES['acquisition_practice']} then next {SIZES['methodology_development']}; state index = position mod 4; independent evaluation = the unseen pool",
            "inventory_sha256": hashlib.sha256(raw).hexdigest(), "partitions": parts, "garment_facts": {g: info[g] for p in SERVED for g in parts[p]["garments"]},
            "not_served": ["independent_evaluation", "official_benchmark (all 200 garments x 4 states, upstream's own evaluation)"]}


def protocol(path=PARTITION_FILE):
    """The partition file, checked: garment-disjoint, served partitions from the seen pool only."""
    raw = Path(path).read_bytes()
    p = json.loads(raw)
    if p.get("schema") != "m6-cloth-partitions/1" or p.get("task") != TASK_ID or set(p["partitions"]) != set(PARTITIONS):
        raise ProtocolError("not a partition file of this task")
    seen = {}
    for name in SERVED:
        part = p["partitions"][name]
        if not part["items"] or any(g not in part["garments"] for g, _ in part["items"]) or any(type(i) is not int or not 0 <= i < STATES_PER_GARMENT for _, i in part["items"]):
            raise ProtocolError(f"{name}: items must name its own garments and a state index 0..3")
        for g in part["garments"]:
            if g in seen:
                raise ProtocolError(f"garment {g} is in both {seen[g]} and {name}")
            seen[g] = name
    return {**p, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(Path(path).resolve())}


def items(partition, proto=None):
    """Opaque item names of one served partition (a coder sees these, never garments, state indices or seeds)."""
    proto = proto or protocol()
    if partition not in SERVED:
        raise ProtocolError(f"partition {partition!r} is not served")
    return [f"{partition[:3]}{i + 1:02d}" for i in range(len(proto["partitions"][partition]["items"]))]


def resolve(partition, proto=None):
    """Trusted only: {item name: (garment, state index)}."""
    proto = proto or protocol()
    return dict(zip(items(partition, proto), (tuple(x) for x in proto["partitions"][partition]["items"])))


# ------------------------------------------------------------------ practice feedback (deterministic projection)
FEEDBACK_FIELDS = ("outcome", "official_success", "terminal_fold_quality", "ended", "steps_executed", "commands_validated", "chunks", "declared", "declaration_vs_official", "rejected", "safety_stop")
WITHHELD = ("the success threshold and hold time", "the five fold-quality features and their weights", "best and time-average fold quality and the quality curve", "reference (flat) geometry", "cloth particles, mesh and velocities",
            "grasp attachment flags", "garment identity, initial-state index, seeds, paths, partition", "any other item's result")


def practice_feedback(row):
    """What a coding agent may see of one scored practice episode (baseline F0 for cloth). `row` is the trusted row.
    A missing value is None (shown as unavailable), never zero."""
    off = row.get("official") or {}
    tq = (off.get("terminal") or {}).get("fold_quality")
    declared = row["ended"] if row["ended"] in ("completed", "failed") else None
    succ = off.get("success")
    return {"outcome": row["category"], "official_success": succ, "terminal_fold_quality": None if tq is None else round(float(tq), 2),
            "ended": row["ended"], "steps_executed": row["commands"], "commands_validated": row["validated_commands"], "chunks": row["chunks"], "declared": declared,
            "declaration_vs_official": None if declared is None or succ is None else ("agree" if (declared == "completed") == bool(succ) else "disagree"),
            "rejected": row["rejected"][:3], "safety_stop": row.get("safety_stop")}


def category(row, official):
    """One outcome category per episode, from the episode's end and the official verdict."""
    if row.get("safety_stop"):
        return "safety_stop"
    if official is None:
        return "not_scored"
    if official.get("success"):
        return "folded"
    return {"rejected_action": "rejected_action", "capability_error": "capability_error", "time_limit": "time_limit", "compute_budget": "time_limit"}.get(row["ended"], "not_folded")


# ------------------------------------------------------------------ task text (interface facts only)
TASK = """\
You are writing an execution capability, fold_shirt, for a simulated bimanual robot (two 6-joint Piper arms, each
with a parallel two-finger gripper) facing a table in a cloth simulator (ClothDojo, Newton). At the start of an
episode a shirt lies on the table, wrinkled and settled, at one of several headings; the garment, its size and its
heading differ between episodes. The task: fold the shirt. An episode lasts exactly {ep_steps} control steps
({ep_s} s at {hz} Hz) whatever your capability does; an episode succeeds when the simulator's own fold evaluation
judges the shirt folded and it stays folded for a while (you cannot see that evaluation, its features or its
threshold). Nobody has given you a strategy; finding one is the task.

Deliverable: one Python file defining

    class RecoveryCapability:                           # the class name is fixed by the common harness
        def reset(self, instruction, history): ...      # once per episode, before the first step
        def step(self, observation, remaining_budget):  # whenever the previous chunk has been executed
            return {"actions": <array (k, 14) or None>, "status": "continue" | "completed" | "failed", "evidence": "<short text>"}

ACTIONS. Each row is ONE control step of {dt_ms} ms: 14 ABSOLUTE targets
    [l1, l2, l3, l4, l5, l6, l_open, r1, r2, r3, r4, r5, r6, r_open]
l1..l6, r1..r6: joint angle targets of the left and right arm in radians; l_open, r_open: gripper openness, 0 closed
and 1 open. The arms are position-controlled and LAG their targets (measured without load: a joint commanded at
the step limit trailed its target by up to about 0.24 rad and needed about 0.5 s to settle; no overshoot was seen).
Closing a gripper (openness falling below 0.1) on cloth holds the cloth it touches; opening it (above 0.7) releases
it. "completed" or "failed" ends your control: the robot then holds your last command until the episode's last step,
and the evaluation reads the whole episode. "continue" needs 1..{max_chunk} rows. Every chunk is checked by the trusted
host BEFORE any row of it is executed, and a violation REJECTS the whole chunk (nothing is clipped or repaired): the
robot then holds your last executed command to the end of the episode.
  per row         14 finite numbers; joint angles inside the joint limits in history["limits"]; openness in [0, 1]
  per step        no arm angle may change by more than {step_lim} rad from the previous row (the first row of a chunk is
                  compared with the last executed row)
  geometry        at the commanded angles, the links must stay above the table (arm links by 3 cm, finger boxes not
                  below the table top), inside the area over the table, and the two arms (and each arm and the central
                  stand) at least 5 cm apart; checked with conservative boxes around the links
  per episode     at most {ep_steps} rows; at most {call_s} s per call and {ep_cpu} s of your own compute
During execution the trusted host also STOPS the episode, flagged, if the measured arm comes within 2 cm of the
table (arm links), within 2 cm of the other arm or the stand, if arm links touch anything, or if any state becomes
non-finite. A stopped episode is not evaluated and counts as a safety stop. Forces are not measured and not limited.

OBSERVATION (nested dict of numpy values, taken after the previous chunk was executed):
  step            control steps executed so far;  instruction (str);  remaining_steps
  state           (14,) the measured joint angles (rad) and gripper openness (0..1), same order as an action row. The
                  openness reads 0 after a close whether or not the gripper holds cloth: it does not tell you that
                  anything was grasped. Measured angles can lie slightly OUTSIDE the joint limits (at rest, joint 2 of
                  an arm read a value just below its lower limit 0): a row that repeats a measured angle unchanged can
                  be rejected.
  last_action     (14,) the last executed row (the initial state before the first chunk)
  images/cam_high, images/cam_left_wrist, images/cam_right_wrist   ({img_h}x{img_w}x3 uint8 RGB): a fixed camera above
                  the table and one camera on each wrist. The cloth is rendered white. No depth, no segmentation, no
                  object pose, no cloth state.
HISTORY (dict): instruction; limits (joint limits, step limit, chunk size); frames (always empty: observe through step()).

AVAILABLE TO THE CAPABILITY: imports {imports}. The capability runs in a sandbox with no network, no files other than
its inputs, no simulator access and no other process.

YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per practice item with history.npz and
trigger_obs.npz (the exact inputs of reset() and of the first step() of that episode); load_npz(path) returns the
nested dict; /evidence/index.json lists the items. show(img) returns an image to you (at most 4 per call). Every
version you save that passes the static check is SCORED AUTOMATICALLY on all practice items while the score budget
lasts ({max_score} scores; score_program re-scores the latest version and is charged the same way). A score runs your
capability in the simulator on each item from its start state under the real limits. You get per item only: the
outcome (folded / not_folded / rejected_action / capability_error / time_limit / safety_stop / not_scored), the
official success, the official fold quality at the end of the episode (a scalar rounded to two decimals; it is not a
probability or a percentage, higher is better, and success needs it above an undisclosed level for 3 s; two identical
runs of the same commands differed by up to 0.01, so smaller differences are not progress), how your episode ended,
the steps executed, the first rejection reasons, your completion claim against the official verdict, and totals. The
simulator is not deterministic. You never get coordinates or cloth state. At most {max_saves} saves, {max_turns} turns,
${max_cost} of model usage (estimated before each request). Your capability will later be evaluated on DIFFERENT
garments, so do not tune it to the items you can see. When you are done, call finish with a summary of how the
capability works and what you verified."""


def task_text(bounds, cfg, imports):
    kw = dict(ep_steps=bounds["episode_steps"], ep_s=bounds["episode_steps"] // bounds["control_hz"], hz=bounds["control_hz"], dt_ms=1000 // bounds["control_hz"], max_chunk=bounds["max_chunk"],
              step_lim=bounds["step_limit_rad"], call_s=f"{bounds['call_timeout_s']:.0f}", ep_cpu=f"{bounds['episode_compute_s']:.0f}", img_h=bounds["image_hw"][0], img_w=bounds["image_hw"][1],
              imports=", ".join(imports), max_score=cfg["max_score_calls"], max_saves=cfg["max_saves"], max_turns=cfg["max_turns"], max_cost=f"{cfg['max_cost_usd']:.2f}")
    text = TASK
    for k, v in kw.items():
        text = text.replace("{" + k + "}", str(v))
    return text


# ------------------------------------------------------------------ the common harness, task-specific parts only
def harness():
    """The harness classes for this backend, built on demand (the harness modules import the provider interface)."""
    import acquisition_autoscore as AS
    import scale001_m3_coder as M3
    import scale001_m4a1_coder as A1
    import scale001_m4r1_coder as R1
    allowed = tuple(m for m in M3.ALLOWED if m != "scale001_m3_kin")

    class ToolHost(M3.ToolHost):
        """m6_cloth_host.py in the policy environment, allowlisted environment, exactly one served partition."""

        def __init__(self, partition, records, evidence, traces, label="cloth", episode="official", stage=None):
            import m8_boundary as BD
            if partition not in SERVED:
                raise ProtocolError(f"partition {partition!r} is not served")
            env = {**BD.scrub_env(), "M6_CLOTH_PARTITION": partition, "M6_CLOTH_RECORDS": str(records), "M6_CLOTH_EVIDENCE": str(evidence), "M6_CLOTH_TRACES": str(traces), "M6_CLOTH_LABEL": label,
                   "M6_CLOTH_EPISODE": episode, **({"M6_DRIVER_STAGE": stage} if stage else {})}
            self.partition, self.episode = partition, episode
            self.p = subprocess.Popen([str(M3.POLICY_PY), str(ROOT / "m6_cloth_host.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))

    class Synthesis(A1.Synthesis):
        """The A1 working cycle on the cloth task. Only system() differs from A1."""

        def system(self):
            cycle = A1.CYCLE.replace("{cycle}", str(self.cfg["max_analysis_per_cycle"]))
            for a, b in (("(case = a directory name in /evidence, e.g. acq_n01)", "(case = a directory name in /evidence, as listed in /evidence/index.json)"),
                         ("that check on two fixed cases (one disrupted, one intact)", "that check on the fixed pre-check cases")):
                assert a in cycle, "the A1 cycle text changed; the backend adaptation no longer applies"
                cycle = cycle.replace(a, b)
            return task_text(self.bounds, self.cfg, allowed) + cycle

    class ClothAutoScore(AS.AutoScore, Synthesis):
        def __init__(self, run_dir, model_step=None, host=None, items=(), cases=None, max_saves=None, selection_rule="scored_in_session", **cfg):
            Synthesis.__init__(self, run_dir, model_step=model_step, host=host, cases=cases if cases is not None else [], **cfg)
            self.autoscore_setup(AS.evaluation_hash(EVAL_FILES, list(items), {"condition": R1.COND, "harness": "m6_cloth"}), max_saves if max_saves is not None else self.cfg["max_saves"], selection_rule, condition=R1.COND)

    return {"ToolHost": ToolHost, "Synthesis": Synthesis, "ClothAutoScore": ClothAutoScore, "ALLOWED": allowed}


if __name__ == "__main__":
    if sys.argv[1:] == ["partitions"]:
        if PARTITION_FILE.exists():
            sys.exit("the partition file exists and is frozen; it is never rewritten")
        PARTITION_FILE.write_text(json.dumps(build_partitions(), indent=1) + "\n")
        print(json.dumps({k: v.get("garments", v.get("garments_count")) for k, v in protocol()["partitions"].items()}, indent=1))
    elif sys.argv[1:] == ["check"]:
        p = protocol()
        fresh = build_partitions()
        print(json.dumps({"valid": True, "equals_fresh_build": all(p[k] == fresh[k] for k in fresh), "sha256": p["sha256"]}))
    else:
        sys.exit(__doc__)
