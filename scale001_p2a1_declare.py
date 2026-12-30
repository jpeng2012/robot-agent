#!/usr/bin/env python3
"""SCALE001-M3-P2-A1 prospective amendment: controlled tipped-mug challenge scenes (user authorization 2026-12-03,
option (a)). The 19 originally frozen P2 files are NOT modified; this writes a separate, dated amendment.

  python3 scale001_p2a1_declare.py pilot     -> docs/scale001/p2a1/plans/pilot_a1.json (feasibility only; excluded)
  python3 scale001_p2a1_declare.py freeze    -> docs/scale001/p2a1/amendment_a1.json + plans/<partition>.json

Seeds: unused hanging_mug seeds of the probed P2 range 9800-9999 (mug model ids from the P2 seed probe, recorded at
scene setup before any detector existed), in the FROZEN P2 rank order (scale001_p2_declare.rank), skipping every seed
already used by any P2 plan and the A1 pilot. Allocation order: acquisition_supplement, dev, confirmation, then the
reserves; within each partition dark and non-dark slots alternate (dark = models {0, 1}). Placements are drawn from a
per-scene RNG seeded by sha256('scale001-p2a1|placement|<seed>'); nothing depends on any detector."""
import hashlib
import json
import math
import sys
from pathlib import Path

import scale001_p2_declare as DEC

R = Path(__file__).resolve().parent
D = R / "docs/scale001/p2a1"
P2PLANS = R / "docs/scale001/p2/plans"
TYPES = ("open", "near_rack", "arm", "open")
ARM_OFFSETS = ([0.0, 0.0, 0.12], [0.0, -0.05, 0.10], [0.04, -0.04, 0.11])
OPEN_X, OPEN_Y = (-0.30, 0.15), (-0.15, 0.08)
TABLE_X, TABLE_Y = (-0.40, 0.40), (-0.25, 0.25)
SCENE = {"drop_m": 0.06, "settle_steps": 500}
RECORDING = {"cadence_physics_steps": 500, "max_keyframes": 7}       # reset + 4 placements + 1 arm hold (+1 spare)
ALLOC = {"acquisition_supplement": 6, "dev": 10, "confirmation": 10}
RESERVE = {"acquisition_supplement": 2, "dev": 4, "confirmation": 4}


class _Rng:
    """Deterministic uniform stream from sha256 (no numpy dependency on the host)."""

    def __init__(self, key):
        self.key, self.i = key, 0

    def u(self, lo, hi):
        self.i += 1
        h = int(hashlib.sha256(f"{self.key}|{self.i}".encode()).hexdigest()[:13], 16) / 16 ** 13
        return lo + (hi - lo) * h


def placements(seed):
    g = _Rng(f"scale001-p2a1|placement|{seed}")
    out = []
    for t in TYPES:
        pl = {"type": t, "tip_dir": round(g.u(0, 2 * math.pi), 4), "roll": round(g.u(0, 2 * math.pi), 4), "tilt": round(math.radians(g.u(80, 100)), 4)}
        if t == "near_rack":
            pl.update(dist=round(g.u(0.10, 0.16), 4), bearing=round(g.u(-math.pi, math.pi), 4))
        else:
            pl["xy"] = [round(g.u(*OPEN_X), 4), round(g.u(*OPEN_Y), 4)]
        if t == "arm":
            pl["arm"] = "left" if pl["xy"][0] < 0 else "right"
            pl["arm_offset"] = ARM_OFFSETS[int(g.u(0, len(ARM_OFFSETS) - 1e-9))]
        out.append(pl)
    return out


def model_of():
    m = {}
    for f in DEC.EXT.glob("probe_hm_*/probe.jsonl"):
        for ln in open(f):
            r = json.loads(ln)
            m[r["seed"]] = r["mug_model_id"]
    return m


def used_seeds():
    u = set(DEC.PILOT["hanging_mug"])
    for f in P2PLANS.glob("*.json"):
        u |= {e["seed"] for e in json.loads(f.read_text())["episodes"] if e["task"] == "hanging_mug"}
    return u


def episode(seed, part, mid):
    return {"task": "hanging_mug", "seed": seed, "scenario": "A1_tipped_set", "kind": "tipped_set", "partition": f"p2_{part}", "distribution": "challenge",
            "stratum_eval_only": DEC.stratum(mid), **SCENE, "placements": placements(seed)}


def free_ranked(exclude):
    m = model_of()
    return m, [s for s in DEC.rank("hanging_mug", DEC.POOL) if s in m and s not in exclude]


def pilot_seeds():
    m, free = free_ranked(used_seeds())
    return [next(s for s in free if m[s] in (0, 1)), next(s for s in free if m[s] not in (0, 1))]


def plan(eps, purpose):
    return {"purpose": purpose, **RECORDING, "episodes": eps}


def write_pilot():
    m = model_of()
    p = plan([episode(s, "a1_pilot", m[s]) for s in pilot_seeds()], "SCALE001-M3-P2-A1 feasibility pilot (excluded from every partition)")
    (D / "plans").mkdir(parents=True, exist_ok=True)
    (D / "plans/pilot_a1.json").write_text(json.dumps(p, indent=1) + "\n")
    print(json.dumps([(e["seed"], e["stratum_eval_only"]) for e in p["episodes"]]))


def assign():
    pilot = pilot_seeds()
    m, free = free_ranked(used_seeds() | set(pilot))
    taken, plans = set(), {}
    for part, n in list(ALLOC.items()) + [(f"{k}_reserve", v) for k, v in RESERVE.items()]:
        eps = []
        for j in range(n):
            want_dark = j % 2 == 0
            s = next(s for s in free if s not in taken and (m[s] in (0, 1)) == want_dark)
            taken.add(s)
            eps.append(episode(s, part.replace("_reserve", ""), m[s]))
        plans[part] = eps
    return pilot, plans


COLLECTIONS = {"acquisition_supplement": "acq_challenge_tipped", "dev": "dev_challenge_tipped", "confirmation": "confirmation_challenge_tipped"}
FROZEN_FILES = ("scale001_p2a1_declare.py", "scale001_p2a1_scenarios.py", "scale001_p2a1_collect.py", "scale001_p2_scenarios.py", "scale001_p2_collect.py", "scale001_p2_scorer.py",
                "docs/scale001/p2a1/plans/pilot_a1.json")


def freeze(pilot, plans):
    if (D / "amendment_a1.json").exists():
        sys.exit("amendment A1 is already frozen; never rewritten")
    for part, eps in plans.items():
        coll = COLLECTIONS[part.replace("_reserve", "")] + ("_reserve" if part.endswith("_reserve") else "")
        (D / "plans" / f"{part}.json").write_text(json.dumps({**plan(eps, f"SCALE001-M3-P2-A1 {part} (collection {coll})"), "collection": coll}, indent=1) + "\n")
    A = {
        "amendment": "SCALE001-M3-P2-A1, dated 2026-12-03, PROSPECTIVE: frozen before any A1 declared observation is collected and before any detector is acquired or evaluated on dev / confirmation",
        "authorization": "user prompt 'SCALE001-M3-P2-A1 - Resolve detector acquisition readiness blockers' (2026-12-03): option (a); disk ceiling 40 -> 45 GB conditional on physical capacity; P2 GPU aggregate 2 h unchanged; $0 API",
        "original_protocol_unchanged": "docs/scale001/p2/frozen_p2.json and the 19 files of docs/scale001/p2/freeze_p2_data.sha256 are not modified; acceptance thresholds, adequacy rules, scoring definitions and selection rule unchanged",
        "original_requirement": {"tipped_recall": {"items": 20, "scenes": 3, "per": "dev and confirmation separately"}},
        "actual_counts_before_a1": {"dev": {"visible_tipped_items": 8, "scenes": 5}, "confirmation": {"visible_tipped_items": 2, "scenes": 2},
                                    "acquisition": {"visible_tipped_items": 48, "scenes": 8, "dark_visible_tipped_items": 0},
                                    "determined_from": "evaluation labels only (docs/scale001/p2/readiness.json), before any acquired detector existed"},
        "why_inadequate": "the natural partitions are scripted task experts (no tipping); the frozen challenge kinds tip the mug by a tilted release from the gripper (D1 place_tipped), and after release the mug mostly rolled partly or wholly out of the head camera's view or was occluded by the retreating arm, so few visible tipped frames per scene; the frozen reserve (3 scenes per partition) was exhausted",
        "revised_method": {
            "kind": "tipped_set (scale001_p2a1_scenarios.py): controlled scene initialization + short physics settling; DIAGNOSTIC CHALLENGE DATA, never described as natural or pi0.5 rollouts",
            "scene": "one hanging_mug seed = task-generated mug instance (models 0-9: appearance and geometry), rack pose, table; independent scene = seed",
            "placements_per_scene": list(TYPES), "placement_rng": "sha256('scale001-p2a1|placement|<seed>'|i), uniform",
            "varied": {"position": {"open": {"x": OPEN_X, "y": OPEN_Y}, "near_rack": {"dist_m": [0.10, 0.16], "bearing_rad": [-math.pi, math.pi]}},
                       "tipping_direction_rad": [0, 2 * math.pi], "roll_about_mug_axis_rad": [0, 2 * math.pi], "tilt_deg": [80, 100],
                       "arm_proximity_and_occlusion": {"arm": "left if x < 0 else right", "offset_above_mug_m": ARM_OFFSETS},
                       "mug_instance_and_appearance": "dark (models 0, 1) and non-dark slots alternate in every partition",
                       "viewing_direction": "the head camera is FIXED by the detector contract; viewing direction relative to the mug varies only through mug position / orientation (declared limitation)",
                       "distractors": "rack (near_rack placements) and robot arm / black gripper (arm placements); no new objects are inserted (declared limitation)"},
            **SCENE, "physics": "pose written drop_m above the table top (0.74), velocities zeroed, settle_steps physics steps; gravity and contacts decide the resting pose (may roll, may right itself, may rest against the rack); the label records the actual outcome",
            "keyframes": "reset (task's own initial scene) + one per settled placement + one per arm hold; motion not recorded",
            "privileged_use": "pose writes and the arm target use simulator state for CONSTRUCTION only; provider inputs are the unchanged P2 head-camera rgb / depth / K / E stream; labels are evaluation-only; no manipulation-success claim",
        },
        "pilot": {"seeds": pilot, "collection": "out/p2/a1_pilot (excluded from every partition; feasibility only: 8 of 10 settled placements tipped and visible)"},
        "allocation": {part: [e["seed"] for e in eps] for part, eps in plans.items()},
        "collections": COLLECTIONS,
        "maximum_attempts": "every scene is run exactly once (no retries; an error is recorded and the scene stays as recorded). The reserve plan of a partition is run at most once and ONLY if, after its main A1 run and on labels alone, the partition's visible tipped items < 30 or tipped scenes < 5 (collection targets, not thresholds). No further scenes are added after the reserve, whatever any detector does",
        "seed_source": "unused probed seeds of 9800-9999 in the frozen P2 rank order (scale001_p2_declare.rank), excluding every P2 plan seed, the P2 pilot and the A1 pilot",
        "disjointness": "whole scenes (seed = mug instance + rack pose + placements) belong to exactly one partition; placement parameters are a function of the seed; acquisition / dev / confirmation share no seed",
        "how_data_enter_the_gate": "A1 collections are named <partition prefix>_challenge_tipped(_reserve) under out/p2 and are therefore pooled into their partition by the unchanged scorer (scale001_p2_scorer.roots prefix match) as distribution 'challenge'; all frozen criteria (visible recall, dark, tipped, confident-wrong, IoU, latency, errors) are computed over the pooled partition; natural vs challenge reported separately; no earlier observation is removed",
        "agent_access": "acq_challenge_tipped enters the acquisition pool (agent-visible inputs and acquisition feedback only); dev / confirmation A1 collections are never bound to the agent",
        "resources": {"gpu": "same P2 ledger and 2 GPU-h aggregate cap (scale001_p2_collect.GPU_CAP_S)", "disk": "amended ceiling 45 GB (footprint as frozen) + physical free space >= headroom + 20 GB", "api_usd": 0},
        "recording": RECORDING,
    }
    (D / "amendment_a1.json").write_text(json.dumps(A, indent=1) + "\n")
    files = ["docs/scale001/p2a1/amendment_a1.json"] + [f"docs/scale001/p2a1/plans/{p}.json" for p in plans] + list(FROZEN_FILES)
    (D / "freeze_a1.sha256").write_text("".join(f"{hashlib.sha256((R / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
    print(json.dumps(A["allocation"]))


if __name__ == "__main__":
    cmd = sys.argv[1:] or [""]
    if cmd == ["pilot"]:
        write_pilot()
    elif cmd == ["freeze"]:
        freeze(*assign())
    else:
        sys.exit(__doc__)
