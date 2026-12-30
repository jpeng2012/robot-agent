"""open_microwave E0 launch folders (turn 99): the S3 fixtures (tests/m10_ts3_fixtures.py, record shapes of real launches) with
the privileged file named for this task, a microwave header built from docs/.../e0/microwave_variants.json and a door-angle
trajectory per episode. CPU only; nothing here comes from a simulator run of this task (none exists)."""
import json
import math
from pathlib import Path

import m10_ts3_fixtures as F

ROOT = Path(__file__).resolve().parents[1]
VAR = json.loads((ROOT / "docs/scale001/m10/external_skills/e0/microwave_variants.json").read_text())["variants"]
NAME, UPPER = "044_microwave", math.pi / 2
THR = 0.6 * UPPER
INF = float("inf")


def header(variant, seed=None, order=None, name=NAME):
    """The privileged header of one variant: active (non-fixed) joints in URDF order, or in `order`; continuous joints unbounded."""
    js = [j for j in VAR[variant]["joints"] if j["type"] != "fixed"]
    js = [next(j for j in js if j["name"] == n) for n in order] if order else js
    return {"kind": "header", "task": "open_microwave", "seed": seed,
            "articulations": [{"name": name, "dof": len(js), "joints": [j["name"] for j in js], "limits": [j["limit_rad"] or [-INF, INF] for j in js],
                               "links": ["base"] + [j["child"] for j in VAR[variant]["joints"]]}],
            "cameras": {c: {"intrinsic": [1.0] * 9, "width": 320, "height": 240} for c in ("left_camera", "right_camera", "head_camera")},
            "robot_active_joints": F.HDR["robot_active_joints"]}


def row(k, succ, angle, hdr, contacts=(), name=NAME):
    a = hdr["articulations"][0]
    q = [0.3 * (i + 1) for i in range(a["dof"])]                    # the knobs hold other values: a positional read would be wrong
    q[a["joints"].index("joint_0")] = angle
    return {"step": k, "articulations": {name: {"qpos": q, "root": [0.0, 0.2, 0.8, 0.707, 0, 0, 0.707]}}, "robot_qpos_measured": {"left": [0.0] * 38},
            "contacts": [list(c) for c in contacts], "is_success": succ}


def angles(end, n, kind="no_contact"):
    """Door angle per server row 0..n: a success opens past the threshold first and only at row n; failures by diagnostic kind."""
    if end == "success":
        return [min(THR - 0.01, THR * k / n) for k in range(n)] + [THR + 0.01]
    peak = {"no_contact": 0.0, "contact_without_door_movement": 0.004, "partial_opening": 0.5}[kind]
    return [peak * min(1.0, k / 50) for k in range(n + 1)]


def launch(run, plan, instructions, ends, *, variants=None, kinds=None, n_success=40, **kw):
    """F.launch for open_microwave. ends as F.launch; variants / kinds: {episode index: ...} (default variant by seed parity,
    failures cycle through the three diagnostic kinds). Returns the run folder."""
    run = Path(run)
    cyc = ("no_contact", "contact_without_door_movement", "partial_opening")
    hdrs, per = {}, {}
    for i, (p, e) in enumerate(zip(plan, ends)):
        if e is None:
            continue
        v = (variants or {}).get(i, "7167" if p["env_seed"] % 2 else "7310")
        h = hdrs[i] = header(v, p["env_seed"])
        n = {"success": n_success, "failure": 1200, "interrupted": 23}[e]
        kind = (kinds or {}).get(i, cyc[i % 3])
        an = angles(e, n + 1, kind) if e == "interrupted" else angles(e, n, kind)
        touch = (("fl_link7", "link_0"),) if kind != "no_contact" or e == "success" else (("fl_link7", "table"),)
        per[i] = {"n": n, "row": (lambda k, succ, an=an, h=h, touch=touch: row(k, succ, an[min(k, len(an) - 1)], h, touch if k > 30 else ())),
                  "client_rows": lambda rows: [{**r, "state": [0.0] * 14, **({"action": [0.0] * 14} if r["step"] else {})} for r in rows]}
    F.launch(run, plan, instructions, ends, per=per, **kw)
    for i, (p, e) in enumerate(zip(plan, ends)):
        if e is None:
            continue
        old = run / f"privileged/priv_turn_switch_seed{p['env_seed']}_ep{i:02d}.jsonl"
        lines = old.read_text().splitlines()
        (run / f"privileged/priv_open_microwave_seed{p['env_seed']}_ep{i:02d}.jsonl").write_text("\n".join([json.dumps(hdrs[i])] + lines[1:]) + "\n")
        old.unlink()
        fr = run / "record" / f"ep{i:02d}_seed{p['env_seed']}" / "frames"
        fr.mkdir(exist_ok=True)
        (fr / "head_000000.jpg").write_bytes(b"x")
    return run
