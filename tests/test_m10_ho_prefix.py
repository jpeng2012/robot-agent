"""M10 block handover, turn 61: prefix rebuild, its fidelity rule, Stage 1R and continuation scoring (no simulator, no model)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402
import m10_ho_fidelity as F  # noqa: E402

EXT = ROOT.parent / "external/scale001"
PY, DATA_R = EXT / "policy-venv/bin/python", EXT / "out/m10ho_r"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
needs_items = pytest.mark.skipif(not (DATA_R / "trusted/items.json").exists(), reason="prefix items not built")


def policy(code, *args, timeout=600):
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT),
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ the fidelity rule
WANT = {"box": [0.0, 0.1, 0.92, 1, 0, 0, 0], "touching": ["right"], "fingers": {"fl_joint7": 0.045, "fl_joint8": 0.045, "fr_joint7": 0.031, "fr_joint8": 0.028}}


def test_fidelity_rule():
    good = {"box": [0.005, 0.1, 0.92, 1, 0, 0, 0], "touching": ["right"], "fingers": {**WANT["fingers"], "fr_joint7": 0.0325}}
    assert F.at_trigger(good, WANT)[0]
    assert not F.at_trigger({**good, "box": [0.012, 0.1, 0.92, 1, 0, 0, 0]}, WANT)[0]                     # 1.2 cm away
    assert not F.at_trigger({**good, "box": [0.0, 0.1, 0.92, 0.7071, 0.7071, 0, 0]}, WANT)[0]              # lying, recorded upright
    assert not F.at_trigger({**good, "touching": []}, WANT)[0]                                             # the grasp was not rebuilt
    assert not F.at_trigger({**good, "fingers": {**WANT["fingers"], "fr_joint8": 0.0305}}, WANT)[0]        # 2.5 mm finger error
    assert not F.at_trigger({**good, "fingers": {"fl_joint7": 0.045}}, WANT)[0]                            # fingers missing
    assert F.follows([0, 0.1, 0.77, 0.7071, 0.7071, 0, 0], [0.02, 0.1, 0.77, 0.7071, 0.7071, 0, 0], 100)[0]
    assert not F.follows([0, 0.1, 0.77, 0.7071, 0.7071, 0, 0], [0.04, 0.1, 0.77, 0.7071, 0.7071, 0, 0], 100)[0]
    assert F.follows([5, 5, 5, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], 9)[0]                                   # too few steps: the trigger decides
    assert F.mid_handover(WANT) and not F.mid_handover({**WANT, "box": [0, 0, 0.848, 1, 0, 0, 0]}) and not F.mid_handover({**WANT, "touching": []})


@needs_items
def test_prefix_items_are_the_recordings_and_stay_trusted():
    its = json.loads((DATA_R / "trusted/items.json").read_text())["items"]
    assert len(its) == 17
    for i in its:
        assert i["prefix"] == i["trace"]["action"] and len(i["prefix"]) == i["trigger"]["trigger_step"]
        assert i["expect"]["box"] == i["objects"]["box"] and set(i["expect"]["fingers"]) == {"fl_joint7", "fl_joint8", "fr_joint7", "fr_joint8"}
    mid = sorted(i["opaque"] for i in its if F.mid_handover(i["expect"]))
    assert mid == ["case_04", "case_06", "case_13", "case_16"] and all(i["item_kind"] == "completed" for i in its if i["opaque"] in mid)
    assert not (DATA_R / "agent").exists()                                                                 # nothing of it is agent-visible
    agent = EXT / "out/m10ho/agent"
    if agent.exists():
        texts = " ".join(p.read_text(errors="ignore") for p in agent.rglob("*.json"))
        assert '"prefix"' not in texts and '"expect"' not in texts and "fingers_measured" not in texts


# ------------------------------------------------------------------ the scene tool's prefix mode, with a fake simulator
SCENE = r'''
import json, math, os, sys, types
import numpy as np
sys.path.insert(0, sys.argv[1]); out = sys.argv[2]
os.makedirs(f"{out}/rt", exist_ok=True); open(f"{out}/rt/rt_0.jsonl", "w").write(json.dumps({"robot_base_pose": {}}) + "\n")
class P:
    def __init__(self, p, q=(1, 0, 0, 0)): self.p, self.q = np.asarray(p, float), np.asarray(q, float)
class Ent:
    def __init__(self, name, sid=None): self.name, self.per_scene_id = name, sid
    def get_name(self): return self.name
class Joint:
    def __init__(self, n): self.n = n
    def get_name(self): return self.n
class World:
    """Fake RoboTwin: the right fingers close on the block after step 100; the block is lifted from step 200."""
    def __init__(self): self.sent, self.placed = [], 0
    def reset(self, seed): self.seed, self.k, self.sent = seed, 0, []
    def step(self, a): self.sent.append([float(x) for x in a]); self.k += 1; return {}
    @property
    def _env(self): return Env(self)
class Env:
    def __init__(self, w):
        self.w = w
        z = lambda: 0.92 if w.k >= 200 else 0.77  # noqa: E731
        held = lambda: w.k >= 100  # noqa: E731
        self.box = types.SimpleNamespace(actor=Ent("box", 7), get_pose=lambda: P([0.0, 0.1, z()]), get_functional_point=lambda i, k: P([0, 0, z()]))
        self.target_box = types.SimpleNamespace(get_pose=lambda: P([0.25, 0.19, 0.741]), get_functional_point=lambda i, k: P([0.25, 0.19, 0.746]))
        c = types.SimpleNamespace(bodies=[types.SimpleNamespace(entity=Ent("box", 7)), types.SimpleNamespace(entity=Ent("fr_link7"))])
        self.scene = types.SimpleNamespace(get_contacts=lambda: [c] if held() else [])
        arm = types.SimpleNamespace(get_active_joints=lambda: [Joint(n) for n in ("fl_joint7", "fl_joint8", "fr_joint7", "fr_joint8")],
                                    get_qpos=lambda: np.array([0.045, 0.045, 0.031 if held() else 0.045, 0.028 if held() else 0.045]))
        self.robot = types.SimpleNamespace(left_entity=arm, right_entity=arm, get_left_arm_real_jointState=lambda: [0.0] * 7, get_right_arm_real_jointState=lambda: [0.0] * 7)
    def check_success(self): return False
    def is_left_gripper_open(self): return True
    def is_right_gripper_open(self): return self.w.k < 100
def no_teleport(*a): raise AssertionError("prefix mode must not place anything")
class Base:
    def _rt_last(self): return None
    def _obs(self, obs, tag): return f"{tag}.npz"
    def _step(self, a):
        self.w.step(np.asarray(a, dtype=np.float32).reshape(14)); self.cmd = np.asarray(a, float).reshape(14)
S = types.ModuleType("scale001_m4r1_scenes")
S.__dict__.update(np=np, sapien=None, Scene=Base, _pose7=lambda p: [float(x) for x in list(p.p) + list(p.q)], _set_block=no_teleport, SETTLE=15, VALID_MOVE_M=0.003, ARM_STEP=0.1)
sys.modules["scale001_m4r1_scenes"] = S
import m10_ho_scenes as H
sc = H.Scene.__new__(H.Scene); sc.out, sc.w, sc.k, sc.rt, sc.hdr = out, World(), 0, None, None
prefix = [[k / 1000.0] + [0.0] * 13 for k in range(1, 251)]
want = {"box": [0.0, 0.1, 0.92, 1, 0, 0, 0], "touching": ["right"], "fingers": {"fl_joint7": 0.045, "fl_joint8": 0.045, "fr_joint7": 0.031, "fr_joint8": 0.028}}
item = {"id": "x", "seed": 3119, "joint_cmd": [0.0] * 14, "objects": {"box": want["box"], "target_box": [0.25, 0.19, 0.741, 1, 0, 0, 0]}, "prefix": prefix, "expect": want}
r = sc.construct(item)
sent = sc.w.sent
r2 = sc.construct({**item, "prefix": prefix[:150]})
print(json.dumps({"r": {k: r[k] for k in ("valid", "fidelity", "prefix_steps", "state")}, "seed": sc.w.seed, "sent_equal": sent == [[float(np.float32(x)) for x in a] for a in prefix],
                  "short": {k: r2[k] for k in ("valid", "fidelity")}}))
'''


@needs_policy
def test_scene_tool_prefix_mode_relives_the_recording(tmp_path):
    out = policy(SCENE, tmp_path)
    r = out["r"]
    assert out["seed"] == 3119 and out["sent_equal"] and r["prefix_steps"] == 250 and r["valid"]           # every recorded action, in order, nothing placed
    assert r["fidelity"]["touching"] == ["right"] and r["fidelity"]["block_m"] == 0.0 and r["state"][0] == 0.25
    s = out["short"]                                                                                     # stopped before the lift: block not where recorded
    assert not s["valid"] and s["fidelity"]["block_m"] > 0.1


# ------------------------------------------------------------------ the scorer adapter sends the prefix only to construct
SAFE = r'''
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_score as HS
import scale001_m4r1_scorer as S
HS.install()
hdr, line0 = [json.loads(l) for l in open(sys.argv[2])][:2]
work, its = Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())["items"][:2]
class Port:
    def __init__(self): self.dir = work; self.dir.mkdir(parents=True, exist_ok=True); self.k = 0; self.ops = []
    def host_path(self, p): return Path(p)
    def _obs(self):
        self.k += 1; p = self.dir / f"o{self.k}.npz"; np.savez(p, **{c: np.zeros((240, 320, 3), np.uint8) for c in S.RT.CAMS}); return str(p)
    def __call__(self, op, **kw):
        self.ops.append({"op": op, "keys": sorted(kw.get("item", {})), "n": len(kw.get("actions", []))})
        if op == "construct":
            self.item, self.state = kw["item"], list(kw["item"]["joint_cmd"])
            return {"ok": True, "header": hdr, "rt": line0, "state": self.state, "obs": self._obs(), "settle_moved_m": 0.0, "pad_offset_m": 0.0, "valid": True, "fidelity": {"block_m": 0.0}}
        if op == "step":
            self.state = list(kw["actions"][-1]); return {"ok": True, "rt": line0, "state": self.state, "obs": self._obs(), "n": len(kw["actions"])}
        b = self.item["objects"]["box"]
        return {"ok": True, "objects": {"box": b, "target_box": self.item["objects"]["target_box"]}, "box_ends": [b[:3], b[:3]], "pad_points": [b[:3], b[:3]],
                "check_success": False, "tilt_deg": 90.0, "touching": [], "grippers_open": [True, True]}
    def close(self): return 0.0
src = work / "mover.py"
src.write_text("import numpy as np\nclass RecoveryCapability:\n    def reset(self, instruction, history):\n        self.n = 0\n    def step(self, observation, remaining_budget):\n"
               "        self.n += 1\n        a = np.repeat(np.asarray(observation['joint_cmd'])[None], 5, 0)\n"
               "        return {'actions': a, 'status': 'continue', 'evidence': 'm'} if self.n == 1 else {'actions': None, 'status': 'abstain', 'evidence': 'd'}\n")
port = Port()
r = S.score(str(src), its, "safe", port=port)
print(json.dumps({"ops": port.ops, "steps_used": [x.get("steps_used") for x in r["per_item"]], "fid": [x.get("fidelity") for x in r["per_item"]], "hold": HS.HOLD,
                  "agent": r["outcomes"]}))
'''


@needs_policy
@needs_items
def test_prefix_reaches_only_construct_and_candidates_keep_their_limits(tmp_path):
    rt = next(iter(sorted((EXT / "out/m4r1").glob("*/rt/rt_*.jsonl"))), None)
    if rt is None:
        pytest.skip("no recorded sidecar file")
    out = policy(SAFE, rt, tmp_path, DATA_R / "trusted/items.json")
    cons = [o for o in out["ops"] if o["op"] == "construct"]
    assert all("prefix" in o["keys"] and "expect" in o["keys"] for o in cons) and len(cons) == 2
    assert sorted({o["n"] for o in out["ops"] if o["op"] == "step"}) == [5, out["hold"]]                  # only the program's chunk and the hold
    assert out["steps_used"] == [5, 5] and out["fid"] == [{"block_m": 0.0}] * 2
    text = json.dumps(out["agent"])
    assert "block_m" not in text and "fidelity" not in text and "prefix" not in text


# ------------------------------------------------------------------ Stage 1R: launch logic and frozen rules, with a fake port
STAGE1R = r'''
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_stage1r as R
src, tmp = Path(sys.argv[2]), Path(sys.argv[3])
R.DATA, R.WORK = tmp / "data", tmp / "data/stage1r"
shutil.copytree(src / "trusted", R.DATA / "trusted")
its = R.items()
bad_contact = next(i for i in its if i["opaque"] == "case_04")["id"]       # mid-handover: grasp not rebuilt
drift = next(i for i in its if i["opaque"] == "case_01")["id"]             # valid at T, then 5 cm off the recording
class Port:
    def __init__(self, label):
        self.dir = tmp / "scorer" / label; self.dir.mkdir(parents=True); self.sent = []
    def __call__(self, op, **kw):
        if op == "construct":
            self.it = next(i for i in its if i["id"] == kw["item"]["id"]); self.n = 0
            assert kw["item"]["prefix"] == self.it["prefix"]
            ok = self.it["id"] != bad_contact
            return {"ok": True, "valid": ok, "fidelity": {"touching": self.it["expect"]["touching"] if ok else []}, "prefix_steps": len(kw["item"]["prefix"]),
                    "pad_offset_m": 0.0, "state": self.it["joint_cmd"]}
        if op == "step":
            self.sent.append(len(kw["actions"])); self.n += len(kw["actions"]) if len(kw["actions"]) != 30 else 0
            return {"ok": True, "state": kw["actions"][-1]}
        b = list(self.it["replay"]["box_path"][self.n - 1]) if self.n else list(self.it["objects"]["box"])
        if self.it["id"] == drift: b[0] += 0.05
        return {"ok": True, "objects": {"box": b}, "check_success": False, "tilt_deg": 0.0, "touching": [], "grippers_open": [True, True], "fingers": {}}
    def close(self): return 1.0
p = Port(R.LABEL)
r = R.replay(p, its)
out = R.finish(tmp / "scorer")
print(json.dumps({"replay": r, "out": out, "sent": sum(p.sent), "want": sum(len(i["replay"]["actions"]) + 30 for i in its)}))
'''


@needs_policy
@needs_items
def test_stage1r_rules_on_a_copy(tmp_path):
    out = policy(STAGE1R, DATA_R, tmp_path)
    s, k = out["out"]["situations"], out["out"]["kept"]
    assert out["replay"] == {"error": None, "rows": 17} and out["sent"] == out["want"]                       # every situation replayed, valid or not
    assert not s["case_04"]["faithful"] and "not valid at the trigger" in s["case_04"]["why"]
    assert not s["case_01"]["faithful"] and "5.0 cm" in s["case_01"]["why"]
    assert sum(v["faithful"] for v in s.values()) == 15 and k == {"fallen": 11, "fallen_scenes": 6, "completed": 4, "mid_handover": 3}
    assert out["out"]["go_on"] is True and s["case_04"]["mid_handover"] and s["case_01"]["stage1_kept"] is True


STOP = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_stage1r as R
tmp = Path(sys.argv[2]); R.WORK = tmp
base = {"kind": "x", "seed": 1, "opaque": "c", "trigger": {"trigger_step": 5}, "replay": {"box_path": [None] * 5}}
its = [{**base, "id": f"f{k}", "opaque": f"f{k}", "item_kind": "fallen", "seed": k % 3, "expect": {"box": [0, 0, 0.77], "touching": []}} for k in range(6)]
its += [{**base, "id": f"c{k}", "opaque": f"c{k}", "item_kind": "completed", "expect": {"box": [0, 0, 0.92 if k == 0 else 0.846], "touching": ["right"]}} for k in range(3)]
R.items = lambda: its
sc = tmp / "scorer" / R.LABEL; sc.mkdir(parents=True)
(sc / "score.json").write_text(json.dumps({"per_item": [{"id": i["id"], "construct_valid": True, "steps_used": 0, "before_hold": {"box": [0, 0, 0]}} for i in its]}))
print(json.dumps(R.finish(tmp / "scorer")))
'''


@needs_policy
def test_stage1r_stop_rule_needs_held_successes(tmp_path):
    out = policy(STOP, tmp_path)
    assert out["kept"] == {"fallen": 6, "fallen_scenes": 3, "completed": 3, "mid_handover": 1} and out["go_on"] is False


# ------------------------------------------------------------------ continuation scoring
PLANS = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_cont as C
its = [{"opaque": f"case_0{k}", "seed": 3110 + k, "prefix": [[float(k)] * 14] * (200 + k)} for k in range(3)]
d = C.prefix_files(its, Path(sys.argv[2]))
a, f = C.plans(its, "A", d), C.plans(its, "F", d, program="/p/prog.py")
try:
    C.plans(its, "F", d); raised = False
except ValueError:
    raised = True
read = [[r["action"] for r in map(json.loads, open(x["replay"]["steps"])) if "action" in r] for x in a]   # exactly as the frozen recorder reads it
print(json.dumps({"its": its, "a": a, "f": f, "raised": raised, "read": read, "cfg": C.CFG, "budget": C.BUDGET, "bound": C.steps_bound(its),
                  "instr": json.loads(C.INSTR.read_text())["pairs"], "rule": C.CR.RULE}))
'''


@needs_policy
def test_continuation_plans_are_comparable(tmp_path):
    o = policy(PLANS, tmp_path)
    for x, y, i, acts in zip(o["a"], o["f"], o["its"], o["read"]):
        assert {k: v for k, v in x.items() if k != "arm"} == {k: v for k, v in y.items() if k not in ("arm", "capability")}
        assert x["arm"] == "A" and y["arm"] == "F" and y["capability"] == "/p/prog.py" and "capability" not in x
        assert x["replay"]["until"] == len(i["prefix"]) and x["budget_after_trigger"] == o["budget"] and x["calling"] == o["rule"] == CR.RULE
        assert acts == i["prefix"]
    c = o["cfg"]
    assert o["raised"] and c["release_index_n"] == 1 and c["settle_window"] == 50 and c["max_interventions"] == CR.TOTAL_MAX and c["episode_steps"] == 1200
    assert o["bound"] == 2 * sum(min(len(i["prefix"]) + o["budget"], 1200) for i in o["its"])
    assert all(k == f"handover_block|{v['seed']}" and v["instruction"] for k, v in o["instr"].items())


def _episode(run, ep, seed, situation, arm, T, success_at, source, calls, steps, hb_state=None):
    d = run / "record" / f"ep{ep:02d}_seed{seed}"
    (d / "frames").mkdir(parents=True)
    rows = [{"step": k, "action": [0.0] * 14, "state": [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0], "is_success": k == success_at,
             "source": "replay" if k <= T else source if k == success_at else "policy"} for k in range(1, steps + 1)]
    (d / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    inv = [{"kind": k, "steps": n, "start_step": e - n, "end_step": e, "end": "abstain"} for k, n, e in calls]
    for _, n, e in calls:
        if n:
            (d / "frames" / f"s{e:04d}_handback_head_camera.jpg").write_bytes(b"")
    (d / "frames" / f"s{steps:04d}_last_head_camera.jpg").write_bytes(b"")
    with open(run / "record/episodes.jsonl", "a") as f:
        f.write(json.dumps({"episode": ep, "seed": seed, "steps": steps, "success_signal_seen": success_at is not None, "closed_by": "terminated" if success_at else "budget_end",
                            "plan": {"arm": arm, "situation": situation, "replay": {"until": T}}, "capability": {"invocations": inv, "steps_under_capability": sum(n for _, n, _ in calls)}}) + "\n")
    p = run / "privileged"
    p.mkdir(exist_ok=True)
    hdr = {"finger_links": {"left": ["fl_link7", "fl_link8"], "right": ["fr_link7", "fr_link8"]}}
    rec = lambda k, z, q: {"step": k, "objects": {"box": [0.0, 0.1, z, *q]}, "contacts": [], "is_success": False,  # noqa: E731
                           "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": 0.045}], "right": [{"joint": "fr_joint7", "qpos": 0.0}]}}
    lying, up = (0.7071, 0.7071, 0, 0), (1, 0, 0, 0)
    hbs = [e for _, n, e in calls if n]
    rows = [hdr, rec(T, 0.77, lying)] + [rec(e, 0.87, up) for e in hbs] + ([] if steps in hbs else [rec(steps, 0.77, lying)])
    (p / f"priv_handover_block_seed{seed}_ep{ep:02d}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with open(run / "record/calling.jsonl", "a") as f:
        for k, n, e in calls:
            f.write(json.dumps({"episode": ep, "kind": "call_end", "executed_steps": n, "state": hb_state, "policy_queue_kept": k == CR.OBSERVATION}) + "\n")


RECORDS = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_cont as C
A, Fr, its = Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4])
a, f = C.outcomes(A, its), C.outcomes(Fr, its)
for v in list(a.values()) + list(f.values()):
    v.pop("executed")
print(json.dumps({"a": a, "f": f, "s": C.summary(C.outcomes(A, its), C.outcomes(Fr, its)), "r": C.agent_record(f["case_01"], a["case_01"]), "keys": C.AGENT_KEYS}))
'''


@needs_policy
def test_continuation_records_categories_and_agent_view(tmp_path):
    exp = {"box": [0.0, 0.1, 0.77, 0.7071, 0.7071, 0, 0], "touching": [], "fingers": {"fl_joint7": 0.045, "fr_joint7": 0.0}}
    its = [{"opaque": o, "seed": s, "item_kind": k, "expect": exp} for o, s, k in (("case_01", 3116, "fallen"), ("case_02", 3117, "fallen"), ("case_07", 3118, "completed"))]
    A, Fr = tmp_path / "A", tmp_path / "F"
    (A / "record").mkdir(parents=True)
    (Fr / "record").mkdir(parents=True)
    _episode(A, 1, 3116, "case_01", "A", 300, None, None, [], 900)                                  # pi0.5 alone: not completed
    _episode(A, 2, 3117, "case_02", "A", 300, None, None, [], 900)
    _episode(A, 3, 3118, "case_07", "A", 263, 290, "policy", [], 290)                               # completed
    _episode(Fr, 1, 3116, "case_01", "F", 300, 700, "policy", [(CR.PHYSICAL, 120, 420)], 700, [0.0] * 14)   # program, hand-back, pi0.5 completes
    _episode(Fr, 2, 3117, "case_02", "F", 300, 380, "capability", [(CR.PHYSICAL, 80, 380)], 380)            # the program completes the task itself
    _episode(Fr, 3, 3118, "case_07", "F", 263, None, None, [(CR.PHYSICAL, 30, 293)], 863)                   # interference
    o = policy(RECORDS, A, Fr, json.dumps(its))
    a, f, s, r = o["a"], o["f"], o["s"], o["r"]
    assert [f[k]["outcome"] for k in ("case_01", "case_02", "case_07")] == ["completed_after_handback", "completed_by_program", "not_completed_within_budget"]
    assert a["case_07"]["outcome"] == "completed_by_policy" and a["case_01"]["prefix_fidelity"]["ok"] is True
    assert f["case_01"]["steps_under_program"] == 120 and f["case_01"]["policy_steps_after_handback"] == 280 and f["case_01"]["immediate"]["lying"] is False
    assert (s["gained"], s["lost"], s["interference"], s["completed_by_program"], s["completed_after_handback"], s["immediate_not_lying"]) == (2, 1, 1, 1, 1, 2)
    assert tuple(r) == tuple(o["keys"]) and r["paired"] == "gained" and r["baseline"] == "not_completed" and r["frames"] == ["s0420_handback_head_camera.jpg", "s0700_last_head_camera.jpg"]
    text = json.dumps(r).lower()
    for word in ("box", "tilt", "lying", "upright", "touching", "contact", "fidelity", "immediate", "privileged", "0.77", "0.87"):
        assert word not in text, word


# ------------------------------------------------------------------ the recorder, driven on CPU: prefix, budget, calling rule
@pytest.fixture(scope="module")
def prefix_runs(tmp_path_factory):
    if not PY.exists():
        pytest.skip("policy environment not present")
    out = {}
    for sc in ("prefix_none", "prefix_decline", "prefix_move", "prefix_success", "prefix_overrun", "prefix_error"):
        d = tmp_path_factory.mktemp(sc)
        p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_ho_calling_drive.py"), str(d), sc], capture_output=True, text=True, timeout=600,
                           env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
        assert p.returncode == 0, p.stderr[-3000:]
        out[sc] = json.loads(p.stdout.strip().splitlines()[-1])
    return out


def test_prefix_reaches_the_trigger_and_budget_is_equal(prefix_runs):
    n, d, m = prefix_runs["prefix_none"], prefix_runs["prefix_decline"], prefix_runs["prefix_move"]
    for r in (n, d, m):
        assert r["closed_by"] == "budget_end" and r["steps"] == 125 + 200                     # T + budget, program steps included
        assert r["sources"][:125] == ["replay"] * 125 and "replay" not in r["sources"][125:]
        assert (r["candidates"][0]["trigger_step"], r["candidates"][0]["not_acted_because"]) == (35, "replay prefix")
    assert n["calls"] == [] and n["candidates"][1]["not_acted_because"] == "arm without a program"
    assert d["calls"][0]["step"] == m["calls"][0]["step"] == 125                               # the recorded opening triggers the call at T
    assert m["sources"].count("capability") == 60


def test_decline_keeps_pi05_and_a_move_replans(prefix_runs):
    n, d, m = prefix_runs["prefix_none"], prefix_runs["prefix_decline"], prefix_runs["prefix_move"]
    assert {i["kind"] for i in d["invocations"]} == {CR.OBSERVATION} and d["predicted_at"] == n["predicted_at"]
    assert [x["planned_for"] for x in d["trace"]] == [x["planned_for"] for x in n["trace"]]
    assert not [f for f in d["frames"] if "handback" in f]
    assert [i["kind"] for i in m["invocations"]] == [CR.PHYSICAL] * 2 and {155, 216} <= set(m["predicted_at"])
    assert [f for f in m["frames"] if "handback" in f] == ["s0155_handback_head_camera.jpg", "s0216_handback_head_camera.jpg"]
    ends = [e for e in m["calling_log"] if e["kind"] == "call_end"]
    assert all(len(e["state"]) == 14 for e in ends)


def _calls(r):
    """The agent-facing calls of one driven episode, as m10_ho_cont.outcomes and agent_record build them."""
    inv = r["invocations"]
    return {**{k: sum(i.get("kind") == k for i in inv) for k in (CR.OBSERVATION, *CR.ATTEMPTS)}, "endings": {e: sum(CR.ending(i) == e for i in inv) for e in CR.ENDINGS}}


def test_a_call_cut_by_the_episode_end_is_not_reported_as_an_error(prefix_runs):
    """Turn 67 (audit F2): success during the program's chunk, the budget reached during it, and an actual error."""
    s, o, e, m = (prefix_runs[k] for k in ("prefix_success", "prefix_overrun", "prefix_error", "prefix_move"))
    assert s["closed_by"] == "terminated" and s["steps"] == 145 and s["invocations"][0]["episode_end_reason"] == "task_completed"
    assert s["invocations"][0]["kind"] == CR.PARTIAL and CR.ending(s["invocations"][0]) == "task_completed"          # the kind (calling rule) is unchanged
    assert o["closed_by"] == "budget_end" and o["steps"] == 125 + 200 and CR.ending(o["invocations"][0]) == "episode_budget"   # the strict total cap holds
    assert CR.ending(e["invocations"][0]) == "error" and e["invocations"][0]["end"] == "rejected_action"
    assert [CR.ending(i) for i in m["invocations"]] == ["returned", "returned"]
    assert CR.moved_text(_calls(s)) == "1 moved the robot (1 ended when the task was completed)"
    assert CR.moved_text(_calls(o)) == "1 moved the robot (1 ended at the step budget)"
    assert CR.moved_text(_calls(e)).startswith("1 moved the robot (1 ended by an error)")
    assert CR.moved_text(_calls(m)) == "2 moved the robot (2 returned)"
    assert CR.moved_text({CR.PHYSICAL: 1, CR.PARTIAL: 1}) == "2 moved the robot (1 returned, 1 ended before returning)"   # records without endings


def test_the_program_is_told_the_steps_left_to_the_episode_budget(prefix_runs):
    """Turn 67 (audit F2): remaining_budget counts to T + budget (here 125 + 200), not to the episode limit."""
    m, o, e = prefix_runs["prefix_move"], prefix_runs["prefix_overrun"], prefix_runs["prefix_error"]
    assert o["remaining"][0] == m["remaining"][0] == e["remaining"][0] == 200
    assert m["remaining"][1] == 200 - 30                                     # the second query of the first call, after its 30 steps


# ------------------------------------------------------------------ Stage 1C: engineering checks, stop rule, nondeterminism
STAGE1C = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_stage1c as S
out, its = Path(sys.argv[2]), json.loads(sys.argv[3])
S.items = lambda: its
S.WORK = out / "work"
print(json.dumps(S.finish(out)))
'''


def _its():
    exp = {"box": [0.0, 0.1, 0.77, 0.7071, 0.7071, 0, 0], "touching": [], "fingers": {"fl_joint7": 0.045, "fr_joint7": 0.0}}
    return [{"opaque": o, "seed": s, "item_kind": k, "expect": exp, "prefix": [[0.0] * 14] * T} for o, s, k, T in
            (("case_02", 3116, "fallen", 300), ("case_04", 3119, "completed", 260), ("case_06", 3118, "completed", 236))]


def _stage1c_dirs(root, f_start=0):
    its = _its()
    for arm in ("A", "F"):
        d = root / f"ho_s1c_{arm}"
        (d / "record").mkdir(parents=True)
        for ep, i in enumerate(its, 1):
            T = len(i["prefix"])
            done = None if i["item_kind"] == "fallen" else T + 30
            calls = [] if arm == "A" else [(CR.OBSERVATION, 0, T + f_start)]
            _episode(d, ep, i["seed"], i["opaque"], arm, T, done, "policy" if done else None, calls, done or T + 600)
    return its


@needs_policy
def test_stage1c_rules(tmp_path):
    its = _stage1c_dirs(tmp_path / "ok")
    r = policy(STAGE1C, tmp_path / "ok", json.dumps(its))
    assert r["engineering_failures"] == [] and r["completed_by_pi05_alone"] == 2 and r["go_on"] is False          # 2 < 3: stop
    assert r["differing_outcomes"] == [] and r["nondeterminism_material"] is False
    its = _stage1c_dirs(tmp_path / "late", f_start=5)
    r = policy(STAGE1C, tmp_path / "late", json.dumps(its))
    assert any("first call not at T" in b for b in r["engineering_failures"])
