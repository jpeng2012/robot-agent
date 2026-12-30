"""M10 block handover, Stage 0: frozen agent text, selection rule, leak checks and the scorer adapter (no simulator, no model)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXT = ROOT.parent / "external/scale001"
PY, DATA = EXT / "policy-venv/bin/python", EXT / "out/m10ho"
TEXT = ROOT / "docs/scale001/m10/handover/agent_instructions.txt"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
needs_data = pytest.mark.skipif(not (DATA / "trusted/items.json").exists(), reason="handover data not built")


def policy(code, *args, timeout=600):
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT),
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ the agent's text
def test_instructions_frozen_and_free_of_trusted_findings():
    import m10_ho
    import m10_ho_calling as CR
    text = m10_ho.prompt()
    assert text + "\n" == TEXT.read_text()
    low = text.lower()
    for word in ("lying", "fallen", "falls", "upright", "tilt", "reach", "reachable", "left end", "right end", "tipped", "stand it", "push", "view_moves", "plan_tilt", "down_reach", "stored program"):
        assert not re.search(rf"\b{word}\b", low), word
    assert "task handover_block" in text and "stack_blocks_three" in text.split("THE LIBRARY.")[1]          # stacking is named only as the library entry's origin
    assert "stack_blocks_three" not in text.split("THE LIBRARY.")[0]
    assert f"at most {CR.TOTAL_MAX} calls per episode, of which at most {CR.PHYSICAL_MAX} may move the robot" in re.sub(r"\s+", " ", text)
    assert "end of the block that was at the bottom at the start" in re.sub(r"\s+", " ", text)
    assert 'library("cap_90284a70d9c9")' in text and "1efe54" not in text
    for part in m10_ho.PARTS:
        assert part in text.split("HOW TO WORK.")[1]


def test_diagnosis_words_and_comparison():
    import m10_ho
    assert m10_ho.diagnosis("I think seeing fails; moving is possible too") == ("seeing", "moving")
    assert m10_ho.diagnosis("cause not known yet") == ("not known",) and m10_ho.diagnosis("") == ()
    notes = [{"version": 1, "note": "seeing"}, {"version": 2, "note": "moving"}]
    rows = [{"success": False, "end": "rejected_action", "decisions": [{"evidence": "x"}], "steps_used": 3, "outcome": "rejected_action"}, {"success": True, "end": "abstain", "outcome": "passed"}]
    out = m10_ho.compare(notes, {1: {"per_item": rows, "criteria": {"item_success": {"value": 0.5}}}, 2: {"per_item": rows[1:], "criteria": {"item_success": {"value": 1.0}}}})
    assert out[0]["named_before_score"] == ["seeing"] and out[0]["locator_parts"] == ["moving"] and out[0]["locator"]["hypothesis"] == 1
    assert out[0]["next_score"] == {"value": 1.0} and out[1]["next_score"] is None


# ------------------------------------------------------------------ selection and leak checks
SELECT = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import m10_ho_data as D
def st(k, l, r): return {"step": k, "state": [0] * 6 + [l] + [0] * 6 + [r]}
steps = [st(0, 1, 1)] + [st(k, 0 if k >= 10 else 1, 1) for k in range(1, 400)]           # left closes at 10
for k in (100, 101): steps[k] = st(k, 1, 1)                                                # opens at 100, closes at 102: no trigger
for k in range(200, 400): steps[k] = st(k, 1, 1 if k < 230 else 0)                         # opens at 200, right closes at 230: superseded
steps += [st(k, 1, 1) for k in range(400, 500)]                                            # right opens at 400: trigger at 450
print(json.dumps(D.triggers(steps)))
'''


@needs_policy
def test_trigger_rule_matches_the_calling_rule():
    assert policy(SELECT) == [[400, 3, 450]]


LEAKS = r'''
import json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import m10_ho_data as D
src, dst = Path(sys.argv[2]), Path(sys.argv[3])
shutil.copytree(src / "agent", dst / "agent"); shutil.copytree(src / "trusted", dst / "trusted")
if (src / "stage1").exists():                                   # after Stage 1 the agent's files are those it kept
    shutil.copytree(src / "stage1", dst / "stage1")
clean = D.refusals(dst)
its = json.loads(((dst / "stage1/items_agent.json") if (dst / "stage1").exists() else (dst / "trusted/items.json")).read_text())["items"]
i = its[0]
d = dst / "agent" / i["opaque"]
r = json.loads((d / "record.json").read_text()); r["note"] = f"scene {i['seed']} where the block is lying"; (d / "record.json").write_text(json.dumps(r))
x, y = i["objects"]["box"][:2]
np.savez(d / "after.npz", pos=np.array([[x, y, 0.77]]))
(dst / "agent" / its[1]["opaque"] / "extra.json").write_text("{}")
print(json.dumps({"clean": clean, "planted": D.refusals(dst)}))
'''


@needs_policy
@needs_data
def test_leak_check_is_clean_and_finds_planted_leaks(tmp_path):
    out = policy(LEAKS, DATA, tmp_path)
    assert out["clean"] == []
    p = " | ".join(out["planted"])
    assert "record.json: changed" in p and "word 'lying'" in p and "holds an object position" in p and "extra.json: not in the partition" in p
    assert re.search(r"record\.json: .*31[01]\d", p)                                  # the scene number itself


@needs_data
def test_partition_is_disjoint_from_the_test_scenes():
    part = json.loads((DATA / "trusted/partition.json").read_text())
    its = json.loads((DATA / "trusted/items.json").read_text())["items"]
    assert part["agent"]["items"] == len(its) == part["agent"]["fallen"] + part["agent"]["completed"]
    assert not {i["seed"] for i in its} & set(range(13000, 13040)) and part["test_scenes"] == [13000, 13039]
    assert all(i["item_kind"] == "fallen" and not i["archive"]["completed"] and i["archive"]["left"] >= 300 for i in its if i["kind"] == "disrupted")
    assert all(i["item_kind"] == "completed" and i["archive"]["completed"] for i in its if i["kind"] == "intact")


# ------------------------------------------------------------------ the scorer adapter, through the real sandbox
SCORER = r'''
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_score as HS
import scale001_m4r1_scorer as S
HS.install()
hdr, line0 = [json.loads(l) for l in open(sys.argv[2])][:2]
work, items = Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())["items"]
items = [next(i for i in items if i["kind"] == "disrupted"), next(i for i in items if i["kind"] == "intact")]
class Port:
    """Fake scene: the block stays where the item has it unless a chunk closes the right gripper, which 'passes' the check."""
    def __init__(self):
        self.dir = work; self.dir.mkdir(parents=True, exist_ok=True); self.k = 0; self.sent = []
    def host_path(self, p): return Path(p)
    def _obs(self):
        self.k += 1
        p = self.dir / f"o{self.k}.npz"
        np.savez(p, **{c: np.zeros((240, 320, 3), np.uint8) for c in S.RT.CAMS})
        return str(p)
    def __call__(self, op, **kw):
        if op == "construct":
            self.item, self.state, self.closed = kw["item"], list(kw["item"]["joint_cmd"]), False
            return {"ok": True, "header": hdr, "rt": line0, "state": self.state, "obs": self._obs(), "settle_moved_m": 0.0, "pad_offset_m": 0.0, "valid": True}
        if op == "step":
            self.sent.append(len(kw["actions"])); self.state = list(kw["actions"][-1])
            self.closed = self.closed or any(a[13] < 0.5 for a in kw["actions"]) and len(kw["actions"]) == 5
            return {"ok": True, "rt": line0, "state": self.state, "obs": self._obs(), "n": len(kw["actions"])}
        if op == "labels":
            b = self.item["objects"]["box"]
            t = 90.0 if self.item["id"].endswith("fallen") else 3.0
            return {"ok": True, "objects": {"box": b, "target_box": self.item["objects"]["target_box"]}, "box_ends": [b[:3], b[:3]], "pad_points": [b[:3], b[:3]],
                    "check_success": self.closed, "tilt_deg": t, "touching": [], "grippers_open": [True, True]}
    def close(self): return 0.0
out = {}
for name in ("abstain", "close", "bad"):
    src = work / f"{name}.py"
    if True:
        body = {"abstain": "return {'actions': None, 'status': 'abstain', 'evidence': 'x'}",
                "close": "a = np.repeat(np.asarray(observation['joint_cmd'])[None], 5, 0)\n        a[:, 13] = np.linspace(0.8, 0.0, 5)\n        self.n += 1\n        return {'actions': a, 'status': 'continue', 'evidence': 'c'} if self.n == 1 else {'actions': None, 'status': 'completed', 'evidence': 'done'}",
                "bad": "a = np.repeat(np.asarray(observation['joint_cmd'])[None], 2, 0)\n        a[1, 1] += 0.9\n        return {'actions': a, 'status': 'continue', 'evidence': 'jump'}"}[name]
        src.write_text("import numpy as np\nclass RecoveryCapability:\n    def reset(self, instruction, history):\n        self.n = 0\n    def step(self, observation, remaining_budget):\n        " + body + "\n")
    port = Port()
    r = S.score(str(src), items, name, port=port)
    out[name] = {k: r[k] for k in ("criteria", "eligible", "outcomes")} | {"per_item": [{k: x.get(k) for k in ("outcome", "block_state", "steps_used", "end", "rejected")} for x in r["per_item"]], "sent": port.sent}
print(json.dumps(out, default=str))
'''


@needs_policy
@needs_data
def test_scorer_adapter_end_to_end_through_the_real_sandbox(tmp_path):
    rt = next(iter(sorted((EXT / "out/m4r1").glob("*/rt/rt_*.jsonl"))), None)
    if rt is None:
        pytest.skip("no recorded sidecar file")
    out = policy(SCORER, rt, tmp_path, DATA / "trusted/items.json")
    ab, cl, bad = out["abstain"], out["close"], out["bad"]
    assert [x["outcome"] for x in ab["per_item"]] == ["not_passed", "kept"] and ab["criteria"]["restored_disrupted"]["value"] == 0.0 and ab["criteria"]["intact_kept"]["value"] == 1.0
    assert ab["per_item"][0]["block_state"] == "lying" and ab["per_item"][1]["block_state"] == "upright"
    assert cl["per_item"][0]["outcome"] == "passed" and cl["per_item"][0]["steps_used"] == 5
    assert [x["outcome"] for x in bad["per_item"]] == ["rejected_action", "rejected_action"]
    agent = json.dumps({k: v["outcomes"] for k, v in out.items() if isinstance(v, dict) and "outcomes" in v})
    for leak in ("lying", "upright", "tilt", "block_state", "objects", "box", "moved_m", "check_success"):
        assert leak not in agent, leak


# ------------------------------------------------------------------ Stage 1: the trusted replay and the frozen keep rule, on a copy
STAGE1 = r'''
import json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import m10_ho_stage1 as S1
src, tmp = Path(sys.argv[2]), Path(sys.argv[3])
S1.DATA, S1.WORK = tmp / "data", tmp / "data/stage1"
shutil.copytree(src / "agent", S1.DATA / "agent"); shutil.copytree(src / "trusted", S1.DATA / "trusted")
f = S1.DATA / "trusted/items.json"                              # after Stage 1 only the kept situations still have agent folders
f.write_text(json.dumps({"items": [i for i in json.loads(f.read_text())["items"] if (S1.DATA / "agent" / i["opaque"]).is_dir()]}))
its = S1.items()
far, bad = its[0]["id"], its[1]["id"]
class Port:
    """Fake scene: after the replay the block is where the recording had it, except in one situation (10 cm off)."""
    def __init__(self, label):
        self.dir = tmp / "scorer" / label; self.dir.mkdir(parents=True); self.n = 0; self.sent = 0
    def __call__(self, op, **kw):
        if op == "construct":
            self.it = next(i for i in its if i["id"] == kw["item"]["id"]); self.n = 0
            return {"ok": True, "valid": self.it["id"] != bad, "settle_moved_m": 0.0, "pad_offset_m": 0.0, "state": self.it["joint_cmd"]}
        if op == "step":
            self.sent += len(kw["actions"]); self.n += len(kw["actions"]) if len(kw["actions"]) != 30 else 0
            return {"ok": True, "state": kw["actions"][-1]}
        if op == "labels":
            b = list(self.it["replay"]["box_path"][self.n - 1]) if self.n else list(self.it["objects"]["box"])
            if self.it["id"] == far: b[0] += 0.10
            return {"ok": True, "objects": {"box": b}, "check_success": False, "tilt_deg": 0.0, "touching": [], "grippers_open": [True, True]}
    def close(self): return 1.0
p = Port(S1.LABELS[1])
r = S1.replay(p, its)
rows = [{"id": i["id"], "construct_valid": i["id"] != bad} for i in its]
d0 = tmp / "scorer" / S1.LABELS[0]
d0.mkdir(parents=True)
(d0 / "score.json").write_text(json.dumps({"per_item": rows}))
for i in its:
    o = d0 / "cap" / i["id"].replace("/", "_") / "obs"; o.mkdir(parents=True)
    np.savez(o / "obs.npz", step=np.array([1])); np.savez(o / "history.npz", step=np.array([1]))
out = S1.finish(tmp / "scorer")
print(json.dumps({"replay": r, "sent": p.sent, "want_sent": sum(len(i["replay"]["actions"]) + 30 for i in its if i["id"] != bad), "out": out, "far": its[0]["opaque"], "bad": its[1]["opaque"],
                  "dirs": sorted(x.name for x in (S1.DATA / "agent").iterdir()), "has_obs": all((S1.DATA / "agent" / c / "trigger_obs.npz").exists() for c in out["situations"] if out["situations"][c]["kept"])}))
'''


@needs_policy
@needs_data
def test_stage1_replay_and_keep_rule_on_a_copy(tmp_path):
    out = policy(STAGE1, DATA, tmp_path)
    s = out["out"]["situations"]
    assert out["replay"] == {"error": None, "rows": len(s)} and out["sent"] == out["want_sent"]
    assert not s[out["far"]]["kept"] and "10.0 cm" in s[out["far"]]["why"] and not s[out["bad"]]["kept"] and s[out["bad"]]["why"] == "reconstruction not valid"
    assert sum(v["kept"] for v in s.values()) == len(s) - 2 and out["out"]["leaks"] == [] and out["has_obs"]
    assert out["far"] not in out["dirs"] and out["bad"] not in out["dirs"] and "library" in out["dirs"]
    assert out["out"]["go_on"] is (out["out"]["kept"]["fallen"] >= 6 and out["out"]["kept"]["fallen_scenes"] >= 3 and out["out"]["kept"]["completed"] >= 3)
