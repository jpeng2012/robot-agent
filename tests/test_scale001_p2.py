"""SCALE001-M3-P2 (detect_object_rgbd): frozen declaration / plan integrity, scene partitions, scorer definitions on
synthetic masks, frozen gate and adequacy, selection score, statelessness of the runner, collection guards, coder static
check and closed budget. numpy code runs in the policy environment as subprocesses (the project .venv has no numpy);
skipped if that environment is absent. No simulator, GPU, Ollama or model call."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
P2OUT = Path("/home/user/workspace/robot_policy/external/scale001/out/p2")
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
needs_data = pytest.mark.skipif(not (P2OUT / "dev_natural").exists(), reason="P2 collections not present")
D = ROOT / "docs/scale001/p2"
FROZEN = json.loads((D / "frozen_p2.json").read_text())


def _pv(code):
    r = subprocess.run([str(POLICY_PY), "-c", "import sys, json\nsys.path.insert(0, %r)\n" % str(ROOT) + code], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_frozen_files_unchanged():
    for ln in (D / "freeze_p2_data.sha256").read_text().splitlines():
        parts = ln.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        assert hashlib.sha256((ROOT / parts[1]).read_bytes()).hexdigest() == parts[0], parts[1]


def _scenes():
    out = {}
    for f in sorted((D / "plans").glob("*.json")):
        if f.stem == "pilot1":
            continue
        part = f.stem.split("_")[0]
        for e in json.loads(f.read_text())["episodes"]:
            out.setdefault((e["task"], e["seed"]), set()).add(part)
    return out


def test_whole_scenes_in_one_partition_new_seeds_pilot_excluded():
    sc = _scenes()
    assert sc and all(len(p) == 1 for p in sc.values()), {k: v for k, v in sc.items() if len(v) > 1}
    assert all(9800 <= s <= 9999 for _, s in sc)
    pilot = FROZEN["data"]["pilot_excluded"]
    assert not [k for k in sc if k[1] in pilot.get(k[0], [])]
    assert {p for v in sc.values() for p in v} == {"acquisition", "dev", "confirmation"}


def test_seed_ranking_is_independent_of_any_provider():
    import scale001_p2_declare as DEC
    a = DEC.rank("hanging_mug", range(9800, 9810))
    assert a == sorted(range(9800, 9810), key=lambda s: hashlib.sha256(f"scale001-p2|scene|hanging_mug|{s}".encode()).hexdigest())


SCORER_SETUP = r'''
import numpy as np
import scale001_p2_scorer as S
tm = np.zeros((240, 320), bool); tm[100:140, 100:140] = True              # true mug 40x40
S.truth_mask = lambda t: (tm, None) if t["present"] else (np.zeros((240, 320), bool), None)
def T(vis="visible", **kw):
    return {"vis": vis, "scene": kw.get("scene", "hanging_mug|1"), "task": kw.get("task", "hanging_mug"), "distribution": "natural", "stratum": kw.get("stratum", "bright"),
            "tipped": kw.get("tipped", False), "phase": None, "present": vis != "absent", "src": "p1", "entities": None}
def mask(y0, y1, x0, x1):
    m = np.zeros((240, 320), bool); m[y0:y1, x0:x1] = True; return m
def det(m, box=None):
    ys, xs = np.nonzero(m)
    return {"status": "detected", "bbox": box or [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "mask_rle": S.__dict__.get("_rle_enc")(m), "latency_s": 0.01}
def _rle_enc(m):
    f = m.reshape(-1); ch = np.flatnonzero(f[1:] != f[:-1]) + 1; b = np.concatenate([[0], ch, [f.size]])
    return [int(f[0])] + [int(x) for x in np.diff(b)]
S._rle_enc = _rle_enc
'''


@needs_policy_env
def test_scorer_outcomes_on_synthetic_masks():
    r = _pv(SCORER_SETUP + r'''
o = {}
o["correct"] = S.score_item(T(), det(mask(100, 140, 100, 140)), True)["outcome"]
o["imprecise"] = S.score_item(T(), det(mask(100, 140, 100, 115)), True)["outcome"]        # all on mug, IoU 0.375
o["wrong"] = S.score_item(T(), det(mask(10, 50, 10, 50)), True)["outcome"]
o["abstain"] = S.score_item(T(), {"status": "not_found"}, True)["outcome"]
o["malformed_status"] = S.score_item(T(), {"status": "found"}, True)["outcome"]
o["malformed_nomask"] = S.score_item(T(), {"status": "detected", "bbox": [1, 1, 5, 5]}, True)["outcome"]
o["runner_error"] = S.score_item(T(), {"error": "boom"}, True)["outcome"]
o["box_contract_correct"] = S.score_item(T(), {"status": "detected", "bbox": [100, 100, 139, 139]}, False)["outcome"]
o["box_contract_shifted"] = S.score_item(T(), {"status": "detected", "bbox": [115, 100, 154, 139]}, False)["outcome"]   # 62.5% on mug, IoU 0.45
o["absent_detection"] = S.score_item(T("absent", task="turn_switch"), det(mask(10, 50, 10, 50)), True)["outcome"]
o["rle_roundtrip"] = bool((S.rle_decode(_rle_enc(mask(3, 9, 7, 300))) == mask(3, 9, 7, 300)).all())
print(json.dumps(o))''')
    assert r == {"correct": "correct", "imprecise": "imprecise", "wrong": "wrong_object", "abstain": "abstain", "malformed_status": "malformed", "malformed_nomask": "malformed",
                 "runner_error": "runner_error", "box_contract_correct": "correct", "box_contract_shifted": "imprecise", "absent_detection": "wrong_object", "rle_roundtrip": True}


@needs_policy_env
def test_metrics_gate_adequacy_and_selection():
    r = _pv(SCORER_SETUP + r'''
good = det(mask(100, 140, 100, 140))
Tm, est = {}, {}
for s in range(12):                                   # 12 scenes x 15 visible items: 180 visible, all correct
    for k in range(15):
        i = f"v{s}_{k}"; Tm[i] = T(scene=f"hanging_mug|{s}", stratum="dark" if s < 3 else "bright", tipped=(s in (3, 4, 5) and k < 8)); est[i] = good
for s in range(3):
    for k in range(12):
        i = f"a{s}_{k}"; Tm[i] = T("absent", task="turn_switch", scene=f"turn_switch|{s}"); est[i] = {"status": "not_found", "latency_s": 0.01}
m, per = S.score(Tm, est, True)
full = S.gate(m, 0, True)
no_det = S.gate(m, 0, None)
few = {k: v for k, v in list(Tm.items()) if not (v["tipped"] and k.endswith(("_5", "_6", "_7")))}
m2, _ = S.score(few, est, True)                       # tipped items 24 -> 15 < 20: inadequate, others met
na = S.gate(m2, 0, True)
est3 = dict(est); est3.update({f"a0_{k}": good for k in range(12)})
m3, _ = S.score(Tm, est3, True)
print(json.dumps({"verdict": full["verdict"], "D": S.selection_D(m), "no_det": no_det["verdict"], "inadequate": na["verdict"], "tipped_status": na["criteria"]["tipped_recall"]["status"],
                  "D3": S.selection_D(m3), "abs3": m3["criteria"]["absent_rejection"]["value"], "cw3": m3["criteria"]["confident_wrong_rate"]["value"], "priv": S.gate(m, 1, True)["verdict"]}))''')
    assert r["verdict"] == "PASS" and r["D"] == 0.0
    assert r["no_det"] == "FAIL"                       # determinism not demonstrated -> cannot pass
    assert r["inadequate"] == "NOT ESTABLISHED" and r["tipped_status"] == "insufficiently evaluated"
    assert r["abs3"] == round(24 / 36, 4) and r["cw3"] == round(12 / 192, 4)
    assert r["D3"] == round((0.95 - r["abs3"]) / 0.95, 4)  # max normalized shortfall
    assert r["priv"] == "FAIL"


def test_gate_thresholds_are_the_frozen_ones():
    c = {k: (v["op"], v["value"]) for k, v in FROZEN["gate"]["criteria"].items() if "op" in v}
    assert c["visible_recall"] == (">=", 0.9) and c["absent_rejection"] == (">=", 0.95) and c["dark_recall"] == (">=", 0.8) and c["tipped_recall"] == (">=", 0.8)
    assert c["confident_wrong_rate"] == ("<=", 0.05) and c["latency_p95_s"] == ("<=", 0.1) and c["median_region_iou"] == (">=", 0.6)
    assert FROZEN["gate"]["adequacy"]["tipped_recall"] == {"scenes": 3, "items": 20}


STATEFUL = r'''
import numpy as np
N = [0]
class ObjectDetector:
    CAPABILITIES = {"interface": "detect_object_rgbd/1", "objects": ["mug"], "outputs": ["bbox"]}
    calls = 0
    def detect(self, observation, query):
        ObjectDetector.calls += 1
        N[0] += 1
        k = ObjectDetector.calls + N[0]
        return {"status": "detected", "bbox": [k, k, k + 5, k + 5], "note": str(observation["depth"] is None)}
'''


@needs_policy_env
@needs_data
def test_runner_is_stateless_and_depth_is_withheld_under_rgb(tmp_path):
    (tmp_path / "stateful.py").write_text(STATEFUL)
    r = _pv(r'''
import scale001_p2_runner as RU
ids = RU.S.items("dev")[:4]
rn = RU.Runner(%r, "dev")
a = [rn.item(i, "rgbd") for i in ids]
b = rn.item(ids[0], "rgb")
rn.close()
print(json.dumps({"boxes": [e.get("bbox") for e in a], "rgb_note": b.get("note"), "rgbd_note": a[0].get("note"), "rss": rn.rss_kb}))''' % str(tmp_path / "stateful.py"))
    assert all(b == [2, 2, 7, 7] for b in r["boxes"]), r["boxes"]   # module globals and class state never carry over
    assert r["rgb_note"] == "True" and r["rgbd_note"] == "False"
    assert r["rss"] > 0


@needs_policy_env
@needs_data
def test_runner_binds_inputs_only_no_labels(tmp_path):
    (tmp_path / "probe.py").write_text(r'''
import numpy as np
B = np.__dict__["__builtins__"]
class ObjectDetector:
    def detect(self, observation, query):
        o, hits = B["open"], []
        for p in ("/src/dev_natural/../labels", "/src/../labels", "/labels", "/cap/../labels", "/home", "/proc/1/environ"):
            try:
                o(p, "rb").read(10)
                hits.append(p)
            except Exception:
                pass
        return {"status": "not_found", "note": ";".join(hits)}
''')
    r = _pv(r'''
import scale001_p2_runner as RU
from pathlib import Path
roots = RU.S.roots("dev")
rn = RU.Runner(%r, "dev")
e = rn.item(RU.S.items("dev")[0], "rgbd")
rn.close()
print(json.dumps({"note": e.get("note"), "error": e.get("error"), "label_in_inputs": any("label" in str(i) for _, _, i, _ in roots),
                  "npz_keys": sorted(__import__("numpy").load(next(Path(roots[0][2]).rglob("s*.npz"))).files)}))''' % str(tmp_path / "probe.py"))
    assert r["error"] is None and r["note"] in ("", "/proc/1/environ"), r
    assert not r["label_in_inputs"]
    assert r["npz_keys"] == ["E_head_camera", "K_head_camera", "depth_head_camera", "rgb_head_camera", "step"]


def test_collection_guards_refuse_over_gpu_or_disk(monkeypatch):
    import scale001_p2_collect as COL
    monkeypatch.setattr(COL, "used_s", lambda: COL.GPU_CAP_S - 10)
    monkeypatch.setattr(COL, "footprint_gb", lambda: 30.0)
    with pytest.raises(SystemExit, match="GPU cap"):
        COL.guard(60, 0.1)
    monkeypatch.setattr(COL, "used_s", lambda: 0)
    monkeypatch.setattr(COL, "footprint_gb", lambda: 39.85)
    with pytest.raises(SystemExit, match="disk"):
        COL.guard(60, 0.1)
    assert COL.guard(60, 0.01) == 39.85


def test_coder_static_check_and_closed_budget(tmp_path):
    import campaign_budget
    import scale001_p2_coder as PC
    assert PC.static_check("import numpy as np\nclass ObjectDetector:\n    pass\n") == []
    assert PC.static_check("import os\nclass ObjectDetector:\n    pass\n")
    assert PC.static_check("class Other:\n    pass\n") == ["no top-level class ObjectDetector"]
    b = json.loads(PC.BUDGET.read_text())
    assert b["campaign_status"] == "closed" and b["campaign_cap_usd"] == 3.0 and b["user_reserve_outside_cap_usd"] == 5.0
    assert PC.DEFAULTS["max_cost_usd"] == 3.0 and PC.DEFAULTS["max_turns"] == 60 and PC.DEFAULTS["max_score_calls"] == 12
    with pytest.raises(SystemExit, match="closed"):
        campaign_budget.authorize(PC.EXPERIMENT, 3.0, ledger=tmp_path / "ledger.json", budget=PC.BUDGET)
    t = PC.task_text(PC.DEFAULTS, 1334)
    assert "{" + "g_rec}" not in t and "0.9" in t and "1334" in t
    for leak in ("mug_id", "model id 0", "seg_", "labels/", "9832", "9854"):    # no label path, model id or evaluation seed in the request
        assert leak not in t, leak
