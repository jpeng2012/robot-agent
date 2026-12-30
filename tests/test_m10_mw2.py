"""SCALE001-M10 external skill reuse, E1/E2 preparation (turn 101): the open_microwave panel adapter, the external shelf, the
two-arm session adapter, the tool host's evidence file-access log and the provenance analysis. CPU only: no simulator, no GPU,
no model request. Recorded runs come from tests/m10_ts2_drive.py (the frozen recorder with a stub evaluator), as in test_m10_ts2."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import acquisition_budget_v2 as BV  # noqa: E402
import m10_mw2 as M  # noqa: E402
import m10_mw2_panel as MP  # noqa: E402
import m10_mw2_provenance as PV  # noqa: E402
import m10_mw2_shelf as SH  # noqa: E402
import m10_mw_e0_fixtures as F2  # noqa: E402
import m10_ts2 as T2  # noqa: E402
import m10_ts2_panel as P  # noqa: E402
import m10_ts2_score as SC  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402
import test_m10_ts2 as S2T  # noqa: E402  (helpers only: drive, Host, Model, reply, program)

PY = S2T.PY
ENV = S2T.ENV
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
needs_shelf = pytest.mark.skipif(not MP.SHELF.exists(), reason="the external shelf is not built")
E0 = json.loads(MP.E0_RESULT.read_text())
SEED = 14001                                                       # the scene number the stub recorder drive uses


def hdr(variant="7167"):
    return F2.header(variant, SEED)


def prow(angle=0.05, finger=0.04, variant="7167"):
    return {**F2.row(SC.T, False, angle, hdr(variant)), "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": finger}], "right": [{"joint": "fr_joint7", "qpos": finger}]}}


def item(opaque="case_01", stratum="F7167", rank=1, success=False):
    return {"opaque": opaque, "seed": SEED, "stratum": stratum, "rank": rank, "set": "S" if success else "F", "source_episode": 0,
            "e0": {"success": success, "steps": 600 if success else 1200, "variant": stratum[1:]}, "expect": {"hdr": hdr(), "row": prow()}}


def drive(tmp_path, scenario, angle=0.05):
    """A recorded run of the frozen recorder with this task's privileged file at step 100 (faithful by default)."""
    run, d = S2T.drive(tmp_path, scenario)
    f = run / "privileged" / f"priv_{MP.TASK}_seed{SEED}_ep00.jsonl"
    f.write_text(json.dumps(hdr()) + "\n" + json.dumps(prow(angle)) + "\n")
    return run


# ------------------------------------------------------------------ selection rule
def test_selection_is_the_frozen_rule_on_e0s_committed_result():
    s = MP.select(E0)
    c = s["candidates"]
    assert s["available"] == {"S7167": 7, "F7167": 4, "F7310": 9} and len(c) == 20 and [x["opaque"] for x in c] == [f"case_{k:02d}" for k in range(1, 21)]
    key = lambda seed: hashlib.sha256(f"m10mw2|{seed}".encode()).hexdigest()  # noqa: E731
    assert [x["seed"] for x in c] == sorted((e["seed"] for e in E0["episodes"]), key=key)
    for st, q in MP.QUOTA.items():
        mine = [x for x in c if x["stratum"] == st]
        assert [x["rank"] for x in mine] == list(range(1, len(mine) + 1)) and [x["provisional"] for x in mine] == [True] * q + [False] * (len(mine) - q)
    assert sum(x["provisional"] for x in c) == 12 == M.QUOTA_ITEMS and MP.QUOTA == {"S7167": 4, "F7167": 3, "F7310": 5}
    assert all(15000 <= x["seed"] <= 15019 for x in c) and not any(MP.E.RESERVED[0] <= x["seed"] <= MP.E.RESERVED[1] for x in c)


def test_selection_uses_only_outcome_variant_and_length_never_the_door_state():
    blind = {"episodes": [{k: e[k] for k in ("seed", "status", "steps", "variant")} for e in E0["episodes"]]}
    assert MP.select(blind) == MP.select(E0)                         # angles, contact rows, classes and success rows are not read
    shuffled = {"episodes": list(reversed(E0["episodes"]))}
    assert MP.select(shuffled) == MP.select(E0)


def test_strata_exclude_what_the_rule_does_not_name():
    e = lambda status, variant, steps=1200: {"seed": 1, "status": status, "variant": variant, "steps": steps}  # noqa: E731
    assert MP.stratum(e("official_success", "7167")) == "S7167" and MP.stratum(e("official_failure", "7310")) == "F7310"
    assert MP.stratum(e("official_success", "7310")) is None and MP.stratum(e("interrupted", "7167")) is None and MP.stratum(e("official_failure", None)) is None
    short = {"episodes": [{"seed": 15000, "status": "official_success", "variant": "7167", "steps": 100}]}
    assert MP.select(short)["candidates"] == []                      # an episode over at step 100 has no situation to enter


def test_the_committed_selection_is_the_rule_and_binds_the_built_files():
    c = json.loads(MP.SELECTION.read_text())
    assert c["candidates"] == MP.select(E0)["candidates"] and c["quota"] == MP.QUOTA and c["minimum"] == MP.MIN_PANEL
    if MP.ITEMS.exists():
        assert c["items_sha256"] == MP.sha(MP.ITEMS) and c["plans_sha256"] == MP.sha(MP.PLANS)
        assert c["prefix_sha256"] == {f.name: MP.sha(f) for f in sorted(MP.PREFIX.glob("*.jsonl"))} and len(c["prefix_sha256"]) == 20
        its = MP.load()["items"]
        plans = json.loads(MP.PLANS.read_text())
        assert [p["env_seed"] for p in plans] == [i["seed"] for i in its] and all(p["replay"]["until"] == 100 and p["budget_after_trigger"] == 1100 for p in plans)
        assert {p["capability"] for p in plans} == {str(MP.E.ABSTAIN)} and {p["ts"]["stage"] for p in plans} == {"S2_prep"} and {p["policy_seed"] for p in plans} == {0}
        for i in its:
            rows = [json.loads(x) for x in open(MP.PREFIX / f"{i['opaque']}.jsonl")]
            assert [r["step"] for r in rows] == list(range(1, 101)) and all(len(r["action"]) == 14 and set(r) == {"step", "action"} for r in rows)
            assert i["expect"]["row"]["step"] == 100 and i["expect"]["hdr"]["articulations"][0]["name"] == "044_microwave"


def base(**ok):
    return {k: {"fidelity": {"ok": v}} for k, v in ok.items()}


def test_panel_rule_takes_the_first_faithful_in_rank_order_and_reports_shortfalls():
    its = [item(f"s{k}", "S7167", k, True) for k in range(1, 8)] + [item(f"a{k}", "F7167", k) for k in range(1, 5)] + [item(f"b{k}", "F7310", k) for k in range(1, 10)]
    allok = base(**{i["opaque"]: True for i in its})
    names, rep = MP.choose(its, allok)
    assert rep["S7167"]["taken"] == ["s1", "s2", "s3", "s4"] and rep["F7167"]["taken"] == ["a1", "a2", "a3"] and rep["F7310"]["taken"] == ["b1", "b2", "b3", "b4", "b5"]
    assert len(names) == 12 and MP.go_no_go(rep) == {"go": True, "checks": {"S7167": True, "F7167": True, "F7310": True}, "panel_size": 12, "adjustment": {},
                                                    "rule": {"quota": MP.QUOTA, "minimum": MP.MIN_PANEL}}
    _, rep = MP.choose(its, {**allok, **base(s2=False)})
    assert rep["S7167"]["taken"] == ["s1", "s3", "s4", "s5"] and rep["S7167"]["not_faithful"] == ["s2"]     # the next in rank order replaces it
    _, rep = MP.choose(its, {**allok, **base(a1=False, a3=False)})
    g = MP.go_no_go(rep)
    assert rep["F7167"]["taken"] == ["a2", "a4"] and g["go"] and g["adjustment"] == {"F7167": 1} and g["panel_size"] == 11
    _, rep = MP.choose(its, {**allok, **base(a1=False, a2=False, a3=False)})
    assert not MP.go_no_go(rep)["go"] and MP.go_no_go(rep)["checks"] == {"S7167": True, "F7167": False, "F7310": True}
    gone = {k: v for k, v in allok.items() if k != "b1"}
    _, rep = MP.choose(its, gone)
    assert rep["F7310"]["no_record"] == ["b1"] and rep["F7310"]["taken"] == ["b2", "b3", "b4", "b5", "b6"]


# ------------------------------------------------------------------ records, fidelity, task names
@needs_policy
def test_outcomes_use_the_s2_fidelity_rule_on_the_microwave_record_and_restore_the_task_names(tmp_path):
    good, bad = drive(tmp_path, "prep_abstain"), drive(tmp_path / "bad", "prep_abstain", angle=0.05 + 0.006)   # the door 0.006 rad off at step 100
    words = SC.LEAK_WORDS
    with MP.task():
        assert TS.TASK == "open_microwave" and SC.LEAK_WORDS == MP.LEAK_WORDS
        r, b = MP.SC.outcomes(good, [item()])["case_01"], MP.SC.outcomes(bad, [item()])["case_01"]
    assert TS.TASK == "turn_switch" and SC.LEAK_WORDS is words
    assert r["fidelity"]["ok"] and r["trigger_inputs"] and r["calls"]["observation"] == 6 and r["outcome"] == "not_completed_within_budget"
    assert not b["fidelity"]["ok"] and b["fidelity"]["qpos_rad"] > TS.TOL["qpos_rad"]


def test_items_carry_e0s_state_at_step_100_and_fail_closed_without_it(tmp_path):
    run = tmp_path / "e0"
    (run / "record").mkdir(parents=True)
    (run / "privileged").mkdir()
    (run / "record/episodes.jsonl").write_text(json.dumps({"episode": 0, "seed": SEED}) + "\n")
    sel = {"candidates": [{"opaque": "case_01", "seed": SEED, "stratum": "F7167", "rank": 1, "provisional": True, "e0": {"success": False, "steps": 1200, "variant": "7167"}}]}
    f = run / "privileged" / f"priv_open_microwave_seed{SEED}_ep00.jsonl"
    f.write_text(json.dumps(hdr()) + "\n" + json.dumps(prow(0.2)) + "\n")
    it = MP.items_from(sel, run)[0]
    assert it["set"] == "F" and it["source_episode"] == 0 and it["expect"]["row"]["articulations"]["044_microwave"]["qpos"][0] == 0.2 and TS.TASK == "turn_switch"
    f.write_text(json.dumps(hdr()) + "\n" + json.dumps({**prow(), "step": 99}) + "\n")
    with pytest.raises(SystemExit):
        MP.items_from(sel, run)


# ------------------------------------------------------------------ E1 launch: configuration, gate, run once
LAUNCH_DRIVE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import m10_mw2_panel as MP
import m10_ts3_launch as LA
tmp, seen = Path(sys.argv[1]), []
def fake(V, label, plan, timeout_s, kind, claim=None, on_start=None):
    seen.append({"eff": MP.E.effective(V), "label": label, "timeout": timeout_s, "kind": kind, "claim": str(claim), "client_timeout": V.CLIENT_TIMEOUT_S})
    return {"refused": "another simulator is running"} if label == "busy" else {"wall_s": 5.0, "rc": 0, "cleanup": {"container_removed": True}}
LA.run_process = fake
led = tmp / "ledger.jsonl"
led.write_text(json.dumps({"wall_s": 1000.0}) + "\n")
plan = [{"env_seed": 15000, "capability": "/p/v1.py"}]
out = {"ok": MP.launch("x", plan, led, 4000.0, "k", tmp / "c"), "busy": MP.launch("busy", plan, led, 4000.0, "k", None), "plain": MP.launch("y", [{"env_seed": 1}], led, 4000.0, "k", None)}
MP.effective_ok = lambda *a: False
out["mismatch"] = MP.launch("z", plan, led, 4000.0, "k", None)
print(json.dumps({"out": out, "seen": seen, "reserve": LA.TEARDOWN_RESERVE_S, "task_after": MP.TS.TASK, "instr": str(MP.E.INSTR), "abstain": str(MP.E.ABSTAIN), "ledger": str(led)}))
"""


@needs_policy
def test_launch_sets_every_driver_attribute_for_this_task_and_passes_refusals_through(tmp_path):
    p = subprocess.run([str(PY), "-B", "-c", LAUNCH_DRIVE, str(tmp_path)], capture_output=True, text=True, timeout=600, cwd=str(ROOT), env=ENV)
    assert p.returncode == 0, p.stderr[-3000:]
    d = json.loads(p.stdout.strip().splitlines()[-1])
    out, seen, led = d["out"], d["seen"], d["ledger"]
    assert out["ok"] == [5.0, 0, {"container_removed": True}] and out["busy"] == [0.0, None, {"refused": "another simulator is running"}] and out["plain"][1] == 0
    e = seen[0]["eff"]
    assert [e[k] for k in ("task", "cfg_task", "episode_steps", "program", "ledger", "driver_ledger", "cap_s", "driver_cap_s")] == ["open_microwave", "open_microwave", 1200, "/p/v1.py", led, led, 4000.0, 4000.0]
    assert e["instructions"] == d["instr"] and e["launcher"].endswith("turn_switch/s3/run_ts3r3.sh") and len(e["gpu_libraries"]) == 1
    assert seen[0]["timeout"] == min(seen[0]["client_timeout"], 4000.0 - 1000.0 - d["reserve"]) and seen[0]["claim"] == str(tmp_path / "c")
    assert seen[2]["eff"]["program"] == d["abstain"]                 # a plan without a program runs the do-nothing fixture
    assert "effective configuration" in out["mismatch"][2]["refused"] and len(seen) == 3 and d["task_after"] == "turn_switch"


def test_e1_refuses_without_the_users_record_and_runs_once(tmp_path, monkeypatch):
    for k in ("PREP_AUTH", "PREP_CLAIM", "PREP_RECORD", "BASE"):
        monkeypatch.setattr(MP, k, tmp_path / k)
    monkeypatch.setattr(MP, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(MP, "manifest_prep", lambda: {"m": 1})
    assert MP.prep_refusal() == "no E1 authorization from the user"
    with pytest.raises(SystemExit, match="nothing was run"):
        MP.prep()
    MP.PREP_AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "someone", "manifest": {"m": 1}}))
    assert MP.prep_refusal() == "no E1 authorization from the user"
    MP.PREP_AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": {"m": 2}}))
    assert MP.prep_refusal() == "the authorization is for different files or limits"
    MP.PREP_AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": {"m": 1}}))
    assert MP.prep_refusal() is None
    for trace in ("PREP_CLAIM", "PREP_RECORD", "BASE"):
        getattr(MP, trace).write_text("x")
        assert MP.prep_refusal() == "E1 has already run; it runs once"
        getattr(MP, trace).unlink()
    (tmp_path / "runs" / MP.PREP_LABEL).mkdir(parents=True)
    assert MP.prep_refusal() == "E1 has already run; it runs once"


def test_e1_ran_once_under_an_archived_authorization_and_cannot_run_again():
    """Durable invariants after E1 (turn 102): no live authorization, the consumed one archived and bound to the manifest that
    ran, the run record complete, and a second run refused even with the authorization put back."""
    assert not MP.PREP_AUTH.exists()
    a = json.loads((MP.DOCS / "run/e1_authorization_consumed.json").read_text())
    assert a["authorized"] is True and "user" in a["authorized_by"] and a["manifest"] == json.loads((MP.DOCS / "manifest_e1.json").read_text())
    assert a["scope"]["replay_launches"] == 1 and a["scope"]["retries"] == 0 and a["scope"]["api_usd"] == 0 and a["scope"]["model_requests"] == 0
    rec = json.loads((MP.DOCS / "run/run_record.json").read_text())
    assert rec["label"] == MP.PREP_LABEL and rec["phase"] == "ended" and rec["rc"] == 0
    assert MP.prep_refusal() == "no E1 authorization from the user"
    if MP.PREP_RECORD.exists() or (MP.RUNS / MP.PREP_LABEL).exists():
        assert MP.prep_traces()                                                                   # with the authorization back, prep_refusal reaches "runs once"


def test_the_committed_e1_result_is_the_frozen_rule_on_every_replayed_case():
    """E1's committed result (turn 102): 20 cases reported, each rejection with its reason, the panel what the frozen rule takes
    from the recorded fidelity, and GO from the frozen minimum."""
    r = json.loads((MP.DOCS / "e1_result.json").read_text())
    assert r["launches"] == 1 and r["retries"] == 0 and len(r["cases"]) == 20 and r["gpu_s"] <= r["gpu_cap_s"]
    assert all(bool(c["rejection_reason"]) != c["faithful_at_step_100"] for c in r["cases"])
    base = {c["case"]: {"fidelity": {"ok": c["faithful_at_step_100"]}} for c in r["cases"]}
    names, rep = MP.choose(MP.load()["items"], base)
    assert names == r["panel"] == sorted(c["case"] for c in r["cases"] if c["in_panel"]) and rep == r["strata"]
    assert MP.go_no_go(rep) == r["go_no_go"] and r["go_no_go"]["go"] is True
    assert r["checks"] == {"leaks_arm_A": [], "arm_difference": [], "npz_audit_findings": 0, "npz_cases_audited": 12}


def test_the_committed_arm_manifests_are_the_live_ones():
    if not all(MP.AGENT[a].exists() for a in M.ARMS):
        pytest.skip("the agent folders are outside the repository")
    for a in M.ARMS:
        assert M.manifest(a) == json.loads((MP.DOCS / f"manifest_e2_{a}.json").read_text())
        assert "missing" not in json.dumps(M.manifest(a))


def test_no_e2_authorization_exists_and_a_consumed_arm_cannot_run_again():
    """Until turn 108 this asserted that no session had run. Both arms ran once then (consumed); what must hold since is that no
    live record exists and every arm still refuses to launch, whether or not its run folder is there."""
    assert not any(M.paths(a)["auth"].exists() for a in M.ARMS)
    for a in M.ARMS:
        assert M.launch_refusal(a)
        with pytest.raises(SystemExit, match="nothing was run"):
            M.launch(a)


def test_e1_caps_and_manifest():
    c = MP.caps_prep()
    assert c == {"launches": 1, "episodes": 20, "gpu_h_cap": 1.75, "api_usd": 0, "model_requests": 0, "extra_storage_gb": 0.25,
                 "program": "do-nothing fixture (docs/scale001/m4r1/fixtures/abstain.py)", "retries": 0, "simulation_only": True}
    m = MP.manifest_prep()
    assert m["task"] == "open_microwave" and "missing" not in m["files_sha256"].values() and "missing" not in m["modules_sha256"].values()
    assert m == json.loads((MP.DOCS / "manifest_e1.json").read_text())
    assert m["modules_sha256"]["m10_ts2_score.py"] == MP.sha(ROOT / "m10_ts2_score.py") and len(m["data_sha256"]) == 22 and "missing" not in m["data_sha256"].values()


# ------------------------------------------------------------------ the shelf builder (constructed upstream)
SKILL_A = "---\nname: a\ndescription: >-\n  Does 技能 a thing,\n  in two lines.\nmetadata:\n  version: \"1\"\n---\n# 技能 skill a\n"


def upstream(tmp_path):
    src = tmp_path / "src"
    (src / "skills/a").mkdir(parents=True)
    (src / "skills/b").mkdir()
    files = {"LICENSE": b"Apache\n", "skills/a/SKILL.md": SKILL_A.encode(), "skills/a/tool.py": b"def run_thing():\n    return 1\n", "skills/a/pic.png": b"\x89PNG"}
    for k, v in files.items():
        (src / k).write_bytes(v)
    os.symlink("../a/tool.py", src / "skills/b/link.py")
    row = lambda p, b, dec, mode="100644": {"path": p, "scope": "x", "mode": mode, "bytes": len(b), "git_blob_sha1": SH.blob_sha1(b), "decision": dec, "reason": "r"}  # noqa: E731
    prop = {"source": {"repository": "https://example.invalid/r", "license": "Apache-2.0", "tree_sha": "t"}, "skills_on_shelf": ["a", "b"], "rule": {},
            "files": [row("LICENSE", files["LICENSE"], "include"), row("skills/a/SKILL.md", files["skills/a/SKILL.md"], "include"), row("skills/a/tool.py", files["skills/a/tool.py"], "include"),
                      row("skills/a/pic.png", files["skills/a/pic.png"], "exclude"), row("skills/b/link.py", b"../a/tool.py", "include_as_link_record", "120000")]}
    (tmp_path / "proposal.json").write_text(json.dumps(prop))
    return src, prop


def test_shelf_build_keeps_bytes_records_links_without_following_and_excludes_binaries(tmp_path, monkeypatch):
    src, prop = upstream(tmp_path)
    monkeypatch.setattr(SH, "PROPOSAL", tmp_path / "proposal.json")
    dest, man = tmp_path / "shelf", tmp_path / "m.json"
    out = SH.build(src, dest, man)
    up = dest / SH.UPSTREAM_DIR
    assert out["counts"] == {"files": 3, "link_records": 1, "bytes": 7 + len(SKILL_A.encode()) + 30 + 13, "excluded": 1} and out["license_files"] == ["LICENSE"]
    assert (up / "skills/a/SKILL.md").read_bytes() == (src / "skills/a/SKILL.md").read_bytes() and not (up / "skills/a/pic.png").exists()
    link = up / "skills/b/link.py"
    assert link.is_file() and not link.is_symlink() and link.read_text() == "../a/tool.py\n"       # the target as text; the linked file's content is not there
    idx = json.loads((dest / "index.json").read_text())
    assert [f["path"] for f in idx["files"]] == ["LICENSE", "skills/a/SKILL.md", "skills/a/tool.py", "skills/b/link.py"] and idx["files"][-1]["kind"] == "link_record"
    assert set(idx) == {"note", "source", "license", "tree", "skills", "files"} and all(set(f) == {"path", "bytes", "kind"} for f in idx["files"])
    assert idx["skills"] == [{"path": "skills/a/SKILL.md", "description_lines": ["description: >-", "  Does 技能 a thing,", "  in two lines."]}]   # upstream's own lines, unjoined
    assert all(x in SKILL_A.split("\n") for x in idx["skills"][0]["description_lines"]) and "技能" in (dest / "index.json").read_text(encoding="utf-8")
    assert json.loads(man.read_text())["index_skill_descriptions"]["skills"] == ["skills/a/SKILL.md"]
    assert SH.verify(dest, man) == []
    with pytest.raises(SystemExit, match="built once"):
        SH.build(src, dest, man)
    (up / "skills/a/tool.py").write_text("def run_thing():\n    return 2\n")
    (up / "extra.md").write_text("hint")
    os.symlink("/etc/hostname", up / "ln")
    bad = SH.verify(dest, man)
    assert any(x.startswith("changed:") for x in bad) and any(x.startswith("not in the manifest:") for x in bad) and any(x.startswith("link:") for x in bad)


def test_shelf_build_refuses_a_changed_missing_or_unsafe_upstream_file_before_writing_anything(tmp_path, monkeypatch):
    src, prop = upstream(tmp_path)
    monkeypatch.setattr(SH, "PROPOSAL", tmp_path / "proposal.json")
    (src / "skills/a/tool.py").write_text("def run_thing():\n    return 2\n")
    with pytest.raises(SystemExit, match="differs from the pinned tree"):
        SH.build(src, tmp_path / "s1", tmp_path / "m1.json")
    (src / "skills/a/tool.py").unlink()
    with pytest.raises(SystemExit, match="missing in the upstream copy"):
        SH.build(src, tmp_path / "s2", tmp_path / "m2.json")
    assert not (tmp_path / "s1").exists() and not (tmp_path / "s2").exists() and not (tmp_path / "m1.json").exists()
    (src / "skills/a/tool.py").write_text("def run_thing():\n    return 1\n")
    (src / "skills/a/SKILL.md").write_text("# no front matter\n")
    prop["files"][1].update(bytes=18, git_blob_sha1=SH.blob_sha1(b"# no front matter\n"))
    (tmp_path / "proposal.json").write_text(json.dumps(prop))
    with pytest.raises(SystemExit, match="no description entry"):                                 # the index never carries a description written here
        SH.build(src, tmp_path / "s4", tmp_path / "m4.json")
    assert not (tmp_path / "s4").exists()
    prop["files"][0]["path"] = "../escape"
    (tmp_path / "proposal.json").write_text(json.dumps(prop))
    with pytest.raises(SystemExit, match="unsafe path"):
        SH.build(src, tmp_path / "s3", tmp_path / "m3.json")


@needs_shelf
def test_the_built_shelf_is_the_approved_five_skills_unchanged():
    assert SH.verify() == []
    m, prop = json.loads(SH.MANIFEST.read_text()), json.loads(SH.PROPOSAL.read_text())
    assert m["counts"]["files"] == 283 and m["counts"]["link_records"] == 12 and m["counts"]["excluded"] == 42 and m["proposal_sha256"] == SH.sha256(SH.PROPOSAL.read_bytes())
    assert m["skills_on_shelf"] == ["r17a-bathroom-tidy", "r17a-marker-sort", "r1d-fold-clothes", "r1d-microwave-bread", "r1d-open-curtain"] and m["source"]["license"] == "Apache-2.0"
    want = {f["path"]: f for f in prop["files"] if f["decision"] != "exclude"}
    assert {r["path"] for r in m["files"]} == set(want) and all(r["git_blob_sha1"] == want[r["path"]]["git_blob_sha1"] for r in m["files"])
    top = {r["path"].split("/")[1] if r["path"].startswith("skills/") else "(repository)" for r in m["files"]}
    assert top == set(m["skills_on_shelf"]) | {"(repository)"}                                    # no sixth skill
    assert "LICENSE" in want and "README.zh.md" in want and sum(r["path"].endswith(".zh.md") for r in m["files"]) > 5      # licence and Chinese-language documents kept
    assert all(r["path"].startswith("skills/r1d-fold-clothes/") for r in m["files"] if r["kind"] == "link_record")
    up = MP.SHELF / SH.UPSTREAM_DIR
    for r in m["files"]:
        if r["kind"] == "file":
            b = (up / r["path"]).read_bytes()
            assert SH.blob_sha1(b) == r["git_blob_sha1"], r["path"]                                 # the bytes on the shelf are the pinned upstream blobs
    idx = json.loads((MP.SHELF / "index.json").read_text())
    assert [f["path"] for f in idx["files"]] == [r["path"] for r in m["files"]] and not any(w in idx["note"].lower() for w in ("microwave", "relevant", "useful", "door"))
    assert [x["path"] for x in idx["skills"]] == [f"skills/{k}/SKILL.md" for k in m["skills_on_shelf"]]      # all five, in path order: no ranking
    for x in idx["skills"]:                                                                       # every line is a line of the upstream file itself
        lines = (up / x["path"]).read_text(encoding="utf-8").split("\n")
        k = lines.index(x["description_lines"][0])
        assert x["description_lines"][0].startswith("description:") and lines[k:k + len(x["description_lines"])] == x["description_lines"] and set(x) == {"path", "description_lines"}


# ------------------------------------------------------------------ the two agent folders
def fake_prep(tmp_path, names):
    prep = tmp_path / "prep"
    for n, c in enumerate(names):
        d = prep / f"record/ep{n:02d}_seed{SEED + n}/trigger_inputs"
        d.mkdir(parents=True)
        for f in ("history.npz", "obs.npz"):
            (d / f).write_bytes(b"npz" + c.encode())
    (prep / "record/episodes.jsonl").write_text("\n".join(json.dumps({"episode": n, "seed": SEED + n, "plan": {"situation": c}}) for n, c in enumerate(names)) + "\n")
    return prep


def agents(tmp_path, monkeypatch):
    src, _ = upstream(tmp_path)
    monkeypatch.setattr(SH, "PROPOSAL", tmp_path / "proposal.json")
    SH.build(src, tmp_path / "shelf", tmp_path / "m.json")
    its = [{**item("case_03", "S7167", 1, True), "seed": SEED}, {**item("case_07", "F7310", 1), "seed": SEED + 1}]
    dest = {"A": tmp_path / "agent_A", "B": tmp_path / "agent_B"}
    out = MP.build_agents(its, fake_prep(tmp_path, ["case_03", "case_07"]), shelf=tmp_path / "shelf", dest=dest)
    return dest, out


def test_both_arms_get_the_same_evidence_and_only_arm_b_gets_the_shelf(tmp_path, monkeypatch):
    dest, out = agents(tmp_path, monkeypatch)
    a, b = dest["A"], dest["B"]
    assert [c["case"] for c in out["cases"]] == ["case_03", "case_07"] and all(c["offline_check_inputs"] for c in out["cases"])
    assert tuple(out["library_for_this_robot"]) == M.LIBRARY_IDS == T2.LIBRARY_IDS
    assert MP.arms_differ_only_by_shelf(dest, tmp_path / "shelf") == []
    assert not (a / "external").exists() and (b / "external/index.json").exists() and (b / "external/unitree_robotskills/skills/a/SKILL.md").exists()
    fa, fb = (json.loads((d / "files.json").read_text())["files"] for d in (a, b))
    pa, pb = [f["path"] for f in fa], [f["path"] for f in fb]
    assert "case_03/history.npz" in pa and f"library/{M.LIBRARY_IDS[0]}/source.py" in pa and not any(p.startswith("external") for p in pa)
    assert set(pb) - set(pa) == {"external/index.json", "external/unitree_robotskills/LICENSE", "external/unitree_robotskills/skills/a/SKILL.md",
                                 "external/unitree_robotskills/skills/a/tool.py", "external/unitree_robotskills/skills/b/link.py"}
    assert all(set(f) == {"path", "bytes"} for f in fb)
    with MP.task():
        assert SC.leak_refusals(a, MP.HIDDEN, npz_keys=lambda p: ["robot", "base_pose"]) == []    # this task's words and numbers against the real library text
    text = " ".join(p.read_text() for p in a.rglob("*.json"))
    assert '"set"' not in text and "stratum" not in text and str(SEED) not in text and "7167" not in text and "7310" not in text
    with pytest.raises(SystemExit, match="built once"):
        MP.build_agents([], tmp_path / "prep", shelf=tmp_path / "shelf", dest=dest)


def test_any_other_difference_between_the_arms_is_found(tmp_path, monkeypatch):
    dest, _ = agents(tmp_path, monkeypatch)
    shelf = tmp_path / "shelf"
    cases = {"a hint added to arm B": lambda: (dest["B"] / "case_03/hint.txt").write_text("look at skill a"),
             "arm B's shelf edited": lambda: (dest["B"] / "external/unitree_robotskills/skills/a/SKILL.md").write_text("# relevant: this one\n"),
             "a shelf file in arm A": lambda: ((dest["A"] / "external").mkdir(), (dest["A"] / "external/x.md").write_text("x")),
             "a link in arm B": lambda: os.symlink(dest["A"], dest["B"] / "other_arm"),
             "arm A's panel changed": lambda: (dest["A"] / "panel.json").write_text("{}")}
    for name, change in cases.items():
        for d in dest.values():
            __import__("shutil").rmtree(d)
        monkeypatch.setattr(P, "load", P.load)
        MP.build_agents([{**item("case_03", "S7167", 1, True)}, {**item("case_07", "F7310", 1), "seed": SEED + 1}], tmp_path / "prep", shelf=shelf, dest=dest)
        assert MP.arms_differ_only_by_shelf(dest, shelf) == [], name
        change()
        assert MP.arms_differ_only_by_shelf(dest, shelf), name


def test_agent_folders_need_the_shelf(tmp_path):
    with pytest.raises(SystemExit, match="shelf is not built"):
        MP.build_agents([], tmp_path, shelf=tmp_path / "none", dest={"A": tmp_path / "A", "B": tmp_path / "B"})
    assert not (tmp_path / "A").exists()


# ------------------------------------------------------------------ the session adapter: one intended difference
def test_the_two_instruction_texts_differ_in_exactly_the_external_paragraph():
    a, b = M.prompt("A"), M.prompt("B")
    assert b.replace(M.EXTERNAL, "") == a and b.count(M.EXTERNAL) == 1 and "external" not in a.lower()
    assert M.isolation() == []
    for t in (a, b):
        low = t.lower()
        assert "open_microwave" in t and "switch" not in low and not any(w in low for w in ("door", "hinge", "handle", "qpos", "7167", "7310", "variant", "seed", "threshold"))
        assert "/evidence/files.json" in t and "12 situations" in t and "at most 3 in this session" in t
    for w in ("relevant", "microwave-bread", "r1d", "recommend", "should", "adapt"):
        assert w not in M.EXTERNAL.lower()                           # the sentence names no skill and gives no advice
    assert (MP.DOCS / "agent_instructions_A.txt").read_text() == a + "\n" and (MP.DOCS / "agent_instructions_B.txt").read_text() == b + "\n"


def test_the_microwave_text_is_the_s2_text_with_three_task_edits():
    import difflib
    s2 = (ROOT / "docs/scale001/m10/turn_switch/s2/agent_instructions.txt").read_text().rstrip("\n").replace("13 situations", "12 situations")
    changed = [x for x in difflib.unified_diff(s2.splitlines(), M.prompt("A").splitlines(), n=0, lineterm="") if x[:1] in "+-" and x[:3] not in ("+++", "---")]
    assert len([x for x in changed if x.startswith("-")]) == 5 and all("switch" in x or "or environments." in x for x in changed if x.startswith("-"))
    assert all(any(w in x for w in ("microwave", "files.json", "directory listing", "or environments.")) for x in changed if x.startswith("+"))


def test_both_arms_share_model_tools_limits_and_budgets_and_nothing_else():
    xa, xb = M.arm("A"), M.arm("B")
    assert xa.CAPS is xb.CAPS is M.CAPS and {k: v for k, v in xa.CFG.items() if k != "label_prefix"} == {k: v for k, v in xb.CFG.items() if k != "label_prefix"}
    assert {k: v for k, v in M.CFG.items()} == T2.CFG and M.CAPS == {**T2.CAPS, "gpu_h_cap": 3.35, "extra_storage_gb": 0.35} and M.CONT_MAX == 3
    assert (xa.STAGE, xa.RUN, xa.CFG["label_prefix"]) == ("mw2_acquire_A", "m10mw2_acquire_A", "mw2A") and (xb.STAGE, xb.RUN, xb.CFG["label_prefix"]) == ("mw2_acquire_B", "m10mw2_acquire_B", "mw2B")
    pa, pb = M.paths("A"), M.paths("B")
    assert all(pa[k] != pb[k] for k in pa) and xa.OUT == xb.OUT and xa.EXPERIMENT == xb.EXPERIMENT == "m10_mw2"
    import inspect
    src = inspect.getsource(T2.manifest)
    assert all(f'"{m}"' in src for m in M.S2_MODULES) and src.count(".py\"") == len(M.S2_MODULES)       # = the S2 session's bound module list
    worst = MP.worst_s(12) / 3600
    assert 3 * worst <= M.CAPS["gpu_h_cap"] < 4 * worst                                               # three scores fit, a fourth does not


def session(tmp_path, arm, model, host=None, **k):
    import m10_ho as HO
    import m10_ho_resume as R
    import m10_library as ML
    import m7_library_access as ACC
    import scale001_m3_coder as M3
    host = host or S2T.Host()
    inner = HO.Host(host, None, M.EXPERIMENT, M3.static_check, tmp_path / "s/composed", library=ACC.Library(ML.load()))
    return M.MwSession(tmp_path / "s", model, R.RouteHost(inner), ["case_01", "case_02"], ["case_01"], evidence=tmp_path, arm=arm, precheck_cases=["case_01"], **k), host


@pytest.mark.parametrize("arm", ["A", "B"])
def test_a_session_of_either_arm_saves_scores_and_submits_under_its_own_labels(tmp_path, arm):
    m = S2T.Model(S2T.reply(("save_program", {"code": S2T.program("one"), "note": "n1"})),
                  S2T.reply(("save_program", {"base": 1, "edits": [{"old": "# one", "new": "# two"}], "note": "n2"})), S2T.reply(("submit", {"summary": "s", "version": 2})))
    s, h = session(tmp_path, arm, m)
    r = s.autonomous()
    conts = [c for c in h.calls if c["op"] == "continuation"]
    assert r["end"] == "submitted" and r["valid"] and [c["label"] for c in conts] == [f"mw2{arm}_score1_v1", f"mw2{arm}_score2_v2"]
    assert all(t == [x["name"] for x in T2.TS_TOOLS] for t in (x["tools"] for x in m.seen)) and "local_score" not in m.seen[0]["tools"]
    assert (M.EXTERNAL in m.seen[0]["system"]) == (arm == "B") and m.seen[0]["system"] == M.prompt(arm)
    assert s.cfg["max_cost_usd"] == 5.0 and s.cfg["max_requests"] == 30 and s.cfg["max_score_calls"] == 3 and s.cfg["model"] == T2.CFG["model"]


def test_feasibility_uses_this_arms_session_and_leaves_the_s2_module_as_it_was():
    cls, n = T2.TsSession, T2.N_ITEMS
    f = M.feasibility("B")
    assert T2.TsSession is cls and T2.N_ITEMS == n and f["fits"] and f["lowest_results_read_at_cap"] >= 2 and f["cap_usd"] == 5.0
    assert f["input_bound"] == "token_bound" and M.feasibility("A")["fits"]


def test_the_tool_host_of_an_arm_gets_only_that_arms_paths(monkeypatch):
    got = []
    monkeypatch.setattr(M.subprocess, "Popen", lambda argv, **k: got.append((argv, k["env"])) or None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    for a in M.ARMS:
        M.ToolHost(a)
    for (argv, env), a, other in zip(got, "AB", "BA"):
        assert argv[-1].endswith("m10_mw2_toolhost.py") and env["M10_MW2_ARM"] == a and env["M4_ACQ_EVIDENCE"] == str(MP.AGENT[a])
        assert not any(k.startswith("ANTHROPIC") for k in env)
        mine = " ".join(v for k, v in env.items() if k.startswith(("M4_", "M10_")))
        assert f"agent_{other}" not in mine and f"session_{other}" not in mine and f"access_{other}" not in mine and f"acquire_{other}" not in mine


# ------------------------------------------------------------------ the real tool host: access log, isolation, scoring
def host(tmp_path, lines, arm="B", extra_env=None):
    ev = tmp_path / "ev"
    (ev / "external/unitree_robotskills/skills/a").mkdir(parents=True, exist_ok=True)
    (ev / "case_01").mkdir(exist_ok=True)
    (ev / "index.json").write_text('{"a": 1}')
    (ev / "external/index.json").write_text('{"files": []}')
    (ev / "external/unitree_robotskills/skills/a/SKILL.md").write_text("# skill a\n")
    (tmp_path / "agent_A").mkdir(exist_ok=True)
    (tmp_path / "agent_A/secret.txt").write_text("other arm")
    env = {**ENV, "M4_ACQ_ITEMS": "/nonexistent", "M4_ACQ_EVIDENCE": str(ev), "M4_ACQ_GPU_CAP_H": "0", "M10_TS2_LEDGER": str(tmp_path / "ledger.jsonl"), "M10_TS2_STORAGE_GB": "0",
           "M10_MW2_ARM": arm, "M10_MW2_ACCESS_LOG": str(tmp_path / "access.jsonl"), **(extra_env or {})}
    p = subprocess.run([str(PY), "-B", str(ROOT / "m10_mw2_toolhost.py")], input="".join(json.dumps(x) + "\n" for x in lines), capture_output=True, text=True, timeout=600, cwd=str(ROOT), env=env)
    log = [json.loads(x) for x in open(tmp_path / "access.jsonl")] if (tmp_path / "access.jsonl").exists() else []
    return p, [json.loads(x) for x in p.stdout.splitlines() if x.strip()], log


@needs_policy
def test_the_real_sandbox_logs_every_evidence_file_the_agents_code_opens(tmp_path):
    code = ["print(open('/evidence/index.json').read())\nprint(open('/evidence/external/unitree_robotskills/skills/a/SKILL.md').read())",
            "import json\nprint(json.load(open('/evidence/external/index.json')))",
            "print(1 + 1)",
            "try:\n    open('/evidence/external/nope.md')\nexcept Exception as e:\n    print(type(e).__name__)",
            "import os"]
    p, out, log = host(tmp_path, [{"op": "run_python", "code": c} for c in code] + [{"op": "score", "program": "x"}])
    assert p.returncode == 0, p.stderr[-2000:]
    assert "# skill a" in out[0]["text"] and out[2]["text"].strip() == "2" and out[4]["is_error"] and "not offered" in out[5]["host_error"]
    assert [r["n"] for r in log] == [1, 2, 3, 4, 5] and all(r["arm"] == "B" for r in log)
    assert [r["code_sha256"] for r in log] == [hashlib.sha256(c.encode()).hexdigest() for c in code]
    assert log[0]["opened"] == ["/evidence/index.json", "/evidence/external/unitree_robotskills/skills/a/SKILL.md"]
    assert log[1]["opened"] == ["/evidence/external/index.json"] and log[2]["opened"] == [] and log[3]["opened"] == ["/evidence/external/nope.md"] and log[4]["opened"] == []
    assert not (tmp_path / "ev/access.jsonl").exists() and "access" not in " ".join(str(x.relative_to(tmp_path / "ev")) for x in (tmp_path / "ev").rglob("*"))   # the log is not in the agent folder


@needs_policy
def test_an_arms_sandbox_cannot_read_the_other_arms_folder_or_the_log(tmp_path):
    other, logp = tmp_path / "agent_A/secret.txt", tmp_path / "access.jsonl"
    code = [f"for p in ('/evidence/../agent_A/secret.txt', {str(other)!r}, {str(logp)!r}, '/evidence/../access.jsonl'):\n"
            "    try:\n        print('READ', open(p).read())\n    except Exception as e:\n        print('NO', type(e).__name__)",
            "try:\n    open('/evidence/new.txt', 'w').write('x')\n    print('WROTE')\nexcept Exception as e:\n    print('NO', type(e).__name__)"]
    p, out, log = host(tmp_path, [{"op": "run_python", "code": c} for c in code])
    assert p.returncode == 0, p.stderr[-2000:]
    assert out[0]["text"].count("NO") == 4 and "READ" not in out[0]["text"] and "other arm" not in out[0]["text"]
    assert "WROTE" not in out[1]["text"] and not (tmp_path / "ev/new.txt").exists()                      # /evidence is read-only


@needs_policy
def test_the_tool_host_refuses_credentials_and_an_unnamed_arm(tmp_path):
    p, _, _ = host(tmp_path, [{"op": "bounds"}], extra_env={"ANTHROPIC_API_KEY": "x"})
    assert p.returncode != 0 and "must not hold API credentials" in p.stderr
    p, _, _ = host(tmp_path, [{"op": "bounds"}], arm="C")
    assert p.returncode != 0 and "M10_MW2_ARM must be A or B" in p.stderr


def th_drive(tmp_path, scenario, run, basef, itemsf):
    w = tmp_path / f"th_{scenario}"
    w.mkdir()
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_mw2_toolhost_drive.py"), str(w), str(run), str(basef), str(itemsf), scenario], capture_output=True, text=True,
                       timeout=600, cwd=str(ROOT), env=ENV)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@needs_policy
def test_the_tool_host_scores_the_microwave_panel_through_the_unchanged_s2_code(tmp_path):
    base_run, cand_run = drive(tmp_path, "prep_abstain"), drive(tmp_path, "s2_completed")
    its = [item()]
    with MP.task():
        rec = SC.outcomes(base_run, its)
    (tmp_path / "items.json").write_text(json.dumps({"items": its}))
    (tmp_path / "baseline.json").write_text(json.dumps({"panel": ["case_01"], "records": {k: {**v, "consistency": "failure_both"} for k, v in rec.items()}}, default=str))
    a = (cand_run, tmp_path / "baseline.json", tmp_path / "items.json")
    ok = th_drive(tmp_path, "ok", *a)
    r = ok["results"][0]
    assert r["ran"] and r["result"]["criteria"]["policy_alone_did_not_complete_in_its_baseline_run"] == "gained 0, not gained 1 of 1 comparable"
    assert ok["before"]["task"] == "turn_switch" and ok["task_in_host"] == "open_microwave" and ok["leak_words_are_this_tasks"] and ok["hook_in_prelude"] and ok["hidden"] == [7167, 7310]
    assert ok["ops"] == ["bounds", "check", "continuation", "run_python"]
    la = ok["launches"][0]
    assert (la["label"], la["n"], la["programs"], la["stages"], la["cap_s"], la["kind"]) == ("mw2B_score1_v1", 1, ["/w/programs/v1.py"], ["S2"], 12060, "continuation_score")
    assert la["claim"] == "scoring_host_B.claim" and la["claim_pid_is_mine"] and la["situations"] == ["case_01"] and la["prefix"] == [str(tmp_path / "th_ok/prefix")]
    assert "continuation/mw2B_score1_v1/case_01/outcome.json" in ok["exports"] and ok["trusted"] == ["runs/mw2B_score1_v1/continuation_trusted.json"] and ok["used_h"] == 600 / 3600
    cl = th_drive(tmp_path, "claimed", *a)
    assert not cl["results"][0]["ran"] and "already been claimed" in cl["results"][0]["detail"] and not cl["launches"] and not cl["exports"]
    rf = th_drive(tmp_path, "refused", *a)
    assert rf["results"][0]["ran"] and rf["results"][0]["result"] is None and "did not finish" in rf["results"][0]["detail"] and not rf["exports"]


# ------------------------------------------------------------------ provenance: three levels, kept apart
SHELF_PATHS = {"index.json", "unitree_robotskills/skills/a/SKILL.md", "unitree_robotskills/skills/a/tool.py", "unitree_robotskills/skills/b/doc.md"}
TOOL = "def settle_wrist_r1d(q):\n    gain_k7 = 0.0375\n    return [x * gain_k7 for x in q]\n"


def call(turn, name, **inp):
    return {"kind": "assistant", "turn": turn, "text": [], "tool_calls": [{"name": name, "input": inp}]}


def logrow(n, code, opened):
    return {"n": n, "t_wall": 100.0 + n, "arm": "B", "code_sha256": hashlib.sha256(code.encode()).hexdigest(), "is_error": False, "opened": opened}


def session_b():
    c1 = "print(open('/evidence/external/index.json').read())"
    c2 = "print(open('/evidence/external/unitree_robotskills/skills/a/tool.py').read())\nx = '/evidence/external/unitree_robotskills/skills/b/doc.md'"
    c3 = "p = '/evidence/external/unitree_robotskills/skills/a/' + 'SKILL.md'\nprint(open(p).read())\nopen('/evidence/external/unitree_robotskills/none.md')"
    tr = [call(1, "run_python", code=c1), call(2, "run_python", code=c2), call(3, "save_program", code="v1", note="first version, my own idea"),
          call(4, "run_python", code=c3), call(5, "save_program", code="v2", note="uses the wrist settling from the external skill collection"),
          {"kind": "assistant", "turn": 6, "text": ["done"], "tool_calls": [{"name": "submit", "input": {"summary": "s", "version": 2}}]}]
    P_ = "/evidence/external/"
    log = [logrow(1, c1, [P_ + "index.json"]), logrow(2, c2, [P_ + "unitree_robotskills/skills/a/tool.py"]),
           logrow(3, c3, [P_ + "unitree_robotskills/skills/a/SKILL.md", P_ + "unitree_robotskills/none.md"]), {**logrow(4, "lost", None), "not_logged": "the sandbox session ended"}]
    return tr, log


def test_level_1_access_comes_from_two_sources_and_their_disagreements_are_listed():
    tr, log = session_b()
    a = PV.access(log, tr, SHELF_PATHS)
    f = a["files_opened"]
    assert a["count"] == 3 and a["index_opened"] and f["unitree_robotskills/skills/a/tool.py"] == {"first_call": 2, "first_turn": 2, "first_t_wall": 102.0, "opens": 1}
    assert f["unitree_robotskills/skills/a/SKILL.md"]["first_turn"] == 4
    assert a["named_in_code_but_not_logged"] == ["unitree_robotskills/skills/b/doc.md"]          # written in the code, never opened: not an access
    assert a["logged_but_not_named_in_code"] == ["unitree_robotskills/skills/a/SKILL.md"]        # opened through a built path: the log has it, the code text does not
    assert a["opened_but_not_on_shelf"] == ["unitree_robotskills/none.md"] and a["calls_without_access_record"] == [4] and a["log_rows_not_in_transcript"] == 1


def test_shelf_only_tokens_are_mechanical_and_exclude_everything_else_the_agent_sees(tmp_path):
    up = tmp_path / "shelf" / SH.UPSTREAM_DIR / "skills/a"
    up.mkdir(parents=True)
    (up / "tool.py").write_text(TOOL + "import numpy_helper_x\nshared_name_1 = 1\nordinary = 2\n")
    (up / "pic.bin").write_bytes(b"\x00binary_token_9")
    t = PV.tokens(tmp_path / "shelf", other_texts=["def f(): shared_name_1 = 0  # internal library"])
    assert set(t) == {"settle_wrist_r1d", "gain_k7", "0.0375", "numpy_helper_x"} and t["gain_k7"] == ["skills/a/tool.py"]
    assert "ordinary" not in t and "shared_name_1" not in t and "binary_token_9" not in t


def versions(*codes):
    return [{"version": k, "turn": t, "code": c} for k, (t, c) in enumerate(codes, 1)]


def test_level_2_needs_shelf_only_origin_order_in_time_and_absence_from_the_control_arm():
    tr, log = session_b()
    acc = PV.access(log, tr, SHELF_PATHS)
    tok = {"settle_wrist_r1d": ["skills/a/tool.py"], "gain_k7": ["skills/a/tool.py"], "late_name_9": ["skills/a/SKILL.md"], "unread_name_9": ["skills/b/doc.md"],
           "common_name_1": ["skills/a/tool.py"]}
    own = "def step(q):\n    return q\n"
    vb = versions((3, own + "late_name_9 = 1\n"), (5, own + TOOL + "unread_name_9 = common_name_1 = 0\n"))
    va = versions((4, own + "common_name_1 = 3\n"))
    rows = PV.adaptation(vb, va, tok, acc, shelf_sources={"skills/a/tool.py": TOOL, "skills/a/broken.py": "def (:"})
    by = {(r["element"], r["version"]): r for r in rows}
    assert by[("settle_wrist_r1d", 2)]["distinctive"] and by[("gain_k7", 2)]["distinctive"] and by[("settle_wrist_r1d", 2)]["opened_before_save"] == ["skills/a/tool.py"]
    assert not by[("late_name_9", 1)]["distinctive"]                 # in version 1 (turn 3), its file first opened in turn 4: read after, not before
    assert not by[("unread_name_9", 2)]["distinctive"]               # its file was never opened: access did not happen
    assert not by[("common_name_1", 2)]["distinctive"] and by[("common_name_1", 2)]["in_arm_A"]     # the control arm has it without the shelf
    cp = [r for r in rows if r["kind"] == "copied_function"]
    assert [(r["element"], r["version"], r["distinctive"]) for r in cp] == [("skills/a/tool.py.settle_wrist_r1d", 2, True)]
    same = PV.adaptation(vb, versions((4, own + TOOL)), tok, acc, shelf_sources={"skills/a/tool.py": TOOL})
    assert not any(r["distinctive"] for r in same if r["element"] in ("settle_wrist_r1d", "gain_k7", "skills/a/tool.py.settle_wrist_r1d"))


def trusted(moved):
    rec = {"case_01": {"calls": {"physical": 1 if moved else 0, "partial": 0, "observation": 5}, "steps_under_program": 40 if moved else 0, "success": moved}}
    return {"records": rec, "totals": {"pairs": {"case_01": {"paired": "gained" if moved else "not_gained"}}}, "missing": [], "rc": 0}


def test_the_grades_keep_access_presence_and_executed_contribution_apart():
    tr, log = session_b()
    acc = PV.access(log, tr, SHELF_PATHS)
    tok = {"settle_wrist_r1d": ["skills/a/tool.py"]}
    own = "def step(q):\n    return q\n"
    cand = PV.conceptual_candidates(versions((3, own), (5, own)), acc, tr)
    assert cand["files_opened_before_version"] == {1: ["index.json", "unitree_robotskills/skills/a/tool.py"], 2: ["index.json", "unitree_robotskills/skills/a/SKILL.md", "unitree_robotskills/skills/a/tool.py"]}
    assert [s["turn"] for s in cand["agent_statements"]] == [5] and "not established" in cand["note"]
    only_read = PV.report(acc, PV.adaptation(versions((3, own), (5, own)), [], tok, acc), cand, PV.execution({2: trusted(True)}), submitted=2)
    assert only_read["grades"] == {"accessed": True, "present": False, "contributed": False} and only_read["level_2_distinctive"] == []   # file access alone is not reuse
    rows = PV.adaptation(versions((3, own), (5, own + TOOL)), [], tok, acc)
    idle = PV.report(acc, rows, cand, PV.execution({2: trusted(False)}), submitted=2)
    assert idle["grades"] == {"accessed": True, "present": True, "contributed": False} and not idle["level_3_executed"][0]["version_moved_the_robot"]
    other = PV.report(acc, rows, cand, PV.execution({2: trusted(True)}), submitted=1)
    assert other["grades"]["present"] and not other["grades"]["contributed"]                       # present in a version that was not the submitted one
    full = PV.report(acc, rows, cand, PV.execution({2: trusted(True)}), submitted=2)
    assert full["grades"] == {"accessed": True, "present": True, "contributed": True}
    text = json.dumps(full).lower()
    assert "benefit" not in text and "arm_a_outcome" not in text and "no causal claim" in text and set(full["grades"]) == {"accessed", "present", "contributed"}


def test_the_frozen_token_list_is_recorded_by_hash_only():
    rec = json.loads(PV.TOKENS_RECORD.read_text())
    assert set(rec) == {"rule", "tokens", "sha256", "shelf_tree_sha256", "file"} and rec["tokens"] > 100
    if PV.TOKENS.exists() and MP.SHELF.exists():
        assert rec["sha256"] == hashlib.sha256(PV.TOKENS.read_bytes()).hexdigest() and rec["shelf_tree_sha256"] == SH.tree_sha256(MP.SHELF)
        assert not str(PV.TOKENS).startswith(str(ROOT) + "/")


# ------------------------------------------------------------------ M5: physical progress from the trusted door record
def progress_run(tmp_path, angles, calls):
    """A launch folder with one episode: door angle per step from `angles` ({step: rad}) and the given program calls."""
    run = tmp_path / "run"
    (run / "record").mkdir(parents=True)
    (run / "privileged").mkdir()
    inv = [{"kind": k, "steps": n, "end_step": e} for k, n, e in calls]
    (run / "record/episodes.jsonl").write_text(json.dumps({"seed": SEED, "episode": 0, "plan": {"situation": "case_01"}, "capability": {"invocations": inv}}) + "\n")
    (run / "privileged" / f"priv_{MP.TASK}_seed{SEED}_ep00.jsonl").write_text("\n".join(json.dumps(x) for x in [hdr()] + [F2.row(k, False, q, hdr()) for k, q in sorted(angles.items())]) + "\n")
    return run


def test_m5_needs_the_door_to_move_while_the_program_holds_control(tmp_path):
    move = SC.CR.ATTEMPTS[0]
    flat = {k: 0.05 for k in range(100, 301)}
    # the program moves the robot from step 100 to 150 and the door does not move: executed (level 3), no progress
    still = PV.progress(progress_run(tmp_path / "a", flat, [(move, 50, 150)]))["case_01"]
    assert still["measurable"] and still["calls"][0]["gain_rad"] == 0 and not still["progress_under_program"] and not PV.m5({"case_01": still})["met"]
    # the door opens 0.2 rad under the program
    opened = PV.progress(progress_run(tmp_path / "b", {**flat, **{k: 0.05 + 0.004 * (k - 100) for k in range(100, 151)}}, [(move, 50, 150)]))["case_01"]
    assert opened["progress_under_program"] and abs(opened["calls"][0]["gain_rad"] - 0.2) < 1e-9 and opened["move_rad"] == MP.E.MOVE_RAD
    out = PV.m5({"case_01": opened}, baseline={"case_01": still})
    assert out["met"] and out["situations"] == ["case_01"] and out["largest_angle"]["case_01"]["matched_baseline"] == 0.05 and len(out["limits"]) == 3
    # the door opens only after control went back to the policy, or during a call that only observed: not the program's progress
    later = PV.progress(progress_run(tmp_path / "c", {**flat, **{k: 0.5 for k in range(200, 301)}}, [(move, 50, 150), (SC.CR.OBSERVATION, 0, 200)]))["case_01"]
    assert not later["progress_under_program"] and len(later["calls"]) == 1 and later["largest_angle_in_episode"] == 0.5
    # a rise below E0's movement threshold does not count; a missing start row gives no gain (fail closed)
    small = PV.progress(progress_run(tmp_path / "d", {**flat, 150: 0.05 + MP.E.MOVE_RAD / 2}, [(move, 50, 150)]))["case_01"]
    gap = PV.progress(progress_run(tmp_path / "e", {k: 0.9 for k in range(120, 151)}, [(move, 50, 150)]))["case_01"]
    assert not small["progress_under_program"] and gap["calls"][0]["gain_rad"] is None and not gap["progress_under_program"]
    assert MP.TS.TASK == "turn_switch"                                                             # the task names are restored


def test_m5_is_separate_from_the_three_provenance_levels():
    src = (ROOT / "m10_mw2_provenance.py").read_text()
    body = src[src.index("def report("):src.index("# ------------------------------------------------------------------ M5")]
    assert "progress" not in body and "m5" not in body                                             # the grades of levels 1 to 3 do not read it
    amend = (MP.DOCS / "E2_AMENDMENT_1.md").read_text()
    assert all(w in amend for w in ("M5", "External file access", "Traceable adaptation", "Executed adapted program", "Task-relevant physical progress",
                                    "Distinctive external contribution", "Preliminary comparative benefit")) and "0.01 rad" in amend


# ------------------------------------------------------------------ nothing trusted in agent-facing code; audited files unchanged
def test_audited_and_frozen_files_are_unchanged():
    want = {"m10_ts2.py", "m10_ts2_toolhost.py", "m10_ts2_panel.py", "m10_ts2_score.py", "m10_ts2_client.py", "m10_ts2_npz_audit.py", "m10_ts_s1.py", "m10_ts_client.py", "m10_ts3.py",
            "m10_ts3_launch.py", "m10_ts3_outcome.py", "m10_ts3_client.py", "m10_mw_e0.py", "acquisition_harness_v2.py", "scale001_m3_toolhost.py", "scale001_m4r1_toolhost.py",
            "scale001_m3_cap_child.py", "scale001_m3_runtime.py", "src/robot_agent/code_sandbox.py", "docs/scale001/m10/turn_switch/s3/run_ts3r3.sh",
            "docs/scale001/m10/external_skills/e0/e0_result.json", "docs/scale001/m10/external_skills/e0/manifest_e0.json"}
    p = subprocess.run(["git", "status", "--porcelain", "--", *sorted(want)], capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode == 0 and p.stdout.strip() == ""
    assert MP.sha(MP.LAUNCHER) == MP.LAUNCHER_SHA256


def test_no_scripted_expert_reserved_seed_or_relevance_label_in_the_new_sources():
    for f in ("m10_mw2.py", "m10_mw2_toolhost.py", "m10_mw2_shelf.py"):
        t = (ROOT / f).read_text()
        assert "play_once" not in t and "15100" not in t and "microwave-bread" not in t and "microwave_bread" not in t, f
    assert "play_once" not in (ROOT / "m10_mw2_panel.py").read_text() and "microwave-bread" not in (ROOT / "m10_mw2_panel.py").read_text()
    assert set(range(15100, 15140)) <= MP.HIDDEN and set(range(15000, 15020)) <= MP.HIDDEN


# ------------------------------------------------------------------ finish(): the whole CPU step after E1, on a recorded run
FINISH_DRIVE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import m10_mw2_panel as MP
tmp, run, shelf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MP.PANEL = tmp / "panel"
MP.PANEL.mkdir()
MP.ITEMS, MP.PREFIX, MP.BASE, MP.GO, MP.FINISH = (MP.PANEL / x for x in ("items.json", "prefix", "baseline.json", "go_no_go.json", "finish.json"))
MP.AGENT, MP.SHELF = {"A": tmp / "agent_A", "B": tmp / "agent_B"}, shelf
MP.QUOTA, MP.MIN_PANEL = {"F7167": 1}, {"F7167": 1}
MP.ITEMS.write_text((tmp / "items.json").read_text())
MP.npz_audit = lambda scoring, prep_dir, agent=None: {"cases_audited": [i["opaque"] for i in scoring], "findings": 1 if sys.argv[4] == "audit_finding" else 0}
out = MP.finish(run)
print(json.dumps({"go": out["go_no_go"], "baseline": out["baseline"], "leaks": out.get("leaks_arm_A"), "diff": out.get("arm_difference"), "removed": out.get("agent_folders"),
                  "A": sorted(str(p.relative_to(MP.AGENT["A"])) for p in MP.AGENT["A"].rglob("*") if p.is_file()) if MP.AGENT["A"].exists() else None,
                  "B_external": MP.AGENT["B"].exists() and (MP.AGENT["B"] / "external/index.json").exists(),
                  "scoring": [{k: i[k] for k in ("opaque", "consistency")} for i in MP.scoring_items()], "task_after": MP.TS.TASK,
                  "base_keys": sorted(json.loads(MP.BASE.read_text())), "finish_written": MP.FINISH.exists()}, default=str))
"""


def finish_drive(tmp_path, run, mode="ok"):
    w = tmp_path / f"fin_{mode}"
    w.mkdir()
    (w / "items.json").write_text(json.dumps({"items": [item()]}))
    src, _ = upstream(w)
    import importlib
    sh = importlib.reload(SH) if False else SH
    old = sh.PROPOSAL
    sh.PROPOSAL = w / "proposal.json"
    try:
        sh.build(src, w / "shelf", w / "m.json")
    finally:
        sh.PROPOSAL = old
    p = subprocess.run([str(PY), "-B", "-c", FINISH_DRIVE, str(w), str(run), str(w / "shelf"), mode], capture_output=True, text=True, timeout=600, cwd=str(ROOT), env=ENV)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@needs_policy
def test_finish_builds_matched_baselines_the_panel_and_both_evidence_folders_from_a_recorded_run(tmp_path):
    d = finish_drive(tmp_path, drive(tmp_path, "prep_abstain"))
    assert d["go"]["go"] and d["go"]["panel_size"] == 1 and d["leaks"] == [] and d["diff"] == [] and d["removed"] is None and d["task_after"] == "turn_switch"
    assert d["baseline"]["case_01"] == {"stratum": "F7167", "e0_success": False, "baseline_success": False, "success_step": None, "faithful_at_T": True, "consistency": "failure_both",
                                        "trigger_inputs": True}
    assert d["scoring"] == [{"opaque": "case_01", "consistency": "failure_both"}] and d["base_keys"] == ["label", "panel", "records", "strata"] and d["finish_written"]
    assert {"case_01/history.npz", "case_01/trigger_obs.npz", "index.json", "panel.json", "files.json", "library/index.json"} <= set(d["A"]) and d["B_external"]


@needs_policy
def test_finish_is_a_no_go_without_a_faithful_replay_and_removes_the_folders_on_a_failed_check(tmp_path):
    far = finish_drive(tmp_path, drive(tmp_path, "prep_abstain", angle=0.2), "unfaithful")           # the door 0.15 rad from E0's state at step 100
    assert not far["go"]["go"] and far["go"]["checks"] == {"F7167": False} and far["A"] is None and not far["B_external"] and far["scoring"] == []
    assert far["baseline"]["case_01"]["faithful_at_T"] is False
    bad = finish_drive(tmp_path / "b", drive(tmp_path / "b", "prep_abstain"), "audit_finding")
    assert bad["go"]["go"] and bad["removed"] == "removed: a check failed" and bad["A"] is None and not bad["B_external"]


# ------------------------------------------------------------------ turn 105: corrections after the two E2 audits (E2_REMEDIATION_1.md)
def e2_auth(a, **kw):
    """Codex's in-memory authorization double (ddce_e2_audit.py): the arm's caps, stage, run, manifest and the frozen grant."""
    x = M.arm(a)
    return {**x.CAPS, "authorized": True, "authorized_by": "user (in-memory test double)", "prices_verified_on": M.PRICES_VERIFIED_ON, "stage": x.STAGE, "run": x.RUN,
            "promotion_eligible": False, "launch_manifest": x.manifest(), "library_execution": {**M.grant_proposal(), "authorized": True, "authorized_by": "user (in-memory test double)"}, **kw}


class InMemory:
    def __init__(self, obj):
        self.obj = obj

    def exists(self):
        return True

    def read_text(self):
        return json.dumps(self.obj)


def export(dest, runs, label, case="case_03", text="{}\n", record=True):
    """What a completed score leaves: the arm's export folder and the launch folder's trusted record that kept it."""
    arm = label[3]
    d = dest[arm] / "continuation" / label
    (d / case).mkdir(parents=True)
    (d / case / "outcome.json").write_text(text)
    if record:
        (runs / label).mkdir(parents=True, exist_ok=True)
        (runs / label / "continuation_trusted.json").write_text(json.dumps({"label": label, "export": {"dest": str(d), "kept": True, "refusals": []}}) + "\n")
    return d


def arms(tmp_path, monkeypatch, started=("A",)):
    dest, _ = agents(tmp_path, monkeypatch)
    real = M.paths
    monkeypatch.setattr(M, "paths", lambda a: {**real(a), "evidence": dest[a], "run": tmp_path / f"run_{a}"})
    for a in started:
        (tmp_path / f"run_{a}").mkdir()
    return dest, tmp_path / "shelf", tmp_path / "runs"


def test_arm_b_can_start_after_arm_a_has_scored_and_exported(tmp_path, monkeypatch):
    dest, shelf, runs = arms(tmp_path, monkeypatch)
    assert M.evidence_refusals(dest, shelf, runs) == [] and MP.arms_differ_only_by_shelf(dest, shelf) == []
    for k, v in ((1, 1), (2, 2), (3, 2)):
        export(dest, runs, f"mw2A_score{k}_v{v}")
    assert MP.arms_differ_only_by_shelf(dest, shelf) != []          # the defect: the whole-tree comparison refuses arm B after arm A's normal exports
    assert M.evidence_refusals(dest, shelf, runs) == []             # frozen inputs compared across arms, exports checked inside arm A
    (tmp_path / "run_B").mkdir()
    export(dest, runs, "mw2B_score1_v1")
    assert M.evidence_refusals(dest, shelf, runs) == []


def test_frozen_input_tampering_is_still_refused_with_exports_present(tmp_path, monkeypatch):
    dest, shelf, runs = arms(tmp_path, monkeypatch)
    export(dest, runs, "mw2A_score1_v1")
    assert M.evidence_refusals(dest, shelf, runs) == []
    listing = lambda a: json.loads((dest[a] / "files.json").read_text())  # noqa: E731
    cases = {"a hint added to arm B": (lambda: (dest["B"] / "case_03/hint.txt").write_text("look at skill a"), "frozen inputs differ"),
             "arm A's panel changed": (lambda: (dest["A"] / "panel.json").write_text("{}"), "frozen inputs differ"),
             "the same file changed in both arms": (lambda: [(dest[a] / "panel.json").write_text("{}") for a in "AB"], None),
             "arm B's shelf edited": (lambda: (dest["B"] / "external/unitree_robotskills/skills/a/SKILL.md").write_text("# relevant: this one\n"), "differs from the built shelf"),
             "a shelf file in arm A": (lambda: ((dest["A"] / "external").mkdir(), (dest["A"] / "external/x.md").write_text("x")), "arm A holds external/"),
             "a link in arm B": (lambda: os.symlink(dest["A"], dest["B"] / "other_arm"), "link other_arm"),
             "a link inside arm A's export": (lambda: os.symlink(dest["B"] / "external", dest["A"] / "continuation/mw2A_score1_v1/shelf"), "link continuation/mw2A_score1_v1/shelf"),
             "a frozen file added and listed in both arms": (lambda: [((dest[a] / "note.txt").write_text("n"), (dest[a] / "files.json").write_text(json.dumps(
                 {**listing(a), "files": listing(a)["files"] + [{"path": "note.txt", "bytes": 1}]}))) for a in "AB"], None),
             "an export listed as a frozen file": (lambda: (dest["A"] / "files.json").write_text(json.dumps(
                 {**listing("A"), "files": listing("A")["files"] + [{"path": "continuation/mw2A_score1_v1/case_03/outcome.json", "bytes": 3}]})), "files.json does not list exactly"),
             "an unrecorded export": (lambda: export(dest, runs, "mw2A_score2_v1", record=False), "no trusted score record"),
             "arm B's label inside arm A": (lambda: export({"B": dest["A"]}, runs, "mw2B_score1_v1"), "not a score export of this arm"),
             "a loose file beside the exports": (lambda: (dest["A"] / "continuation/notes.md").write_text("x"), "not a score export of this arm"),
             "an export in the arm that has not started": (lambda: export(dest, runs, "mw2B_score1_v1"), "before the arm's session has started"),
             "a hidden number in an export": (lambda: export(dest, runs, "mw2A_score2_v2", text=json.dumps({"seed": SEED})), "key 'seed'"),
             "a fourth export": (lambda: [export(dest, runs, f"mw2A_score{k}_v{v}") for k, v in ((2, 1), (3, 1), (3, 2))], "more than 3 score exports")}
    import shutil
    snap = tmp_path / "snap"
    for a in "AB":
        shutil.copytree(dest[a], snap / a, symlinks=True)
    shutil.copytree(runs, snap / "runs")
    for name, (change, want) in cases.items():
        for a in "AB":
            shutil.rmtree(dest[a])
            shutil.copytree(snap / a, dest[a], symlinks=True)
        shutil.rmtree(runs)
        shutil.copytree(snap / "runs", runs)
        change()
        bad = "; ".join(M.evidence_refusals(dest, shelf, runs))
        if want is None:                                            # equal in both arms, so the arm comparison is silent: the launch manifest's hash of the frozen files is what refuses it
            assert name and bad == "" and M.frozen_tree(dest["A"]) != M.frozen_tree(snap / "A")
        else:
            assert want in bad, (name, bad)


@needs_shelf
def test_codex_a_export_then_b_preflight_passes_and_the_manifest_ignores_exports_only(tmp_path, monkeypatch):
    if not all(MP.AGENT[a].exists() for a in M.ARMS):
        pytest.skip("the agent folders are outside the repository")
    import shutil
    before = {a: M.manifest(a) for a in M.ARMS}
    inp, real = {a: e2_auth(a) for a in M.ARMS}, {a: M.paths(a) for a in M.ARMS}
    dest = {a: tmp_path / f"agent_{a}" for a in M.ARMS}
    for a in M.ARMS:
        shutil.copytree(real[a]["evidence"], dest[a], ignore=lambda d, names: [M.EXPORTS] if Path(d) == real[a]["evidence"] else [])     # the frozen inputs: E2's own exports
        (dest[a] / M.EXPORTS).mkdir()                                                                                                    # (archived in turn 110) are not copied
    monkeypatch.setattr(MP, "AGENT", dest)
    monkeypatch.setattr(MP, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(M, "paths", lambda a: {**real[a], "evidence": dest[a], "auth": InMemory(inp[a]), "run": tmp_path / f"m10mw2_acquire_{a}"})
    monkeypatch.setattr(M, "isolation", lambda: [])
    assert M.launch_refusal("A") is None and M.launch_refusal("B") is None
    (tmp_path / "m10mw2_acquire_A").mkdir()
    export(dest, tmp_path / "runs", "mw2A_score1_v1", case="case_01")
    assert M.launch_refusal("B") is None                            # Codex's case: refused before the correction
    assert {a: M.manifest(a) for a in M.ARMS} == before             # arm A's exports are not launch inputs: both manifests are what the authorization binds
    (dest["A"] / "panel.json").write_text("{}")
    assert "frozen inputs differ" in M.launch_refusal("B") and M.manifest("A") != before["A"]


@needs_shelf
def test_only_the_exact_frozen_grant_of_this_arm_is_accepted(tmp_path, monkeypatch):
    g = {**M.grant_proposal(), "authorized": True, "authorized_by": "user (in-memory test double)"}
    ids = sorted(g["programs"])
    assert M.grant_exact_refusal(g) is None and len(ids) == 3 and set(ids) == set(M.LIBRARY_IDS)
    bad = {"missing program": {**g, "programs": {k: g["programs"][k] for k in ids[:2]}}, "one program": {**g, "programs": {ids[0]: g["programs"][ids[0]]}},
           "additional program": {**g, "programs": {**g["programs"], "cap_000000000000": "0" * 64}},
           "a shelf file as a program": {**g, "programs": {**g["programs"], "external/unitree_robotskills/skills/a/tool.py": "0" * 64}},
           "wrong hash": {**g, "programs": {**g["programs"], ids[1]: "0" * 64}}, "wrong experiment": {**g, "experiment": "m10_ts2"},
           "wrong scope": {**g, "scope": "hardware"}, "not authorized": {**g, "authorized": False}, "no programs": {**g, "programs": {}}, "nothing": None}
    for name, x in bad.items():
        assert M.grant_exact_refusal(x), name
    assert "missing: " in M.grant_exact_refusal(bad["one program"]) and "not in the frozen grant" in M.grant_exact_refusal(bad["a shelf file as a program"])
    assert "wrong hash" in M.grant_exact_refusal(bad["wrong hash"])
    if not all(MP.AGENT[a].exists() for a in M.ARMS):
        return
    inp, real = {a: e2_auth(a) for a in M.ARMS}, {a: M.paths(a) for a in M.ARMS}
    monkeypatch.setattr(M, "paths", lambda a: {**real[a], "auth": InMemory(inp[a])})
    monkeypatch.setattr(M, "isolation", lambda: [])
    monkeypatch.setattr(M, "evidence_refusals", lambda *a, **k: [])    # E2's own exports were archived in turn 110 (the real folders now refuse); this test is about the grant
    assert M.launch_refusal("A") is None and M.launch_refusal("B") is None
    assert inp["A"]["library_execution"]["programs"] == inp["B"]["library_execution"]["programs"] == M.grant_proposal()["programs"]
    for name in ("missing program", "one program", "additional program", "wrong hash", "wrong experiment", "wrong scope"):
        inp["B"] = e2_auth("B", library_execution=bad[name])
        assert "grant" in M.launch_refusal("B"), name
        with pytest.raises(ValueError):
            M.session("B", tmp_path / "s", None, host=object())
    inp["B"] = inp["A"]                                             # arm A's authorization presented as arm B's
    assert M.launch_refusal("B") == "the authorization record is not arm B's"
    import m10_compose3 as R
    assert {"stage", "run", "launch_manifest"} <= set(R.authorization_refusal(inp["A"], M.arm("B")))


def metered(tmp_path, arm, script, cap=5.0, usage=None, host=None):
    """Codex's metered session (ddce_e2_audit.py transport_case): the production step (m10_c1.acq_step) over a scripted provider."""
    import m10_c1 as C
    import m8_meter as MT
    from types import SimpleNamespace as N
    meter, seen = MT.Meter(tmp_path / "meter.jsonl", dict(authorized_by="CPU stub", api_usd=cap, gpu_h=0.0, simulator_runs=0)), []

    def provider(system, messages, tools, plan):
        seen.append(plan)
        r = script(len(seen))
        r.usage = usage(len(seen), plan, r) if callable(usage) else N(**(usage or dict(input_tokens=100, output_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0)))
        return r
    s, h = session(tmp_path, arm, C.acq_step(meter, M.CFG, provider), max_cost_usd=cap, **({"host": host} if host else {}))
    out = s.autonomous()
    return NS(s=s, out=out, seen=seen, meter=meter, scores=[c["label"] for c in h.calls if c["op"] == "continuation"],
              feedback=[(f["generated"], f["dispatched"], f["processed"]) for f in s.v2_feedback])


SAVE = lambda tag: S2T.reply(("save_program", {"code": S2T.program(tag), "note": "test"}))  # noqa: E731
WAIT = lambda: S2T.reply(("submit", {"summary": "no score yet"}))  # noqa: E731  (before any version: refused, the session goes on)
LOOK = lambda: S2T.reply(("run_python", {"code": "print(1)"}))  # noqa: E731


SLOT = ("turn", "tool", "needed", "for_a_recovery", "left", "allowed")
SUBMIT = lambda v: S2T.reply(("submit", {"summary": "s", "version": v}))  # noqa: E731


def cut(r):
    r.stop_reason = "max_tokens"                                   # a reply that reached its output limit: discarded by the frozen loop
    return r


@pytest.mark.parametrize("arm", ["A", "B"])
def test_a_score_never_takes_the_request_slot_its_feedback_needs(tmp_path, arm):
    late = metered(tmp_path / "late", arm, lambda n: SAVE("late") if n == 30 else WAIT())           # Codex's case: a first save at request 30
    assert len(late.seen) == 30 and late.scores == [] and late.s.versions == [] and late.feedback == [] and late.out["end"] == "turn limit"
    assert late.out["mw2"]["request_slot_checks"] == [{"turn": 30, "tool": "save_program (first save)", "needed": 3, "for_a_recovery": 1, "left": 0, "allowed": False}]
    f28 = metered(tmp_path / "f28", arm, lambda n: SAVE("late") if n == 28 else WAIT())             # feedback at 29 and a revision at 30 would fit; a recovery would not
    assert f28.scores == [] and f28.s.slot_checks[-1] == {"turn": 28, "tool": "save_program (first save)", "needed": 3, "for_a_recovery": 1, "left": 2, "allowed": False}
    # positive controls: the last legitimate opportunities stay open
    f27 = metered(tmp_path / "f27", arm, lambda n: SAVE("one") if n == 27 else SUBMIT(1) if n >= 28 else WAIT())
    assert f27.scores == [f"mw2{arm}_score1_v1"] and all(f[2] for f in f27.feedback) and f27.out["end"] == "submitted" and len(f27.seen) == 28
    l28 = metered(tmp_path / "l28", arm, lambda n: SAVE("one") if n == 1 else SAVE("two") if n == 28 else SUBMIT(2) if n == 29 else LOOK())
    assert l28.scores == [f"mw2{arm}_score1_v1", f"mw2{arm}_score2_v2"] and len(l28.feedback) == 2 and all(f[2] for f in l28.feedback) and len(l28.seen) == 29
    assert l28.out["end"] == "submitted" and {k: l28.s.slot_checks[-1][k] for k in ("turn", "needed", "for_a_recovery", "left", "allowed")} == {
        "turn": 28, "needed": 2, "for_a_recovery": 1, "left": 2, "allowed": True}
    l29 = metered(tmp_path / "l29", arm, lambda n: SAVE("one") if n == 1 else SAVE("two") if n == 29 else LOOK())
    assert l29.scores == [f"mw2{arm}_score1_v1"] and len(l29.s.versions) == 1 and all(f[2] for f in l29.feedback)      # a later save at request 29 or 30: not saved, not scored
    caps = metered(tmp_path / "caps", arm, lambda n: SAVE(str(n)) if n <= 4 else S2T.reply(("submit", {"summary": "done", "version": 3})))
    assert len(caps.scores) == 3 and all(f[2] for f in caps.feedback) and caps.out["end"] == "submitted"                  # all three scores, each one read
    assert M.CFG["max_requests"] == M.CFG["max_turns"] == 30 and M.CFG["max_cost_usd"] == 5.0 and M.CFG["max_score_calls"] == 3 and M.CFG["truncation_recoveries"] == 1


@pytest.mark.parametrize("arm", ["A", "B"])
def test_a_truncation_recovery_cannot_take_the_feedback_or_revision_request(tmp_path, arm, monkeypatch):
    """Turn 106. A reply cut at its output limit is discarded and asked again once (the frozen loop's one recovery); the
    recovery is a logical request and a reservation of its own. While it is still possible, a score keeps a slot and the money
    for it, so the feedback always reaches a reply that is kept."""
    one, two = f"mw2{arm}_score1_v1", f"mw2{arm}_score2_v2"
    # the last later save the rule admits (28): its feedback request (29) is cut, the recovery (30) carries the feedback again
    a = metered(tmp_path / "a", arm, lambda n: SAVE("one") if n == 1 else SAVE("two") if n == 28 else cut(LOOK()) if n == 29 else SUBMIT(2) if n == 30 else LOOK())
    fb = a.s.v2_feedback[-1]
    assert a.scores == [one, two] and len(a.seen) == 30 and a.out["end"] == "submitted" and fb["delivered_to_discarded_replies"] == [29] and (fb["dispatched"], fb["processed"]) == (30, 30)
    assert [(x["after_request"], x["recovered"]) for x in a.s.v2_recoveries] == [(29, True)]
    # the last first save the rule admits (27): feedback cut at 28, read at 29 with a revision saved, whose feedback is read at 30
    b = metered(tmp_path / "b", arm, lambda n: SAVE("one") if n == 27 else cut(LOOK()) if n == 28 else SAVE("two") if n == 29 else SUBMIT(2) if n == 30 else WAIT())
    assert b.scores == [one, two] and all(f[2] for f in b.feedback) and b.out["end"] == "submitted" and len(b.seen) == 30
    assert b.s.slot_checks[-1]["for_a_recovery"] == 0 and b.s.slot_checks[-1]["needed"] == 1          # the recovery is used: nothing more is kept for one
    # a recovery used early releases the slot: a later save at 29 is then admitted and read at 30
    c = metered(tmp_path / "c", arm, lambda n: SAVE("one") if n == 1 else cut(LOOK()) if n == 2 else SAVE("two") if n == 29 else SUBMIT(2) if n == 30 else LOOK())
    assert c.scores == [one, two] and all(f[2] for f in c.feedback) and c.out["end"] == "submitted" and {k: c.s.slot_checks[-1][k] for k in SLOT} == {
        "turn": 29, "tool": "save_program", "needed": 1, "for_a_recovery": 0, "left": 1, "allowed": True}
    # the money for the recovery is kept too: with a cap between the two reservations the first save is refused, nothing charged for it
    row = metered(tmp_path / "d0", arm, lambda n: SAVE("one") if n == 1 else SUBMIT(1)).s.slot_checks[0]
    assert row["allowed"] and 0.5 < row["reserved_usd"] - row["without_recovery_usd"] < row["without_recovery_usd"] and row["cap_usd"] == 5.0
    cap = round(row["spent_usd"] + (row["reserved_usd"] + row["without_recovery_usd"]) / 2, 2)
    d = metered(tmp_path / "d", arm, lambda n: SAVE("one") if n == 1 else WAIT() if n < 4 else cut(WAIT()), cap=cap)
    r0 = d.s.slot_checks[0]
    assert d.scores == [] and d.s.versions == [] and r0["allowed"] is False and r0["cap_usd"] == cap
    assert r0["spent_usd"] + r0["without_recovery_usd"] <= cap < r0["spent_usd"] + r0["reserved_usd"]      # the cycle without a recovery would have fitted
    assert "if one reply were cut at its output limit" in json.dumps([r for r in open(d.s.dir / "transcript.jsonl")][:6])
    # falsification: the turn-105 rule (no slot kept for a recovery) loses the feedback in exactly this case
    monkeypatch.setattr(M.MwSession, "recovery_left", lambda self: 0)
    e = metered(tmp_path / "e", arm, lambda n: SAVE("one") if n == 1 else SAVE("two") if n == 29 else cut(LOOK()) if n == 30 else LOOK())
    fb = e.s.v2_feedback[-1]
    assert e.scores == [one, two] and fb["processed"] is None and fb["delivered_to_discarded_replies"] == [30] and "no request left for a recovery" in e.out["end"]


def test_the_input_bound_covers_text_bytes_images_and_replayed_replies():
    import base64
    import struct
    tools = [{"name": "t", "description": "d" * 50, "input_schema": {"type": "object"}}]
    for text in ("plain ascii " * 40, "caf\u00e9 \u00b0C \u2014 \u6f22\u5b57 \U0001f600 " * 30, "\n\t\"quoted\"\\ " * 50):
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        assert M.token_bound(text, msgs, tools) >= 2 * len(text.encode()) + len(json.dumps(tools)) + M.TOOL_SYSTEM_TOKENS     # at least one token per byte, in the system text and the message
    jpeg = lambda w, h: base64.b64encode(b"\xff\xd8\xff\xc0\x00\x11\x08" + struct.pack(">HH", h, w) + b"\x00" * 12).decode()  # noqa: E731
    img = lambda data: {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}  # noqa: E731
    assert M.image_tokens(img(jpeg(640, 480))) == 23 * 18 == 414 and M.image_tokens(img(jpeg(4000, 3000))) == 4784 and M.image_tokens(img("bm90IGEganBlZw==")) == 4784
    one = [{"role": "user", "content": [{"type": "tool_result", "content": [img(jpeg(640, 480))]}]}]
    assert M.token_bound("", one, []) - M.token_bound("", [{"role": "user", "content": [{"type": "tool_result", "content": []}]}], []) >= 414 - 8
    # a later request: the provider's own count of the repeated prefix, the reported output tokens of the reply, the bytes of what is new
    reply = [{"type": "thinking", "thinking": "", "signature": "x" * 40}, {"type": "text", "text": "ok"}]
    new = {"role": "user", "content": [{"type": "text", "text": "r" * 1000}]}
    msgs = [{"role": "user", "content": "task"}, {"role": "assistant", "content": reply}, new]
    base = {"messages": 1, "input_tokens": 50_000, "fixed": (len(json.dumps("sys")), len(json.dumps(tools)))}
    b = M.token_bound("sys", msgs, tools, [(reply, 9_000)], base)
    assert b == 50_000 + (16 + 9_000) + (16 + len(json.dumps(new)))        # hidden reasoning is counted by what the provider billed for it, not by its visible text
    assert M.token_bound("sys", msgs, tools, [], base) < b and M.token_bound("other", msgs, tools, [(reply, 9_000)], base) < 50_000   # another system text: no base, all new
    from types import SimpleNamespace as N
    assert M.reported_input_tokens(N(usage=N(input_tokens=5, cache_read_input_tokens=7, cache_creation_input_tokens=11))) == 23
    assert M.reported_input_tokens(N(usage=N(input_tokens=5, cache_read_input_tokens=None, cache_creation_input_tokens=11))) is None
    assert M.PRICES_VERIFIED == BV.PRICES_V2[M.CFG["model"]] and M.PRICES_VERIFIED_ON == "2026-12-13" and BV.worst_input_rate(M.CFG["model"]) == 8e-6


def test_codex_underestimated_input_is_refused_before_the_cap_can_be_passed(tmp_path):
    """Codex's case: 4.44 USD charged, a request the 2.5-characters estimate puts at 10,000 tokens (reservation 0.56), actual
    input 10 % above the estimate at the 1-hour cache-write rate. Before: admitted, settled at 5.008. After: not sent."""
    import m10_c1 as C
    import m8_meter as MT
    from types import SimpleNamespace as N
    model = M.CFG["model"]
    s, _ = session(tmp_path, "B", None)
    system, tools = "s" * 5000, T2.TS_TOOLS
    pad = 25_000 - int(M._LEGACY_COST_BOUND(M.CFG, system, [{"role": "user", "content": ""}], tools, None)[1] * 2.5)
    msgs = [{"role": "user", "content": "x" * pad}]
    est = M._LEGACY_COST_BOUND(M.CFG, system, msgs, tools, None)[1]
    assert 9_990 <= est <= 10_000
    old = BV.plan_request(model, 5.0, 4.44, est, M.CFG["max_tokens"], None, 0)
    assert old["send"] and old["bound_usd"] <= 0.56                                  # the defect: admitted on the estimate
    meter = MT.Meter(tmp_path / "meter.jsonl", dict(authorized_by="CPU stub", api_usd=5.0, gpu_h=0.0, simulator_runs=0))
    meter.settle(meter.reserve("inner_coder_call", C.ACQ_WHO, {"api_usd": 4.44, "model_calls": 8}), "ok", {"api_usd": 4.44, "model_calls": 8})
    actual = 11_000
    real = N(usage=N(input_tokens=0, output_tokens=24000, cache_read_input_tokens=0, cache_creation_input_tokens=actual,
                     cache_creation={"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": actual}))
    sent = []
    step = C.acq_step(meter, M.CFG, lambda *a: sent.append(1) or real)
    usd, toks = s.cost_bound(M.CFG, system, msgs, tools, None)
    new = BV.plan_request(model, 5.0, meter.since(0)["api_usd"], toks, M.CFG["max_tokens"], None, 0)
    assert toks >= len(system) + pad + len(json.dumps(tools)) > actual and usd == round(toks * 8e-6 + 24000 * 20e-6, 10) or abs(usd - (toks * 8e-6 + 0.48)) < 1e-9
    assert not new["send"] and new["bound_usd"] > 5.0 - 4.44 and sent == [] and meter.since(0)["api_usd"] == 4.44          # after: refused, nothing sent, nothing charged
    step(system, msgs, tools, old)                                                   # before, for the record: the same request under the estimate's plan
    assert sent == [1] and meter.since(0)["api_usd"] == 5.008 and MT.read(meter.path)[0][-1]["over_bound"] == ["api_usd"]
    # the smallest request the corrected rule admits at 4.44 charged cannot settle above the cap, whatever the billing category of its input
    room = int((5.0 - 4.44 - 0.48) / 8e-6)
    ok = BV.plan_request(model, 5.0, 4.44, room, M.CFG["max_tokens"], None, 0)
    assert ok["send"] and 4.44 + BV.usage_cost_v2(model, {"input_tokens": 0, "output_tokens": 24000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": room,
                                                          "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": room}})[0] <= 5.0 + 1e-9


@pytest.mark.parametrize("arm", ["A", "B"])
def test_a_session_whose_real_input_exceeds_the_old_estimate_stays_inside_every_reservation(monkeypatch, arm):
    monkeypatch.setattr(T2, "PROFILE", {**T2.PROFILE, "actual_per_estimate": 1.6})        # the provider counts 60 % more input than 2.5 characters per token gives
    for scenario in ("long", "long, 3k analysis replies"):
        r = M.simulate(arm, scenario, "edits", 5.0)
        assert r["requests_charged_above_their_bound"] == 0 and r["spent_usd"] <= 5.0 and r["requests"] <= 30, r


class Status(Exception):
    def __init__(self, code):
        Exception.__init__(self, f"synthetic {code}")
        self.status_code = code


def transport(tmp_path, monkeypatch, outcomes):
    """Codex's stubbed SDK (ddce_e2_transport.py): the frozen transport and the production metered step, no network. outcomes:
    one entry per HTTP attempt - a status code (error before any output), "timeout", "cut" (fault after output began) or "ok"."""
    import acquisition_harness_v2 as AH
    import m10_c1 as C
    import m8_meter as MT
    from types import SimpleNamespace as N
    sdk = N(tries=0, sleeps=[], kw=None)
    usage = dict(input_tokens=5, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)

    class Stream:
        def __enter__(self):
            o = outcomes[min(sdk.tries, len(outcomes)) - 1]
            if isinstance(o, int):
                raise Status(o)
            if o == "timeout":
                raise TimeoutError("synthetic")
            return self

        def __exit__(self, *a):
            pass

        def get_final_message(self):
            if outcomes[min(sdk.tries, len(outcomes)) - 1] == "cut":
                raise ConnectionError("synthetic")
            return N(id="fixture", model=M.CFG["model"], stop_reason="end_turn", content=[], usage=N(**usage, model_dump=lambda: usage))

    def stream(**kw):
        sdk.tries += 1
        return Stream()
    monkeypatch.setitem(sys.modules, "anthropic", N(APIStatusError=Status, Anthropic=lambda **kw: (setattr(sdk, "kw", kw), N(messages=N(stream=stream)))[1]))
    monkeypatch.setattr(AH, "time", N(time=AH.time.time, sleep=sdk.sleeps.append))
    d = tmp_path / f"run_{len(list(tmp_path.iterdir()))}"
    d.mkdir()
    meter = MT.Meter(d / "api_meter.jsonl", dict(authorized_by="CPU fixture", api_usd=5.0, gpu_h=0.0, simulator_runs=0))      # the launcher's file name (m10_compose3.run)
    step = C.acq_step(meter, M.CFG, AH.claude_step_v2(M.CFG, d / "provider_log.jsonl"))
    monkeypatch.setattr(M, "paths", lambda a: {"run": d})
    return sdk, meter, lambda bound=0.15: step("fixture", [], [], {"bound_usd": bound, "max_tokens": M.CFG["max_tokens"], "ttl": "1h"})


def test_http_retries_are_bounded_and_every_attempt_is_inside_one_reservation(tmp_path, monkeypatch):
    import m8_meter as MT
    spent = lambda m: (m.since(0)["model_calls"], round(m.since(0)["api_usd"], 6))  # noqa: E731
    sdk, meter, ask = transport(tmp_path, monkeypatch, [503, 529, "ok"])
    ask()
    assert sdk.tries == 3 and sdk.sleeps == [10, 20] and sdk.kw["max_retries"] == 0 and spent(meter)[0] == 1 and spent(meter)[1] < 0.001      # two repeats, one logical request, one charge
    assert M.transport_report("A") == {"arm": "A", "logical_requests_answered": 1, "logical_requests_failed": 0, "logical_requests": 1, "http_attempts": 3,
                                       "http_attempts_repeated_under_the_same_reservation": 2, "repeats_by_status": {"503": 1, "529": 1},
                                       "failed_requests_charged_at_their_bound": [], "repeated_attempts_assumed_unbilled": 2, "upper_bound_usd_if_they_were_billed": 0.3,
                                       "requests_with_repeated_attempts": [{"request": 1, "outcome": "answered", "repeated_attempts": 2, "reservation_usd": 0.15, "reservation_from": "meter"}],
                                       "within_limits": True}
    sem = M.REQUEST_SEMANTICS
    assert all(str(c) in sem["assumed_unbilled"] for c in (429, 500, 502, 503, 529)) and "timeout" in sem["charged_at_the_full_reservation"] and "third 429/5xx" in sem["charged_at_the_full_reservation"]
    for outcomes, tries, kind in (([503, 503, 503], 3, Status), ([400], 1, Status), ([401], 1, Status), ([404], 1, Status), ([413], 1, Status), ([429, 400], 2, Status),
                                  (["timeout"], 1, TimeoutError), (["cut"], 1, ConnectionError), ([500, "cut"], 2, ConnectionError)):
        sdk, meter, ask = transport(tmp_path, monkeypatch, outcomes)
        with pytest.raises(kind):
            ask()
        rep = M.transport_report("A")
        assert sdk.tries == tries <= M.HTTP_ATTEMPTS_PER_REQUEST and spent(meter) == (1, 0.15), outcomes       # never repeated past the rule; charged at the full reservation
        assert rep["logical_requests"] == rep["logical_requests_failed"] == 1 and rep["http_attempts"] == tries and len(rep["failed_requests_charged_at_their_bound"]) == 1
    sdk, meter, ask = transport(tmp_path, monkeypatch, [503, 503, "ok"] * 31)               # Codex's case: every logical request needs all three attempts
    for _ in range(30):
        ask()
    with pytest.raises(MT.Refused):
        ask()
    rep = M.transport_report("A")
    assert sdk.tries == 90 == M.REQUEST_SEMANTICS["http_attempts_max"] and spent(meter)[0] == 30 and rep["logical_requests"] == 30 and rep["http_attempts"] == 90 and rep["within_limits"]
    assert rep["repeated_attempts_assumed_unbilled"] == 60 and rep["upper_bound_usd_if_they_were_billed"] == 9.0      # the assumption's worst case is stated, not hidden
    sdk, meter, ask = transport(tmp_path, monkeypatch, ["timeout"] * 40)                    # failures are charged at the bound, so the dollar cap stops them: no free attempts
    n = 0
    with pytest.raises((MT.Refused, TimeoutError)):
        for n in range(40):
            try:
                ask()
            except TimeoutError:
                pass
    assert sdk.tries == n <= 30 and spent(meter)[1] <= 5.0 and sdk.tries * 0.15 == pytest.approx(spent(meter)[1])


@needs_policy
def test_gpu_admission_uses_the_launch_timeout_arithmetic(tmp_path):
    base_run, cand_run = drive(tmp_path, "prep_abstain"), drive(tmp_path, "s2_completed")
    its = [item()]
    with MP.task():
        rec = SC.outcomes(base_run, its)
    (tmp_path / "items.json").write_text(json.dumps({"items": its}))
    (tmp_path / "baseline.json").write_text(json.dumps({"panel": ["case_01"], "records": {k: {**v, "consistency": "failure_both"} for k, v in rec.items()}}, default=str))
    r = th_drive(tmp_path, "gpu", cand_run, tmp_path / "baseline.json", tmp_path / "items.json")
    g, c = r["gpu"], r["gpu"]["constants"]
    assert (c["teardown_reserve_s"], c["timeout_max_s"]) == (M.TEARDOWN_RESERVE_S, M.LAUNCH_TIMEOUT_MAX_S) == (360, 5400) and c["start_s"] == 300
    two, full = g["two worst cases"], g["two worst cases, each with a full teardown booked"]
    assert two["worst_s"] == 3900 == 12 * 1200 * 0.25 + 300 and two["cap_s"] == 12060 == M.CAPS["gpu_h_cap"] * 3600 == 3 * 3900 + 360
    assert two["launch_timeout_s"] == 3900 and two["admission"] is None            # the approved cap: a third worst-case launch after two launches that BOOKED 3,900 s each
    assert full["used_s"] == 2 * (3900 + 360) and full["launch_timeout_s"] == 3180 and "3180 s" in full["admission"] and "3900 s" in full["admission"]
    for name, row in g.items():
        if name != "constants":
            assert (row["admission"] is None) == (row["launch_timeout_s"] >= row["worst_s"]) == (row["used_s"] <= 7800), name       # admission and the timeout agree
            assert row["used_s"] + row["launch_timeout_s"] + c["teardown_reserve_s"] <= row["cap_s"]                                 # the reserve once, for this launch: the cap holds
    assert [g[k]["admission"] is None for k in ("nothing used", "one worst case", "two expected", "two worst cases", "edge, one second over")] == [True, True, True, True, False]
    assert g["nothing used"]["launch_timeout_s"] == 5400 and g["one worst case"]["launch_timeout_s"] == 5400
    assert not r["results"][0]["ran"] and r["results"][0]["result"] is None and r["launches"] == [] and r["exports"] == []     # refused before any launch
    assert 3 * (3900 + 360) == 12780 > 12060                        # with a full teardown booked by every launch three scores would need 3.55 h (reported, not applied)


def test_a_repeated_identical_cell_keeps_each_accesss_own_request():
    P_ = "/evidence/external/"
    c = "import sys\nprint(open(sys.argv[0]).read())"              # the same text submitted twice; what it opens differs
    tr = [call(1, "run_python", code=c), call(2, "save_program", code="v1", note="n"), call(3, "run_python", code=c), call(4, "save_program", code="v2", note="n"),
          call(5, "run_python", code="other"), call(6, "run_python", code=c)]
    log = [logrow(1, c, [P_ + "index.json"]), logrow(2, c, [P_ + "unitree_robotskills/skills/a/tool.py"]), logrow(3, "other", []),
           logrow(4, c, [P_ + "unitree_robotskills/skills/a/SKILL.md", P_ + "index.json"])]
    a = PV.access(log, tr, SHELF_PATHS)
    f = a["files_opened"]
    assert f["index.json"] == {"first_call": 1, "first_turn": 1, "first_t_wall": 101.0, "opens": 2}           # before: every row of this cell was given the last request (6)
    assert f["unitree_robotskills/skills/a/tool.py"]["first_turn"] == 3 and f["unitree_robotskills/skills/a/SKILL.md"]["first_turn"] == 6 and a["log_rows_not_in_transcript"] == 0
    tok = {"gain_k7": ["skills/a/tool.py"]}
    by = {(r["element"], r["version"]): r for r in PV.adaptation(versions((2, "gain_k7 = 1"), (4, "gain_k7 = 0.0375")), [], tok, a)}
    assert not by[("gain_k7", 1)]["distinctive"] and by[("gain_k7", 2)]["distinctive"]      # the file was first opened after version 1's save and before version 2's
    # a cell whose log row is missing (the host failed before logging) does not shift the cells after it
    assert PV.access(log[1:], tr, SHELF_PATHS)["files_opened"]["unitree_robotskills/skills/a/tool.py"]["first_turn"] == 1
    assert PV.access([logrow(1, "never sent", [P_ + "index.json"])] + log, tr, SHELF_PATHS)["log_rows_not_in_transcript"] == 1


def test_equivalent_paths_are_the_same_shelf_file():
    for p in ("/evidence/external/unitree_robotskills/skills/a/tool.py", "/evidence/external/./unitree_robotskills//skills/a/tool.py",
              "/evidence/external/unitree_robotskills/skills/b/../a/tool.py", "/evidence/case_01/../external/unitree_robotskills/skills/a/tool.py",
              "//evidence/external/unitree_robotskills/skills/a/tool.py", "/evidence/external/unitree_robotskills/skills/a/tool.py/"):
        c = f"open({p!r})"
        a = PV.access([logrow(1, c, [p])], [call(1, "run_python", code=c)], SHELF_PATHS)
        assert list(a["files_opened"]) == ["unitree_robotskills/skills/a/tool.py"] and a["opened_but_not_on_shelf"] == [] and a["named_in_code_but_not_logged"] == [], p
        assert a["logged_but_not_named_in_code"] == []
    out = PV.access([logrow(1, "c", ["/evidence/external/../case_01/history.npz", "/evidence/externals/index.json", "/evidence/external/../../etc/index.json"])],
                    [call(1, "run_python", code="c")], SHELF_PATHS)
    assert out["count"] == 0 and out["opened_but_not_on_shelf"] == []      # a path that only passes through external/ is not a shelf access
    assert PV.norm("relative/path") == "relative/path"

# ------------------------------------------------------------------ turn 107: Codex's re-audit of 38fe0f4 (E2_REMEDIATION_3.md)
def near(n, plan, r, out):
    """Codex's usage model (ddce_e2_r106_*.py): input at 94 % of the admitted bound, all at the 1-hour write rate; a cut reply is 24,000 output tokens."""
    from types import SimpleNamespace as N
    i = int(plan["est_prompt_tokens"] * 0.94)
    return N(input_tokens=0, output_tokens=24000 if r.stop_reason == "max_tokens" else out, cache_read_input_tokens=0, cache_creation_input_tokens=i,
             cache_creation={"ephemeral_1h_input_tokens": i, "ephemeral_5m_input_tokens": 0})


def natural(tmp_path, arm, case, filler):
    """ddce_e2_r106_natural.py: five requests of `filler` output tokens, a first save, an immediate revision (23,750-token reply),
    then for "recovery" a cut reply to the revision's feedback."""
    script = lambda n: (WAIT() if n <= 5 else SAVE("v1") if n == 6 else SAVE("v2") if n == 7 else cut(LOOK()) if n == 8 and case == "recovery" else SUBMIT(2))  # noqa: E731
    return metered(tmp_path / f"{case}_{filler}", arm, script, usage=lambda n, plan, r: near(n, plan, r, filler if n <= 5 else 23750 if n in (7, 8) else 600))


class BigHost(S2T.Host):
    def __call__(self, op, **kw):
        r = S2T.Host.__call__(self, op, **kw)
        if op == "run_python":
            r["text"] = "robot task observable data " * 290       # ddce_e2_r106_largefeedback.py: large analysis results
        return r


def largefeedback(tmp_path, arm, k):
    """ddce_e2_r106_largefeedback.py: two scores, five analysis requests of k output tokens, then one reply with five analysis
    calls and the third save; the reply to the third score's feedback is cut; request 10 submits."""
    run = ("run_python", {"code": "print(1)"})
    script = lambda n: (SAVE("one") if n == 1 else SAVE("two") if n == 2 else S2T.reply(*([run] * 5 + [("save_program", {"code": S2T.program("last"), "note": "test"})])) if n == 8  # noqa: E731
                        else cut(LOOK()) if n == 9 else SUBMIT(3) if n == 10 else S2T.reply(run))
    return metered(tmp_path / f"large_{k}", arm, script, usage=lambda n, plan, r: near(n, plan, r, k if 3 <= n <= 7 else 600), host=BigHost())


def bound(tokens):
    return BV.request_bound_usd(M.CFG["model"], tokens, M.CFG["max_tokens"])


@pytest.mark.parametrize("arm", ["A", "B"])
def test_codex_case_1_a_first_save_is_admitted_only_if_the_promised_revision_stays_funded(tmp_path, arm, monkeypatch):
    x = natural(tmp_path, arm, "revision", 6200)                    # Codex's boundary: first save admitted at 38fe0f4, the immediate revision then refused
    r = x.s.slot_checks[0]
    was = r["without_recovery_usd"] + bound(r["feedback_request_tokens"] + M.NOTE_ADDS)       # the turn-106 reservation: the cycle plus ONE recovery, priced at the first position
    assert r["spent_usd"] + was <= 5.0 < r["spent_usd"] + r["reserved_usd"] and r["reserved_for"] == "recovery at the revision's feedback request"
    assert not r["allowed"] and x.scores == [] and x.s.versions == []                           # now refused BEFORE the score: no score whose promised revision could not be paid
    p = r["paths_usd"]
    assert set(p) == {"no recovery", "recovery at the feedback request", "recovery at the revision's feedback request"} and r["reserved_usd"] == max(p.values())
    f1, f2 = r["feedback_request_tokens"], r["revision_feedback_request_tokens"]
    monkeypatch.setattr(BV, "CHARS_PER_TOKEN", 1.0)                 # as inside a session: one token per character of a future result
    assert f2 == f1 + M.MESSAGE_TOKENS + 24000 + M.USER_TURN + M.results_bound(["save_program"])
    assert p["no recovery"] == round(bound(f1) + bound(f2), 6) and p["recovery at the feedback request"] == round(bound(f1) + bound(f1 + M.NOTE_ADDS) + bound(f2 + M.NOTE_ADDS), 6)
    assert p["recovery at the revision's feedback request"] == round(bound(f1) + bound(f2) + bound(f2 + M.NOTE_ADDS), 6)
    monkeypatch.undo()
    seen = 0
    for filler in range(1000, 9001, 400):                           # whatever was spent before: an admitted first save is followed by an admitted immediate revision, read in full
        y = natural(tmp_path / "sweep", arm, "revision", filler)
        c = y.s.slot_checks
        if c[0]["allowed"]:
            seen += 1
            assert c[1]["allowed"] and c[1]["spent_usd"] + c[1]["reserved_usd"] <= c[0]["spent_usd"] + c[0]["reserved_usd"] + 1e-6, filler      # the later reservation fits inside the earlier one
            assert len(y.scores) == 2 and all(f[2] for f in y.feedback) and y.out["end"] == "submitted" and all(q["ok"] for q in y.s.projection_checks), filler
        else:
            assert y.scores == [], filler
    assert seen >= 5
    # the permitted recovery at the SECOND position (the revision's feedback request cut): funded by the first save's reservation
    z = natural(tmp_path, arm, "recovery", 5000)
    assert len(z.scores) == 2 and [(q["after_request"], q["recovered"]) for q in z.s.v2_recoveries] == [(8, True)] and all(f[2] for f in z.feedback) and z.out["end"] == "submitted"
    assert z.s.v2_recoveries[0]["recovery_bound_usd"] <= bound(z.s.slot_checks[1]["feedback_request_tokens"] + M.NOTE_ADDS) and all(q["ok"] for q in z.s.projection_checks)


@pytest.mark.parametrize("arm", ["A", "B"])
def test_codex_case_2_a_recovery_after_the_third_score_is_priced_as_the_score_reserved_it(tmp_path, arm, monkeypatch):
    x = largefeedback(tmp_path, arm, 700)                           # Codex's boundary
    r, rec = x.s.slot_checks[2], x.s.v2_recoveries
    assert [c["allowed"] for c in x.s.slot_checks] == [True, True, True] and len(x.scores) == 3
    assert [(q["after_request"], q["recovered"]) for q in rec] == [(9, True)] and x.feedback[-1] == (True, 10, 10) and x.out["end"] == "submitted"       # cut at 9, sent again at 10, read
    assert rec[0]["recovery_bound_usd"] <= bound(r["feedback_request_tokens"] + M.NOTE_ADDS) and round(x.s.cost, 4) <= 5.0
    chk = x.s.projection_checks[-2:]
    assert [c["ok"] for c in chk] == [True, True] and "sent again after a cut reply" in chk[1]["what"] and chk[1]["dispatched_bound_usd"] == rec[0]["recovery_bound_usd"]
    # before (38fe0f4): the recovery planner counted the rewritten turn a second time, so its request was priced above what the score had reserved
    ask = M.MwSession._ask

    def old(self, *a):
        out = ask(self, *a)
        if self.base:
            self.base.pop("last")                                   # without the sent turn, token_bound falls back to counting the rewritten turn again
        return out
    monkeypatch.setattr(M.MwSession, "_ask", old)
    b = largefeedback(tmp_path / "before", arm, 700)
    assert "no money for a recovery request" in b.out["end"] and b.feedback[-1] == (True, 9, None) and b.s.v2_recoveries[0]["recovered"] is False
    if arm == "A":
        assert "3.5922 spent + 1.4102 bound > 5.0" in b.out["end"]                                                                      # Codex's figures
        assert round(x.s.v2_recoveries[0]["recovery_bound_usd"], 4) == 1.1539 and 3.5922 + 1.1539 <= 5.0
    monkeypatch.undo()
    # where the cycle cannot be paid, it is the THIRD SCORE that is refused, never the recovery after it
    refused = 0
    for k in range(300, 4300, 400):
        y = largefeedback(tmp_path / "sweep", arm, k)
        c = y.s.slot_checks
        assert all(f[2] for f in y.feedback) and len(y.feedback) == len(y.scores), k     # every score that ran was read (after a refused third score the scripted cut reply has nothing to lose)
        assert all(q["ok"] for q in y.s.projection_checks), k
        if len(c) == 3 and not c[2]["allowed"]:
            refused += 1
            assert len(y.scores) == 2 and c[2]["spent_usd"] + c[2]["reserved_usd"] > 5.0, k
    assert refused >= 1


def test_codex_exposure_example_each_repeated_attempt_at_its_own_requests_reservation(tmp_path, monkeypatch):
    sdk, meter, ask = transport(tmp_path, monkeypatch, [503, 503, "ok", 503, 503, "timeout"])       # ddce_e2_r106_report.py
    ask(0.55)
    with pytest.raises(TimeoutError):
        ask(0.90)
    rep = M.transport_report("A")
    assert (rep["logical_requests"], rep["http_attempts"], rep["repeated_attempts_assumed_unbilled"]) == (2, 6, 4)
    assert rep["requests_with_repeated_attempts"] == [{"request": 1, "outcome": "answered", "repeated_attempts": 2, "reservation_usd": 0.55, "reservation_from": "meter"},
                                                      {"request": 2, "outcome": "failed", "repeated_attempts": 2, "reservation_usd": 0.9, "reservation_from": "meter"}]
    assert rep["upper_bound_usd_if_they_were_billed"] == 2.9 != 2.2                              # 2 x 0.55 + 2 x 0.90; before: 4 x 0.55, the failed request's reservation ignored
    assert round(meter.since(0)["api_usd"], 2) == 0.90 and meter.since(0)["model_calls"] == 2    # transport and charging unchanged: the failed request at its full reservation
    (M.paths("A")["run"] / "api_meter.jsonl").rename(M.paths("A")["run"] / "moved")            # without the meter the failed request's reservation is unknown: the whole cap, and it says so
    rep = M.transport_report("A")
    assert [q["reservation_from"] for q in rep["requests_with_repeated_attempts"]] == ["provider log", "unknown: the session cap"] and rep["upper_bound_usd_if_they_were_billed"] == 11.1
    assert M.transport_report("A", meter=M.paths("A")["run"] / "moved")["upper_bound_usd_if_they_were_billed"] == 2.9

