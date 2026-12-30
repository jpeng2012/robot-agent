"""M10 turn 81, turn_switch S2 (CPU only: the frozen recorder driven with stand-ins, scripted model, fake tool hosts; no
simulator, no GPU, no model request): the frozen panel, plans with equal budgets, faithful and invalid reconstructions, the
official outcome and termination records, the pair and recommendation rules, the agent's feedback and export, information
isolation, the session (fresh first save, its reservation, edits, automatic continuation scoring, no local score), library
access, the tool host's guards and accounting, the launcher, the manifest and the frozen components."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_ts2_score as SC  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
needs_panel = pytest.mark.skipif(not (ROOT.parent / "external/scale001/out/m10ts2/panel/items.json").exists(), reason="S2 panel not built")
NAMES = [f"f{s}_joint{i}" for s in "lr" for i in range(1, 9)]
HDR = {"articulations": [{"name": "056_switch", "links": ["base", "lever"], "limits": [0, 0.575959]}], "robot_active_joints": NAMES}
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def row(finger=0.04, contacts=()):
    return {"step": SC.T, "articulations": {"056_switch": {"qpos": [0.0], "root": [0.1, 0.2, 0.7, 1, 0, 0, 0]}},
            "robot_qpos_measured": {"left": [0.0] * len(NAMES), "right": "same articulation"},
            "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": finger}], "right": [{"joint": "fr_joint7", "qpos": finger}]},
            "contacts": [list(c) for c in contacts]}


def item(s="F", opaque="case_01", seed=14001):
    return {"opaque": opaque, "seed": seed, "set": s, "source_episode": 0, "trigger_step": SC.T, "expect": {"hdr": HDR, "row": row()}}


def drive(tmp_path, scenario, finger=0.04):
    """One recorded run through the frozen recorder (tests/m10_ts2_drive.py) plus a privileged row at T (faithful by default)."""
    run = tmp_path / scenario
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_ts2_drive.py"), str(run), scenario], capture_output=True, text=True, timeout=600, cwd=str(ROOT), env=ENV)
    assert p.returncode == 0, p.stderr[-3000:]
    d = json.loads(p.stdout.strip().splitlines()[-1])
    f = TS.priv_file(run, 14001, 0)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(HDR) + "\n" + json.dumps(row(finger)) + "\n")
    return run, d


# ------------------------------------------------------------------ plans: equal budgets, a program in every arm
def test_plans_give_every_arm_the_same_replay_budget_and_end():
    its = [item(), item("S", "case_02", 14002)]
    base, cand = SC.plans(its, "F", "/p", TS.ABSTAIN), SC.plans(its, "F", "/p", "/w/v1.py")
    strip = lambda ps: [{k: v for k, v in p.items() if k != "capability"} for p in ps]  # noqa: E731
    assert strip(base) == strip(cand) and [p["capability"] for p in cand] == ["/w/v1.py"] * 2
    assert all(p["replay"]["until"] + p["budget_after_trigger"] == SC.EPISODE_STEPS == 1200 and p["calling"] == "m10ho" and p["ts"]["rule"] == "m10ts/1" for p in base)
    assert [p["replay"]["steps"] for p in base] == ["/p/case_01.jsonl", "/p/case_02.jsonl"] and SC.steps_bound(its) == 2400
    with pytest.raises(ValueError):
        SC.plans(its, "F", "/p", None)


# ------------------------------------------------------------------ pairing, totals, recommendation (frozen rules)
def rec(success, ok=True):
    return {"success": success, "fidelity": {"ok": ok}}


def test_pair_rule():
    P = SC.paired
    assert P("F", rec(False), rec(True))["paired"] == "gained" and P("F", rec(False), rec(False))["paired"] == "not_gained"
    assert P("F", rec(True), rec(True)) == {"paired": "baseline_completed", "comparable": True, "counted": False}
    assert P("F", rec(False, ok=False), rec(True)) == {"paired": "not_comparable", "comparable": False, "counted": False}
    assert P("F", rec(False), rec(True, ok=False))["paired"] == "not_comparable"
    assert P("S", rec(True), rec(True)) == {"paired": "kept", "comparable": True, "counted": True}
    assert P("S", rec(True), rec(False)) == {"paired": "lost", "comparable": True, "counted": True}
    assert P("S", rec(True, ok=False), rec(False)) == {"paired": "lost", "comparable": False, "counted": True}     # a loss counts, comparable or not
    assert P("S", rec(False), rec(True, ok=False)) == {"paired": "kept", "comparable": False, "counted": False}


def test_totals_and_recommendation():
    its = [item("F", f"case_0{k}") for k in range(1, 4)] + [item("S", "case_04")]
    base = {"case_01": rec(False), "case_02": rec(False), "case_03": rec(True), "case_04": rec(True)}
    cand = {"case_01": rec(True), "case_02": rec(False, ok=False), "case_03": rec(True), "case_04": rec(True)}
    t = SC.totals(cand, base, its)
    assert t["F"] == {"situations": 3, "counted": 1, "gained": 1, "not_gained": 0, "baseline_completed": 1, "not_comparable": 1}
    assert t["S"] == {"situations": 1, "kept": 1, "lost": 0, "lost_comparable": 0}
    lost = SC.totals({**cand, "case_04": rec(False, ok=False)}, base, its)
    none = SC.totals({**cand, "case_01": rec(False)}, base, its)
    r = SC.recommendation([{"version": 1, "complete": True, "totals": lost}, {"version": 2, "complete": True, "totals": none}, {"version": 3, "complete": False, "totals": t},
                           {"version": 4, "complete": True, "totals": t}, {"version": 5, "complete": True, "totals": t}])
    assert [x["why_not"] for x in r["versions"]] == ["an observed loss on a situation the policy alone completes", "no counted gain", "score incomplete", None, None]
    assert r["recommended"] == 4 and "limited evidence" in r["limits"]
    assert SC.recommendation([])["recommended"] is None


def test_termination_keeps_declaration_evidence_official_success_and_simulator_end_apart():
    mv = lambda end, **k: {"kind": "physical", "end": end, "decisions": [{"status": end, "evidence": "wrist view changed"}], **k}  # noqa: E731
    obs = {"kind": "observation", "end": "abstain"}
    T = SC.termination
    assert T([mv("completed")], True, "policy")["category"] == "declared_and_official"
    d = T([obs, mv("completed")], False, None)
    assert d["category"] == "declared_without_official" and d["declared_completed"] and d["evidence_with_declaration"] == "wrist view changed" and not d["official_success"]
    e = T([{"kind": "partial", "end": "episode_end", "episode_end_reason": "task_completed"}], True, "capability")
    assert e["category"] == "official_by_simulator_end_during_call" and e["simulator_ended_during_call"] and not e["declared_completed"]
    assert T([mv("handoff")], True, "policy")["category"] == "official_without_declaration"
    assert T([obs], True, "policy")["category"] == "official_without_program_action"
    assert T([obs, mv("failed")], False, None) == {"declared_completed": False, "declared_statuses": ["failed"], "evidence_with_declaration": None, "official_success": False,
                                                    "simulator_ended_during_call": False, "category": "neither"}


# ------------------------------------------------------------------ the client over the frozen recorder (CPU stand-ins)
def acted(d):
    return [c["trigger_step"] for c in d["candidates"] if c["acted"]]


@needs_policy
def test_client_prep_calls_on_schedule_saves_the_first_call_inputs_and_never_moves(tmp_path):
    _, d = drive(tmp_path, "prep_abstain")
    assert d["closed_by"] == "truncated" and d["steps"] == 1200 and not d["success"]
    assert [c["trigger_step"] for c in d["candidates"]] == list(range(100, 1200, 100)) and acted(d) == [100, 200, 300, 400, 500, 600]
    assert all(i["kind"] == "observation" for i in d["invocations"]) and {c["not_acted_because"] for c in d["candidates"][6:]} == {"invocation limit"}
    assert d["trigger_inputs"] == ["history.npz", "obs.npz"] and set(d["sources"]) == {"replay", "policy"}
    assert d["first_actions"][:100] == [-2.0] * 100                                     # the recorded prefix is replayed to T
    assert [e["step"] for e in d["schedule"] if e["kind"] == "scheduled_opportunity"] == list(range(100, 1200, 100))
    assert sum(e["kind"] == "trigger_inputs_saved" for e in d["schedule"]) == 1


@needs_policy
def test_client_s2_moves_at_most_twice_and_gripper_events_never_trigger(tmp_path):
    _, d = drive(tmp_path, "s2_move")
    assert acted(d) == [100, 200] and [i["kind"] for i in d["invocations"]] == ["physical", "physical"] and d["trigger_inputs"] is None
    assert {c["not_acted_because"] for c in d["candidates"][2:]} == {"physical attempt limit"} and all(c["trigger_step"] % 100 == 0 for c in d["candidates"])
    assert not any(e.get("kind") == "external_initiation" and e["step"] % 100 for e in d["calling_log"])


@needs_policy
def test_client_s2_success_stops_the_schedule_and_a_success_during_a_call_is_the_simulators(tmp_path):
    _, d = drive(tmp_path, "s2_success")
    assert d["closed_by"] == "terminated" and d["steps"] == 450 and acted(d) == [100, 200, 300, 400]
    run, d = drive(tmp_path, "s2_success_in_call")
    assert d["steps"] == 120 and d["invocations"][0]["episode_end_reason"] == "task_completed"
    o = SC.outcomes(run, [item("S")])["case_01"]
    assert o["outcome"] == "completed_by_program" and o["termination"]["category"] == "official_by_simulator_end_during_call" and o["termination"]["declared_completed"] is False


@needs_policy
def test_client_s2_long_calls_own_execution_until_they_end(tmp_path):
    _, d = drive(tmp_path, "s2_budget")
    assert acted(d) == [100, 500] and [i["steps"] for i in d["invocations"]] == [300, 300]
    assert {c["not_acted_because"] for c in d["candidates"] if c["trigger_step"] in (200, 300, 400, 600, 700, 800)} == {"capability owns execution"}


# ------------------------------------------------------------------ trusted records, the agent's result and export, isolation
@needs_policy
def test_outcomes_faithful_and_invalid_reconstruction_feedback_and_export(tmp_path):
    base_run, _ = drive(tmp_path, "prep_abstain")
    cand_run, _ = drive(tmp_path, "s2_completed")
    bad_run, _ = drive(tmp_path / "bad", "s2_completed", finger=0.0421)                     # 2.1 mm off at T: not a faithful reconstruction
    its = [item("F")]
    base, cand, bad = (SC.outcomes(r, its) for r in (base_run, cand_run, bad_run))
    b, c = base["case_01"], cand["case_01"]
    assert b["fidelity"]["ok"] and b["trigger_inputs"] and b["calls"]["observation"] == 6 and b["outcome"] == "not_completed_within_budget"
    assert c["fidelity"]["ok"] and not c["trigger_inputs"] and c["calls"]["physical"] == 1 and c["steps_under_program"] == 30
    assert c["termination"]["category"] == "declared_without_official" and c["termination"]["evidence_with_declaration"] == "left wrist image changed after the motion"
    assert not bad["case_01"]["fidelity"]["ok"] and bad["case_01"]["fidelity"]["finger_m"] > 0.002
    assert SC.totals(bad, base, its)["pairs"]["case_01"]["paired"] == "not_comparable"
    tot = SC.totals(cand, base, its)
    rows = {"case_01": SC.agent_record(c, b, tot["pairs"]["case_01"])}
    fb = SC.feedback(rows, tot, "ts2_score1_v1")
    assert fb["criteria"]["not_completed_by_the_policy_alone"].startswith("1 of 1 counted: gained 0, not gained 1")
    text = json.dumps(fb)
    assert not any(w in text.lower() for w in SC.LEAK_WORDS) and "14001" not in text and '"set"' not in text
    ev = tmp_path / "evidence"
    dest = ev / "continuation/ts2_score1_v1"
    assert SC.export(cand_run, dest, rows, fb["outcomes"]["items"]) > 0
    files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    assert "case_01/outcome.json" in files and "case_01/steps.jsonl" in files and all(not f.endswith(".npz") for f in files)
    steps = [json.loads(x) for x in open(dest / "case_01/steps.jsonl")]
    assert min(r["step"] for r in steps) == SC.T + 1 and all(set(r) <= set(__import__("m10_ho_resume_panel").STEP_KEYS) for r in steps)
    assert SC.leak_refusals(dest, {14001, 14100}, root=ev) == []
    calls = [json.loads(x) for x in open(dest / "case_01/calls.jsonl")]
    assert any(x["log"] == "your_program" for x in calls) and not any(x.get("kind") == "trigger_inputs_saved" for x in calls)


def test_leak_check_refuses_privileged_keys_hidden_numbers_words_and_unknown_files(tmp_path):
    ev = tmp_path / "ev"
    (ev / "case_01").mkdir(parents=True)
    (ev / "continuation/l1/case_01").mkdir(parents=True)
    (ev / "case_01/index.json").write_text(json.dumps({"cases": ["case_01"]}))
    (ev / "continuation/l1/case_01/outcome.json").write_text(json.dumps({"line": "my program saw contact"}))        # the agent's own run: words exempt
    assert SC.leak_refusals(ev, {14001}, npz_keys=lambda p: []) == []
    (ev / "case_01/a.json").write_text(json.dumps({"x": {"qpos": 1}, "y": 14001}))
    (ev / "case_01/b.txt").write_text("scene 14001; press the lever")
    (ev / "case_01/c.npz").write_bytes(b"")
    (ev / "case_01/d.bin").write_bytes(b"")
    (ev / "continuation/l1/case_01/steps.jsonl").write_text(json.dumps({"seed": 3}) + "\n")
    bad = SC.leak_refusals(ev, {14001}, npz_keys=lambda p: ["robot/base_pose", "seed"])
    for want in ("case_01/a.json: key 'qpos'", "case_01/a.json: value 14001", "case_01/b.txt: a scene number as text", "case_01/b.txt: word 'press'", "case_01/b.txt: word 'lever'",
                 "case_01/c.npz: key 'seed'", "case_01/d.bin: file type", "continuation/l1/case_01/steps.jsonl: key 'seed'"):
        assert want in bad, (want, bad)
    assert "case_01/c.npz: .npz not inspected (needs the policy environment)" in SC.leak_refusals(ev, {14001})


@needs_policy
def test_npz_keys_reads_nested_runtime_files(tmp_path):
    code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import m10_ts2_panel as P; "
            "np.savez(sys.argv[2], **{'robot/base_pose': np.zeros(7), 'trigger/trigger_step': np.asarray(100)}); print(P.npz_keys(sys.argv[2]))")
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT), str(tmp_path / "h.npz")], capture_output=True, text=True, timeout=120, env=ENV)
    assert p.returncode == 0, p.stderr[-2000:]
    assert eval(p.stdout.strip()) == ["base_pose", "robot", "trigger", "trigger_step"]


# ------------------------------------------------------------------ the frozen panel and the agent folder
@needs_panel
def test_frozen_panel_membership_and_prefixes():
    import m10_ts2_panel as P
    p = P.load()
    assert {i["seed"] for i in p["items"]} == set(P.FAIL_SEEDS) | set(P.SUCC_SEEDS) and len(p["items"]) == 8
    assert {i["seed"] for i in p["items"] if i["set"] == "S"} == {14001, 14002} and {i["seed"] for i in p["items"] if i["set"] == "F"} == {14003, 14005, 14011, 14012, 14016, 14018}
    assert 14004 not in {i["seed"] for i in p["items"]} and p["invalid_reconstruction"] == {"14004": "finger 3.05 mm > 2 mm tolerance at step 100 (S1b)"}
    assert [i["opaque"] for i in p["items"]] == [f"case_{k:02d}" for k in range(1, 9)] and [i["seed"] for i in p["items"]] == P.opaque_order(P.FAIL_SEEDS + P.SUCC_SEEDS)
    assert not ({i["seed"] for i in p["items"]} & set(range(14100, 14140)))
    assert P.panel_items()["items"] == p["items"]                                        # rebuilding from S1's records gives the frozen file
    for i in p["items"]:
        rows = [json.loads(x) for x in open(P.PREFIX / f"{i['opaque']}.jsonl")]
        src = [r for r in SC._jsonl(P.RUNS / TS.S1 / "record" / f"ep{i['source_episode']:02d}_seed{i['seed']}" / "steps.jsonl") if "action" in r and 1 <= r["step"] <= SC.T]
        assert [r["step"] for r in rows] == list(range(1, 101)) and [r["action"] for r in rows] == [r["action"] for r in src]
    plan = json.loads((P.PANEL / "plans_prep.json").read_text())
    assert plan == SC.plans(p["items"], "F", P.PREFIX, TS.ABSTAIN, stage="S2_prep")


def test_agent_folder_gives_runtime_inputs_and_library_and_nothing_trusted(tmp_path, monkeypatch):
    import m10_ts2_panel as P
    its = [item("F", "case_01", 14001), item("S", "case_02", 14002)]
    monkeypatch.setattr(P, "load", lambda: {"items": its})
    prep = tmp_path / "prep"
    (prep / "record/ep00_seed14001/trigger_inputs").mkdir(parents=True)
    for f in ("history.npz", "obs.npz"):
        (prep / "record/ep00_seed14001/trigger_inputs" / f).write_bytes(b"npz")
    (prep / "record/episodes.jsonl").write_text("\n".join(json.dumps({"episode": n, "seed": s, "plan": {"situation": c}}) for n, (s, c) in enumerate([(14001, "case_01"), (14002, "case_02")])) + "\n")
    out = P.build_agent(prep, tmp_path / "agent")
    a = tmp_path / "agent"
    assert [c["offline_check_inputs"] for c in out["cases"]] == [True, False] and (a / "case_01/trigger_obs.npz").exists() and not (a / "case_02/history.npz").exists()
    assert out["library_for_this_robot"] == ["cap_1efe54cf8c5d", "cap_58481ab9a5f1", "cap_90284a70d9c9"] and out["library_other"] > 0
    import m10_ts2 as M
    assert tuple(out["library_for_this_robot"]) == M.LIBRARY_IDS
    for pid in M.LIBRARY_IDS:
        r = json.loads((a / "library" / pid / "record.json").read_text())
        assert r["status"].startswith("experimental") and hashlib.sha256((a / "library" / pid / "source.py").read_bytes()).hexdigest() == r["implementation_sha256"]
    assert (a / "continuation").is_dir() and not list((a / "continuation").iterdir())
    assert SC.leak_refusals(a, P.HIDDEN, npz_keys=lambda p: ["robot", "base_pose"]) == []
    text = " ".join(p.read_text() for p in a.rglob("*.json"))
    assert '"set"' not in text and "14001" not in text and "contact" not in text.lower()
    with pytest.raises(SystemExit):
        P.build_agent(prep, a)                                                             # written once


# ------------------------------------------------------------------ the session: fresh, edits, automatic continuation, library
class Host:
    """The tool host as the session sees it behind m10_ho.Host: bounds, offline check, continuation; records every call."""

    def __init__(self, cont_detail=None):
        self.calls, self.cont_detail = [], cont_detail

    def __call__(self, op, **kw):
        self.calls.append({"op": op, **kw, "text": Path(kw["program"]).read_text() if "program" in kw else None})
        if op == "bounds":
            import scale001_m4a1_coder as A1
            return A1.FakeHost()("bounds")
        if op == "check":
            return {"result": {"stage": "done", "status": "abstain", "evidence": "v", "n_actions": None}}
        if op == "continuation":
            if self.cont_detail:
                return {"result": None, "ran": False, "detail": self.cont_detail}
            import m10_ts2 as M
            return {"result": M.feedback_example(), "ran": True, "detail": ""}
        if op == "run_python":
            return {"text": "ok", "is_error": False, "images": []}
        return {"host_error": f"unsupported op {op}"}

    def close(self):
        pass


def reply(*tools):
    import ag001_coder as C1
    r = C1.fake_response(*[("tool", n, a) for n, a in tools])
    r.usage = NS(input_tokens=2000, output_tokens=500, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return r


class Model:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, system, messages, tools, plan):
        self.seen.append({"messages": list(messages), "tools": [t["name"] for t in tools], "system": system})
        return self.replies.pop(0)


def grant():
    import m10_ts2 as M
    return {**M.grant_proposal(), "authorized": True, "authorized_by": "user (test)"}


def session(tmp_path, model, host=None, g=None, **k):
    import m10_ho as HO
    import m10_ho_resume as R
    import m10_library as ML
    import m10_ts2 as M
    import m7_library_access as ACC
    import scale001_m3_coder as M3
    host = host or Host()
    inner = HO.Host(host, g, M.EXPERIMENT, M3.static_check, tmp_path / "s/composed", library=ACC.Library(ML.load()))
    return M.TsSession(tmp_path / "s", model, R.RouteHost(inner), ["case_01", "case_02"], ["case_01"], evidence=tmp_path, precheck_cases=["case_01"], **k), host


def program(tag):
    import scale001_m4a1_coder as A1
    return A1.CAP + f"\n# {tag}\n"


def test_fresh_session_first_save_edits_automatic_scores_and_submit(tmp_path):
    import m10_ts2 as M
    m = Model(reply(("save_program", {"code": program("one"), "note": "n1"})), reply(("save_program", {"base": 1, "edits": [{"old": "# one", "new": "# two"}], "note": "n2"})),
              reply(("submit", {"summary": "s", "version": 2})))
    s, h = session(tmp_path, m)
    r = s.autonomous()
    d = tmp_path / "s"
    conts = [c for c in h.calls if c["op"] == "continuation"]
    assert r["end"] == "submitted" and r["valid"] and len(m.seen) == 3 and [c["label"] for c in conts] == ["ts2_score1_v1", "ts2_score2_v2"]
    assert (d / "programs/v1.py").read_text() == program("one") and (d / "programs/v2.py").read_text() == program("two") and conts[1]["text"] == program("two")
    assert json.loads((d / "programs/v2.edits.json").read_text())["base"] == 1 and not (d / "programs/v1.edits.json").exists()
    assert sum(c["op"] == "check" for c in h.calls) == 2 and not any(c["op"] in ("score", "local") for c in h.calls)
    rec = json.loads((d / "ts2_record.json").read_text())
    assert rec["seeded"] is None and [e["version"] for e in rec["edits"]] == [1, 2] and rec["first_save_reservation"]["allowed"]
    assert [c["version"] for c in rec["continuation_scores"]] == [1, 2]
    assert all(t == [x["name"] for x in M.TS_TOOLS] for t in (x["tools"] for x in m.seen)) and "local_score" not in m.seen[0]["tools"]
    second = json.dumps(m.seen[1]["messages"][-1]["content"], default=str)
    assert "Automatic continuation score of version 1 (panel; continuation scores used: 1/3)" in second and "policy_alone_did_not_complete_in_its_baseline_run" in second
    assert [x["kind"] for x in s.versions[0]["scores"]] == ["continuation"]


def test_the_first_save_keeps_money_for_its_result_and_one_revision(tmp_path):
    s, h = session(tmp_path, None)
    s.v2_feedback, s.v2_reservations, s._v2_ctx, s.cost, s._v2_new = [], [], ("system", [{"role": "user", "content": "Begin."}], [], []), 0.0, []
    p = s.first_save_reserve()
    assert p["allowed"] and p["revision_request_tokens"] - p["first_request_tokens"] >= 24000
    s.cost = s.cfg["max_cost_usd"] - p["reserved_usd"] + 0.01
    out, err = s._tool("save_program", {"code": program("one")})
    assert err and "nothing charged" in out and "one more revised version" in out and not s.versions and not any(c["op"] in ("continuation", "check") for c in h.calls)
    s.cost = 0.0
    assert not s._tool("save_program", {"code": program("one")})[1] and len(s.versions) == 1
    n = len(s.v2_reservations)
    s._tool("save_program", {"base": 1, "edits": [{"old": "# one", "new": "# two"}]})
    assert not any("first save" in x["tool"] for x in s.v2_reservations[n:])


def test_local_score_is_not_offered_and_a_gpu_refusal_ends_the_session_cleanly(tmp_path):
    s, h = session(tmp_path, None)
    out, err = s._tool("local_score", {"version": 1})
    assert err and "unknown tool" in out and [c["op"] for c in h.calls] == ["bounds"]          # the frozen bounds, read when the session starts
    m = Model(reply(("save_program", {"code": program("one")})), reply(("submit", {"summary": "s"})))
    s, h = session(tmp_path / "b", m, Host(cont_detail="GPU allowance for continuation scoring reached (2.40 of 3.0 h used, 0.75 h needed)"))
    r = s.autonomous()
    assert r["end"] == "GPU or disk allowance for acquisition scoring reached" and s.gpu_stopped and s.score_calls == 0 and len(m.seen) == 1


def test_library_programs_are_composed_under_a_grant_and_refused_without_one(tmp_path):
    caller = 'L = library("cap_90284a70d9c9")\n' + program("lib")
    m = Model(reply(("save_program", {"code": caller})), reply(("submit", {"summary": "s"})))
    s, h = session(tmp_path, m, g=grant())
    s.autonomous()
    sent = [c for c in h.calls if c["op"] == "continuation"]
    assert len(sent) == 1 and "/composed/" in sent[0]["program"] and sent[0]["text"].startswith("_library_") and sent[0]["text"] != caller
    uses = json.loads(next((tmp_path / "s/composed").glob("continuation*.uses.json")).read_text())
    assert "cap_90284a70d9c9" in json.dumps(uses)
    s2, h2 = session(tmp_path / "n", None)                                                   # no grant
    s2.v2_feedback, s2.v2_reservations, s2._v2_ctx, s2.cost, s2._v2_new = [], [], ("system", [{"role": "user", "content": "Begin."}], [], []), 0.0, []
    out, err = s2._tool("save_program", {"code": caller})
    assert err and "stage library: no grant from the user to run stored programs" in out and not s2.versions and [c["op"] for c in h2.calls] == ["bounds"]


def test_reuse_trace_keeps_library_use_apart_from_transfer(tmp_path):
    import m10_ho as HO
    import inspect
    src = inspect.getsource(HO.reuse_trace)
    assert "disabled=True" in src or "ablation" in src                            # transfer benefit only through the disabled-library ablation, never from use alone


# ------------------------------------------------------------------ the tool host (policy environment)
def toolhost(tmp_path, scenario, run, base, items):
    w = tmp_path / f"th_{scenario}"
    w.mkdir()
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_ts2_toolhost_drive.py"), str(w), str(run), str(base), str(items), scenario], capture_output=True, text=True,
                       timeout=600, cwd=str(ROOT), env=ENV)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@needs_policy
def test_tool_host_scores_the_panel_guards_fail_closed_and_counts(tmp_path):
    base_run, _ = drive(tmp_path, "prep_abstain")
    cand_run, _ = drive(tmp_path, "s2_completed")
    its = [{**item("F"), "consistency": "failure_both"}]
    (tmp_path / "items.json").write_text(json.dumps({"items": its}))
    (tmp_path / "baseline.json").write_text(json.dumps({"records": SC.outcomes(base_run, its)}, default=str))
    a = (tmp_path, cand_run, tmp_path / "baseline.json", tmp_path / "items.json")
    ok = toolhost(a[0], "ok", *a[1:])
    r = ok["results"][0]
    assert r["ran"] and r["result"]["criteria"]["policy_alone_did_not_complete_in_its_baseline_run"] == "gained 0, not gained 1 of 1 comparable"
    assert ok["ops"] == ["bounds", "check", "continuation", "run_python"]
    assert ok["launches"] == [{"label": "ts2_score1_v1", "n": 1, "budgets": [1100], "programs": ["/w/programs/v1.py"], "stages": ["S2"], "cap_s": 10800.0, "kind": "continuation_score"}]
    assert "continuation/ts2_score1_v1/case_01/outcome.json" in ok["exports"] and ok["trusted"] == ["runs/ts2_score1_v1/continuation_trusted.json"] and ok["used_h"] == 600 / 3600
    cnt = toolhost(a[0], "count", *a[1:])
    assert [x["ran"] for x in cnt["results"]] == [True] * 3 + [False] * 2 and "3 continuation scores" in cnt["results"][3]["detail"] and len(cnt["launches"]) == 3
    for sc, want in (("gpu", "GPU allowance"), ("disk", "disk guard"), ("storage", "disk guard: storage allowance"), ("busy", "another simulator"), ("libs_mismatch", "do not match"), ("libs_error", "fail closed")):
        x = toolhost(a[0], sc, *a[1:])
        assert not x["results"][0]["ran"] and want in x["results"][0]["detail"] and not x["launches"] and not x["exports"], sc
    rc = toolhost(a[0], "rc1", *a[1:])
    assert rc["results"][0]["ran"] and rc["results"][0]["result"] is None and "did not finish" in rc["results"][0]["detail"] and rc["trusted"] and not rc["exports"]
    lk = toolhost(a[0], "leak", *a[1:])
    assert lk["results"][0]["result"]["outcomes"]["evidence"].startswith("not available") and not lk["exports"]


# ------------------------------------------------------------------ text, launcher, manifest, resources, frozen components
def test_agent_instructions_are_the_generated_text_and_leak_nothing():
    import m10_ts2 as M
    t = M.prompt()
    assert (M.DOCS / "agent_instructions.txt").read_text() == t + "\n"
    low = t.lower()
    for w in ("block", "pad", "stack", "seed", "contact", "lever", "press", "push", "flip", "toggle", "privileged", "actuat", "local_score", "hand-back to the policy is required"):
        assert w not in low, w
    assert not re.search(r"\b14\d{3}\b", t) and "Nobody has told you what goes wrong" in t and "1,100 steps from the first call" in t and "at most 3 in this session" in t and f"in each of the {M.N_ITEMS} situations" in t
    assert '"completed" when it judges its work done' in t and "does not have to use its whole step budget" in t and "a call is not a sign that anything is wrong" in t
    assert all(x in t for x in M.LIBRARY_IDS) and "a version that lost a situation the policy alone completes is not recommended" in t


def test_launcher_is_the_s1_launcher_with_only_the_client_changed():
    a = (TS.LAUNCHER).read_text().splitlines()
    b = (ROOT / "docs/scale001/m10/turn_switch/s2/run_ts2.sh").read_text().splitlines()
    assert b[0] == a[0] and b[2:] == [x.replace("$R/m10_ts_client.py", "$R/m10_ts2_client.py") for x in a[1:]] and "m10_ts2_client.py" in "\n".join(b)


def test_resources_caps_and_feasibility():
    import m10_ts2 as M
    import m10_ts2_panel as P
    assert P.worst_h(8) == 0.75 and round(P.expected_h(8), 3) == 0.552 and P.worst_h(13) == M.WORST_H and M.N_ITEMS <= 13
    assert M.CAPS["gpu_h_cap"] == 3.0 and M.CAPS["simulator_runs_cap"] == M.CONT_MAX == 3 and M.CAPS["api_usd_cap"] == 5.0 and M.CAPS["model_requests_cap"] == 30
    assert M.CAPS["extra_storage_gb"] == 0.3 and M.CFG["max_cost_usd"] == 5.0 and M.CFG["max_requests"] == 30 and M.CFG["max_saves"] == M.CFG["max_score_calls"] == 3
    assert 2 * M.WORST_H <= M.CAPS["gpu_h_cap"] < 3 * M.WORST_H                     # two scores guaranteed by the guard; the third depends on actual durations
    assert P.caps_prep()["gpu_h_cap"] == 0.75 and P.caps_prep()["api_usd"] == 0 and P.caps_prep()["retries"] == 0
    f = M.feasibility()
    assert f["fits"] and f["lowest_results_read_at_cap"] >= 2


def test_launch_and_prep_refuse_without_written_authorization(tmp_path, monkeypatch):
    import m10_ts2 as M
    import m10_ts2_panel as P
    monkeypatch.setattr(M, "AUTH", tmp_path / "none.json")
    with pytest.raises(SystemExit, match="no grant from the user"):
        M.launch()
    monkeypatch.setattr(P, "PREP_AUTH", tmp_path / "none.json")
    assert P.prep_refusal() == "no preparation authorization from the user"
    with pytest.raises(SystemExit):
        P.prep()
    (tmp_path / "a.json").write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {"other": 1}}))
    monkeypatch.setattr(P, "PREP_AUTH", tmp_path / "a.json")
    assert "different files" in P.prep_refusal()


def test_grant_proposal_names_the_robots_programs_with_their_hashes():
    import m7_library_execution as LX
    import m10_ts2 as M
    g = M.grant_proposal()
    assert sorted(g["programs"]) == sorted(M.LIBRARY_IDS) and all(len(v) == 64 for v in g["programs"].values())
    assert LX.grant_refusal(g, M.EXPERIMENT) is not None and LX.grant_refusal(grant(), M.EXPERIMENT) is None


@needs_panel
def test_manifest_binds_modules_data_and_text():
    import m10_ts2 as M
    m = M.manifest()
    assert "missing" not in m["modules_sha256"].values() and m["data_sha256"]["items.json"] != "missing" and m["instructions_sha256"] == sha(M.DOCS / "agent_instructions.txt")
    assert m["modules_sha256"]["acquisition_harness_v2.py"] == "5073d15c8defcc8288511366f1eb3888bf2a809c226bc46fff5d1c4840073f5d"
    assert m["modules_sha256"]["scale001_m4_simguard.py"].startswith("d61d58e8") and m["caps"] == M.CAPS and m["feasibility"]["fits"]


def test_frozen_components_are_unchanged():
    assert sha(ROOT / "acquisition_harness_v2.py") == "5073d15c8defcc8288511366f1eb3888bf2a809c226bc46fff5d1c4840073f5d"
    assert sha(ROOT / "scale001_m4_simguard.py").startswith("d61d58e8")
    assert sha(ROOT / "docs/scale001/m10/turn_switch/S0_CALLING_RULE.md").startswith("50a2081c")
    out = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", "m10_ho.py", "m10_ho_resume.py", "m10_ho_calling.py", "m10_ts_client.py", "m10_ts_s1.py", "m10_e2e.py",
                          "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4.py", "m7_library_execution.py", "m10_compose3.py", "scale001_m4a1_coder.py", "ag001_coder.py"],
                         capture_output=True, text=True, cwd=str(ROOT)).stdout
    assert out == ""


# ------------------------------------------------------------------ turn 82: provenance audit of the built agent folder's runtime inputs
needs_agent = pytest.mark.skipif(not (ROOT.parent / "external/scale001/out/m10ts2/agent/index.json").exists(), reason="S2 agent folder not built")


@needs_policy
@needs_agent
def test_npz_provenance_audit_passes_on_the_agent_folder_and_catches_tampering(tmp_path):
    code = """import json, shutil, sys, numpy as np
sys.path.insert(0, sys.argv[1])
import m10_ts2_panel as P, m10_ts2_npz_audit as A, m10_ts_s1 as TS
ok = A.audit()
t = __import__('pathlib').Path(sys.argv[2]) / 'agent'
shutil.copytree(P.AGENT, t)
o = dict(np.load(t / 'case_02/trigger_obs.npz')); o['joint_measured'] = o['joint_measured'] + 0.01; o['extra'] = np.asarray(14100); np.savez(t / 'case_02/trigger_obs.npz', **o)
bad = A.audit(t)
print(json.dumps({'ok': ok['findings'], 'n': len(ok['cases_audited']), 'bad': [f for r in bad['rows'] for f in r['findings']]}))"""
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT), str(tmp_path)], capture_output=True, text=True, timeout=600, env=ENV, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-2000:]
    d = json.loads(p.stdout.strip().splitlines()[-1])
    assert d["ok"] == 0 and d["n"] == 8
    assert "trigger_obs.npz: key 'extra' has no declared source" in d["bad"] and any("14100" in f for f in d["bad"]) and any("joint_measured differs" in f for f in d["bad"])


# ------------------------------------------------------------------ turn 83: amendment 1 (expanded preservation coverage, matched-baseline pairs)
def brec(success, ok=True, step=None):
    return {"success": success, "fidelity": {"ok": ok}, "success_step": step}


def test_amended_pairs_follow_the_matched_baseline_not_s1():
    X = SC.paired_x
    assert X(brec(True), brec(True))["paired"] == "kept" and X(brec(True), brec(False)) == {"paired": "lost", "comparable": True, "counted": True}
    assert X(brec(False), brec(True))["paired"] == "gained" and X(brec(False), brec(False))["paired"] == "not_gained"     # S1 success never makes this a loss
    for b, c in ((brec(True, ok=False), brec(False)), (brec(False), brec(True, ok=False))):
        assert X(b, c) == {"paired": "invalid_reconstruction", "comparable": False, "counted": False}
    assert [SC.consistency(a, b) for a, b in ((True, True), (False, False), (True, False), (False, True))] == ["success_both", "failure_both", "variable", "variable"]


def test_amended_totals_and_recommendation_report_gains_by_consistency():
    its = [{"opaque": k, "consistency": c} for k, c in (("a", "failure_both"), ("b", "variable"), ("c", "success_both"), ("d", "variable"), ("e", "failure_both"))]
    base = {"a": brec(False), "b": brec(False), "c": brec(True), "d": brec(True), "e": brec(False, ok=False)}
    cand = {"a": brec(True), "b": brec(True), "c": brec(True), "d": brec(True), "e": brec(True)}
    t = SC.totals_x(cand, base, its)
    assert t["matched_success"] == {"comparable": 2, "kept": 2, "lost": 0} and t["matched_failure"] == {"comparable": 2, "gained": 2, "not_gained": 0}
    assert t["invalid_reconstruction"] == ["e"] and t["gained_by_consistency"] == {"success_both": 0, "failure_both": 1, "variable": 1}
    lost = SC.totals_x({**cand, "d": brec(False)}, base, its)
    assert lost["lost_by_consistency"]["variable"] == 1
    only_var = SC.totals_x({**cand, "a": brec(False)}, base, its)
    r = SC.recommendation_x([{"version": 1, "complete": True, "totals": lost}, {"version": 2, "complete": True, "totals": only_var}, {"version": 3, "complete": True, "totals": t}])
    assert [x["why_not"] for x in r["versions"]] == ["an observed comparable loss", None, None] and r["recommended"] == 3
    assert r["versions"][1]["gained_by_consistency"] == {"success_both": 0, "failure_both": 0, "variable": 1}
    fb = SC.feedback_x({k: SC.agent_record_x({**cand[k], "outcome": "x", "calls": {}, "call_endings": {}, "steps_under_program": 0, "policy_steps_after_handback": None,
                                               "grippers_open_at_handback": None, "grippers_open_at_end": None, "frames": []}, base[k], t["pairs"][k]) for k in cand}, t, "l")
    text = json.dumps(fb)
    assert "consistency" not in text and "variable" not in text and "failure_both" not in text and "not comparable" in fb["outcomes"]["items"]["e"]


def test_added_seeds_follow_the_frozen_rule():
    import m10_ts2_panel as P
    s1 = json.loads((TS.DOCS / "s1_result.json").read_text())
    assert P.added_seeds(s1) == P.ADD_SEEDS == (14007, 14008, 14014, 14015, 14017)
    succ = {e["seed"] for e in s1["episodes"] if e["success"] and e["steps"] > 100}
    assert succ == set(P.ADD_SEEDS) | {14001, 14002, 14004} and 14004 not in P.ADD_SEEDS and not set(P.ADD_SEEDS) & set(range(14100, 14140))


@needs_panel
def test_expanded_panel_keeps_the_earlier_evidence_and_hides_which_situations_were_added():
    import m10_ts2_panel as P
    x = P.load_x()
    its = x["items"]
    assert len(its) == 13 and [i["opaque"] for i in its] == [f"case_{k:02d}" for k in range(1, 14)] and x["added_seeds"] == list(P.ADD_SEEDS)
    assert [i["seed"] for i in its] == P.x_order([i["seed"] for i in its]) and {i["seed"] for i in its if i["added"]} == set(P.ADD_SEEDS)
    old = {i["opaque"]: i for i in P.load()["items"]}
    for i in its:
        if not i["added"]:
            o = old[i["prep_case"]]
            assert {k: v for k, v in o.items() if k != "opaque"} == {k: v for k, v in i.items() if k not in ("opaque", "prep_case", "added", "baseline_run")}
            assert sha(P.XPREFIX / f"{i['opaque']}.jsonl") == sha(P.PREFIX / f"{i['prep_case']}.jsonl")
        else:
            assert i["s1"]["success"] and i["expect"]["row"]["step"] == 100 and i["baseline_run"] == "ts2_prep2"
            rows = [json.loads(v) for v in open(P.XPREFIX / f"{i['opaque']}.jsonl")]
            assert [r["step"] for r in rows] == list(range(1, 101))
    assert sha(P.ITEMS).startswith("6825c227")                                           # the frozen 8-situation panel is unchanged
    plan = json.loads((P.XDIR / "plans_prep2.json").read_text())
    assert plan == SC.plans([i for i in its if i["added"]], "F", P.XPREFIX, TS.ABSTAIN, stage="S2_prep") and len(plan) == 5
    assert all(p["budget_after_trigger"] == 1100 and p["replay"]["until"] == 100 for p in plan)
    with pytest.raises(SystemExit):
        P.build_expanded()


def test_go_no_go_is_the_frozen_coverage_rule():
    import m10_ts2_panel as P
    its = [{"opaque": f"c{k}"} for k in range(10)]
    good = {**{f"c{k}": brec(True, step=s) for k, s in enumerate((107, 150, 250, 600))}, **{f"c{k}": brec(False) for k in range(4, 9)}, "c9": brec(True, ok=False, step=300)}
    g = P.go_no_go(its, good)
    assert g["go"] and g["preservation"] == ["c0", "c1", "c2", "c3"] and g["preservation_after_step_200"] == ["c2", "c3"] and g["invalid_reconstruction"] == ["c9"]
    assert not P.go_no_go(its, {**good, "c3": brec(True, ok=False, step=600)})["checks"]["preservation"]            # an invalid one never counts
    assert not P.go_no_go(its, {**good, "c2": brec(True, step=180)})["checks"]["preservation_after_step_200"]
    assert not P.go_no_go(its, {**good, **{f"c{k}": brec(True, step=120) for k in (4, 5)}})["checks"]["improvement"]
    m = P.go_no_go(its, {k: v for k, v in good.items() if k != "c8"})
    assert not m["go"] and m["missing"] == ["c8"] and P.GO_RULE == {"min_preservation": 4, "min_preservation_after_step_200": 2, "min_improvement": 4}


def test_expanded_baseline_matches_each_situation_to_its_own_run():
    import m10_ts2_panel as P
    its = [{"opaque": "case_01", "added": False, "prep_case": "case_04", "s1": {"success": False}}, {"opaque": "case_02", "added": True, "prep_case": None, "s1": {"success": True}}]
    out = P.expanded_baseline(its, {"case_04": {**brec(True, step=527)}}, {"case_02": {**brec(False)}})
    assert out["case_01"]["consistency"] == "variable" and out["case_01"]["situation"] == "case_01" and out["case_02"]["consistency"] == "variable"
    assert P.expanded_baseline(its, {}, {}) == {}


@needs_panel
def test_expansion_launch_is_gated_and_runs_once(tmp_path, monkeypatch):
    import m10_ts2_panel as P
    monkeypatch.setattr(P, "PREP2_AUTH", tmp_path / "none.json")
    assert P.prep2_refusal() == "no expansion-launch authorization from the user"
    with pytest.raises(SystemExit):
        P.prep2()
    m = P.manifest_prep2()
    assert m["caps"]["episodes"] == 5 and m["caps"]["gpu_h_cap"] == 0.5 and m["caps"]["extra_storage_gb"] == 0.05 and m["caps"]["api_usd"] == 0 and m["go_rule"] == P.GO_RULE
    assert "missing" not in m["files_sha256"].values() and "missing" not in m["data_sha256"].values() and len([k for k in m["data_sha256"] if "prefix" in k]) == 13
    (tmp_path / "a.json").write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": m}))
    monkeypatch.setattr(P, "PREP2_AUTH", tmp_path / "a.json")
    if (P.RUNS / P.PREP2_LABEL).exists() or P.XBASE.exists():          # the real launch ran (turn 84): it cannot run again
        assert "runs once" in P.prep2_refusal()
    monkeypatch.setattr(P, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(P, "XBASE", tmp_path / "baseline.json")
    assert P.prep2_refusal() is None
    (tmp_path / "runs" / P.PREP2_LABEL).mkdir(parents=True)
    assert "runs once" in P.prep2_refusal()
    (tmp_path / "runs" / P.PREP2_LABEL).rmdir()
    (tmp_path / "baseline.json").write_text("{}")
    assert "runs once" in P.prep2_refusal()


@needs_panel
def test_expanded_agent_folder_takes_each_case_from_its_matched_run(tmp_path):
    import m10_ts2_panel as P
    if not (P.AGENT / "index.json").exists():
        pytest.skip("earlier agent folder not present")
    its = P.load_x()["items"]
    old = next(i for i in its if not i["added"])
    new = next(i for i in its if i["added"])
    prep2 = tmp_path / "prep2"
    src = prep2 / "record" / f"ep00_seed{new['seed']}" / "trigger_inputs"
    src.mkdir(parents=True)
    (src / "history.npz").write_bytes(b"h")
    (src / "obs.npz").write_bytes(b"o")
    (prep2 / "record/episodes.jsonl").write_text(json.dumps({"episode": 0, "seed": new["seed"], "plan": {"situation": new["opaque"]}}) + "\n")
    out = P.build_agent_x([old, new], prep2, tmp_path / "agent_x")
    a = tmp_path / "agent_x"
    assert [c["offline_check_inputs"] for c in out["cases"]] == [True, True] and (a / new["opaque"] / "trigger_obs.npz").read_bytes() == b"o"
    assert sha(a / old["opaque"] / "history.npz") == sha(P.AGENT / old["prep_case"] / "history.npz")
    assert json.loads((a / "panel.json").read_text())["situations"] == [old["opaque"], new["opaque"]] and out["library"] == ["cap_1efe54cf8c5d", "cap_58481ab9a5f1", "cap_90284a70d9c9"]
    assert SC.leak_refusals(a, P.HIDDEN, npz_keys=lambda p: []) == []
