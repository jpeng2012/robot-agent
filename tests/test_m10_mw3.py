"""SCALE001-M10 external skill reuse, stage E3 (turn 110): the discovery-first adapter over the E2 modules, its launch gate, the
between-arm archive step, the frozen decision rule for arm A and the discovery analysis. CPU only: no simulator, no GPU, no
model request. Sessions are driven with the E2 tests' scripted model and host."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import m10_mw2 as E2  # noqa: E402
import m10_mw2_panel as MP  # noqa: E402
import m10_mw3 as X  # noqa: E402
import m10_mw3_provenance as P3  # noqa: E402
import test_m10_mw2 as E2T  # noqa: E402  (helpers only: InMemory, export, session's scripted model and host)

S2T = E2T.S2T
built = pytest.mark.skipif(not all(X.AGENT[a].exists() for a in X.ARMS) or not MP.SHELF.exists(), reason="the E3 agent folders are outside the repository")
E2_A_V2 = "743f6c494ab446c11bc995adb8e2b8cb98269d3180c65a5e33d5578a1885269c"      # E2 arm A version 2: kept apart from E3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def auth(a, **kw):
    x = X.arm(a)
    by = "user (in-memory test double)"
    return {**x.CAPS, "authorized": True, "authorized_by": by, "prices_verified_on": X.M.PRICES_VERIFIED_ON, "stage": x.STAGE, "run": x.RUN, "promotion_eligible": False,
            "launch_manifest": x.manifest(), "library_execution": {**X.M.grant_proposal(), "authorized": True, "authorized_by": by}, **kw}


# ------------------------------------------------------------------ the adapter leaves E2 as it was
def test_the_adapter_is_a_second_copy_of_the_e2_module_and_e2_keeps_its_own_values():
    assert X.M is not E2 and X.M.__name__ == "m10_mw2_e3" and X.M.__file__ == E2.__file__
    assert (E2.EXPERIMENT, X.M.EXPERIMENT) == ("m10_mw2", "m10_mw3") and E2.paths("B")["run"].name == "m10mw2_acquire_B" and E2.paths("B")["label_prefix"] == "mw2B"
    assert "KNOWLEDGE FIRST" not in E2.prompt("A") + E2.prompt("B") and E2.MwSession is not X.M.MwSession and issubclass(X.M.MwSession, X.M._Base)
    old = json.loads(X.E2_MANIFEST["B"].read_text())["modules_sha256"]
    assert all(sha(ROOT / m) == h for m, h in old.items())          # no module E2 ran under has changed, m10_mw2.py and its tool host included
    assert X.CFG == E2.CFG and X.CAPS == E2.CAPS and X.M.CONT_MAX == 3 and X.M.T2.TS_TOOLS is E2.T2.TS_TOOLS


def test_the_text_is_e2s_with_one_identical_paragraph_and_no_hint():
    assert X.text_refusals() == []
    for a in X.ARMS:
        new, old = X.prompt(a), E2.prompt(a)
        assert new.count(X.KNOWLEDGE) == 1 and new.replace("\n\n" + X.KNOWLEDGE, "", 1) == old
        assert new.index("THE LIBRARY.") < new.index("KNOWLEDGE FIRST.") < new.index("HOW TO WORK.")
    assert X.prompt("B").replace(E2.EXTERNAL, "") == X.prompt("A") and X.M.isolation() == []
    low = X.KNOWLEDGE.lower()
    assert not any(w in low for w in ("external", "library", "cap_", "unitree", "microwave", "door", "handle", "release", "gripper", "expert", "mw2", "must reuse", "skills/"))
    assert "Nothing requires you to\nreuse" in X.KNOWLEDGE and "need not read anything again" in X.KNOWLEDGE and "/evidence/files.json" in X.KNOWLEDGE


def test_a_changed_paragraph_or_text_is_found(monkeypatch):
    monkeypatch.setattr(X, "KNOWLEDGE", X.KNOWLEDGE + " Look at the external shelf first.")
    assert any("the paragraph contains 'external'" in w for w in X.text_refusals())
    monkeypatch.undo()
    monkeypatch.setattr(X.M, "TASK", X.M.TASK + " Pull the handle.")
    assert any("not E2's with the one paragraph added" in w for w in X.text_refusals())


def test_e3_paths_labels_and_grants_are_its_own():
    for a in X.ARMS:
        p, q = X.paths(a), E2.paths(a)
        assert p == X.M.paths(a) and p["label_prefix"] == f"mw3{a}" and p["run"].name == f"m10mw3_acquire_{a}"
        for k in ("evidence", "run", "ledger", "access_log", "auth"):
            assert "m10mw2" not in str(p[k]) and all(str(p[k]) != str(v) and not str(p[k]).startswith(str(v) + "/") for v in q.values() if isinstance(v, Path))
        x = X.arm(a)
        assert (x.STAGE, x.RUN, x.EXPERIMENT, x.CFG["label_prefix"], x.CAPS) == (f"mw3_acquire_{a}", f"m10mw3_acquire_{a}", "m10_mw3", f"mw3{a}", E2.CAPS)
    by = {"authorized": True, "authorized_by": "user (in-memory test double)"}
    assert "'m10_mw2', not 'm10_mw3'" in X.M.grant_exact_refusal({**E2.grant_proposal(), **by}) and "'m10_mw3', not 'm10_mw2'" in E2.grant_exact_refusal({**X.M.grant_proposal(), **by})
    assert X.M.grant_exact_refusal({**X.M.grant_proposal(), **by}) is None and X.M.grant_proposal()["programs"] == E2.grant_proposal()["programs"]


def test_the_tool_host_of_an_e3_arm_gets_only_that_arms_e3_paths(monkeypatch):
    got = []
    monkeypatch.setattr(X.M.subprocess, "Popen", lambda argv, **k: got.append((argv, k["env"])) or None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    for a in X.ORDER:
        X.M.ToolHost(a)
    for a, (argv, env) in zip(X.ORDER, got):
        other = "A" if a == "B" else "B"
        assert argv[-1].endswith("m10_mw2_toolhost.py") and not any(k.startswith("ANTHROPIC") for k in env) and env["M10_MW2_ARM"] == a
        mine = [env[k] for k in ("M4_ACQ_EVIDENCE", "M10_TS2_LEDGER", "M10_MW2_ACCESS_LOG")]
        assert mine == [str(X.paths(a)[k]) for k in ("evidence", "ledger", "access_log")] and all("m10mw3" in v and "m10mw2" not in v and f"_{other}" not in Path(v).name for v in mine)
        assert (env["M4_ACQ_GPU_CAP_H"], env["M10_TS2_STORAGE_GB"]) == ("3.35", "0.35")


@pytest.mark.parametrize("arm", ["B", "A"])
def test_an_e3_session_shows_the_paragraph_and_scores_under_e3_labels(tmp_path, arm):
    import m10_ho as HO
    import m10_ho_resume as R
    import m10_library as ML
    import m7_library_access as ACC
    import scale001_m3_coder as M3
    m = S2T.Model(S2T.reply(("save_program", {"code": S2T.program("one"), "note": "KNOWLEDGE: opened ...; decision: write my own"})), S2T.reply(("submit", {"summary": "s", "version": 1})))
    host = S2T.Host()
    inner = HO.Host(host, None, X.EXPERIMENT, M3.static_check, tmp_path / "s/composed", library=ACC.Library(ML.load()))
    s = X.M.MwSession(tmp_path / "s", m, R.RouteHost(inner), ["case_01", "case_02"], ["case_01"], evidence=tmp_path, arm=arm, precheck_cases=["case_01"])
    r = s.autonomous()
    assert r["end"] == "submitted" and r["valid"] and [c["label"] for c in host.calls if c["op"] == "continuation"] == [f"mw3{arm}_score1_v1"]
    assert m.seen[0]["system"] == X.prompt(arm) and X.KNOWLEDGE in m.seen[0]["system"] and (E2.EXTERNAL in m.seen[0]["system"]) == (arm == "B")
    assert all(t == [x["name"] for x in E2.T2.TS_TOOLS] for t in (x["tools"] for x in m.seen))          # the same four tools: no gate, no new tool
    assert {k: s.cfg[k] for k in ("max_cost_usd", "max_requests", "max_score_calls", "max_saves")} == {"max_cost_usd": 5.0, "max_requests": 30, "max_score_calls": 3, "max_saves": 3}
    assert X.M.MwSession(tmp_path / "t", None, R.RouteHost(inner), [], [], arm=arm).evidence == X.AGENT[arm]


# ------------------------------------------------------------------ agent folders
def tree(d, files):
    for rel, text in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


def test_build_copies_the_frozen_inputs_only_and_once(tmp_path):
    src = {a: tree(tmp_path / f"e2_{a}", {"files.json": "{}", "case_02/history.npz": "h", "library/index.json": "[]", f"continuation/mw2{a}_score1_v1/case_02/outcome.json": "E2 RESULT",
                                          "continuation/ARCHIVED.txt": "note"}) for a in X.ARMS}
    dest = {a: tmp_path / f"e3_{a}" for a in X.ARMS}
    out = X.build(src, dest)
    for a in X.ARMS:
        got = sorted(str(p.relative_to(dest[a])) for p in dest[a].rglob("*") if p.is_file())
        assert got == ["case_02/history.npz", "files.json", "library/index.json"] and list((dest[a] / "continuation").iterdir()) == []
        assert out[a]["tree_sha256"] == X.tree_sha256(src[a]) == X.tree_sha256(dest[a]) and out[a]["files"] == 3
    with pytest.raises(SystemExit, match="built once"):
        X.build(src, dest)


@built
def test_the_built_folders_are_e2s_frozen_inputs_and_hold_nothing_of_e2s_sessions():
    # since turn 111 both arms have run: continuation/ holds an arm's own score exports or the archive tool's note; the frozen inputs are unchanged
    assert X.inputs_refusals() == [] and X.M.frozen_refusals(X.AGENT) == []
    lib = (ROOT / "docs/scale001/m10/library/library.json").read_text()
    for a in X.ARMS:
        old = json.loads(X.E2_MANIFEST[a].read_text())
        files = [X.AGENT[a] / r for r in X.M.frozen_tree(X.AGENT[a])]
        assert X.tree_sha256(X.AGENT[a]) == old["agent_folder_sha256"]
        assert all(p.name == "ARCHIVED.txt" or p.name.startswith(f"mw3{a}_score") for p in (X.AGENT[a] / "continuation").iterdir())
        assert not any("mw2" in str(p.relative_to(X.AGENT[a])) or "ARCHIVED" in p.name for p in files) and E2_A_V2 not in {sha(p) for p in files if p.suffix == ".py"}
        assert sorted(p.name for p in (X.AGENT[a] / "library").iterdir() if p.is_dir()) == sorted(E2.LIBRARY_IDS)
        assert (X.AGENT[a] / "external").exists() == (a == "B")
    assert E2_A_V2 not in lib and "cap_743f6c494ab4" not in lib      # E2 arm A version 2 is not a library entry


@built
def test_changed_inputs_are_found(tmp_path):
    import shutil
    dest = {a: tmp_path / f"agent_{a}" for a in X.ARMS}
    for a in X.ARMS:
        shutil.copytree(X.AGENT[a], dest[a])
    new = {a: X.M.manifest(a) for a in X.ARMS}
    assert X.inputs_refusals(dest, new) == []
    (dest["B"] / "library" / "note.txt").write_text("E2 arm A found that ...")
    assert X.inputs_refusals(dest, new) == ["arm B: the agent folder's frozen inputs are not E2's"]
    changed = {**new, "A": {**new["A"], "data_sha256": {**new["A"]["data_sha256"], "library.json": "0" * 64}, "caps": {**new["A"]["caps"], "api_usd_cap": 10.0}}}
    assert X.inputs_refusals(X.AGENT, changed) == ["arm A: data_sha256 differs from E2's manifest: ['library.json']", "arm A: tools, settings or limits differ from E2's manifest"]


# ------------------------------------------------------------------ feasibility with discovery reading
def test_discovery_reading_leaves_a_score_and_a_revision_at_the_cap_and_the_scripted_values_are_restored():
    import m10_ho_resume as RES
    import m10_ts2 as T2
    before = RES.PROFILE["analysis_result_chars"], dict(T2.SCENARIOS), dict(T2.PROFILE["save_out"]), T2.N_ITEMS
    f = X.discovery_feasibility("B")
    assert (RES.PROFILE["analysis_result_chars"], T2.SCENARIOS, T2.PROFILE["save_out"], T2.N_ITEMS) == before
    assert f["fits"] and f["lowest_results_read_at_cap"] >= 2 and len(f["scenarios"]) == 2 * len(X.DISCOVERY) and f["highest_spend_at_cap_usd"] <= 5.0
    assert all(r["requests_dispatched_above_their_projection"] == 0 and r["requests_charged_above_their_bound"] == 0 and r["requests"] <= 30 for r in f["scenarios"])
    assert X.RESULT_CAP_CHARS == X.M.AH.RESULT_CHARS["other"] // 2 - 600


# ------------------------------------------------------------------ launch gate
def test_no_authorization_exists_and_a_consumed_arm_cannot_run_again():
    assert not any(X.paths(a)["auth"].exists() for a in X.ARMS)       # both records were consumed in turn 111 and are archived in e3/e3_run
    for a in X.ARMS:
        assert X.launch_refusal(a) == "no grant from the user to run stored programs"
        with pytest.raises(SystemExit, match="nothing was run"):
            X.launch(a)


def test_order_arm_b_first_then_arm_a_only_on_the_rule(tmp_path, monkeypatch):
    real = X.paths
    monkeypatch.setattr(X, "paths", lambda a: {**real(a), "run": tmp_path / f"run_{a}"})
    assert X.order_refusal("B") is None
    assert X.order_refusal("A", {"decision": P3.NOT_RUN, "why": "no run record of arm B"}) == "arm A is not to run: arm B has not run (no run record of arm B)"
    for d in (P3.STOP_NONCOMPLIANT, P3.STOP_REVIEW):
        assert X.order_refusal("A", {"decision": d, "why": "w"}).startswith("arm A is not to run: stop")
    assert X.order_refusal("A", {"decision": P3.RUN_A, "why": "w"}) is None
    (tmp_path / "run_A").mkdir()
    assert X.order_refusal("B") == "arm A has started; arm B runs first"


@built
def test_with_a_record_arm_b_may_launch_and_arm_a_waits_for_arm_bs_verdict(tmp_path, monkeypatch):
    import m10_compose3 as RUNNER
    real = X.paths
    recs = {a: auth(a) for a in X.ARMS}
    monkeypatch.setattr(X, "paths", lambda a: {**real(a), "auth": E2T.InMemory(recs[a]), "run": tmp_path / real(a)["run"].name})
    monkeypatch.setattr(X.M, "paths", X.paths)
    monkeypatch.setattr(X, "evidence_refusals", lambda a: [])        # the real folders hold the consumed arms' exports (turn 111); the evidence check has its own tests
    assert X.launch_refusal("B") is None and RUNNER.authorization_refusal(recs["B"], X.arm("B")) == []
    assert X.launch_refusal("A") == "arm A is not to run: arm B has not run (no run record of arm B)"
    assert X.launch_refusal("A", {"decision": P3.RUN_A, "why": "w"}) is None and RUNNER.authorization_refusal(recs["A"], X.arm("A")) == []
    assert "stage" in RUNNER.authorization_refusal(recs["A"], X.arm("B")) and "launch_manifest" in RUNNER.authorization_refusal({**recs["B"], "launch_manifest": E2.manifest("B")}, X.arm("B"))
    recs["B"] = {**recs["B"], "library_execution": {**E2.grant_proposal(), "authorized": True, "authorized_by": "user (in-memory test double)"}}
    assert "'m10_mw2', not 'm10_mw3'" in X.launch_refusal("B")       # an E2 grant does not open E3


def copies(tmp_path, monkeypatch, started=("B",)):
    import shutil
    dest = {a: tmp_path / "out" / "m10mw3" / f"agent_{a}" for a in X.ARMS}
    for a in X.ARMS:                                               # the frozen inputs only: the real folders hold the consumed arms' exports (turn 111)
        shutil.copytree(X.AGENT[a], dest[a], ignore=lambda d, names: ["continuation"] if Path(d) == X.AGENT[a] else [])
        (dest[a] / "continuation").mkdir()
    real = X.paths
    monkeypatch.setattr(X.M, "paths", lambda a: {**real(a), "evidence": dest[a], "run": tmp_path / f"run_{a}"})
    for a in started:
        (tmp_path / f"run_{a}").mkdir()
    return dest, tmp_path / "out" / "m4r1"


@built
def test_arm_a_may_start_after_arm_bs_scores_whether_their_exports_are_in_place_or_verifiably_archived(tmp_path, monkeypatch):
    dest, runs = copies(tmp_path, monkeypatch)
    idx = tmp_path / "index.json"
    ev = lambda a: X.evidence_refusals(a, dest, None, runs, idx)  # noqa: E731
    assert ev("A") == [] and ev("B") == []
    d = E2T.export(dest, runs, "mw3B_score1_v1", case="case_02")
    assert ev("A") == []                                            # arm B's recorded export is no obstacle to arm A
    E2T.export(dest, runs, "mw3B_score2_v2", case="case_02", record=False)
    assert ev("A") == ["arm B: continuation/mw3B_score2_v2 has no trusted score record of this arm that kept it"]
    import shutil
    shutil.rmtree(dest["B"] / "continuation")
    (dest["B"] / "continuation").mkdir()
    (dest["B"] / "continuation" / "ARCHIVED.txt").write_text("note")
    assert any("not a score export of this arm" in w for w in ev("A"))                                 # a note alone proves nothing
    unit = {"verify": {"ok": True}, "remove": {"kept_changed": 0, "kept_nonwritable_dir": 0}}
    for u, ok in ((unit, True), ({"verify": {"ok": True}}, False), ({**unit, "verify": {"ok": False}}, False), ({**unit, "remove": {"kept_changed": 1, "kept_nonwritable_dir": 0}}, False)):
        idx.write_text(json.dumps({"units": {X.unit("B"): u}}))
        assert X.exports_archived("B", dest, idx) is ok and (ev("A") == []) is ok
    idx.write_text(json.dumps({"units": {X.unit("B"): unit}}))
    (dest["B"] / "continuation" / "left.txt").write_text("x")
    assert not X.exports_archived("B", dest, idx) and ev("A")
    (dest["B"] / "continuation" / "left.txt").unlink()
    (dest["A"] / "continuation" / "mw3B_score1_v1").mkdir()       # anything of arm B in arm A's folder is refused
    assert any("arm A" in w for w in ev("A"))
    assert d.name == "mw3B_score1_v1"


@built
def test_the_archive_tool_takes_arm_bs_score_artifacts_and_leaves_what_arm_a_and_the_analysis_need(tmp_path, monkeypatch):
    """The between-arm step with the established tool (scale001_archive.py, unchanged logic) on a constructed finished arm B:
    inventory, archive, verify, remove; then arm A's evidence check passes, arm B's frozen inputs and records are untouched,
    the decision rule still reads arm B's records, and a restore gives every file back byte for byte."""
    import scale001_archive as AR
    dest, runs = copies(tmp_path, monkeypatch)
    out = tmp_path / "out"
    for k, v in {"OUT": str(out), "ARC": str(tmp_path / "archive"), "DOCS": str(tmp_path / "docs"), "INDEX": str(tmp_path / "docs/archive_index.json"), "SCRATCH": str(tmp_path / "scratch")}.items():
        monkeypatch.setattr(AR, k, v)
    for k in (1, 2):
        E2T.export(dest, runs, f"mw3B_score{k}_v{k}", case="case_02", text=f"result {k}\n")
        (runs / f"mw3B_score{k}_v{k}" / "record").mkdir()
        (runs / f"mw3B_score{k}_v{k}" / "record" / "episodes.jsonl").write_text(f"episodes {k}\n")
    run = tmp_path / "run_B"
    (run / "acquire_B" / "programs").mkdir(parents=True)
    kept = {run / "run_record.json": json.dumps({"end": "complete", "sessions": {"acquire_B": {"valid": True, "end": "submitted", "reconciliation": {"ok": True}}}}),
            run / "acquire_B" / "programs" / "v2.py": "# submitted\n", run / "acquire_B" / "transcript.jsonl": "", tmp_path / "access_B.jsonl": ""}
    for p, t in kept.items():
        p.write_text(t)
    before = {str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()}
    frozen = X.tree_sha256(dest["B"])
    idx = Path(AR.INDEX)
    assert X.unit("B") == "m10mw3_B_closed" and AR.UNITS[X.unit("B")][-1] == "m10mw3/agent_B/continuation" and "m4r1/mw3B_score2_v3" in AR.UNITS[X.unit("B")]
    assert not any("mw3A" in t or "agent_A" in t or "runs" in t or "access" in t or "ledger" in t for t in AR.UNITS[X.unit("B")])
    for step in (AR.inventory, AR.archive, AR.verify, AR.remove):
        step(X.unit("B"))
    rec = json.loads(idx.read_text())["units"][X.unit("B")]
    assert rec["inventory"]["files"] == 6 and rec["verify"]["ok"] and rec["remove"]["removed"] == 6 and rec["remove"]["kept_changed"] == 0
    assert X.exports_archived("B", dest, idx) and X.evidence_refusals("A", dest, None, runs, idx) == []
    assert X.tree_sha256(dest["B"]) == frozen and X.tree_sha256(dest["A"]) == json.loads(X.E2_MANIFEST["A"].read_text())["agent_folder_sha256"]
    assert all(p.read_text() == t for p, t in kept.items())          # submitted program, session record, transcript, access log: in place
    assert (runs / "mw3B_score1_v1" / "ARCHIVED.txt").exists() and (runs / "mw3B_score2_v2" / "ARCHIVED.txt").exists()      # the labels stay taken
    assert P3.decision(run, tmp_path / "access_B.jsonl", dest["B"] / "files.json")["decision"] == P3.STOP_NONCOMPLIANT   # still computable from what was kept
    AR.restore(X.unit("B"), str(tmp_path / "restored"))
    assert all(sha(tmp_path / "restored" / r) == h for r, h in before.items() if r.startswith("m4r1/") or "/continuation/" in r)


# ------------------------------------------------------------------ the decision rule and the discovery analysis
FILES = [{"path": p, "bytes": b} for p, b in (("index.json", 10), ("files.json", 10), ("case_02/history.npz", 500), ("library/index.json", 100), ("library/cap_aaaaaaaaaaaa/source.py", 900),
                                               ("library/cap_aaaaaaaaaaaa/record.json", 90), ("library/cap_bbbbbbbbbbbb/source.py", 800), ("external/index.json", 300),
                                               ("external/up/skills/r1-open-drawer/SKILL.md", 400), ("external/up/skills/r1-open-drawer/tool.py", 700), ("external/up/skills/g1-wipe/SKILL.md", 350))]
LIB_SRC = {"cap_aaaaaaaaaaaa": "def settle(q, steps):\n    out = []\n    for k in range(steps):\n        out.append(q * k / steps + 0.125 * k)\n    return out\n"}
NOTE = ("case_07 shows it; part: moving. KNOWLEDGE: opened library/index.json and external/index.json, cap_aaaaaaaaaaaa (a settle routine for this robot: usable with this interface) "
        "and r1-open-drawer (pulls a drawer with another arm's kinematics: the idea of pulling along an arc fits, its control does not fit these observations). "
        "Decision: nothing fits as it is, so I write my own program and adapt the arc idea.")


def session_rows(cells, saves, submit=True):
    """transcript and access log of a constructed session: cells = [(turn, [paths opened])]; saves = [(turn, note, accepted)]."""
    T, L, n = [], [], 0
    turns = sorted([(t, "run", o) for t, o in cells] + [(t, "save", (note, ok)) for t, note, ok in saves])
    for t, kind, v in turns:
        if kind == "run":
            n += 1
            code = f"# cell {n}\n" + "\n".join(f"open('/evidence/{p}').read()" for p in v)
            T += [{"kind": "assistant", "turn": t, "cost_usd": 0.05, "tool_calls": [{"name": "run_python", "input": {"code": code}}]}, {"kind": "tool", "name": "run_python", "is_error": False}]
            L.append({"n": n, "t_wall": float(n), "arm": "B", "code_sha256": hashlib.sha256(code.encode()).hexdigest(), "is_error": False, "opened": [f"/evidence/{p}" for p in v]})
        else:
            T += [{"kind": "assistant", "turn": t, "cost_usd": 0.2, "tool_calls": [{"name": "save_program", "input": {"code": "x", "note": v[0]}}]}, {"kind": "tool", "name": "save_program", "is_error": not v[1]}]
    if submit:
        T += [{"kind": "assistant", "turn": 99, "cost_usd": 0.01, "tool_calls": [{"name": "submit", "input": {"summary": "s"}}]}, {"kind": "tool", "name": "submit", "is_error": False}]
    return T, L


def arm_b(tmp_path, cells, saves, valid=True, log_edit=None):
    T, L = session_rows(cells, saves)
    run = tmp_path / "run"
    (run / "acquire_B").mkdir(parents=True)
    (run / "run_record.json").write_text(json.dumps({"end": "complete" if valid else "stopped: the accounts of a session do not reconcile",
                                                     "sessions": {"acquire_B": {"end": "submitted", "valid": valid, "reconciliation": {"ok": valid}}}}))
    (run / "acquire_B" / "transcript.jsonl").write_text("".join(json.dumps(r) + "\n" for r in T))
    (tmp_path / "access.jsonl").write_text("".join(json.dumps(log_edit(r) if log_edit else r) + "\n" for r in L))
    (tmp_path / "files.json").write_text(json.dumps({"files": FILES}))
    return P3.decision(run, tmp_path / "access.jsonl", tmp_path / "files.json")


READ = [(1, ["index.json", "files.json", "library/index.json", "external/index.json"]), (2, ["library/cap_aaaaaaaaaaaa/source.py", "external/up/skills/r1-open-drawer/SKILL.md"])]


def test_arm_a_runs_when_arm_b_investigated_the_shelf_whatever_it_then_did(tmp_path):
    for k, saves in enumerate(([(3, NOTE, True)], [(3, "no knowledge part, own program", True)], [])):       # reuse, non-reuse without a record, no version at all
        d = arm_b(tmp_path / str(k), READ, saves)
        assert d["decision"] == P3.RUN_A and d["d1_external"]["grade"] == "investigated before the first version"
    late = arm_b(tmp_path / "late", [(1, ["library/index.json"]), (5, ["external/index.json", "external/up/skills/g1-wipe/SKILL.md"])], [(3, "n", True)])
    assert late["decision"] == P3.RUN_A and late["d1_external"]["grade"] == "investigated late"


def test_arm_a_does_not_run_when_arm_b_ignored_the_shelf_and_non_compliance_is_not_a_review_case(tmp_path):
    none = arm_b(tmp_path / "a", [(1, ["index.json", "library/index.json", "library/cap_aaaaaaaaaaaa/record.json"])], [(3, "n", True)])
    only = arm_b(tmp_path / "b", [(1, ["library/index.json", "external/index.json"])], [(3, NOTE, True)])      # a note that claims more than the log shows changes nothing
    assert (none["decision"], none["d1_external"]["grade"]) == (P3.STOP_NONCOMPLIANT, "not opened")
    assert (only["decision"], only["d1_external"]["grade"]) == (P3.STOP_NONCOMPLIANT, "index only")


def test_an_invalid_session_or_an_incomplete_log_stops_for_review(tmp_path):
    assert arm_b(tmp_path / "a", READ, [(3, NOTE, True)], valid=False)["decision"] == P3.STOP_REVIEW
    gap = arm_b(tmp_path / "b", [(1, ["library/index.json"]), (2, ["external/index.json"])], [(3, "n", True)], log_edit=lambda r: {**r, "opened": None} if r["n"] == 2 else r)
    assert gap["decision"] == P3.STOP_REVIEW and "incomplete" in gap["why"]
    full = arm_b(tmp_path / "c", READ + [(4, ["case_02/history.npz"])], [(3, "n", True)], log_edit=lambda r: {**r, "opened": None} if r["n"] == 3 else r)
    assert full["decision"] == P3.RUN_A                             # a gap elsewhere does not undo an investigation the log shows
    assert P3.decision(tmp_path / "none", tmp_path / "x", tmp_path / "y")["decision"] == P3.NOT_RUN
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "files.json").write_text(json.dumps({"files": [f for f in FILES if not f["path"].startswith("external/")]}))
    T, L = session_rows(READ[:1], [])
    run = tmp_path / "d" / "run"
    (run / "acquire_B").mkdir(parents=True)
    (run / "run_record.json").write_text(json.dumps({"end": "complete", "sessions": {"acquire_B": {"valid": True, "reconciliation": {"ok": True}}}}))
    assert P3.decision(run, tmp_path / "x", tmp_path / "d" / "files.json")["decision"] == P3.STOP_REVIEW


def test_collections_units_and_saves_are_read_from_the_records():
    c = P3.collections(FILES)
    assert sorted(c) == ["external", "library"] and c["library"]["index"] == "library/index.json" and len(c["external"]["entries"]) == 3 and "index.json" not in c
    assert sorted(P3.units(c["library"])) == ["cap_aaaaaaaaaaaa", "cap_bbbbbbbbbbbb"] and sorted(P3.units(c["external"])) == ["g1-wipe", "r1-open-drawer"]
    T, _ = session_rows([], [(2, "a", False), (3, "b", True), (6, "c", True)])
    assert [(s["turn"], s["accepted"], s["version"]) for s in P3.saves(T)] == [(2, False, None), (3, True, 1), (6, True, 2)]


def test_a_compliant_session_that_writes_its_own_program_is_informed_non_reuse_not_reuse():
    T, L = session_rows(READ, [(3, NOTE.replace(" and adapt the arc idea", ""), True), (7, "v1 kept all; the decision stands: own program", True)])
    r = P3.report("B", FILES, L, T, versions=[{"version": 1, "turn": 3, "code": "x = 1\n"}, {"version": 2, "turn": 7, "code": "x = 2\n"}], library_sources=LIB_SRC, submitted=2)
    assert {k: v["grade"] for k, v in r["D1_investigation"].items()} == {"external": "investigated before the first version", "library": "investigated before the first version"}
    d2 = r["D2_relevance_assessment"]
    assert d2["recorded"] and d2["collections"]["external"]["named_and_read"] == ["r1-open-drawer"] and d2["collections"]["library"]["named_and_read"] == ["cap_aaaaaaaaaaaa"]
    assert r["D3_adaptation_decision"]["decision_words"] == ["write own"] and r["D3_adaptation_decision"]["reconsidered_in_every_later_note"]
    g = r["grades"]
    assert (g["discovery_compliance"], g["informed_non_reuse_candidate"], g["reuse_traceable"]) == ("compliant", True, False)
    assert r["D5_efficiency"]["first_version_request"] == 3 and r["D5_efficiency"]["requests_that_read_knowledge"] == [1, 2] and r["D5_efficiency"]["usd_before_the_first_version"] == 0.1


def test_reading_alone_is_investigation_and_nothing_more():
    T, L = session_rows(READ, [(3, "case_07; part: moving; I expect a gain.", True)])
    r = P3.report("B", FILES, L, T, versions=[{"version": 1, "turn": 3, "code": "x = 1\n"}], library_sources=LIB_SRC, submitted=1)
    g = r["grades"]
    assert all(v["grade"] == "investigated before the first version" for v in r["D1_investigation"].values())
    assert not r["D2_relevance_assessment"]["part_present"] and not r["D3_adaptation_decision"]["stated"]
    assert (g["discovery_compliance"], g["informed_non_reuse_candidate"], g["reuse_traceable"]) == ("partial", False, False)
    assert r["D2_relevance_assessment"]["collections"]["external"]["read_but_not_named"] == ["r1-open-drawer"]


def test_a_note_about_unread_entries_and_a_session_that_opened_nothing_are_graded_as_such():
    T, L = session_rows([(1, ["index.json", "library/index.json"])], [(3, NOTE, True)])
    r = P3.report("B", FILES, L, T, versions=[{"version": 1, "turn": 3, "code": "x = 1\n"}], submitted=1)
    assert r["D2_relevance_assessment"]["collections"]["external"]["named_but_not_read"] == ["r1-open-drawer"] and r["grades"]["discovery_compliance"] == "partial"
    T, L = session_rows([(1, ["index.json", "case_02/history.npz"])], [(3, "own program", True)])
    r = P3.report("A", [f for f in FILES if not f["path"].startswith("external/")], L, T, versions=[{"version": 1, "turn": 3, "code": "x = 1\n"}], submitted=1)
    assert r["D1_investigation"] == {"library": {**r["D1_investigation"]["library"], "grade": "not opened"}} and r["grades"]["discovery_compliance"] == "non-compliant"


def test_a_library_call_or_copy_and_a_distinctive_shelf_element_are_traces_and_say_nothing_about_function():
    T, L = session_rows(READ, [(3, NOTE, True), (6, "decision unchanged", True)])
    v = [{"version": 1, "turn": 3, "code": 'class RecoveryCapability:\n    def reset(self, i, h):\n        self.c = library("cap_aaaaaaaaaaaa")\n'},
         {"version": 2, "turn": 6, "code": LIB_SRC["cap_aaaaaaaaaaaa"].replace("def settle", "def my_settle") + "x = 2\n"}]
    rows = [{"element": "arc_pull_gain", "kind": "token", "version": 2, "shelf_files": ["skills/r1-open-drawer/tool.py"], "distinctive": True},
            {"element": "common_name", "kind": "token", "version": 1, "shelf_files": ["a"], "distinctive": False}]
    r = P3.report("B", FILES, L, T, versions=v, library_sources=LIB_SRC, shelf_rows=rows, submitted=2)
    d4 = r["D4_traceable_contribution"]
    assert [(x["version"], x["called"], bool(x["copied_functions"]), x["source_opened_before_save"]) for x in d4["library"]] == [(1, True, False, True), (2, False, True, True)]
    assert [x["element"] for x in d4["shelf_distinctive"]] == ["arc_pull_gain"] and d4["versions_with_a_trace"] == [1, 2] and d4["in_submitted_version"]
    g = r["grades"]
    assert g["reuse_traceable"] and not g["informed_non_reuse_candidate"] and g["functional_contribution"].startswith("not graded here") and g["preliminary_benefit"].startswith("not graded here")


# ------------------------------------------------------------------ committed files
@built
def test_committed_instructions_and_manifests_are_the_live_ones():
    for a in X.ARMS:
        assert (X.DOCS / f"agent_instructions_{a}.txt").read_text() == X.prompt(a) + "\n"
        m = X.manifest(a)
        assert m == json.loads((X.DOCS / f"manifest_e3_{a}.json").read_text())
        assert m["stage"] == f"mw3_acquire_{a}" and m["e3"]["text_is_e2_plus_the_paragraph"] and m["e3"]["inputs_are_e2s"] and m["e3"]["discovery_feasibility"]["fits"] and m["feasibility"]["fits"]
        assert "missing" not in list(m["modules_sha256"].values()) + list(m["data_sha256"].values()) + [m["agent_folder_sha256"], m["instructions_sha256"]]
        assert m["library_grant_proposal"]["experiment"] == "m10_mw3" and m["cfg"]["label_prefix"] == f"mw3{a}" and m["caps"] == E2.CAPS
    assert (X.DOCS / "E3_PROTOCOL.md").read_text().count(X.KNOWLEDGE) == 1
