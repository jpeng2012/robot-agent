"""SCALE001-M10 external skill reuse, stage E4 (turn 113): the abstraction-and-grounding adapter over the E2 and E3 modules, its
launch gate, the frozen principle list and reference set, the evidence order and the T1 to T5 report. CPU only: no simulator,
no GPU, no model request. Sessions are driven with the E2 tests' scripted model and host."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import m10_mw2 as E2  # noqa: E402
import m10_mw2_panel as MP  # noqa: E402
import m10_mw3 as E3  # noqa: E402
import m10_mw4 as X  # noqa: E402
import m10_mw4_provenance as P4  # noqa: E402
import test_m10_mw2 as E2T  # noqa: E402  (helpers only: InMemory, the scripted model and host)

S2T = E2T.S2T
built = pytest.mark.skipif(not X.AGENT["B"].exists() or not MP.SHELF.exists(), reason="the E4 agent folder is outside the repository")
BY = {"authorized": True, "authorized_by": "user (in-memory test double)"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ the adapter leaves E2 and E3 as they were
def test_the_adapter_is_its_own_copy_of_the_e2_module_and_e2_and_e3_keep_their_values():
    assert X.M is not E2 and X.M is not E3.M and X.M.__name__ == "m10_mw2_e4" and X.M.__file__ == E2.__file__
    assert (E2.EXPERIMENT, E3.M.EXPERIMENT, X.M.EXPERIMENT) == ("m10_mw2", "m10_mw3", "m10_mw4")
    assert "TRANSFER NOTE" not in E2.prompt("B") + E3.prompt("B") + E3.prompt("A") and E3.paths("B")["label_prefix"] == "mw3B"
    old = json.loads(X.E2_MANIFEST.read_text())["modules_sha256"]
    assert all(sha(ROOT / m) == h for m, h in old.items())          # no module E2 ran under has changed
    e3 = json.loads(X.E3_MANIFEST.read_text())["modules_sha256"]
    assert all(sha(ROOT / m) == e3[m] for m in ("m10_mw3.py", "m10_mw3_provenance.py", "m10_mw2_provenance.py"))     # nor E3's own
    assert X.CFG == E2.CFG and X.CAPS == E2.CAPS and X.M.T2.TS_TOOLS is E2.T2.TS_TOOLS
    assert {k: X.CFG[k] for k in ("max_cost_usd", "max_requests", "max_saves", "max_score_calls", "max_wall_s")} == {"max_cost_usd": 5.0, "max_requests": 30, "max_saves": 3, "max_score_calls": 3, "max_wall_s": 21600}
    assert (X.CAPS["gpu_h_cap"], X.CAPS["extra_storage_gb"]) == (3.35, 0.35)


def test_the_text_is_e3s_with_the_transfer_text_after_the_unchanged_discovery_paragraph_and_no_hint():
    assert X.text_refusals() == []
    new, old = X.prompt(), E3.prompt("B")
    assert X.KNOWLEDGE is E3.KNOWLEDGE and new.count(X.KNOWLEDGE) == 1 and new.count(X.TRANSFER) == 1 and new.replace("\n\n" + X.TRANSFER, "", 1) == old
    assert new.index("KNOWLEDGE FIRST.") < new.index("KNOWLEDGE IN DEPTH.") < new.index("TRANSFER NOTE.") < new.index("HOW TO WORK.")
    t = X.TRANSFER
    for part in ("(1) PRINCIPLE", "(2) SOURCE-SPECIFIC", "(3) MAPPING", "(4) EVIDENCE", "implementation notes,\nexamples or lessons", "You need not read everything",
                 "before you\nwrite the program lines that rely on it", "run_python call made before you save", "Nothing requires you to reuse", "cannot be mapped is a valid result"):
        assert part in t, part
    low = t.lower()
    assert not any(w in low for w in ("external", "unitree", "microwave", "door", "hinge", "handle", "gripper", "expert", "mw2", "mw3", "must reuse", "skills/", "lessons.md", "skill.md"))
    assert X.M.isolation() == [] and P4.HEADING == X.HEADING and all(p in t for p in P4.PARTS)


@pytest.mark.parametrize("extra, found", [(" Start with the lessons.md of the microwave skill.", "microwave"), (" Follow the arc of the hinge.", "hinge"), (" As in E3, release first.", "release")])
def test_a_hint_in_the_transfer_text_or_a_changed_discovery_paragraph_is_found(monkeypatch, extra, found):
    monkeypatch.setattr(X, "TRANSFER", X.TRANSFER + extra)
    assert any(found in w for w in X.text_refusals())
    monkeypatch.undo()
    monkeypatch.setattr(X, "KNOWLEDGE", X.KNOWLEDGE + " Read everything.")
    assert "the KNOWLEDGE paragraph is not the one in E3's committed manifest" in X.text_refusals()


def test_e4_paths_labels_and_grants_are_its_own():
    p = X.paths("B")
    assert p == X.M.paths("B") and p["label_prefix"] == "mw4B" and p["run"].name == "m10mw4_acquire_B" and p["evidence"] == X.AGENT["B"]
    for q in (E2.paths("B"), E3.paths("B"), E2.paths("A"), E3.paths("A")):
        for k in ("evidence", "run", "ledger", "access_log", "auth"):
            assert all(str(p[k]) != str(v) and not str(p[k]).startswith(str(v) + "/") for v in q.values() if isinstance(v, Path))
    x = X.stage()
    assert (x.STAGE, x.RUN, x.EXPERIMENT, x.CFG["label_prefix"], x.CAPS, x.names()) == ("mw4_acquire_B", "m10mw4_acquire_B", "m10_mw4", "mw4B", E2.CAPS, ["acquire_B"])
    assert "'m10_mw2', not 'm10_mw4'" in X.M.grant_exact_refusal({**E2.grant_proposal(), **BY}) and "'m10_mw3', not 'm10_mw4'" in X.M.grant_exact_refusal({**E3.M.grant_proposal(), **BY})
    assert "'m10_mw4', not 'm10_mw3'" in E3.M.grant_exact_refusal({**X.M.grant_proposal(), **BY}) and X.M.grant_exact_refusal({**X.M.grant_proposal(), **BY}) is None
    assert X.M.grant_proposal()["programs"] == E2.grant_proposal()["programs"]       # the original library's three programs


def test_the_tool_host_gets_only_e4_paths(monkeypatch):
    got = []
    monkeypatch.setattr(X.M.subprocess, "Popen", lambda argv, **k: got.append((argv, k["env"])) or None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    X.M.ToolHost("B")
    argv, env = got[0]
    assert argv[-1].endswith("m10_mw2_toolhost.py") and not any(k.startswith("ANTHROPIC") for k in env) and env["M10_MW2_ARM"] == "B"
    mine = [env[k] for k in ("M4_ACQ_EVIDENCE", "M10_TS2_LEDGER", "M10_MW2_ACCESS_LOG")]
    assert mine == [str(X.paths("B")[k]) for k in ("evidence", "ledger", "access_log")] and all("m10mw4" in v and "m10mw2" not in v and "m10mw3" not in v for v in mine)
    assert (env["M4_ACQ_GPU_CAP_H"], env["M10_TS2_STORAGE_GB"]) == ("3.35", "0.35")


def test_an_e4_session_shows_the_text_and_scores_under_e4_labels(tmp_path):
    import m10_ho as HO
    import m10_ho_resume as R
    import m10_library as ML
    import m7_library_access as ACC
    import scale001_m3_coder as M3
    m = S2T.Model(S2T.reply(("save_program", {"code": S2T.program("one"), "note": "KNOWLEDGE: ...; TRANSFER NOTE: implements none"})), S2T.reply(("submit", {"summary": "s", "version": 1})))
    host = S2T.Host()
    inner = HO.Host(host, None, X.EXPERIMENT, M3.static_check, tmp_path / "s/composed", library=ACC.Library(ML.load()))
    s = X.M.MwSession(tmp_path / "s", m, R.RouteHost(inner), ["case_01", "case_02"], ["case_01"], evidence=tmp_path, precheck_cases=["case_01"])
    r = s.autonomous()
    assert r["end"] == "submitted" and r["valid"] and [c["label"] for c in host.calls if c["op"] == "continuation"] == ["mw4B_score1_v1"]
    assert m.seen[0]["system"] == X.prompt() and X.TRANSFER in m.seen[0]["system"] and E2.EXTERNAL in m.seen[0]["system"]
    assert all(t == [x["name"] for x in E2.T2.TS_TOOLS] for t in (x["tools"] for x in m.seen))          # the same four tools: no gate, no new tool
    assert X.M.MwSession(tmp_path / "t", None, R.RouteHost(inner), [], []).evidence == X.AGENT["B"]


# ------------------------------------------------------------------ agent folder
def tree(d, files):
    for rel, text in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


def test_build_copies_the_frozen_inputs_only_and_once(tmp_path):
    src = tree(tmp_path / "e2_B", {"files.json": "{}", "case_02/history.npz": "h", "library/index.json": "[]", "continuation/mw2B_score1_v1/case_02/outcome.json": "E2 RESULT", "continuation/ARCHIVED.txt": "n"})
    out = X.build(src, tmp_path / "e4_B")
    got = sorted(str(p.relative_to(tmp_path / "e4_B")) for p in (tmp_path / "e4_B").rglob("*") if p.is_file())
    assert got == ["case_02/history.npz", "files.json", "library/index.json"] and list((tmp_path / "e4_B/continuation").iterdir()) == []
    assert out == {"files": 3, "tree_sha256": X.tree_sha256(src)}
    with pytest.raises(SystemExit, match="built once"):
        X.build(src, tmp_path / "e4_B")


@built
def test_the_built_folder_is_e2s_frozen_arm_b_inputs_and_holds_nothing_of_earlier_sessions_or_of_the_evaluation():
    old = json.loads(X.E2_MANIFEST.read_text())
    assert X.tree_sha256(X.AGENT["B"]) == old["agent_folder_sha256"] == E3.tree_sha256(E3.AGENT["B"])
    assert X.inputs_refusals() == [] and X.exposure_refusals() == []
    assert [p.name for p in (X.AGENT["B"] / "continuation").iterdir()] == ["ARCHIVED.txt"]          # the consumed session's score exports, archived as m10mw4_B_closed (turn 117)
    u = json.loads((ROOT / "docs/scale001/archive/archive_index.json").read_text())["units"]["m10mw4_B_closed"]
    assert u["verify"]["ok"] is True and u["remove"]["kept_changed"] == 0 and u["remove"]["kept_nonwritable_dir"] == 0
    assert X.evidence_refusals() == ["arm B: continuation/ARCHIVED.txt is not a score export of this arm"]        # the frozen gate knows no archive: a relaunch is refused on this too
    names = [str(p.relative_to(X.AGENT["B"])) for p in X.AGENT["B"].rglob("*") if p.is_file() and "continuation" not in p.relative_to(X.AGENT["B"]).parts]
    assert not any(w in n for n in names for w in ("mw2", "mw3", "E4_", "reference_set", "e2_run", "e3_run")) and sum(n.startswith("external/") for n in names) == 296
    lib = sorted(p.name for p in (X.AGENT["B"] / "library").iterdir() if p.is_dir() and p.name.startswith("cap_"))
    assert lib == sorted(E2.grant_proposal()["programs"]) and not any(c in lib for c in ("cap_743f6c494ab4", "cap_e3581c95d4d7"))      # neither experimental capability


@built
def test_a_planted_earlier_program_evaluation_file_changed_input_or_link_is_found(tmp_path):
    d = tmp_path / "agent_B"
    shutil.copytree(X.AGENT["B"], d, ignore=lambda src, names: names if Path(src).name == "continuation" else [])       # the frozen inputs only: the real folder holds the consumed session's exports (turn 116)
    assert X.exposure_refusals(d) == [] and X.evidence_refusals(d) == [] and X.inputs_refusals(d, new=X.M.manifest("B")) == []
    shutil.copyfile(E3.DOCS / "e3_run/arm_A/programs/v2.py", d / "library/helper.py")
    shutil.copyfile(X.PRINCIPLES, d / "notes.json")
    (d / "mw3A_score2_v2.txt").write_text("x")
    bad = X.exposure_refusals(d)
    assert "library/helper.py has the content of v2.py" in bad and "notes.json has the content of E4_PRINCIPLES.json" in bad and "mw3A_score2_v2.txt carries an earlier stage's label" in bad
    assert "the agent folder's frozen inputs are not E2's arm B inputs" in X.inputs_refusals(d, new=X.M.manifest("B"))
    assert "files.json does not list exactly the folder's frozen files" in X.evidence_refusals(d)
    (d / "external/index2.json").symlink_to(d / "external/index.json")
    assert any(w.startswith("link external/index2.json") for w in X.evidence_refusals(d))


def test_the_trusted_files_cover_the_earlier_runs_and_the_evaluation_files():
    names = {p.name for p in X.trusted_files()}
    assert {"E4_PRINCIPLES.json", "reference_set.json", "E4_PROTOCOL.md", "E2_RESULTS.md", "E3_RESULTS.md", "experimental_capability_A_v2.json", "e3_analysis_B.json"} <= names
    progs = [p for p in X.trusted_files() if p.parent.name == "programs"]
    assert len(progs) >= 12


# ------------------------------------------------------------------ feasibility
def test_planning_scenarios_leave_two_scores_at_the_cap_the_stress_case_is_reported_and_e3s_values_are_restored():
    before = (E3.DISCOVERY, E3.NOTE_OUT, E3.M, dict(E2.T2.SCENARIOS), dict(E2.T2.PROFILE["save_out"]))
    r = X.feasibility()
    assert (E3.DISCOVERY, E3.NOTE_OUT, E3.M, dict(E2.T2.SCENARIOS), dict(E2.T2.PROFILE["save_out"])) == before
    assert r["load"] == {"run_python_result_chars": 8000, "save_reply_out_added": 2500} and len(r["scenarios"]) == 2 * len(X.SCENARIOS)
    plan = [x for x in r["scenarios"] if x["scenario"] in X.PLANNING]
    assert r["fits"] and all(x["results_read"] >= 2 and x["valid"] and x["requests"] <= 30 and x["spent_usd"] <= 5.0 for x in plan)
    assert all(x["requests_charged_above_their_bound"] == 0 and x["requests_dispatched_above_their_projection"] == 0 for x in r["scenarios"])
    assert r["stress"]["results_read"] == [x["results_read"] for x in r["scenarios"] if x["scenario"] in X.STRESS] and r["most_requests_used"] <= r["requests_max"] == 30


# ------------------------------------------------------------------ launch gate
def test_no_authorization_exists_and_the_consumed_session_cannot_run_again():
    assert not X.paths("B")["auth"].exists()                       # the record was consumed in turn 116 and is archived in e4/e4_run
    done = json.loads((X.DOCS / "e4_run/m10mw4_acquire_B_authorization_consumed.json").read_text())
    assert done["authorized"] is False and done["library_execution"]["authorized"] is False and done["status"].startswith("CONSUMED") and done["manifest_file_sha256"] == sha(X.DOCS / "manifest_e4_B.json")
    assert X.launch_refusal() == "no grant from the user to run stored programs"
    with pytest.raises(SystemExit, match="nothing was run"):
        X.launch()


@built
def test_with_a_record_the_session_may_launch_and_another_stages_grant_or_a_missing_frozen_file_is_refused(tmp_path, monkeypatch):
    import m10_compose3 as RUNNER
    x = X.stage()
    rec = {**x.CAPS, **BY, "prices_verified_on": X.M.PRICES_VERIFIED_ON, "stage": x.STAGE, "run": x.RUN, "promotion_eligible": False, "launch_manifest": x.manifest(),
           "library_execution": {**X.M.grant_proposal(), **BY}}
    real, box = X.paths, {"rec": rec}
    monkeypatch.setattr(X, "paths", lambda a: {**real(a), "auth": E2T.InMemory(box["rec"]), "run": tmp_path / real(a)["run"].name})
    monkeypatch.setattr(X.M, "paths", X.paths)
    monkeypatch.setattr(X, "evidence_refusals", lambda *a: [])     # the real folder holds the consumed session's exports (turn 116); the evidence check has its own tests
    assert X.launch_refusal() is None and RUNNER.authorization_refusal(rec, X.stage()) == []
    assert "launch_manifest" in RUNNER.authorization_refusal({**rec, "launch_manifest": E3.manifest("B")}, X.stage())
    box["rec"] = {**rec, "stage": "mw3_acquire_B"}
    assert X.launch_refusal() == "the authorization record is not E4's"
    box["rec"] = {**rec, "library_execution": {**E3.M.grant_proposal(), **BY}}
    assert "'m10_mw3', not 'm10_mw4'" in X.launch_refusal()
    box["rec"] = rec
    monkeypatch.setattr(X, "PRINCIPLES", tmp_path / "absent.json")
    assert X.launch_refusal().startswith("the principle list, the reference set or the protocol is missing")


# ------------------------------------------------------------------ the frozen principle list and the reference set
def test_the_reference_set_is_the_committed_programs_and_statements_of_the_four_earlier_sessions():
    ref = json.loads(P4.REFERENCE.read_text())
    assert P4.reference_refusals() == [] and [(s["id"], s["shelf_free"], len(s["programs"])) for s in ref["sessions"]] == [("E2_A", True, 3), ("E2_B", True, 3), ("E3_A", True, 3), ("E3_B", False, 3)]
    assert all(len(s["statements"]) == 4 and len(s["transcript_sha256"]) == 64 for s in ref["sessions"])
    ref["sessions"][0]["programs"][0]["sha256"] = "0" * 64
    assert len(P4.reference_refusals(ref)) == 1


def test_each_principles_class_is_computed_from_the_reference_set_and_an_arc_pull_is_common():
    pr = json.loads(P4.PRINCIPLES.read_text())
    got = P4.reference_check()
    assert {p["id"]: p["class"] for p in pr["principles"]} == {k: v["class"] for k, v in got.items()} == {"P1": "common", "P2": "not found", "P3": "not found", "P4": "common", "P5": "common", "P6": "process"}
    assert all(got["P1"]["programs"][k] > 0 for k in ("E2_A", "E2_B", "E3_A"))          # the hinge arc: in all three shelf-free sessions' programs
    assert not any(got["P2"]["programs"].values()) and got["P2"]["named_after_shelf_access_in"] == ["E3_B"] and not any(got["P3"]["statements"].values())
    assert pr["ordered_procedure"]["parts"] == ["P1", "P5", "P2", "P3"] and "supporting evidence, not proof" in pr["classes"]["not found"]


def test_a_principle_found_in_a_shelf_free_program_becomes_common_and_one_only_named_is_not_called_not_found(tmp_path):
    pr = json.loads(P4.PRINCIPLES.read_text())["principles"]
    ref = json.loads(P4.REFERENCE.read_text())
    (tmp_path / "v9.py").write_text("def push_inner():\n    pass\n")
    ref["sessions"][2]["programs"].append({"path": str(tmp_path / "v9.py"), "sha256": "x"})
    assert P4.reference_check(pr, ref)["P2"]["class"] == "common"
    ref = json.loads(P4.REFERENCE.read_text())
    ref["sessions"][0]["statements"].append({"request": 9, "note": "one could push the door from the inside"})
    assert P4.reference_check(pr, ref)["P2"]["class"] == "named only"


@built
def test_every_listed_source_is_the_shelf_file_with_the_recorded_hash_and_holds_the_quotation_at_its_lines():
    pr = json.loads(P4.PRINCIPLES.read_text())
    rows = [s for p in pr["principles"] for s in p["sources"]] + [pr["ordered_procedure"]["source"]]
    assert len(rows) == 13
    for s in rows:
        f = X.AGENT["B"] / s["path"]
        a, b = s["lines"]
        assert sha(f) == s["sha256"] and s["quote"] in "\n".join(f.read_text().splitlines()[a - 1:b]), s


# ------------------------------------------------------------------ transfer events, order and grades
D = "external/unitree_robotskills/skills/r1d-microwave-bread/"
SRC, STEPS, LIB = D + "references/lessons.md", D + "config/steps.yaml", "library/cap_aaaaaaaaaaaa/source.py"


def note(cite=SRC, what="finish the motion by pushing on the inner face"):
    return ("TRANSFER NOTE\n(1) PRINCIPLE: " + what + (f", from {cite}" if cite else "") + "\n(2) SOURCE-SPECIFIC: a mobile base carries the hand in\n"
            "(3) MAPPING: tool pose from the joint targets through the kinematics; no angle is observed\n(4) EVIDENCE: the tool pose keeps moving after the push starts")


NOTE = note("/evidence/" + SRC)


def rows(cells, saves):
    """transcript and access log of a constructed session: cells = [(request, [paths opened], text printed)] or, for code that
    holds a note and prints none, (request, [paths opened], code lines, recorded result); saves = [(request, note)]."""
    T, L, n = [], [], 0
    for t, kind, v in sorted([(c[0], "run", c[1:]) for c in cells] + [(t, "save", x) for t, x in saves]):
        if kind == "run":
            n += 1
            body, res = (v[1], v[2]) if len(v) == 3 else (f"print({v[1]!r})" if v[1] else "", v[1])
            code = f"# cell {n}\n" + "\n".join(f"open('/evidence/{p}').read()" for p in v[0]) + ("\n" + body if body else "")
            T += [{"kind": "assistant", "turn": t, "cost_usd": 0.05, "tool_calls": [{"name": "run_python", "input": {"code": code}}]}, {"kind": "tool", "name": "run_python", "is_error": False, "result": res}]
            L.append({"n": n, "code_sha256": hashlib.sha256(code.encode()).hexdigest(), "is_error": False, "opened": [f"/evidence/{p}" for p in v[0]]})
        else:
            T += [{"kind": "assistant", "turn": t, "cost_usd": 0.2, "tool_calls": [{"name": "save_program", "input": {"code": "x", "note": v}}]}, {"kind": "tool", "name": "save_program", "is_error": False, "result": "saved"}]
    return T, L


FILES = [{"path": p, "bytes": 10} for p in ("index.json", "files.json", "library/index.json", LIB, "external/index.json", SRC, STEPS, D + "src/steps/microwave.py",
                                            "external/unitree_robotskills/skills/r17a-marker-sort/references/lessons.md")]
HEAD = [(1, ["library/index.json", "external/index.json", LIB], "")]
READ = HEAD + [(2, [SRC], "")]
V = [{"version": 1, "turn": 4, "code": "x = 1\n"}, {"version": 2, "turn": 8, "code": "def push_inner_face():\n    pass\ndef arc_pull():\n    pass\n"}]
SAVES = [(4, "KNOWLEDGE: opened the library and the shelf; decision: adapt"), (8, "v2 implements the principle")]
P2 = {"principle": "P2", "event": 0, "version": 2}


def test_transfer_events_are_the_emitted_notes_and_the_save_notes_in_request_order_with_their_parts():
    T, _ = rows(READ + [(3, [], NOTE)], [(4, "KNOWLEDGE: opened ...; decision: adapt. v1 observes only."), (8, "v2. " + NOTE)])
    ev = P4.transfer_events(T)
    assert [(e["k"], e["request"], e["where"], e["version"]) for e in ev] == [(0, 3, "run_python", None), (1, 8, "note", 2)] and P4.not_emitted(T) == []
    p = P4.parts(ev[0]["text"])
    assert p["complete"] and p["labelled"] == list(P4.PARTS) and p["files_named"] == [SRC]
    assert P4.parts("TRANSFER NOTE (1) PRINCIPLE: x")["labelled"] == ["PRINCIPLE"] and not P4.parts("no heading")["labelled"]


@pytest.mark.parametrize("body, result", [("# print(" + repr(NOTE) + ")", ""), ("if False:\n    print(" + repr(NOTE) + ")", "done"),                 # commented out; a branch that did not run
                                          ("x = 1 / 0\nprint(" + repr(NOTE) + ")", "Traceback (most recent call last):\nZeroDivisionError: division by zero"),      # an error before the print
                                          ("print(undefined + " + repr(NOTE) + ")", "Traceback (most recent call last):\n    print(undefined + 'TRANSFER NOTE ...')\nNameError")])   # the heading only in an echoed code line
def test_code_that_holds_a_note_and_printed_none_is_no_transfer_event(body, result):
    T, L = rows(READ + [(3, [], body, result)], SAVES)
    assert P4.transfer_events(T) == [] and [x["request"] for x in P4.not_emitted(T)] == [3]
    assert P4.chronology(P4.PV3.opened(L, T), P4.transfer_events(T), V, P2, PR)["order"] == P4.NO_NOTE
    r = P4.report(FILES, L, T, V, [{**P2, "t1": True, "t2": True, "lines": "push_inner_face", "ran": True}], execution=EX, m5=M5)
    assert r["claims"][0]["T3_traceable_adaptation"] is False and r["mechanism"] != DEMONSTRATED and [x["request"] for x in r["notes_in_code_not_emitted"]] == [3]


def test_an_emitted_note_is_found_whatever_else_the_call_printed_and_under_a_decorated_heading():
    T, _ = rows(READ + [(3, [], "print('files read')\nprint(NOTE)", "files read\n=== " + NOTE)], SAVES)
    ev = P4.transfer_events(T)
    assert len(ev) == 1 and ev[0]["text"].startswith("=== TRANSFER NOTE") and P4.parts(ev[0]["text"])["complete"]


PR = json.loads(P4.PRINCIPLES.read_text())["principles"]
EX = {2: {"moved_the_robot_in": ["case_07"], "complete": True, "official_success": ["case_02"], "pairs": {"case_02": "kept"}}}
M5 = {2: {"met": True, "situations": ["case_07"], "not_measurable": []}}
DEMONSTRATED = "demonstrated for a principle not found in the reference set"


def order(cells, saves, claim, log_edit=None):
    T, L = rows(cells, saves)
    L = [log_edit(r) for r in L] if log_edit else L
    return P4.chronology(P4.PV3.opened(L, T), P4.transfer_events(T), V, claim, PR, {r["path"] for r in FILES})


def test_the_order_needs_source_then_note_then_version_by_request():
    saves = [(4, "v1"), (8, "v2. " + NOTE)]
    c = order(READ + [(3, [], NOTE)], saves, P2)
    assert (c["source_request"], c["note_request"], c["version_request"], c["order"], c["listed"], c["cited_sources"]) == (2, 3, 8, P4.ORDERED, True, [SRC])
    assert order(READ, saves, P2)["order"] == P4.SAME                                            # only in the implementing version's own note
    assert order(READ + [(9, [], NOTE)], [(4, "v1"), (8, "v2")], P2)["order"] == P4.LATE
    assert order(HEAD + [(3, [], NOTE)], saves, P2)["order"] == P4.NO_SOURCE                     # the source was never opened
    assert order(HEAD + [(3, [], NOTE), (5, [SRC], "")], saves, P2)["order"] == P4.NO_SOURCE     # opened after the note
    assert order(HEAD + [(3, [SRC], NOTE)], saves, P2)["order"] == P4.NO_SOURCE                  # opened in the request that printed the note
    assert order(READ, [(4, "v1"), (8, "v2")], {**P2, "event": None})["order"] == P4.NO_NOTE
    gap = lambda r: {**r, "opened": None} if r["n"] == 2 else r  # noqa: E731
    assert order(READ + [(3, [], NOTE)], saves, P2, gap)["order"] == P4.UNSURE
    lost = lambda r: {**r, "code_sha256": "0" * 64} if r["n"] == 2 else r  # noqa: E731       (a log row no request is matched to: not a verified open)
    assert order(READ + [(3, [], NOTE)], saves, P2, lost)["order"] == P4.NO_SOURCE


def test_the_order_uses_the_source_the_note_cites_and_no_other_listed_source_stands_in():
    early = HEAD + [(2, [STEPS], "")]                                # another listed source of P2 opened first
    assert order(early + [(3, [], note(None))], SAVES, P2)["order"] == P4.NO_CITATION                              # the note cites nothing
    assert order(early + [(3, [], note("/evidence/" + LIB))], SAVES, P2)["order"] == P4.NO_CITATION                # it cites a file that is no source of P2
    c = order(early + [(3, [], NOTE), (5, [SRC], "")], SAVES, P2)                                                   # it cites a source read after the note
    assert (c["order"], c["cited_sources"], c["cited_source_requests"], c["source_request"]) == (P4.NO_SOURCE, [SRC], {SRC: 5}, 5)
    assert order(early + [(3, [], NOTE)], SAVES, P2)["order"] == P4.NO_SOURCE                                      # it cites a source never opened
    both = note(f"/evidence/{SRC} and /evidence/{STEPS}")
    assert order(early + [(3, [], both)], SAVES, P2)["order"] == P4.NO_SOURCE                                      # two cited, one never opened
    c = order(READ + [(2, [STEPS], ""), (3, [], both)], SAVES, P2)
    assert (c["order"], c["cited_sources"], c["source_request"]) == (P4.ORDERED, sorted([SRC, STEPS]), 2)           # positive control: both cited, both opened before
    c = order(READ + [(3, [], note("lessons.md"))], SAVES, P2)                                                      # a bare name that fits two shelf files
    assert (c["order"], c["ambiguous_citations"], c["cited_sources"]) == (P4.AMBIGUOUS, ["lessons.md"], [])
    for cite in (SRC, "/evidence/external/./unitree_robotskills/skills/r1d-microwave-bread/references/lessons.md", "r1d-microwave-bread/references/lessons.md"):
        assert order(READ + [(3, [], note(cite))], SAVES, P2)["order"] == P4.ORDERED, cite                          # positive controls: one file, however it is spelled
    assert order(READ + [(3, [], note("microwave-bread/references/lessons.md"))], SAVES, P2)["order"] == P4.NO_CITATION      # not at a directory boundary


def test_a_principle_that_is_not_listed_is_ordered_only_by_the_source_its_note_cites():
    own = {"principle": "own idea", "event": 0, "version": 2, "sources": [LIB]}
    c = order(READ + [(3, [], note("/evidence/" + LIB))], SAVES, own)
    assert (c["listed"], c["source_request"], c["order"]) == (False, 1, P4.ORDERED)
    assert order(READ + [(3, [], NOTE)], SAVES, own)["order"] == P4.NO_CITATION                  # opened early, but the note cites another file
    assert order(READ + [(3, [], NOTE)], SAVES, {**own, "sources": []})["order"] == P4.NO_CITATION
    assert order(READ + [(3, [], NOTE)], SAVES, {**P2, "sources": [LIB]})["source_files"] == [s["path"] for s in PR[1]["sources"]]      # a listed principle keeps its frozen sources


def test_a_stated_principle_is_abstraction_only_and_the_mechanism_needs_every_grade_for_a_principle_not_in_the_reference_set():
    T, L = rows(READ + [(3, [], NOTE)], [(4, "KNOWLEDGE: opened the library and the shelf; decision: adapt"), (8, "v2 implements P: push_inner_face. " + NOTE)])
    said = {"principle": "P2", "event": 0, "version": None, "t1": True, "t2": True}
    r = P4.report(FILES, L, T, V, [said])
    assert r["mechanism"] == "partly: abstraction and grounding stated" and r["claims"][0]["T3_traceable_adaptation"] is False and r["claims"][0]["T5_functional_contribution"] is False
    full = {**said, "version": 2, "lines": "push_inner_face", "ran": True}
    r = P4.report(FILES, L, T, V, [full], execution=EX, m5=M5)
    c = r["claims"][0]
    assert (c["order"], c["class"], c["T3_kind"], c["T4_execution"], c["T5_functional_contribution"]) == (P4.ORDERED, "not found", "distinct", True, True)
    assert r["mechanism"] == DEMONSTRATED and r["novel_observations"] == []
    assert P4.report(FILES, L, T, V, [full], execution=EX, m5={2: {"met": False, "situations": [], "not_measurable": []}})["claims"][0]["T5_functional_contribution"] is False
    assert P4.report(FILES, L, T, V, [full], execution={2: {"moved_the_robot_in": [], "complete": True}}, m5=M5)["claims"][0]["T4_execution"] is False
    arc = {**full, "principle": "P1"}                              # the hinge arc: common, so never distinctive evidence of external reuse
    r = P4.report(FILES, L, T, V, [arc], execution=EX, m5=M5)
    assert (r["claims"][0]["class"], r["claims"][0]["T3_kind"]) == ("common", "conceptual, origin not established") and r["mechanism"] == "partly: abstraction and grounding stated"
    assert P4.report(FILES, L, T, V, [])["mechanism"] == "not demonstrated"
    assert r["pointers"]["P2"] == {"events": [0, 1], "versions": [2], "first_version": 2} and r["discovery"]["grades"]["discovery_compliance"] in ("compliant", "partial")
    assert [e["complete"] for e in r["transfer_events"]] == [True, True] and r["transfer_events"][0]["cited"] == [SRC]


# ------------------------------------------------------------------ classes: the frozen list comes first
ARC = note("/evidence/" + SRC, "the hand must follow the arc about the hinge")
GRADED = {"event": 0, "version": 2, "t1": True, "t2": True, "lines": "arc_pull", "ran": True}


def test_an_arc_pull_under_another_label_or_with_a_class_written_by_the_reviewer_is_never_distinct():
    T, L = rows(READ + [(3, [], ARC)], SAVES)
    as_p1 = P4.report(FILES, L, T, V, [{**GRADED, "principle": "P1", "class": "not found", "class_listed_after_the_session": "not found"}], execution=EX, m5=M5)
    c = as_p1["claims"][0]
    assert (c["class"], c["T3_kind"], c["T5_functional_contribution"]) == ("common", "conceptual, origin not established", True) and as_p1["mechanism"] != DEMONSTRATED
    for extra in ({"class_listed_after_the_session": "not found"}, {"class": "not found"}, {"reference_pattern": "zzz_no_such_word"}, {}):
        r = P4.report(FILES, L, T, V, [{**GRADED, "principle": "constraint following", "sources": [SRC], **extra}], execution=EX, m5=M5)
        n = r["novel_observations"][0]
        assert r["claims"] == [] and r["mechanism"] == "partly: abstraction and grounding stated" and r["mechanism_is_from"].startswith("listed principles only")
        assert n["T3_traceable_adaptation"] and n["T3_kind"].startswith("novel observation; distinctness not established") and "P1" in n["matches_listed_principles"]
        assert n["class"] == ("not found" if "reference_pattern" in extra else "not classified") and n["class_given_by_the_reviewer_and_not_used"] == sorted(set(extra.values()) - {"zzz_no_such_word"})
    r = P4.report(FILES, L, T, V, [{**GRADED, "principle": "pull on a circle", "sources": [SRC], "reference_pattern": r"\barc\b|hinge"}], execution=EX, m5=M5)
    assert r["novel_observations"][0]["class"] == "common"            # the reference set is asked, not the reviewer


def test_a_novel_observation_is_recorded_apart_and_a_listed_claim_beside_it_is_graded_as_before():
    T, L = rows(READ + [(3, [], NOTE)], SAVES)
    new = {"principle": "brace the base", "event": 0, "version": 2, "t1": True, "t2": True, "lines": "brace", "ran": True, "sources": [SRC], "statement": "hold the body still", "reference_pattern": "brace"}
    r = P4.report(FILES, L, T, V, [new, {**P2, "t1": True, "t2": True, "lines": "push_inner_face", "ran": True}], execution=EX, m5=M5)
    assert [c["principle"] for c in r["claims"]] == ["P2"] and [n["principle"] for n in r["novel_observations"]] == ["brace the base"] and r["mechanism"] == DEMONSTRATED
    n = r["novel_observations"][0]
    assert (n["listed"], n["class"], n["T4_execution"]) == (False, "not found", True) and "review_needed" in n and "P2" in n["matches_listed_principles"]   # the event's text also holds the P2 note
    assert P4.report(FILES, L, T, V, [new], execution=EX, m5=M5)["mechanism"] == "partly: abstraction and grounding stated"


def test_the_process_principle_is_graded_on_abstraction_and_grounding_only():
    T, L = rows(READ + [(3, [], note("/evidence/" + SRC, "same failure twice: change the method"))], SAVES)
    r = P4.report(FILES, L, T, V, [{**GRADED, "principle": "P6"}], execution=EX, m5=M5)
    c = r["claims"][0]
    assert (c["class"], c["T1_abstraction"], c["T2_grounding"], c["order"]) == ("process", True, True, P4.ORDERED)
    assert (c["T3_traceable_adaptation"], c["T3_kind"], c["T4_execution"], c["T5_functional_contribution"]) == (None, None, None, None)
    assert c["execution_evidence"]["status"] == P4.NOT_APPLICABLE and r["mechanism"] == "partly: abstraction and grounding stated"


def procedure(*o1, parts=("P1", "P2")):
    T, L = rows(READ + [(3, [], NOTE + "\n" + ARC)], SAVES)
    claims = [{**GRADED, "principle": k, "lines": {"P1": "arc_pull", "P2": "push_inner_face"}[k]} for k in parts] + [{"principle": "O1", "version": 2, **x} for x in o1]
    r = P4.report(FILES, L, T, V, claims, execution=EX, m5=M5)
    assert [c["principle"] for c in r["claims"]] == list(parts) and r["novel_observations"] == []        # a statement about O1 is neither a principle claim nor a novel observation
    return r["ordered_procedure"]


def test_the_ordered_procedure_is_traced_when_the_reviewer_confirms_the_arc_pull_before_the_inner_face_push():
    o = procedure({"implementation_order": ["P1", "P2"], "order_lines": "step(): arc_pull() under the threshold, then push_inner_face()"})
    assert (o["id"], o["traced_in_versions"], o["distinct"], o["order_unknown_in_versions"]) == ("O1", [2], True, [])
    v = o["versions"][0]
    assert (v["implementation_order"], v["execution_order"], v["traced"], v["distinct"]) == (P4.CONFIRMED, P4.UNKNOWN, True, True)       # what ran, and in which order, is another matter
    assert procedure({"implementation_order": ["P1", "P2"], "execution_order": ["P1", "P2"]})["versions"][0]["execution_order"] == P4.CONFIRMED
    ran_reversed = procedure({"implementation_order": ["P1", "P2"], "execution_order": ["P2", "P1"]})["versions"][0]
    assert (ran_reversed["traced"], ran_reversed["execution_order"]) == (True, P4.REVERSED)             # reported apart, never merged into 'traced'


def test_a_reversed_sequence_is_not_the_ordered_procedure():
    o = procedure({"implementation_order": ["P2", "P1"]})
    assert (o["traced_in_versions"], o["distinct"], o["order_unknown_in_versions"]) == ([], False, []) and o["versions"][0]["implementation_order"] == P4.REVERSED
    assert o["versions"][0]["distinct"] is None and (o["versions"][0]["P1_claim_with_lines"], o["versions"][0]["P2_traceable"]) == (True, True)
    assert procedure({"implementation_order": ["P2", "P1"], "execution_order": ["P1", "P2"]})["traced_in_versions"] == []     # an execution reading does not repair the implementation


@pytest.mark.parametrize("o1", [(), ({},), ({"implementation_order": None},), ({"implementation_order": "P1 then P2, probably"},), ({"implementation_order": ["P1"]},), ({"implementation_order": True},),
                                ({"implementation_order": ["P1", "P5", "P2"]},), ({"class": "not found"},), ({"execution_order": ["P1", "P2"]},),
                                ({"implementation_order": ["P1", "P2"]}, {"implementation_order": ["P2", "P1"]}), ({"implementation_order": ["P1", "P2"], "version": 1},)])
def test_an_unknown_or_ambiguous_sequence_gives_no_ordered_procedure(o1):
    o = procedure(*o1)                                              # both parts are in version 2 in every case: that alone shows no order
    assert (o["traced_in_versions"], o["distinct"], o["order_unknown_in_versions"]) == ([], False, [2])
    v = next(x for x in o["versions"] if x["version"] == 2)
    assert (v["implementation_order"], v["traced"], v["distinct"], v["P1_claim_with_lines"], v["P2_traceable"]) == (P4.UNKNOWN, False, None, True, True)


def test_a_confirmed_order_without_both_parts_is_no_ordered_procedure():
    ok = {"implementation_order": ["P1", "P2"]}
    assert procedure(ok, parts=("P1",))["traced_in_versions"] == [] and procedure(ok, parts=("P2",))["traced_in_versions"] == []
    assert procedure(ok, parts=("P1",))["versions"][0]["execution_order"] == P4.UNKNOWN


# ------------------------------------------------------------------ execution, door progress and completion, each apart
def test_execution_progress_and_completion_are_kept_apart_and_missing_evidence_is_unknown():
    T, L = rows(READ + [(3, [], NOTE)], SAVES)
    full = {**P2, "t1": True, "t2": True, "lines": "push_inner_face", "ran": True}
    go = lambda claim=full, **k: P4.report(FILES, L, T, V, [claim], **k)["claims"][0]  # noqa: E731
    c = go(execution=EX, m5=M5)
    assert [c[k]["status"] for k in ("execution_evidence", "physical_progress", "official_completion")] == ["supported", "observed", "completed in some situations"] and c["candidate_contains_adapted_mechanism"]
    c = go()                                                        # no score evidence at all
    assert (c["T3_traceable_adaptation"], c["T4_execution"], c["T5_functional_contribution"]) == (True, None, None)
    assert [c[k]["status"] for k in ("execution_evidence", "physical_progress", "official_completion")] == [P4.UNKNOWN] * 3
    c = go({**full, "ran": None}, execution=EX, m5=M5)              # the candidate moved the robot; nothing says the named lines did
    assert (c["T4_execution"], c["T5_functional_contribution"], c["execution_evidence"]["status"], c["physical_progress"]["status"]) == (None, None, P4.NOT_SHOWN, "observed")
    c = go({**full, "ran": False}, execution=EX, m5=M5)
    assert (c["T4_execution"], c["T5_functional_contribution"], c["execution_evidence"]["status"]) == (False, False, "not supported")
    still = {2: {"moved_the_robot_in": [], "complete": True, "official_success": ["case_02"], "pairs": {}}}
    c = go(execution=still, m5={2: {"met": False, "situations": [], "not_measurable": []}})
    assert (c["T4_execution"], c["T5_functional_contribution"], c["official_completion"]["status"]) == (False, False, "completed in some situations")    # completion is not execution
    c = go(execution={2: {"moved_the_robot_in": [], "complete": False}}, m5=M5)
    assert (c["T4_execution"], c["execution_evidence"]["status"]) == (None, P4.UNKNOWN)                    # an incomplete record that shows nothing is not a 'no'
    c = go(execution=EX, m5={2: {"met": False, "situations": [], "not_measurable": ["case_07"]}})
    assert (c["T4_execution"], c["T5_functional_contribution"], c["physical_progress"]["status"]) == (True, None, P4.UNKNOWN)
    c = go(execution={1: EX[2]}, m5={1: M5[2]})                     # evidence of another version does not serve
    assert (c["T4_execution"], c["T5_functional_contribution"], c["execution_evidence"]["status"]) == (None, None, P4.UNKNOWN)


def finished(tmp, monkeypatch, scored=(2,), moved=True, door=True, label_version=None, program_version=None, archived=False, drop=(), cut=None):
    """A finished E4 session on disk with its score folders, as session_report reads it: v1 observes, v2 holds push_inner_face,
    the note is printed in request 3. Returns the folder of launch folders."""
    T, L = rows(READ + [(3, [], NOTE)], SAVES)
    T.append({"kind": "agent_named_version", "version": 2})
    d, ev, runs = tmp / "runs/m10mw4_acquire_B/acquire_B", tmp / "agent_B", tmp / "m4r1"
    for x in (d / "programs", ev / "library", tmp / "access", runs):
        x.mkdir(parents=True)
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in T) + "\n")
    for v in V:
        (d / "programs" / f"v{v['version']}.py").write_text(v["code"])
    (ev / "files.json").write_text(json.dumps({"files": FILES}))
    (tmp / "access/access_B.jsonl").write_text("\n".join(json.dumps({**r, "t_wall": 0}) for r in L) + "\n")
    conts, move = [], E2T.SC.CR.ATTEMPTS[0]
    for k, v in enumerate(scored, 1):
        label = f"mw4B_score{k}_v{label_version or v}"
        conts.append({"version": v, "label": label, "turn": V[v - 1]["turn"], "ok": True})
        ang = {s: 0.05 + (0.004 * (min(s, 150) - 100) if door else 0) for s in range(100, 301)}
        shutil.move(str(E2T.progress_run(tmp / f"made{k}", ang, [(move, 50, 150)] if moved else [(E2T.SC.CR.OBSERVATION, 0, 150)])), str(runs / label))
        (runs / label / "continuation_trusted.json").write_text(json.dumps({"label": label, "program": str(d / "programs" / f"v{program_version or v}.py"), **E2T.trusted(moved)}))
        for f in drop:
            shutil.rmtree(runs / label / f) if (runs / label / f).is_dir() else (runs / label / f).unlink()
        if cut is not None:                                         # the door record loses its rows from this step on
            f = next((runs / label / "privileged").iterdir())
            f.write_text("\n".join(x for x in f.read_text().splitlines() if json.loads(x).get("step", -1) < cut) + "\n")
        if archived:
            shutil.rmtree(runs / label)
            (runs / label).mkdir()
            (runs / label / "ARCHIVED.txt").write_text("archived\n")
    (d / "ts2_record.json").write_text(json.dumps({"continuation_scores": conts}))
    real = X.paths
    monkeypatch.setattr(X, "paths", lambda a: {**real(a), "evidence": ev, "run": tmp / "runs/m10mw4_acquire_B", "access_log": tmp / "access/access_B.jsonl"})
    return runs


FULL = {**P2, "t1": True, "t2": True, "lines": "push_inner_face", "ran": True}


def grades(r):
    c = r["claims"][0]
    return tuple(c[k] for k in ("T3_traceable_adaptation", "T4_execution", "T5_functional_contribution")), tuple(c[k]["status"] for k in ("execution_evidence", "physical_progress", "official_completion"))


def test_the_session_report_reads_the_score_evidence_of_the_scored_version_itself(tmp_path, monkeypatch):
    runs = finished(tmp_path, monkeypatch)
    r = P4.session_report([FULL], runs)
    assert grades(r) == ((True, True, True), ("supported", "observed", "completed in some situations")) and r["mechanism"] == DEMONSTRATED       # T1 to T5 with nothing handed in
    assert r["score_evidence"] == {"labels": {2: "mw4B_score1_v2"}, "unavailable": {1: "this version has no score in the session's score list"}}
    c = r["claims"][0]
    assert c["execution_evidence"]["version_moved_the_robot_in"] == ["case_01"] and c["physical_progress"]["situations"] == ["case_01"] and "version and program call" in c["execution_evidence"]["granularity"]
    assert grades(P4.session_report([{**FULL, "ran": None}], runs)) == ((True, None, None), (P4.NOT_SHOWN, "observed", "completed in some situations"))     # movement of the candidate is not the function's execution
    assert P4.session_report([{**FULL, "ran": None}], runs)["mechanism"] != DEMONSTRATED


@pytest.mark.parametrize("how, expect, why", [
    (dict(scored=(1,)), ((True, None, None), (P4.UNKNOWN,) * 3), "this version has no score"),                      # only version 1 was scored: its evidence does not serve version 2
    (dict(label_version=1), ((True, None, None), (P4.UNKNOWN,) * 3), "is not this session's label for version 2"),  # a label of another version
    (dict(program_version=1), ((True, None, None), (P4.UNKNOWN,) * 3), "names the program v1.py, not v2.py"),       # a record of another program
    (dict(archived=True), ((True, None, None), (P4.UNKNOWN,) * 3), "archived: restore it first"),                   # score evidence not available
    (dict(scored=()), ((True, None, None), (P4.UNKNOWN,) * 3), "this version has no score"),
    (dict(moved=False), ((True, False, False), ("not supported", "not observed", "none completed")), None),         # the adaptation is in the candidate and never acted
    (dict(door=False), ((True, True, False), ("supported", "not observed", "completed in some situations")), None)])  # it acted and the door did not move
def test_another_versions_score_an_unexecuted_adaptation_and_missing_score_evidence_do_not_count(tmp_path, monkeypatch, how, expect, why):
    r = P4.session_report([FULL], finished(tmp_path, monkeypatch, **how))
    assert grades(r) == expect and r["mechanism"] != DEMONSTRATED
    assert why is None or why in r["score_evidence"]["unavailable"][2]


@pytest.mark.parametrize("how, door, why", [
    (dict(drop=("record/episodes.jsonl",)), P4.UNKNOWN, "no episode journal"),          # Codex's case: only the episode journal is gone
    (dict(drop=("record",)), P4.UNKNOWN, "no episode journal"),
    (dict(drop=("privileged",)), P4.UNKNOWN, None),                                     # the journal is there, the door record is not
    (dict(cut=100), P4.UNKNOWN, None),                                                  # the door record ends before the program's call
    (dict(drop=("record/episodes.jsonl",), door=False), P4.UNKNOWN, "no episode journal")])
def test_missing_door_evidence_leaves_progress_and_t5_unknown_and_keeps_the_execution_grade(tmp_path, monkeypatch, how, door, why):
    r = P4.session_report([FULL], finished(tmp_path, monkeypatch, **how))
    c = r["claims"][0]
    assert (c["T3_traceable_adaptation"], c["T4_execution"], c["T5_functional_contribution"]) == (True, True, None) and r["mechanism"] != DEMONSTRATED
    assert (c["execution_evidence"]["status"], c["physical_progress"]["status"], c["official_completion"]["status"]) == ("supported", door, "completed in some situations")
    assert why is None or why in r["score_evidence"]["unavailable"]["2: door progress"]


def test_t5_is_true_or_false_only_on_a_door_record_that_covers_the_programs_calls(tmp_path, monkeypatch):
    assert grades(P4.session_report([FULL], finished(tmp_path / "a", monkeypatch)))[0] == (True, True, True)                    # positive: the door rose under the program
    assert grades(P4.session_report([FULL], finished(tmp_path / "b", monkeypatch, door=False)))[0] == (True, True, False)       # negative: a full record shows no rise
    assert grades(P4.session_report([FULL], finished(tmp_path / "c", monkeypatch, drop=("record/episodes.jsonl",))))[0] == (True, True, None)
    unread = P4.session_report([{**FULL, "ran": None}], finished(tmp_path / "d", monkeypatch, drop=("record/episodes.jsonl",)))
    assert grades(unread) == ((True, None, None), (P4.NOT_SHOWN, P4.UNKNOWN, "completed in some situations"))


def test_without_a_score_list_the_score_evidence_is_unknown(tmp_path, monkeypatch):
    runs = finished(tmp_path, monkeypatch)
    (tmp_path / "runs/m10mw4_acquire_B/acquire_B/ts2_record.json").unlink()
    r = P4.session_report([FULL], runs)
    assert grades(r) == ((True, None, None), (P4.UNKNOWN,) * 3) and "no score list" in r["score_evidence"]["unavailable"]["session"]


# ------------------------------------------------------------------ committed files
@built
def test_committed_instructions_manifest_and_protocol_are_the_live_ones():
    assert (X.DOCS / "agent_instructions_B.txt").read_text() == X.prompt() + "\n"
    m = X.manifest()
    assert m == json.loads((X.DOCS / "manifest_e4_B.json").read_text())
    e = m["e4"]
    assert m["stage"] == "mw4_acquire_B" and e["text_is_e3_plus_the_transfer_text"] and e["inputs_are_e2s"] and e["nothing_of_earlier_sessions_or_evaluation_files"] and e["feasibility"]["fits"] and m["feasibility"]["fits"]
    assert e["control_arm"] is None and e["sessions"] == 1 and e["knowledge_paragraph_sha256"] == json.loads(X.E3_MANIFEST.read_text())["e3"]["knowledge_paragraph_sha256"]
    assert "missing" not in list(m["modules_sha256"].values()) + list(m["data_sha256"].values()) + [m["agent_folder_sha256"], m["instructions_sha256"]]
    assert m["library_grant_proposal"]["experiment"] == "m10_mw4" and m["cfg"]["label_prefix"] == "mw4B" and m["caps"] == E2.CAPS
    assert m["data_sha256"]["E4_PRINCIPLES.json"] == sha(X.PRINCIPLES) and m["data_sha256"]["reference_set.json"] == sha(X.REFERENCE)
    assert X.PROTOCOL.read_text().count(X.TRANSFER) == 1
