"""AG013 D2-N (notes-only experience memory): memory isolation, read-only evaluation memory, episode isolation, the code
check on saved notes, AG012-B's conditions preserved, budget. No model call and no simulator: a scripted model and the
stand-in server of test_ag012. The harness changes AG012's module state in its own process, so it runs in a subprocess."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
CODE = r"""
import json, os, sys, tempfile, pathlib
sys.path.insert(0, 'tests'); sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import ag001_coder as C1
import ag013_memory as M, ag012_direct as D, ag012b_direct as DB
from test_ag012 import FakeStorage, ACTS
out = {"limits_same_as_ag012b": M.LIMITS == DB.LIMITS, "max_turns": M.LIMITS["max_turns"], "cap": M.LIMITS["episode_cap_usd"], "order": M.ORDER == D.ORDER, "provider": M.PROVIDER == D.PROVIDER,
       "practice": M.PRACTICE, "base": M._BASE_BRIEFING(ACTS)}
GOOD = "Picks: params [0.5, 0.25] completed but the block did not move; `in_shelf` stayed false. Width 0.28 = block width.\n- If a pick reports completed: check the block's x, y afterwards.\n1. arm extension 0.9 held the block twice"
out["lint"] = {"good": M.notes_violations(GOOD), "fence": M.notes_violations("Use:\n```\nx\n```"), "sim": M.notes_violations("then sim.execute_skill('pick', {})"), "def": M.notes_violations("def store(b):\n    return 1"),
               "loop": M.notes_violations("- for b in blocks:"), "tick": M.notes_violations("run `store_all(blocks, 0.5)` first"), "long": M.notes_violations("a b " * 2000), "empty": M.notes_violations("  "),
               "comp": M.notes_violations("[pick(b) for b in blocks]"), "import": M.notes_violations("import math")}
t = pathlib.Path(tempfile.mkdtemp())
(t / "budget.json").write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {"AG013": 6.0}}))
seen, replies = [], {"n": 0}
SAVES = ["x = sim.observe()\nprint(x)", "NOTES-ONE pick params [0.5, 0.25] moved nothing", None, "NOTES-TWO arm extension 0.9 held the block"]
CELL = "try:\n    r = open('carry.txt').read()\nexcept Exception as e:\n    r = type(e).__name__\nprint('CARRY', 'memo' in globals(), r)\nmemo = 41\ntry:\n    open('carry.txt', 'w').write('p')\nexcept Exception as e:\n    print('no write', type(e).__name__)"
def step(system, messages, tools):
    last = messages[-1]["content"]
    said = " ".join(b.get("text", "") for b in last if isinstance(b, dict)) if isinstance(last, list) else last
    seen.append({"system": system, "n_messages": len(messages), "first": messages[0]["content"] if isinstance(messages[0]["content"], str) else None, "tools": [x["name"] for x in tools], "asked": "rewrite your notes" in said or "were not saved" in said})
    if seen[-1]["asked"]:
        s = SAVES[replies["n"]]; replies["n"] += 1
        return C1.fake_response(("tool", "run_python", {"code": "print(1)"}), usage=(3000, 400)) if s is None else C1.fake_response(("text", s), usage=(3000, 400))
    if len(messages) == 1:
        return C1.fake_response(("tool", "run_python", {"code": CELL}), usage=(2000, 300))
    return C1.fake_response(("tool", "finish", {"summary": "done"}), usage=(2000, 300))
srv = FakeStorage(blocks=2)
M.PRACTICE = M.PRACTICE[:2]
rows, notes = M.run_practice(srv, M.PRACTICE, step, t / "practice", str(t / "ledger.json"), str(t / "budget.json"))
out["practice_rows"] = [{k: r.get(k) for k in ("executed", "end", "turns", "notes_in_chars", "consolidation", "estimated_cost_usd", "scene")} for r in rows]
out["notes_after_practice"] = notes
out["v"] = [(t / "practice" / f"notes_v{k}.txt").read_text() for k in (1, 2)]
out["practice_seen"] = [x for x in seen]
out["cells_scene2"] = [json.loads(x)["result"] for x in (t / "practice" / "transcript_7_6001.jsonl").read_text().splitlines() if '"kind": "tool"' in x]
try:
    M.run_evaluation(srv, [(2, 6002)], step, t, t / "evaluation", str(t / "ledger.json"), str(t / "budget.json")); out["eval_before_freeze"] = "ran"
except SystemExit as e:
    out["eval_before_freeze"] = str(e)
info = M.freeze_notes(notes, rows, t)
try:
    M.freeze_notes("other", rows, t); out["second_freeze"] = "ran"
except SystemExit as e:
    out["second_freeze"] = str(e)
out["freeze"] = info; out["mode"] = oct(os.stat(t / "notes_frozen.txt").st_mode & 0o777)
try:
    M.run_evaluation(srv, [(2, 6002)], step, t, t / "gated", str(t / "ledger.json"), str(t / "budget.json"), gate_usd=5.99); out["gate"] = "ran"
except SystemExit as e:
    out["gate"] = str(e)
n0 = len(seen)
ev = M.run_evaluation(srv, [(2, 6002), (2, 6003)], step, t, t / "evaluation", str(t / "ledger.json"), str(t / "budget.json"))
out["eval_seen"] = seen[n0:]
out["eval_rows"] = [{k: r.get(k) for k in ("executed", "end", "turns", "notes_sha256", "arm")} for r in ev]
out["eval_cells"] = [json.loads(x)["result"] for f in ("transcript_2_6002.jsonl", "transcript_2_6003.jsonl") for x in (t / "evaluation" / f).read_text().splitlines() if '"kind": "tool"' in x]
out["notes_file_after"] = (t / "notes_frozen.txt").read_text()
out["ledger"] = [(e["what"], e["estimated_cost_usd"]) for e in json.loads((t / "ledger.json").read_text())["entries"]]
os.chmod(t / "notes_frozen.txt", 0o644); (t / "notes_frozen.txt").write_text("tampered")
try:
    M.run_evaluation(srv, [(2, 6002)], step, t, t / "tampered", str(t / "ledger.json"), str(t / "budget.json")); out["tampered"] = "ran"
except SystemExit as e:
    out["tampered"] = str(e)
(t / "small.json").write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {"AG013": 1.0}}))
r3, _ = M.run_practice(FakeStorage(), [(1, 6000)], step, t / "refused", str(t / "ledger.json"), str(t / "small.json"))
out["practice_refused"] = r3[0]
try:
    M.freeze_notes("some notes", r3, t / "refused"); out["freeze_incomplete"] = "ran"
except SystemExit as e:
    out["freeze_incomplete"] = str(e)
sys.stderr.write("RESULT" + json.dumps(out, default=str) + "\n")
"""


@pytest.fixture(scope="module")
def o():
    r = subprocess.run([sys.executable, "-c", CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in (r.stderr + r.stdout).splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-3000:]
    return json.loads(lines[0][6:])


def test_ag012bs_conditions_are_preserved_and_practice_uses_development_scenes_of_both_sizes(o):
    import ag012_direct as D
    assert o["limits_same_as_ag012b"] and o["max_turns"] == 36 and o["cap"] == 0.60 and o["order"] and o["provider"]
    assert o["practice"] == [[3, 6000], [7, 6001], [3, 6002], [7, 6003]]
    assert not {s for _, s in o["practice"]} & {s for _, s in D.ORDER}                                   # no evaluation scene is practised on
    assert D.LIMITS["max_turns"] == 12                                                                    # importing AG012 alone is unchanged


def test_saved_notes_may_be_descriptive_text_with_numbers_but_not_program_code(o):
    lint = o["lint"]
    assert lint["good"] == []
    for k in ("fence", "sim", "def", "loop", "tick", "long", "empty", "comp", "import"):
        assert lint[k], k


def test_practice_carries_only_the_checked_notes_text_from_scene_to_scene(o):
    p1, p2 = o["practice_rows"]
    assert p1["executed"] and p1["consolidation"]["saved"] and p1["consolidation"]["replies"] == 2        # code was refused once, then text was saved
    assert "a call on `sim`" in " ".join(p1["consolidation"]["refused"][0]) and o["v"][0].startswith("NOTES-ONE")
    assert p2["consolidation"]["refused"] == [["a tool was called; nothing was run"]] and o["v"][1].startswith("NOTES-TWO") and o["notes_after_practice"] == o["v"][1]
    assert p1["notes_in_chars"] == 0 and p2["notes_in_chars"] == len(o["v"][0])
    s1 = [x for x in o["practice_seen"] if "practice scene 1 of 2" in x["system"]]
    s2 = [x for x in o["practice_seen"] if "practice scene 2 of 2" in x["system"]]
    assert all(x["system"].startswith(o["base"]) and "(none yet" in x["system"] for x in s1)
    assert all(x["system"].startswith(o["base"]) and "NOTES-ONE" in x["system"] and "sim.observe()\nprint" not in x["system"] for x in s2)   # the refused code never reached a briefing
    assert s2[0]["n_messages"] == 1 and s2[0]["first"].startswith("Begin")                                # a new conversation
    assert all(x["tools"] == ["run_python", "finish"] for x in o["practice_seen"])                        # no tool can write memory; the notes are a text reply
    assert "CARRY False" in o["cells_scene2"][0] and "CARRY False p" not in o["cells_scene2"][0]          # scene 1's variable and file are gone in scene 2's interpreter


def test_evaluation_memory_is_frozen_read_only_identical_for_every_episode_and_cannot_be_written(o):
    assert "not frozen" in o["eval_before_freeze"] and "already frozen" in o["second_freeze"] and o["mode"] == "0o444"
    assert o["freeze"]["sha256"] == hashlib.sha256(o["v"][1].encode()).hexdigest()
    ev = o["eval_seen"]
    systems = {x["system"] for x in ev}
    assert len(systems) == 1 and not any(x["asked"] for x in ev)                                          # the same briefing; no consolidation after an evaluation episode
    system = systems.pop()
    assert system.startswith(o["base"]) and system.endswith(o["v"][1]) and "They cannot be changed now" in system and "practice scene" not in system
    assert all(x["tools"] == ["run_python", "finish"] for x in ev)
    starts = [x for x in ev if x["n_messages"] == 1]
    assert len(starts) == 2 and all(x["first"].startswith("Begin") for x in starts)                       # a fresh conversation per episode
    assert len(o["eval_cells"]) == 2 and all("CARRY False" in c and "CARRY False p" not in c for c in o["eval_cells"])   # a fresh interpreter: no variable or file of an earlier episode
    assert [r["arm"] for r in o["eval_rows"]] == ["D2-N", "D2-N"] and {r["notes_sha256"] for r in o["eval_rows"]} == {o["freeze"]["sha256"]}
    assert o["notes_file_after"] == o["v"][1]
    assert "do not match their frozen hash" in o["tampered"]


def test_costs_are_booked_to_ag013_with_consolidation_and_the_guards_refuse_before_any_call(o):
    what = [w for w, _ in o["ledger"]]
    assert what[0].startswith("AG013 practice scene 1 with notes consolidation") and what[1].startswith("AG013 practice scene 2") and what[2].startswith("AG013 direct execution with frozen notes") and len(what) == 4
    p1 = o["practice_rows"][0]
    assert o["ledger"][0][1] == pytest.approx(p1["estimated_cost_usd"] + p1["consolidation"]["estimated_cost_usd"], abs=1e-4) and p1["consolidation"]["estimated_cost_usd"] == pytest.approx(2 * (3000 * 4 + 400 * 20) / 1e6)
    assert "evaluation gate" in o["gate"] and "no evaluation episode is run" in o["gate"]
    r = o["practice_refused"]
    assert r["executed"] is False and "ceiling would be exceeded" in r["not_executed_because"] and "practice is incomplete" in o["freeze_incomplete"]


def test_frozen_records_are_untouched_and_nothing_of_earlier_runs_or_the_provider_reaches_the_model():
    for name in ("agent_ag012", "agent_ag012b"):
        p = json.loads((ROOT / f"docs/{name}/protocol.json").read_text())
        for f, h in p["files_sha256"].items():
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    src = (ROOT / "ag013_memory.py").read_text()
    assert src.count("C1.claude_step(") == 1 and src.index("frozen_protocol()\n        if (OUT") < src.index("C1.claude_step(")
    for w in ("ag012/pilot", "ag012b/pilot", "registry", "progress.json", "results.json", "replay", "ag011q", "PROVIDER[\"path\"]"):
        assert w not in src, w                                                                            # no earlier transcript, result, analysis or provider source is read
