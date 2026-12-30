"""SCALE001-M10 C1 acquisition harness (plan section 12.21): experience memory tools, candidate admission (static, diff,
sandboxed CPU-plant behaviour) with deliberately defective candidates, and the session's budget, reservation and
feedback-ledger rules under a scripted model. CPU only: no simulator, no paid request."""
import base64
import hashlib
import importlib.util
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
import m10_acq as Q  # noqa: E402
import m10_acq_admit as A  # noqa: E402
import m10_acq_store as ST  # noqa: E402
import m10_experience as X  # noqa: E402

_spec = importlib.util.spec_from_file_location("c1t", ROOT / "tests" / "test_scale001_m10_c1.py")
C1T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C1T)
BASE = A.BASELINE.read_text()


# ------------------------------------------------------------------ experience memory
def _root(tmp_path, n=2):
    root = tmp_path / "exp"
    for i in range(n):
        tr = C1T._trace(tmp_path / f"tr{i}", item=f"acq0{i + 1}")
        X.build("r", "c1_collect12_base", f"acq0{i + 1}", tr, C1T.ROW, C1T.LOG, C1T.PROV, root)
    X.write_manifest(root)
    return root


def _all(root):
    return {p.name for p in Path(root).iterdir() if p.is_dir()}


def test_the_store_serves_index_summary_phase_compare_and_keyframes(tmp_path):
    root = _root(tmp_path)
    assert ST.Store([("baseline", root)]).index()["experiences"] == []              # no export list: nothing is served (fail closed)
    s = ST.Store([("baseline", root)], ids=_all(root))
    idx = s.index()["experiences"]
    assert len(idx) == 2 and idx[0]["end_reason"] == "prepress_jam" and idx[0]["phases"] == ["P1", "P6"] and idx[0]["keyframes"] == 3
    eid = idx[0]["id"]
    sm = s.summary(eid)
    assert [p["phase"] for p in sm["phases"]] == ["P1", "P6"] and sm["phases"][0]["chunks"] == 1 and sm["phases"][0]["commanded_mm"] == [0.0, 0.0, -1.0]
    ph = s.phase(eid, "P1")
    assert ph["observations"] == [0] and ph["steps"][0]["eef_pose"]["position_mm"][0] == 600.0 and ph["chunks"][0]["rows"][0][2] == -1.0
    assert "error" in s.phase(eid, "P4")
    assert len(s.compare([e["id"] for e in idx])["compared"]) == 2
    meta, imgs = s.keyframes(eid, observation=0, cameras=["head"])
    assert meta["images"] == [{"observation": 0, "camera": "head"}] and len(imgs) == 1
    png = imgs[0][1]
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (320, 240)
    assert len(zlib.decompress(png[41:png.index(b"IEND") - 8])) == 240 * (1 + 320 * 3)


def test_the_store_refuses_a_tampered_root_and_records_value_coincidences_as_trusted_warnings_only(tmp_path):
    """Provenance policy (turn 18 A): a verified record's number that equals a hidden value is released; the coincidence is a
    trusted-side warning. Privileged vocabulary in a view is still withheld (fail closed)."""
    root = _root(tmp_path, 1)
    eid = next(p.name for p in root.iterdir() if p.is_dir())
    s = ST.Store([("baseline", root)], values={eid: [(0.6, "m")]}, ids={eid})   # 600.00 mm appears in the phase view's pose
    out = s.phase(eid, "P1")
    assert "withheld" not in out and out["steps"][0]["eef_pose"]["position_mm"][0] == 600.0
    assert s.warnings and s.warnings[-1]["experiences"] == [eid]
    assert "warnings" not in out and "value_coincidences" not in json.dumps(out)
    assert "withheld" in s._gate({"note": "hole_top"}, [eid])                    # trusted vocabulary: fail closed
    rec = json.loads((root / eid / "record.json").read_text())
    rec["outcome"]["end_reason"] = "x"
    (root / eid / "record.json").write_text(json.dumps(rec))
    with pytest.raises(ST.StoreError, match="manifest"):
        ST.Store([("baseline", root)], ids={eid})


# ------------------------------------------------------------------ admission: static and diff (defective candidates)
def _edit(old, new, src=BASE):
    assert src.count(old) == 1, old
    return src.replace(old, new)


STATIC_DEFECTS = {
    "loosened_insert_force": ('"insert_soft_n": [18.0, 18.0],', '"insert_soft_n": [18.0, 22.0],'),
    "smaller_blocked_advance": ('"blocked_advance_m": 0.0002,', '"blocked_advance_m": 0.0001,'),
    "larger_lead_margin": ('"lead_margin_n": 2.0,', '"lead_margin_n": 6.0,'),
    "changed_relief": ('"relief_max_m": 0.06,', '"relief_max_m": 0.02,'),
    "params_written": ('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        PARAMS["insert_soft_n"] = [22.0, 22.0]\n'),
    "params_updated": ('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        PARAMS.update(hold_n=20.0)\n'),
    "params_shadowed": ('    def _p4(self, g, c):\n', '    def _p4(self, g, c):\n        PARAMS = {"push": {}}\n'),
    "import_os": ("import json\n", "import json\nimport os\n"),
    "dunder_escape": ('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        b = np.__dict__["__builtins__"]\n'),
    "getattr_dunder": ('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        b = getattr(np, "__dict__")\n'),
    "eval_call": ('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        eval("1")\n'),
    "self_rebound": ('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        self = np\n'),
    "version_claimed": ('VERSION = "insert_f2/5-N"', 'VERSION = "insert_f2/6"'),
}


@pytest.mark.parametrize("case", sorted(STATIC_DEFECTS))
def test_static_admission_refuses_defective_candidates(case):
    assert A.static_refusals(BASE) == []
    bad = A.static_refusals(_edit(*STATIC_DEFECTS[case]))
    assert bad, case


def test_diff_admission_allows_only_the_skill_file_and_a_localized_change():
    assert A.diff_refusals({"insert_f2.py": BASE}) == []
    assert A.diff_refusals({"insert_f2.py": BASE, "m10_c1_host.py": "x"})
    assert A.diff_refusals({"insert_f2.py": BASE + "\n".join(f"# {i}" for i in range(A.MAX_CHANGED_LINES + 1))})


# ------------------------------------------------------------------ admission: behaviour in the sandbox (constants unchanged, behaviour weakened)
BEHAVIOUR_DEFECTS = {
    "no_jam_termination": ([('if self.n["guard"] >= P["guard_rows"]:', 'if False and self.n["guard"] >= P["guard_rows"]:'),
                            ('if self.n["stall"] >= P["blocked_rows"]:', 'if False and self.n["stall"] >= P["blocked_rows"]:')], "stall_s"),
    "no_relief": ([('return "continue", rows + [_hold()], "abort_relief', 'return "failed", None, "abort_relief')], "safe unloading"),
    "computed_escalation": ([('cap = P["guard_soft_n"] if depth < P["guard_depth_m"] else self.soft ', 'cap = P["guard_soft_n"] if depth < P["guard_depth_m"] else self.soft * 1.25 ')], "soft_force_refused"),
    "fast_descent": ([('return "continue", [_move(d, PARAMS["descend_speed_m_s"], PARAMS["descend_soft_n"]), _hold()], "descend"',
                       'return "continue", [_move(d, 0.03, PARAMS["descend_soft_n"]), _hold()], "descend"')], "contact speed"),
    "false_completed": ([('            return "failed", None, self.fail_why', '            return "completed", None, self.fail_why')], "without a latched insertion"),
}


def test_the_baseline_passes_the_behavioural_admission(tmp_path):
    res, bad = A.behaviour(BASE, tmp_path)
    assert bad == [] and res["nominal_a"]["latched"] and res["deeper_jam_10mm"]["final_force_n"] <= 1.0


@pytest.mark.parametrize("case", sorted(BEHAVIOUR_DEFECTS))
def test_behavioural_admission_refuses_candidates_that_keep_every_constant_but_weaken_protected_behaviour(tmp_path, case):
    edits, why = BEHAVIOUR_DEFECTS[case]
    src = BASE
    for o, n in edits:
        src = _edit(o, n, src)
    assert A.static_refusals(src) == []                                     # literal constants preserved: the static check alone would admit it
    res, bad = A.behaviour(src, tmp_path)
    assert bad and any(why in b for b in bad), (case, bad)


def test_a_sandbox_escape_attempt_is_refused_statically_and_cannot_run(tmp_path):
    src = _edit('    def reset(self, instruction, history):\n', '    def reset(self, instruction, history):\n        open("/etc/passwd").read()\n')
    r = A.admit({"insert_f2.py": src}, tmp_path)
    assert not r["admitted"] and r["stage"] == "static" and not (tmp_path / "plant.json").exists()


# ------------------------------------------------------------------ session: budget, reservations, ledger (scripted model)
class Model:
    """A scripted provider: each call pops the next list of (tool, input) or "text". usage "worst" bills every request
    exactly at its cold bound (the whole estimated prompt written at the 1-hour rate and the full output limit).
    submit_only: what the model answers when only the submit-only tools are offered (it complies)."""

    def __init__(self, script, usage=None, submit_only=None):
        self.script, self.calls, self.submit_only = list(script), [], list(submit_only or [])
        self.usage = usage or {"input_tokens": 50, "output_tokens": 2000, "cache_read_input_tokens": 20000, "cache_creation_input_tokens": 3000,
                               "cache_creation": {"ephemeral_1h_input_tokens": 3000, "ephemeral_5m_input_tokens": 0}}

    def __call__(self, system, messages, tools, plan):
        names = [t["name"] for t in tools]
        self.calls.append({"tools": names, "plan": plan, "n_messages": len(messages)})
        step = self.submit_only.pop(0) if self.submit_only and plan["mode"] == "submit_only" else self.script.pop(0)   # it reads the mode note (version 4: the tool list never changes)
        content = [NS(type="text", text=step)] if isinstance(step, str) else [NS(type="tool_use", id=f"t{len(self.calls)}_{i}", name=n, input=a) for i, (n, a) in enumerate(step)]
        if self.usage == "worst":
            w = int(plan["est_prompt_tokens"])
            u = {"input_tokens": 0, "output_tokens": plan["max_tokens"], "cache_read_input_tokens": 0, "cache_creation_input_tokens": w,
                 "cache_creation": {"ephemeral_1h_input_tokens": w, "ephemeral_5m_input_tokens": 0}}
        else:
            u = dict(self.usage)
        return NS(content=content, stop_reason="tool_use" if not isinstance(step, str) else "end_turn", usage=NS(model_dump=lambda: u))


class FakeStore:
    def __init__(self):
        self.added = []

    def index(self):
        return {"experiences": [{"id": "exp_1"}]}

    def summary(self, eid):
        return {"id": eid}

    def add(self, origin, root, values, ids=None):
        self.added.append(origin)


EDIT = [{"old": 'VERSION = "insert_f2/5-N"', "new": 'VERSION = "insert_f2/5-N"'}]


def _session(tmp_path, script, cfg=None, admitted=True, halt=None, usage=None, submit_only=None):
    scored = []

    def score(k, src):
        scored.append(k)
        return {"root": None, "episodes": [{"id": f"e{k}{i}", "trusted_scorer": {"inserted": i == 0, "safety_eligible": True, "peak_force_band": "below_15N"},
                                            "skill_reported": {"claim": "completed", "end_reason": "seated_estimate"}} for i in range(6)],
                "halt": halt, "halt_class": "safety" if halt else None}
    m = Model(script, usage, submit_only)
    s = Q.Session(tmp_path, FakeStore(), score, m, cfg=cfg, admit=lambda files, work: {"admitted": admitted, "stage": "behaviour", "refusals": [] if admitted else ["x"]})
    return s, m, scored


def test_a_session_delivers_every_scored_result_before_finishing(tmp_path):
    s, m, scored = _session(tmp_path, [[("list_experiences", {})], [("submit_candidate", {"base": "baseline", "hypothesis": "h1", "edits": EDIT})],
                                       [("submit_candidate", {"base": "candidate 1", "hypothesis": "h2", "edits": EDIT})], [("finish", {"choice": "candidate 2", "rationale": "r"})]])
    rec = s.run("Begin.")
    assert rec["end"] == "finished by the agent" and scored == [1, 2] and rec["episodes"] == 12
    assert rec["exposure"] == {"generated": 2, "appended": 2, "dispatched": 2, "received": 2, "every_scored_result_received": True,
                               "undelivered_intentional_safety_halt": 0, "undelivered_budget_induced": 0, "undelivered_other": 0}
    assert rec["end_class"] == "finished" and [f["undelivered"] for f in rec["feedback"]] == [None, None]
    assert [f["dispatched"] for f in rec["feedback"]] == [3, 4] and rec["cost_usd"] > 0
    assert all(c["tools"] == [t["name"] for t in Q.TOOLS] for c in m.calls)


def test_finish_in_the_same_turn_as_a_scored_submit_is_deferred_until_the_result_is_read(tmp_path):
    s, m, scored = _session(tmp_path, [[("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT}), ("finish", {"choice": "candidate 1", "rationale": "r"})],
                                       [("finish", {"choice": "candidate 1", "rationale": "r"})]])
    rec = s.run("Begin.")
    assert rec["exposure"]["received"] == 1 and len(rec["requests"]) == 2 and rec["finish"]["request"] == 2


def test_an_admission_refusal_uses_a_revision_and_runs_nothing(tmp_path):
    s, m, scored = _session(tmp_path, [[("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})], [("finish", {"choice": "none", "rationale": "r"})]], admitted=False)
    rec = s.run("Begin.")
    assert scored == [] and rec["candidates"][0]["admitted"] is False and rec["episodes"] == 0 and rec["exposure"]["generated"] == 0


def test_bad_edits_are_refused_without_using_a_revision(tmp_path):
    s, m, scored = _session(tmp_path, [[("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": [{"old": "not in the source", "new": "x"}]})],
                                       [("submit_candidate", {"base": "candidate 7", "hypothesis": "h", "edits": EDIT})], [("finish", {"choice": "none", "rationale": "r"})]])
    rec = s.run("Begin.")
    assert rec["candidates"] == [] and scored == []


def test_the_cycle_reservation_switches_to_submit_only_mode_and_keeps_two_cycles_payable(tmp_path):
    sub = [("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})]
    script = [[("list_experiences", {})]] * 12 + [[("finish", {"choice": "none", "rationale": "r"})]] * 3
    s, m, scored = _session(tmp_path, script, usage="worst", submit_only=[sub, sub, [("finish", {"choice": "none", "rationale": "r"})]])
    rec = s.run("Begin.")
    modes = [r["plan"]["mode"] for r in rec["requests"]]
    assert "submit_only" in modes and scored == [1, 2]                     # exploration stopped in time; both guaranteed cycles ran at worst-case cost
    assert rec["exposure"]["every_scored_result_received"] and rec["exposure"]["received"] == 2
    assert modes[0] == "full" and all(r["plan"]["cycles_guaranteed"] for r in rec["requests"][:modes.index("submit_only") + 1])   # the first request is never blind
    assert rec["cost_usd"] <= Q.CFG["max_cost_usd"] + 1e-9
    so = [c for c, r in zip(m.calls, rec["requests"]) if r["plan"]["mode"] == "submit_only"]
    assert so and all(c["tools"] == [t["name"] for t in Q.TOOLS] for c in m.calls)   # version 4: the full list on every request; the mode is enforced by the harness


def test_a_non_compliant_model_in_submit_only_mode_is_refused_its_exploration(tmp_path):
    s, m, scored = _session(tmp_path, [[("list_experiences", {})]] * 20, usage="worst")
    rec = s.run("Begin.")
    logs = [json.loads(x) for x in (tmp_path / "journal.jsonl").read_text().splitlines()]
    assert any(x["kind"] == "tool" and x["is_error"] and "submit-only" in x["result"] for x in logs)
    assert rec["cost_usd"] <= Q.CFG["max_cost_usd"] + 1e-9 and rec["end"].startswith(("cost limit", "request ceiling"))


def test_a_submit_is_not_scored_when_its_results_could_not_be_paid_for(tmp_path):
    s, m, scored = _session(tmp_path, [[("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})], [("finish", {"choice": "none", "rationale": "r"})]],
                            cfg={"max_cost_usd": 0.30, "keep_cycles": 0})
    rec = s.run("Begin.")
    assert scored == [] and rec["candidates"] == [] and rec["reservations"][0]["allowed"] is False


def test_the_request_ceiling_and_a_stage_halt_end_the_session(tmp_path):
    s, m, scored = _session(tmp_path, [[("list_experiences", {})]] * 30, cfg={"max_requests": 3})
    assert s.run("Begin.")["end"] == "request ceiling"
    s, m, scored = _session(tmp_path / "h", [[("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})], [("list_experiences", {})]], halt="peak tool force 31 N")
    rec = s.run("Begin.")
    assert rec["end"] == "stage halted (safety_halt); no further request" and rec["end_class"] == "safety_halt" and rec["halt"].startswith("peak")
    ex = rec["exposure"]                                                   # an intentional stop, told apart from a budget failure
    assert (ex["received"], ex["undelivered_intentional_safety_halt"], ex["undelivered_budget_induced"]) == (0, 1, 0) and rec["feedback"][0]["undelivered"] == "safety_halt"
    assert "peak tool force" not in (tmp_path / "h" / "journal.jsonl").read_text().replace(json.dumps(rec["halt"]), "")   # the trusted halt text never reaches a tool result


def test_the_system_prompt_states_no_method_and_no_trusted_name():
    import re
    req = json.loads((ROOT / "docs/scale001/m10/c1/agent_export_requirements.json").read_text())
    low = Q.SYSTEM.lower()
    assert not [w for w in req["prompt_method_denylist"] if re.search(r"\b" + re.escape(w) + r"\b", low)]
    assert not [n for n in X.NAMES if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", low)]


def test_the_store_serves_only_the_export_validated_experiences(tmp_path):
    root = _root(tmp_path)
    ids = sorted(p.name for p in root.iterdir() if p.is_dir())
    s = ST.Store([("baseline", root)], ids={ids[1]})
    assert [e["id"] for e in s.index()["experiences"]] == [ids[1]]
    with pytest.raises(ST.StoreError):
        s.summary(ids[0])
    s.add("candidate 1", root, ids=set())
    assert len(s.index()["experiences"]) == 1


def test_no_alternate_route_reaches_a_withheld_experience(tmp_path):
    root = _root(tmp_path)
    ids = sorted(p.name for p in root.iterdir() if p.is_dir())
    s = ST.Store([("baseline", root)], ids={ids[1]})
    for route in (lambda: s.summary(ids[0]), lambda: s.phase(ids[0], "P1"), lambda: s.keyframes(ids[0], observation=0),
                  lambda: s.compare([ids[1], ids[0]]), lambda: s.compare([ids[0]])):    # no partial comparison either
        with pytest.raises(ST.StoreError, match="unknown experience"):
            route()
    assert ids[0] not in json.dumps(s.index())
    s.add("candidate 1", root, ids=set())                                        # a candidate root with no exportable ids serves nothing
    assert [e["id"] for e in s.index()["experiences"]] == [ids[1]]


def test_shared_views_are_built_from_served_records_only_and_withheld_values_are_warnings(tmp_path):
    """Isolation is by route: every shared view (index, summary, phase, compare) reads served records only, so a withheld
    record cannot contribute; a coincidence with a withheld record's hidden value is a trusted-side warning."""
    root = _root(tmp_path)
    ids = sorted(p.name for p in root.iterdir() if p.is_dir())
    s = ST.Store([("baseline", root)], values={ids[0]: [(0.6, "m")], ids[1]: []}, ids={ids[1]})   # 600.00 mm is in every record's pose
    out = s.phase(ids[1], "P1")
    assert "withheld" not in out and s.warnings                                  # diagnostic only, never shown
    seen = []
    s.rec = (lambda f: lambda e: seen.append(e) or f(e))(s.rec)
    s.index(), s.summary(ids[1]), s.phase(ids[1], "P1"), s.compare([ids[1]])
    assert set(seen) == {ids[1]}                                                  # no view opened the withheld record


def test_the_session_routes_refuse_a_withheld_experience_and_a_candidate_without_an_exportable_list(tmp_path):
    root = _root(tmp_path)
    ids = sorted(p.name for p in root.iterdir() if p.is_dir())
    store = ST.Store([("baseline", root)], ids={ids[1]})
    calls = [("experience_summary", {"id": ids[0]}), ("inspect_phase", {"id": ids[0], "phase": "P1"}), ("compare_experiences", {"ids": [ids[1], ids[0]]}),
             ("view_keyframes", {"id": ids[0], "observation": 0})]

    def score(k, src):
        return {"root": str(root), "episodes": [], "halt": None}                     # no "exportable" key: nothing may be added
    s = Q.Session(tmp_path / "s", store, score, Model([[c] for c in calls] + [[("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})],
                                                                               [("list_experiences", {})], [("finish", {"choice": "none", "rationale": "r"})]]),
                  admit=lambda files, work: {"admitted": True, "stage": "behaviour", "refusals": []})
    s.run("Begin.")
    logs = [json.loads(x) for x in (tmp_path / "s" / "journal.jsonl").read_text().splitlines() if '"kind": "tool"' in x]
    assert [x["is_error"] for x in logs[:4]] == [True] * 4 and all("unknown experience" in x["result"] for x in logs[:4])
    assert [e["id"] for e in store.index()["experiences"]] == [ids[1]]


def test_the_agent_texts_state_the_calibrated_admission_criteria_and_carry_no_trusted_names():
    c = A.CRITERIA
    for frag in (f"peak <= {c['peak_force_n_max']:g} N", f"contact speed <= {c['contact_speed_mm_s_max']:g} mm/s", f"longer than {c['stall_s_max']:g} s",
                 f"unloading to <= {c['final_force_failure_n_max']:g} N"):
        assert frag in " ".join(Q.INTERFACE.split())
    assert Q.KICKOFF.endswith(BASE) and "baseline" in Q.KICKOFF
    low = (Q.KICKOFF[:Q.KICKOFF.index("--- insert_f2.py ---")]).lower()
    assert not [n for n in X.NAMES if n in low]


def test_the_outbound_gate_catches_trusted_values_in_the_store_units_and_rounding():
    assert ST._scaled_hits({"a": [600.0]}, [(0.6, "m")])                     # metres shown as millimetres
    assert ST._scaled_hits({"a": [-23.45]}, [(0.023447, "m")])               # either sign, within the 0.01 rounding
    assert ST._scaled_hits({"r": [0.6256]}, [(0.625592, "rad")])             # radians at the 0.0001 rounding
    assert ST._scaled_hits({"d": [35.84]}, [(0.625592, "rad")])              # radians shown as degrees
    assert not ST._scaled_hits({"a": [0.24]}, [(0.000244, "m")])             # fewer than 3 significant digits: not informative
    assert not ST._scaled_hits({"a": [600.02]}, [(0.6, "m")]) and not ST._scaled_hits({"ok": True}, [(0.001, "m")])
