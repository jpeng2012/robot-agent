"""M10 block handover, Stage 2 preparation: frozen sets, preservation semantics, continuation tool and tool-host op, evidence
isolation, reuse tracing and the budget rule (no simulator, no model)."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXT = ROOT.parent / "external/scale001"
PY, S2 = EXT / "policy-venv/bin/python", EXT / "out/m10ho/stage2"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
needs_data = pytest.mark.skipif(not (S2 / "stage1/items_agent.json").exists(), reason="Stage 2 data not built")
LIB = "cap_90284a70d9c9"


def policy(code, *args, env=None, timeout=600):
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT),
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": "", **(env or {})})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ the agent's text
def test_text_explains_both_scores_and_discloses_no_findings():
    import m10_ho
    t = re.sub(r"\s+", " ", m10_ho.prompt())
    for want in ("This measures what your program does directly", "it need not meet the task's final check there", "A program can be useful without finishing the whole task itself",
                 "measures the program and the policy together", "at most 2 are allowed in this session", "You decide whether and when to use them",
                 "one gained or lost situation can be its own variation", "check_program runs on those cases only", "copy or change parts of its code"):
        assert want in t, want
    low = t.lower()
    for word in ("lying", "fallen", "upright", "tilt", "reach", "reachable", "push", "stand it", "view_moves", "plan_tilt", "down_reach", "left end", "right end", "transfer", "diagnos"):
        assert not re.search(rf"\b{word}\b", low), word
    assert [x["name"] for x in m10_ho.HO_TOOLS][-1] == "continuation_score" and m10_ho.CONT_MAX == 2 and m10_ho.CONT_BUDGET == 600


# ------------------------------------------------------------------ the session: continuation tool rules and the budget reservation
class FakeHost:
    def __init__(self, ran=True):
        self.calls, self.ran = [], ran

    def __call__(self, op, **kw):
        self.calls.append({"op": op, **kw})
        if op == "continuation":
            if not self.ran:
                return {"result": None, "ran": False, "detail": "GPU allowance for continuation scoring reached"}
            return {"result": {"items": {"case_04": "completed_by_policy; policy alone: completed; pair: kept"}, "totals": {"kept": 1}}, "ran": True, "detail": ""}
        if op == "bounds":
            return {"bounds": {}}
        return {"result": None}

    def close(self):
        pass


def _session(tmp, host):
    import m10_ho
    s = m10_ho.HandoverSession(tmp, None, host, ["case_04"], ["case_01"])
    s.versions = [{"version": 1}, {"version": 2}]
    s.v2_feedback = [{"id": 1, "version": 1, "generated": True, "processed": True}, {"id": 2, "version": 2, "generated": True, "processed": None}]
    s.v2_reservations, s._v2_ctx, s.cost = [], ("system text", [{"role": "user", "content": "Begin."}], [], []), 0.0
    return s


def test_continuation_tool_rules(tmp_path):
    h = FakeHost()
    s = _session(tmp_path, h)
    assert s._tool("continuation_score", {"version": 9})[0].startswith("Refused: no saved version 9")
    assert "outstanding" in s._tool("continuation_score", {"version": 1})[0]                  # version 2's score has not been read
    s.v2_feedback[1]["processed"] = True
    s.v2_feedback.append({"id": 3, "version": 3, "generated": False, "processed": None})
    s.versions.append({"version": 3})
    assert "has not reached you" in s._tool("continuation_score", {"version": 3})[0]
    out, err = s._tool("continuation_score", {"version": 1})
    assert not err and "completed_by_policy" in out and h.calls[-1]["op"] == "continuation" and h.calls[-1]["program"].endswith("programs/v1.py")
    assert h.calls[-1]["label"].endswith("_cont1_v1") and s.continuations[-1]["version"] == 1
    assert s.v2_reservations[-1]["tool"] == "continuation_score" and s.v2_reservations[-1]["allowed"]
    assert not s._tool("continuation_score", {"version": 2})[1]
    assert "are used" in s._tool("continuation_score", {"version": 2})[0] and sum(c["op"] == "continuation" for c in h.calls) == 2   # the third never reaches the host


def test_continuation_refused_without_money_for_reading_it_and_one_revision(tmp_path):
    import m10_ho
    h = FakeHost()
    s = _session(tmp_path, h)
    s.v2_feedback[1]["processed"] = True
    p = s.continuation_reserve()
    assert p["allowed"] and p["revision_request_tokens"] > p["first_request_tokens"] > p["est_prompt_tokens"]
    s.cost = s.cfg["max_cost_usd"] - p["reserved_usd"] + 0.01                                    # one request's bound would still fit, not two
    out, err = s._tool("continuation_score", {"version": 1})
    assert err and "nothing charged" in out and not any(c["op"] == "continuation" for c in h.calls)
    f = m10_ho.feasibility()
    assert f["fits"] and all(r["latest_spend_usd"] > 0 for r in f["continuation_reservation"].values())


def test_a_refusal_before_simulation_is_not_counted(tmp_path):
    s = _session(tmp_path, FakeHost(ran=False))
    s.v2_feedback[1]["processed"] = True
    out, err = s._tool("continuation_score", {"version": 1})
    assert err and "(not counted)" in out and s.continuations == []


def test_session_bounds_count_the_tools_it_sends(tmp_path, monkeypatch):
    import acquisition_harness_v2 as AH
    import m10_e2e as E
    import m10_ho
    before = AH.TOOLS, E.TOOLS
    seen = {}
    monkeypatch.setattr(E.StackSession, "autonomous", lambda self: seen.update(ah=[t["name"] for t in AH.TOOLS], e=[t["name"] for t in E.TOOLS]) or {"end": "x"})
    s = _session(tmp_path, FakeHost())
    out = s.autonomous()
    assert seen["ah"] == seen["e"] == [t["name"] for t in m10_ho.HO_TOOLS] and (AH.TOOLS, E.TOOLS) == before and out["continuations"] == []
    assert "continuation" in m10_ho.Host.OPS and {"check", "score"} <= set(m10_ho.Host.OPS)


# ------------------------------------------------------------------ reuse tracing (trusted, after the session)
STORED = '''class RecoveryCapability:
    def reset(self, instruction, history):
        self.n = 0

    def step(self, observation, remaining_budget):
        return {"actions": None, "status": "abstain", "evidence": "x"}


def plan(a, b):
    out = []
    for k in range(a):
        out.append(b * k + 1)
    return out
'''
CANDIDATE = f'''lib = library("{LIB}")


def my_plan(a, b):
    out = []
    for k in range(a):
        out.append(b * k + 1)
    return out


def grasp_height(z):
    return max(0.76, z - 0.02) * 3.0 + 7


class RecoveryCapability(lib.RecoveryCapability):
    def step(self, observation, remaining_budget):
        return super().step(observation, remaining_budget)
'''


def test_reuse_trace_separates_direct_use_copies_and_new_code():
    import m10_ho
    rows = [{"decisions": [{"evidence": "[lib step2 plan1 | acts 2] moved"}]}, {"decisions": [{"evidence": "[lib not called | acts 0] declined"}]}, {"decisions": []}]
    t = m10_ho.reuse_trace(CANDIDATE, {LIB: STORED}, rows)
    assert t["asked_for"] == [LIB]
    assert {"stored": f"{LIB}.plan", "as": ["my_plan"]} in t["copied"]
    assert t["similar"][f"{LIB}.plan"]["closest"] == "my_plan" and t["similar"][f"{LIB}.plan"]["ratio"] == 1.0
    assert "grasp_height" in t["new"] and "my_plan" not in t["new"]
    assert t["direct"] == {"items_with_stored_calls": 1, "chunks_passed_unchanged": 2, "items": 3}
    assert m10_ho.reuse_trace("class RecoveryCapability:\n    pass\n", {LIB: STORED})["asked_for"] == []


# ------------------------------------------------------------------ preservation semantics of the local score (policy environment)
OUTCOME = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import m10_ho_score as HS
held = {"objects": {"box": [0.0, 0.1, 0.95, 1, 0, 0, 0]}, "tilt_deg": 5.0, "check_success": False}
moved = {"objects": {"box": [0.05, 0.1, 0.95, 1, 0, 0, 0]}, "tilt_deg": 5.0, "check_success": False}
out = {"intact_held_still": HS.outcome({"kind": "intact"}, held, held, None)[:2], "intact_moved": HS.outcome({"kind": "intact"}, held, moved, None)[:2],
       "intact_rejected": HS.outcome({"kind": "intact"}, held, held, "bad chunk")[:2], "disrupted_not_done": HS.outcome({"kind": "disrupted"}, held, held, None)[:2],
       "disrupted_done": HS.outcome({"kind": "disrupted"}, held, dict(held, check_success=True), None)[:2]}
print(json.dumps(out))
'''


@needs_policy
def test_preservation_does_not_require_the_final_check():
    o = policy(OUTCOME)
    assert o["intact_held_still"] == [True, "kept"]                         # a block held mid-handover, task check false, kept
    assert o["intact_moved"] == [False, "disturbed"] and o["intact_rejected"] == [False, "rejected_action"]
    assert o["disrupted_not_done"] == [False, "not_passed"] and o["disrupted_done"] == [True, "passed"]


# ------------------------------------------------------------------ the frozen sets and the evidence folder (policy environment, built data)
SETS = r'''
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_stage2 as S
import m10_ho_data as D
s = S.summary()
its = json.loads(S.LOCAL.read_text())["items"]
tmp = Path(sys.argv[2]) / "s2"
shutil.copytree(S.S2, tmp)
rec = tmp / "agent/case_04/record.json"
rec.write_text(rec.read_text().replace("episode", "lying episode", 1))
(tmp / "agent/case_05/extra.json").write_text("{}")
print(json.dumps({"s": s, "rebuild": {i["opaque"]: i["rebuild"] for i in its}, "has_prefix": {i["opaque"]: "prefix" in i for i in its},
                  "provenance": all(i["provenance"]["stage"] in ("1", "1R") for i in its), "ids": len({i["id"] for i in its}),
                  "paths": [str(S.LOCAL), str(S.CONT), str(S.CONT_PREFIX), str(S.CONT_BASELINE)], "planted": D.refusals(tmp)}))
'''


@needs_policy
@needs_data
def test_frozen_sets_evidence_and_planted_leaks(tmp_path):
    import m10_ho
    o = policy(SETS, tmp_path)
    s = o["s"]
    assert s["leaks"] == [] and s["local"]["situations"] == 15 and o["ids"] == 15 and o["provenance"]
    assert s["local"]["pose"] == ["case_01", "case_07", "case_08", "case_11", "case_15"] and len(s["local"]["prefix"]) == 10
    assert s["local"]["from_failed_episodes"] == 10 and s["local"]["from_completed_episodes"] == 5
    assert all(o["has_prefix"][k] == (v == "prefix") for k, v in o["rebuild"].items())
    c = s["continuation"]
    assert c["situations"] == s["local"]["prefix"] and c["items_equal_stage1r"] and c["baseline"]["covers_all"] and c["baseline"]["completed"] == ["case_04", "case_06", "case_13", "case_16"]
    assert s["offline_check_cases"] == m10_ho.cases()[1] and m10_ho.cases()[2] == ["case_01", "case_07"]
    assert o["paths"] == [str(m10_ho.LOCAL), str(m10_ho.CONT_ITEMS), str(m10_ho.CONT_PREFIX), str(m10_ho.CONT_BASELINE)]
    p = " | ".join(o["planted"])
    assert "case_04/record.json: changed" in p and "word 'lying'" in p and "case_05/extra.json: not in the partition" in p
    agent = json.loads((S2 / "agent/continuation.json").read_text())
    assert agent["cases"] == c["situations"] and agent["steps_after_trigger"] == 600


# ------------------------------------------------------------------ the tool host's continuation op (policy environment; launches faked)
HOSTOP = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
tmp = Path(sys.argv[2])
import m10_ho_toolhost as T
import m10_ho_cont as C
import scale001_m4r1_driver as DRV
import scale001_m4_simguard as SG
used = [0.0]
DRV.OUT, DRV.gpu_used_s = str(tmp / "out"), lambda: used[0]
SG.busy, T.TH4._disk_refusal = (lambda: None), (lambda: None)
scored = []
T.TH4.score = lambda program, label: scored.append(label) or {"result": {"criteria": {}}, "detail": ""}
its = T.cont_items()
def launch(label, plan, ledger, cap_s, kind):
    assert kind == "continuation_score" and all(p["arm"] == "F" and p["capability"] == "/x/v1.py" and p["budget_after_trigger"] == 600 for p in plan)
    assert [p["replay"]["until"] for p in plan] == [len(i["prefix"]) for i in its]
    return 100.0, 0, {"container_removed": True}
def outcomes(d, items):
    return {i["opaque"]: {"situation": i["opaque"], "kind": i["item_kind"], "success": i["item_kind"] == "completed", "outcome": "completed_by_policy" if i["item_kind"] == "completed" else "not_completed_within_budget",
            "calls": {"observation": 1, "physical": 0, "partial": 0, "failed": 0}, "steps_under_program": 0, "policy_steps_after_handback": None, "grippers_open_at_handback": None,
            "grippers_open_at_end": [True, True], "frames": [], "immediate": {"tilt_deg": 3.0}, "final": {"z_m": 0.8}, "prefix_fidelity": {"ok": True}, "executed": [[0.0] * 14]} for i in items}
C.launch, C.outcomes = launch, outcomes
out = {"worst_h": T.cont_worst_h(), "first": T.continuation({"program": "/x/v1.py", "label": "c1"})}
out["trusted"] = json.loads((tmp / "out/c1/continuation_trusted.json").read_text())
used[0] = (T.CAP_H - T.LOCAL_WORST_H - T.cont_worst_h()) * 3600 + 60          # a local score would eat the last continuation's room
out["local_refused"] = T.local_score({"program": "/x/v2.py", "label": "s1"})
used[0] = (T.CAP_H - T.LOCAL_WORST_H) * 3600 + 60                            # not even one local score fits the whole allowance
out["total_refused"] = T.local_score({"program": "/x/v2.py", "label": "s1b"})
used[0] = 0.0
out["local_ok"] = T.local_score({"program": "/x/v2.py", "label": "s2"})
used[0] = (T.CAP_H - T.cont_worst_h()) * 3600 + 60
out["gpu_refused"] = T.continuation({"program": "/x/v1.py", "label": "c2"})
used[0] = 0.0
out["second"] = T.continuation({"program": "/x/v1.py", "label": "c3"})
out["third"] = T.continuation({"program": "/x/v1.py", "label": "c4"})
out["scored"] = scored
T.TH4.TH.OUT.write(json.dumps(out, default=str) + "\n")                      # the M3 tool host sends prints to stderr
'''


@needs_policy
@needs_data
def test_tool_host_continuation_op(tmp_path):
    import m10_ho
    env = {"M4_ACQ_GPU_CAP_H": str(m10_ho.GPU_H), "M10_E2E_GPU_LEDGER": str(tmp_path / "ledger.jsonl"), "M4_ACQ_ITEMS": str(m10_ho.LOCAL), "M4_ACQ_EVIDENCE": str(S2 / "agent"),
           "M10_HO_CONT_ITEMS": str(m10_ho.CONT_ITEMS), "M10_HO_CONT_PREFIX": str(m10_ho.CONT_PREFIX), "M10_HO_CONT_BASELINE": str(m10_ho.CONT_BASELINE)}
    o = policy(HOSTOP, tmp_path, env=env)
    f = o["first"]
    assert f["ran"] and f["result"]["totals"]["situations"] == 10 and f["result"]["totals"]["kept"] == 4 and f["result"]["totals"]["not_gained"] == 6
    text = json.dumps(f["result"])
    for leak in ("tilt", "z_m", "immediate", "prefix_fidelity", "executed", "objects", "box", "lying", "upright", "seed"):
        assert leak not in text, leak
    assert o["trusted"]["interference"] == [] and set(o["trusted"]["paired"]) == set(f["result"]["items"]) and "executed" not in json.dumps(o["trusted"]["records"])
    import scale001_m4a1_coder as A1
    assert o["local_refused"]["detail"].startswith(m10_ho.LOCAL_FULL) and not any(k in o["local_refused"]["detail"] for k in A1.STOPS)   # the session goes on (audit F1)
    assert "GPU allowance" in o["total_refused"]["detail"] and o["local_ok"]["result"] is not None and o["scored"] == ["s2"]          # the whole allowance: the session ends
    assert not o["gpu_refused"]["ran"] and "GPU allowance" in o["gpu_refused"]["detail"]
    assert o["second"]["ran"] and not o["third"]["ran"] and "are used" in o["third"]["detail"]
    assert 5 * 0.5 + 2 * o["worst_h"] <= m10_ho.GPU_H


# ------------------------------------------------------------------ library access: continuation candidates are composed under the grant
def test_continuation_candidates_are_composed_with_the_granted_library(tmp_path):
    import hashlib
    import m10_ho
    import m10_library as ML
    import m7_library_access as ACC
    import scale001_m3_coder as M3
    src = ROOT / f"docs/scale001/m10/library/restore_block_stack_v4_{LIB}.py"
    grant = {"authorized": True, "authorized_by": "user (test)", "scope": "sandboxed_simulation", "experiment": m10_ho.EXPERIMENT,
             "programs": {LIB: hashlib.sha256(src.read_bytes()).hexdigest()}}
    cand = tmp_path / "v1.py"
    cand.write_text(f'lib = library("{LIB}")\n\n\nclass RecoveryCapability(lib.RecoveryCapability):\n    pass\n')
    inner = FakeHost()
    h = m10_ho.Host(inner, grant, m10_ho.EXPERIMENT, M3.static_check, tmp_path / "composed", library=ACC.Library(ML.load()))
    h("continuation", program=str(cand), label="x")
    sent = Path(inner.calls[-1]["program"])
    assert sent != cand and sent.read_text().startswith("_library_ = ") and cand.read_text() in sent.read_text()
    uses = json.loads((tmp_path / "composed/continuation001.uses.json").read_text())
    assert [p["id"] for p in uses["programs"]] == [LIB] and uses["programs"][0]["sha256"] == grant["programs"][LIB] and uses["disabled"] is False
    r = m10_ho.Host(inner, None, m10_ho.EXPERIMENT, M3.static_check, tmp_path / "c2")("continuation", program=str(cand), label="y")
    assert r["result"] is None and "no grant" in r["detail"] and len([c for c in inner.calls if c["op"] == "continuation"]) == 1


# ------------------------------------------------------------------ turn 66: output limit, one recovery, working in steps (handover only)
def test_handover_alone_gets_the_larger_limit_and_one_recovery(tmp_path):
    import m10_e2e as E
    import m10_ho
    s = _session(tmp_path, FakeHost())
    assert s.cfg["max_tokens"] == 24000 and s.cfg["truncation_recoveries"] == 1
    assert E.CFG["max_tokens"] == 16000 and "truncation_recoveries" not in E.CFG                    # the stacking configuration is unchanged
    import acquisition_harness_v2_recovery as RV
    assert isinstance(s, RV.RecoveryMixin) and not issubclass(E.StackSession, RV.RecoveryMixin)          # only the handover session opts in
    assert m10_ho.RUN == "m10ho_acquire2" and m10_ho.names() == ["acquire2"]                         # a new run; m10ho_acquire1 is never reused
    t = re.sub(r"\s+", " ", m10_ho.prompt())
    assert "limited to 24,000 output tokens" in t and "save a small executable version early" in t
    f = m10_ho.feasibility()
    assert f["max_tokens"] == 24000 and f["fits"] and f["scored_versions_lowest"] == 2                 # audit F4: 3 only under warm-cache assumptions
    assert f["scored_versions_by_assumption"] == {"warm_cache_no_truncation": 3, "cold_every_request_no_truncation": 3, "warm_cache_one_truncation_at_start": 3,
                                                   "cold_every_request_one_truncation_at_start": 2, "warm_cache_one_truncation_at_40k_prompt": 2}
    assert "not a guarantee" in f["note"]
    p = s.continuation_reserve()
    assert p["revision_request_tokens"] - p["first_request_tokens"] >= 24000                         # the revision request reserves a full 24,000-token reply


# ------------------------------------------------------------------ turn 67 (audit F1, F3): a full scripted session
def _say(*tools):
    from types import SimpleNamespace as NS
    import ag001_coder as C1
    r = C1.fake_response(*[("tool", n, a) for n, a in tools])
    r.usage = NS(input_tokens=2000, output_tokens=500, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return r


class ScoreHost:
    """scale001_m4a1_coder.FakeHost (check, score) with a refusal of the n-th local score and a continuation op."""
    def __init__(self, refusal=None, at=2):
        import scale001_m4a1_coder as A1
        self.inner, self.refusal, self.at, self.ops = A1.FakeHost(), refusal, at, []

    def __call__(self, op, **kw):
        self.ops.append(op)
        if op == "score" and self.refusal and self.ops.count("score") >= self.at:
            return {"result": None, "detail": self.refusal}
        if op == "continuation":
            return {"result": {"items": {"case_04": "completed_after_handback; policy alone: not_completed; pair: gained"}, "totals": {"situations": 1, "gained": 1}}, "ran": True, "detail": ""}
        return self.inner(op, **kw)

    def close(self):
        pass


def _run(d, host, replies):
    import m10_e2e as E
    import m10_ho
    import m7_library_execution as LX
    import scale001_m3_coder as M3
    it, seen = iter(replies), []

    def model(system, messages, tools, plan):
        seen.append([t["name"] for t in tools])
        return next(it)
    s = m10_ho.HandoverSession(d, model, m10_ho.Host(host, None, E.EXPERIMENT, M3.static_check, d / "composed"), ["case_01", "case_04"], ["case_01"], precheck_cases=["case_01"])
    return s, s.autonomous(), seen


def _code(k):
    import scale001_m4a1_coder as A1
    return ("save_program", {"code": A1.CAP + f"\n# {k}\n", "note": "n"})


def test_a_local_refusal_that_keeps_room_for_continuations_does_not_end_the_session(tmp_path):
    """Neon's scenario: v1 scored, v2's local score refused only because the rest is kept for continuation scores; the agent
    then gets a continuation score of v1 and submits."""
    import m10_ho
    detail = f"{m10_ho.LOCAL_FULL}: the remaining 1.90 h of simulation are kept for the 2 continuation scores not yet used (1.46 h); continuation_score and submit remain available"
    host = ScoreHost(detail)
    s, r, seen = _run(tmp_path / "a", host, [_say(_code(1)), _say(_code(2)), _say(("continuation_score", {"version": 1})), _say(("submit", {"summary": "s", "version": 1}))])
    assert r["end"] == "submitted" and r["valid"] and not s.gpu_stopped and r["submitted"]
    assert host.ops.count("score") == 2 and host.ops.count("continuation") == 1 and r["scores"] == 1             # the refused score is not counted
    assert len(r["local_scoring_allocation_reached"]) == 1 and s.versions[1]["auto_score"] == {"refused_before_simulation": detail[:400]}
    assert [c["version"] for c in r["continuations"]] == [1] and r["continuations"][0]["totals"] == {"situations": 1, "gained": 1}
    assert "submit" in seen[0] and "continuation_score" in seen[0] and len(seen) == 4
    c = json.loads((tmp_path / "a/candidates.json").read_text())
    assert [v["version"] for v in c["versions"]] == [1, 2] and c["best_local_score"]["version"] == 1 and c["agent_named"] == 1
    assert c["continuation_evaluated"][0]["version"] == 1 and r["best_local_score"]["version"] == 1


def test_the_whole_gpu_allowance_still_ends_the_session(tmp_path):
    host = ScoreHost("GPU allowance for acquisition scoring reached (3.60 of 4.0 h used); no further scores")
    s, r, seen = _run(tmp_path / "a", host, [_say(_code(1)), _say(_code(2)), _say(("continuation_score", {"version": 1})), _say(("submit", {"summary": "s"}))])
    assert r["end"] == "GPU or disk allowance for acquisition scoring reached" and s.gpu_stopped and len(seen) == 2
    assert host.ops.count("continuation") == 0 and r["local_scoring_allocation_reached"] == []


def test_selection_is_labelled_local_only_and_the_agent_may_name_a_version(tmp_path):
    import m10_ho
    t = re.sub(r"\s+", " ", m10_ho.prompt())
    assert "orders the versions by their local scores only" in t and "The version with the best score is the one that is kept" not in t
    assert "version" in next(x for x in m10_ho.HO_TOOLS if x["name"] == "submit")["input_schema"]["properties"]
    s, r, _ = _run(tmp_path / "a", ScoreHost(), [_say(_code(1)), _say(("submit", {"summary": "s", "version": 7})), _say(("submit", {"summary": "s"}))])
    assert r["end"] == "submitted" and r["refused"][0]["why"].startswith("Refused: no saved version 7") and r["candidates"]["agent_named"] is None
    sel = json.loads((tmp_path / "a/selection.json").read_text())
    assert sel["rule"].startswith("best local score only") and "29" not in sel["rule"]
    assert [p.name.split("_v")[0] for p in (tmp_path / "a/selected").iterdir()] == ["handover_best_local"]
