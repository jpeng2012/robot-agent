"""SCALE001-M4-RC-R0: ownership contract rules, provenance audit fixture, frozen-file guards (pure Python, no simulator)."""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scale001_m4rc_provenance as PV  # noqa: E402
import scale001_m4rc_v1_audit as AU  # noqa: E402

V3 = ROOT / "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"


def test_external_eligibility_is_vla_only():
    assert PV.external_eligible(PV.POLICY) and PV.external_eligible(PV.REPLAY)
    assert not PV.external_eligible(PV.CAPABILITY) and not PV.external_eligible(PV.ORCHESTRATION) and not PV.external_eligible("unknown")


def test_continue_after_edges():
    assert PV.continue_after("continuation", "completed", 0, 1, 2, 500)
    assert not PV.continue_after("restore_only", "completed", 0, 1, 2, 500)
    for end in ("abstain", "failed", "timeout_or_sandbox_error", "step_budget", "compute_budget", "rejected_action", "episode_end", "handoff"):
        assert not PV.continue_after("continuation", end, 0, 1, 2, 500), end
    assert not PV.continue_after("continuation", "completed", 1, 1, 2, 500)      # one continuation only
    assert not PV.continue_after("continuation", "completed", 0, 2, 2, 500)      # frozen invocation limit
    assert not PV.continue_after("continuation", "completed", 0, 1, 2, 0)        # no episode steps left


def test_restore_only_never_initiates_from_capability_release():
    o = PV.Ownership("restore_only", max_external=2)
    assert o.on_trigger(350, PV.POLICY)
    assert not o.on_trigger(360, PV.POLICY)                                      # capability owns execution
    assert o.on_invocation_end(500, "completed", 150) == "handoff"
    assert not o.on_trigger(550, PV.CAPABILITY)                                  # its own release: refused
    assert o.on_trigger(700, PV.POLICY)                                          # a later pi0.5 release may initiate
    assert o.on_invocation_end(710, "abstain", 0) == "abort_abstain"
    assert not o.on_trigger(900, PV.POLICY)                                      # external limit
    whys = [e["why"] for e in o.events if e["kind"] == "trigger_refused"]
    assert whys == ["capability owns execution", "release not produced by the frozen policy", "external initiation limit"]


def test_continuation_is_bounded_and_terminates():
    o = PV.Ownership("continuation")
    assert o.on_trigger(350, PV.POLICY)
    assert o.on_invocation_end(500, "completed", 150) == "continue"
    assert o.state == PV.ACTIVE and not o.on_trigger(520, PV.POLICY)
    assert o.on_invocation_end(600, "completed", 100) == "handoff"              # no second continuation
    o = PV.Ownership("continuation")
    o.on_trigger(350, PV.POLICY)
    o.on_invocation_end(500, "completed", 150)
    assert o.on_invocation_end(560, "continue", 60, task_success=True) == "task_complete"
    for status, why in (("abstain", "abort_abstain"), ("failed", "abort_failed"), ("timeout_or_sandbox_error", "abort_timeout_or_sandbox_error")):
        o = PV.Ownership("continuation")
        o.on_trigger(350, PV.POLICY)
        assert o.on_invocation_end(400, status, 10) == why                      # no continuation after a non-completed end
    o = PV.Ownership("continuation", episode_steps=300)
    o.on_trigger(350, PV.POLICY)
    assert o.on_invocation_end(650, "completed", 300) == "handoff"              # shared budget used up


def _episode(arm, seed, ps, ep, success, cands, grips, invs=()):
    return {"episode": ep, "seed": seed, "plan": {"env_seed": seed, "policy_seed": ps, "arm": arm}, "success_signal_seen": success,
            "closed_by": "terminated" if success else "truncated", "trigger_candidates": cands, "grip_events": grips, "capability": {"invocations": list(invs)}}


def _write(root, label, eps, sources):
    rec = root / label / "record"
    rec.mkdir(parents=True)
    with open(rec / "episodes.jsonl", "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
            d = rec / f"ep{e['episode']:02d}_seed{e['seed']}"
            d.mkdir()
            with open(d / "steps.jsonl", "w") as g:
                g.write(json.dumps({"step": 0, "state": []}) + "\n")
                for s, (src, succ) in sorted(sources[e["episode"]].items()):
                    g.write(json.dumps({"step": s, "source": src, "is_success": succ}) + "\n")


def test_v1_audit_fixture_reproduces_the_gain_chain(tmp_path):
    """One synthetic pair with the V1 mechanism: C restores (inv 1, its own release at 452), the trigger at 502 is
    caused by that capability release on an intact stack, inv 2 runs until official success; B and A fail."""
    sat, vio = {"status": "satisfied"}, {"status": "violated"}
    pol = lambda n: {s: ("policy", False) for s in range(1, n + 1)}  # noqa: E731
    src_c = pol(700)
    for s in range(361, 600):
        src_c[s] = ("capability", s == 590)
    a = _episode("A", 9000, 0, 0, False, [{"release_step": 311, "release_index": 2, "trigger_step": 361, "oracle": vio, "acted": False, "not_acted_because": None}], [{"step": 311, "arm": "left", "to": "open"}])
    r = _episode("R", 9000, 0, 1, False, [{"release_step": 311, "release_index": 2, "trigger_step": 361, "oracle": vio, "acted": True, "not_acted_because": None}], [{"step": 311, "arm": "left", "to": "open"}])
    c = _episode("F", 9000, 0, 2, True,
                 [{"release_step": 311, "release_index": 2, "trigger_step": 361, "oracle": vio, "acted": True, "not_acted_because": None},
                  {"release_step": 452, "release_index": 3, "trigger_step": 502, "oracle": sat, "acted": True, "not_acted_because": None}],
                 [{"step": 311, "arm": "left", "to": "open"}, {"step": 452, "arm": "left", "to": "open"}],
                 [{"invocation": 1, "release_step": 311, "trigger_step": 361, "start_step": 361, "end_step": 498, "end": "completed", "detail": "restore green on red verified", "steps": 137},
                  {"invocation": 2, "release_step": 452, "trigger_step": 502, "start_step": 502, "end_step": 590, "end": "episode_end", "detail": None, "steps": 88}])
    _write(tmp_path, "v1_b00", [a, r, c], {0: pol(1200), 1: pol(1200), 2: src_c})
    res = AU.main(str(tmp_path / "out.json"), out=str(tmp_path), quiet=True)
    assert res["gains_C_vs_B"] == ["9000/0"]
    assert res["all_gain_chains_hold"] and res["gain_chain"][0]["success_step_source"] == "capability"
    assert res["intact_trigger_actions"] == ["9000/0"] == res["intact_trigger_actions_from_capability_release"]
    assert res["intact_actions_equal_gains"]
    assert res["retrospective_ownership_rule"]["capability_release_triggers_refused"] == 1


def test_frozen_files_unchanged_and_derived_client_overrides_only_two_functions():
    assert hashlib.sha256(V3.read_bytes()).hexdigest() == "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"
    assert hashlib.sha256((ROOT / "scale001_eval_recorder_m4.py").read_bytes()).hexdigest().startswith("e5f757fc3bb23980f2ff")
    src = (ROOT / "scale001_eval_recorder_m4rc.py").read_text()
    assigned = re.findall(r"^\s*(REC\.\w+(?:\s*,\s*REC\.\w+)*)\s*=", src, re.M)
    assert assigned == ["REC._m2_step, REC._cap_end"]
    assert "history_record(" not in src and "grip_events" not in src and "[\"events\"]" not in src   # no history rewriting or fabricated events
