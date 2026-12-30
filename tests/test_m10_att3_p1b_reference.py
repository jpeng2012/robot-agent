"""ATT3-P1b immutable references and recorded-action replay (p1b_reference; P1B_REPLAY_CONTRACT.md): CPU tests.
No simulator, GPU or model call. The record and replay paths are also run through the production launcher and worker
on the fake world in test_m10_att3_p1b_q0.py; here: the contract's rules one by one, on stand-ins, on the recorded
D09 evidence, and (the last tests) an incorrectly reconstructed reference on the production path."""
import copy
import glob
import gzip
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att3_p1b_q0 as TQ  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (fixture)

import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_reference as REF  # noqa: E402

needs_bwrap = TQ.needs_bwrap


def exchanges(n=3):
    return [{"exact": REF.digest({"state": [0.1 * i], "goal": [1.0], "task": "t", "shape": [2, 2], "seed": 7000 + i, "op": "act"}),
             "chunk": [[0.01 * i, 0.5]]} for i in range(n)]


CAMS = ("left", "right", "hand")


def image(i, native=0):
    """A stand-in 2x2 colour image of observer record i (`native`: another process's render of the same scene)."""
    return bytes((7 * i + 3 * k + native) % 256 for k in range(12))


def look(ch, i, native=0, **over):
    """One observer image request, as the session's hook makes it: record i is camera i % 3 of look i // 3."""
    b = {"camera": CAMS[i % 3], "look": i // 3, "step": 10 * (i // 3), "shape": (2, 2, 3), "dtype": "uint8", "data": image(i, native)}
    b.update(over)
    return ch.exchange(**b)


def recorded(n=6):
    """A recording channel after n observer images."""
    ch = REF.ObserverChannel("record")
    for i in range(n):
        assert look(ch, i) == image(i)
    return ch


OBS = recorded()
OBS_META = {"file": "x.observer.npz", "sha256": "f" * 64, "records": 6, "image_bytes": 72, "file_bytes": 100}


def build(c, **kw):
    kw.setdefault("observer_store", dict(OBS_META, records=len(c["observer_channel"])) if isinstance(c.get("observer_channel"), list) else None)
    return REF.build(c, **kw)


def comps(**over):
    """One process's components at S (what `observe` returns), on stand-in values."""
    c = {"task": {"key": "task_1@nominal", "list_index": 3, "id": "task_1", "seed": 7, "specification_sha256": "s" * 64},
         "initial_scene": {"valid": True, "state_hash": "reset-hash", "physics_digest": "p0"},
         "provenance": {"implementation_sha256": {"a.py": "1" * 64}, "run_definitions_sha256": "2" * 64,
                        "policy": {"name": "B2", "model_sha256": "3" * 64}, "versions": {"mujoco": "3.2"}, "python": "3.11"},
         "actions": [[0.0, 0.1], [0.2, 0.3], [0.4, 0.5], [0.6, 0.7]],
         "step_digests": {"digests": ["d0", "d1", "d2", "d3"], "step_index_at_S": 4, "counts": {"deployed": 4}},
         "policy_channel": exchanges(),
         "physics": "physics-at-S", "rng": "rng-at-S",
         "controller": {"seed": 700, "cnt": {"n": 2, "seed": 0, "inf_n": 3}},
         "observer": {"rad": [0.03, 0.03], "obstacles": [[0.1, 0.2, 0.03]], "look_index": 3, "st": [[0.0, 0.1, 0.2, 0.0], [0.3, 0.4, 0.5, 0.0]],
                      "obs_len": 2, "events_len": 5},
         "planner": {"kind": "refused_move", "site": "replan", "episode": {"steps": 300, "moves": [{"object": 0}], "plans": [{"action": "SELECT"}],
                                                                         "looks": {"safe@nominal": [{"index": 0}]}},
                     "moved": [0], "i": 1, "tgt": [0.3, 0.07, 0.0], "st_c": [[0.0, 0.1, 0.2, 0.0]], "cond": "safe@nominal", "oracle": False,
                     "active": True, "replan": {"p": {"action": "ABSTAIN"}, "left": 3, "st": [[0.0, 0.1, 0.2, 0.0]]}},
         "decision": {"runtime": {"e0": {"object": 1, "st": [[0.0, 0.1, 0.2]]}}, "view_id": "v" * 64, "snapshot_sha256": "4" * 64},
         "observer_channel": OBS.served(), "observer_images": list(OBS.native),
         "images": [{"camera1": "a", "camera2": "b", "camera3": "c"}] * 3}
    for k, v in over.items():
        c[k] = v
    return c


def edited(path, value, base=None):
    c = copy.deepcopy(base or comps())
    x = c
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = value
    return c


def state_for(ref, consumed=True, native=0):
    ch = REF.Channel("replay", ref["components"].get("policy_channel") or [], error=REF.ReplayError)
    och = REF.ObserverChannel("replay", ref["components"]["observer_channel"], dict(OBS.store), ref["seal"], error=REF.ReplayError)
    if consumed:
        ch.log = [dict(e) for e in ch.ref]
        for i in range(len(och.ref)):
            look(och, i, native)
    return {"mode": "replay", "ref": ref, "channel": ch, "observer_channel": och}


class Pipe:
    """A policy server's two pipe ends: counts what reaches it; answers every request it receives."""

    def __init__(self):
        self.lines, self.flushed = [], 0

    def write(self, line):
        self.lines.append(line)
        return len(line)

    def flush(self):
        self.flushed += 1

    def readline(self, *a):
        q = json.loads(self.lines[-1])
        return json.dumps({"ok": True, "chunk": [[float(q.get("seed", 0)), 1.0]], "inference_s": 0.25} if q["op"] == "act" else {"ok": True}) + "\n"


def request(i, state=None, images=None):
    return json.dumps({"op": "act", "state": state if state is not None else [0.1 * i], "goal": [1.0], "task": "t", "shape": [2, 2], "seed": 7000 + i,
                       "images": images or {"camera1": "a", "camera2": "b", "camera3": f"c{i}"}}) + "\n"


def drive(ch, pipe, n, **kw):
    """The policy client's own sequence (v2_f028_worker.PolicyClient.__call__): write, flush, readline."""
    i_, o_, out = ch.stdin(pipe), ch.stdout(pipe), []
    for i in range(n):
        i_.write(request(i, **kw))
        i_.flush()
        out.append(json.loads(o_.readline()))
    return out


# ================================================================== the canonical cross-process digest
def test_the_canonical_digest_drops_the_wall_clock_keys_by_name_and_nothing_else():
    assert REF.TIMING_KEYS == ("seconds", "planning_s", "inference_s", "inf_s")
    a = {"plans": [{"action": "SELECT", "planning_s": 0.11, "steps": [{"object": 0, "target": (0.3, 0.0)}]}], "looks": {"x": [{"seconds": 1.0, "index": 0}]},
         "cnt": {"n": 2, "inf_n": 5, "inf_s": 0.9}}
    b = {"plans": [{"action": "SELECT", "planning_s": 9.99, "steps": [{"object": 0, "target": [0.3, 0.0]}]}], "looks": {"x": [{"seconds": 7.0, "index": 0}]},
         "cnt": {"n": 2, "inf_n": 5, "inf_s": 0.1, "inference_s": [0.1]}}
    assert REF.digest(a) == REF.digest(b)                               # timings differ, a tuple is a list: the same state
    for path, v in ((("plans", 0, "action"), "ABSTAIN"), (("plans", 0, "steps", 0, "object"), 1), (("plans", 0, "steps", 0, "target"), [0.3, 1e-12]),
                    (("looks", "x", 0, "index"), 1), (("cnt", "n"), 3), (("cnt", "inf_n"), 6)):   # every other field is in the digest
        c = copy.deepcopy(b)
        x = c
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = v
        assert REF.digest(c) != REF.digest(a), path
    assert REF.digest({"a": 1}) != REF.digest({"a": 1.0}) and REF.digest({"a": 0.0}) != REF.digest({"a": -0.0})   # exact: no numeric tolerance
    assert REF.digest({"a": float("nan")}) == REF.digest({"a": float("nan")}) != REF.digest({"a": float("inf")})
    import numpy as np
    assert REF.digest({"a": np.array([0.5, 1.5]), "b": np.float64(2.0), "c": {3, 1, 2}}) == REF.digest({"a": [0.5, 1.5], "b": 2.0, "c": [1, 2, 3]})


def test_a_component_never_holds_an_object_identity_or_a_value_that_cannot_be_written_down():
    for bad in (object(), lambda: 0, types.SimpleNamespace(a=1), Path("/tmp/x")):
        with pytest.raises(TypeError, match="not a canonical value"):
            REF.digest({"x": bad})
    src = (P1B / "p1b_reference.py").read_text()
    assert "id(" not in src and "getpid" not in src and "digest_of" not in src   # no process identity, not the in-process graph digest


def test_on_the_recorded_d09_captures_the_canonical_digest_is_equal_exactly_when_the_physics_at_S_is_equal():
    """The cross-process evidence the digest is defined from: ten fresh-process captures of D09. The in-process graph
    digest differs in all ten; the canonical digest of the whole row groups them exactly as their physics does."""
    rows = []
    for d in sorted(glob.glob(str(P1B / "d09_evidence" / "roundd09_*"))):
        r = json.loads(open(d + "/w00_P1A.jsonl").readline())
        sc = json.load(gzip.open(d + "/w00_DIAG.json.gz"))
        r.pop("job")                                                    # the launcher's job index (not state)
        rows.append((sc["at_S"]["parts"]["physics"], sc["at_S"]["parts"]["rng"], sc["at_S"]["parts"]["graph"], REF.digest(r),
                     REF.digest(r["branches"]["export"]["runtime"]), REF.digest(REF.runtime_only(r["episode"]))))
    assert len(rows) == 10 and len({g for _, _, g, *_ in rows}) == 10    # the graph digest: ten different values
    assert len({p for p, *_ in rows}) == 4 and len({r for _, r, *_ in rows}) == 1
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            assert (a[0] == b[0]) == (a[3] == b[3]) == (a[4] == b[4])  # equal physics <=> equal canonical row and decision context
            assert a[0] != b[0] or a[5] == b[5]
    r = json.loads(open(sorted(glob.glob(str(P1B / "d09_evidence" / "roundd09_*")))[0] + "/w00_P1A.jsonl").readline())
    assert REF.digest({**r, "seconds": r["seconds"] + 1.0}) == REF.digest(r) != REF.digest({**r, "steps": {**r["steps"], "deployed": r["steps"]["deployed"] + 1}})


# ================================================================== a reference is immutable and holds no truth
def test_a_reference_is_sealed_with_every_component_and_its_opportunity_and_reads_back_intact(tmp_path):
    ref = build(comps(), opportunity={"arms": {"B1": {"decision": {"available": True, "planning_s": 0.3}}}})
    assert REF.problems(ref) == [] and set(ref["digests"]) == set(REF.EXACT) == set(REF.WHAT) and ref["exact"] == list(REF.EXACT)
    assert len(REF.EXACT) == 13 and REF.EXACT[:12] == ("task", "initial_scene", "provenance", "actions", "step_digests", "policy_channel", "physics", "rng",
                                                      "controller", "observer", "planner", "decision")   # the twelve of v1, unchanged, and the observer channel
    assert REF.EXACT[12] == "observer_channel" and not set(REF.REPORTED) & set(REF.EXACT) and REF.REPORTED == ("images", "observer_images")
    rec = REF.write(tmp_path / "k.reference.json.gz", ref)
    assert rec["seal"] == ref["seal"] and rec["steps"] == 4 and rec["policy_requests"] == 3
    back = REF.load(tmp_path / "k.reference.json.gz", expect=rec)
    assert back == json.loads(json.dumps(ref)) and REF.compare(back, comps())["verified"]
    other = build(comps(), opportunity={"arms": {"B1": {"decision": {"available": False}}}})
    assert other["seal"] != ref["seal"] and other["digests"] == ref["digests"]   # the opportunity is bound by the seal, apart from the state


def test_a_modified_reference_artifact_is_refused(tmp_path):
    ref = build(comps())
    f = tmp_path / "k.reference.json.gz"
    rec = REF.write(f, ref)

    def rewrite(edit, reseal=False, redigest=False):
        r = copy.deepcopy(ref)
        edit(r)
        if redigest:
            r["digests"] = {c: REF.digest(r["components"][c]) for c in REF.EXACT}
        if reseal:
            r["seal"] = REF.digest({k: v for k, v in r.items() if k != "seal"})
        with gzip.open(f, "wt") as g:
            json.dump(r, g)
    edits = {"an action": lambda r: r["components"]["actions"][2].__setitem__(0, 0.41),
             "a step digest": lambda r: r["components"]["step_digests"]["digests"].__setitem__(1, "dX"),
             "a recorded policy reply": lambda r: r["components"]["policy_channel"][0]["chunk"][0].__setitem__(0, 9.0),
             "the refusal decision": lambda r: r["components"]["decision"]["runtime"]["e0"].__setitem__("object", 0),
             "the planner state": lambda r: r["components"]["planner"]["replan"].__setitem__("left", 2),
             "the randomness digest": lambda r: r["components"].__setitem__("rng", "other"),
             "the checkpoint identity": lambda r: r["components"]["provenance"]["policy"].__setitem__("model_sha256", "9" * 64),
             "the opportunity": lambda r: r.__setitem__("opportunity", {"arms": {}}),
             "a digest": lambda r: r["digests"].__setitem__("physics", "0" * 64),
             "the contract's component list": lambda r: r.__setitem__("exact", list(REF.EXACT)[:-1]),
             "the timing keys": lambda r: r.__setitem__("timing_keys", list(REF.TIMING_KEYS) + ["steps"])}
    for name, edit in edits.items():
        rewrite(edit)                                                   # the content alone
        with pytest.raises(REF.ReplayError, match="not valid"):
            REF.load(f)
        if name in edits and name.startswith(("an action", "a step", "a recorded", "the refusal", "the planner", "the randomness", "the checkpoint")):
            rewrite(edit, reseal=True)                                  # re-sealed without its component digest: the content is not the digest's
            with pytest.raises(REF.ReplayError, match="not valid"):
                REF.load(f)
        if name == "a digest":                                          # (recomputing the digests would undo this edit)
            continue
        rewrite(edit, redigest=True)                                    # with its component digest recomputed
        with pytest.raises(REF.ReplayError, match="not valid"):
            REF.load(f)
        rewrite(edit, redigest=True, reseal=True)                       # re-sealed: intact in itself, but not the one the export row recorded
        if name not in ("the contract's component list", "the timing keys"):
            assert REF.problems(json.load(gzip.open(f, "rt"))) == []
        with pytest.raises(REF.ReplayError, match="not valid"):
            REF.load(f, expect=rec)
    f.write_bytes(b"not a gzip file")
    with pytest.raises(REF.ReplayError, match="cannot be read"):
        REF.load(f)
    with pytest.raises(REF.ReplayError, match="nothing to replay"):
        REF.load(tmp_path / "absent.reference.json.gz")
    assert REF.problems({"schema": "other"}) == ["not a reference of this schema"] and REF.problems(None)


def test_a_reference_holds_no_simulator_truth():
    ep = {"plans": [{"action": "ABSTAIN", "replan": {"checks": {"ok": False}, "harness_move_check_on_truth": {"feasible": True}}}],
          "refusals": [{"object": 1, "harness_move_check_on_truth": {"feasible": True}}], "harness_plan_on_truth": "SELECT", "goals_met": [True, False]}
    clean = REF.runtime_only(ep)
    assert REF.truth_paths(ep) and REF.truth_paths(clean) == []
    assert clean == {"plans": [{"action": "ABSTAIN", "replan": {"checks": {"ok": False}}}], "refusals": [{"object": 1}]}
    with pytest.raises(REF.ReplayError, match="no simulator truth"):   # a truth field that reached a component is refused, never sealed
        build(edited(("planner", "episode"), ep))
    with pytest.raises(REF.ReplayError, match="no simulator truth"):
        build(edited(("decision", "runtime"), {"e0": {}, "truth_st": [[0.0]]}))
    ref = build(comps(), opportunity={"arms": {"B1": {"decision": {"available": True, "harness_move_check_on_truth": {"feasible": True}}}}})
    assert ref["opportunity"] == {"arms": {"B1": {"decision": {"available": True}}}}   # the library record under the seal likewise
    assert REF.truth_paths(ref["components"]) == [] and "truth" not in json.dumps(ref)
    r = json.loads(open(sorted(glob.glob(str(P1B / "d09_evidence" / "roundd09_*")))[0] + "/w00_P1A.jsonl").readline())
    assert REF.truth_paths(r["episode"]) and REF.truth_paths(REF.runtime_only(r["episode"])) == []   # the deployed record does carry such fields
    assert REF.truth_paths(r["branches"]["export"]["runtime"]) == []    # the run-time view of the decision never did


def test_the_observed_components_are_listed_field_by_field_from_run_time_records(monkeypatch, fake_w53):
    """`observe` on the fake world: the same refusal observed in two processes' worth of state is equal component by
    component; the deployed record's truth fields are not in it; the task is bound by digest, not copied."""
    import p1a_pilot as PP
    import v2_f046_worker as M46
    monkeypatch.setattr(TQ.I, "BOX", TQ.WIDE)
    monkeypatch.setattr(M46, "B", TQ.QBench)
    got = []
    for _ in range(2):
        E, env = TQ.fw_env(fake_w53, monkeypatch, 0, PP.BR.Env)
        E.B.recorder = types.SimpleNamespace(actions=[[0.0, 1.0]], digests=["d0"], counts={"deployed": 1})
        ch = REF.Channel("record")
        ch.log = [dict(e, images={"camera3": "w"}) for e in exchanges(2)]
        st = {"mode": "record", "channel": ch, "observer_channel": recorded(), "ctl": E.ctl, "initial_scene": {"valid": True, "state_hash": "h", "physics_digest": "p"}}
        c = REF.observe(st, E.B, env, E.st.captures[0], TQ.D2T.TASK, {"key": "k@clean", "list_index": 0}, {"e0": {"object": 1}}, "view", {"view": 1},
                        {"policy": {"model_sha256": "m"}}, episode=PP.RUN._episode, jsonable=lambda x: json.loads(json.dumps(x, default=PP.RUN._jsonable)))
        assert ch.frozen and st["observer_channel"].frozen and set(c) == set(REF.EXACT) | set(REF.REPORTED)
        got.append(c)
    a, b = got
    ref = build(a)
    assert REF.compare(ref, b)["verified"]
    assert a["task"] == {"key": "k@clean", "list_index": 0, "id": TQ.D2T.TASK["id"], "seed": TQ.D2T.TASK["seed"], "specification_sha256": REF.digest(TQ.D2T.TASK)}
    assert a["physics"] == env.S.parts["physics"] and a["rng"] == env.S.parts["rng"] and a["controller"]["seed"] == E.ctl[0].seed
    assert a["planner"]["site"] == env.L["site"] and a["planner"]["i"] == env.L["i"] and a["planner"]["episode"]["steps"] == env.L["rec"]["steps"]
    assert a["observer"]["look_index"] == E.st.captures[0]["live"]["look_index"] and a["observer"]["st"] == E.st.captures[0]["live"]["st"]
    assert REF.truth_paths(a["planner"]) == [] and "root:" not in json.dumps(ref["digests"]) and "graph" not in ref["digests"]


# ================================================================== the exact verification contract
def test_a_faithful_replay_is_admitted_and_only_then_is_the_live_policy_channel_released():
    ref = build(comps())
    st = state_for(ref)
    assert not st["channel"].released
    rec = REF.admit(st, comps())
    assert rec["verified"] and rec["channel_released"] and st["channel"].released and rec["components"] == list(REF.EXACT)
    assert rec["seal"] == ref["seal"] and rec["policy_requests_replayed"] == 3 == rec["policy_inferences_avoided"]
    t = comps()                                                         # wall-clock values inside a component never matter
    t["planner"]["episode"]["plans"][0]["planning_s"] = 3.3
    t["controller"]["cnt"]["inf_s"] = 1.2
    assert REF.compare(ref, t)["verified"]


CASES = {
    "a corrupted action": (("actions", 2), [0.4, 0.5000001], ["actions"]),
    "a missing step": (("actions",), comps()["actions"][:-1], ["actions"]),
    "an added step": (("actions",), comps()["actions"] + [[0.0, 0.0]], ["actions"]),
    "reordered actions": (("actions",), comps()["actions"][::-1], ["actions"]),
    "a different physical step digest": (("step_digests", "digests", 1), "dX", ["step_digests"]),
    "a missing step digest": (("step_digests", "digests"), ["d0", "d1", "d2"], ["step_digests"]),
    "S at another step": (("step_digests", "step_index_at_S"), 3, ["step_digests"]),
    "an incorrect initial state": (("initial_scene", "physics_digest"), "p-other", ["initial_scene"]),
    "another reset hash": (("initial_scene", "state_hash"), "other", ["initial_scene"]),
    "another task": (("task", "specification_sha256"), "t" * 64, ["task"]),
    "another policy checkpoint": (("provenance", "policy", "model_sha256"), "9" * 64, ["provenance"]),
    "another implementation": (("provenance", "implementation_sha256", "a.py"), "8" * 64, ["provenance"]),
    "another simulator version": (("provenance", "versions", "mujoco"), "3.3", ["provenance"]),
    "different physics at S": (("physics",), "other", ["physics"]),
    "physical equality with a different controller counter": (("controller", "cnt", "n"), 3, ["controller"]),
    "physical equality with a different controller seed": (("controller", "seed"), 701, ["controller"]),
    "physical equality with a different observer estimate": (("observer", "st", 0, 2), 0.2000001, ["observer"]),
    "physical equality with a different observer history": (("observer", "look_index"), 4, ["observer"]),
    "physical equality with one more look in memory": (("observer", "obs_len"), 3, ["observer"]),
    "physical equality with a stale obstacle in memory": (("observer", "obstacles"), [[0.1, 0.2, 0.03], [0.5, 0.5, 0.03]], ["observer"]),
    "a changed planner budget": (("planner", "replan", "left"), 2, ["planner"]),
    "a changed plan in the episode record": (("planner", "episode", "plans", 0, "action"), "ABSTAIN", ["planner"]),
    "a changed moved set": (("planner", "moved"), [0, 1], ["planner"]),
    "a changed refused target": (("planner", "tgt", 0), 0.31, ["planner"]),
    "a changed decision estimate": (("decision", "runtime", "e0", "object"), 0, ["decision"]),
    "another decision view": (("decision", "view_id"), "w" * 64, ["decision"]),
    "another snapshot": (("decision", "snapshot_sha256"), "5" * 64, ["decision"]),
    "mismatched random-number state": (("rng",), "rng-other", ["rng"]),
    "a different policy reply": (("policy_channel", 1, "chunk"), [[0.02, 0.5]], ["policy_channel"]),
    "a different policy request": (("policy_channel", 1, "exact"), "0" * 64, ["policy_channel"]),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_changed_component_is_detected_on_its_own_and_the_replay_is_not_admitted(name):
    """Everything else is equal in each case, the physics at S included wherever the case is not about physics:
    physical equality never stands in for the controller, the observer, the planner or the decision context."""
    path, value, want = CASES[name]
    ref = build(comps())
    live = edited(path, value)
    r = REF.compare(ref, live)
    assert not r["verified"] and r["differs"] == want, (name, r["differs"])
    if want not in (["physics"], ["step_digests"], ["initial_scene"]):
        assert r["digests"]["physics"] == ref["digests"]["physics"]    # physical equality holds, and is not enough
    st = state_for(ref)
    with pytest.raises(REF.ReplayError, match="replay not admitted"):
        REF.admit(st, live)
    assert not st["channel"].released


def test_the_first_differing_step_is_reported_for_diagnosis():
    ref = build(comps())
    assert REF.compare(ref, edited(("actions", 2), [9.0, 9.0]))["detail"] == {"first_differing_action": 2}
    assert REF.compare(ref, edited(("actions",), comps()["actions"][:3]))["detail"] == {"first_differing_action": 3}
    assert REF.compare(ref, edited(("step_digests", "digests", 1), "x"))["detail"] == {"first_differing_step_digest": 1, "step_digests_first_differing_path": ".digests[1]"}
    assert REF.compare(ref, edited(("policy_channel", 2, "chunk"), [[1.0]]))["detail"] == {"first_differing_policy_exchange": 2}


@pytest.mark.parametrize("missing", ["rng", "physics", "initial_scene", "controller", "observer", "planner", "decision", "provenance", "actions",
                                     "step_digests", "policy_channel", "task"])
def test_a_missing_component_never_passes_in_a_reference_or_in_a_replay(missing):
    with pytest.raises(REF.ReplayError, match="needs every component"):
        build(comps(**{missing: None}))
    ref = build(comps())
    r = REF.compare(ref, comps(**{missing: None}))
    assert not r["verified"] and missing in r["differs"] and missing in r["missing"]
    lost = copy.deepcopy(ref)                                           # a reference that lost a component after the capture
    lost["components"].pop(missing)
    lost["seal"] = REF.digest({k: v for k, v in lost.items() if k != "seal"})
    assert any(f"{missing}: missing" in w for w in REF.problems(lost))
    with pytest.raises(REF.ReplayError, match="not valid"):
        REF.admit(state_for(lost), comps())


def test_missing_and_mismatched_random_number_provenance_is_refused():
    for bad in ("", None, 0, ["x"]):                                    # no usable randomness digest
        with pytest.raises(REF.ReplayError, match="needs every component"):
            build(comps(rng=bad))
        assert "rng" in REF.missing(comps(rng=bad))
    ref = build(comps())
    r = REF.compare(ref, comps(rng="another generator state"))          # equal physics, another generator state
    assert r["differs"] == ["rng"] and r["digests"]["physics"] == ref["digests"]["physics"]
    for bad in ({"valid": False, "state_hash": "h", "physics_digest": "p"}, {"valid": True, "state_hash": None, "physics_digest": "p"},
                {"valid": True, "state_hash": "h"}):                    # the initial scene's provenance likewise
        assert "initial_scene" in REF.missing(comps(initial_scene=bad))
        assert not REF.compare(ref, comps(initial_scene=bad))["verified"]


def test_no_check_of_the_contract_is_tolerance_based():
    ref = build(comps())
    for path, v in ((("observer", "st", 0, 0), 1e-15), (("planner", "tgt", 1), 0.07 + 1e-15), (("actions", 0, 1), 0.1 + 1e-16)):
        live = edited(path, v)
        same = REF.digest(live) == REF.digest(comps())                  # 0.1 + 1e-16 is 0.1 in binary64: only a real difference counts
        assert REF.compare(ref, live)["verified"] == same
    assert not REF.compare(ref, edited(("observer", "st", 0, 0), 1e-15))["verified"]
    src = (P1B / "p1b_reference.py").read_text()
    for word in ("isclose", "allclose", "abs(", "<= ", "tol"):
        assert word not in src.split("def compare")[1].split("def admit")[0], word


def test_images_are_compared_and_reported_and_are_never_a_criterion():
    ref = build(comps())
    live = comps(images=[{"camera1": "a", "camera2": "b", "camera3": "another render"}] + comps()["images"][1:])
    r = REF.compare(ref, live)
    assert r["verified"] and r["images"]["differing_requests"] == [0] and r["images"]["requests"] == 3
    assert REF.admit(state_for(ref), live)["images"]["differing_requests"] == [0]


# ================================================================== the policy channel
def test_recording_passes_every_exchange_through_and_logs_it_until_frozen():
    ch, pipe = REF.Channel("record"), Pipe()
    out = drive(ch, pipe, 3)
    assert len(pipe.lines) == 3 and pipe.flushed == 3 and [o["chunk"] for o in out] == [[[7000.0 + i, 1.0]] for i in range(3)]
    assert [e["chunk"] for e in ch.log] == [o["chunk"] for o in out] and all("inference_s" not in e for e in ch.log)
    assert [e["exact"] for e in ch.log] == [e["exact"] for e in exchanges()] and set(ch.log[0]["images"]) == {"camera1", "camera2", "camera3"}
    ch.freeze()                                                         # after S: the arms' own requests are not the reference's
    drive(ch, pipe, 1)
    assert len(ch.log) == 3 and len(pipe.lines) == 4
    ch.stdin(pipe).write(json.dumps({"op": "close"}) + "\n")
    assert len(ch.log) == 3


def test_replay_answers_from_the_reference_without_reaching_the_server():
    rec, pipe = REF.Channel("record"), Pipe()
    drive(rec, pipe, 3)
    ch, server = REF.Channel("replay", rec.log), Pipe()
    out = drive(ch, server, 3)
    assert server.lines == [] and server.flushed == 0                   # no request reached the policy server: no inference
    assert [o["chunk"] for o in out] == [e["chunk"] for e in rec.log] and all(o["ok"] and o["inference_s"] == 0.0 for o in out)
    assert ch.served() == rec.served() and ch.images_differ == []
    assert rec.log[0]["chunk"] == [[7000.0, 1.0]] and ch.ref[0] is not rec.log[0]   # the reference's records are copied, never written to
    ch.release()
    assert ch.ref == [] and ch.accounting() == {"mode": "replay", "exchanges": 3, "released": True, "recorded_left": 0, "live_after_boundary": 0}
    drive(ch, server, 1)                                                # after the verification: the live server again
    assert len(server.lines) == 1 and len(ch.log) == 3 and ch.accounting()["live_after_boundary"] == 1


def test_replay_stops_at_a_request_that_differs_in_any_non_image_field():
    rec, pipe = REF.Channel("record"), Pipe()
    drive(rec, pipe, 3)
    for field, v in (("state", [0.1234]), ("goal", [2.0]), ("task", "another instruction"), ("shape", [4, 4]), ("seed", 1), ("extra", 1)):
        ch, server = REF.Channel("replay", rec.log), Pipe()
        drive(ch, server, 1)
        q = json.loads(request(1))
        q[field] = v
        with pytest.raises(REF.ReplayError, match="differs from the reference in its non-image fields"):
            ch.stdin(server).write(json.dumps(q) + "\n")
        assert server.lines == [] and len(ch.log) == 1, field


def test_a_different_wrist_image_is_reported_and_the_recorded_reply_is_still_used():
    rec, pipe = REF.Channel("record"), Pipe()
    drive(rec, pipe, 2)
    ch, server = REF.Channel("replay", rec.log), Pipe()
    out = drive(ch, server, 2, images={"camera1": "a", "camera2": "b", "camera3": "rendered differently"})
    assert [o["chunk"] for o in out] == [e["chunk"] for e in rec.log] and server.lines == []
    assert ch.images_differ == [{"request": 0, "cameras": ["camera3"]}, {"request": 1, "cameras": ["camera3"]}]


def test_the_live_policy_stays_locked_until_the_whole_replay_is_verified():
    rec, pipe = REF.Channel("record"), Pipe()
    drive(rec, pipe, 2)
    ch, server = REF.Channel("replay", rec.log), Pipe()
    drive(ch, server, 2)
    with pytest.raises(REF.ReplayError, match="is not in the reference"):   # one request more than the reference: never sent live
        ch.stdin(server).write(request(2))
    assert server.lines == []
    short, server2 = REF.Channel("replay", rec.log), Pipe()
    drive(short, server2, 1)
    with pytest.raises(REF.ReplayError, match="1 policy requests replayed, the reference holds 2"):   # an unconsumed reply: not the same trajectory
        short.release()
    assert not short.released
    st = {**state_for(build(comps(policy_channel=rec.served()))), "channel": short}
    with pytest.raises(REF.ReplayError):
        REF.admit(st, comps(policy_channel=rec.served()))
    assert not short.released


def test_no_policy_request_passes_between_the_end_of_a_replay_and_its_verification():
    """Attempt 5: a replay channel frozen for the component read is locked, not transparent. Whatever the replay
    consumed, a request before `release` raises and never reaches the server; a failed verification leaves it locked."""
    rec, pipe = REF.Channel("record"), Pipe()
    drive(rec, pipe, 2)
    for consumed in (0, 1, 2):
        ch, server = REF.Channel("replay", rec.log), Pipe()
        drive(ch, server, consumed)
        ch.freeze()
        for i in (consumed, 0, 5):                                      # the next recorded request, an earlier one, one past the reference
            with pytest.raises(REF.ReplayError, match="before its state was verified"):
                ch.stdin(server).write(request(i))
        assert server.lines == [] and server.flushed == 0 and len(ch.log) == consumed and not ch.released
        ch.stdin(server).write(json.dumps({"op": "close"}) + "\n")      # a non-inference message is not a policy request
        assert len(server.lines) == 1
    ch, server = REF.Channel("replay", rec.log), Pipe()                 # a failed verification: still locked
    drive(ch, server, 2)
    ch.freeze()
    st = {**state_for(build(comps(policy_channel=rec.served()))), "channel": ch}
    with pytest.raises(REF.ReplayError, match="not admitted"):
        REF.admit(st, comps(policy_channel=rec.served(), physics="another state"))
    with pytest.raises(REF.ReplayError, match="before its state was verified"):
        ch.stdin(server).write(request(0))
    assert server.lines == [] and not ch.released
    assert REF.admit(st, comps(policy_channel=rec.served()))["channel_released"]   # verified: only now the live server
    drive(ch, server, 1)
    assert len(server.lines) == 1 and len(ch.log) == 2


# ================================================================== the worker's hooks
class FakeProc:
    def __init__(self):
        self.stdin = self.stdout = Pipe()


def fake_backend(reset_hash="h", physics="p0"):
    F52 = types.SimpleNamespace(reset=lambda sim, t: {"valid": True, "state_hash": reset_hash})
    pol = types.SimpleNamespace(proc=FakeProc())
    H = types.SimpleNamespace(_controllers=lambda out, scripted: ("ctl_a", "ctl_b", "switch", pol))
    return types.SimpleNamespace(W59=types.SimpleNamespace(F52=F52), H=H, physics_digest=lambda sim: physics, pol=pol)


def test_the_session_records_the_initial_scene_and_installs_the_channel_and_restores_every_hook(monkeypatch):
    import att2p2_probe as P
    import p1a_pilot as PP
    B = fake_backend()
    reset0, c0 = B.W59.F52.reset, B.H._controllers
    monkeypatch.setattr(PP.A, "make_backend", lambda: B)
    mk = PP.A.make_backend
    st = {"mode": "record"}
    with REF.session(st):
        b = PP.A.make_backend()
        assert b is B and B.W59.F52.reset is not reset0
        B.W59.F52.reset("sim", {})
        B.W59.F52.reset("sim", {})                                      # a later reset is counted, the episode's is the first
        out = B.H._controllers("out", False)
        assert out[3] is B.pol and isinstance(B.pol.proc.stdin, REF._End) and st["channel"].mode == "record" and st["ctl"] is out
        assert issubclass(st["error"], P.SafetyStop)
    assert st["initial_scene"] == {"valid": True, "state_hash": "h", "physics_digest": "p0"} and st["n_resets"] == 2
    assert PP.A.make_backend is mk and B.W59.F52.reset is reset0 and B.H._controllers is c0


def test_a_replay_from_another_initial_scene_or_without_a_policy_channel_stops_at_once(monkeypatch):
    import att2p2_probe as P
    import p1a_pilot as PP
    ref = build(comps(initial_scene={"valid": True, "state_hash": "h", "physics_digest": "p0"}))
    for B, ok in ((fake_backend(), True), (fake_backend(physics="p-other"), False), (fake_backend(reset_hash="other"), False)):
        monkeypatch.setattr(PP.A, "make_backend", lambda B=B: B)
        st = {"mode": "replay", "ref": ref, "observer_store": dict(OBS.store)}
        with REF.session(st):
            PP.A.make_backend()
            assert st["observer_channel"].mode == "replay" and st["observer_channel"].seal == ref["seal"] and "observer_store" not in st
            if ok:
                B.W59.F52.reset("sim", {})
                B.H._controllers("out", False)
                assert st["channel"].mode == "replay" and len(st["channel"].ref) == 3 and not st["channel"].released
            else:
                with pytest.raises(P.SafetyStop, match="the initial scene is not the reference's"):
                    B.W59.F52.reset("sim", {})
    B = fake_backend()
    B.H._controllers = lambda out, scripted: ("a", "b", None, None)    # a scripted controller has no policy channel
    monkeypatch.setattr(PP.A, "make_backend", lambda: B)
    with REF.session({"mode": "record"}):
        PP.A.make_backend()
        with pytest.raises(P.SafetyStop, match="no policy channel"):
            B.H._controllers("out", True)
    assert REF.problems(ref) == []                                      # the sessions never wrote to the reference


# ================================================================== the Q0 rules around a reference
def test_the_core_rounds_record_in_round_0_and_replay_development_cases_and_q0_installs_its_own_rule():
    """Core integration: round 0 records; a later round replays a DEVELOPMENT case from round 0's reference and gives
    a regression or agent-unseen case (no reference exists) a fresh capture."""
    assert PI.reference_of("0", "export", {"key": "k"}) == {"mode": "record"}
    assert PI.reference_of("final", "refusal_final", {"key": "not a development case"}) is None
    assert PI.reference_of("2", "refusal", {"key": "not a development case"}) is None
    held = PI.reference_of
    with Q.as_q0():
        assert PI.reference_of is Q.reference_of and PI.capture_stop is Q._no_capture_stop
        assert PI.reference_of("q0e", "export", {"key": "k"}) == {"mode": "record"}
    assert PI.reference_of is held and PI.capture_stop is not Q._no_capture_stop
    assert "docs/scale001/m10/ddce/att3/p1b/p1b_reference.py" in PI.P1B_CODE   # pinned with the implementation (and so bound by a GO)


def test_a_historical_mismatch_never_ends_the_q0_export_round():
    """A class C capture (a different historical refusal) ends neither a core round (it earns no historical credit;
    the user 2026-12-21) nor the Q0 export round (Q0 attempt 4 records it)."""
    import test_m10_att3_p1b as T
    e = Q.dev_panel()[3]
    row = T.export_row(e)
    e0 = row["branches"]["export"]["runtime"]["e0"]
    e0["object"] = (e0["object"] + 1) % len(e0["st"])
    assert PI.capture_stop([row]) is None and Q._no_capture_stop([row]) is None
    sv = PI.export_verdict([row])
    assert sv["classes"][e["key"]] == "C" and sv["historical_credit"][e["key"]] is False and e["key"] in sv["usable_panel"]["no_historical_credit"]
    q = Q.check_export([row], "complete")["q0_a"]
    assert q["A_failure_identity"]["different"] == [e["case"]] and q["denominator"] == 15 and q["attempted"] == 1


def write_export(tmp_path, monkeypatch, e, comp):
    import p1a_pilot as PP
    out = tmp_path / "q0"
    st = out / "roundq0e"
    st.mkdir(parents=True)
    monkeypatch.setattr(Q, "OUT", out)
    snap = {"view": {"x": 1}}
    comp = edited(("decision", "snapshot_sha256"), REF.digest(snap), comp)
    f = PI.reference_path(st, e["key"])
    rec = REF.write(f, build(comp, observer_store=REF.write_store(REF.store_path(f), OBS)))
    (st / f"{e['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps(snap))
    row = {"key": e["key"], "list_index": e["list_index"], "branches": {"export": {"view_id": comp["decision"]["view_id"], "reference": rec}}}
    (st / "w00_P1A.jsonl").write_text(json.dumps(row) + "\n")
    assert PP.rows(st) == [row]
    return st, row


def test_an_execute_worker_starts_only_from_the_intact_reference_its_export_row_recorded(tmp_path, monkeypatch):
    e = Q.dev_panel()[0]
    st, row = write_export(tmp_path, monkeypatch, e, comps())
    s = Q.reference_of("q0x", "refusal", e)
    assert s["mode"] == "replay" and s["ref"]["seal"] == row["branches"]["export"]["reference"]["seal"]
    f, snap, rowf = PI.reference_path(st, e["key"]), st / f"{e['key'].replace('@', '__')}.snapshot.json", st / "w00_P1A.jsonl"
    keep = {p: p.read_bytes() for p in (f, snap, rowf)}

    def refused(match):
        with pytest.raises(SystemExit, match=match):
            Q.reference_of("q0x", "refusal", e)
        for p, b in keep.items():
            p.write_bytes(b)
    REF.write(f, build(edited(("observer", "look_index"), 9, s["ref"]["components"] | {"images": []}), observer_store=s["ref"]["observer_store"]))   # another, intact reference
    refused("not the one its export row recorded")
    f.unlink()
    refused("nothing to replay")
    snap.write_text(json.dumps({"view": {"x": 2}}))                     # the agent evidence's snapshot is not the reference's
    refused("not the one the reference binds")
    rowf.write_text(json.dumps({**row, "branches": {"export": {**row["branches"]["export"], "view_id": "another"}}}) + "\n")
    refused("not the one the reference binds")
    rowf.write_text(json.dumps({**row, "branches": {"export": {"view_id": "v"}}}) + "\n")
    refused("no single reference")
    rowf.write_text((json.dumps(row) + "\n") * 2)                       # two rows for one case: never one of the two chosen
    refused("no single reference")
    assert Q.reference_of("q0x", "refusal", e)["mode"] == "replay"


# ================================================================== an incorrectly reconstructed reference on the production path
BROKEN = {
    "another physical step": lambda st, E: E.B.recorder.digests.__setitem__(1, "diverged"),
    "a missing step": lambda st, E: (E.B.recorder.actions.pop(), E.B.recorder.digests.pop()),
    "a corrupted action": lambda st, E: E.B.recorder.actions[0].__setitem__(0, 0.5),
    "another initial scene": lambda st, E: st["initial_scene"].update(physics_digest="other"),
    "a different controller counter at equal physics": lambda st, E: E.ctl[0].cnt.update(n=E.ctl[0].cnt["n"] + 1),
    "an unconsumed recorded reply": lambda st, E: st["channel"].log.pop(),
    "a different policy reply": lambda st, E: st["channel"].log[0].update(chunk=[[9.9]]),
}


@needs_bwrap
@pytest.mark.parametrize("name", sorted(BROKEN))
def test_no_arm_runs_on_an_incorrectly_reconstructed_reference(name, tmp_path, monkeypatch, fake_w53):
    """Q0's export, cpu and execute steps through the production launcher and worker; the execute worker of D01
    reconstructs its reference incorrectly. The replay is not admitted: a safety stop, no branch phase (C0, the
    controls, the generated path) on that state, the live policy channel locked, the round and Q0-B not passed."""
    import p1b_branch as GB
    ran = []
    phases0 = GB.phases
    monkeypatch.setattr(GB, "phases", lambda env, arts, kit, **kw: (ran.append(1), phases0(env, arts, kit, **kw))[1])
    env = TQ.q0_production(tmp_path, monkeypatch, fake_w53, tamper={("roundq0x", "D01"): BROKEN[name]})
    assert ran == [] and env["refused"] and env["refused"][0][0] == "q0x"   # D01 is the first execute job: nothing ran after its stop
    assert not env["state"]["channel"].released
    rows = TQ.PP_rows(env["out"] / "roundq0x")
    assert len(rows) == 1 and "replay not admitted" in rows[0]["safety_stop"] and "branches" not in rows[0]
    res = json.loads((env["out"] / "Q0_RESULT.json").read_text())
    assert not res["pass"] and not res["q0_b"]["pass"] and not res["checks"]["q0_b_replay"]["pass"]
    assert any("safety stop" in s for s in res["stop"]) and any("Q0-B: the fresh-process replay" in s for s in res["stop"])
    assert len(res["q0_a"]["A_failure_identity"]["same"]) == 15       # Q0-A is reported whatever Q0-B's outcome
    assert [(r["step"], r.get("outcome")) for r in Q.consumption() if r["event"] == "end"] == [("export", "complete"), ("cpu", "complete"), ("execute", "stopped")]


@needs_bwrap
def test_a_refusal_is_captured_once_and_its_reference_is_never_overwritten(tmp_path, monkeypatch, fake_w53):
    import p1a_pilot as PP
    first = {}

    def planted(st, E):                                                 # a reference of D01 exists before its export worker reaches S
        first.update(REF.write(PI.reference_path(PP.STAGE, Q.dev_panel()[0]["key"]), build(comps())))
    with pytest.raises(SystemExit, match="not authorized"):            # the export stopped: the cpu step is refused
        TQ.q0_production(tmp_path, monkeypatch, fake_w53, tamper={("roundq0e", "D01"): planted})
    st = tmp_path / "out_q0" / "roundq0e"
    rows = TQ.PP_rows(st)
    assert len(rows) == 1 and "already exists: a refusal is captured once" in rows[0]["safety_stop"]
    assert REF.load(PI.reference_path(st, rows[0]["key"]), expect=first)["seal"] == first["seal"]   # the first reference, untouched
    assert json.loads((st / "RUN.json").read_text())["end"] != "complete"
