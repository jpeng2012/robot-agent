"""m10c1_comp1 (user turn 33): generic component tools, three-version protocol, isolation, budget, scorer. CPU only, mocked provider."""
import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import acquisition_budget_v2 as BV
import m10_c1 as C
import m10_comp as K
import m10_comp_score as S
import m10_comp_tools as T

GOOD = "import numpy as np\ndef component(obs):\n    return {'axis': (-tcp_rotation(obs['eef_pose'])[:, 2]).tolist(), 'sigma_deg': 0.5}\n"
BAD = "def component(obs):\n    return {'axis': [1.0, 0, 0]}\n"
REPEAT = [{"check": "repeat", "output": "axis", "metric": "angle_deg", "pairs": [["r01/a", "r01/b"]]}]
needs_data = pytest.mark.skipif(not (K.DATA / "dev").is_dir() or not T.POLICY_PY.exists(), reason="local datasets or sandbox interpreter missing")
sandbox = needs_data


def tools(run_worker=T.worker):
    return T.Tools(K.DATA / "dev", K.dev_index(), K.HELPERS, run_worker)


def ask(name, **a):
    return (name, a)


class U(dict):
    def model_dump(self):
        return dict(self)


def usage(prompt=3000, out=3000):
    return U(input_tokens=0, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=prompt, cache_creation={"ephemeral_5m_input_tokens": prompt, "ephemeral_1h_input_tokens": 0})


class Model:
    """Scripted model step; records every request."""

    def __init__(self, *turns, use=None, stop="tool_use"):
        self.turns, self.seen, self.use, self.stop = list(turns), [], use or usage(), stop

    def __call__(self, system, messages, tools, plan):
        self.seen.append(json.loads(json.dumps(messages, default=lambda o: vars(o))))
        n, t = len(self.seen), self.turns.pop(0)
        if isinstance(t, BaseException):
            raise t
        blocks = [NS(type="tool_use", id=f"t{n}{i}", name=x[0], input=x[1]) for i, x in enumerate(t)] or [NS(type="text", text="done")]
        return NS(content=blocks, stop_reason=self.stop if t else "end_turn", usage=self.use)


def fake_worker(d, cells, wall):
    return [{"stdout": T.SENT + json.dumps({"text": "ran", "error": None, "images": [], "results": [{"check": "repeat", "difference": {"n": 1}}]}), "error": None} for _ in cells]


def session(tmp_path, model, w=fake_worker):
    return K.Session(tmp_path / "s", tools(w), model)


W0, W1 = ask("write_component", code=GOOD), ask("write_component", code=GOOD + "# 1\n")
VER, SUB = ask("verify_component", version="w2", checks=REPEAT), ask("submit_component", version="w2")


# ------------------------------------------------------------------ A. generic tools
def test_the_tools_do_not_name_the_task_and_no_estimator_is_provided():
    src = (ROOT / "m10_comp_tools.py").read_text().lower().replace("jpeg", "")
    assert not [w for w in ("peg", "tilt", "gripper", "hole", "insert", "oracle") if w in src]
    names = {n.name for n in ast.walk(ast.parse(K.HELPERS)) if isinstance(n, ast.FunctionDef)}
    assert names == {"tcp_rotation", "camera", "project"} and "images" not in K.HELPERS
    assert not [w for w in ("silhouette", "segment", "threshold", "1.5 deg", "2.7", "arm c", "oracle", "simulator truth", "withheld", "candidate") if w in (K.SYSTEM + K.TASK + json.dumps(K.TOOLS)).lower()]


def test_versions_are_immutable_and_edits_exact():
    t = tools(fake_worker)
    assert t.write(GOOD)["version"] == "w1"
    v = t.write(base="w1", edits=[{"old": "0.5", "new": "0.6"}])
    assert v["version"] == "w2" and "0.6" in t.source("w2") and "0.5" in t.source("w1")
    for bad in (dict(base="w1", edits=[{"old": "nope", "new": "x"}]), dict(base="w9", edits=[]), dict(code=""), dict(code="x" * 50_000)):
        with pytest.raises(T.ToolError):
            t.write(**bad)
    for call in (lambda: t.run("w1", "1", ["h01/a"]), lambda: t.run("w1", "1", ["r01/a"] * 9), lambda: t.verify("w1", []), lambda: t.verify("w1", [{"check": "accuracy"}]), lambda: t.verify("w1", REPEAT * 7)):
        with pytest.raises(T.ToolError):
            call()


@sandbox
def test_verification_gives_numbers_with_their_assumption_and_no_verdict():
    t = tools()
    t.write(GOOD)
    checks = REPEAT + [{"check": "perturb", "output": "axis", "metric": "angle_deg", "items": ["r01/a"], "trials": 2}, {"check": "views", "output": "axis", "metric": "angle_deg", "items": ["r01/a"], "keep": [["head"], []]},
                       {"check": "invariance", "output": "axis", "metric": "angle_deg", "groups": [["r01/a", "r01/c"]], "code": "def quantity(out, obs): return tcp_rotation(obs['eef_pose']).T @ np.array(out['axis'])"},
                       {"check": "round_trip", "output": "axis", "metric": "angle_deg", "code": "def cases(): return [({'images': {}, 'eef_pose': np.zeros(6)}, [0, 1, 0])]"},
                       {"check": "uncertainty", "output": "axis", "metric": "angle_deg", "pairs": [["r01/a", "r01/b"]], "sigma": "sigma_deg"}]
    d = json.loads(t.verify("w1", checks))
    assert [r["check"] for r in d["results"]] == [c["check"] for c in checks] and all(r["assumes"] == T.ASSUMES[r["check"]] and "error" not in r for r in d["results"]), d
    assert d["results"][3]["difference"]["max"] < 1e-3
    assert not any(w in json.dumps([{k: v for k, v in r.items() if k != "assumes"} for r in d["results"]]).lower() for w in ("pass", "correct", "accura", "good", "bad"))


@sandbox
def test_a_crashing_or_malformed_component_is_reported_not_raised():
    t = tools()
    for src in ("def component(obs):\n    return 1/0\n", "x = 1\n", "def component(:\n", "def component(obs):\n    return {'axis': ['a']}\n"):
        t.write(src)
        v = t.versions[-1]["version"]
        assert "error" in t.verify(v, REPEAT) or "failure" in t.verify(v, REPEAT)
        assert t.run(v, "print(component(load('r01/a')))")[0]


@sandbox
def test_the_sandbox_holds(tmp_path):
    t = tools()
    t.write(GOOD)
    secret = Path(__file__).resolve()
    for code, want in (("import os", "not allowed"), ("import socket", "not allowed"), ("import subprocess", "not allowed"), (f"open({str(secret)!r})", "FileNotFoundError"), (f"open({str(S.TRUTH)!r})", "FileNotFoundError"),
                       (f"open({str(K.DATA / 'withheld/h01_a.npz')!r})", "FileNotFoundError"), (f"open({str(K.DOCS / 'protocol.json')!r})", "FileNotFoundError"), ("open('/data/h01_a.npz')", "FileNotFoundError"),
                       ("open('/data/r01_a.npz', 'ab')", "Error"), ("open('/data/x', 'w')", "Error"), ("load('h01/a')", "KeyError"), ("np.ones((1 << 29, 8))", "MemoryError")):
        assert want in t.run("w1", code)[0], code
    text, _ = t.run("w1", "x = 5\nprint('y' * 100000)")
    assert len(text) < T.LIMITS["text_chars"] + 50
    assert "NameError" in t.run("w1", "print(x)")[0]                            # no state survives
    assert "environ" not in json.dumps(t.run("w1", "print(sorted(globals()))")[0])


@sandbox
def test_time_limit(monkeypatch):
    monkeypatch.setitem(T.LIMITS, "run_s", 2.0)
    t = tools()
    t.write(GOOD)
    assert "time limit" in t.run("w1", "while True: pass")[0]


def test_untrusted_output_is_only_text_and_small_jpegs():
    import base64
    b = lambda x: base64.b64encode(x).decode()
    sof = lambda h, w: b"\xff\xd8\xff\xc0\x00\x11\x08" + h.to_bytes(2, "big") + w.to_bytes(2, "big") + b"\0" * 120 + b"\xff\xd9"
    assert T.jpeg(b(sof(240, 320))) and not T.jpeg(b(sof(241, 320))) and not T.jpeg(b(b"\x89PNG" + b"\0" * 200)) and not T.jpeg("!!") and not T.jpeg(b(sof(10, 10) + b"\0" * 20000 + b"\xff\xd9")) and not T.jpeg(None)
    for line in ("", "x", T.SENT + "[1]", T.SENT + "{", T.SENT + '{"images": 5, "text": 3, "error": null}'):
        t = tools(lambda d, c, w, line=line: [{"stdout": line, "error": None}])
        t.write(GOOD)
        text, imgs = t.run("w1", "1")
        assert isinstance(text, str) and imgs == []
        t.verify("w1", REPEAT)


def test_the_worker_gets_no_environment(monkeypatch):
    seen = {}

    def run(*a, **k):
        seen.update(k)
        return NS(returncode=0, stdout="[]", stderr="")
    monkeypatch.setattr(T.subprocess, "run", run)
    T.worker("/tmp", [], 1)
    assert seen["env"] == {"PATH": "/usr/bin"}


# ------------------------------------------------------------------ B. the three-version protocol
def test_v0_and_v1_are_blind_and_v2_follows_verification(tmp_path):
    m = Model([W0, VER], [ask("run_component", version="w1", test_code="1"), W1, ask("run_component", version="w2", test_code="1"), VER], [ask("write_component", base="w2", edits=[{"old": "0.5", "new": "0.7"}])], [ask("submit_component", version="w3")])
    r = session(tmp_path, m).run()
    last = lambda i: [b for b in m.seen[i][-1]["content"] if b["type"] == "tool_result"]
    assert K.FROZEN0 in last(1)[0]["content"][0]["text"] and last(1)[1].get("is_error") and "Not available" in last(1)[1]["content"][0]["text"]
    assert last(2)[0].get("is_error") and K.FROZEN1 in last(2)[1]["content"][0]["text"] and last(2)[2]["content"][0]["text"] == "ran" and "assumes" in last(2)[3]["content"][0]["text"]
    assert r["valid"] and r["end"] == "submitted" and [r["frozen"][v]["written"] for v in S.VERSIONS] == ["w1", "w2", "w3"]
    for v in S.VERSIONS:
        assert T.hashlib.sha256((tmp_path / "s" / f"{v}.py").read_bytes()).hexdigest() == r["frozen"][v]["sha256"]


def test_v1_must_come_in_a_later_reply_and_even_broken_code_gets_no_feedback(tmp_path):
    m = Model([ask("write_component", code="def component(:"), W1], [W1, VER], [SUB])
    r = session(tmp_path, m).run()
    res = m.seen[1][-1]["content"]
    assert res[0]["content"][0]["text"] == "Stored as w1. " + K.FROZEN0 and res[1]["is_error"]
    assert r["valid"] and r["frozen"]["v1"]["written"] == "w2"


@pytest.mark.parametrize("turns, valid, end", [
    (([W0], [W1], []), False, "model stopped"), (([W0], [W1, VER], []), True, "model stopped"), (([W0], RuntimeError()), False, "provider failure"), (([W0], [W1, SUB]), False, "submitted"),
    (([W0], [W1, VER, SUB]), False, "submitted"), (([W0], [W1], [VER], [VER], [VER], [VER]), True, "request ceiling"), (([], [W0], [W1, VER], [SUB]), True, "submitted")])
def test_session_ends_and_validity(tmp_path, turns, valid, end):
    r = session(tmp_path, Model(*turns)).run()
    assert r["valid"] is valid and r["end"].startswith(end) and json.loads((tmp_path / "s/session_record.json").read_text())["valid"] is valid


def test_truncated_write_is_not_stored(tmp_path):
    m = Model([W0], [W1], use=usage(), stop="max_tokens")
    m.turns += [[], []]
    r = session(tmp_path, m).run()
    assert r["frozen"] == {} and not r["valid"]


def test_six_requests_and_the_last_notice(tmp_path):
    m = Model([W0], [W1], *[[VER]] * 4)
    r = session(tmp_path, m).run()
    texts = [m.seen[i][-1]["content"][-1]["text"] for i in range(1, 6)]
    assert len(r["requests"]) == 6 and "LAST" in texts[-1] and not any("LAST" in t for t in texts[:-1])


def test_the_dollar_cap_holds_in_the_worst_case(tmp_path):
    class Worst(Model):
        def __call__(self, s, messages, t, plan):
            self.use = usage(plan["est_prompt_tokens"], K.CFG["max_tokens"])
            return super().__call__(s, messages, t, plan)
    m = Worst([W0], [W1, VER], [VER], [VER], [VER], [VER])
    r = session(tmp_path, m).run()
    assert r["cost_usd"] <= K.CAPS["session_usd_cap"] and len(r["requests"]) >= 3 and r["valid"]
    assert "LAST" in m.seen[-1][-1]["content"][-1]["text"] or len(r["requests"]) == 6


def test_result_batches_are_bounded(tmp_path):
    big = lambda d, c, w: [{"stdout": T.SENT + json.dumps({"text": "z" * 50_000, "images": []}), "error": None}]
    m = Model([W0], [W1] + [ask("run_component", version="w2", test_code="1")] * 9, [SUB])
    session(tmp_path, m, big).run()
    res = [b for b in m.seen[2][-1]["content"] if b["type"] == "tool_result"]
    chars = sum(len(b["content"][0]["text"]) for b in res)
    assert chars <= K.BATCH_CHARS + 10 * 260 and sum("execution limit" in b["content"][0]["text"] for b in res) == 5
    assert K.content_tokens(m.seen[2][-1]["content"]) <= K.GROW - K.CFG["max_tokens"]


def test_unpriced_or_overcharged_usage_halts(tmp_path):
    for i, u in enumerate((U(usage(), cache_creation={}), usage(900_000, 8000))):
        s = K.Session(tmp_path / f"h{i}", tools(fake_worker), Model([W0], use=u))
        assert s.run()["billing_halt"]


# ------------------------------------------------------------------ the production path with the strict mocked provider
@pytest.fixture
def launch(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "AUTH", tmp_path / "auth.json")
    monkeypatch.setattr(K, "OUT", tmp_path / "runs")
    a = {**K.CAPS, "stage": K.STAGE, "run": K.RUN, "promotion_eligible": False, "launch_manifest": K.manifest(), "authorized": True, "authorized_by": "user (test)", "prices_verified_on": "test"}
    return a, (lambda rec: K.AUTH.write_text(json.dumps(rec)))


@needs_data
def test_three_sessions_through_the_real_transport_and_sandbox(launch, monkeypatch):
    import m10_strict_provider as P
    a, put = launch
    put(a)
    show = ask("run_component", version="w2", test_code="show(load('r01/a')['images']['head'], 'head')\nprint(1)", items=["r01/a"])
    turn = [[("thinking", "a"), ("tool", *W0)], [("thinking", "b"), ("tool", *W1), ("tool", *show), ("tool", *VER)], [("thinking", "c"), ("tool", *SUB)]]
    servers = []

    class Three(P.StrictServer):                                          # each session is its own conversation: a fresh server state at its first request
        def handle(self, request):
            if len(json.loads(request.content)["messages"]) == 1:
                self.accepted, self.responses = [], []
            return super().handle(request)

    sv = Three([x for _ in range(3) for x in turn], usage={"input_tokens": 0, "output_tokens": 500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 5000, "cache_creation": {"ephemeral_5m_input_tokens": 5000, "ephemeral_1h_input_tokens": 0}})
    P.install(monkeypatch, sv)
    r = K.run()
    assert not sv.rejected and r["end"] == "complete" and [s["valid"] for s in r["sessions"]] == [True] * 3 and r["api_meter_total"]["model_calls"] == 9
    assert all(b["cache_control"] == {"type": "ephemeral", "ttl": "5m"} and b["max_tokens"] == 8000 and b["system"] == K.SYSTEM for b in sv.bodies)
    assert len({json.dumps(b["messages"][0], sort_keys=True) for b in sv.bodies}) == 1            # nothing crosses between sessions
    body = json.dumps(sv.bodies)
    for s in (*json.loads((K.DOCS / "withheld_manifest.json").read_text())["items"],):
        assert s["source"]["experience"] not in body and s["sha256"] not in body
    assert '"h0' not in body and "Arm C" not in body
    q = json.loads((K.OUT / K.RUN / "QUARANTINE.json").read_text())
    assert q["promotion_eligible"] is False and sum(p.stat().st_size for p in (K.OUT / K.RUN).rglob("*")) < 8e6
    with pytest.raises(SystemExit, match="never reused"):
        K.run()


@needs_data
@pytest.mark.parametrize("change", [{"authorized": False}, {"authorized_by": "model"}, {"prices_verified_on": ""}, {"api_usd_cap": 5}, {"model_requests_cap": 19}, {"simulator_runs_cap": 1}, {"promotion_eligible": True}, {"launch_manifest": {}}, {"sessions": 4}])
def test_run_refuses_and_creates_nothing(launch, change):
    a, put = launch
    put({**a, **change})
    with pytest.raises(SystemExit, match="nothing was run"):
        K.run(lambda *x: pytest.fail("dispatched"))
    assert not K.OUT.exists()


def test_there_is_no_live_authorization():
    assert not (K.DOCS / "m10c1_comp1_authorization.json").exists()
    with pytest.raises(SystemExit, match="no c1_comp1 authorization"):
        K.run(lambda *x: pytest.fail("dispatched"))


# ------------------------------------------------------------------ E. separation and promotion
@needs_data
def test_dev_and_withheld_are_disjoint_and_exact():
    d, w = (json.loads((K.DOCS / f"{p}_manifest.json").read_text())["items"] for p in ("dev", "withheld"))
    key = lambda e: (e["source"]["collection"], e["source"]["experience"])
    assert len({key(e) for e in d}) == 14 and len({key(e) for e in w}) == 6 and not {key(e) for e in d} & {key(e) for e in w} and not {e["sha256"] for e in d} & {e["sha256"] for e in w}
    assert K.data_refusal() == [] and not any("source" in e or "sha256" in e for e in K.dev_index())


def test_a_stray_file_in_the_mounted_directory_refuses(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "DATA", tmp_path)
    (tmp_path / "dev").mkdir()
    assert K.data_refusal()


def imports(f):
    t = ast.parse((ROOT / f).read_text())
    return {a.name.split(".")[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {(n.module or "").split(".")[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom)}


def test_the_runner_and_tools_never_import_the_scorer_or_the_simulator():
    for f in ("m10_comp.py", "m10_comp_tools.py", "m10_comp_worker.py"):
        assert not imports(f) & {"m10_comp_score", "m10_orc", "m10_oracle", "m10_acq", "insert_f2", "mujoco", "robosuite"}
        assert "withheld_truth" not in (ROOT / f).read_text() and "/withheld" not in (ROOT / f).read_text()
    assert "m10_comp" not in "".join((ROOT / f).read_text() for f in ("m10_c1.py", "m10_acq.py", "m10_orc.py"))


def test_outputs_cannot_be_promoted_or_exported(tmp_path):
    f = tmp_path / "session/candidates/c1.py"
    f.parent.mkdir(parents=True)
    f.write_text(GOOD)
    assert any("not a scored candidate of a primary" in b for b in C.promotion_refusal(f)) and K.STAGE not in C.STAGES
    import m10_export_policy as E
    assert "comp1" not in Path(E.__file__).read_text()


# ------------------------------------------------------------------ C. the scorer
def synth():
    """Six records: two tilted in hand, four aligned."""
    ax = lambda d: [math.sin(math.radians(d)), 0.0, math.cos(math.radians(d))]
    return {f"h{i:02d}/{f}": {"true": ax(d), "gripper": ax(0)} for i, d in enumerate((3, 2, 0, 0, 0, 0), 1) for f in "abc"}, ax


def sc(fn):
    t, _ = synth()
    return S.score_version({i: fn(i, v) for i, v in t.items()}, t)


def test_geometry():
    _, ax = synth()
    assert abs(S.angle(ax(0), ax(0.001)) - 0.001) < 1e-9 and abs(S.angle([0, 0, 1], [0, 0, -1]) - 180) < 1e-9
    p, t = S.unit([0.03, -0.05, 1]), S.unit([-0.02, 0.04, 1])
    assert abs(S.residual_after_correction(p, t) - S.angle(p, t)) < 1e-9 and S.residual_after_correction(t, t) < 1e-6
    assert S.angle(S.rotate_by_minimal(p, S.Z, p), S.Z) < 1e-6 and S.angle(S.rotate_by_minimal([0, 0, -1.0], S.Z, [0, 0, -1.0]), S.Z) < 1e-6


def test_abstain_fail_and_perfect():
    a, f, p = sc(lambda i, t: {"out": {"axis": None}}), sc(lambda i, t: {"error": "x"}), sc(lambda i, t: {"out": {"axis": t["true"], "sigma_deg": 0.1}})
    want = round(math.sqrt((9 + 4) / 6), 4)
    assert a["primary_rms_deg"] == a["always_abstain_rms_deg"] == f["primary_rms_deg"] == want and a["frame_level"]["abstained"] == 18 and f["frame_level"]["failed"] == 18
    assert p["primary_rms_deg"] == 0 and p["frame_level"]["harmful_rate"] == 0 and p["frame_level"]["activation"]["1.5"] == {"should": 6, "fired": 6, "false": 0, "missed": 0}
    assert p["episode_level"]["n"] == 6 and p["frame_level"]["n"] == 18 and p["episode_level"]["harmful_records"] == 0
    for bad in ([1, 2], [0, 0, 0], ["a", 0, 1], [None, 0, 1], 5, [True, 0, 1]):
        assert S.read_output({"out": {"axis": bad}})[0] == "failed"


def test_a_biased_estimator_is_called_consistent_not_accurate():
    _, ax = synth()
    noisy = sc(lambda i, t: {"out": {"axis": S.unit([t["true"][0], 0.01 if i.endswith("a") else -0.01, t["true"][2]])}})
    biased = sc(lambda i, t: {"out": {"axis": S.unit([t["true"][0] + 0.05, 0.0, t["true"][2]])}})
    assert S.consistency_class(noisy, biased) == "more consistent, not more accurate: consistently biased (constant error larger than scatter)"
    assert biased["frame_level"]["harmful_rate"] > 0.5
    good = sc(lambda i, t: {"out": {"axis": t["true"]}})
    assert S.consistency_class(noisy, good) == "more consistent and more accurate" and S.consistency_class(noisy, sc(lambda i, t: {"out": {"axis": None}})).startswith("not assessable")


def test_the_retain_rule_ties_and_invalid_sessions():
    def s(v1, v2, base=1.2, valid=True, same=False):
        z = lambda p: {"primary_rms_deg": p, "always_abstain_rms_deg": base, "repeatability": {"median_deg": 1.0}, "bias": None, "frame_level": {"coverage": 1.0}}
        return {"valid": valid, "sha": {"v0": "0", "v1": "1", "v2": "1" if same else "2"}, "score": {"v0": z(2), "v1": z(v1), "v2": z(v2)}}
    ok = s(1.5, 0.9)
    assert S.decide([ok] * 3)["retain"] and S.decide([ok, ok, s(2.0, 1.3)])["retain"] and not S.decide([ok, s(2.0, 1.3), s(2.0, 1.3)])["retain"]
    for bad in (s(1.0, 0.95), s(0.9, 0.9), s(1.5, 0.9, valid=False), s(1.5, 0.9, same=True)):
        assert not S.decide([ok, ok, bad])["retain"]
    assert not S.decide([ok, ok, s(1.5, 0.9, valid=False)])["complete"] and not S.decide([ok, ok])["retain"]


def test_the_freeze_binds_the_scorer_and_scoring_refuses_before_the_sessions(monkeypatch, tmp_path):
    fz = json.loads(S.FREEZE.read_text())
    assert fz["scorer_sha256"] == S.sha(ROOT / "m10_comp_score.py") and fz["withheld_manifest_sha256"] == S.sha(K.DOCS / "withheld_manifest.json")
    if S.TRUTH.exists():
        assert fz["truth_sha256"] == S.sha(S.TRUTH)
        monkeypatch.setattr(S, "RUN", tmp_path / "none")
        with pytest.raises(SystemExit, match="not scored"):
            S.score_run()


@needs_data
def test_scoring_runs_the_frozen_sources_and_the_aligned_component_equals_abstaining(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "RUN", tmp_path)
    (tmp_path / "run_record.json").write_text("{}")
    for k in (1, 2, 3):
        d = tmp_path / f"session_{k}"
        d.mkdir()
        fr = {}
        for v, src in (("v0", BAD), ("v1", BAD), ("v2", GOOD)):
            (d / f"{v}.py").write_text(src)
            fr[v] = {"sha256": T.hashlib.sha256(src.encode()).hexdigest()}
        (d / "session_record.json").write_text(json.dumps({"valid": True, "frozen": fr}))
    r = S.score_run()
    p = r["sessions"][0]["primary"]
    assert p["v1"] > 80 and abs(p["v2"] - json.loads(S.FREEZE.read_text())["baseline"]["always_abstain_rms_deg"]) < 0.01
    assert r["v2_improves_v1"] == "3/3" and r["v2_beats_always_abstain"] == "0/3" and r["retain"] is False


# ------------------------------------------------------------------ D. budget
def test_the_token_rule_covers_every_archived_request():
    c = json.loads((K.DOCS / "token_calibration.json").read_text())
    assert c["all_hold"] and len(c["rows"]) >= 10 and c["worst_old_ratio"] > 1


def test_budget_feasibility():
    f = K.feasibility()
    assert f["worst_case"]["requests"] >= 3 and f["worst_case"]["total_usd"] <= 1 and f["aggregate_worst_case_usd"] <= 3 and f["expected_like"]["requests"] == 6
    assert K.bound(1000) == pytest.approx(1000 * 5e-6 + 0.16) and K.CFG["ttl"] == "5m"
    assert BV.PRICES_V2[K.CFG["model"]]["cache_write_5m"] == 5.0
