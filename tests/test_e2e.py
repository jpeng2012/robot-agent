"""SCALE001-M10 end-to-end stacking experiment, Stage 0. CPU: scripted model, stand-in tool host, no simulator, no request."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

import ag001_coder as C1
import m10_e2e as E
import m7_library_execution as LX
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1

ROOT = Path(__file__).resolve().parent.parent
PY = M3.POLICY_PY
needs_data = pytest.mark.skipif(not (E.DATA / "trusted").exists() or not Path(PY).exists(), reason="built data or policy environment not present")
V3 = "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"
GRANT = {"authorized": True, "authorized_by": "user (test)", "scope": "sandboxed_simulation", "experiment": "t", "programs": {E.PROGRAM: V3}}
USE = f'S = library("{E.PROGRAM}").RecoveryCapability\n\n\nclass RecoveryCapability(S):\n    pass\n'
OWN = A1.CAP


def composed(code, grant=GRANT, experiment="t", **kw):
    return LX.compose(code, grant, experiment, M3.static_check, **kw)


# ------------------------------------------------------------------ running stored programs
def test_a_candidate_that_asks_for_nothing_is_untouched_and_needs_no_grant():
    assert composed(OWN, None) == (OWN, None)


@pytest.mark.parametrize("grant", [None, {}, {**GRANT, "authorized": "yes"}, {**GRANT, "authorized_by": "the agent"}, {**GRANT, "scope": "physical_robot"}, {**GRANT, "experiment": "another"}, {**GRANT, "programs": {}},
                                   {**GRANT, "programs": {E.PROGRAM: "0" * 64}}, {**GRANT, "programs": {"cap_58481ab9a5f1": V3}}])
def test_without_the_right_grant_stored_code_does_not_run(grant):
    with pytest.raises(LX.Refused):
        composed(USE, grant)


@pytest.mark.parametrize("code", ["x = 'cap'\nlibrary(x)", "f = library", "def library(x): pass", "library = 3", "def f(library): pass", "import numpy as library", "library('a', 'b')", "class library: pass", "g(library)"])
def test_the_program_asked_for_must_be_written_out(code):
    with pytest.raises(LX.Refused):
        LX.asked_for(code)


def test_the_stored_source_goes_in_byte_for_byte_and_is_recorded_as_experimental():
    text, rec = composed(USE)
    loc = ROOT / rec["programs"][0]["source"]
    inner = next(n.args[0].args[0].value for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "exec")
    src = next(n.value for n in ast.walk(ast.parse(inner)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 5000)
    assert src == loc.read_text() and LX.sha(src) == V3 == rec["programs"][0]["sha256"]
    assert "not validated" in rec["programs"][0]["status"] and rec["scope"] == "sandboxed_simulation" and rec["composed_sha256"] == LX.sha(text)


class Lib:
    """A library holding one toy stored program."""
    def __init__(self, path, text):
        f = ROOT / path
        self.records = {"cap_toy": {"fields": {"source_location": {"kind": "extracted", "value": str(f)}, "implementation_sha256": {"kind": "extracted", "value": LX.sha(text)}, "lifecycle_status": {"kind": "extracted", "value": {}}}}}
        f.write_text(text)

    def _log(self, *a, **k):
        pass


def test_a_stored_program_is_checked_like_a_candidate_and_cannot_ask_for_another(tmp_path):
    for text in ("import os\n" + OWN, OWN + f'\nlibrary("{E.PROGRAM}")\n'):
        lib = Lib(tmp_path / "toy.py", text)
        with pytest.raises(LX.Refused):
            composed('library("cap_toy")\n' + OWN, {**GRANT, "programs": {"cap_toy": LX.sha(text)}}, library=lib)


TOY = """import numpy as np


def plan(x, inside=False):
    return x if inside else plan(x, True)


class RecoveryCapability:
    def reset(self, instruction, history):
        self.n = 0

    def helper(self):
        return 1

    def step(self, observation, remaining_budget):
        self.n += self.helper()
        a = np.repeat(observation['joint_cmd'][None], 3, 0)
        a[:, 1] += {jump}
        return {'actions': a, 'status': 'continue', 'evidence': 'toy'}
"""
CALLER = 'L = library("cap_toy")\n\n\nclass RecoveryCapability:\n    def reset(self, i, h):\n        self.p = L.RecoveryCapability()\n        self.p.reset(i, h)\n        self.n = 0\n\n    def step(self, o, b):\n        self.n += 1\n        L.plan(1)\n        if self.n > 2:\n            return {"actions": None, "status": "completed", "evidence": "mine"}\n        d = self.p.step(o, b)\n        return d\n'
SANDBOX = """
import json, sys
sys.path.insert(0, {root!r})
import numpy as np, scale001_m3_runtime as RT
cmd = np.r_[np.zeros(6), 1.0, np.zeros(6), 1.0]
rt = {{"qpos_measured": [0.0] * 12, "gripper_cmd": [1.0, 1.0], "gripper_measured": [1.0, 1.0], "finger_m": [0.04, 0.04], "tcp_pose": {{"left": [0, 0, 1, 1, 0, 0, 0], "right": [0, 0, 1, 1, 0, 0, 0]}},
      "cameras": {{c: {{"intrinsic_cv": np.eye(3).tolist(), "extrinsic_cv": np.eye(4)[:3].tolist(), "cam2world_gl": np.eye(4).tolist()}} for c in RT.CAMS}}}}
hdr = {{"robot_base_pose": {{"left": [0, -0.65, 0, 0.707, 0, 0, 0.707]}}}}
obs = RT.observation_record(100, {{c: np.zeros((240, 320, 3), np.uint8) for c in RT.CAMS}}, cmd, rt, "x", None)
hist = RT.history_record(hdr, {{"step": [1], "action": [cmd], "joint_cmd": [cmd]}}, [], [], {{"trigger_step": 100}}, "x")
out = {{}}
for name in sys.argv[2:]:
    r = RT.CapabilityRunner(f"{{sys.argv[1]}}/{{name}}/c.py", f"{{sys.argv[1]}}/{{name}}_run", [0, -0.65, 0, 0.707, 0, 0, 0.707])
    r.start("x", hist)
    while r.inv is not None:
        r.query(obs, cmd, 300)
    out[name] = {{"end": r.log[-1]["end"], "evidence": [d["evidence"] for d in r.log[-1]["decisions"]]}}
    r.close()
print(json.dumps(out))
"""


@pytest.mark.skipif(not Path(PY).exists(), reason="policy environment not present")
def test_stored_code_runs_in_the_same_sandbox_under_the_same_action_check_and_is_counted(tmp_path):
    def put(name, jump, disabled=False):
        src = TOY.replace("{jump}", str(jump))
        text, _ = composed(CALLER, {**GRANT, "programs": {"cap_toy": LX.sha(src)}}, library=Lib(tmp_path / f"{name}.py", src), disabled=disabled)
        (tmp_path / name).mkdir()
        (tmp_path / name / "c.py").write_text(text)
    put("good", 0.0), put("jumps", 0.9), put("off", 0.0, True)
    (tmp_path / "escapes").mkdir()
    esc = TOY.replace("{jump}", "0.0").replace("self.n = 0", "__import__('os').listdir('/')")           # passes the static check; the sandbox's own import gate must stop it
    text, _ = composed(CALLER, {**GRANT, "programs": {"cap_toy": LX.sha(esc)}}, library=Lib(tmp_path / "e.py", esc))
    (tmp_path / "escapes/c.py").write_text(text)
    p = subprocess.run([str(PY), "-B", "-c", SANDBOX.format(root=str(ROOT)), str(tmp_path), "good", "jumps", "off", "escapes"], capture_output=True, text=True, timeout=240)
    assert p.returncode == 0, p.stderr[-800:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["good"]["end"]["why"] == "completed" and r["good"]["evidence"] == ["[lib plan1 reset1 step1 | acts 1] toy", "[lib plan2 reset1 step2 | acts 2] toy", "[lib plan3 reset1 step2 | acts 2] mine"]     # inner calls are not counted
    assert r["jumps"]["end"]["why"] == "rejected_action"                 # the validator rejects what stored code proposes
    assert r["escapes"]["end"]["why"] == "reset_error" and "not allowed in a capability" in r["escapes"]["end"]["detail"]
    assert r["off"]["end"]["why"] in ("step_error", "abstain")           # disabled: its functions fail, its step abstains


# ------------------------------------------------------------------ the session
def say(*tools, usage=(2000, 500)):
    from types import SimpleNamespace as NS
    r = C1.fake_response(*[("tool", n, a) for n, a in tools])
    r.usage = NS(input_tokens=usage[0], output_tokens=usage[1], cache_read_input_tokens=usage[2] if len(usage) > 2 else 0, cache_creation_input_tokens=0)
    if len(usage) > 3:
        r.usage.cache_creation_input_tokens, r.usage.cache_creation = usage[3], {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": usage[3]}
    return r


def save(k=1):
    return ("save_program", {"code": OWN + f"\n# {k}\n", "note": "n"})


SUBMIT = ("submit", {"summary": "s"})


def session(d, replies, **cfg):
    seen, it = [], iter(replies)

    def model(system, messages, tools, plan):
        seen.append({"tools": [t["name"] for t in tools], "messages": json.dumps(messages, default=str)})
        r = next(it)
        return r(plan) if callable(r) else r
    s = E.StackSession(d, model, LX.Host(A1.FakeHost(), None, E.EXPERIMENT, M3.static_check, d / "composed"), ["case_08", "case_06"], ["case_08", "case_06"], **cfg)
    return s, s.autonomous(), seen


def test_a_session_ends_only_after_a_score_has_reached_the_model(tmp_path):
    s, r, seen = session(tmp_path / "a", [say(SUBMIT), say(save(1), SUBMIT), say(SUBMIT)])
    assert r["end"] == "submitted" and r["valid"] and [x["why"][:30] for x in r["refused"]] == ["Refused: no score has reached ", "Refused: no score has reached "]
    assert "finish" not in seen[0]["tools"] and "submit" in seen[0]["tools"]
    assert "selection_D" in seen[2]["messages"] and r["selection"]["version"] == 1


def test_a_version_can_be_followed_by_another_only_after_its_score(tmp_path):
    s, r, _ = session(tmp_path / "a", [say(save(1), save(2)), say(save(2), SUBMIT), say(SUBMIT)])
    assert r["versions"] == 2 and r["scores"] == 2 and len(r["refused"]) == 2 and r["valid"]
    assert all(f["processed"] for f in r["feedback"])


def test_a_session_without_a_score_or_without_room_to_revise_is_not_valid(tmp_path):
    assert not session(tmp_path / "a", [say(("run_python", {"code": "1"})), C1.fake_response(("text", "done"))])[1]["valid"]
    assert session(tmp_path / "b", [say(save(1)), say(SUBMIT)], max_saves=1, max_score_calls=1)[1]["invalid_because"] == ["no chance to revise after a score"]


def test_limits_shown_to_the_agent_are_the_real_ones(tmp_path):
    t = E.prompt()
    assert "At most 8 saves, 40 turns" in t and "(5 scores;" in t and "$4.00" in t and "At most 8\nanalysis calls" in t


def test_full_length_replies_still_leave_two_scored_versions(tmp_path):
    """Every reply uses the whole output limit, nothing is read from the cache: how far the real loop gets under the cap."""
    def long(*tools):
        return lambda plan: say(*tools, usage=(0, E.CFG["max_tokens"], 0, plan["est_prompt_tokens"]))
    look = ("run_python", {"code": "x" * 3000})
    s, r, _ = session(tmp_path / "a", [long(look), long(look), long(save(1)), long(save(2)), long(SUBMIT)])
    assert r["scores"] == 2 and r["valid"] and s.cost <= E.CFG["max_cost_usd"]
    assert E.feasibility()["fits"]


def test_analysis_stops_while_there_is_still_money_for_two_scored_versions(tmp_path):
    def cost(out, *tools):
        return lambda plan: say(*tools, usage=(0, out, 0, 0))
    look = ("run_python", {"code": "1"})
    s, r, seen = session(tmp_path / "a", [cost(50000, look), cost(60000, look), cost(16000, save(1)), cost(16000, save(2)), say(look), say(SUBMIT)])
    assert [(x["turn"], x["tool"]) for x in r["refused"]] == [(2, "run_python")] and r["scores"] == 2 and r["valid"]     # allowed again after two scores


@needs_data
def test_the_tool_host_uses_the_loaded_drivers_libraries_and_stops_at_the_gpu_cap(tmp_path):
    r = policy("""
import json, os, sys, time, types
os.environ.update(M10_E2E_GPU_LEDGER="/nonexistent/ledger", M4_ACQ_GPU_CAP_H=str(301 / 3600))
import m10_e2e_toolhost as T
T._init = lambda self: setattr(self, "name", "x")
done = []
T.subprocess.run = lambda a, **k: done.append(a)
T._close = lambda self: 1.0
p = types.SimpleNamespace(); T.started(p); time.sleep(1.5); n = len(done)
q = types.SimpleNamespace(); T.started(q); T.closed(q); time.sleep(1.5)
print(json.dumps([[x for x in T.DRV.GPU_DOCKER if "nvlibs" in x], n, len(done), done[0]]))
""")
    assert len(r[0]) == 2 and "nvlibs-595.112.07:/nvlibs:ro" in r[0][0] and r[1:] == [1, 1, ["docker", "rm", "-f", "x"]]


def test_the_instructions_are_the_frozen_ones_and_name_no_cause(tmp_path):
    t = E.prompt()
    assert t + "\n" == (E.DOCS / "agent_instructions.txt").read_text()
    low = t.lower()
    for w in ("slides", "tips off", "knocked", "covered", "too close", "put it back", "frequent failure", "cannot see green", "no feasible plan", "held out", "held-out", "oracle", "disrupted", "seed", "10820", "10353"):
        assert w not in low, w


def test_the_host_stops_a_candidate_that_may_not_use_the_library(tmp_path):
    h = LX.Host(A1.FakeHost(), None, "t", M3.static_check, tmp_path)
    f = tmp_path / "v1.py"
    f.write_text(USE)
    assert h("check", program=str(f), case="x", work="w")["result"]["stage"] == "library" and h("score", program=str(f), label="l")["result"] is None and not h.inner.calls
    h.grant, h.experiment = GRANT, "t"
    h("score", program=str(f), label="l")
    sent = Path(h.inner.calls[0]["program"])
    assert sent != f and LX.sha(sent.read_bytes()) == json.loads((tmp_path / "score001.uses.json").read_text())["composed_sha256"]


def test_every_situation_fits_in_the_score_the_agent_reads():
    import acquisition_autoscore as AS
    worst = {"outcome": "rejected_action", "end": "x" * 40, "steps_used": 300, "blocks_lifted": 3, "evidence": "y" * 120}
    r = E.short({"result": {"criteria": {k: {"value": 0.123, "n": 22} for k in ("restored_disrupted", "intact_kept", "item_success", "rejections", "mean_steps")}, "selection_D": 0.1234, "eligible": True,
                            "outcomes": {"counts": {"rejected_action": 22}, "items": {f"case_{i:02d}": dict(worst) for i in range(1, 23)}}}})
    text = AS.compact(r["result"])
    assert json.loads(text)["outcomes"]["items"]["case_22"].startswith("rejected_action; ended") and len(text) < AS.FEEDBACK_CHARS
    assert E.short({"result": None, "detail": "x"}) == {"result": None, "detail": "x"}


# ------------------------------------------------------------------ data, gates
def policy(code):
    p = subprocess.run([str(PY), "-B", "-c", code], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@needs_data
def test_the_split_is_frozen_by_scene_and_nothing_leaks():
    part = json.loads((E.DOCS / "partition.json").read_text())
    assert part == json.loads((E.DATA / "trusted/partition.json").read_text())
    a, b = (set(part["sides"][s]["scenes"]) for s in ("agent", "held_out"))
    assert not a & b and all(10350 <= s <= 10379 or 10800 <= s <= 10859 for s in a | b)
    assert part["stack_down_before"] == 47 and part["of_those_restored"] == 21                             # the archive's published counts
    assert policy("import json, m10_e2e_data as D; print(json.dumps(D.refusals(%r)))" % str(E.DATA)) == []


@needs_data
def test_the_leak_check_finds_planted_leaks():
    out = policy("""
import json, shutil, tempfile, numpy as np, m10_e2e_data as D
from pathlib import Path
out = []
with tempfile.TemporaryDirectory() as t:
    t = Path(t) / "d"
    shutil.copytree(%r, t)
    its = json.loads((t / "trusted/items_agent.json").read_text())["items"]
    c, part = its[0]["opaque"], t / "trusted/partition.json"
    def put(f, data):
        f.write_text(data) if isinstance(data, str) else np.savez(f, **data)
        p = json.loads(part.read_text()); p["agent_files"] = D.file_hashes(t / "agent"); part.write_text(json.dumps(p))
        r = D.refusals(t); f.unlink(); p["agent_files"] = D.file_hashes(t / "agent"); part.write_text(json.dumps(p)); out.append(bool(r)); assert not D.refusals(t)
    b = its[0]["blocks"]["block2"]
    put(t / "agent" / c / "a.json", json.dumps({"n": its[3]["seed"]}))
    put(t / "agent" / c / "a.json", json.dumps({"text": "the stack was b2_on_b1"}))
    put(t / "agent" / c / "a.npz", {"p": np.array([[0.0, 0.0, 0.0], b[:3]])})
    put(t / "agent" / c / "a.npz", {"p": np.array([its[0]["seed"]])})
    put(t / "agent" / "note.json", json.dumps({"x": "held_out"}))
    (t / "agent" / c / "extra.txt").write_text("x"); out.append(bool(D.refusals(t)))
print(json.dumps(out))
""" % str(E.DATA))
    assert out == [True] * 6


@needs_data
def test_stage_1_keeps_what_was_rebuilt_and_stops_when_too_little_is_left():
    r = policy("""
import json, shutil, tempfile, numpy as np, m10_e2e_stage1 as S
from pathlib import Path
out = []
for ok_every in (True, False):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); S.DATA, S.WORK = t / "d", t / "d/stage1"
        shutil.copytree(%r, S.DATA, ignore=shutil.ignore_patterns("stage1", "runs")); S.WORK.mkdir()
        rows = {lab: [] for lab in S.LABELS[:2]}
        for side, its in S.items().items():
            for k, i in enumerate(its):
                for lab in rows:
                    intact = i["kind"] == "intact"
                    rows[lab].append({"id": i["id"], "construct_valid": ok_every or intact, "start_b2_on_b1": intact if not (side == "agent" and k == 0) else not intact,
                                      "outcome": "intact_kept" if intact else "restored" if i["archive"]["after"] else "not_restored", "end": "x", "steps_used": 0, "moved_m": {}})
                d = t / "sc" / S.LABELS[0] / "cap" / i["id"].replace("/", "_") / "obs"; d.mkdir(parents=True)
                np.savez(d / "obs.npz", step=1); np.savez(d / "history.npz", step=1)
        for lab, v in rows.items():
            (t / "sc" / lab).mkdir(exist_ok=True); (t / "sc" / lab / "score.json").write_text(json.dumps({"per_item": v}))
        r = S.finish(t / "sc"); out.append([r["go_on"], r["dropped"]["agent"][:1], r["leaks"][:2], (S.DATA / "agent/case_02/trigger_obs.npz").exists()])
print(json.dumps(out))
""" % str(E.DATA))
    assert r[0] == [True, ["case_01"], [], True] and r[1][0] is False


def test_nothing_runs_without_the_users_records():
    assert not E.AUTH.exists() and not list(E.DOCS.glob("*_authorization.json"))
    with pytest.raises(SystemExit, match="nothing was run"):
        E.launch()
    if Path(PY).exists():
        assert "no Stage 1 authorization" in policy("import json, m10_e2e_stage1 as S; print(json.dumps(S.refusal()))")


@needs_data
def test_the_stage_1_request_is_for_these_files():
    assert policy("import json, m10_e2e_stage1 as S; print(json.dumps(S.manifest()))") == json.loads((E.DOCS / "stage1_manifest.json").read_text())


def test_frozen_files_are_as_committed():
    files = ["m7_library_access.py", "m8_harness.py", "acquisition_harness_v2.py", "scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_toolhost.py",
             "scale001_m3_runtime.py", "scale001_m4_simguard.py", "m10_compose3.py", "m10_experience.py", "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"]
    assert subprocess.run(["git", "diff", "--quiet", "51db441", "--", *files], cwd=ROOT).returncode == 0
