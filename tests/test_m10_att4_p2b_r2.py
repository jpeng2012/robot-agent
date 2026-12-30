"""ATT4-P2B attempt 2: rule B, the layer over the frozen bench, and the look at every start. CPU only; the production path runs on the kinematic stand-in with the development scenes."""
import contextlib
import copy
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ATT4 = ROOT / "docs/scale001/m10/ddce/att4"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), *(str(ATT4 / x) for x in ("p2b_r2", "p2b", "p2", "p1", "hand_model", "start_check"))]
import p2b_bench as B  # noqa: E402
import p2b_r2 as R  # noqa: E402
import p2b_scenes as S  # noqa: E402
import p2b_standin as Z  # noqa: E402
import p2b_verify as V  # noqa: E402
import start_preflight as SP  # noqa: E402
import start_rule as SR  # noqa: E402
import test_m10_att4_p2b as T  # noqa: E402

DEV, READ = T.DEV, Path.read_text
REAL = json.loads((ATT4 / "p2b_r2/p2b_starts.json").read_text())
PANEL = json.loads((ATT4 / "p2b/p2b_selected.json").read_text())["scenes"]
LOOK = R.look_at_starts                                                   # the real one, which starts a process
MOVED = DEV["scenes"][3]["scene"]["seed"]                                 # of the development scenes one gets another start, as 760003 does


# ================================================================== rule B
def test_only_760003_changes_and_by_40_mm():
    starts = REAL["starts"]
    assert set(starts) == {str(x["scene"]["seed"]) for x in PANEL} and len(starts) == 16
    assert {s: r["shift_mm"] for s, r in starts.items() if r["start"] != r["registered"]} == {"760003": 40.0} and [s for s, r in starts.items() if not r["accepted"]] == ["760003"]
    r = starts["760003"]
    assert [t["shift_mm"] for t in r["tried"]] == [5.0 * k for k in range(9)] and [t["qualifies"] for t in r["tried"]] == [False] * 8 + [True]
    assert r["tried"][-1]["kitchen_m"] >= 0.020 > r["tried"][-2]["kitchen_m"] and r["limit_mm"] == 215.3 and REAL["search_until_x_m"] == -0.12
    old = json.loads((ATT4 / "start_check/start_alternatives.json").read_text())["rule_B"]["760003"]
    assert np.allclose(r["start"], old["new_start_pos"], atol=1e-12)
    assert starts["750000"]["accepted"] and starts["750000"]["start"] == starts["750000"]["registered"]      # 17 mm, accepted, and left alone
    assert (ATT4 / "p2b_r2/p2b_selected.json").read_bytes() == (ATT4 / "p2b/p2b_selected.json").read_bytes()


def test_the_amended_panel_differs_in_one_number():
    new = R.selected()
    diff = [(a["scene"]["seed"], k) for a, b in zip(PANEL, new) for k in {**a, **b} if a.get(k) != b.get(k)]
    assert diff == [(760003, "scene")]
    a, b = (next(x["scene"] for x in p if x["scene"]["seed"] == 760003) for p in (PANEL, new))
    assert {k for k in {**a, **b} if a.get(k) != b.get(k)} == {"start"} and {k for k in a["start"] if a["start"][k] != b["start"][k]} == {"pos"} and a["start"]["pos"][1:] == b["start"]["pos"][1:] and round(a["start"]["pos"][0] - b["start"]["pos"][0], 9) == 0.04
    p, P = S.start_pose(a), S.start_pose(b)
    assert np.array_equal(p[1], P[1])                                       # the hand's direction


def test_the_rule_keeps_what_is_accepted_takes_the_first_that_qualifies_and_fails_closed():
    asked = []

    def free(at):
        def f(p):
            asked.append(p)
            return p[0] <= at + 1e-9, {}
        return f
    kept = SR.choose([0.05, 1.0, 2.0], -0.12, lambda p: True, free(-9))
    assert kept["start"] == [0.05, 1.0, 2.0] and kept["shift_mm"] == 0 and asked == []                           # an accepted start is not even compared with 20 mm
    r = SR.choose([0.05, 1.0, 2.0], -0.12, lambda p: False, free(0.03))
    assert r["shift_mm"] == 20.0 and np.isclose(r["start"][0], 0.03) and r["start"][1:] == [1.0, 2.0] and len(asked) == 5
    for low, at in ((-0.12, -0.13), (0.05, 0.0), (0.046, 0.0)):              # nothing within the range; no room at all; less than one step
        with pytest.raises(SR.NoStart):
            SR.choose([0.05, 1.0, 2.0], low, lambda p: False, free(at))
    with pytest.raises(SR.NoStart):                                          # refused where it is, though it would "qualify": never its own replacement
        SR.choose([0.05, 1.0, 2.0], 0.05, lambda p: False, free(9))
    assert SR.places([0.05, 1, 2], -0.12)[-1][0] >= -0.12 - 1e-9 and len(SR.places([0.05, 1, 2], -0.12)) == 35


@pytest.mark.parametrize("change", [lambda s: s.pop("760003"), lambda s: s.update({"1": s["760003"]}), lambda s: s["760003"].update(start=s["760003"]["registered"]), lambda s: s["760003"]["start"].__setitem__(1, 0.0), lambda s: s["760000"]["start"].__setitem__(0, 0.0),
                                    lambda s: s["760003"]["registered"].__setitem__(0, 0.0), lambda s: s["760003"].update(shift_mm=35.0), lambda s: s["760003"].update(limit_mm=30.0), lambda s: s["760003"]["start"].__setitem__(0, 0.2)])
def test_a_start_that_does_not_follow_from_the_registered_one_stops_everything(change, monkeypatch, tmp_path):
    d = copy.deepcopy(REAL)
    change(d["starts"])
    monkeypatch.setattr(R, "STARTS", tmp_path / "s.json")
    R.STARTS.write_text(json.dumps(d))
    with pytest.raises((ValueError, KeyError)):
        R.selected()


def test_the_panel_itself_must_be_the_registered_one(monkeypatch, tmp_path):
    shutil.copy(ATT4 / "p2b_r2/p2b_starts.json", tmp_path)
    (tmp_path / "p2b_selected.json").write_text(json.dumps({"scenes": PANEL[:-1]}))
    monkeypatch.setattr(R, "HERE", tmp_path)
    with pytest.raises(ValueError, match="panel"):
        R.selected()


# ================================================================== the layer
@pytest.mark.parametrize("go", [False, True], ids=["before the authorization", "in the launch itself"])
def test_attempt_1_is_untouched_and_the_layer_leaves_nothing_behind(go, monkeypatch, tmp_path):
    """The preflight runs this too, and then an authorization exists: nothing here may depend on the real one."""
    import subprocess
    monkeypatch.setattr(R, "GO", tmp_path / "go.json")
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    if go:
        with R.amended():
            R.GO.write_text(json.dumps(B.go_template()))
    held = R.GO.read_bytes() if go else None
    assert subprocess.run(["sha256sum", "--quiet", "-c", str(ATT4 / "p2b/att4_p2b_frozen.sha256")], cwd=ROOT).returncode == 0
    names = {m: dict(vars(m)) for m in (B, V)}
    with contextlib.suppress(RuntimeError), R.amended():
        assert B.OUT == R.OUT != names[B]["OUT"] and B.GO == R.GO and B.EXPERIMENT != names[B]["EXPERIMENT"] and V.HERE == ATT4 / "p2b_r2" and len(B.expected()) == 118 and len(B.jobs()) == 9
        assert B.CAP_H_MAX + R.START_H == 0.75 and B.go_check()["ok"] is go
        raise RuntimeError
    for m, x in names.items():
        assert {k for k in x if vars(m)[k] is not x[k]} == set()
    assert (R.GO.read_bytes() if R.GO.exists() else None) == held and not R.OUT.exists()


def test_the_consumed_authorization_is_not_accepted_and_every_file_is_bound(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    monkeypatch.setattr(R, "GO", tmp_path / "go.json")
    with R.amended():
        R.GO.write_text(READ(ATT4 / "p2b/GO_att4_p2b.json"))
        assert not B.go_check()["ok"]
        g = B.go_template()
        R.GO.write_text(json.dumps(g))
        assert B.go_check()["ok"] and g["hard_cap_gpu_worker_hours"] == 0.70 and g["start_check_gpu_worker_hours"] == 0.05
        assert {*R.OWN, *R.KEPT, *R.TESTS, *B.CODE} <= set(g["sha256"])
        for k, v in (("hard_cap_gpu_worker_hours", 0.75), ("start_check_gpu_worker_hours", 0.1), ("experiment", "ATT4-P2B"), ("workers", 2), ("api_usd", 1)):
            R.GO.write_text(json.dumps({**g, k: v}))
            assert not B.go_check()["ok"], k


def test_the_starts_looked_at_are_all_the_run_uses():
    with R.amended():
        w = R.wanted()
        assert len(w) == 24 and {n for n, _, _ in w} == {f"{e['seed']}|{e['world']}" for e in B.expected()}
        x = next(s[0] for n, s, _ in w if n == "760003|alone")
        assert x["start"]["pos"] == REAL["starts"]["760003"]["start"]
        used = [e for e in B.expected() if e["seed"] == 760003]                # one start for all six conditions
        assert len(used) == 6 and all(next(q["scene"] for q in B.jobs()[0]["scenes"] if q["scene"]["seed"] == 760003)["start"] == x["start"] for _ in used)


# ------------------------------------------------------------------ on the stand-in
@pytest.fixture
def base(monkeypatch, tmp_path):
    """Everything but the layer: as a process finds it when it starts."""
    here = tmp_path / "here"
    here.mkdir()
    (here / "p2b_selected.json").write_text(json.dumps(DEV))
    starts = {str(x["scene"]["seed"]): {"registered": x["scene"]["start"]["pos"], "accepted": True, "limit_mm": 100.0, "start": x["scene"]["start"]["pos"], "shift_mm": 0.0} for x in DEV["scenes"]}
    p = starts[str(MOVED)]["registered"]
    starts[str(MOVED)].update(accepted=False, start=[p[0] - 0.01, *p[1:]], shift_mm=10.0)
    (here / "p2b_starts.json").write_text(json.dumps({"starts": starts}))
    for k, v in (("HERE", here), ("FIRST", here), ("STARTS", here / "p2b_starts.json"), ("OUT", tmp_path / "out"), ("GO", tmp_path / "GO.json"), ("AMENDMENT", ATT4 / "p2b/ATT4_P2B_PROTOCOL.md")):
        monkeypatch.setattr(R, k, v)
    monkeypatch.setattr(B, "impl_hashes", lambda: {})
    monkeypatch.setattr(R, "hashes", lambda frozen: lambda: {"code": "as authorized"})
    monkeypatch.setattr(B, "preflight", lambda: {"ok": True})
    monkeypatch.setattr(B.BN, "sampling", lambda job: contextlib.nullcontext())
    monkeypatch.setattr(S, "EVAL", S.DEV)
    monkeypatch.setattr(B.subprocess, "Popen", T.NoWorker)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: READ(here / "p2b_selected.json" if self.name == "p2b_selected.json" else self, *a, **k))
    Z.FAULTS.clear()
    with Z.standin(monkeypatch):
        plain = B.sim_class

        def look_at_starts():
            """The process of the start check, in this one."""
            R.OUT.mkdir(parents=True, exist_ok=True)
            held, B.sim_class = B.sim_class, R.sim_class(plain, lambda: None)
            try:
                R.write_starts(R.OUT / "starts.jsonl")
            finally:
                B.sim_class = held
            return 0, R.OUT / "starts.jsonl", 1.0
        monkeypatch.setattr(R, "look_at_starts", look_at_starts)
        with R.amended():
            R.GO.write_text(json.dumps(B.go_template()))
        yield types.SimpleNamespace(here=here, plain=plain)


@pytest.fixture
def r2(base):
    with R.amended():
        yield base


def processes(monkeypatch):
    """The launcher's real command lines, each run as a process would be: on the frozen modules, through `main`. Returns the list of commands."""
    import subprocess
    frozen, seen, real = {m: dict(vars(m)) for m in (B, V)}, [], subprocess.Popen

    def popen(args, *a, **k):
        if not any("p2b_r2.py" in str(x) for x in args):
            return real(args, *a, **k)
        assert Path(args[1]) == R.HERE / "p2b_r2.py" and args[0].endswith("python") and not {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"} & set(k["env"]) and k["env"]["PYTHONPATH"] == str(ROOT)
        held = {m: {q: vars(m)[q] for q in v if vars(m)[q] is not v[q]} for m, v in frozen.items()}
        for m, v in held.items():
            for q in v:
                setattr(m, q, frozen[m][q])
        seen.append(args[2:])
        try:
            with contextlib.redirect_stdout(k["stdout"]):
                R.main([args[1], *args[2:]])
            rc = 0
        except SystemExit as x:
            rc = x.code if isinstance(x.code, int) else 1
        except Exception as x:
            k["stdout"].write(f"{type(x).__name__}: {x}\n")
            rc = 1
        finally:
            for m, v in held.items():
                for q, y in v.items():
                    setattr(m, q, y)
        return types.SimpleNamespace(wait=lambda timeout=None: rc)
    monkeypatch.setattr(subprocess, "Popen", popen)
    return seen


def run(only=None, monkeypatch=None):
    if only:
        real = B.expected
        monkeypatch.setattr(B, "expected", lambda: [e for e in real() if only(e)])
    return B.launch(spawn=T.inline, host=lambda: [])


def test_the_whole_path_runs_from_the_verified_starts_and_is_judged(base, monkeypatch):
    """Launcher, preflight look, nine workers, 118 trials, verifier: by the commands the real run uses, none of them started inside the layer (Neon, B1: every worker refused the moved start)."""
    monkeypatch.setattr(R, "look_at_starts", LOOK)
    launch = B.launch
    monkeypatch.setattr(B, "launch", lambda spawn: launch(spawn=spawn, host=lambda: []))
    commands = processes(monkeypatch)
    steps, real = [], Z.Ghost.step
    monkeypatch.setattr(Z.Ghost, "step", lambda self, a: (steps.append(1), real(self, a))[1])
    looked = []
    see = R.write_starts
    monkeypatch.setattr(R, "write_starts", lambda f: (see(f), looked.append(len(steps))))
    R.main(["p2b_r2.py", "launch"])
    out = json.loads((R.OUT / "RUN.json").read_text())
    assert out["end"] == "complete" and [p["rc"] for p in out["processes"]] == [0] * 9 and looked == [0], (out["end"], (R.OUT / "job00.log").read_text()[-300:])       # the preflight's look made no step
    assert commands == [["starts", str(R.OUT / "starts.jsonl")], *(["worker", str(k)] for k in range(9))] and B.OUT != R.OUT
    pf = json.loads((R.OUT / "preflight.json").read_text())
    assert pf["ok"] and pf["starts"]["ok"] and len((R.OUT / "starts.jsonl").read_text().splitlines()) == 24
    T.fake_exclusion(monkeypatch)
    R.main(["p2b_r2.py", "verify"])
    v = json.loads((base.here / "p2b_results.json").read_text())
    assert v["problems"] == [] and v["overall"]["answer"] == "POSITIVE"
    with R.amended():
        judged(monkeypatch)


def judged(monkeypatch):
    known, rows = R.verified(), [r for j in range(9) for r in B.rows_of(j) if r["record"] == "trial"]
    assert len(rows) == 118
    for r in rows:
        if not r.get("skipped"):
            k = known[f"{r['seed']}|{r['world']}"]
            assert r["start_seen"]["as_verified"] is True and r["start_seen"]["state_hash"] == k["state_hash"] and r["start_seen"]["contacts"] == k["contacts"]
    x = [r["start_seen"]["eef_pos_skill"][0] for r in rows if r["seed"] == MOVED]
    p = next(q["scene"]["start"]["pos"][0] for q in DEV["scenes"] if q["scene"]["seed"] == MOVED)
    assert len(x) == 6 and len(set(x)) == 1 and abs(x[0] - (p - 0.01)) < 0.004        # one moved start for all six conditions
    mutate(monkeypatch)


def mutate(monkeypatch):
    """On the finished run: what is missing or different at a start gives no scientific answer, and a contact there is an incident."""
    f = R.OUT / "w01.jsonl"
    keep, pre = f.read_bytes(), (R.OUT / "preflight.json").read_bytes()
    touch = {"robot": "robot0_link6_collision", "partner": "cab_door", "kind": "kitchen", "dist_m": -0.01, "depth_m": 0.01, "overlap": True}
    for change, want, words in ((lambda s: s.clear(), "INFRASTRUCTURE", "not recorded"), (lambda s: s.pop("contacts"), "INFRASTRUCTURE", "not recorded"), (lambda s: s.update(error="x"), "INFRASTRUCTURE", "not recorded"), (lambda s: s.update(nearest_kitchen=[]), "INFRASTRUCTURE", "not recorded"),
                                (lambda s: s.update(state_hash="0"), "INFRASTRUCTURE", "verified state"), (lambda s: s.update(as_verified=None), "INFRASTRUCTURE", "verified state"), (lambda s: s["q_rad"].__setitem__(0, 0.0), "INFRASTRUCTURE", "verified state"),
                                (lambda s: s.pop("least_joint_margin_rad"), "INFRASTRUCTURE", "cannot be read"), (lambda s: s.update(least_joint_margin_rad=0.07), "INFRASTRUCTURE", "joint limit"), (lambda s: (s["contacts"].append(touch), s.pop("least_joint_margin_rad")), "UNSAFE", "touches cab_door"), (lambda s: (s["contacts"].append(touch), s.update(nearest_kitchen=[])), "UNSAFE", "touches cab_door"),
                                (lambda s: s["contacts"].append(touch), "UNSAFE", "touches cab_door")):
        rows = [json.loads(x) for x in keep.decode().splitlines()]
        change(next(r for r in rows if r.get("arm") == "narrow")["start_seen"])
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        found = V.job_problems(1, allowed=T.ALLOWED)                        # what the launcher asks after the job, and the final verdict again
        assert any(words in x for x in found) and any(V.is_safety(x) for x in found) == (want == "UNSAFE") and V.overall([], found)["answer"] == want, (words, found[:3])
    v = V.main()                                                            # the last one: a contact at the start
    assert v["overall"]["answer"] == "UNSAFE" and v["safety_incidents"] and v["scenes"] == []
    held = (R.OUT / "RUN.json").read_bytes()
    (R.OUT / "RUN.json").write_bytes(held[:-60])                            # and with the launcher's record cut off
    v = V.main()
    assert v["overall"]["answer"] == "UNSAFE" and any("touches cab_door" in x for x in v["safety_incidents"]) and v["infrastructure_failures"]
    (R.OUT / "RUN.json").write_bytes(held)
    f.write_bytes(keep)
    for g, change in ((R.OUT / "starts.jsonl", lambda t: t.replace(b'"alone": true', b'"alone": false', 1)), (R.OUT / "starts.jsonl", lambda t: b""), (R.OUT / "preflight.json", lambda t: b"{")):
        held = g.read_bytes()
        g.write_bytes(change(held))
        v = V.main()
        assert v["overall"]["answer"] == "INFRASTRUCTURE" and any("verified" in x for x in v["problems"])
        g.write_bytes(held)
    label = next(r["path"] for r in map(json.loads, keep.decode().splitlines()) if r.get("arm") == "narrow")
    T.alter(R.OUT, "w01", label, lambda z: z["grip_pos"].__setitem__((0, 0), z["grip_pos"][0, 0] + 0.01))
    assert any("does not begin at the verified start" in x for x in V.job_problems(1, allowed=T.ALLOWED))
    assert (R.OUT / "preflight.json").read_bytes() == pre


@pytest.mark.parametrize("how", ["another posture", "another object place", "the look breaks"])
def test_no_step_is_made_from_a_start_that_was_not_verified(how, r2, monkeypatch):
    """The preflight saw one state; the worker's reset gives another. The trial is written down with what was seen, nothing is stepped, and the run ends as infrastructure."""
    import p2_safe as SF
    steps, real, solve = [], Z.Ghost.step, SF.solve_start
    monkeypatch.setattr(Z.Ghost, "step", lambda self, a: (steps.append(1), real(self, a))[1])
    look = R.write_starts

    def then(f):
        look(f)
        if how == "another posture":
            monkeypatch.setattr(SF, "solve_start", lambda *a: solve(*a) + 1e-9)
        elif how == "another object place":
            reset = Z.Ghost.reset

            def other(self):
                reset(self)
                self.sim.data._data.time = 0.25
            monkeypatch.setattr(Z.Ghost, "reset", other)
        else:
            monkeypatch.setattr(SP.C, "of_sim", lambda sim: 1 / 0)
    monkeypatch.setattr(R, "write_starts", then)
    out = run()
    rows = B.rows_of(0)
    assert steps == [] and out["processes"][0]["rc"] == 4 and out["incidents"] == [] and out["faults"] and len(rows) == 2 and "infrastructure" in rows[0] and rows[0]["start_seen"]["state_hash"] and not rows[0]["valid"]
    assert V.main()["overall"]["answer"] == "INFRASTRUCTURE"


def counter_in_the_arm(monkeypatch):
    real = Z.Ghost.reset

    def reset(self):
        real(self)
        m, i = self.sim.model._model, self.sim.model._model.geom("counter_main_g0").id
        m.geom_pos[i], m.geom_size[i], m.geom_rbound[i], m.geom_aabb[i], m.geom_sameframe[i] = [1.09, -0.275, 0.25], 0.1, 0.2, [0, 0, 0, 0.1, 0.1, 0.1], 0
        self.sim.forward()
    monkeypatch.setattr(Z.Ghost, "reset", reset)


def test_a_start_that_touches_the_kitchen_ends_the_preflight(r2, monkeypatch):
    counter_in_the_arm(monkeypatch)
    with pytest.raises(SystemExit, match="preflight failed"):
        run()
    pf = json.loads((R.OUT / "preflight.json").read_text())
    assert not pf["ok"] and any("touches counter_main_g0" in x for x in pf["starts"]["why"]) and not (R.OUT / "RUN.json").exists() and B.go_check()["ok"] and not list(R.OUT.glob("w0*"))      # nothing began, the GO is unused


def test_first_contacts_are_on_record_without_a_single_step(r2, monkeypatch):
    """As in attempt 1, if the preflight had not seen it: refused by the frozen set-up, and this time the row says what touched what."""
    look, steps = R.write_starts, []
    monkeypatch.setattr(Z.Ghost, "step", lambda self, a: steps.append(1))
    monkeypatch.setattr(R, "write_starts", lambda f: (look(f), counter_in_the_arm(monkeypatch)))
    out = run()
    r = B.rows_of(0)[0]
    assert steps == [] and out["processes"][0]["rc"] == 3 and r["steps"] == 0 and "counter_main_g0" in {c["partner"] for c in r["start_seen"]["contacts"]} and r["start_seen"]["nearest_kitchen"][0]["robot"] and out["incidents"]
    v = V.main()
    assert v["overall"]["answer"] == "UNSAFE" and any("at the start" in x and "touches counter_main_g0" in x for x in v["safety_incidents"])


LOOKS = {"one start missing": (lambda rows: rows.pop(), "not looked at"), "one look failed": (lambda rows: rows[2].update(error="x"), "not looked at"), "another start was looked at": (lambda rows: rows[3].update(wanted_pos=[0, 0, 0]), "registered start"),
         "contacts missing": (lambda rows: rows[1].pop("contacts"), "cannot be read"), "the state is not on record": (lambda rows: rows[1].pop("state_hash"), "another start"), "a step was asked of the environment": (lambda rows: rows[0]["steps_asked_for_and_refused"].update(env_step_refused=1), "static"),
         "the replaced start is 19 mm from the kitchen": (lambda rows: next(r for r in rows if r["seed"] == MOVED)["nearest_kitchen"][0].update(dist_m=0.019), "20 mm"), "the replaced start has no distance on record": (lambda rows: next(r for r in rows if r["seed"] == MOVED).pop("nearest_object"), "20 mm")}


@pytest.mark.parametrize("name", LOOKS)
def test_the_run_does_not_begin_unless_every_start_is_verified(name, r2, monkeypatch):
    look = R.write_starts

    def spoiled(f):
        look(f)
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        LOOKS[name][0](rows)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(R, "write_starts", spoiled)
    with pytest.raises(SystemExit, match="preflight failed"):
        run()
    pf = json.loads((R.OUT / "preflight.json").read_text())
    assert any(LOOKS[name][1] in x for x in pf["starts"]["why"]), pf["starts"]["why"]
    with pytest.raises(ValueError):
        R.verified()


def test_an_accepted_start_is_not_asked_for_20_mm(r2, monkeypatch):
    R.OUT.mkdir()
    _, f, _ = R.look_at_starts()
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    next(r for r in rows if r["seed"] != MOVED)["nearest_kitchen"][0].update(dist_m=0.0169)
    assert R.start_problems(rows) == []


def test_a_worker_does_not_begin_without_verified_starts(base):
    R.OUT.mkdir()
    for t in (None, "{", json.dumps({"starts": {"ok": False, "file": "x", "sha256": "", "why": []}})):
        if t:
            (R.OUT / "preflight.json").write_text(t)
        with pytest.raises((OSError, ValueError)):
            R.worker(0)
    assert not list(R.OUT.glob("claim*"))


def test_the_starts_are_looked_at_once_per_authorization(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "OUT", tmp_path)
    (tmp_path / "starts.log").write_text("")
    monkeypatch.setattr(R.subprocess, "Popen", T.NoWorker)
    x = R.starts()
    assert not x["ok"] and any("already looked at" in w for w in x["why"])


def test_nothing_of_the_preflight_is_skipped_here_either():
    for f in R.TESTS:
        assert not [x for x in ("pytest." + "skip", "mark." + "skip", "import" + "orskip", "x" + "fail") if x in READ(ROOT / f)], f
