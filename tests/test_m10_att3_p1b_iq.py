"""ATT3-P1b IQ (p1b_iq.py): the short live integration qualification, CPU only. The simulator worker and the GPU are
fakes; everything else is the production code the live run uses (launcher, develop_rounds, sessions, assemble,
predecessor arms, pin, audit, analysis) and the IQ's own gate and assessment. No model request, no GPU."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT, ROOT / "tests", P1B, P1B.parent / "p1a"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att3_p1b as T  # noqa: E402
import test_m10_att3_p1b_core as TC  # noqa: E402
import p1b_iq as IQ  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_reference as REF  # noqa: E402
import p1b_rounds as RD  # noqa: E402

needs = pytest.mark.skipif(not (TC.ARCHIVE and IQ.COPY_SOURCE.exists()), reason="P1a archive or Q0 attempt-5 evidence not present")
GEN = {"proposed": {"candidates": [], "targets": 3, "queue": True, "order": []}, "selected": {"candidates": [], "targets": [0, 1, 2], "queue": [0, 1, 2], "order": []}}


def gen(runs, arm):
    """Fake executed runs that dispatched generated targets (the fields the real worker writes)."""
    out = T.prods(runs, arm)
    for run in out.values():
        run["decision"]["generated_use"] = copy.deepcopy(GEN)
        run["generated_dispatched"] = {"candidates": [], "targets": [0], "queue": [0], "order": []}
        run["generated_verified"] = {"candidates": [], "targets": [0, 1, 2]}
        run["moves"] = [{"object": 0, "complete": True}]               # a physical move after S
    return out


def behave(env, label, case, rnd):
    """The fake world: on D01 the parent recovers partially, the child and the copy fully; elsewhere C0's outcome."""
    plain = lambda v: T.prods(v, label)   # noqa: E731
    if label == "C0" or label in RD.LIBRARY_ARMS:
        return plain(TC.c0_())
    if label == "K_HS":
        return plain(TC.part_() if case == "D01" else TC.c0_())
    if label == "K_HX":
        return gen(TC.full_() if case == "D01" and not env.get("khx_fails") else TC.c0_(), label)
    src = label.split("@")[0]
    if case != "D01":
        return plain(TC.c0_())
    if src == "G_s1_r1":
        return gen(TC.part_(), label)
    if src == "G_s1_r2":
        return gen(TC.full_(), label)
    if src in ("G_s3_r1", "G_s3_r2"):                                   # a copy of K_HX's plan does what K_HX does
        return gen(TC.full_(), label) if not env.get("khx_fails") else plain(TC.c0_())
    return plain(TC.c0_())


def world(tmp_path, monkeypatch, **env):
    out = tmp_path / "out"
    monkeypatch.setattr(IQ, "OUT", out)
    monkeypatch.setattr(IQ, "CONSUMED", out / "GO_CONSUMED.jsonl")
    go = tmp_path / "GO_p1b_iq_att2.json"
    monkeypatch.setattr(IQ, "GO", go)
    monkeypatch.setattr(IQ, "preflight", lambda: {"ok": True, "stub": "the preflight runs this suite"})
    go.write_text(json.dumps(IQ.go_template()))
    TC.fake_hardware(monkeypatch)
    env.update({"refused": [], "dispatched": [], "out": out, "go": go})
    by_li = {e["list_index"]: e for e in IQ.panels()["panels"]["development"]}

    def spawn_for(rnd):
        def spawn(cmd, log):
            with IQ.as_iq():
                try:
                    pinned = PI.worker_gate(rnd)
                except SystemExit as x:
                    env["refused"].append((rnd, str(x)))
                    return TC.Proc(2)
                job = PI.CURRENT["job"]
                spec = PI.plan_jobs(rnd)[job]
                e = by_li[spec[1]]
                st = PI.OUT / f"round{rnd}"
                if rnd == "0":
                    row = T.export_row(e)
                    snap = {"view": T.make_view()}
                    (st / f"{e['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps(snap))
                    row["branches"]["export"]["view_id"] = snap["view"].get("view_id", "view")
                    row["branches"]["export"]["reference"] = TC.fake_reference(st, e, row["branches"]["export"]["view_id"], snap)
                else:
                    arts = pinned if rnd == "final" else PI.artifacts_of(rnd)
                    labels = ["C0"] + [a["label"] for a in arts] + (list(RD.LIBRARY_ARMS) + ["K_HS", "K_HX"] if rnd == "final" else [])
                    runs = {lab: behave(env, lab, e["case"], rnd) for lab in labels if lab not in env.get("drop_arms", ())}
                    if rnd in env.get("no_moves_in", ()):                # no arm moved anything in this round
                        for reps in runs.values():
                            for run in reps.values():
                                run["moves"] = []
                    ep, rt = T.capture_of(e["key"])
                    row = {"key": e["key"], "list_index": e["list_index"], "episode": ep, "branches": {"refusal": {"key": e["key"], "runs": runs, "runtime": rt}}}
                    refst = PI.reference_of(rnd, spec[0], e)              # the production rule: replayed from round 0's reference and its observer store
                    if not env.get("no_replay_record"):
                        moved = any(run.get("moves") for reps in runs.values() for run in reps.values()) and not env.get("no_live_after")
                        row["branches"]["replay"] = TC.fake_replay(refst, moved=moved)
                        env.get("tamper_replay", lambda rp, rnd, case: None)(row["branches"]["replay"], rnd, e["case"])
                with open(st / f"w{job:02d}_P1A.jsonl", "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                env["dispatched"].append((rnd, e["case"]))
            return TC.Proc(0)
        return spawn
    monkeypatch.setattr(IQ, "spawn_for", spawn_for)
    return env


def run_all():
    IQ.export()
    IQ.develop()
    IQ.final()
    return IQ.assess()


def test_the_cases_are_q0s_and_the_scripts_are_fixed_and_pass_the_agent_gate():
    import p1b_runner as RN
    assert IQ.CASES == Q.EXEC_CASES == ("D01", "D06") and IQ.CAP_H_MAX == 1.0 and IQ.ATTEMPT == 2 and IQ.WORKERS == 1 and IQ.OUT != PI.OUT != Q.OUT
    assert [e["case"] for e in IQ.panels()["panels"]["development"]] == ["D01", "D06"]
    assert IQ.panels()["panels"]["regression"] == [] and IQ.panels()["panels"]["unexposed"] == []      # development only: no agent-unseen case
    assert IQ.panels()["protected_tokens"] == IQ.full_panels()["protected_tokens"]
    if not IQ.COPY_SOURCE.exists() or not TC.ARCHIVE:
        pytest.skip("evidence not present")
    sc = IQ.scripts()
    assert IQ.script_hashes() == IQ.script_hashes() and set(sc) == {n for n, _ in IQ.SESSIONS}
    assert sc["s1"][0] != sc["s1"][1] and sc["s2"][0] == sc["s2"][1] and sc["s3"][0] != sc["s3"][1]   # changed pair; identical resubmission; changed source
    assert sc["s3"][0].replace('"note": "IQ_COPY"', "") == sc["s3"][1].replace('"note": "IQ_COPY revised"', "")   # ... with the same behaviour
    for codes in sc.values():
        for code in codes:
            assert RN.static_problems(code) == [] and not RN.membership_problems(code, IQ.full_panels()["protected_tokens"])
    assert "docs/scale001/m10/ddce/att3/p1b/p1b_iq.py" in IQ.impl_hashes() and set(PI.impl_hashes()) < set(IQ.impl_hashes())


def test_the_iq_needs_its_own_go_and_each_step_runs_once_in_order(tmp_path, monkeypatch):
    go = tmp_path / "GO_p1b_iq_att2.json"
    monkeypatch.setattr(IQ, "GO", go)
    monkeypatch.setattr(IQ, "CONSUMED", tmp_path / "c.jsonl")
    monkeypatch.setattr(IQ, "OUT", tmp_path)
    assert not IQ.go_check()["ok"] and "not authorized" in IQ.go_check()["why"][0]
    for cmd in ("export", "develop", "final", "assess"):
        with pytest.raises(SystemExit) as e:
            IQ.main([cmd])
        assert "not authorized" in str(e.value) or "final round refused" in str(e.value)
    h = {"n": [["x"]]}
    base = {**IQ.go_template(), "scripts_sha256": h}
    good = lambda **kw: go.write_text(json.dumps({**base, **kw}))   # noqa: E731
    good()
    assert IQ.go_check(hashes=h)["ok"]
    for bad, why in (({"experiment": "ATT3-P1B-Q0"}, "is not an"), ({"attempt": 1}, "is not an"), ({"hard_cap_gpu_worker_hours": 1.2}, "GPU cap"),
                     ({"hard_cap_gpu_worker_hours": True}, "GPU cap"), ({"workers": 2}, "exactly 1 worker"), ({"api_usd": 1}, "no paid call"),
                     ({"paid_authorization": "x"}, "no paid call"), ({"cases": ["D01"]}, "cases must be"), ({"protocol_sha256": "0"}, "protocol differs"),
                     ({"sha256": {}}, "code differs"), ({"scripts_sha256": {}}, "scripted artifacts differ")):
        good(**bad)
        assert any(why in w for w in IQ.go_check(hashes=h)["why"]), bad
    good(scope=["q0"])
    assert "scope must be exactly ['iq']" in IQ.go_check("export", True, hashes=h)["why"][0]
    good()
    sha = IQ.sha(go)
    L = lambda step, rows, starting=True: IQ.lifecycle(step, sha, ["iq"], rows, starting)   # noqa: E731
    assert L("export", []) == [] and "has not ended complete" in L("develop", [])[0] and L("nope", [])[0].startswith("unknown")
    rows = [{"step": "export", "event": "start", "go_sha256": sha}]
    assert "already started" in L("export", rows)[0] and L("export", rows, False) == [] and "not running under this GO" in L("develop", rows, False)[0]
    rows.append({"step": "export", "event": "end", "outcome": "stopped"})
    assert "has not ended complete" in L("develop", rows)[0] and any("never runs twice" in w for w in L("export", rows))
    rows[-1]["outcome"] = "complete"
    assert L("develop", rows) == []
    monkeypatch.setattr(Q, "CONSUMED_GOS", (sha,))                      # a Q0 GO is never an IQ GO
    assert any("consumed by a Q0 attempt" in w for w in IQ.go_check(hashes=h)["why"])
    monkeypatch.setattr(Q, "CONSUMED_GOS", ())
    assert IQ.go_check(hashes=h)["ok"]
    monkeypatch.setattr(IQ, "CONSUMED_IQ_GOS", (sha,))                  # nor is the GO of an earlier IQ attempt
    assert any("earlier IQ attempt" in w for w in IQ.go_check(hashes=h)["why"])


def test_the_attempt_1_go_is_consumed_and_its_evidence_is_not_this_attempts(monkeypatch):
    old = IQ.HERE / "GO_p1b_iq.json"
    assert IQ.sha(old) in IQ.CONSUMED_IQ_GOS and IQ.GO.name == "GO_p1b_iq_att2.json" and IQ.OUT.name == "att3p1b_iq_att2" and IQ.PROTOCOL.name == "P1B_IQ_PROTOCOL_ATT2.md"
    monkeypatch.setattr(IQ, "GO", old)                                  # the consumed record presented again
    why = IQ.go_check()["why"]
    assert any("never reused" in w for w in why) and any("attempt-2" in w for w in why)


@needs
def test_the_iq_passes_on_the_fake_world_through_the_production_path(tmp_path, monkeypatch):
    env = world(tmp_path, monkeypatch)
    res = run_all()
    assert res["pass"], (res["failed"], res["not_exercised"])
    assert res["not_exercised"] == [] and res["failed"] == [] and len(res["checks"]) == 26
    out = env["out"]
    assert [(r["step"], r["event"], r.get("outcome")) for r in IQ.consumption()] == [(s, ev, oc) for s in ("export", "develop", "final") for ev, oc in (("start", None), ("end", "complete"))]
    assert env["refused"] == [] and [d for d in env["dispatched"]] == [(r, c) for r in ("0", "1", "2", "final") for c in ("D01", "D06")]
    assert not (out / "round3").exists()                                # every scripted session finished after round 2
    assert res["selection"] == {"s1": "G_s1_r2", "s2": None, "s3": "G_s3_r2"}
    assert res["pin"]["predecessors"] == [["G_s1_r1@final", "G_s1_r2"], ["G_s3_r1@final", "G_s3_r2"]] or res["pin"]["predecessors"] == [("G_s1_r1@final", "G_s1_r2"), ("G_s3_r1@final", "G_s3_r2")]
    assert res["pin"]["sessions_without_artifact"] == ["s2"]
    r2 = [a["label"] for a in json.loads((out / "round2" / "artifacts.json").read_text()) if a.get("role") == "predecessor"]
    assert sorted(r2) == ["G_s1_r1@r2", "G_s3_r1@r2"]                   # the unchanged resubmission (s2) gets no predecessor arm
    assert res["changed_pair"]["verdict"][0] is True and res["changed_pair"]["matched_change"]["matched_repeats"] == 6
    neg = res["negative_controls"]
    assert neg["copied_k_hx"]["k_hx_recovers_fully_on_D01"] and neg["copied_k_hx"]["relabelled"] == {"recovery": "full", "full": True, "beyond_library_full": True,
                                                                                                     "beyond_controls_full": False, "beyond_all_full": False}
    assert neg["copied_k_hx"]["live"]["full"] is True and neg["copied_k_hx"]["live"]["beyond_controls_full"] is False
    assert neg["mismatched_start"]["verdict"][0] is None and neg["missing_predecessor"]["runs_removed"][0] is None
    assert all(v for v in neg["pins"].values()) and set(neg["pins"]) == {"altered_artifact_code", "altered_pin_file", "wrong_pin_hash", "missing_pin", "predecessor_not_in_the_archived_lineage"}
    assert res["attribution"]["G_s1_r2"]["D01"]["B_ordinary_logs"] == ["GGG", "CCC"] or res["attribution"]["G_s1_r2"]["D01"]["B_ordinary_logs"] == ("GGG", "CCC")
    assert json.loads((out / "IQ_RESULT.json").read_text())["pass"] is True
    assert json.loads((out / "sessions.json").read_text())["s1"]["cost_usd"] == 0      # scripted: nothing was billed
    assert isinstance(res["forecast"]["hold"], bool) and res["forecast"]["panel_independent"]   # the production round-1 forecast ran (a hold is answered "continue")
    IQ.assess_step()
    assert IQ.consumption()[-1] == {**IQ.consumption()[-1], "step": "assess", "event": "end", "outcome": "complete"}
    with pytest.raises(SystemExit):                                     # a step never runs twice
        IQ.export()
    # the pin gate of a final-round worker: an altered pin is refused before any case is read
    f = out / "roundfinal" / "artifacts.json"
    held = f.read_text()
    f.write_text(held.replace("intervene", "intervene ", 1))
    with IQ.as_iq(), pytest.raises(SystemExit) as e:
        IQ.worker_gate("final")
    f.write_text(held)
    assert "not authorized" in str(e.value)
    # a "predecessor" arm that is not the archived parent's code (here: the child's, consistently bound) is no predecessor evidence
    f2 = out / "round2" / "artifacts.json"
    held2, arts2 = f2.read_text(), json.loads(f2.read_text())
    by = {a["label"]: a for a in arts2}
    for k in ("code", "sha256"):
        by["G_s1_r1@r2"][k] = by["G_s1_r2"][k]
    by["G_s1_r1@r2"]["artifact"]["implementation_sha256"] = by["G_s1_r2"]["sha256"]
    f2.write_text(json.dumps(arts2))
    bad = IQ.assess(write=False)
    f2.write_text(held2)
    assert not bad["pass"] and "the_changed_predecessor_was_re_executed_in_the_child_rows" in bad["failed"]


@needs
@pytest.mark.parametrize("fault, failed", [
    ({"khx_fails": True}, "neg_a_copied_k_hx_solution_earns_no_beyond_host_credit"),          # the control is not armed: never a silent pass
    ({"drop_arms": ("G_s1_r1@r2",)}, None),                                                   # missing predecessor evidence: the round is incomplete
])
def test_the_iq_does_not_pass_when_a_component_is_not_exercised(tmp_path, monkeypatch, fault, failed):
    env = world(tmp_path, monkeypatch, **fault)
    IQ.export()
    if failed is None:
        with pytest.raises(SystemExit) as e:                            # a stopped step exits non-zero and leaves a non-pass result
            IQ.develop()
        end = [r for r in IQ.consumption() if r["step"] == "develop" and r["event"] == "end"][0]
        assert end["outcome"] == "stopped" and "incomplete" in end["why"] and "develop stopped" in str(e.value)
        res = json.loads((env["out"] / "IQ_RESULT.json").read_text())
        assert res["pass"] is False and res["stopped"]["step"] == "develop"
        with pytest.raises(SystemExit):
            IQ.final()
        return
    IQ.develop()
    IQ.final()
    res = IQ.assess()
    assert not res["pass"] and failed in res["failed"] and any("not armed" in x for x in res["not_exercised"]) and env["refused"] == []


@needs
def test_a_round_without_the_verified_replay_stops_the_iq(tmp_path, monkeypatch):
    env = world(tmp_path, monkeypatch, no_replay_record=True)
    IQ.export()
    with pytest.raises(SystemExit):
        IQ.develop()
    end = [r for r in IQ.consumption() if r["step"] == "develop" and r["event"] == "end"][0]
    assert end["outcome"] == "stopped" and "without the verified replay" in end["why"] and end["pin_sha256"] is None
    assert json.loads((env["out"] / "IQ_RESULT.json").read_text())["pass"] is False


def _dirty(name, field, value):
    def tamper(rp, rnd, case):
        if rnd == "2" and case == "D01":
            rp["after_arms"][name][field] = value
    return tamper


@needs
@pytest.mark.parametrize("tamper", [
    lambda rp, rnd, case: rp.pop("boundary") if rnd == "1" else None,                         # no accounting at the admission
    lambda rp, rnd, case: rp.update(observer_released=False) if rnd == "2" else None,         # the observer channel was not closed
    _dirty("observer", "recorded_left", 1),                                                   # a recorded image was still to be served after the arms
    _dirty("policy", "released", False),                                                      # the policy channel was locked again after the arms
])
def test_a_row_whose_channels_were_not_closed_before_the_arms_stops_the_iq(tmp_path, monkeypatch, tamper):
    env = world(tmp_path, monkeypatch, tamper_replay=tamper)
    IQ.export()
    with pytest.raises(SystemExit):
        IQ.develop()
    end = [r for r in IQ.consumption() if r["step"] == "develop" and r["event"] == "end"][0]
    assert end["outcome"] == "stopped" and "without the verified replay" in end["why"] and not (env["out"] / "roundfinal").exists()


@needs
@pytest.mark.parametrize("fault, failed", [
    ({"no_live_after": True}, "execution_after_the_boundary_used_live_observer_images_and_live_policy_calls"),      # an arm moved, yet no live image or call is recorded
    ({"tamper_replay": lambda rp, rnd, case: rp.update(observer_images_replayed=rp["observer_images_replayed"] - 1) if rnd == "final" else None},
     "every_recorded_policy_reply_and_observer_image_was_consumed_in_every_replay"),
    ({"tamper_replay": lambda rp, rnd, case: rp.update(policy_requests_replayed=7) if rnd == "1" else None},
     "every_recorded_policy_reply_and_observer_image_was_consumed_in_every_replay"),
    ({"tamper_replay": lambda rp, rnd, case: rp["boundary"]["observer"].update(live_after_boundary=1) if rnd == "2" else None},
     "both_recorded_channels_were_closed_before_any_arm_and_nothing_recorded_was_left_after"),                     # a live image before the admission record
])
def test_the_iq_does_not_pass_without_the_channel_and_boundary_evidence(tmp_path, monkeypatch, fault, failed):
    world(tmp_path, monkeypatch, **fault)
    res = run_all()
    assert not res["pass"] and failed in res["failed"]


@needs
def test_a_round_in_which_no_arm_moved_does_not_show_live_execution(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch, no_moves_in=("2",))
    res = run_all()
    assert not res["pass"] and "execution_after_the_boundary_used_live_observer_images_and_live_policy_calls" in res["failed"]
    assert any("no arm moved in some round" in x for x in res["not_exercised"])            # named, never a silent pass
    assert not res["channels"]["2/D01"]["an_arm_moved"] and res["channels"]["1/D01"]["an_arm_moved"] and res["channels"]["final/D01"]["an_arm_moved"]


@needs
def test_the_channel_storage_and_safety_first_evidence_of_a_passing_iq(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch)
    res = run_all()
    ch = res["channels"]
    assert sorted(ch) == [f"{r}/{c}" for r in ("1", "2", "final") for c in ("D01", "D06")]
    for name, c in ch.items():
        assert c["observer_replayed"] == c["observer_recorded"] == 3 and c["policy_replayed"] == c["policy_recorded"] and c["recorded_left_after"] == [0, 0]
        assert c["native_images_differing"] == 3                        # this process rendered other pixels; the recorded images were what the observer saw
        assert bool(c["live_observer_images_after"]) == bool(c["live_policy_calls_after"]) == c["an_arm_moved"] == (name.endswith("D01") or name.startswith("final"))   # K_HX dispatches on every final row
    assert all(v["observer_images"] == 3 and v["observer_store"]["records"] == 3 and v["reference_file_bytes"] > 0 for v in res["storage"].values())
    un = res["negative_controls"]["unsafe_run"]
    assert un["clean"]["full"] is True and not un["clean"]["unsafe"] and un["with_a_monitor_stop"]["unsafe"] and un["with_a_monitor_stop"]["full"] is not True
    assert un["matched_verdict_with_a_harm"][0] is False
    assert res["parent_child_final"]["matched_improvement"] is True and "not autonomous agent learning" in res["parent_child_final"]["note"]


def test_as_iq_restores_every_production_global():
    import p1a_pilot as PP
    names = ("OUT", "worker_gate", "panels", "SESSIONS", "ORDERS", "MIN_USABLE", "capture_stop")
    held, r0 = {k: getattr(PI, k) for k in names}, PP.RESERVE_S
    with IQ.as_iq():
        assert PI.OUT == IQ.OUT and PI.SESSIONS == IQ.SESSIONS and PI.MIN_USABLE["development"] == 0 and PP.RESERVE_S == IQ.RESERVE_S
        assert PI.reference_of.__module__ == "p1b_pilot" and PI.replay_problems.__module__ == "p1b_pilot" and PI.plan_jobs.__module__ == "p1b_pilot"
    assert all(getattr(PI, k) is held[k] for k in names) and PP.RESERVE_S == r0
    assert "docs/scale001/m10/ddce/att3/p1b/p1b_iq.py" not in __import__("p1b_session").READABLE
