"""ATT3-P1b core-only remediation (delta audits of e52957b by Neon and Codex): production-path and scientific-validity
tests. CPU only: no simulator, no GPU, no model call.

The production-path tests run the REAL entry points (`p1b_pilot.export`, `develop`, `final`, `analyse`) with the real
GO check and lifecycle, the real P1a pilot launcher (`p1a_pilot.launcher_cls`: reserve, cap, RUN.json), the real
round assembly, scoring, feedback, sessions, forecast, pin, membership audit and analysis. Faked only at the
boundaries: the model (a scripted step), the simulator worker process (a fake spawn that passes the production
`worker_gate` and writes rows under the worker's real filename `w{job:02d}_P1A.jsonl`), the GPU probe and clock, the
P1b freeze-list check (no freeze exists yet) and the preflight (it runs this suite). Each test names the finding it
covers (Codex D#, Neon N#, mutant X0#)."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att3_p1b as T  # noqa: E402
import test_m10_att3_p1a as P1AT  # noqa: E402

import p1b_budget as BU  # noqa: E402
import p1b_evidence as EV  # noqa: E402
import p1b_interface as I  # noqa: E402
import p1b_panels as PN  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_reference as REF  # noqa: E402
import p1b_rounds as RD  # noqa: E402
import p1b_session as SE  # noqa: E402

ARCHIVE = (P1A / "attempt2/outputs").exists()
needs_archive = pytest.mark.skipif(not ARCHIVE, reason="P1a attempt-2 archive not present")
full_ = lambda: P1AT.reps(P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G"))   # noqa: E731
c0_ = lambda: P1AT.reps(P1AT.run_((True, False, False), goals_S=(True, False, False)))                          # noqa: E731
part_ = lambda: P1AT.reps(P1AT.run_((True, True, False), goals_S=(True, False, False), sig="P"))                 # noqa: E731
worse_ = lambda: P1AT.reps(P1AT.run_((False, False, False), goals_S=(True, False, False), sig="W"))              # noqa: E731
V2 = T.GOOD                                                             # recovers fully in the fake world
V1 = T.GOOD.replace(', "partial": True}', "}")                          # recovers partially
assert V1 != V2


def rec_(key="k", **arms):
    return {"key": key, "runs": {a: T.prods(v, a) for a, v in {"C0": c0_(), **arms}.items()}}


# ================================================================== the production path (fake model and simulator)
class Proc:
    def __init__(self, rc):
        self.returncode = rc

    def poll(self):
        return self.returncode

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        pass


def g_runs(code):
    return full_() if '"partial": True' in code else part_()


def authorize(tmp_path, monkeypatch, scope=("export", "develop", "final")):
    """A GO record over the real code hashes and protocol; the freeze-list check and the preflight are the stubs."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out"
    monkeypatch.setattr(PI, "OUT", out)
    monkeypatch.setattr(PI, "CONSUMED", out / "GO_CONSUMED.jsonl")
    man = tmp_path / "P1B_FREEZE_MANIFEST.json"
    man.write_text("{}\n")
    monkeypatch.setattr(PI, "FINAL_MANIFEST", man)
    monkeypatch.setattr(PI, "frozen_check", lambda: {"ok": True, "sha256": "f" * 64})
    monkeypatch.setattr(PI, "preflight", lambda: {"ok": True, "stub": "the preflight runs this suite"})
    auth = tmp_path / "paid_authorization.json"
    auth.write_text(json.dumps({"api_usd_cap": PI.CAP_STAGE_USD}))
    go = tmp_path / "GO_p1b_pilot.json"
    go.write_text(json.dumps({"experiment": "ATT3-P1B", "attempt": PI.ATTEMPT, "manifest_sha256": PI.sha(man), "protocol_sha256": PI.sha(PI.PROTOCOL),
                              "p1b_frozen_sha256_file_sha256": "f" * 64, "sha256": PI.impl_hashes(), "hard_cap_gpu_worker_hours": 9.0,
                              "api_caps_usd": {"session": PI.CAP_SESSION_USD, "stage": PI.CAP_STAGE_USD}, "paid_authorization": str(auth),
                              "scope": list(scope)}))
    monkeypatch.setattr(PI, "GO", go)
    return out, auth


def fake_hardware(monkeypatch):
    """The real P1a pilot launcher with the GPU probe, the foreign-process check, the clock and the sleep injected."""
    import p1a_pilot as PP
    real = PP.launcher_cls()
    clock = {"t": 0.0}

    def now():
        clock["t"] += 15.0
        return clock["t"]

    class L(real):
        def __init__(self, cap_h, **kw):
            super().__init__(cap_h, gpu=lambda: {"free_mb": 48000, "used_mb": 500}, now=now, sleep=lambda s: None, apps=lambda: [], **kw)
    monkeypatch.setattr(PP, "launcher_cls", lambda: L)


CLOSED = {"policy": {"mode": "replay", "released": True, "recorded_left": 0, "live_after_boundary": 0},
       "observer": {"mode": "replay", "released": True, "recorded_left": 0, "live_after_boundary": 0}}    # a clean intervention boundary (p1b_reference.boundary)


def fake_reference(stage, e, view_id, snap):
    """A sealed reference of a case of the fake world, bound to the exported view and snapshot as the real one is."""
    comp = {c: {"of": e["case"], "component": c} for c in REF.EXACT}
    och = REF.ObserverChannel("record")                                 # three recorded observer images, stored next to the reference as the export does
    for i in range(3):
        och.exchange(("left", "right", "hand")[i], 0, 0, (2, 2, 3), "uint8", bytes((e["list_index"] + 5 * i + j) % 256 for j in range(12)))
    comp.update(physics="p", rng="r", initial_scene={"valid": True, "state_hash": "h", "physics_digest": "p"}, actions=[], policy_channel=[],
                observer_channel=och.served(), step_digests={"digests": []}, decision={"view_id": view_id, "snapshot_sha256": REF.digest(snap)})
    f = PI.reference_path(stage, e["key"])
    return REF.write(f, REF.build(comp, observer_store=REF.write_store(REF.store_path(f), och)))


def fake_replay(refst, moved=False):
    """What the production worker records for a replayed row: the real admission (`p1b_reference.admit`) of a state
    that replayed every recorded image while this process rendered other pixels, and the accounting after the arms
    (`moved`: an arm moved, so live images and live policy calls followed the boundary)."""
    ref = refst["ref"]
    och = REF.ObserverChannel("replay", ref["components"]["observer_channel"], refst["observer_store"], ref["seal"])
    for r in ref["components"]["observer_channel"]:
        och.exchange(r["camera"], r["look"], r["step"], r["shape"], r["dtype"], bytes(12))
    ch = REF.Channel("replay", ref["components"]["policy_channel"])
    st = {"mode": "replay", "ref": ref, "channel": ch, "observer_channel": och}
    rec = REF.admit(st, dict(ref["components"], images=[], observer_images=list(och.native)))
    if moved:
        och.exchange("left", 1, 5, (2, 2, 3), "uint8", bytes(12))
        ch.live_after += 2
    rec.update(after_arms=REF.boundary(st), view_id=ref["components"]["decision"]["view_id"])
    return rec


def fake_world(monkeypatch, env):
    """The simulator worker process: passes the production worker gate, then writes the row the real worker writes
    (same filename) for the job's case. Round 0 also writes the decision view snapshot."""
    def spawn_for(rnd):
        def spawn(cmd, log):
            try:
                pinned = PI.worker_gate(rnd)
            except SystemExit as x:
                env["refused"].append((rnd, str(x)))
                return Proc(2)
            job = PI.CURRENT["job"]
            spec = PI.plan_jobs(rnd)[job]
            e = env["by_li"][spec[1]]
            st = PI.OUT / f"round{rnd}"
            if e["key"] in env.get("no_refusal", ()):                    # the deployed episode did not refuse this time: no capture selected
                if rnd != "0":
                    env["refused"].append((rnd, f"a job was started on {e['key']}, which round 0 did not reproduce"))
                    return Proc(2)
                row = {"key": e["key"], "list_index": e["list_index"], "branches": {"capture": {"index": None, "selection": "no refusal", "n_captures": 0}}}
            elif rnd == "0":
                row = T.export_row(e)
                snap = {"view": T.make_view()}
                (st / f"{e['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps(snap))
                assert PI.reference_of(rnd, spec[0], e) == {"mode": "record"}   # round 0 records each refusal's sealed reference
                row["branches"]["export"]["view_id"] = snap["view"].get("view_id", "view")
                row["branches"]["export"]["reference"] = fake_reference(st, e, row["branches"]["export"]["view_id"], snap)
            else:
                arts = pinned if rnd == "final" else PI.artifacts_of(rnd)
                runs = {"C0": c0_(), **{a["label"]: g_runs(a["code"]) for a in arts}}
                if rnd == "final":
                    runs.update({b: c0_() for b in RD.LIBRARY_ARMS})
                    runs.update({"K_HS": c0_(), "K_HX": part_()})
                runs = {a: T.prods(v, a) for a, v in runs.items()}
                ep, rt = T.capture_of(e["key"])                          # this round's capture of the case (identical: class A)
                row = {"key": e["key"], "list_index": e["list_index"], "episode": ep, "branches": {"refusal": {"key": e["key"], "runs": runs, "runtime": rt}}}
                try:                                                    # the production rule: a development case is replayed from round 0's reference
                    refst = PI.reference_of(rnd, spec[0], e)
                except SystemExit as x:
                    env["refused"].append((rnd, str(x)))
                    return Proc(2)
                env.setdefault("references", []).append((rnd, e["key"], None if refst is None else refst["mode"]))
                if refst is not None and not env.get("no_replay_record"):   # what p1b_reference.admit records after the verification
                    row["branches"]["replay"] = fake_replay(refst)
            with open(st / f"w{job:02d}_P1A.jsonl", "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            env["dispatched"].append((rnd, job, e["key"]))
            return Proc(0)
        return spawn
    monkeypatch.setattr(PI, "spawn_for", spawn_for)


def artifact_rec():
    a = T.artifact()
    for k in ("implementation_sha256", "provenance", "version", "parent_version"):
        a.pop(k)                                                        # host-owned: the agent supplies none
    return a


def scripts_for(case):
    return {n: [T.resp(T.blk("evidence", {"case": case}, "a")),
                T.resp(T.blk("submit", {"artifact": artifact_rec(), "code": V1}, "b")),
                T.resp(T.blk("feedback", {"round": 1, "case": case}, "c")),
                T.resp(T.blk("submit", {"artifact": artifact_rec(), "code": V2}, "d")),
                T.resp(T.blk("finish", {"summary": "done"}, "e"))] for n, _ in PI.SESSIONS}


def fake_model(monkeypatch, scripts, seen, auth):
    import acquisition_harness_v2 as HV

    def session_step(name, d, cfg, auth_path, first_check=None):
        assert Path(auth_path) == auth                                  # the GO's paid authorization reaches the step
        it = iter(scripts[name])

        def step(system, messages, tools, plan):
            seen.setdefault(name, []).append(json.dumps(SE._plain(messages), default=str))
            return next(it)
        return step, object()
    monkeypatch.setattr(PI, "session_step", session_step)
    monkeypatch.setattr(HV, "reconcile", lambda *a, **k: {"stub": "fake meter"})


def production(tmp_path, monkeypatch, pan=None, no_refusal=(), develop=True):
    """export -> develop -> (pin, audit) through the production entry points. Returns the environment."""
    if pan is not None:
        monkeypatch.setattr(PN, "load", lambda *a, **k: copy.deepcopy(pan))
    out, auth = authorize(tmp_path, monkeypatch)
    fake_hardware(monkeypatch)
    allp = PI.panels()["panels"]
    env = {"refused": [], "dispatched": [], "seen": {}, "by_li": {e["list_index"]: e for v in allp.values() for e in v}, "out": out,
           "no_refusal": {allp["development"][i]["key"] for i in no_refusal}}
    fake_world(monkeypatch, env)
    fake_model(monkeypatch, scripts_for(allp["development"][0]["case"]), env["seen"], auth)
    PI.export()
    if develop:
        PI.develop(hold_wait=lambda st: "stop")
    return env


@needs_archive
def test_an_unreproduced_development_refusal_stays_in_the_denominator_without_a_run_evidence_or_credit(tmp_path, monkeypatch):
    """The user 2026-12-21 (historical capture treatment): a development refusal that round 0 does not reproduce stops
    nothing. No later job starts on it, no session is given it, every round scores it "not reproduced" (never missing
    evidence, so selection and the pin still work), and the analysis keeps it in the denominator without credit."""
    env = production(tmp_path, monkeypatch, no_refusal=(1,))
    out, pan = env["out"], PI.panels()["panels"]
    gone = pan["development"][1]
    n = len(pan["development"])
    assert [(r["event"], r["phase"], r.get("outcome")) for r in PI.consumption()] == [("start", "export", None), ("end", "export", "complete"),
                                                                                    ("start", "develop", None), ("end", "develop", "complete")]
    assert env["refused"] == []                                         # no worker was started on the unreproduced case
    eqv = json.loads((out / "round0" / "EQUIVALENCE.json").read_text())
    assert eqv["classes"][gone["key"]] == "D" and eqv["historical_credit"][gone["key"]] is False
    assert (eqv["usable_panel"]["usable"], eqv["usable_panel"]["minimum"], eqv["usable_panel"]["met"]) == (n - 1, 12, True)
    assert json.loads((out / "round0" / "RUN.json").read_text())["end"] == "complete"     # a recorded non-reproduction is complete evidence
    for rnd in ("1", "2"):
        run = json.loads((out / f"round{rnd}" / "RUN.json").read_text())
        assert run["end"] == "complete" and len(run["processes"]) == n - 1 and run["p1b_not_reproduced"] == [gone["key"]]
    assert gone["key"] not in {k for rnd, _, k in env["dispatched"] if rnd != "0"}
    for name, _ in PI.SESSIONS:                                         # the agent is never shown the case, in either condition
        start = json.loads((out / "sessions" / name / "transitions.jsonl").read_text().splitlines()[0])
        assert gone["case"] not in start["evidence_bundle_sha256"] and len(start["evidence_bundle_sha256"]) == n - 1
        assert gone["case"] not in "".join(env["seen"][name])
    res = json.loads((out / "development_results.json").read_text())
    assert res and all(r["cases_expected"] == n and r["complete_coverage"] and r["cases"][gone["key"]]["category"] == "not_reproduced"
                       and r["cases"][gone["key"]]["recovery"] is None for r in res)
    pin = json.loads((out / "roundfinal" / "FINAL_PIN.json").read_text())
    assert [a["label"] for a in pin["artifacts"] if not a["role"]] == [f"G_{s}_r2" for s, _ in PI.SESSIONS]   # selection still works
    acq = json.loads((out / "acquisition_record.json").read_text())
    assert all(acq["sessions"][s]["revision"]["label"] == "revised: matched improvement" for s, _ in PI.SESSIONS)   # the matched comparison ignores a case with no state
    PI.final()
    assert PI.consumption()[-1]["outcome"] == "complete" and env["refused"] == []
    an = PI.analyse()
    ep = an["endpoints"]["G_s1_r2"]["development"]["beyond_all_full"]
    assert ep == {"true": n - 1, "false": 0, "unknown": 0, "no_historical_credit": 1, "denominator": n}
    assert list(an["no_historical_credit"]) == [gone["key"]] and an["no_historical_credit"][gone["key"]]["class"] == "D"
    assert an["usable_panel"]["development"]["usable"] == n - 1 and an["panel_status"]["development"] == "primary"
    rr = an["recovery_report"]["G_s1_r2"]["development"]
    assert rr["recovery_beyond_all_seven_alternatives"]["no_historical_credit"] == 1 and rr["recovery_beyond_all_seven_alternatives"]["true"] == n - 1


@needs_archive
def test_a_development_panel_below_the_usable_minimum_ends_the_export_stopped_before_any_paid_session(tmp_path, monkeypatch):
    env = production(tmp_path, monkeypatch, no_refusal=(0, 1, 2, 3), develop=False)
    rows = PI.consumption()
    assert [(r["event"], r["phase"], r.get("outcome")) for r in rows] == [("start", "export", None), ("end", "export", "stopped")]
    assert "below the predeclared minimum (12 of 15)" in rows[-1]["launcher_end"]
    assert len([d for d in env["dispatched"] if d[0] == "0"]) == 4      # stopped at the fourth unreproduced case: nothing further was captured
    with pytest.raises(SystemExit) as e:                                # no session starts: the develop phase is not authorized
        PI.develop(hold_wait=lambda st: "stop")
    assert "not authorized" in str(e.value) and "has not ended complete" in str(e.value) and env["seen"] == {}


@needs_archive
def test_production_path_export_develop_pin_audit_final_and_analysis(tmp_path, monkeypatch):
    """Neon N4/N9, Codex D1/D3/D5/D6: the real entry points end to end, two conditions, four sessions, non-empty
    regression and unexposed panels, realistic worker filenames, round accounting, forecast, pin, audit, analysis."""
    env = production(tmp_path, monkeypatch)
    out = env["out"]
    pan = PI.panels()["panels"]
    rows = PI.consumption()
    assert [(r["event"], r["phase"], r.get("outcome")) for r in rows] == [("start", "export", None), ("end", "export", "complete"),
                                                                       ("start", "develop", None), ("end", "develop", "complete")]
    dev_end = rows[-1]
    assert dev_end["pin_sha256"] and dev_end["audit_sha256"] and env["refused"] == []
    assert sorted(f.name for f in (out / "round1").glob("w*_P1A.jsonl")) == [f"w{j:02d}_P1A.jsonl" for j in range(len(pan["development"]))]
    for rnd in ("1", "2"):                                              # round accounting: one launcher process per job
        run = json.loads((out / f"round{rnd}" / "RUN.json").read_text())
        assert run["end"] == "complete" and len(run["processes"]) == len(pan["development"]) and run["used_before_h"] > 0
    assert not (out / "round3").exists()                                # every session finished after round 2
    fc = json.loads((out / "round1" / "FORECAST.json").read_text())
    assert fc["hold"] is False and fc["panel_independent"] and fc["early"].startswith("deferred") and not (out / PI.HOLD).exists()
    pin = json.loads((out / "roundfinal" / "FINAL_PIN.json").read_text())
    sel = [a for a in pin["artifacts"] if not a["role"]]
    assert [a["label"] for a in sel] == [f"G_{n}_r2" for n, _ in PI.SESSIONS] and pin["sessions_without_artifact"] == []
    # each selected artifact's immediate predecessor is pinned with it, to be re-executed on the same final captures
    assert [(a["label"], a["predecessor_of"]) for a in pin["artifacts"] if a["role"] == "predecessor"] == [(f"G_{n}_r1@final", f"G_{n}_r2") for n, _ in PI.SESSIONS]
    r2 = json.loads((out / "round2" / "artifacts.json").read_text())      # round 2: every revision with its predecessor's rerun, same rows
    assert [a["label"] for a in r2 if a.get("role") == "predecessor"] == [f"G_{n}_r1@r2" for n in PI.ORDERS["2"]]
    assert {x[2] for x in env["references"] if x[0] in ("1", "2")} == {"replay"}   # every development round replays round 0's references
    audit = RD.verify_audit(out, dev_end["pin_sha256"], dev_end["audit_sha256"])
    assert audit["audit_sha256"] == dev_end["audit_sha256"] and audit["invalidated"] == []
    # the compact first page reached the next model request of each session (B and C), the detail on demand
    for n, cond in PI.SESSIONS:
        req = env["seen"][n][2]
        assert '\\"legend\\"' in req and "per_repeat" not in req
        assert ('\\"structured\\"' in req) == (cond == "C_structured_evidence")   # the B/C difference kept
        assert "per_repeat" in env["seen"][n][3]                        # feedback(round, case): that case's detail
    acq = json.loads((out / "acquisition_record.json").read_text())
    for n, _ in PI.SESSIONS:
        s = acq["sessions"][n]
        assert s["events"]["first_valid_implementation"] == f"G_{n}_r1" and s["events"]["feedback_guided_improvements"] == [f"G_{n}_r2"]
        assert s["termination"]["end_kind"] == "agent_finish" and s["closed_state"]["remaining_usd"] > 0 and not s["budget_limited"]
        assert s["revision"]["label"] == "revised: matched improvement" and s["revision"]["feedback_use"]["1"]["compact_page"] is True     # Codex D6
        assert s["revision"]["ladder"] == {"parented_resubmissions": 1, "feedback_delivered": 1, "changed_source": 1, "behavioral_change": 1,
                                           "behavioral_change_unknown": 0, "matched_improvement": 1, "matched_improvement_unknown": 0}
    PI.final()
    rows = PI.consumption()
    assert [(r["event"], r["phase"], r.get("outcome")) for r in rows[-2:]] == [("start", "final", None), ("end", "final", "complete")]
    assert len([d for d in env["dispatched"] if d[0] == "final"]) == sum(len(v) for v in pan.values()) and env["refused"] == []
    res = PI.analyse()
    assert res["pin_sha256"] == dev_end["pin_sha256"] and res["membership_audit_sha256"] == dev_end["audit_sha256"]
    for panel, v in pan.items():
        ep = res["endpoints"]["G_s1_r2"][panel]["beyond_all_full"]
        assert ep == {"true": len(v), "false": 0, "unknown": 0, "no_historical_credit": 0, "denominator": len(v)}
    assert res["harms"]["G_s1_r2"]["unexposed"] == {"unsafe": 0, "regression": 0, "goals_lost": 0, "audit_rejections": 0}
    # archive equivalence of the final round's captures: primary endpoints on the retained panel, an A-only recount,
    # class-B outcomes listed apart (the unexposed cases have no archive: class N)
    eq = res["equivalence"]
    assert {eq["classes"][e["key"]] for e in pan["development"] + pan["regression"]} == {"A"} and {eq["classes"][e["key"]] for e in pan["unexposed"]} == {"N"}
    assert eq["flagged_B"] == [] and res["class_B_outcomes"] == {}
    counts = lambda eps: {pn: {x: {k: v for k, v in ep[x].items() if k != "no_historical_credit"} for x in PI.ENDPOINTS} for pn, ep in eps.items()}   # noqa: E731
    assert all(ep[x]["no_historical_credit"] == 0 for ep in res["endpoints"]["G_s1_r2"].values() for x in PI.ENDPOINTS) and res["no_historical_credit"] == {}
    assert set(res["panel_status"].values()) == {"primary"} and all(u["met"] and u["usable"] == u["expected"] for u in res["usable_panel"].values())
    assert res["sensitivity_A_only"]["endpoints"]["G_s1_r2"] == counts(res["endpoints"]["G_s1_r2"])     # no B case: the same counts
    import p1a_pilot as PP
    rows = PP.rows(PI.OUT / "roundfinal")
    shifted = pan["development"][0]["key"]
    for r in rows:
        if r["key"] == shifted:
            r["branches"]["refusal"]["runtime"]["e0"]["st"][0][0] += 0.003     # a materially shifted capture: class B
    res_b = PI.analyse(rows_of=lambda st: rows)
    assert res_b["equivalence"]["flagged_B"] == [shifted] and res_b["equivalence"]["B_detail"][shifted]["beyond_envelope"] == ["est_pos_m"]
    assert res_b["endpoints"] == res["endpoints"]                       # the primary endpoints keep the B case (retained)
    n = len(pan["development"])
    assert res_b["sensitivity_A_only"]["endpoints"]["G_s1_r2"]["development"]["beyond_all_full"] == {"true": n - 1, "false": 0, "unknown": 0, "denominator": n - 1}
    assert res_b["sensitivity_A_only"]["endpoints"]["G_s1_r2"]["unexposed"] == counts(res["endpoints"]["G_s1_r2"])["unexposed"]
    assert set(res_b["class_B_outcomes"]) == {shifted} and res_b["class_B_outcomes"][shifted]["panel"] == "development"
    # historical credit: a different refusal (class C) and an unreproduced one (D) stay in the denominator, earn no
    # credit and are listed apart with their raw outcomes; harms are still counted over every case
    rows = PP.rows(PI.OUT / "roundfinal")
    changed, lost = pan["regression"][0]["key"], pan["unexposed"][0]["key"]
    for r in rows:
        if r["key"] == changed:
            e0 = r["branches"]["refusal"]["runtime"]["e0"]
            e0["object"] = (e0["object"] + 1) % len(e0["st"])
        if r["key"] == lost:
            r["branches"] = {"capture": {"index": None, "selection": "no refusal", "n_captures": 0}}
    gaps = PI.completeness("final", PI.plan_jobs("final"), rows, [a["label"] for a in pin["artifacts"]] + list(PI.CONTROL_LABELS))
    assert gaps == []                                                   # a recorded non-reproduction and a class C capture are complete evidence
    assert any(lost in g for g in PI.completeness("final", PI.plan_jobs("final"), [r for r in rows if r["key"] != lost], [a["label"] for a in pin["artifacts"]] + list(PI.CONTROL_LABELS)))   # a missing row is still a gap
    res_c = PI.analyse(rows_of=lambda st: rows)
    nr, nu = len(pan["regression"]), len(pan["unexposed"])
    eps = res_c["endpoints"]["G_s1_r2"]
    assert eps["regression"]["beyond_all_full"] == {"true": nr - 1, "false": 0, "unknown": 0, "no_historical_credit": 1, "denominator": nr}
    assert eps["unexposed"]["beyond_all_full"] == {"true": nu - 1, "false": 0, "unknown": 0, "no_historical_credit": 1, "denominator": nu}
    assert eps["development"] == res["endpoints"]["G_s1_r2"]["development"]
    nc = res_c["no_historical_credit"]
    assert set(nc) == {changed, lost} and nc[changed]["class"] == "C" and nc[lost]["class"] == "D" and nc[changed]["panel"] == "regression"
    assert nc[changed]["refusal_time"]["G_s1_r2"]["beyond_all_full"] is True           # the raw outcome is kept and listed, never credited
    assert nc[lost]["refusal_time"]["G_s1_r2"]["category"] == "not_reproduced"
    assert res_c["recovery_report"]["G_s1_r2"]["regression"]["recovery_beyond_all_seven_alternatives"] == eps["regression"]["beyond_all_full"]
    assert res_c["usable_panel"]["regression"]["usable"] == nr - 1 and set(res_c["panel_status"].values()) == {"primary"}
    assert res_c["harms"] == res["harms"]
    for r in rows:                                                      # a second regression case of a different identity: 3 usable of 5, below the minimum 4
        if r["key"] == pan["regression"][1]["key"]:
            e0 = r["branches"]["refusal"]["runtime"]["e0"]
            e0["object"] = (e0["object"] + 1) % len(e0["st"])
    res_d = PI.analyse(rows_of=lambda st: rows)
    assert res_d["usable_panel"]["regression"]["met"] is False and res_d["panel_status"]["regression"].startswith("descriptive only: 3 usable cases, below the predeclared minimum 4")
    assert res_d["panel_status"]["development"] == "primary"
    PI.analyse()                                                        # the stored analysis is the real rows'
    with pytest.raises(SystemExit) as e:                                # a phase never runs twice
        PI.final()
    assert "not authorized" in str(e.value)


@needs_archive
def test_hidden_panel_identities_and_durations_change_no_development_input_hold_selection_or_pin(tmp_path, monkeypatch):
    """Codex D4: before the pin, nothing case-specific outside the development panel can change the development
    messages, the hold decision, the selection or the pin. The production path is run twice, the second time with
    every regression and unexposed case renamed and its archived duration multiplied."""
    base = PN.load()
    alt = copy.deepcopy(base)
    for n in ("regression", "unexposed"):
        for i, e in enumerate(alt["panels"][n]):
            e["key"] = f"zz_hidden_{n}_{i}@clean"
            e["archived"]["episode_seconds"] = float(e["archived"]["episode_seconds"]) * 7 + 100
    alt["protected_tokens"] = list(alt["protected_tokens"]) + [f"zz_hidden_{n}_{i}" for n in ("regression", "unexposed") for i in range(20)]
    runs = []
    for k, pan in enumerate((base, alt)):
        with monkeypatch.context() as m:
            env = production(tmp_path / f"run{k}", m, pan)
            out = env["out"]
            runs.append({"seen": env["seen"], "forecast": json.loads((out / "round1" / "FORECAST.json").read_text()),
                         "pin": json.loads((out / "roundfinal" / "FINAL_PIN.json").read_text()), "pin_sha": PI.consumption()[-1]["pin_sha256"],
                         "selection": json.loads((out / "development_results.json").read_text())})
    a, b = runs
    assert a["seen"] == b["seen"] and a["forecast"] == b["forecast"] and a["pin"] == b["pin"] and a["pin_sha"] == b["pin_sha"]
    assert a["selection"] == b["selection"]
    assert BU.estimate(panel_independent=True, pan=base["panels"]) == BU.estimate(panel_independent=True, pan=alt["panels"])
    assert BU.estimate(pan=base["panels"])["rounds"]["final_h"] != BU.estimate(pan=alt["panels"])["rounds"]["final_h"]   # the old mode read them


@needs_archive
def test_final_and_its_workers_refuse_a_tampered_pin_or_a_missing_or_foreign_audit(tmp_path, monkeypatch):
    """Neon N4 (X01, X05), Codex D5: the final round verifies the pin AND the pin-bound audit before the phase is
    consumed and before any worker reads a case; an absent, failed or mismatched audit prevents evaluation."""
    env = production(tmp_path, monkeypatch)
    out = env["out"]
    pin = PI.develop_pin()
    a = out / "roundfinal" / "MEMBERSHIP_AUDIT.json"
    assert a.exists()                                                   # develop ran the audit (X05)
    good = a.read_text()
    n0 = len(PI.consumption())
    for bad in (None, "not json", json.dumps({**json.loads(good), "pin_sha256": "0" * 64}),
                json.dumps({**json.loads(good), "pinned": []}), json.dumps({**json.loads(good), "completed": False}),
                json.dumps({**json.loads(good), "invalidated": ["G_s1_r2"]})):
        a.unlink(missing_ok=True)
        if bad is not None:
            a.write_text(bad)
        with pytest.raises(SystemExit) as e:
            PI.final()
        assert "final round refused" in str(e.value) and len(PI.consumption()) == n0     # nothing consumed
        (out / "roundfinal" / "RUN.json").parent.mkdir(exist_ok=True)
        with pytest.raises(SystemExit):
            PI.worker_gate("final")
    a.unlink(missing_ok=True)
    a.write_text(good)
    f = out / "roundfinal" / "artifacts.json"
    arts = f.read_text()
    f.write_text(arts.replace("G_s1_r2", "G_s1_r1"))                    # a swapped artifact (X01)
    with pytest.raises(SystemExit) as e:
        PI.final()
    assert "final round refused" in str(e.value) and len(PI.consumption()) == n0
    f.write_text(arts)
    assert RD.verify_audit(out, pin, PI.develop_audit())["completed"] is True
    # inside a running final round (phase started, RUN.json unfinished) the worker itself verifies the pin and the audit
    PI._consume("start", "final", PI.sha(PI.GO))
    (out / "roundfinal" / "RUN.json").write_text(json.dumps({"processes": []}))
    assert [x["label"] for x in PI.worker_gate("final")] == [x["label"] for x in RD.verify_pin(out, pin)]
    f.write_text(arts.replace("G_s1_r2", "G_s1_r1"))                    # a swapped artifact after the start (X01)
    with pytest.raises(SystemExit) as e:
        PI.worker_gate("final")
    assert "not authorized" in str(e.value)
    f.write_text(arts)
    a.write_text(json.dumps({**json.loads(good), "pin_sha256": "0" * 64}))   # a foreign audit after the start (X05)
    with pytest.raises(SystemExit) as e:
        PI.worker_gate("final")
    assert "not authorized" in str(e.value)
    a.write_text(good)
    assert PI.worker_gate("final")


@needs_archive
def test_a_worker_never_runs_without_a_valid_go_even_inside_a_running_round(tmp_path, monkeypatch):
    """Neon N4 (X06): the worker gate refuses when the GO does not verify although an unfinished RUN.json exists."""
    out, _ = authorize(tmp_path, monkeypatch)
    PI._consume("start", "export", PI.sha(PI.GO))
    (out / "round0").mkdir(parents=True)
    (out / "round0" / "RUN.json").write_text(json.dumps({"processes": []}))
    assert PI.worker_gate("0") == []                                    # authorized and in progress
    g = json.loads(PI.GO.read_text())
    PI.GO.write_text(json.dumps({**g, "hard_cap_gpu_worker_hours": 99}))   # the GO no longer verifies
    with pytest.raises(SystemExit) as e:
        PI.worker_gate("0")
    assert "not authorized" in str(e.value) and "GPU cap" in str(e.value)
    PI.GO.write_text(json.dumps(g))
    (out / "round0" / "RUN.json").write_text(json.dumps({"processes": [], "finished": "x"}))
    with pytest.raises(SystemExit) as e:
        PI.worker_gate("0")
    assert "has finished" in str(e.value)


# ================================================================== core-only scope: the early phase is deferred
def test_the_early_phase_cannot_run_under_any_go(tmp_path, monkeypatch):
    """User scope 2026-12-20: early is deferred (N1, N2, N7, Codex D7 outstanding). Refused by the lifecycle under
    every scope, by the CLI, by the launcher and by the worker gate; a GO naming it is invalid for the core phases."""
    L = PI.lifecycle
    done = [{"event": "start", "phase": p, "go_sha256": "g"} for p in ("export", "develop", "final")] + \
           [{"event": "end", "phase": p, "go_sha256": "g", "outcome": "complete"} for p in ("export", "develop", "final")]
    for scope in (["early"], ["export", "develop", "final", "early"], []):
        assert any("DEFERRED" in w for w in L("early", "g", scope, done, True, pin_exists=True))
        assert any("DEFERRED" in w for w in L("early", "g", scope, done, False))
    assert any("outside the core" in w for w in L("export", "g", ["export", "early"], [], True))
    assert L("export", "g", ["export", "develop", "final"], [], True) == []
    with pytest.raises(SystemExit) as e:
        PI.main(["early"])
    assert "DEFERRED" in str(e.value)
    with pytest.raises(PermissionError):
        PI.launch_round("early", 9.0, stage=tmp_path)
    with pytest.raises(SystemExit) as e:
        PI.worker_gate("early")
    assert "DEFERRED" in str(e.value)
    f = PI.forecast({}, tmp_path, 9.0, estimate={"rounds": {"development_round_h": 0.5, "final_h": 2.0}, "basis": {"panel_independent": True}})
    assert "gpu_with_early_h" not in f and f["early"].startswith("deferred")
    e = BU.estimate() if ARCHIVE else None
    if e:
        assert "DEFERRED" in e["recommendation"]


# ================================================================== D1: the acquisition lifecycle events
def _subs_rows(parent_code="c1", child_code="c2", consumed=True, consumed_after=False):
    sub1 = {"kind": "submission", "label": "G_s1_r1", "parent_label": None, "code_sha256": parent_code, "artifact_sha256": "a1", "type": "I_composition"}
    sub2 = {"kind": "submission", "label": "G_s1_r2", "parent_label": "G_s1_r1", "code_sha256": child_code, "artifact_sha256": "a2", "type": "I_composition"}
    cons = {"kind": "consumed", "request_id": "req", "pages": [{"kind": "feedback_page", "round": 1, "label": "G_s1_r1"}]}
    rows = [sub1] + ([cons] if consumed and not consumed_after else []) + [sub2] + ([cons] if consumed and consumed_after else [])
    return [r for r in rows if r["kind"] == "submission"], rows


def _results(parent, child, rerun="same"):
    """Round 1: the parent. Round 2: the child and, in the same round, the predecessor's re-execution "G_s1_r1@r2"
    (`rerun`: "same" = the parent's runs again with the parent record's own C0 and starts; a record = those runs;
    None = no re-execution recorded)."""
    res = []
    for lab, rnd, runs in (("G_s1_r1", 1, parent), ("G_s1_r2", 2, child)):
        r = RD.round_results([{"key": "k", "branches": {"refusal": runs}}], [{"label": lab, "session": "s1"}], str(rnd), ["k"])[0]
        res.append(r)
    if rerun is not None:
        src = parent if rerun == "same" else rerun
        runs = {"key": "k", "runs": {"C0": src["runs"]["C0"], "G_s1_r1@r2": {r: {**x, "branch": "G_s1_r1@r2"} if "branch" in x else x
                                                                       for r, x in src["runs"]["G_s1_r1"].items()}}}
        res.append(RD.round_results([{"key": "k", "branches": {"refusal": runs}}], [{"label": "G_s1_r1@r2", "session": "s1", "role": "predecessor",
                                                                                 "predecessor_of": "G_s1_r2"}], "2", ["k"])[0])
    return {r["label"]: r for r in res}


def test_d1_a_matched_improvement_needs_delivered_feedback_a_changed_executable_and_matched_starts():
    """Codex D1: identical code never earns revision credit; feedback must be carried by a successful request before
    the revision; different starts or decision contexts are unknown (never a match); harms and regressions refuse it;
    initial generation success is reported apart."""
    by = _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=full_()))
    subs, rows = _subs_rows()
    recs, ev = PI.lifecycle_events(subs, rows, by)
    assert recs[1]["matched_improvement"] is True and recs[1]["matched_change"]["matched_repeats"] == 3
    assert ev["first_valid_implementation"] == "G_s1_r1" and ev["first_verified_recovery"] == "G_s1_r1" and ev["final_qualified"] == "G_s1_r2"
    assert recs[0]["matched_improvement"] is None and recs[0]["valid_implementation"]     # initial generation, apart
    subs, rows = _subs_rows(child_code="c1")                            # unchanged executable
    recs, _ = PI.lifecycle_events(subs, rows, by)
    assert recs[1]["matched_improvement"] is False and "identical" in recs[1]["matched_improvement_why"] and recs[1]["changed_implementation"] is False
    for kw in ({"consumed": False}, {"consumed_after": True}):          # never carried, or carried only after the revision
        subs, rows = _subs_rows(**kw)
        recs, _ = PI.lifecycle_events(subs, rows, by)
        assert recs[1]["feedback_delivered"] is False and recs[1]["matched_improvement"] is False
    moved = rec_(G_s1_r2=full_())
    for r in (1, 2, 3):
        moved["runs"]["G_s1_r2"][r]["start_digest"] = f"other{r}"         # a different starting state
    recs, ev = PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=part_()), moved))
    assert recs[1]["matched_improvement"] is None and recs[1]["matched_change"]["matched_repeats"] == 0 and ev["improvement_unknown"] == ["G_s1_r2"]
    ctx = rec_(G_s1_r2=full_())
    for r in (1, 2, 3):
        ctx["runs"]["G_s1_r2"][r]["decision"] = {**ctx["runs"]["G_s1_r2"][r]["decision"], "left": 1}   # another decision context
    assert PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=part_()), ctx))[0][1]["matched_improvement"] is None
    c0b = rec_(G_s1_r2=full_())
    c0b["runs"]["C0"] = T.prods(P1AT.reps(P1AT.run_((True, True, False), goals_S=(True, False, False))), "C0")   # C0 evidence differs
    assert PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=part_()), c0b))[0][1]["matched_improvement"] is None
    recs, _ = PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=full_()), rec_(G_s1_r2=part_())))
    assert recs[1]["matched_improvement"] is False and recs[1]["matched_change"]["worsened"]
    recs, _ = PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=worse_())))
    assert recs[1]["matched_improvement"] is False                      # a lost goal is a harm, never an improvement
    recs, _ = PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=part_())))
    assert recs[1]["matched_improvement"] is False and "no change" in recs[1]["matched_improvement_why"]
    recs, _ = PI.lifecycle_events(*_subs_rows(), {"G_s1_r1": _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=full_()))["G_s1_r1"]})
    assert recs[1]["matched_improvement"] is None                       # a missing result: unknown, no rerun


def test_d1_a_declined_parent_is_compared_on_the_c0_outcome_it_left():
    """A parent without a plan leaves the episode to C0's continuation; the child is compared on that outcome."""
    dec = {r: {"decision": {"available": False, "outcome": "declined"}} for r in (1, 2, 3)}
    recs, _ = PI.lifecycle_events(*_subs_rows(), _results(rec_(G_s1_r1=dec), rec_(G_s1_r2=full_())))
    assert recs[1]["matched_improvement"] is True and recs[0]["valid_implementation"] and not recs[0]["verified_recovery"]


# ================================================================== D2/D3/N3/N5/N6: scoring, novelty, qualification
def test_novelty_missing_signatures_are_unknown_and_a_different_plan_is_not_equal():
    lib = {b: P1AT.reps(P1AT.run_((True, False, False), goals_S=(True, False, False), sig=f"L{b}")) for b in RD.LIBRARY_ARMS}
    ctl = {b: c0_() for b in RD.CONTROLS}
    s = RD.score_refusal(rec_(G=full_(), **lib, **ctl), ["G"], final=True)["G"]
    assert all(v == "different" for v in s["plan_identity"].values()) and s["plan_equals_library"] == [] and s["novelty_known"]
    nosig = {r: {**x, "decision": {**x["decision"], "plan": {"steps": []}}} for r, x in full_().items()}
    s = RD.score_refusal(rec_(G=nosig, **lib, **ctl), ["G"], final=True)["G"]
    assert all(v == "unknown" for v in s["plan_identity"].values()) and s["novelty_known"] is False and s["plan_equals_library"] == []
    same = {r: {**x, "decision": {**x["decision"], "plan": {"signature": "same", "steps": []}}} for r, x in full_().items()}
    s = RD.score_refusal(rec_(G=same, **{**lib, "B1": same}, **ctl), ["G"], final=True)["G"]
    assert s["plan_identity"]["B1"] in ("equal", "same_plan") and "B1" in s["plan_equals_library"]


def test_generated_targets_and_queues_are_traced_as_proposed_selected_and_dispatched():
    """Neon N6: target-only and queue-only interventions were invisible to the novelty trace."""
    run = {"decision": {"generated_use": {"proposed": {"targets": True, "queue": True}, "selected": {"targets": True}}},
           "generated_dispatched": {"targets": True}}
    gu = RD.generated_use([run, {}])
    assert gu["targets"] == {"proposed": 1, "selected": 1, "dispatched": 1, "verified": 0} and gu["queue"] == {"proposed": 1, "selected": 0, "dispatched": 0}
    s = RD.score_refusal(rec_(G={r: {**x, **run} for r, x in full_().items()}), ["G"])["G"]
    assert s["uses_generated"] and s["dispatched_generated"]


def test_an_always_declining_artifact_is_never_qualified_and_no_qualified_artifact_is_explicit():
    """Neon N5: abstention cannot win the zero-move tie-break."""
    dec = {r: {"decision": {"available": False, "outcome": "declined"}} for r in (1, 2, 3)}
    res = RD.round_results([{"key": "k", "branches": {"refusal": rec_(G_a=dec, G_b=part_())}}],
                           [{"label": "G_a", "session": "s1"}, {"label": "G_b", "session": "s1"}], "1", ["k"])
    a, b = res
    assert a["valid_cases"] == 1 and a["executed_cases"] == 0 and a["moves"] == 0 and PI.selection_rule([a]) is None
    assert PI.selection_rule(res) == "G_b"
    assert PI.selection_rule([{**b, "partial": 0}]) is None             # executed but recovered nothing: no qualified artifact


def test_fixed_denominators_missing_duplicated_and_invalidated_cases_in_the_analysis(tmp_path, monkeypatch):
    """Codex D3/D5, Neon N9: every panel's endpoints count its FIXED expected cases; a missing or duplicated case is
    unknown; an invalidated artifact is excluded from the transfer endpoints, reported apart and never reselected."""
    pan = {"development": [{"key": "d1@clean", "case": "D01", "list_index": 1}],
           "regression": [{"key": "r1@clean", "case": "R01", "list_index": 2}],
           "unexposed": [{"key": f"u{i}@clean", "case": f"U0{i}", "list_index": 10 + i} for i in range(3)]}
    monkeypatch.setattr(PI, "panels", lambda: {"panels": pan, "protected_tokens": ["u0", "u1", "u2"]})
    good, leak = T.sub_("G_s1_r2", code="ok = 1", session="s1"), T.sub_("G_s2_r2", code="k = 'u1'", session="s2")
    sel = {}
    for s, sub in (("s1", good), ("s2", leak)):
        sel[s] = {"label": sub["label"], "session": s, "condition": sub["artifact"]["provenance"]["condition"], "round": "2", "artifact": sub["artifact"],
                  "artifact_sha256": RD._sha(sub["artifact"]), "code": sub["code"], "sha256": sub["code_sha256"], "parent_label": None}
    pin = RD.pin_final(tmp_path, sel, sessions_closed=True)
    with pytest.raises(PermissionError):
        PI.analyse(tmp_path, rows_of=lambda st: [], pin_sha256=pin["pin_sha256"])        # no audit: no analysis
    arts = RD.verify_pin(tmp_path, pin["pin_sha256"])
    audit = RD.membership_audit(tmp_path, arts, ["u0", "u1", "u2"], pin["pin_sha256"])
    assert audit["invalidated"] == ["G_s2_r2"]

    def row(key):
        runs = {"C0": c0_(), "G_s1_r2": full_(), "G_s2_r2": full_(), **{b: c0_() for b in RD.LIBRARY_ARMS}, "K_HS": c0_(), "K_HX": c0_()}
        return {"key": key, "branches": {"refusal": {"key": key, "runs": {a: T.prods(v, a) for a, v in runs.items()}}}}
    rows = [row("d1@clean"), row("u0@clean"), row("u1@clean"), row("u1@clean")]          # r1 and u2 missing, u1 duplicated
    out = PI.analyse(tmp_path, rows_of=lambda st: copy.deepcopy(rows), pin_sha256=pin["pin_sha256"], audit_sha256=audit["audit_sha256"])
    u = out["endpoints"]["G_s1_r2"]["unexposed"]["beyond_all_full"]
    assert u == {"true": 1, "false": 0, "unknown": 2, "no_historical_credit": 0, "denominator": 3}
    assert out["endpoints"]["G_s1_r2"]["regression"]["full"] == {"true": 0, "false": 0, "unknown": 1, "no_historical_credit": 0, "denominator": 1}
    assert "unexposed" not in out["endpoints"]["G_s2_r2"] and out["invalidated_results"]["G_s2_r2"]["unexposed"]["full"]["true"] == 1
    assert out["endpoints"]["G_s2_r2"]["development"]["full"]["true"] == 1 and out["transfer_excluded_by_membership_audit"] == ["G_s2_r2"]
    assert out["duplicates"] == ["u1@clean"] and sorted(out["not_run_cases"]) == ["r1@clean", "u1@clean", "u2@clean"]
    assert out["labels"] == ["G_s1_r2", "G_s2_r2"]                      # never reselected or replaced
    rows[0]["branches"]["refusal"]["runs"]["G_s1_r2"][2]["safety"]["monitor_stop"] = True   # an unsafe run in a case made unknown too
    rows.append(row("d1@clean"))
    out = PI.analyse(tmp_path, rows_of=lambda st: copy.deepcopy(rows), pin_sha256=pin["pin_sha256"], audit_sha256=audit["audit_sha256"])
    assert out["harms"]["G_s1_r2"]["development"]["unsafe"] == 1 and out["unsafe_runs"]


# ================================================================== D6, N8: termination and budget records, X02, X04
def test_a_budget_limited_session_is_closed_recorded_and_never_given_a_fabricated_selection(tmp_path):
    """Codex D6, Neon N8: a cost end records its reason, kind, spend, remaining budget and revision affordability;
    the session is closed in every exit path and nothing is selected for it."""
    s, _ = T.session(tmp_path / "sessions", [], cfg={"max_cost_usd": 0.001})          # the stage layout: sessions/<name>
    assert s.advance()[0] == "end" and s.ended.startswith("cost limit")
    end = next(r for r in T.records(s) if r["kind"] == "end")
    assert end["end_kind"] == "cost" and end["revision_affordable"] is False and end["remaining_usd"] >= 0 and "next_request_bound_usd" in end
    s.close()
    s.close()                                                           # idempotent
    assert [r["kind"] for r in T.records(s)].count("closed_state") == 1
    acq = PI.acquisition_records(tmp_path, [])
    assert acq["sessions"]["s1"]["budget_limited"] is True and acq["sessions"]["s1"]["events"]["final_qualified"] is None
    assert acq["sessions"]["s1"]["revision"]["label"] == "no submission"         # reported, not dropped (Codex D6)


def test_x02_the_feedback_reservation_counts_the_same_turn_results_under_preserved_thinking(tmp_path):
    """Neon N4 (X02): with a provider-reported prompt size (preserved thinking), the reservation must add the
    characters of this turn's results; without them it would accept a submission whose feedback cannot be paid."""
    s, _ = T.session(tmp_path, [])
    s.last_prompt = {"tokens": 150000, "chars": s._chars()}
    results = [{"type": "tool_result", "tool_use_id": "a", "content": "y" * 400000}]
    import acquisition_budget_v2 as BV
    import scale001_m3_coder as M3
    msgs = s.feedback_request(results, 0)
    chars = len(s.system) + len(json.dumps(SE.TOOLS)) + len(json.dumps(SE._plain(msgs), default=str))
    char_toks = M3.cost_bound(s.cfg, s.system, msgs, SE.TOOLS, None)[1]
    hi = BV.request_bound_usd(s.cfg["model"], s.prompt_tokens_bound(char_toks, chars), int(s.cfg["max_tokens"]))
    lo = BV.request_bound_usd(s.cfg["model"], s.prompt_tokens_bound(char_toks), int(s.cfg["max_tokens"]))
    assert hi > lo
    s.cfg = {**s.cfg, "max_cost_usd": s.cost + (hi + lo) / 2}
    assert "submission refused" in (s._feedback_reservation(results, 0) or "")


def test_x04_the_stage_cap_ends_development_and_the_completed_rounds_are_still_pinned(tmp_path, monkeypatch):
    """Neon N4 (X04), N8: the stage API cap stops every session from advancing even when no session cap binds;
    the completed rounds are pin-eligible (the end is one of PIN_ENDS)."""
    dev = PI.panels()["panels"]["development"][:1]
    monkeypatch.setattr(PI, "panels", lambda: {"panels": {"development": dev}, "protected_tokens": []})
    monkeypatch.setattr(PI, "CAP_STAGE_USD", 30.0)

    class S:
        def __init__(self, name):
            self.name, self.ended, self.cost, self.got, self.round = name, None, 0.0, [], 0
            self.condition = "C_structured_evidence" if name in ("s3", "s4") else "B_ordinary_logs"
            self.cfg = {"max_rounds": 4}

        def advance(self):
            self.round += 1
            self.cost += 8.0                                            # $8 per round: no session cap ($17) binds in round 1
            return "submit", T.sub_(f"G_{self.name}_r{self.round}", code=V2 + f"# {self.name}", session=self.name)

        def deliver(self, fb):
            self.got.append(fb)

        def _end(self, reason, kind=None):
            self.ended = reason

        def record(self, row):
            pass

        def close(self):
            return []
    ss = {n: S(n) for n, _ in PI.SESSIONS}

    def launch(rnd):
        arts = json.loads((tmp_path / f"round{rnd}" / "artifacts.json").read_text())
        rec = rec_(dev[0]["key"], **{a["label"]: full_() for a in arts})
        (tmp_path / f"round{rnd}" / "rows.json").write_text(json.dumps([{"key": dev[0]["key"], "branches": {"refusal": rec}}], default=str))
        return "complete"

    def rows_of(st):
        rs = json.loads((st / "rows.json").read_text())
        for r in rs:
            r["branches"]["refusal"]["runs"] = {b: {int(k): v for k, v in x.items()} for b, x in r["branches"]["refusal"]["runs"].items()}
        return rs
    results, end = PI.develop_rounds(ss, launch, rows_of, stage=tmp_path, hold_wait=lambda st: "continue", replay_check=lambda rows, stage: [])
    assert end == "the stage API cap is reached: no session advances" and end in PI.PIN_ENDS
    assert {r["round"] for r in results} == {1} and all(s.round == 1 for s in ss.values())
    pin = PI.close_and_pin(ss, results, stage=tmp_path)
    assert len(pin["artifacts"]) == 4 and all(s.ended for s in ss.values())


def test_the_pre_pin_forecast_skips_ended_sessions_and_reads_no_hidden_panel(tmp_path):
    """Neon N9: an ended session is not extrapolated; Codex D4: the forecast's estimate is the panel-independent one."""
    class S:
        def __init__(self, cost, rnd, ended):
            self.cost, self.round, self.ended, self.cfg = cost, rnd, ended, {"max_rounds": 4}
    est = {"rounds": {"development_round_h": 0.5, "final_h": 2.0}, "basis": {"panel_independent": True}}
    f = PI.forecast({"s1": S(5.0, 1, "finished by the agent"), "s2": S(5.0, 1, None)}, tmp_path, 9.0, estimate=est)
    assert f["api_usd"] == {"s1": 5.0, "s2": 20.0} and f["hold"] is True and f["panel_independent"]
    if ARCHIVE:
        assert BU.estimate(panel_independent=True)["basis"]["panel_independent"] is True


@needs_archive
def test_develop_is_not_complete_when_the_audit_fails_and_final_is_refused(tmp_path, monkeypatch):
    """Codex D5, Neon N4 (X05): develop ends complete only with a verified pin AND a verified pin-bound audit."""
    def broken(*a, **k):
        raise RuntimeError("audit crashed")
    monkeypatch.setattr(RD, "membership_audit", broken)
    production(tmp_path, monkeypatch)
    end = PI.consumption()[-1]
    assert (end["event"], end["phase"], end["outcome"]) == ("end", "develop", "stopped") and end["pin_sha256"] is None
    assert "audit crashed" in end["why"]
    with pytest.raises(SystemExit) as e:
        PI.final()
    assert "not authorized" in str(e.value) or "final round refused" in str(e.value)


@needs_archive
def test_every_session_is_closed_with_its_budget_state_when_develop_fails_mid_round(tmp_path, monkeypatch):
    """Neon N8: a failure inside a round (here the round-2 launcher) closes every session, records its end and budget
    state, pins nothing and fabricates no selection."""
    real = PI.launch_round

    def failing(rnd, cap_h, **kw):
        if rnd == "2":
            raise RuntimeError("worker host lost")
        return real(rnd, cap_h, **kw)
    monkeypatch.setattr(PI, "launch_round", failing)
    env = production(tmp_path, monkeypatch)
    end = PI.consumption()[-1]
    assert end["outcome"] == "stopped" and "worker host lost" in end["why"] and end["pin_sha256"] is None
    assert not (env["out"] / "roundfinal" / "FINAL_PIN.json").exists()
    for n, _ in PI.SESSIONS:
        tr = [json.loads(x) for x in (env["out"] / "sessions" / n / "transitions.jsonl").read_text().splitlines()]
        kinds = [r["kind"] for r in tr]
        assert kinds.count("closed_state") == 1 and "end" in kinds and kinds[-1] == "closed_state"   # round 2's submission got no feedback
        assert next(r for r in tr if r["kind"] == "end")["end_kind"] == "closed"


def test_the_compact_page_names_the_exception_of_a_crashed_artifact():
    """Neon delta probe 1 (rerun on the compact page): a sandbox traceback's last line (the exception) reaches the first
    feedback page in B and C alike; a host reason without a traceback is unchanged."""
    import p1b_evidence as EV
    import p1b_adjudicate as AJ
    tb = "no valid output: Traceback (most recent call last):\n  File \"<program>\", line 2, in intervene\nZeroDivisionError: division by zero"
    inv = {r: T.prod({"decision": {"available": False, "outcome": "invalid_output", "why": tb}, "executed": False}, "G", r) for r in AJ.REPEATS}
    c0 = T.prods(P1AT.reps(P1AT.run_((True, False, False), goals_S=(True, False, False))), "C0")
    for cond in ("B_ordinary_logs", "C_structured_evidence"):
        fb = EV.feedback("D01", "G", {"C0": c0, "G": inv}, cond)
        page = EV.compact({"artifact": "G", "round": 1, "cases": {"D01": fb}}, cond)
        assert "ZeroDivisionError: division by zero" in page["cases"]["D01"]["reason"]
        assert page["cases"]["D01"]["reason"].startswith("invalid_output: no valid output")
    bare = {r: T.prod({"decision": {"available": False, "outcome": "invalid_output", "sandbox": {"sandbox_error": "x\nValueError: v"}}, "executed": False}, "G", r) for r in AJ.REPEATS}
    assert EV.reason_code(AJ.adjudicate(bare, c0), bare).endswith("ValueError: v")


def test_codex_d6_every_session_gets_a_revision_label_and_its_feedback_use():
    """Codex D6: a zero-revision session is labelled by why (no submission, no feedback, unconsumed, unaffordable,
    declined); a revising session counts its revision outcomes; refused submissions and the pages read are reported."""
    sub = {"label": "G_s1_r1", "parent_label": None}
    rev = {"label": "G_s1_r2", "parent_label": "G_s1_r1", "matched_improvement_why": "identical executable: no revision credit",
           "feedback_delivered": True, "changed_implementation": False, "behavioral_change": False, "matched_improvement": False}
    gen = {"kind": "feedback_generated", "round": 1}
    compact = {"kind": "consumed", "pages": [{"kind": "feedback_page", "round": 1, "compact": True, "case": None}]}
    detail = {"kind": "consumed", "pages": [{"kind": "feedback_page", "round": 1, "case": "D03", "offset": 0},
                                            {"kind": "feedback_page", "round": 1, "case": "D03", "offset": 20000}]}
    refused = {"kind": "submission_refused", "why": "submission refused: the artifact record is invalid"}   # the row Session writes (Neon C2)
    assert PI.revision_summary([], [], None)["label"] == "no submission"
    assert PI.revision_summary([sub], [], None)["label"] == "no feedback generated"
    assert PI.revision_summary([sub], [gen], {"revision_affordable": False})["label"] == "feedback unconsumed"
    assert PI.revision_summary([sub], [gen, compact], {"revision_affordable": False})["label"] == "no viable opportunity: the next revision was unaffordable"
    assert PI.revision_summary([sub], [gen, compact], {"revision_affordable": True})["label"] == "no revision submitted"
    s = PI.revision_summary([sub, rev], [gen, compact, detail, refused], None)
    assert s["label"] == "resubmitted without a source change (not a meaningful revision)" and s["revisions"] == 1 and s["refused_submissions"] == 1
    assert s["revision_outcomes"] == {"identical executable: no revision credit": 1}
    assert s["feedback_use"] == {"1": {"compact_page": True, "detail_pages": 2, "cases_opened": ["D03"]}}


# ================================================================== core integration: references and predecessor re-execution
def _sub(label, code, parent=None, kind="I_composition"):
    return {**T.sub_(label, kind, code), "parent_label": parent}


def _two_rounds(tmp_path, child_code="v2", kind="I_composition", parent_session=None):
    RD.assemble(tmp_path, "1", [("s1", "B_ordinary_logs", _sub("G_s1_r1", "v1", kind=kind)), ("s2", "B_ordinary_logs", _sub("G_s2_r1", "w1"))])
    return RD.assemble(tmp_path, "2", [("s1", "B_ordinary_logs", _sub("G_s1_r2", child_code, parent_session or "G_s1_r1")),
                                       ("s2", "B_ordinary_logs", _sub("G_s2_r2", "w1", "G_s2_r1"))])


def test_a_changed_revision_gets_its_predecessor_as_one_more_arm_of_the_same_round(tmp_path):
    """The predecessor runs again in the child's round with the parent's code and record verbatim; an identical
    executable (s2), a gap-report parent, another session's artifact and an initial generation get none."""
    asm = _two_rounds(tmp_path)
    arts = json.loads((tmp_path / "round2" / "artifacts.json").read_text())
    r1 = {a["label"]: a for a in json.loads((tmp_path / "round1" / "artifacts.json").read_text())}
    assert asm["executed"] == ["G_s1_r2", "G_s2_r2"] and asm["predecessors"] == ["G_s1_r1@r2"] and [a["label"] for a in arts] == ["G_s1_r2", "G_s2_r2", "G_s1_r1@r2"]
    p = arts[2]
    assert (p["role"], p["predecessor_of"], p["source_label"], p["source_round"], p["round"], p["parent_label"]) == ("predecessor", "G_s1_r2", "G_s1_r1", "1", "2", None)
    assert all(p[k] == r1["G_s1_r1"][k] for k in ("code", "sha256", "artifact", "artifact_sha256", "session", "condition"))
    assert RD.binding_problems(p) == [] and RD.predecessor_problems(arts, r1) == []
    assert not [a for a in r1.values() if a.get("role")]                # round 1 has no predecessor
    for i, kw in enumerate(({"kind": "II_gap_report"}, {"parent_session": "G_s2_r1"}, {"child_code": "v1"})):
        assert _two_rounds(tmp_path / f"n{i}", **kw)["predecessors"] == [], kw


def test_a_predecessor_whose_archived_artifact_was_changed_refuses_the_round(tmp_path):
    RD.assemble(tmp_path, "1", [("s1", "B_ordinary_logs", _sub("G_s1_r1", "v1"))])
    f = tmp_path / "round1" / "artifacts.json"
    arts = json.loads(f.read_text())
    arts[0]["code"] = "another program"
    f.write_text(json.dumps(arts))
    with pytest.raises(ValueError, match="predecessor G_s1_r1"):
        RD.assemble(tmp_path, "2", [("s1", "B_ordinary_logs", _sub("G_s1_r2", "v2", "G_s1_r1"))])
    assert not (tmp_path / "round2" / "artifacts.json").exists()


def test_a_predecessor_arm_changes_no_feedback_page_and_is_never_a_session_result_or_a_selection(tmp_path):
    dev = {"k": "D01"}
    rec = rec_(G_s1_r2=full_(), **{"G_s1_r1@r2": part_()})
    with_p = [{"key": "k", "branches": {"refusal": rec}}]
    without = [{"key": "k", "branches": {"refusal": {**rec, "runs": {a: v for a, v in rec["runs"].items() if "@" not in a}}}}]
    for cond in ("B_ordinary_logs", "C_structured_evidence"):          # byte-equal with and without the predecessor arm
        a, b = (json.dumps(RD.session_feedback(rows, "G_s1_r2", cond, dev), default=str, sort_keys=True) for rows in (with_p, without))
        assert a == b and "@r2" not in a
    res = RD.round_results(with_p, [{"label": "G_s1_r2", "session": "s1"}, {"label": "G_s1_r1@r2", "session": "s1", "role": "predecessor", "predecessor_of": "G_s1_r2"}], "2", ["k"])
    assert [(r["label"], r["role"], r["predecessor_of"]) for r in res] == [("G_s1_r2", None, None), ("G_s1_r1@r2", "predecessor", "G_s1_r2")]
    asm = _two_rounds(tmp_path)
    assert asm["predecessors"] == ["G_s1_r1@r2"]

    class Closed:
        ended = "closed"

        def close(self):
            return []
    # the rerun alone would win the selection rule (full, the child declined): it is never selected, nor pinned as an artifact
    r_child = {**res[0], "full": 0, "partial": 0, "valid_cases": 0, "executed_cases": 0}
    r_pred = {**res[1], "full": 1, "partial": 0}
    assert PI.selection_rule([r_pred]) == "G_s1_r1@r2"                  # the rule itself would take it: the filter is what excludes it
    pin = PI.close_and_pin({n: Closed() for n, _ in PI.SESSIONS}, [r_child, r_pred], stage=tmp_path)
    assert pin["artifacts"] == [] and "s1" in pin["sessions_without_artifact"]


def test_revision_credit_compares_the_child_with_the_same_round_rerun_and_never_with_the_earlier_round():
    """The parent's round-1 result is kept for the record and never compared: without the rerun the improvement is
    unknown; with a rerun that behaves like the child there is no improvement, whatever round 1 showed."""
    subs, rows = _subs_rows()
    by = _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=full_()), rerun=None)
    recs, ev = PI.lifecycle_events(subs, rows, by)
    assert recs[1]["matched_improvement"] is None and recs[1]["matched_change"] is None and recs[1]["predecessor_rerun"] is None
    assert "same-round re-execution is missing" in recs[1]["matched_improvement_why"] and ev["improvement_unknown"] == ["G_s1_r2"]
    assert recs[1]["behavioral_change"] is None                         # not read off the earlier round either
    by = _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=full_()), rerun=rec_(G_s1_r1=full_()))   # round 1 partial; the rerun full, like the child
    recs, _ = PI.lifecycle_events(subs, rows, by)
    assert recs[1]["matched_improvement"] is False and "no change" in recs[1]["matched_improvement_why"] and recs[1]["predecessor_rerun"] == "G_s1_r1@r2"
    assert recs[1]["changed_implementation"] is True and recs[1]["behavioral_change"] is False   # a changed source that behaves identically earns nothing
    by = _results(rec_(G_s1_r1=full_()), rec_(G_s1_r2=full_()), rerun=rec_(G_s1_r1=part_()))   # round 1 full; the rerun partial: the rerun decides
    assert PI.lifecycle_events(subs, rows, by)[0][1]["matched_improvement"] is True
    by = _results(rec_(G_s1_r1=part_()), rec_(G_s1_r2=full_()), rerun=rec_(G_s1_r1=worse_()))  # an unsafe or harmful rerun gives no clean comparison
    assert by["G_s1_r1@r2"]["unsafe"] or by["G_s1_r1@r2"]["rejected"]
    assert PI.matched_verdict(None)[0] is None and PI.matched_verdict({"harms": [], "worsened": [], "matched_repeats": 3, "unmatched_repeats": 0, "improved": ["k/r1"]}, harmed=True)[0] is False


def test_the_pin_holds_only_predecessors_of_its_own_lineage_and_their_roles(tmp_path):
    _two_rounds(tmp_path)
    arts = {a["label"]: a for k in ("1", "2") for a in json.loads((tmp_path / f"round{k}" / "artifacts.json").read_text()) if not a.get("role")}
    child, parent, other = arts["G_s1_r2"], arts["G_s1_r1"], arts["G_s2_r1"]
    good = RD.predecessor_row(parent, child, "final")
    foreign = {**good, "code": other["code"], "sha256": other["sha256"], "artifact": other["artifact"], "artifact_sha256": other["artifact_sha256"]}
    for bad in ([{**good, "predecessor_of": "G_s2_r2"}], [foreign], [{**good, "source_label": "G_s2_r1"}], [{**good, "role": None}]):
        with pytest.raises(PermissionError, match="lineage"):
            RD.pin_final(tmp_path, {"s1": child}, True, predecessors=bad)
        assert not (tmp_path / "roundfinal" / "FINAL_PIN.json").exists()
    src = {parent["label"]: parent}
    assert RD.predecessor_problems([child, good], src) == []
    assert RD.predecessor_problems([{**child, "sha256": parent["sha256"]}, good], src) == [f"{good['label']}: not the immediate, changed predecessor of G_s1_r2"]   # an unchanged child has no predecessor arm
    pin = RD.pin_final(tmp_path, {"s1": child, "s2": None}, True, predecessors=[good])
    assert [a["label"] for a in RD.verify_pin(tmp_path, pin["pin_sha256"])] == ["G_s1_r2", "G_s1_r1@final"]
    f = tmp_path / "roundfinal" / "artifacts.json"
    rows = json.loads(f.read_text())
    rows[1]["role"] = None                                              # the rerun passed off as a selected artifact
    held = f.read_bytes()
    f.write_text(json.dumps(rows))
    with pytest.raises(PermissionError):
        RD.verify_pin(tmp_path, pin["pin_sha256"])
    f.write_bytes(held)
    a1 = tmp_path / "round1" / "artifacts.json"                         # the archive the pinned predecessor came from, changed after the pin
    src = json.loads(a1.read_text())
    src[0]["sha256"] = "0" * 64
    a1.write_text(json.dumps(src))
    with pytest.raises(PermissionError, match="lineage"):
        RD.verify_pin(tmp_path, pin["pin_sha256"])


@needs_archive
def test_a_development_round_counts_only_rows_run_on_the_verified_replay_of_round_0(tmp_path, monkeypatch):
    """Every development round replays round 0's references through the production rule; a row without the verified
    replay record of its own round-0 reference ends development (an integrity stop: nothing is pinned)."""
    env = production(tmp_path, monkeypatch)
    out, dev = env["out"], PI.panels()["panels"]["development"]
    import p1a_pilot as PP
    rows = PP.rows(out / "round2")
    assert PI.replay_problems(rows, out) == [] and PI.replay_problems(PP.rows(out / "round1"), out) == []
    ok = copy.deepcopy(rows[0])
    cases = {"no replay record": lambda r: r["branches"].pop("replay"), "not verified": lambda r: r["branches"]["replay"].update(verified=False),
             "the channel not released by the verification": lambda r: r["branches"]["replay"].update(channel_released=False),
             "fewer components": lambda r: r["branches"]["replay"].update(components=list(REF.EXACT)[:-1]),
             "another reference": lambda r: r["branches"]["replay"].update(seal="0" * 64),
             "another decision view": lambda r: r["branches"]["replay"].update(view_id="other")}
    for name, edit in cases.items():
        r = copy.deepcopy(ok)
        edit(r)
        assert PI.replay_problems([r], out) == [r["key"]], name
    assert PI.replay_problems([{"key": "not a development case", "branches": {}}], out) == []   # a fresh capture: not a replay
    # the production rule itself: an intact reference is replayed; a missing or modified one does not start
    e = dev[0]
    st = PI.reference_of("1", "refusal", e)
    assert st["mode"] == "replay" and REF.problems(st["ref"]) == []
    f = PI.reference_path(out / "round0", e["key"])
    held = f.read_bytes()
    import gzip
    ref = json.loads(gzip.decompress(held))
    ref["components"]["physics"] = "another state"
    with gzip.open(f, "wt") as g:
        json.dump(ref, g)
    with pytest.raises(SystemExit, match="not started"):
        PI.reference_of("1", "refusal", e)
    f.unlink()
    with pytest.raises(SystemExit, match="not started"):
        PI.reference_of("final", "refusal_final", e)
    f.write_bytes(held)
    snap = out / "round0" / f"{e['key'].replace('@', '__')}.snapshot.json"
    snap.write_text(json.dumps({"view": {"another": "snapshot"}}))
    with pytest.raises(SystemExit, match="not the one the reference binds"):
        PI.reference_of("1", "refusal", e)
    own = [r for r in PP.rows(out / "round0") if r["key"] == e["key"]]
    assert len(own) == 1
    for none in ([], own * 2, [{"key": e["key"], "branches": {"export": {}}}]):   # no row, two rows, a row without a reference
        monkeypatch.setattr(PP, "rows", lambda st, none=none: none)
        with pytest.raises(SystemExit, match="no single reference"):
            PI.reference_of("1", "refusal", e)                          # never a silent fresh capture of a development case


@needs_archive
def test_develop_stops_and_pins_nothing_when_a_round_has_no_verified_replay(tmp_path, monkeypatch):
    out, auth = authorize(tmp_path, monkeypatch)
    fake_hardware(monkeypatch)
    allp = PI.panels()["panels"]
    env = {"refused": [], "dispatched": [], "seen": {}, "by_li": {e["list_index"]: e for v in allp.values() for e in v}, "out": out, "no_replay_record": True}
    fake_world(monkeypatch, env)
    fake_model(monkeypatch, scripts_for(allp["development"][0]["case"]), env["seen"], auth)
    PI.export()
    PI.develop(hold_wait=lambda st: "stop")
    end = PI.consumption()[-1]
    assert end["outcome"] == "stopped" and "without the verified replay" in end["why"] and end["pin_sha256"] is None
    assert not (out / "roundfinal" / "FINAL_PIN.json").exists() and not (out / "round2").exists()


# ================================================================== intervention attribution in the feedback (the user 2026-12-21)
def _row(status, **kw):
    return {"status": status, "c0_status": "executed", "monitor_stop": False, **kw}


def _gen_run(proposed=(), selected=(), dispatched=(), verified=(), steps=3, moves=3, end="plan executed, goals not met", stop=None, executed=True):
    kinds = EV.GEN_KINDS
    return {"executed": executed, "end": end, "within_horizon": True,
            "decision": {"plan": {"steps": [{"object": 0, "target": [0, 0, 0], "candidate": "c", "buffer": False}] * steps},
                         "generated_use": {"proposed": {k: (["x"] if k in proposed else []) for k in kinds}, "selected": {k: ([0] if k in selected else []) for k in kinds}}},
            "generated_dispatched": {k: ([0] if k in dispatched else []) for k in kinds}, "generated_verified": {k: ([0] if k in verified else []) for k in ("candidates", "targets")},
            "moves": [{"object": 0, "candidate": "c", "steps": 5, "grasped": True, "stop": stop if i == moves - 1 else None} for i in range(moves)]}


def test_attribution_distinguishes_every_stage_a_generated_change_can_reach_and_every_end():
    import p1b_rounds as RDm
    assert EV.GEN_KINDS == RDm.GEN_KINDS
    at = lambda run, row: (lambda a: a["reach"] + a["outcome"])(EV.attribution(run, row))   # noqa: E731
    assert at(None, _row("missing")) == "--" and at({}, _row("infrastructure")) == "--" and at({}, _row("unverified_match")) == "--"
    assert at({}, _row("invalid_output")) == "I-" and at({}, _row("declined")) == "D-"
    assert at(_gen_run(proposed=("targets",), executed=False), _row("no_plan")) == "R-"                    # planner rejection
    assert at(_gen_run(), _row("executed")) == "0="                                                        # nothing generated: the plan is the host's
    assert at(_gen_run(proposed=("candidates",)), _row("executed")) == "H="                                # proposed, never selected: host fallback
    assert at(_gen_run(proposed=("targets",), selected=("targets",), executed=False), _row("not_executable")) == "S-"   # selected, never dispatched
    assert at(_gen_run(proposed=("targets",), selected=("targets",)), _row("executed")) == "S="            # selected, but the dispatched moves used none of it
    g = dict(proposed=("targets",), selected=("targets",), dispatched=("targets",))
    assert at(_gen_run(**g), _row("executed")) == "G="
    assert at(_gen_run(proposed=("targets",), selected=("targets",), verified=("targets",)), _row("executed")) == "G="   # the executor's trace alone shows the dispatch
    assert at(_gen_run(**g, end="complete"), _row("executed", complete=True)) == "GC"
    assert at(_gen_run(**g), _row("executed", gained_vs_c0=[1], lost_vs_c0=[])) == "GP"                    # verified partial progress
    assert at(_gen_run(**g, end="complete"), _row("executed", gained_vs_c0=[1], lost_vs_c0=[2])) == "GL"   # a lost goal outranks completion
    assert at(_gen_run(**g, end="complete"), _row("executed", monitor_stop=True)) == "GM"                  # a monitor stop outranks everything
    assert at(_gen_run(**g, moves=2), _row("executed")) == "GX" and at(_gen_run(**g, stop="guard"), _row("executed")) == "GX"   # execution failure
    a = EV.attribution(_gen_run(**g), _row("executed"))
    assert (a["proposed"], a["selected_in_plan"], a["dispatched"], a["verified_in_dispatch"]) == (["targets"], ["targets"], ["targets"], [])
    I.assert_runtime_only(a, "attribution")


Q0X = P1B / "q0_evidence" / "run5_pass" / "roundq0x"


@pytest.mark.skipif(not Q0X.exists(), reason="Q0 attempt-5 evidence not present")
def test_attribution_on_the_real_q0_attempt_5_rows_is_the_same_for_b_and_c_and_reaches_the_compact_page():
    """Live records (Q0 attempt 5, case D01): the witness and K_HX dispatched generated targets, K_HS proposed nothing,
    the declining witnesses and the invalid control never reached a plan. B and C get identical attribution."""
    import p1a_pilot as PP
    import p1b_q0 as Q
    dev = Q.dev_panel()
    case_of = {e["key"]: e["case"] for e in dev}
    rows = [r for r in PP.rows(Q0X) if r.get("key") in case_of]
    got = {}
    for cond in EV.CONDITIONS:
        for lab in ("W_D01", "K_HX", "K_HS", "Q0_POS", "W_D02", "Q0_NEG_INVALID", "Q0_NEG_CRASH"):
            cases = RD.session_feedback(rows, lab, cond, case_of)
            page = EV.compact({"artifact": lab, "round": 1, "summary": PI.round_summary(cases), "cases": cases}, cond)
            line = page["cases"]["D01"]
            assert line["attr"] == cases["D01"]["attr"] and line["out"] == cases["D01"]["out"] and "attr" in page and "out" in page   # the legends
            assert [cases["D01"]["repeats"][r]["attribution"]["reach"] for r in "123"] == list(line["attr"])
            got.setdefault(lab, {})[cond] = (line["attr"], line["out"])
    for lab, by in got.items():
        assert len(set(by.values())) == 1, lab                          # B and C: the same attribution
    one = {lab: by["B_ordinary_logs"] for lab, by in got.items()}
    assert one["W_D01"][0] == "GGG" and one["W_D01"][1].count("C") == 2                 # complete in 2 of 3 repeats (Q0 attempt 5)
    assert one["K_HX"] == ("GGG", "CCC") and one["Q0_POS"][0] == "GGG" and one["K_HS"][0] == "000"
    assert one["W_D02"] == ("DDD", "---") and one["Q0_NEG_INVALID"] == ("III", "---") and one["Q0_NEG_CRASH"] == ("III", "---")
    assert SE.SHARED_ATTRIBUTION in SE.EVIDENCE_TEXT["B_ordinary_logs"] and SE.SHARED_ATTRIBUTION in SE.EVIDENCE_TEXT["C_structured_evidence"]
    assert (any(x[0].startswith("intervention attribution per repeat") for x in EV.INFO_LEDGER) and
            all(b and c for item, b, c, *_ in EV.INFO_LEDGER if item.startswith("intervention attribution")))


# ================================================================== the session model and its price (the user 2026-12-21)
def test_the_session_model_is_sonnet_5_6_for_b_and_c_with_the_verified_price_in_the_central_table():
    import acquisition_budget_v2 as BV
    import p1b_api_budget as AB
    import p1b_prices as PR
    assert SE.CFG["model"] == PR.MODEL == AB.MODEL == "claude-sonnet-5-6" and SE.CFG["effort"] == "high" and SE.CFG["context_editing"] is None
    assert (SE.CFG["max_cost_usd"], SE.D18["stage_usd"], SE.CFG["max_rounds"], SE.CFG["allowance_first"], SE.CFG["allowance_revision"]) == (16.20, 64.80, 4, 0.30, 0.20)
    assert len(PI.SESSIONS) == 4 and [c for _, c in PI.SESSIONS].count("B_ordinary_logs") == 2 and PI.CAP_SESSION_USD * 4 == PI.CAP_STAGE_USD == 64.80 and PI.CAP_STAGE_USD + 3.1745 < 68.0   # with attempt 1's ledger
    price = {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write_5m": 2.5, "cache_write_1h": 4.0}
    assert BV.PRICES_V2[PR.MODEL] == PR.PRICE == AB.PRICE == price
    assert BV.PRICES_V2["claude-opus-5-5"] == {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write_5m": 5.0, "cache_write_1h": 8.0}   # untouched
    # the guard, the usage pricing and the reservation all price this model from that one entry
    assert BV.request_bound_usd(PR.MODEL, 100000, 32000) == pytest.approx(100000 * 4 / 1e6 + 32000 * 10 / 1e6)
    u = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 10000, "cache_creation_input_tokens": 2000,
         "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000}}
    assert BV.usage_cost_v2(PR.MODEL, u) == (pytest.approx((1000 * 2 + 500 * 10 + 10000 * 0.1 + 2000 * 4) / 1e6), [])
    assert PR.register({}) == price and PR.register({PR.MODEL: dict(price)}) == price
    with pytest.raises(RuntimeError, match="different price"):          # a conflicting entry is refused, never overwritten
        PR.register({PR.MODEL: {**price, "output": 20.0}})
    import scale001_m3_coder as M3                                      # the second table: the prompt-size bound of every request
    small = {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5}
    assert M3.PRICES[PR.MODEL] == PR.register_bound({}) == small and M3.cost_bound(SE.CFG, "s", [{"role": "user", "content": "x"}], SE.TOOLS, None)[1] > 0
    with pytest.raises(RuntimeError, match="different price"):
        PR.register_bound({PR.MODEL: {**small, "input": 1.0}})
    # the frozen infrastructure files are not edited (the price is registered at import): their bytes are the committed ones
    import hashlib
    for f, h in (("acquisition_budget_v2.py", "28dabafd92f3d2a3b13b75edb760e63d874fb468247280a7787208cc9c613b90"),
                 ("acquisition_harness_v2.py", "5073d15c8defcc8288511366f1eb3888bf2a809c226bc46fff5d1c4840073f5d")):
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    assert {"docs/scale001/m10/ddce/att3/p1b/p1b_prices.py", "docs/scale001/m10/ddce/att3/p1b/p1b_model_check.py"} <= set(PI.P1B_CODE)   # pinned with the implementation
    assert PR.VERIFIED["context_window_tokens"] == 1_000_000 and PR.VERIFIED["max_output_tokens"] >= SE.CFG["max_tokens"] and PR.VERIFIED["long_context_premium"] is None


def test_core_attempt_2_refuses_the_consumed_go_of_attempt_1_and_uses_its_own_paths(tmp_path, monkeypatch):
    old = PI.HERE / "GO_p1b_pilot.json"
    assert PI.ATTEMPT == 2 and PI.sha(old) in PI.CONSUMED_CORE_GOS and PI.GO.name == "GO_p1b_pilot_att2.json" and PI.OUT.name == "att3p1b_att2"
    assert PI.FROZEN.name == "p1b_frozen_att2.sha256" and PI.FINAL_MANIFEST.name == "P1B_FREEZE_MANIFEST_ATT2.json" and PI.CONSUMED.parent == PI.OUT
    monkeypatch.setattr(PI, "GO", old)                                  # the consumed record presented again
    why = PI.go_check()["why"]
    assert any("never reused" in w for w in why) and any("attempt-2" in w for w in why)
    authorize(tmp_path, monkeypatch)
    assert PI.go_check()["ok"]
    monkeypatch.setattr(PI, "CONSUMED_CORE_GOS", (PI.sha(PI.GO),))      # the consumption alone refuses
    assert PI.go_check()["why"] == ["this GO was consumed by core attempt 1: never reused"]
    monkeypatch.setattr(PI, "CONSUMED_CORE_GOS", ())
    PI.GO.write_text(json.dumps({**json.loads(PI.GO.read_text()), "attempt": 1}))
    assert PI.go_check()["why"] == [f"{PI.GO.name} is not an attempt-2 record"]


def test_the_model_check_makes_one_metadata_request_and_refuses_another_model(tmp_path, monkeypatch):
    import types
    import p1b_model_check as MC
    import p1b_prices as PR
    monkeypatch.setattr(PR, "MODEL_CHECK", tmp_path / "check.json")
    calls = []

    def client(model):
        def retrieve(mid):
            calls.append(mid)
            if model is None:
                raise RuntimeError("404 not_found_error")
            return types.SimpleNamespace(model_dump=lambda mode="json": dict(model))
        return types.SimpleNamespace(models=types.SimpleNamespace(retrieve=retrieve))
    good = {"id": PR.MODEL, "display_name": "Claude Sonnet 5.6", "max_input_tokens": 1_000_000, "max_tokens": 128_000}
    assert MC.main(client(good)) == 0 and calls == [PR.MODEL]           # exactly one request, a model lookup
    rec = json.loads(PR.MODEL_CHECK.read_text())
    assert rec["problems"] == [] and rec["inference_requests"] == 0 and rec["model"]["id"] == PR.MODEL and PR.check_problems(rec) == []
    assert not hasattr(client(good), "messages")                        # the script has no way to send a message
    for bad, why in (({**good, "id": "claude-sonnet-5"}, "did not return"), ({**good, "max_input_tokens": 200_000}, "context window"),
                     ({**good, "max_tokens": 16_000}, "below the frozen output limit")):
        assert MC.main(client(bad)) == 1 and any(why in x for x in json.loads(PR.MODEL_CHECK.read_text())["problems"]), bad
    assert MC.main(client(None)) == 1 and "404" in json.loads(PR.MODEL_CHECK.read_text())["error"]      # unavailable: reported, never hidden
    assert PR.check_problems(None) == ["no model check record"] and PR.check_problems({**rec, "inference_requests": 1})
