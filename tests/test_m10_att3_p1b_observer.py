"""ATT3-P1b correction A (the user 2026-12-21, after IQ attempt 1): the recorded observer-colour channel.

A replay re-creates a sealed reference with the two inputs that rendering makes non-reproducible answered from the
reference: the policy's replies and the colour images the observers are given. Everything is still compared exactly
(thirteen components: the twelve of v1 and the observer channel's records); nothing is left out of a digest, nothing
is tolerance-based, nothing is retried. Both recorded channels are closed, and their recorded data dropped, before any
arm runs. CPU only: stand-in images, the fake world, and the recorded rows of IQ attempt 1."""
import copy
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (str(ROOT), str(P1B), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_m10_att3_p1b_core as TC  # noqa: E402
import test_m10_att3_p1b_reference as TR  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (fixture)
import p1b_pilot as PI  # noqa: E402
import p1b_reference as REF  # noqa: E402

TQ = TR.TQ
comps, build, look, image, state_for, OBS = TR.comps, TR.build, TR.look, TR.image, TR.state_for, TR.OBS
IQ1 = P1B / "iq_evidence" / "run1_final_stopped"


def replaying(native=1, store=None, records=None, seal="s"):
    return REF.ObserverChannel("replay", OBS.served() if records is None else records, dict(OBS.store) if store is None else store, seal)


# ================================================================== the defect, on the recorded rows of IQ attempt 1
@pytest.mark.skipif(not IQ1.exists(), reason="IQ attempt-1 evidence not present")
def test_the_observed_mismatch_is_one_colour_statistic_and_it_is_still_compared_exactly():
    """IQ attempt 1, final round, D01: the deployed-episode record of the replaying process differs from the
    reference's in the `appearance` of one cluster and in nothing else. That difference still fails the exact
    comparison of `planner` (appearance is NOT left out of the digest, and no tolerance absorbs it); the row now
    names the path."""
    row = lambda r: json.loads((IQ1 / f"round{r}" / "w00_P1A.jsonl").read_text().splitlines()[0])   # noqa: E731
    e0, e2, ef = (REF.runtime_only(row(r)["episode"]) for r in ("0", "2", "final"))     # as `observe` stores it
    ref = build(comps(planner={"episode": e0}))
    assert REF.compare(ref, comps(planner={"episode": e2}))["verified"]            # a faithful process: equal but for the wall-clock keys
    r = REF.compare(ref, comps(planner={"episode": ef}))
    assert not r["verified"] and r["differs"] == ["planner"]
    path = r["detail"]["planner_first_differing_path"]
    assert path == ".episode.looks.safe@nominal[1].objects[2].cluster.appearance[0]"
    a, b = (e["looks"]["safe@nominal"][1]["objects"][2]["cluster"] for e in (e0, ef))
    assert a["appearance"] != b["appearance"] and max(abs(x - y) for x, y in zip(a["appearance"], b["appearance"])) < 1e-4
    assert {k: v for k, v in a.items() if k != "appearance"} == {k: v for k, v in b.items() if k != "appearance"}   # depth geometry: bit-identical
    assert "appearance" not in REF.TIMING_KEYS and REF.TIMING_KEYS == ("seconds", "planning_s", "inference_s", "inf_s")
    with pytest.raises(REF.ReplayError, match="replay not admitted: planner differ"):
        REF.admit(state_for(ref), comps(planner={"episode": ef}))


def test_no_tolerance_and_no_retry_were_added():
    src = (P1B / "p1b_reference.py").read_text()
    code = "\n".join(line.split("#")[0] for line in src.split('"""')[::2]).lower()     # code only: docstrings and comments left out
    for word in ("isclose", "allclose", "tolerance", "atol", "rtol", "retry", "attempts"):
        assert word not in code, word
    ref = build(comps())
    c = comps()
    c["observer"]["st"][0][2] += 1e-12                                  # the smallest change of an estimate is a difference
    assert REF.compare(ref, c)["differs"] == ["observer"]


# ================================================================== the channel
def test_recording_passes_every_image_through_and_binds_it():
    ch = TR.recorded(6)
    assert [r["index"] for r in ch.served()] == list(range(6)) and all(set(r) == set(REF.OBSERVER_FIELDS) for r in ch.served())
    r4 = ch.served()[4]
    assert r4 == {"index": 4, "camera": "right", "look": 1, "step": 10, "shape": [2, 2, 3], "dtype": "uint8", "sha256": REF._sha(image(4))}
    assert ch.store[4] == image(4) and ch.native == [r["sha256"] for r in ch.served()] and ch.differing() == []
    ch.freeze()                                                         # after S: the recording worker's own looks are not the reference's
    assert look(ch, 6) == image(6) and len(ch.log) == 6 and 6 not in ch.store and ch.unlogged_after_freeze == 1
    assert REF.store_problems(ch.served(), ch.store) == []


def test_a_replay_gives_the_observers_the_recorded_image_whatever_this_process_renders():
    """Corrected reconstruction under native RGB variation: every native image differs from the recorded one; the
    observers receive the recorded bytes, the native digests are kept for the report, and a colour statistic computed
    from what the observers were given is the reference's."""
    import numpy as np
    import v2_f055_vision as F
    ch = replaying()
    got = [look(ch, i, native=1) for i in range(6)]
    assert got == [image(i) for i in range(6)] and all(image(i, 1) != image(i) for i in range(6))
    assert ch.served() == OBS.served() and ch.differing() == list(range(6)) and ch.native == [REF._sha(image(i, 1)) for i in range(6)]
    feat = lambda b: F.feature(np.frombuffer(b, np.uint8).reshape(4, 3) / 255.0)   # noqa: E731
    assert feat(got[2]) == feat(image(2)) and feat(image(2, 1)) != feat(image(2))
    ref = build(comps())
    st = state_for(ref, native=1)
    live = comps(observer_images=list(st["observer_channel"].native))
    rec = REF.admit(st, live)
    assert rec["verified"] and rec["components"] == list(REF.EXACT) and len(rec["digests"]) == 13 and rec["observer_released"] and rec["channel_released"]
    assert rec["observer_images_replayed"] == 6 and rec["observer_images"]["native_differing"] == list(range(6)) and rec["observer_images"]["images"] == 6
    assert rec["digests"] == ref["digests"]


def test_matching_colour_never_stands_in_for_depth_geometry_or_any_other_component():
    """Different depth despite matching RGB: the recorded colour images were all served, and a depth-derived value
    (a cluster's centre, the observer's estimate, an obstacle) differs. Not admitted; both channels stay locked and
    the recorded data is not dropped."""
    base = comps()
    base["planner"]["episode"]["looks"]["safe@nominal"][0]["objects"] = [{"cluster": {"rect_centre": [0.01, 0.11], "height": 0.038, "points": 10033,
                                                                                         "appearance": [-0.0007, 0.0018, 0.3812]}}]
    ref = build(base)
    for path, value, want in ((("planner", "episode", "looks", "safe@nominal", 0, "objects", 0, "cluster", "rect_centre", 0), 0.0100001, "planner"),
                              (("planner", "episode", "looks", "safe@nominal", 0, "objects", 0, "cluster", "points"), 10032, "planner"),
                              (("observer", "st", 1, 0), 0.3000001, "observer"), (("observer", "rad", 0), 0.031, "observer"),
                              (("physics",), "other", "physics"), (("controller", "cnt", "n"), 3, "controller"), (("decision", "view_id"), "w" * 64, "decision")):
        st = state_for(ref, native=1)
        live = TR.edited(path, value, base)
        r = REF.compare(ref, live)
        assert r["differs"] == [want] and r["digests"]["observer_channel"] == ref["digests"]["observer_channel"], path
        with pytest.raises(REF.ReplayError, match=f"replay not admitted: {want} differ"):
            REF.admit(st, live)
        och, ch = st["observer_channel"], st["channel"]
        assert not och.released and not ch.released and len(och.store) == 6 and len(ch.ref) == 3


@pytest.mark.parametrize("over, why", [
    ({"camera": "hand"}, "camera"), ({"look": 9}, "look"), ({"step": 11}, "step"), ({"shape": (4, 1, 3)}, "shape"),
    ({"shape": (2, 2, 6), "dtype": "uint16", "data": bytes(48)}, "shape, dtype"), ({"dtype": "int8"}, "dtype")])
def test_an_image_request_that_is_not_the_recorded_one_stops_the_replay(over, why):
    """Incorrect ordering and mismatched bindings: the k-th request must be the k-th record's camera, look, deployed
    step, dimensions and type."""
    ch = replaying()
    look(ch, 0, 1)
    with pytest.raises(REF.ReplayError, match=f"observer image 1 differs from the reference in its {why}"):
        look(ch, 1, 1, **over)
    assert len(ch.log) == 1 and not ch.released
    ch2 = replaying()
    with pytest.raises(REF.ReplayError, match="differs from the reference in its camera, step|differs from the reference in its camera"):
        look(ch2, 1, 1)                                                 # the second record's image requested first


def test_reordered_duplicated_missing_and_foreign_records_are_refused_before_any_image_is_served():
    recs, store = OBS.served(), dict(OBS.store)
    sw = [recs[1], recs[0]] + recs[2:]
    dup = recs[:3] + [recs[2]] + recs[4:]
    cases = {"reordered": (sw, store, "carries index"), "duplicated": (dup, store, "carries index"),
             "an image missing": (recs, {k: v for k, v in store.items() if k != 3}, "no image stored"),
             "an image without a record": (recs[:5], store, "without a record"),
             "a field added": ([dict(recs[0], goals_met=True)] + recs[1:], store, "not an observer record"),
             "a field removed": ([{k: v for k, v in recs[0].items() if k != "step"}] + recs[1:], store, "not an observer record"),
             "not a list": ({"0": recs[0]}, store, "not a list")}
    for name, (r, s, why) in cases.items():
        assert any(why in w for w in REF.store_problems(r, s)), name
        if isinstance(r, list):
            with pytest.raises(REF.ReplayError, match="recorded observer images are not valid"):
                REF.ObserverChannel("replay", r, s, "seal")
    assert REF.store_problems(recs, store) == []


def test_a_corrupted_recorded_image_is_refused_at_load_at_construction_and_at_use(tmp_path):
    store = dict(OBS.store)
    store[2] = bytes([store[2][0] ^ 1]) + store[2][1:]                  # one bit
    assert any("content digest" in w for w in REF.store_problems(OBS.served(), store))
    with pytest.raises(REF.ReplayError, match="not valid"):
        replaying(store=store)
    short = {**OBS.store, 1: OBS.store[1][:-1]}
    assert any("dimensions or type" in w for w in REF.store_problems(OBS.served(), short))
    ch = replaying()
    ch.store[1] = store[2]                                              # altered in memory after the channel was built
    look(ch, 0, 1)
    with pytest.raises(REF.ReplayError, match="recorded observer image 1 is missing or is not the recorded one"):
        look(ch, 1, 1)
    # the stored file
    f = tmp_path / "k.reference.json.gz"
    meta = REF.write_store(REF.store_path(f), OBS)
    ref = build(comps(), observer_store=meta)
    assert REF.store_path(f).name == "k.observer.npz" and meta["records"] == 6 and meta["image_bytes"] == 72 and ref["observer_store"]["sha256"] == meta["sha256"]
    assert REF.load_store(REF.store_path(f), ref) == OBS.store
    b = REF.store_path(f).read_bytes()
    REF.store_path(f).write_bytes(b[:len(b) // 2] + bytes([b[len(b) // 2] ^ 1]) + b[len(b) // 2 + 1:])   # one bit of the stored file
    with pytest.raises(REF.ReplayError, match="not the file the reference seals"):
        REF.load_store(REF.store_path(f), ref)
    REF.store_path(f).write_bytes(b)
    other = build(comps(), observer_store=dict(meta, sha256="0" * 64))     # another reference's store
    with pytest.raises(REF.ReplayError, match="not the file the reference seals"):
        REF.load_store(REF.store_path(f), other)
    REF.store_path(f).unlink()
    with pytest.raises(REF.ReplayError, match="missing"):
        REF.load_store(REF.store_path(f), ref)
    # a valid file of other images, resealed as this reference's: every record is still checked against its digest
    alt = REF.ObserverChannel("record")
    for i in range(6):
        look(alt, i, native=5)
    m2 = REF.write_store(REF.store_path(f), alt)
    with pytest.raises(REF.ReplayError, match="content digest"):
        REF.load_store(REF.store_path(f), build(comps(), observer_store=m2))
    # the reference binds the store: a sealed reference whose store is not its sequence is not intact
    bad = copy.deepcopy(ref)
    bad["observer_store"]["records"] = 5
    assert any("seal" in w for w in REF.problems(bad)) and any("sealed store" in w for w in REF.problems(bad))
    with pytest.raises(REF.ReplayError, match="not the recorded sequence"):
        REF.build(comps(), observer_store=dict(meta, records=5))
    with pytest.raises(REF.ReplayError, match="cannot be stored"):
        REF.write_store(tmp_path / "x.observer.npz", replaying())      # only a recording channel is ever written


def test_missing_observer_calls_are_never_admitted():
    """A replay that asked for fewer images than the reference holds is not the same trajectory: nothing is released."""
    ref = build(comps())
    st = state_for(ref, consumed=False)
    st["channel"].log = [dict(e) for e in st["channel"].ref]
    for i in range(5):
        look(st["observer_channel"], i, 1)
    live = comps(observer_channel=st["observer_channel"].served())
    with pytest.raises(REF.ReplayError, match="observer_channel differ"):
        REF.admit(st, live)
    with pytest.raises(REF.ReplayError, match="5 observer images replayed, the reference holds 6"):
        st["observer_channel"].release()
    with pytest.raises(REF.ReplayError, match="5 observer images replayed"):        # even with every component claimed equal
        REF.admit(st, comps())
    assert not st["observer_channel"].released and not st["channel"].released and len(st["observer_channel"].store) == 6
    over = replaying()
    for i in range(6):
        look(over, i, 1)
    with pytest.raises(REF.ReplayError, match="observer image 6 is not in the reference"):
        look(over, 6, 1)


def test_nothing_live_reaches_an_observer_before_the_reference_is_verified():
    """Replay failure before reference verification: from the component read to the verification no image is served,
    recorded or live; a failed verification leaves both channels locked for the rest of the process."""
    for consumed in (0, 3, 6):
        ch = replaying()
        for i in range(consumed):
            look(ch, i, 1)
        ch.freeze()
        for i in (consumed, 0, 9):
            with pytest.raises(REF.ReplayError, match="before its state was verified"):
                look(ch, i, 1)
        assert len(ch.log) == consumed and not ch.released and ch.live_after == 0
    ref = build(comps())
    st = state_for(ref, native=1)
    st["observer_channel"].freeze()
    st["channel"].freeze()
    with pytest.raises(REF.ReplayError, match="not admitted"):
        REF.admit(st, comps(physics="another state"))
    with pytest.raises(REF.ReplayError, match="before its state was verified"):
        look(st["observer_channel"], 6, 1)
    with pytest.raises(REF.ReplayError, match="before its state was verified"):
        st["channel"].stdin(TR.Pipe()).write(TR.request(3))
    assert REF.boundary_problems(REF.boundary(st)) == ["policy: the recorded channel was not closed", "policy: recorded data was still available after the boundary",
                                                       "observer: the recorded channel was not closed", "observer: recorded data was still available after the boundary"]
    wrong = state_for(ref, native=1)                                    # a channel built for another reference
    wrong["observer_channel"].seal = "another"
    with pytest.raises(REF.ReplayError, match="observer channel is not this reference's"):
        REF.admit(wrong, comps())
    wrong["observer_channel"] = TR.recorded()
    with pytest.raises(REF.ReplayError, match="observer channel is not this reference's"):
        REF.admit(wrong, comps())


def test_after_the_boundary_every_image_and_every_policy_call_is_live_and_no_recorded_data_exists():
    """Replay contamination after the intervention boundary: admission closes both recorded channels and drops their
    data; afterwards an image request returns exactly the native bytes and a policy request reaches the server, and
    both are counted."""
    ref = build(comps())
    st = state_for(ref, native=1)
    rec = REF.admit(st, comps())
    och, ch = st["observer_channel"], st["channel"]
    assert och.released and ch.released and och.store == {} and och.ref == [] and ch.ref == []
    assert rec["boundary"] == {"policy": {"mode": "replay", "exchanges": 3, "released": True, "recorded_left": 0, "live_after_boundary": 0},
                               "observer": {"mode": "replay", "images": 6, "released": True, "recorded_left": 0, "native_differing": list(range(6)),
                                            "live_after_boundary": 0, "seal": ref["seal"]}}
    assert REF.boundary_problems(rec["boundary"]) == []
    for i in (0, 3, 6, 7):                                              # also at a recorded index: the native bytes, never the recorded ones
        assert look(och, i, native=4) == image(i, 4) != image(i)
    server = TR.Pipe()
    out = TR.drive(ch, server, 2)
    assert len(server.lines) == 2 and [o["chunk"] for o in out] == [[[7000.0 + i, 1.0]] for i in range(2)]      # the live server's answers
    after = REF.boundary(st)
    assert after["observer"]["live_after_boundary"] == 4 and after["policy"]["live_after_boundary"] == 2 and REF.boundary_problems(after) == []
    assert len(och.log) == 6 and len(ch.log) == 3                       # nothing after the boundary enters the replay's record
    for tamper in (lambda b: b["observer"].update(recorded_left=1), lambda b: b["policy"].update(recorded_left=2), lambda b: b["observer"].update(released=False),
                   lambda b: b["policy"].update(mode="record"), lambda b: b.pop("observer")):
        b = copy.deepcopy(after)
        tamper(b)
        assert REF.boundary_problems(b)
    assert REF.boundary_problems(None) and REF.boundary_problems({})


@TC.needs_archive
def test_a_row_without_a_clean_boundary_is_not_a_verified_replay(tmp_path, monkeypatch):
    """The production check of a later round (`replay_problems`): the replay record must show both channels closed at
    admission and no recorded data left after the arms."""
    import p1a_pilot as PP
    out = TC.production(tmp_path, monkeypatch)["out"]
    rows = PP.rows(out / "round1")
    assert rows and PI.replay_problems(rows, out) == []
    for name, tamper in {"no observer release": lambda x: x.pop("observer_released"), "no accounting after the arms": lambda x: x.pop("after_arms"),
                         "recorded images left after the arms": lambda x: x["after_arms"]["observer"].update(recorded_left=3),
                         "recorded replies left at admission": lambda x: x["boundary"]["policy"].update(recorded_left=1),
                         "observer never closed": lambda x: x["after_arms"]["observer"].update(released=False)}.items():
        alt = copy.deepcopy(rows)
        tamper(alt[0]["branches"]["replay"])
        assert PI.replay_problems(alt, out) == [alt[0]["key"]], name


# ================================================================== the reference
def test_the_reference_seals_the_observer_records_and_holds_no_truth_and_no_pixels():
    ref = build(comps())
    assert ref["schema"] == "att3.p1b.reference.v2" and ref["components"]["observer_channel"] == OBS.served()
    assert ref["reported"]["observer_images"] == OBS.native and REF.truth_paths(ref["components"]["observer_channel"]) == []
    assert "store" not in json.dumps(ref["components"]) and all(set(r) == set(REF.OBSERVER_FIELDS) for r in ref["components"]["observer_channel"])
    for edit in (lambda r: r["components"]["observer_channel"][2].__setitem__("sha256", "0" * 64), lambda r: r["components"]["observer_channel"].pop(),
                 lambda r: r["components"]["observer_channel"][0].__setitem__("look", 1), lambda r: r["observer_store"].__setitem__("sha256", "1" * 64),
                 lambda r: r.__setitem__("observer_store", None)):
        bad = copy.deepcopy(ref)
        edit(bad)
        assert REF.problems(bad), edit
    for c in (comps(observer_channel=None), comps(observer_channel={"0": {}}), {k: v for k, v in comps().items() if k != "observer_channel"}):
        assert "observer_channel" in REF.missing(c)
        with pytest.raises(REF.ReplayError):
            REF.build(c)
    with pytest.raises(REF.ReplayError, match="no simulator truth"):
        build(comps(observer_channel=[dict(OBS.served()[0], goals_met=True)]))
    with pytest.raises(REF.ReplayError, match="ordered sequence"):
        build(comps(observer_channel=[dict(OBS.served()[0], pose=[0.0])]))
    with pytest.raises(REF.ReplayError, match="ordered sequence"):
        build(comps(observer_channel=OBS.served()[::-1]))
    for meta in (None, {}, dict(TR.OBS_META, records=len(OBS.served()) - 1)):   # a reference is never built over a store that does not hold every record
        with pytest.raises(REF.ReplayError):
            REF.build(comps(), observer_store=meta)
    v1 = dict(ref, schema="att3.p1b.reference.v1")                      # a reference of the first run is not replayed
    assert REF.problems(v1) == ["not a reference of this schema"]


@pytest.mark.skipif(not IQ1.exists(), reason="IQ attempt-1 evidence not present")
def test_the_references_of_the_first_run_are_refused_and_left_untouched(tmp_path):
    f = sorted((IQ1 / "round0").glob("*.reference.json.gz"))[0]
    held = f.read_bytes()
    with pytest.raises(REF.ReplayError, match="not a reference of this schema"):
        REF.load(f)
    assert f.read_bytes() == held


# ================================================================== the session's hook on the colour render
class FakeSim:
    """v2_f055_worker.Sim55's raw(): rendered once per look; three cameras; an 8-bit colour image per camera."""
    _raw, look_id = None, 0

    def __init__(self, native=0, bits8=True):
        self.native, self.bits8, self.renders = native, bits8, 0

    def new_look(self):
        self._raw, self.look_id = None, self.look_id + 1

    def render(self):
        import numpy as np
        if self._raw is not None:
            return self._raw
        self.renders += 1
        self._raw = [{"depth": float(self.look_id), "rgb": np.frombuffer(image(3 * self.look_id + c, self.native), np.uint8).reshape(2, 2, 3).astype(float)
                      / (255.0 if self.bits8 else 254.0)} for c in range(3)]
        return self._raw


def test_the_session_passes_each_new_colour_render_through_the_channel_and_restores_the_hook(monkeypatch):
    import att2p2_probe as P
    import numpy as np
    import p1a_pilot as PP
    import v2_f055_worker as W55
    monkeypatch.setattr(W55.Sim55, "raw", FakeSim.render)
    monkeypatch.setattr(W55.H, "CAMERAS", TR.CAMS)
    raw0 = W55.Sim55.raw
    B = TR.fake_backend()
    B.recorder = types.SimpleNamespace(actions=[])
    monkeypatch.setattr(PP.A, "make_backend", lambda: B)

    def episode(sim, och):
        """Two looks ten steps apart; the second read of a look is the cached render (no new image)."""
        seen = []
        for k in range(2):
            B.recorder.actions[:] = [[0.0]] * (10 * k)
            a = W55.Sim55.raw(sim)
            assert W55.Sim55.raw(sim) is a and len(och.log) == 3 * (k + 1)
            seen.append([c["rgb"].copy() for c in a])
            sim.new_look()
        return seen
    st = {"mode": "record"}
    with REF.session(st):
        assert W55.Sim55.raw is not raw0
        PP.A.make_backend()
        sim = FakeSim()
        sim.look_id = 0
        first = episode(sim, st["observer_channel"])
    assert W55.Sim55.raw is raw0 and "backend" not in st
    rec = st["observer_channel"]
    assert rec.served() == OBS.served() and rec.store == OBS.store      # camera, look, deployed step, dimensions, type, content
    ref = build(comps())
    st2 = {"mode": "replay", "ref": ref, "observer_store": dict(rec.store)}
    with REF.session(st2):
        PP.A.make_backend()
        sim = FakeSim(native=1)                                         # this process renders other pixels
        second = episode(sim, st2["observer_channel"])
        och = st2["observer_channel"]
        assert all(np.array_equal(x, y) for a, b in zip(first, second) for x, y in zip(a, b))      # the observers were given the recorded images, bit for bit
        assert och.differing() == list(range(6)) and sim.renders == 2
        och.freeze()
        with pytest.raises(P.SafetyStop, match="before its state was verified"):
            W55.Sim55.raw(sim)
        och.release()
        sim.new_look()
        live = W55.Sim55.raw(sim)                                       # after the boundary: this process's own render, untouched
        assert np.array_equal(live[0]["rgb"], np.frombuffer(image(9, 1), np.uint8).reshape(2, 2, 3) / 255.0) and och.live_after == 3 and och.store == {}
    assert W55.Sim55.raw is raw0
    with REF.session({"mode": "record"}):                               # an image that is not an 8-bit render cannot be recorded exactly: a stop, never an approximation
        PP.A.make_backend()
        with pytest.raises(P.SafetyStop, match="not an 8-bit render"):
            W55.Sim55.raw(FakeSim(bits8=False))
    with pytest.raises(P.SafetyStop, match="recorded observer images are not valid"):   # a replay without its recorded images does not start
        with REF.session({"mode": "replay", "ref": ref}):
            pass
    assert W55.Sim55.raw is raw0


# ================================================================== the production worker
@TQ.needs_bwrap
def test_the_production_path_records_stores_replays_and_accounts_for_the_boundary(tmp_path, monkeypatch, fake_w53):
    """Q0's export and execute steps on the fake world through the production launcher and worker (p1b_pilot.worker):
    the export writes the observer store next to the sealed reference; the execute worker replays it although its own
    renders differ, closes both channels before any arm, and its row accounts for the boundary after the arms."""
    env = TQ.q0_production(tmp_path, monkeypatch, fake_w53)
    out = env["out"]
    rows = TQ.PP_rows(out / "roundq0x")
    exp = {r["key"]: r["branches"]["export"]["reference"] for r in TQ.PP_rows(out / "roundq0e")}
    assert len(rows) == 2 and {r["key"] for r in rows} < set(exp)       # the two execution cases (the others are synthetic references, never replayed)
    for key, rec in ((r["key"], exp[r["key"]]) for r in rows):
        f = PI.reference_path(out / "roundq0e", key)
        ref = REF.load(f, expect=rec)
        assert rec["observer_images"] == 3 == len(ref["components"]["observer_channel"]) and rec["observer_store"]["records"] == 3
        assert REF.store_path(f).exists() and len(REF.load_store(REF.store_path(f), ref)) == 3
    for r in rows:
        x = r["branches"]["replay"]
        assert x["verified"] and x["observer_released"] and x["channel_released"] and x["components"] == list(REF.EXACT)
        assert x["observer_images_replayed"] == 3 and x["observer_images"]["native_differing"] == [0, 1, 2]    # this process rendered other pixels
        assert REF.boundary_problems(x["boundary"]) == [] and REF.boundary_problems(x["after_arms"]) == []
        assert x["after_arms"]["observer"]["recorded_left"] == 0 and x["after_arms"]["policy"]["recorded_left"] == 0


BROKEN = {
    "a missing observer call": (lambda st, E: st["observer_channel"].log.pop(), "observer_channel differ"),
    "a recorded image of another look": (lambda st, E: st["observer_channel"].log[1].update(look=7), "observer_channel differ"),
    "a recorded image of another camera": (lambda st, E: st["observer_channel"].log[0].update(camera="hand"), "observer_channel differ"),
    "an observer channel of another reference": (lambda st, E: setattr(st["observer_channel"], "seal", "another"), "not this reference's"),
}


@TQ.needs_bwrap
@pytest.mark.parametrize("name", sorted(BROKEN))
def test_no_arm_runs_when_the_observer_channel_was_not_reconstructed(name, tmp_path, monkeypatch, fake_w53):
    import p1b_branch as GB
    ran = []
    phases0 = GB.phases
    monkeypatch.setattr(GB, "phases", lambda env, arts, kit, **kw: (ran.append(1), phases0(env, arts, kit, **kw))[1])
    env = TQ.q0_production(tmp_path, monkeypatch, fake_w53, tamper={("roundq0x", "D01"): BROKEN[name][0]})
    assert ran == [] and env["refused"] and env["refused"][0][0] == "q0x"
    st = env["state"]
    assert not st["channel"].released and not st["observer_channel"].released
    rows = TQ.PP_rows(env["out"] / "roundq0x")
    assert len(rows) == 1 and "replay not admitted" in rows[0]["safety_stop"] and BROKEN[name][1] in rows[0]["safety_stop"] and "branches" not in rows[0]


@TQ.needs_bwrap
@pytest.mark.parametrize("dirty", [
    lambda st: st["observer_channel"].store.update({0: b"left"}),       # a recorded image still available during the arms
    lambda st: setattr(st["channel"], "released", False),               # the policy channel locked again
])
def test_recorded_data_available_during_the_arms_stops_the_row(dirty, tmp_path, monkeypatch, fake_w53):
    """The boundary is accounted again AFTER the arms: a row whose arms ran with recorded data at hand is a safety
    stop, never a result."""
    import p1b_branch as GB
    seen, phases0 = {}, GB.phases

    def phases(env, arts, kit, **kw):
        out = phases0(env, arts, kit, **kw)
        if "st" in seen:
            dirty(seen["st"])
        return out
    monkeypatch.setattr(GB, "phases", phases)
    env = TQ.q0_production(tmp_path, monkeypatch, fake_w53, tamper={("roundq0x", "D01"): lambda st, E: seen.update(st=st)})
    assert env["refused"] and env["refused"][0][0] == "q0x"
    rows = TQ.PP_rows(env["out"] / "roundq0x")
    assert len(rows) == 1 and "recorded replay data was available during the arms" in rows[0]["safety_stop"] and "branches" not in rows[0]


@TQ.needs_bwrap
def test_an_export_that_recorded_no_observer_image_writes_no_reference(tmp_path, monkeypatch, fake_w53):
    """A reference without recorded colour images could not substitute the observers' input in a replay: the export
    stops instead of sealing it."""
    with pytest.raises(SystemExit):
        TQ.q0_production(tmp_path, monkeypatch, fake_w53, observer_images=0)
    out = tmp_path / "q0" if (tmp_path / "q0").exists() else next(p for p in tmp_path.iterdir() if (p / "roundq0e").exists())
    rows = TQ.PP_rows(out / "roundq0e")
    assert "no observer colour image was recorded" in rows[0]["safety_stop"]
    assert not list((out / "roundq0e").glob("*.reference.json.gz")) and not list((out / "roundq0e").glob("*.observer.npz"))


# ================================================================== generated code
def test_the_recorded_channels_are_not_reachable_from_generated_code():
    """Generated code runs in the sandbox on the exported view only: it cannot open a file, import a module or reach
    the worker's objects, and nothing the agent is given names a recorded image."""
    import p1b_runner as RN
    for src in ("def intervene(view):\n    return open('k.observer.npz').read()\n",
                "import numpy\ndef intervene(view):\n    return numpy.load('k.observer.npz')\n",
                "def intervene(view):\n    import p1b_reference\n    return p1b_reference.load('x')\n",
                "def intervene(view):\n    return __import__('gzip').open('k.reference.json.gz')\n"):
        assert RN.static_problems(src), src
    text = json.dumps(TC.T.make_view()) + (P1B / "p1b_interface.py").read_text() + (P1B / "p1b_evidence.py").read_text()
    for word in ("observer_channel", "observer_store", ".observer.npz", "reference.json"):
        assert word not in text, word
