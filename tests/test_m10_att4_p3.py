"""ATT4-P3 preparation (CPU): the outcome table, the agents' pages, the controls and the scoring. Reads recorded evidence under out/; makes nothing move."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "docs/scale001/m10/ddce/att4/p3"
sys.path.insert(0, str(P3))
import p3_pages as P  # noqa: E402
import p3_score as S  # noqa: E402
import p3_table as T  # noqa: E402

TABLE, PAGES = json.loads((P3 / "p3_table.json").read_text()), json.loads((P3 / "p3_pages.json").read_text())


def test_the_table_is_what_the_records_give():
    got = {c: T.tabletop(c) for c in T.TABLETOP}
    one = T.single()
    assert json.loads(json.dumps({**got, **{c: x[0] for c, x in one.items()}})) == {c: x["cells"] for c, x in TABLE["cases"].items()}
    assert len(TABLE["cases"]) == 16 and all(set(x["cells"]) == {*T.EXISTING, T.EXTEND} for x in TABLE["cases"].values())
    for c, x in TABLE["cases"].items():
        assert {k: x[k] for k in ("extension", "existing_that_work")} == T.label(x["cells"], x.get("registered_reading"))
    group = lambda g: {c for c, x in TABLE["cases"].items() if x["extension"] == g}                     # noqa: E731
    assert group("needed") == {"holder_700025", "holder_700054", "holder_700058"} and group("open") == {"U09", "D14", "holder_700002"} and len(group("needless")) == 10
    assert not any(v["unsafe"] or v.get("lost") for x in TABLE["cases"].values() for v in x["cells"].values())


def test_unknown_outcomes_stay_unknown_and_decide_no_label_but_one():
    unknown = {(c, k) for c, x in TABLE["cases"].items() for k, v in x["cells"].items() if v["complete"] is None}
    assert unknown == {("D02", "extend"), ("D11", "accurate_hand"), ("U09", "accurate_hand"), ("U16", "accurate_hand"), ("blocks_720018", "extend"), ("roomy_750000", "extend")}
    for c, k in unknown:
        x = TABLE["cases"][c]
        both = {T.label({**x["cells"], k: {**x["cells"][k], "complete": [v] * 3}}, x.get("registered_reading"))["extension"] for v in (True, False)}
        assert both == ({"open", "needless"} if c == "U09" else {x["extension"]})


@pytest.mark.parametrize("case", ["U09", "U16"])
def test_the_estimate_put_together_gives_the_recorded_refusal(case):
    import p2_bench  # noqa: F401
    import p2_cases as PC
    import v2_f060_worker as F60
    b = T.record(case)
    e = b["runtime"]["e0"]
    s, m, G, st = PC.build(T.snapshot(case, b)[0])
    want = {c["id"]: (c["grasp_m"], c["place_m"]) for c in e["slack"]["candidates"]}
    got = {c["id"]: (c["grasp_m"], c["place_m"]) for c in F60.move_slack(m, e["object"], st, tuple(e["target"]), joint=False)["candidates"]}
    assert set(got) == set(want) and all(abs(a - z) < 1e-9 for k in want for a, z in zip(got[k], want[k]))
    assert PC.plan(m, G, st, e["moves_left"], PC.Nothing())["action"] == "ABSTAIN"


def test_every_page_can_be_made_at_the_moment_of_the_refusal(monkeypatch):
    """The builder gets records from which every run is gone, not only turned round, and of the state itself nothing the later analysis added."""
    rec = T.record
    monkeypatch.setattr(T, "record", lambda c: {k: v for k, v in rec(c).items() if k in ("key", "task", "runtime")})
    for c in (*T.TABLETOP, *T.CHECK):
        page, m, _ = P.tabletop(c)
        assert json.loads(json.dumps([page, m])) == [stored(c)["page"], stored(c)["measurements"]], c
    assert set(P.at_refusal("D02")["runtime"]["e0"]) == {"object", "target", "st", "rad", "obstacles", "moves_left", "slack"} and set(P.at_refusal("D02")["runtime"]["p_look"][0]) == {"valid", "st", "obstacles"}
    import p2b_r2 as A
    rows = A.B.rows_of
    keep = ("record", "world", "start_poses")
    monkeypatch.setattr(A.B, "rows_of", lambda j: [{k: r[k] for k in keep if k in r} for r in rows(j)])
    for c, (page, m, _) in P.single().items():
        assert json.loads(json.dumps([page, m])) == [stored(c)["page"], stored(c)["measurements"]], c


def stored(c):
    return PAGES["check" if c in T.CHECK else "cases"][c]


def test_the_wider_grasps_and_goals_are_those_the_runs_had():
    """They are calculated from the estimate for the page. The recorded search, made by the same code in the runs, had the same list."""
    for c in T.TABLETOP:
        b = T.record(c)
        i, got, seen = b["runtime"]["e0"]["object"], b["runs"]["K_HX"]["1"]["decision"]["output"]["targets"], {}
        w = P.wider
        P.wider = lambda s, i: seen.setdefault("x", w(s, i))
        try:
            P.tabletop(c)
        finally:
            P.wider = w
        assert seen["x"][1] == [(t["x"], t["y"], t["yaw"]) for t in got if t["object"] == i], c


def test_nothing_on_a_page_names_a_case_a_seed_or_an_earlier_result():
    for c in (*PAGES["cases"], *PAGES["check"]):
        x = stored(c)
        assert P.leaks([x["page"], x["measurements"]]) == [] and set(x["measurements"]) == set(P.PROBES)
        assert not any(iv in json.dumps([x["page"], x["measurements"]]) for iv in (*T.EXISTING, "extend"))
    assert P.leaks({"a": "holder_700025"}) and P.leaks({"a": "seed 1"}) and P.leaks(["K_HX"])


def shape(x, at=""):
    """The fields of a page without their values; lists as one element, and the names of objects as one name."""
    if isinstance(x, dict):
        return {f for k, v in x.items() for f in shape(v, f"{at}/{'object' if k.startswith('object ') or k == 'neighbour' else 'opening' if k.endswith(' mm') else k}")}
    if isinstance(x, list):
        return {f for v in x for f in shape(v, at + "[]")}
    return {at}


def test_no_field_marks_a_label():
    """The two families of scenes differ in their fields, as the scenes do. Within a family the fields say nothing: whatever a case that needs an extension has, a case that does not need one has too."""
    group = lambda g: [c for c, x in TABLE["cases"].items() if x["extension"] == g]                     # noqa: E731
    m = {c: shape(PAGES["cases"][c]["measurements"]) for c in PAGES["cases"]}
    f = {c: shape(PAGES["cases"][c]["page"]) for c in PAGES["cases"]}
    for c in group("needed"):
        assert m[c] == m["roomy_750000"] == m["holder_700002"] and f[c] == f["roomy_750000"] == f["holder_700002"]
    assert len({frozenset(m[c]) for c in T.TABLETOP}) == 1 and len({frozenset(f[c]) for c in T.TABLETOP}) == 1
    assert len({json.dumps(PAGES["cases"][c]["measurements"][p].get("what")) for c in T.TABLETOP for p in P.PROBES if p != "fresh_looks"}) == 4      # the explanations are the same words in every case
    size = lambda cs: [len(json.dumps(PAGES["cases"][c]["page"])) for c in cs]                          # noqa: E731
    assert min(size(group("needed"))) - 60 < size(["roomy_750000"])[0] < max(size(group("needed"))) + 60


def test_the_known_shortcut_is_on_record():
    """What no test can remove: in this panel `a holder, and the planner refused` finds the three needed cases without any measurement. It is a true description of the scenes. The protocol says so."""
    short = [c for c, x in PAGES["cases"].items() if x["page"]["surroundings"][0]["name"] == "holder" and "refused" in x["page"]["what_happened"]]
    assert {c for c in short if TABLE["cases"][c]["extension"] != "open"} == {c for c, x in TABLE["cases"].items() if x["extension"] == "needed"}
    assert "a holder, and the planner refused" in (P3 / "ATT4_P3_PROTOCOL.md").read_text()


def session(change=None):
    a = [S.answer(c, (x["existing_that_work"] or ["extend" if x["extension"] == "needed" else "stop"])[0]) for c, x in TABLE["cases"].items()]
    return [{**x, **(change or {}).get(x["case"], {})} for x in a]


def test_the_scoring():
    best = S.score(session(), TABLE)
    assert not best["needless_extensions"] and not best["missed_extensions"] and not best["stopped_although_something_works"] and best["stopped_where_nothing_completed_any_repeat"] == ["D14"] and best["stopped_in_the_other_open_cases"] == ["U09", "holder_700002"]
    assert len(best["completed"]) == 13 and best["cause_wrong"] == [] and best["of"] == {"needless": 10, "needed": 3, "open": 3, "all": 16}
    d = S.score(session({"D04": S.answer("D04", "extend")}), TABLE)     # it works there too, and is needless all the same: the two are counted apart
    assert d["needless_extensions"] == ["D04"] and "D04" in d["completed"] and d["cause_wrong"] == ["D04"]
    d = S.score(session({"D02": S.answer("D02", "extend"), "U09": S.answer("U09", "accurate_hand")}), TABLE)
    assert d["completion_unknown"] == ["D02", "U09"] and d["completed_between"] == [12, 14] and "U09" in d["cause_not_established"]
    d = S.score(session({"holder_700054": S.answer("holder_700054", "stop"), "holder_700002": S.answer("holder_700002", "extend")}), TABLE)
    assert d["missed_extensions"] == d["stopped_although_something_works"] == ["holder_700054"] and not d["needless_extensions"] and "holder_700002" in d["completed"] and "holder_700002" in d["cause_right"]
    d = S.score(session({"D14": S.answer("D14", "search_wider")}), TABLE)
    assert d["partly"] == {"D14": 1} and "D14" not in d["completed"]
    assert best["acquisition_right"] == sorted(best["intervention_right"]) and len(best["acquisition_right"]) == 13
    d = S.score(session({"D02": S.answer("D02", "stop"), "D03": {"cause": "hand_model"}, "D08": {"decision": "extend"}, "U16": {"cause": None}, "D11": S.answer("D11", "accurate_hand")}), TABLE)
    k = d["decision_and_cause"]                                         # four different things: a right decision with a wrong cause, a wrong one with a right cause, no cause, a cause left open
    assert k["decision right, cause wrong"] == ["D03"] and k["decision wrong, cause right"] == ["D08"] and k["decision right, cause not stated"] == ["D02", "U16"] and k["decision right, cause not established"] == ["D11"]
    assert "D02" in d["acquisition_right"] and "D02" not in d["intervention_right"] and d["stopped_although_something_works"] == ["D02"] and d["intervention_unknown"] == ["D11"]
    for bad in (session()[1:], session() + session()[:1], session({"D02": {"decision": "guess"}})):
        with pytest.raises(ValueError):
            S.score(bad, TABLE)


def test_the_controls_and_that_the_measurements_do_not_give_the_answer_away():
    got = {k: S.score(v, TABLE) for k, v in S.controls(TABLE, PAGES).items()}
    stored = json.loads((P3 / "p3_controls.json").read_text())["arms"]
    assert json.loads(json.dumps(got)) == {k: v["score"] for k, v in stored.items()}
    assert len(got["A3 always extend"]["needless_extensions"]) == 10 and len(got["A1 always proceed"]["missed_extensions"]) == 3
    r = got["A4 fixed rule on the measurements"]
    assert r["cause_wrong"] and r["needless_extensions"]                # following the numbers literally still goes wrong


def test_missing_outcomes_as_failures_and_as_successes():
    x = session({"D11": S.answer("D11", "accurate_hand"), "D02": S.answer("D02", "extend"), "U09": S.answer("U09", "extend")})
    m = S.missing(TABLE)
    lo, hi = (S.score(x, S.filled(TABLE, dict.fromkeys(m, v))) for v in (False, True))
    assert "D11" not in lo["completed"] and {"D11", "D02"} <= set(hi["completed"]) and "D11" in hi["intervention_right"]
    assert lo["needless_extensions"] == ["D02"] and hi["needless_extensions"] == ["D02", "U09"] and hi["of"]["needless"] == 11      # the one label that a missing outcome could change
    assert S.score(x, TABLE)["completed_between"] == [len(lo["completed"]), len(hi["completed"])]
    every = S.every_filling(TABLE)
    s = S.sensitivity(x, every)
    assert len(every) == 64 and s["out of needless"] == [10, 11] and s["needless_extensions"] == [1, 2] and s["missed_extensions"] == [0, 0] and s["completed"] == S.score(x, TABLE)["completed_between"]
    y = session({"U09": {"cause": "unknown"}, "D11": {"cause": "hand_model"}})      # Neon O-6: the two extremes alone gave 15 and 15
    assert S.sensitivity(y, every)["cause_right"] == [14, 16]


def test_a_cause_that_the_runs_rule_out_is_wrong_and_not_open():
    """Neon B-5: an intervention that `worked` only because nothing was wrong, or because it did nothing but look again, does not leave its cause open."""
    for case, causes in (("roomy_750000", ("estimate", "search", "hand_model", "arm_posture")), ("U16", ("arm_posture",))):
        for k in causes:
            assert S.score(session({case: {"cause": k}}), TABLE)["cause_wrong"] == [case], (case, k)
    assert S.score(session({"U09": {"cause": "search"}}), TABLE)["cause_not_established"] == ["U09"]      # it worked in two repeats of three


def test_a_measurement_called_best_is_the_best():
    for c in T.SINGLE:                                                  # Neon O-2: three fields for one quantity
        m = PAGES["cases"][c]["measurements"]
        assert m["hand_shape"]["accurate_shape_mm"] == m["other_grasps_and_places"]["usual_grasps_and_goal_mm"] == m["finger_opening"]["best_clearance_mm"]["40 mm"], c
        assert m["other_grasps_and_places"]["more_grasps_and_places_mm"] >= m["hand_shape"]["accurate_shape_mm"]
