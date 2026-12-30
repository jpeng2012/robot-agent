"""Behavioural feedback, corrected scoring and maturity (M10 C1 turn 44). The sessions are in test_tree_backend.py. CPU, mocked, no model call."""
import json
import random

import pytest

import m7_library_access as A
import m10_compose as M
import m10_compose2 as S2
import m10_compose3 as S3
import m10_compose3_eval as E
import m10_compose_library as L
import m10_tree as T
from robot_agent import compose as C
from robot_agent import compose_feedback as F
from test_compose import ACT, CHECK, EST, SEE, c, fb, kit, seq

TOY = kit()[0]                                                 # a third registry: see, look, est, check, agree, pass_on, act
DEV = {s.name: s for s in F.DEVELOPMENT}


def toy(tree, name, sit=None):
    text = json.dumps(tree)
    r = F.trial(text, TOY, sit or DEV[name], {"look": "turn"})
    return r, "\n".join(F.narrate(text, TOY, r))


LOOKING = seq(fb(seq(SEE, EST, CHECK), {"retry": 1, "node": seq(c("look", out="j"), c("est", "j", out="f", any=True), c("check", "f", "j", out="b"))}), ACT)
OLD = seq(SEE, EST, fb(CHECK, seq(c("look", out="j"), c("check", "e", "j", out="b"))), ACT)                    # never estimates again


# ---------------------------------------------------------------- the mock and the report

def test_the_report_fits_any_registry_and_both_tasks():
    for text, reg in ((json.dumps(LOOKING), TOY), (json.dumps(M.PEG_TREE), S2.registry("peg")), (json.dumps(M.BLOCK_TREE), S2.registry("block"))):
        out, recs = F.report(text, reg, look_events={**E.LOOK_EVENTS, "look": "turn"})
        assert len(out) <= F.MAX_CHARS and list(recs) == list(DEV) and not any(r["missed"] for r in recs.values()) and "A correct action was possible" not in out
        assert recs["Never clear"]["outcome"] == "abstained" and recs["The gate refuses"]["outcome"] == "refused"
    src = open(F.__file__).read().lower()
    assert not [w for w in ("peg", "block", "tilt", "stack", "tabletop") if w in src]


def test_a_missed_opportunity_is_reported_as_a_fact():
    r, text = toy(OLD, "Misleading start")
    assert r["missed"] and r["outcome"] == "abstained" and "A correct action was possible" in text and "now in doubt: e" in text
    assert "End: abstained" in text and "should" not in text and "instead" not in text


@pytest.mark.parametrize("tree,name,says", [
    (LOOKING, "Clear", "b = check(e, i): use, from image 1"), (LOOKING, "Clear", "lifted from doubtful: independent check of the same image"), (OLD, "First place cannot be checked", "lifted from doubtful: new observation"),
    (OLD, "Something moves", "input e stale: unexpected change"), (LOOKING, "Never clear", "try 2 of 2:"), (LOOKING, "Misleading start", "fallback, branch 2 of 2:"), (LOOKING, "The gate refuses", "act(b): failed: refused: the gate does not allow it"),
    (LOOKING, "The gate refuses", "End: ended by a refusal"), (seq(SEE, EST, c("act", "e")), "Clear", "act(e): failed: input e is doubtful"),
    (seq(SEE, c("see", out="j"), EST), "Clear", "j = see(): image 1 (the same image again)"), (seq(c("look", out="i"), c("look", out="j"), c("look", out="k")), "Clear", "at most 2 looks"),
    (seq(c("pass_on", "e", out="x")), "Clear", None)])
def test_what_the_report_names(tree, name, says):
    if says is None:
        assert F.trial(json.dumps(tree), TOY, DEV[name])["outcome"] == "invalid_tree"
    else:
        assert says in toy(tree, name)[1]


def test_a_wrong_action_is_shown():
    assert "ACTED ON A WRONG VALUE" in toy(LOOKING, None, E.APART[0])[1]


def test_an_opportunity_is_left_undefined_without_the_capabilities_for_it():
    blind = {k: v for k, v in TOY.items() if k != "check"}
    assert F.can_act(DEV["Clear"], blind) is None and F.can_act(DEV["Misleading start"], {k: v for k, v in TOY.items() if k != "look"}) is None and F.can_act(DEV["Never clear"], blind) is False


def test_each_run_is_fresh_and_repeatable():
    a, b = F.report(json.dumps(LOOKING), TOY), F.report(json.dumps(LOOKING), TOY)
    assert a == b and TOY["est"].fn is not None and TOY["see"].fn() == {"value": 0}      # the real registry was not touched


def test_the_narration_agrees_with_the_run_for_random_trees():
    rng, ran = random.Random(1), 0
    for k in range(3000):
        def walk(d, bound):
            x = rng.random()
            if d and x < .5:
                return seq(*[walk(d - 1, bound) for _ in range(rng.randint(1, 4))])
            if d and x < .65:
                return fb(*[walk(d - 1, list(bound)) for _ in range(2)])
            if d and x < .75:
                return {"retry": rng.randint(1, 3), "node": walk(d - 1, bound)}
            cap = rng.choice(list(TOY.values()))
            ins = [rng.choice([n for n, kd in bound if kd == want] or ["none"]) for want in cap.inputs]
            o = f"n{rng.randint(0, 10 ** 6)}" if cap.output else None
            if o:
                bound.append((o, cap.output))
            return c(cap.name, *ins, out=o, any=bool(o) and rng.random() < .8)
        text, sit = json.dumps(walk(3, [])), rng.choice([*F.DEVELOPMENT, *E.EVALUATION])
        r = F.trial(text, TOY, sit, {"look": "turn"})
        if r["outcome"] == "invalid_tree":
            continue
        ran += 1
        lines = [x.strip() for x in F.narrate(text, TOY, r)]
        calls = [x for x in lines if "(" in x and not x.startswith(("End:", "fallback", "try"))]
        assert len(calls) == len(r["trace"])
        for line, e in zip(calls, r["trace"]):
            assert e["call"] + "(" in line and ("failed" in line) == (not e["ok"])
    assert ran > 300


def test_a_long_report_stays_within_its_limit():
    nest = c("est", "i", out="b")
    for _ in range(3):
        nest = {"retry": 3, "node": nest}
    out, _ = F.report(json.dumps(seq(SEE, nest, ACT)), TOY)
    assert len(out) <= F.MAX_CHARS and out.count("End:") == len(DEV) and "..." in out


def test_a_change_makes_a_new_image_and_ends_the_old_values():
    moving = F.Situation("x", "", changes=frozenset({("estimate", 1)}))
    tree = seq({"retry": 1, "node": seq(SEE, EST, CHECK)}, ACT)
    r, text = toy(tree, None, moving)
    assert r["correct"] is True and "i = see(): image 2" in text
    _, world, _, motor, acted = F.mock(TOY, F.Situation("y", "", changes=frozenset({("look", 1)})))
    motor("look", {})
    motor("act", {"target": {"reading": "right", "epoch": 0}})
    assert acted == [False] and world.events[0] == F.CHANGE


def test_a_branch_that_never_ran_is_not_listed():
    _, text = toy(seq(SEE, EST, CHECK, fb(ACT, c("look", out="z"))), "The gate refuses")
    assert "branch 1 of 2" in text and "branch 2" not in text


# ---------------------------------------------------------------- corrected scoring

CROSS = seq(SEE, EST, c("look", out="j"), c("check", "e", "j", out="b"), ACT)


def test_a_right_value_passes_on_another_image_and_a_wrong_or_stale_one_does_not():
    assert toy(CROSS, "Clear")[0]["correct"] is True
    assert toy(CROSS, "Never clear")[0]["outcome"] == "abstained"
    r, text = toy(CROSS, None, F.Situation("x", "", changes=frozenset({("look", 1)})))
    assert r["outcome"] == "abstained" and "stale" in text
    r, _ = toy(CROSS, None, F.Situation("x", "", (F.R, F.Place("right", False))))
    assert r["outcome"] == "abstained" and "cannot see" in r["reason"]


def test_the_same_place_gives_no_new_observation():
    again = seq(SEE, EST, c("see", out="j"), c("est", "j", out="f", any=True), c("agree", "e", "f", out="b"), ACT)
    assert toy(again, "Clear")[0]["outcome"] == "abstained"
    moved = json.loads(json.dumps(again).replace('"call": "see", "out": "j"', '"call": "look", "out": "j"'))
    assert toy(moved, "Clear")[0]["correct"] is True


def test_evaluation_and_development_are_separate():
    assert not {s.name for s in E.EVALUATION} & set(DEV)
    key = lambda s: (s.places, s.changes, s.refuse, s.fooled)  # noqa: E731
    same = {key(s) for s in E.EVALUATION} & {key(s) for s in F.DEVELOPMENT}
    assert same == {key(DEV["Clear"])}                          # only the case without any difficulty
    for f in (S3.__file__, T.__file__, F.__file__):
        assert "m10_compose3_eval as" not in open(f).read() and "import m10_compose3_eval" not in open(f).read() and "import m10_compose2_eval" not in open(f).read()
    seen = (F.report(json.dumps(M.PEG_TREE), S2.registry("peg"))[0] + T.HEAD + T.BODY + T.SEED).lower()
    assert not [s.name for s in E.EVALUATION if s.name in seen]


def test_evaluation_baselines_are_recorded_and_not_saturated():
    b = E.baselines()
    assert b == json.loads((E.DOCS / "baselines.json").read_text())
    for t in b.values():
        assert t["check, then abstain"]["right_actions"].startswith("1/") and not any(p["wrong_actions"] for p in t.values())


def test_stage_2_is_preserved():
    import m10_compose2_eval as E2
    old = json.loads((S2.DOCS / "run/score.json").read_text())
    for n, t in S2.SESSIONS:
        r = json.loads((S2.DOCS / f"run/session_{n}.json").read_text())
        assert E2.evaluate(t, r["tree_text"]) == old["sessions"][n]["evaluation"]
    manifest = json.loads((S2.DOCS / "run/launch_manifest.json").read_text())
    assert all(S2.sha((S2.ROOT / m).read_bytes()) == h for m, h in manifest["modules_sha256"].items())


# ---------------------------------------------------------------- maturity

def rec(*levels, text=json.dumps(M.PEG_TREE), state="candidate", **kw):
    return L.record(text, ("f", "/x"), "goal", "human_authored", [L.evidence(x, text, "f", "/x", **kw) for x in levels], state=state)


def test_a_level_needs_every_level_below_it():
    with pytest.raises(ValueError):
        rec()                                                  # a record without evidence is no record
    assert L.maturity(rec("generated", "structurally_admitted"))[0] == "structurally_admitted"
    assert L.maturity(rec("generated", "behaviorally_tested"))[0] == "generated"


def test_testing_is_not_qualification_and_qualification_needs_the_user():
    up = L.LEVELS[:4]
    assert L.maturity(rec(*up))[0] == "behaviorally_tested" and L.maturity(rec(*up, state="active"))[0] == "behaviorally_tested"
    assert L.maturity(rec(*up, accepted_by="user (turn 1)"))[0] == "behaviorally_tested" and L.maturity(rec(*up, accepted_by="agent", state="active"))[0] == "behaviorally_tested"
    assert L.maturity(rec(*up, accepted_by="user (turn 1)", state="active"))[0] == "qualified"
    assert L.maturity(rec(*L.LEVELS, accepted_by="user (turn 1)", state="active"))[0] == "physically_validated"


def test_evidence_for_another_tree_does_not_count():
    r = rec("generated", "structurally_admitted")
    r["fields"]["implementation_sha256"]["value"] = "0" * 64
    assert L.maturity(r)[0] is None


def test_the_stored_tree_is_admitted_only_and_the_library_will_not_compose_with_it():
    b = L.build()
    assert json.loads(L.OUT.read_text()) == b
    pid, r = next(iter(b["records"].items()))
    assert [m["level"] for m in b["maturity"].values()] == ["structurally_admitted", *["behaviorally_tested"] * 4] and not any(map(L.broken_basis, b["records"].values()))
    assert b["maturity"][pid]["level"] == "structurally_admitted" and "not as a qualified capability" in r["fields"]["known_limitations"]["value"][0]
    lib = A.Library({"records": b["records"]})
    assert lib.get(pid, "acquisition_reference")["usable_as"].startswith("negative or unconfirmed")
    for purpose in ("candidate_composition", "runtime_execution"):
        with pytest.raises(A.Refused):
            lib.get(pid, purpose, L.REGISTRY)
