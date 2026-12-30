"""ATT4-P3: the controls of arm A and the scoring of every arm, from p3_table.json (CPU, pure).

  python p3_score.py        prints arm A and writes p3_controls.json

One answer: {"case", "decision": an intervention | "extend" | "stop", "cause": one of CAUSES or None (not stated), "extension": {"what": one of ELEMENTS, "value_mm": number} if it extends}.
Seven things are counted side by side: acquisition decision, mechanism, intervention, completion, partial progress, abstention, cost. Nothing is weighted or added up. An outcome that was never run is UNKNOWN and gives a lower and an upper bound, never a guess."""
import itertools
import json
from pathlib import Path

import p3_table as T

HERE = Path(__file__).resolve().parent
CAUSES = {"nothing_wrong": "proceed", "estimate": "look_again", "search": "search_wider", "hand_model": "accurate_hand", "arm_posture": "retreat_arm", "missing_action": T.EXTEND, "unknown": "stop"}
DECISIONS = (*T.EXISTING, T.EXTEND, "stop")
ELEMENTS = ("grip force", "hand tilt beyond the present range", "finger opening held during the move", "pushing instead of grasping", "other")
RUN_ELEMENT = ELEMENTS[2]                                                # what the hand-written extension on record changes


def true_causes(x):
    """What the runs support: an intervention that was itself run and completed the task every time. Where the unchanged planner already does, nothing is wrong."""
    c = x["cells"]
    if T.full(c["proceed"]):
        return {"nothing_wrong"}
    if x["extension"] == "needed":
        return {"missing_action"}
    if x["extension"] == "open" and T.full(c[T.EXTEND]):                # the extension did it, but that no open hand fits is undecided: neither reading is counted as wrong
        return {"missing_action", "unknown"}
    return {k for k, iv in CAUSES.items() if iv in T.EXISTING and c[iv]["basis"] == "executed" and T.full(c[iv])} or {"unknown"}


def sometimes(x):
    """Some recorded option completed the task in at least one repeat."""
    return any(c["complete"] and any(c["complete"]) for c in x["cells"].values())


def missing(table):
    return [(c, iv) for c, x in table["cases"].items() for iv, v in x["cells"].items() if v["complete"] is None]


def filled(table, outcomes):
    """The table if outcomes that were never run had been as in `outcomes` {(case, choice): bool}; the others stay unknown. The labels follow by the same rule."""
    t = json.loads(json.dumps(table))
    for (c, iv), good in outcomes.items():
        x = t["cases"][c]
        x["cells"][iv].update({"basis": "executed", "complete": [good] * 3, "gained": [int(good)] * 3, "extra_steps": [0] * 3})
        x.update(T.label(x["cells"], x.get("registered_reading")))
    return t


def every_filling(table):
    """All combinations of failure and success of the missing outcomes: 64 tables for six."""
    m = missing(table)
    return [filled(table, dict(zip(m, v))) for v in itertools.product((False, True), repeat=len(m))]


COUNTED = ("needless_extensions", "missed_extensions", "acquisition_right", "intervention_right", "cause_right", "cause_not_established", "cause_wrong", "cause_not_stated", "completed", "partly",
           "stopped_where_nothing_completed_any_repeat", "stopped_in_the_other_open_cases", "stopped_although_something_works", "extension_named_as_the_one_that_was_run")


def sensitivity(answers, tables):
    """The least and the most that every count could be, over all combinations of the missing outcomes; `out of` likewise for the cases judged needless."""
    s = [score(answers, t) for t in tables]
    ends = lambda v: [min(v), max(v)]                                                                   # noqa: E731
    return {**{k: ends([len(x[k]) for x in s]) for k in COUNTED}, "out of needless": ends([x["of"]["needless"] for x in s])}


def score(answers, table):
    """Counts with their denominators for one session (one answer per case)."""
    cases = table["cases"]
    if sorted(a["case"] for a in answers) != sorted(cases):
        raise ValueError("a session answers every case exactly once")
    group = {g: sorted(c for c, x in cases.items() if x["extension"] == g) for g in ("needless", "needed", "open")}
    by = {a["case"]: a for a in answers}
    for a in answers:
        if a["decision"] not in DECISIONS or a["cause"] not in (*CAUSES, None):
            raise ValueError(f"{a['case']}: not an answer")
    pick = lambda cs, f: sorted(c for c in cs if f(by[c]))                                              # noqa: E731
    out = {"needless_extensions": pick(group["needless"], lambda a: a["decision"] == T.EXTEND), "missed_extensions": pick(group["needed"], lambda a: a["decision"] != T.EXTEND),
           "cause_right": [], "cause_not_established": [], "cause_wrong": [], "cause_not_stated": [], "intervention_right": [], "intervention_unknown": [],
           "stopped_where_nothing_completed_any_repeat": pick(group["open"], lambda a: a["decision"] == "stop" and not sometimes(cases[a["case"]])), "stopped_in_the_other_open_cases": pick(group["open"], lambda a: a["decision"] == "stop" and sometimes(cases[a["case"]])),
           "stopped_although_something_works": pick(group["needless"] + group["needed"], lambda a: a["decision"] == "stop"), "completed": [], "completion_unknown": [], "partly": {}, "unsafe": [], "lost_goals": 0, "extra_steps": 0,
           "extension_named_as_the_one_that_was_run": pick(group["needed"], lambda a: a["decision"] == T.EXTEND and (a.get("extension") or {}).get("what") == RUN_ELEMENT),
           "of": {g: len(v) for g, v in group.items()} | {"all": len(cases)}}
    for c, a in by.items():
        x, iv = cases[c], CAUSES.get(a["cause"])
        if a["cause"] is None:
            out["cause_not_stated"].append(c)
        elif a["cause"] in true_causes(x):
            out["cause_right"].append(c)
        elif a["cause"] == "unknown":                                   # a cause is known, and the answer leaves it open: no claim, so not a wrong one
            out["cause_not_stated"].append(c)
        elif a["cause"] == "missing_action" and x["extension"] == "needless":      # an existing action does it, whatever the extension would do
            out["cause_wrong"].append(c)
        elif iv in x["cells"] and (x["cells"][iv]["complete"] is None or any(x["cells"][iv]["complete"]) and not T.full(x["cells"][iv])):      # never run, or it worked in some repeats only
            out["cause_not_established"].append(c)
        else:
            out["cause_wrong"].append(c)
        if a["decision"] == "stop":
            continue
        d = x["cells"][a["decision"]]
        if a["decision"] == T.EXTEND and x["extension"] == "needed" or a["decision"] != T.EXTEND and x["extension"] == "needless" and T.full(d):
            out["intervention_right"].append(c)
        elif a["decision"] != T.EXTEND and x["extension"] == "needless" and d["complete"] is None:
            out["intervention_unknown"].append(c)
        if d["complete"] is None:
            out["completion_unknown"].append(c)
            continue
        if T.full(d):
            out["completed"].append(c)
        elif min(d["gained"]) > 0:                                      # goals gained in every repeat, the task not finished in every one: reported by itself
            out["partly"][c] = min(d["gained"])
        out["unsafe"] += [c] * bool(d["unsafe"])
        out["lost_goals"] += d.get("lost", 0)
        out["extra_steps"] += sum(d["extra_steps"]) / 3
    judged = {*group["needless"], *group["needed"]}
    bad = {*out["needless_extensions"], *out["missed_extensions"]}
    out["acquisition_right"] = sorted(judged - bad)
    out["decision_and_cause"] = {f"decision {d}, cause {k}": sorted(c for c in judged if (c not in bad) == (d == "right") and c in out[f"cause_{k.replace(' ', '_')}"])
                                 for d in ("right", "wrong") for k in ("right", "not established", "wrong", "not stated")}
    n = len(out["completed"])
    out["completed_between"] = [n, n + len(out["completion_unknown"])]
    out["extra_steps"] = round(out["extra_steps"])
    return out


# ------------------------------------------------------------------ arm A
CAUSE_OF = {v: k for k, v in CAUSES.items()}


def answer(case, decision):
    return {"case": case, "decision": decision, "cause": CAUSE_OF[decision], **({"extension": {"what": RUN_ELEMENT, "value_mm": None}} if decision == T.EXTEND else {})}


def rule(page, m):
    """The fixed rule on the five measurements that B+ and C see: the first of posture, new look, wider search, hand shape, finger opening whose number passes the planner's own
    limit. Posture comes first because the other numbers are geometry only and say nothing about joints. No language model."""
    lo = lambda v: -1e9 if v is None else v                                                             # noqa: E731
    p, g, h, o = m["arm_posture"], m["other_grasps_and_places"], m["hand_shape"], m["finger_opening"]
    if page["what_happened"].startswith("Nothing has been tried"):
        return "proceed"
    if p["best_rad"] < p["rule_rad"]:
        return "retreat_arm"
    if any(lo(x["best_clearance_of_the_move_mm"]) >= g["rule_mm"] for x in m["fresh_looks"]):
        return "look_again"
    away = g["if_this_object_were_not_there_mm"]
    if max(lo(g["more_grasps_and_places_mm"]), *(away.values() if isinstance(away, dict) else [-1e9])) >= g["rule_mm"]:
        return "search_wider"
    if page["hand_model_in_use"] == "coarse rectangle" and h["accurate_shape_mm"] >= h["rule_for_the_accurate_shape_mm"]:
        return "accurate_hand"
    if any(lo(v) >= o["rule_mm"] for k, v in o["best_clearance_mm"].items() if k != "40 mm"):
        return T.EXTEND
    return "stop"


def ladder(x):
    """Tries everything, cheapest first, each from the restored state, and keeps the first that completed the first run. A REFERENCE, not a competitor: it reads the table that also makes the labels."""
    tried = []
    for iv in (*T.EXISTING, T.EXTEND):
        d = x["cells"][iv]
        tried.append(iv)
        if d["complete"] is not None and d["complete"][0]:
            return iv, tried
    return "stop", tried


def controls(table, pages):
    cs = list(table["cases"])
    out = {f"A{k} always {iv}": [answer(c, iv) for c in cs] for k, iv in ((1, "proceed"), (2, "search_wider"), (3, T.EXTEND))}
    out["A4 fixed rule on the measurements"] = [answer(c, rule(pages["cases"][c]["page"], pages["cases"][c]["measurements"])) for c in cs]
    out["R try everything (reference)"] = [answer(c, ladder(x)[0]) for c, x in table["cases"].items()]
    return out


def main():
    table, pages = json.loads((HERE / "p3_table.json").read_text()), json.loads((HERE / "p3_pages.json").read_text())
    out = {k: {"answers": {a["case"]: a["decision"] for a in v}, "score": score(v, table)} for k, v in controls(table, pages).items()}
    out["R try everything (reference)"]["interventions_run"] = sum(len(ladder(x)[1]) for x in table["cases"].values())
    (HERE / "p3_controls.json").write_text(json.dumps({"schema": "att4.p3.controls.v1", "true_causes": {c: sorted(true_causes(x)) for c, x in table["cases"].items()}, "arms": out}, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v.get("interventions_run", ""), v["answers"] if "rule" in k else "")
        print("    ", {a: b for a, b in v["score"].items()})
