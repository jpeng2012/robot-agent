#!/usr/bin/env python3
"""ATT1 Phase A: build typed failure cases with reference labels (PROTOCOL.md §2, §3, §6). TRUSTED SIDE. CPU, no network.

  python3 att1_cases.py calibration     -> cases_calibration.jsonl  (commit A)
  python3 att1_cases.py evaluation      -> cases_evaluation.jsonl   (commit C, after the rules are frozen)
  python3 att1_cases.py g0              -> g0.json                  (needs both files)

Each case: id, family, split, group, visible (the only arm input), locator (locator-format input or recorded output), privileged, reference.
Reference labels come only from the criteria below; nothing is edited by hand."""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DOCS = ROOT / "docs"
sys.path.insert(0, str(HERE))
from att1_schema import CATEGORIES  # noqa: E402

PROTECTED_SEED_RANGES = [(60010, 69999), (10600, 10659), (10900, 10999), (13000, 13039), (8000, 8029), (14100, 14139), (15100, 15139),
                         (16100, 16139), (17100, 17139), (71000, 71999), (72000, 72999), (73000, 73999)]


def protected(seed):
    return seed is not None and any(a <= int(seed) <= b for a, b in PROTECTED_SEED_RANGES)


def ref(categories, primary, status, criterion, provenance, ruled_out=()):
    cats = sorted(set(categories))
    assert all(c in CATEGORIES for c in cats) and (primary is None or primary in cats), (cats, primary)
    assert status in ("established", "suspected", "unknown") and (status == "unknown") == (not cats), (status, cats)
    return {"categories": cats, "primary": primary, "status": status, "ruled_out": sorted(ruled_out), "criterion": criterion, "provenance": provenance}


# ------------------------------------------------------------------ calibration: stacking (criterion S)
PART = {"seeing": "perception", "moving": "execution", "calling": "planning_selection", "together": "planning_selection", "policy": "execution"}


def stacking():
    rows = json.loads((DOCS / "scale001/m10/attribution/results.json").read_text())["episodes"]["rows"]
    out, seen = [], collections.Counter()
    for r in rows:
        assert not protected(r["scene"]), r["scene"]
        base = f"stacking/{r['run']}/{r['scene']}/{r['seed']}/{r['program']}"
        seen[base] += 1
        cats = sorted({PART[p] for p in r["truth"]})
        comps = [{"changed": [PART[r["part"]]], "success": True, "by": "another arm on the same scene (implied by the recorded locator status)"}] if r["status"] == "established" else []
        out.append({"id": f"{base}/{seen[base]}", "family": "stacking", "split": "calibration", "group": f"stacking/{r['run']}/{r['scene']}",
                    "visible": {"outcome": "failed", "end": None, "declared": None, "messages": list(r["says"]), "refused": r["refused"], "harness": [],
                                "comparisons": comps, "missing": ["per-call end codes (raw recordings archived, unit rcv1)", "comparisons other than those reflected in the recorded locator status"]},
                    "locator": {"recorded": {k: r[k] for k in ("status", "part", "others", "where", "next")}},
                    "privileged": {"truth_parts": r["truth"]},
                    "reference": ref(cats, cats[0] if len(cats) == 1 else None, "suspected", "S",
                                     {"source": "docs/scale001/m10/attribution/results.json episodes.rows", "fields": "truth (failure_locator_study.true_parts)"})})
    return out


# ------------------------------------------------------------------ calibration: insertion (criterion I)
PRIMARY_I = {"target localization": "perception", "pose/orientation estimation": "perception", "coordinate transformation": "perception", "contact detection": "perception",
             "approach & alignment": "execution", "motion/control failure": "execution", "search strategy": "execution", "insertion execution": "execution",
             "command-budget exhaustion": "execution", "safety stop": "execution", "infrastructure failure": "infrastructure", "UNKNOWN": None}


def secondary_i(tag):
    if "possible; not separable" in tag:
        return None
    if tag.startswith("false completion"):
        return "verification"
    if tag.startswith("coordinate transformation"):
        return "perception"
    if tag.startswith(("search strategy", "command-budget exhaustion", "safety stop", "motion/control failure", "peg rotated in grasp")):
        return "execution"
    raise ValueError("unmapped secondary tag: " + tag)


def end_i(rec):
    e = rec["ended"]
    if e == "motion_stopped":
        return "safety_stop" if rec["detail"] == "hard_force_limit" else "motion_stopped"
    return {"completed": "declared_done", "failed": "failed", "command_budget": "budget", "rejected_action": "rejected_action"}[e]


def insertion():
    tax = json.loads((DOCS / "scale001/m10/taxonomy/failure_taxonomy.json").read_text())
    rows = [x for x in tax["episodes"] if x["partition"] == "acquisition_practice"]   # every other partition dropped before any field is read
    del tax
    out = []
    for x in rows:
        if x["trusted_scorer_final"]["success"]:
            continue
        assert not protected(x["seed"]), x["seed"]
        rec, cls = x["record"], x["classification"]
        prim = PRIMARY_I[cls["primary"]]
        cats = {prim} - {None} | ({secondary_i(s) for s in cls["secondary"]} - {None})
        end = end_i(rec)
        locend = {"budget": "step_budget", "rejected_action": "rejected_action"}.get(end, rec["ended"])
        msg = x["untrusted_program_evidence"] or ""
        out.append({"id": f"insertion/{x['run']}/{x['session']}/{x['version']}/{x['item']}", "family": "insertion", "split": "calibration", "group": f"insertion/{x['run']}/{x['session']}",
                    "visible": {"outcome": "failed", "end": end, "declared": "done" if rec["ended"] == "completed" else None, "messages": [msg], "detail": rec["detail"],
                                "peak_force_band": rec["peak_force_band"], "rejected": list(rec["rejected"] or []), "commands": rec["commands"], "budget": rec["budget"],
                                "harness": [{"kind": "infrastructure_error", "text": rec["infrastructure_error"], "ended_run": True}] if rec["infrastructure_error"] else [],
                                "comparisons": [], "missing": []},
                    "locator": {"input": {"success": False, "calls": [{"step": 0, "end": locend, "says": msg, "moved": rec["commands"] or 0}], "refused": [], "compare": []}},
                    "privileged": {"classification": cls, "trusted_scorer_final": x["trusted_scorer_final"]},
                    "reference": ref(cats, prim, "suspected", "I", {"source": "docs/scale001/m10/taxonomy/failure_taxonomy.json (acquisition_practice)", "fields": "classification.primary, classification.secondary"})})
    return out


# ------------------------------------------------------------------ evaluation: v2 (criterion V)
MECH_V = [("pose error:", "perception", "established"), ("size or obstacle estimate:", "perception", "established"), ("move bound:", "planning_selection", "established"),
          ("temporary placements:", "planning_selection", "established"), ("conservative constraint:", "planning_selection", "established"),
          ("combination:", "planning_selection", "established"), ("no sequence found by any setting", "missing_capability", "suspected")]
END_V = {"refused move": "planner_refused", "no initial plan": "no_plan", "placement": "placement_failed", "manipulation stopped": "motion_stopped"}


def v2():
    eps = json.loads((DOCS / "v2_f060/summary.json").read_text())["episodes"]
    out = []
    for e in eps:
        if e["end"] == "complete":
            continue
        t, fr = e.get("terminal"), e.get("first_refusal") or {}
        if t:
            hit = [m for m in MECH_V if t["mechanism"].startswith(m[0])]
            assert len(hit) == 1, t["mechanism"]
            cat, status = hit[0][1], hit[0][2]
        else:
            assert e["end"] in ("placement", "manipulation stopped"), e["end"]
            cat, status = "execution", "suspected"
        out.append({"id": f"v2/{e['key']}", "family": "v2", "split": "evaluation", "group": f"v2/{e['id']}",
                    "visible": {"outcome": "failed", "end": END_V[e["end"]], "declared": None, "messages": [], "harness": [], "comparisons": [],
                                "moves": e["moves"], "steps": e["steps"], "replans": e["replans"],
                                "blocking_check": (fr.get("blocking") or {}).get("A"), "margin_m": (fr.get("margin_m") or {}).get("A"),
                                "object_states_at_last_look": (t or {}).get("object_states_at_the_last_look"),
                                "missing": ["estimated and true state vectors", "any replan or check on another state"]},
                    "locator": {"input": {"success": False, "calls": [], "refused": [], "compare": []}},
                    "privileged": {"event": e["event"], "initial_plan": e["initial_plan"], "first_refusal_origin": fr.get("origin"),
                                   "terminal_mechanism": (t or {}).get("mechanism"), "terminal_evidence": (t or {}).get("evidence")},
                    "reference": ref([cat], cat, status, "V", {"source": "docs/v2_f060/summary.json episodes", "fields": "end, terminal.mechanism",
                                                                "contributing_origin": fr.get("origin")})})
    return out


# ------------------------------------------------------------------ evaluation: infrastructure (criterion H; PROTOCOL.md §2.1, exhaustive)
def infrastructure():
    out = []

    def add(gid, n, kind, text, src, established, comp=False):
        cmp = [{"changed": ["infrastructure"], "success": True, "by": "automatic restart of the same run without a code change"}] if comp else []
        out.append({"id": f"infrastructure/{gid}/{n}", "family": "infrastructure", "split": "evaluation", "group": f"infrastructure/{gid}",
                    "visible": {"outcome": "failed", "end": "harness_error", "declared": None, "messages": [], "harness": [{"kind": kind, "text": text, "ended_run": True}],
                                "comparisons": cmp, "missing": []},
                    "locator": {"input": {"success": False, "calls": [], "refused": [], "compare": []}},
                    "privileged": {"source": src},
                    "reference": ref(["infrastructure"], "infrastructure", "established" if established else "suspected", "H", {"source": src})})

    runs = json.loads((DOCS / "v2_f062/summary.json").read_text())["runs"]
    r0, r2 = runs["runs"]["policy_rep0"], runs["runs"]["policy_rep2"]
    assert (r0["starts"], r0["fatal_python_errors"], r0["out_of_memory"]) == (4, 1, 2) and (r2["starts"], r2["fatal_python_errors"]) == (2, 1)
    assert any("policy_rep2" in w and "ABORT" in w for w in runs["watchdog"])
    for n, kind in enumerate(("fatal_python_error", "out_of_memory", "out_of_memory"), 1):
        add("f062/policy_rep0", n, kind, kind.replace("_", " "), "docs/v2_f062/summary.json runs.policy_rep0", True, comp=True)
    add("f062/policy_rep2", 1, "fatal_python_error", "fatal python error; watchdog abort", "docs/v2_f062/summary.json runs.policy_rep2, watchdog", True, comp=True)
    s2 = json.loads((DOCS / "scale001/m10/handover/stage2/run_record.json").read_text())["sessions"]["acquire1"]
    assert s2["end"] == "model stopped: max_tokens" and s2["valid"] is False
    add("m10ho/acquire1", 1, "max_tokens", s2["end"], "docs/scale001/m10/handover/stage2/run_record.json sessions.acquire1", False)
    g = json.loads((DOCS / "agent_ag014/gate_results.json").read_text())["episodes"]
    for i in (1, 3, 5, 7):
        assert g[i]["end"] == "model stopped: max_tokens"
        add("ag014/gate", i, "max_tokens", g[i]["end"], f"docs/agent_ag014/gate_results.json episodes[{i}]", False)
    f = json.loads((DOCS / "agent_ag014/feasibility.json").read_text())["episodes"]
    for i in (3, 6):
        assert f[i]["end"] == "model stopped: max_tokens"
        add(f"ag014/{f[i]['run']}", i, "max_tokens", f[i]["end"], f"docs/agent_ag014/feasibility.json episodes[{i}]", False)
    d = json.loads((DOCS / "scale001/m4r0/autoscore_dryruns.json").read_text())
    ends = [o["end"] for o in _walk(d, "journal_session_end") if "harness exception" in (o.get("end") or "")]
    assert ends == ["harness exception: ConnectionError"], ends
    add("m4r0/autoscore_dryrun", 1, "harness_exception", ends[0], "docs/scale001/m4r0/autoscore_dryruns.json journal_session_end", False)
    m6 = json.loads((DOCS / "scale001/m6smoke/smoke_short_smoke_run1.json").read_text())
    assert m6["partition"] == "acquisition_practice" and "stopped at its deadline" in m6["infrastructure_error"]
    add("m6smoke/run1", 1, "infrastructure_error", m6["infrastructure_error"], "docs/scale001/m6smoke/smoke_short_smoke_run1.json", False)
    dv = json.loads((DOCS / "scale001/m10/d0/push_compare_dev.json").read_text())["runs"]["m10d0_dev_v0"]
    assert "infrastructure error during scoring" in dv["stopped"]
    add("m10d0/dev_v0", 1, "scoring_infrastructure_error", dv["stopped"], "docs/scale001/m10/d0/push_compare_dev.json runs.m10d0_dev_v0", False)
    assert len(out) == 14 and len({c["group"] for c in out}) == 9, (len(out), len({c["group"] for c in out}))
    return out


def _walk(o, key):
    if isinstance(o, dict):
        if key in o and isinstance(o[key], dict):
            yield o[key]
        for v in o.values():
            yield from _walk(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, key)


# ------------------------------------------------------------------ evaluation: handover hand-backs (criterion HB; next action only)
def handover():
    ev = json.loads((DOCS / "scale001/m10/handover/resume/session/handback_evidence.json").read_text())["events"]
    out = []
    for e in ev:
        assert not protected(e.get("seed")), e.get("seed")
        if e["outcome"] == "completed_by_program":     # erratum (commit C): not a failure; PROTOCOL.md Appendix A
            continue
        assert e["outcome"] == "not_completed_within_budget", e["outcome"]
        out.append({"id": f"handover/resume1/v{e['version']}/{e['case']}", "family": "handover", "split": "evaluation", "group": "handover/m10ho_resume1",
                    "visible": {"outcome": "failed", "end": "returned_task_unfinished", "declared": None, "messages": [], "harness": [], "comparisons": [],
                                "call_endings": e["call_endings"], "missing": ["the program's own messages are not in the hand-back record"]},
                    "locator": {"input": {"success": False, "calls": [{"step": e["trigger_step"], "end": "returned", "says": "", "moved": 1}], "refused": [], "compare": []}},
                    "privileged": {"outcome": e["outcome"]},
                    "reference": ref([], None, "unknown", "HB", {"source": "docs/scale001/m10/handover/resume/session/handback_evidence.json events",
                                                                  "note": "joint-compatibility change fixed the jump 5 of 5 without changing any outcome; no criterion assigns a cause"})})
    return out


def write(split, cases):
    p = HERE / f"cases_{split}.jsonl"
    p.write_text("".join(json.dumps(c, sort_keys=True) + "\n" for c in cases))
    print(split, len(cases), "cases,", len({c["group"] for c in cases}), "groups, sha256", hashlib.sha256(p.read_bytes()).hexdigest())


def load(split):
    return [json.loads(x) for x in (HERE / f"cases_{split}.jsonl").read_text().splitlines()]


def g0():
    cases = load("calibration") + load("evaluation")
    lab = [c for c in cases if c["reference"]["categories"]]
    fam = sorted({c["family"] for c in lab})
    cat = collections.Counter(k for c in lab for k in c["reference"]["categories"])
    task_fams = [f for f in fam if f != "infrastructure"]
    out = {"labelled": len(lab), "labelled_families": fam, "task_families_with_labels": task_fams, "per_category": dict(sorted(cat.items())),
           "categories_with_5_or_more": sorted(k for k, n in cat.items() if n >= 5),
           "groups": {s: {"all": len({c["group"] for c in cases if c["split"] == s}), "labelled": len({c["group"] for c in lab if c["split"] == s})} for s in ("calibration", "evaluation")},
           "per_family": {f: {"cases": sum(c["family"] == f for c in cases), "labelled": sum(c["family"] == f for c in lab), "groups": len({c["group"] for c in cases if c["family"] == f}),
                              "status": dict(collections.Counter(c["reference"]["status"] for c in cases if c["family"] == f))} for f in sorted({c["family"] for c in cases})},
           "evaluation_labelled": sum(c["split"] == "evaluation" for c in lab),
           "per_category_cases_and_groups_by_split": {s: {k: [sum(c["split"] == s and k in c["reference"]["categories"] for c in lab),
                                                             len({c["group"] for c in lab if c["split"] == s and k in c["reference"]["categories"]})]
                                                         for k in sorted(cat)} for s in ("calibration", "evaluation")},
           "labelled_groups_total": len({c["group"] for c in lab})}
    out["G0"] = {"at_least_60": out["labelled"] >= 60, "at_least_3_task_families": len(task_fams) >= 3, "at_least_4_categories_with_5": len(out["categories_with_5_or_more"]) >= 4}
    out["G0"]["pass"] = all(out["G0"].values())
    (HERE / "g0.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "calibration":
        write("calibration", stacking() + insertion())
    elif what == "evaluation":
        write("evaluation", v2() + infrastructure() + handover())
    elif what == "g0":
        g0()
