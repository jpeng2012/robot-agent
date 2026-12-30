#!/usr/bin/env python3
"""SCALE001-M10 turn 56: the failure locator on archived recordings. TRUSTED SIDE (simulator truth is used to score). CPU only.

  .venv/bin/python failure_locator_study.py <folder with the archives' episodes.jsonl> <out.json>

Nothing is simulated. What the locator sees is built by visible(); truth never enters it."""
import collections
import glob
import json
import re
import sys
from pathlib import Path

import failure_locator as F

ROOT = Path(__file__).resolve().parent
E2E, RAW = ROOT / "docs/scale001/m10/e2e", ROOT.parent / "external/scale001/out/m10e2e/stage1/items_all.json"
# what the stacking programs' messages mean, from their source code
MESSAGES = [(r"no feasible plan|too close to base|infeasible|too slow|no budget|out of reach|no plan", ("moving",)), (r"cannot see|not visible|top ambiguous", ("seeing",)),
            (r"covered by", ("moving", "seeing")), (r"not verified", ("moving", "seeing")), (r"intact| verified", ())]


def visible(e, compare=()):
    """One recorded episode, as the robot could know it."""
    calls = [{"step": i.get("start_step"), "end": i["end"], "says": ((i.get("decisions") or [{}])[-1].get("evidence") or ""), "moved": i.get("steps") or 0} for i in e["capability"]["invocations"]]
    return {"success": e["success_signal_seen"], "calls": calls, "refused": [t["trigger_step"] for t in e["trigger_candidates"] if not t["acted"] and "limit" in (t["not_acted_because"] or "")], "compare": list(compare)}


def true_parts(e):
    """Trusted: every part that really failed. Uses whether the stack stood at each call (simulator truth) and, where the same call was
    later rebuilt, what a program that fixed it did. The last word on what each message means is therefore not the message."""
    seed, parts, spent = e["plan"]["env_seed"], set(), False
    trig = {t["trigger_step"]: t for t in e["trigger_candidates"]}
    for n, i in enumerate(e["capability"]["invocations"], 1):
        says, t = ((i.get("decisions") or [{}])[-1].get("evidence") or ""), trig.get(i.get("start_step"))
        standing = (t["oracle"]["status"] == "satisfied") if t else True
        fix = FIXED.get((e["dir"], seed)) or FIXED.get((e["dir"], e["episode"], n))
        if fix is not None:
            parts |= set(fix)
        elif not standing and i["end"] not in ("completed", "episode_end"):
            parts |= set(F.meaning({"end": i["end"], "says": says}, MESSAGES) or ())
        elif standing and i.get("steps") and i["end"] != "episode_end":
            parts.add("moving")                                        # tried to place the top block and did not
        elif standing and "not visible" in says:
            parts.add("seeing")
        if standing or i["end"] == "completed":
            spent = True
        if i["end"] == "completed":
            parts.add("together")
    if spent and any(not t["acted"] and t["oracle"]["status"] == "violated" for t in e["trigger_candidates"]):
        parts.add("calling")
    return parts


def fixes():
    """{(run, episode, call): parts} from Stages 1-4: what the new program did when it fixed a call the stored one did not."""
    one = json.loads((E2E / "stage1/score_stored.json").read_text())["outcomes"]["items"]
    new = {**json.loads((E2E / "stage2/score_v4.json").read_text())["outcomes"]["items"], **json.loads((E2E / "stage3/score.json").read_text())["outcomes"]["items"]}
    raw = json.loads(RAW.read_text())
    table, rows = {}, []
    for x in raw if isinstance(raw, list) else raw["items"]:
        a = one[x["opaque"]]
        if a["outcome"] != "not_restored":
            continue
        b, n = new[x["opaque"]], int(x["id"][-1])
        saw = "seeing" if "cannot see" in a["evidence"] else None      # each such fix first moved the arms away to see
        parts = tuple(p for p in ("moving" if re.search(r"tilt|clear|restore", b["evidence"]) else None, saw) if p) if b["outcome"] == "restored" else None
        run, ep = re.match(r"restore/(m4r1/\w+)/record/ep(\d+)_", x["episode"]).groups()
        rows.append({"case": x["opaque"], "scene": x["seed"], "said": a["evidence"] or a["end"], "end": a["end"], "fixed_by": parts})
        if parts:
            table[(run, int(ep), n)] = parts
    table[("m4r1/stage4", 10884)] = ("moving", "seeing")                # version 4 there: arms moved away, then a tilted grasp
    return table, rows


FIXED, CASES = fixes()


def main(src, dst):
    out, src = {}, Path(src)
    # ---- 1. single calls: does the part a message points to match what later fixed it?
    r = []
    for c in CASES:
        m = F.meaning({"end": c["end"], "says": c["said"]}, MESSAGES) or ()
        r.append({**c, "points_to": list(m), "exact": c["fixed_by"] and len(m) == 1 and set(m) == set(c["fixed_by"]), "included": c["fixed_by"] and bool(set(m) & set(c["fixed_by"]))})
    k = [x for x in r if x["fixed_by"]]
    out["calls"] = {"n": len(r), "with_known_fix": len(k), "named_one_part": sum(len(x["points_to"]) == 1 for x in k), "named_exactly": sum(bool(x["exact"]) for x in k),
                    "named_one_of_two_needed": sum(len(x["points_to"]) == 1 and x["included"] and not x["exact"] for x in k), "left_open_between_two": sum(len(x["points_to"]) == 2 for x in k),
                    "always_moving_would_be_exact": sum(set(x["fixed_by"]) == {"moving"} for x in k), "needed_two": sum(len(x["fixed_by"]) == 2 for x in k), "rows": r}
    # ---- 2. whole stacking episodes
    eps = collections.defaultdict(dict)
    for f in sorted(glob.glob(str(src / "m4r1/*/record/episodes.jsonl"))) + sorted(glob.glob(str(E2E / "stage4/raw/*_episodes.jsonl"))):
        run = "stage4" if "stage4" in f else f.split("/m4r1/")[1].split("/")[0]
        for x in map(json.loads, open(f)):
            p = x["plan"]
            name = {"A": "alone", "R": "retry"}.get(p["arm"]) or (("v4" if "v4.py" in p["capability"] else "stored" if "v3_" in p["capability"] else None) if "capability" in p else "stored")
            if p["arm"] == "F" and run.startswith("rcv1") and p.get("ownership") != "continuation":
                name = None
            if name:
                x["dir"] = f"m4r1/{run}"
                eps[("stage4" if run == "stage4" else run.split("_")[0], p["env_seed"], p["policy_seed"])][name] = x
    rows = []
    for key, g in sorted(eps.items()):
        for name in ("stored", "v4"):
            x = g.get(name)
            if x is None or x["success_signal_seen"] or x["closed_by"] == "derived_from_A":
                continue
            cmp = []
            if "v4" in g and name == "stored":
                cmp.append({"changed": ["moving", "seeing"], "success": g["v4"]["success_signal_seen"]})   # version 4 changed both
            if not any(i.get("steps") for i in x["capability"]["invocations"]):   # the program never moved: not calling it changes the calling only
                cmp.append({"changed": ["calling"], "success": g["alone"]["success_signal_seen"]})
            v = visible(x, [c for c in cmp if c["success"]])           # a different program or no call that also fails rules nothing out
            d, t = F.locate(v, MESSAGES), sorted(true_parts(x))
            rows.append({"run": key[0], "scene": key[1], "seed": key[2], "program": name, "says": [c["says"] for c in v["calls"]], "refused": len(v["refused"]), **{a: d[a] for a in ("status", "part", "others", "where", "next")},
                         "truth": t, "last_message": F.last_message(v, MESSAGES), "first_failure": F.first_failure(v, MESSAGES)})
    def tally(rs):
        n = [x for x in rs if x["part"]]
        return {"episodes": len(rs), "locator": {"named": len(n), "right": sum(x["part"] in x["truth"] for x in n), "left_open": len(rs) - len(n), "left_open_with_truth_among_the_options": sum(bool(set(x["others"]) & set(x["truth"])) for x in rs if not x["part"]),
                "left_open_and_truly_several": sum(len(x["truth"]) > 1 for x in rs if not x["part"]), "status": dict(collections.Counter(x["status"] for x in rs))},
                "all_causes": {"true": sum(len(x["truth"]) for x in rs), "listed_by_locator": sum(len(set(x["truth"]) & ({x["part"]} | set(x["others"]))) for x in rs), "listed_by_locator_but_false": sum(len(({x["part"]} | set(x["others"])) - {None} - set(x["truth"])) for x in rs),
                               "named_by_last_message": sum(x["last_message"] in x["truth"] for x in rs), "calling_or_together_true": sum(len({"calling", "together"} & set(x["truth"])) for x in rs),
                               "of_those_listed_by_locator": sum(len({"calling", "together"} & set(x["truth"]) & ({x["part"]} | set(x["others"]))) for x in rs)},
                **{b: {"right": sum(x[b] in x["truth"] for x in rs), "right_and_only_cause": sum([x[b]] == x["truth"] for x in rs)} for b in ("last_message", "first_failure")}, "truly_several": sum(len(x["truth"]) > 1 for x in rs)}
    out["episodes"] = {"2026-12-04 and 2026-12-05": tally([x for x in rows if x["run"] != "stage4"]), "stage4 (seen while the rules were written)": tally([x for x in rows if x["run"] == "stage4"]), "rows": rows}
    # ---- 3. can the programs' own messages be trusted? against the simulator
    said = collections.Counter()
    for g in eps.values():
        for name in ("stored", "v4"):
            x = g.get(name)
            for i in (x["capability"]["invocations"] if x and x["closed_by"] != "derived_from_A" else []):
                t = next((t for t in x["trigger_candidates"] if t["trigger_step"] == i.get("start_step")), None)
                says = ((i.get("decisions") or [{}])[0].get("evidence") or "")
                if t:
                    said[("standing" if re.search("intact|not visible|restore blue|top ambiguous", says) else "broken" if says else "nothing", t["oracle"]["status"])] += 1
    out["what_they_said_against_truth"] = {f"said {a}, truly {b}": n for (a, b), n in sorted(said.items())}
    # ---- 4. another task: hanging a mug. Was the way of calling the policy at fault?
    mug = {}
    for tag, pat, arms in (("2026-12-02, calling again", "m2/m2_hanging_mug_*/record/episodes.jsonl", "BCD"), ("2026-12-03, acquired reset-and-retry", "m3/c_val_*/record/episodes.jsonl", "BE")):
        by = collections.defaultdict(dict)
        for f in glob.glob(str(src / pat)):
            if "interrupted" not in f:
                for x in map(json.loads, open(f)):
                    by[(x["plan"]["env_seed"], x["plan"]["policy_seed"])][x["plan"]["arm"]] = x
        fails = [g for g in by.values() if not g["A"]["success_signal_seen"]]
        mug[tag] = {"attempts": len(by), "failed_alone": len(fails), "rescued": {a: sum(g[a]["success_signal_seen"] for g in fails) for a in arms}}
    d = F.locate({"success": False, "calls": [], "compare": [{"changed": ["calling"], "success": False}]}, [])
    out["mug"] = {**mug, "locator_after_2026-12-02": {k: d[k] for k in ("status", "part", "others", "next")}}
    # ---- 5. pi0.5 alone on other tasks: no program was called, so nothing says what went wrong
    pol = collections.defaultdict(list)
    for f in sorted(glob.glob(str(src / "m1b*/b*/record/episodes.jsonl"))):
        for x in map(json.loads, open(f)):
            pol[re.search(r"/b\d?b?\d?_([a-z_]+?)(?:_\d+)?/record", f).group(1)].append(x["success_signal_seen"])
    out["pi05_alone"] = {k: f"{sum(v)} of {len(v)}" for k, v in sorted(pol.items())}
    # ---- 6. peg insertion, practice items only: the program's last word against the trusted cause
    tax = json.loads((ROOT / "docs/scale001/m10/taxonomy/failure_taxonomy.json").read_text())["episodes"]
    pegs = [x for x in tax if x["partition"] == "acquisition_practice" and not x["trusted_scorer_final"]["success"]]
    c = collections.Counter((x["record"]["ended"], x["classification"]["primary"]) for x in pegs)
    out["insertion_practice"] = {"failures": len(pegs), "trusted": dict(collections.Counter(x["classification"]["primary"] for x in pegs)), "ended": dict(collections.Counter(x["record"]["ended"] for x in pegs)),
                                 "claimed_done": sum(x["record"]["ended"] == "completed" for x in pegs), "by_ending": {f"{a} / {b}": n for (a, b), n in sorted(c.items())}}
    Path(dst).write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v))
    for x in rows:
        print(x["run"], x["scene"], x["seed"], x["program"], x["says"], x["refused"], "->", x["status"], x["part"], x["others"], "| truth", x["truth"], "| last", x["last_message"])


if __name__ == "__main__":
    main(*sys.argv[1:])
