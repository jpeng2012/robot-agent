"""ATT1 Phase A: typed failure triage T1 and baselines B0-B2 (PROTOCOL.md §4, §5). AGENT SIDE: every arm reads only case["visible"]
and case["locator"]; never "privileged" or "reference" (checked by tests). Pure Python, no model call.

T1 reuses failure_locator.py (RoboRSI/AdaRSI/Skeptic adaptation, turn 56) for call structures and adds typed checks in a fixed order:
  1 harness events first (REPAIR_HARNESS, never an acquisition)        [execution monitoring: check the monitor before the plant]
  2 verification: declared done but the trusted outcome says failed    [Skeptic: a program's own claim is a hypothesis]
  3 executed comparisons: one part changed -> established or ruled out [AdaRSI / delta debugging; AgenTracer-style labelling]
  4 end codes and message lexicon, 5 the locator's single-part verdicts
One candidate -> hypothesis; two or three -> DIAGNOSE(candidates); none or more -> DIAGNOSE(all not ruled out)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[4]))
import failure_locator as FL  # noqa: E402
from att1_schema import ACTION, CATEGORIES, DIAGNOSE, MAX_DIAGNOSE, act, record  # noqa: E402

# ---- frozen vocabulary (set on the calibration families only)
END_CODES = {"safety_stop": {"execution"}, "motion_stopped": {"execution"}, "rejected_action": {"execution"}, "budget": {"execution"},
             "placement_failed": {"execution"},
             "planner_refused": {"perception", "planning_selection", "execution"}, "no_plan": {"perception", "planning_selection", "execution"},
             "returned_task_unfinished": {"planning_selection", "execution"}}
LEXICON = [(r"cannot see|not visible|ambiguous|covered by|no ?hole|no ?block|visionfail|not found", {"perception"}),
           (r"too close|out of reach|too slow|no budget|out of budget|no feasible plan|infeasible|nopick", {"execution"}),
           (r"search exhausted|spiral exhausted|no entry|not verified", {"perception", "execution"})]
PART = {"seeing": "perception", "moving": "execution", "calling": "planning_selection", "together": "planning_selection", "policy": "execution"}
FAMILY_DEFAULT = "execution"
MAJORITY = None          # B0: set from the calibration references by majority_from(); frozen in frozen.json


def lexicon(text):
    out = set()
    for pat, cats in LEXICON:
        if re.search(pat, (text or "").lower()):
            out |= cats
    return out


def locator_out(case):
    loc = case["locator"]
    return loc["recorded"] if "recorded" in loc else FL.locate(loc["input"], [])


# ------------------------------------------------------------------ T1
def t1(case):
    v, rules, missing = case["visible"], [], list(v_missing(case))
    harness = [h for h in v.get("harness", []) if h.get("ended_run")]
    est = {c["changed"][0] for c in v.get("comparisons", []) if len(c["changed"]) == 1 and c["success"]}
    ruled = {c["changed"][0] for c in v.get("comparisons", []) if len(c["changed"]) == 1 and not c["success"]} - est
    ev = [h["text"] for h in harness] + [m for m in v.get("messages", []) if m]
    if harness:                                                                      # 1
        status = "established" if "infrastructure" in est else "hypothesis"
        return record(case, "T1", end=v.get("end"), symptoms=[h["kind"] for h in harness], evidence=ev, suspected=["infrastructure"], primary="infrastructure",
                      status=status, confidence="high", action=act(ACTION["infrastructure"]), rules=["1 harness event ended the run"] + (["3 restart comparison"] if est else []), missing=missing)
    cands, sym = set(), []
    if v.get("end") in END_CODES:                                                    # 4
        cands |= END_CODES[v["end"]]
        sym.append(v["end"])
        rules.append(f"4 end code {v['end']}")
    for m in v.get("messages", []):
        hit = lexicon(m)
        if hit:
            cands |= hit
            rules.append("4 message lexicon")
    lo = locator_out(case)                                                           # 5
    if lo and lo.get("part"):
        cands.add(PART[lo["part"]])
        rules.append(f"5 locator {lo['status']} {lo['part']}")
    if v.get("declared") == "done":                                                  # 2
        return record(case, "T1", end=v.get("end"), symptoms=sym + ["declared done, outcome failed"], evidence=ev, suspected=sorted(cands | {"verification"}),
                      primary="verification", status="hypothesis", confidence="high", action=act(ACTION["verification"]),
                      rules=["2 declared done but failed"] + rules, missing=missing)
    if len(est) == 1:                                                                # 3
        p = next(iter(est))
        return record(case, "T1", end=v.get("end"), symptoms=sym, evidence=ev, suspected=sorted(cands | est), primary=p, status="established", confidence="high",
                      action=act(ACTION[p]), ruled_out=ruled, rules=["3 one-part comparison changed the outcome"] + rules, missing=missing)
    cands -= ruled
    if len(cands) == 1:
        p = next(iter(cands))
        return record(case, "T1", end=v.get("end"), symptoms=sym, evidence=ev, suspected=[p], primary=p, status="hypothesis", confidence="medium",
                      action=act(ACTION[p]), ruled_out=ruled, rules=rules, missing=missing)
    k = cands if 2 <= len(cands) <= MAX_DIAGNOSE else set(CATEGORIES) - {"verification", "infrastructure"} - ruled
    return record(case, "T1", end=v.get("end"), symptoms=sym, evidence=ev, suspected=sorted(k), confidence="low", action=act(DIAGNOSE, k), ruled_out=ruled,
                  rules=rules + [f"undetermined: {len(cands)} candidates"], missing=missing + (["no discriminating evidence"] if not cands else []))


def v_missing(case):
    return case["visible"].get("missing", [])


# ------------------------------------------------------------------ baselines
def b0(case):
    return record(case, "B0", end=case["visible"].get("end"), suspected=[MAJORITY], primary=MAJORITY, status="hypothesis", confidence="low",
                  action=act(ACTION[MAJORITY]), rules=["majority category of the calibration references"])


def b1(case):
    v = case["visible"]
    msgs = [m for m in v.get("messages", []) if m]
    hit = lexicon(msgs[-1]) if msgs else set()
    rule = "last message"
    if not hit and v.get("end") in END_CODES:
        hit, rule = END_CODES[v["end"]], "end code"
    p = (FAMILY_DEFAULT if FAMILY_DEFAULT in hit else sorted(hit)[0]) if hit else FAMILY_DEFAULT
    return record(case, "B1", end=v.get("end"), evidence=msgs[-1:], suspected=[p], primary=p, status="hypothesis", confidence="low", action=act(ACTION[p]),
                  rules=[rule if hit else "default"])


def b2(case):
    lo = locator_out(case)
    if lo["part"]:
        p = PART[lo["part"]]
        return record(case, "B2", end=case["visible"].get("end"), evidence=[lo.get("where") or ""], suspected=[p], primary=p, status=lo["status"],
                      confidence="medium", action=act(ACTION[p]), rules=["failure_locator " + lo["status"]])
    k = {PART[o] for o in lo["others"]}
    return record(case, "B2", end=case["visible"].get("end"), suspected=sorted(k), confidence="low", action=act(DIAGNOSE, k), rules=["failure_locator undetermined"])


ARMS = {"B0": b0, "B1": b1, "B2": b2, "T1": t1}


def majority_from(calibration_cases):
    import collections
    c = collections.Counter(x["reference"]["primary"] for x in calibration_cases if x["reference"]["primary"])
    return c.most_common(1)[0][0]
