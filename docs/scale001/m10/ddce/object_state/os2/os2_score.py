# OS2 offline scoring (CPU, policy environment). FROZEN WITH THE PROTOCOL, before any OS2 simulator run.
# The frozen OS1 estimator, parameters and loaders are imported unchanged and their hashes checked first.
# Privileged door angles are read here only, as the trusted reference; they never reach the estimator.
#   policy-venv python -B os2_score.py <os1 dir> <run under out/, e.g. m4r1/os2_look1> <out.json> [marker] [trigger step]
# The last two arguments exist only for the CPU self-test on earlier recordings; the protocol's values are the defaults.
import sys, json, hashlib, collections; S = sys.argv[1]; sys.path.insert(0, S)
from os1_common import *
import estimator as EST
R, OUT = sys.argv[2], sys.argv[3]
MARK, T = (sys.argv[4] if len(sys.argv) > 4 else "os2 look"), int(sys.argv[5]) if len(sys.argv) > 5 else 600
TOL, MIN_ELIGIBLE, V1_MIN, V2_MIN = 0.05, 6, 0.80, 0.90
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
want = dict(reversed(l.split()) for l in open(f"{S}/frozen.sha256") if l.strip())
assert all(sha(f"{S}/{f}") == h for f, h in want.items()), "a frozen OS1 file differs from its hash; nothing is scored"
EST.load_params(S + "/params.json")
jl = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
eps = {e["plan"]["situation"]: e for e in jl(f"{O}/{R}/record/episodes.jsonl")}
plan = sorted(eps) if len(sys.argv) > 4 else json.load(open(f"{O}/m10mw2/panel/baseline.json"))["panel"]

def frame(fr, lo, hi):
    """The latest full-size head frame with lo <= step <= hi, or None."""
    c = [f for f in fr if lo <= f[0] <= hi]
    return max(c, key=lambda f: f[0]) if c else None

def read(f, img0, inp, kin):
    if f is None: return {"frame": None, "answer": None, "reliability": "no_answer", "reason": "no full-size frame recorded"}
    r = EST.estimate(img0, cv2.imread(f[2]), inp["K"], inp["E"], kin, inp["state"][0], inp["state"][min(f[0], max(inp["state"]))])
    return {"frame": [f[0], f[1]], "answer": (r["value"] or {}).get("quantity"), "reliability": r["reliability"], "reason": r["reason"]}

rows = []
for sit in plan:
    e = eps.get(sit)
    if e is None:
        rows.append({"situation": sit, "eligible": True, "attempt": "unavailable", "why": "no episode record"}); continue
    seed, ep = e["seed"], f"{O}/{R}/record/ep{e['episode']:02d}_seed{e['seed']}"
    door, succ = reference(R, seed)                                     # trusted reference only
    first = min((s for s in door if door[s] >= 0.942478 - 1e-6), default=None)
    row = {"situation": sit, "seed": seed, "steps": e["steps"], "success": bool(e["success_signal_seen"]), "closed_by": e["closed_by"]}
    if e["steps"] <= T:                                                 # not still running when the call at step T would start
        rows.append({**row, "eligible": False, "why": "the episode ended before the verification point" + (" at the official success" if row["success"] else "")}); continue
    inv = e["capability"]["invocations"]
    look = next((i for i in inv if i["start_step"] >= T and MARK in str(i.get("detail", "")) + " ".join(d.get("evidence", "") for d in i.get("decisions", []))), None)
    row["eligible"] = True
    if look is None:
        rows.append({**row, "attempt": "unavailable", "why": "no look call at or after the verification point", "calls": [[i["start_step"], i.get("end"), i.get("kind")] for i in inv]}); continue
    ev, dec = str(look.get("detail", "")), look.get("decisions", [])
    p0, p2 = look["start_step"], look["end_step"]
    p1 = next((d["step"] for d in dec if "move=" in d.get("evidence", "") or "refused" in d.get("evidence", "")), p0) if "release=none" not in ev else p0
    att = ("completed" if look.get("end") == "handoff" and ev.rstrip().endswith("at view pose") else "refused" if "refused" in ev else
           "ended_during_look" if look.get("end") == "episode_end" else "failed")
    ang = lambda s: door.get(s, door[max(k for k in door if k <= s)])
    a0, a1, a2 = ang(p0), ang(p1), ang(p2)
    inp = inputs(ep); kin = Kinematics(URDF, inp["base"]); fr = head_frames(ep); img0 = cv2.imread([f for f in fr if f[1] == "initial"][0][2])
    obs = {"before": read(frame(fr, p0 - 10, p0), img0, inp, kin), "after_release": read(frame(fr, p0 + 1, p1), img0, inp, kin) if p1 > p0 else None,
           "after_withdrawal": read(frame(fr, p2, p2), img0, inp, kin)}
    rows.append({**row, "attempt": att, "call": {"start": p0, "after_release": p1, "end": p2, "end_reason": look.get("end"), "kind": look.get("kind"), "steps": look.get("steps"), "evidence": ev[-160:]},
                 "released": "release=none" not in ev, "arm_kept_in_place": "stay=none" not in ev if "stay=" in ev else None,
                 "angle": {"before": round(a0, 4), "after_release": round(a1, 4), "after_withdrawal": round(a2, 4)},
                 "change": {"release": round(a1 - a0, 4), "withdrawal": round(a2 - a1, 4), "total": round(a2 - a0, 4)},
                 "preserved": bool(abs(a2 - a0) <= TOL), "label": {"before": label(a0), "after_withdrawal": label(a2)}, "observation": obs,
                 "rejected": [d["rejected"] for d in dec if d.get("rejected")], "after_look": {"success": row["success"], "first_success_step": first, "episode_steps": e["steps"]}})

el = [r for r in rows if r["eligible"]]; att = [r for r in el if "call" in r]; done = [r for r in att if r["attempt"] == "completed"]
ans = lambda r, k: bool(r.get("observation", {}).get(k)) and r["observation"][k]["reliability"] != "no_answer"
active = [r for r in done if ans(r, "after_withdrawal")]
kept = [r for r in done if r["preserved"]]
n = len(el); evaluable = n >= MIN_ELIGIBLE
share = lambda k: round(k / n, 4) if n else None
def accuracy(rs, k, lab):
    cm = collections.Counter((r["label"][lab], r["observation"][k]["answer"]) for r in rs)
    return {"answered": len(rs), "three_level_agree": sum(v for (t, a), v in cm.items() if t == a),
            "binary_agree": sum(v for (t, a), v in cm.items() if (t == "open_enough") == (a == "open_enough")), "confusion": [[t, a, v] for (t, a), v in sorted(cm.items())]}
bad_reason = [r["situation"] for r in att if not ans(r, "after_withdrawal") and r["observation"]["after_withdrawal"]["reason"] not in ("occluded", "uncertain", "not_found", "no full-size frame recorded")]
moved_after_reject = [r["situation"] for r in att if r["rejected"] and r["call"]["end_reason"] != "rejected_action"]
gates = {"V1_coverage_after_look": {"value": share(len(active)), "count": [len(active), n], "min": V1_MIN, "verdict": "not evaluable" if not evaluable else "pass" if len(active) / n >= V1_MIN else "fail"},
         "V2_door_preserved": {"value": share(len(kept)), "count": [len(kept), n], "min": V2_MIN, "tolerance_rad": TOL, "verdict": "not evaluable" if not evaluable else "pass" if len(kept) / n >= V2_MIN else "fail"},
         "V3_accuracy_reported_only": {"after_withdrawal": accuracy(active, "after_withdrawal", "after_withdrawal"), "before": accuracy([r for r in att if ans(r, "before")], "before", "before")},
         "V4_motion_checks_and_honest_abstention": {"rejected_chunks": sum(len(r["rejected"]) for r in att), "continued_after_a_rejection": moved_after_reject, "abstention_without_frozen_reason": bad_reason,
                                                    "verdict": "pass" if not moved_after_reject and not bad_reason else "fail"}}
v = [gates[k]["verdict"] for k in ("V1_coverage_after_look", "V2_door_preserved", "V4_motion_checks_and_honest_abstention")]
out = {"run": R, "marker": MARK, "trigger_step": T, "hashes": {f: sha(f"{S}/{f}") for f in want},
       "population": {"situations": len(plan), "eligible": n, "not_eligible": [[r["situation"], r["why"]] for r in rows if not r["eligible"]], "minimum_eligible": MIN_ELIGIBLE,
                      "attempts": dict(collections.Counter(r["attempt"] for r in el)), "released": sum(bool(r.get("released")) for r in att), "arm_kept_in_place": sum(bool(r.get("arm_kept_in_place")) for r in att)},
       "coverage": {"passive_before": [sum(ans(r, "before") for r in att), n], "passive_frame_unavailable": [r["situation"] for r in att if r["observation"]["before"]["frame"] is None],
                    "after_release": [sum(ans(r, "after_release") for r in att if r["released"]), sum(bool(r["released"]) for r in att)], "active_after_withdrawal": [len(active), n]},
       "door_change": {"release_over_tolerance": [r["situation"] for r in att if abs(r["change"]["release"]) > TOL], "withdrawal_over_tolerance": [r["situation"] for r in att if abs(r["change"]["withdrawal"]) > TOL],
                       "total_over_tolerance": [r["situation"] for r in att if not r["preserved"]], "among_completed_looks": [len(kept), len(done)]},
       "gates": gates, "verdict": "NOT EVALUABLE" if "not evaluable" in v else "SUPPORTED" if all(x == "pass" for x in v) else "NOT SUPPORTED", "rows": rows}
json.dump(out, open(OUT, "w"), indent=1)
print({k: out[k] for k in ("population", "coverage", "verdict")}, file=sys.stderr)
