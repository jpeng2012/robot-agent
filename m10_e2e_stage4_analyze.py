#!/usr/bin/env python3
"""SCALE001-M10 Stage 4 analysis (CPU, offline labels). Written before any outcome. Measures: docs/scale001/m10/e2e/STAGE4_PLAN.md.

  ../external/scale001/policy-venv/bin/python -B m10_e2e_stage4_analyze.py <out.json>

Reused: scale001_m4v1_analyze (episode facts, block poses), scale001_m4rc_diag_analyze.checks (ownership rules)."""
import glob
import json
import re
import sys

import numpy as np

import m10_e2e_stage4 as S4
import scale001_m4rc_diag_analyze as DA
import scale001_m4rc_provenance as PV
import scale001_m4v1_analyze as AN

RESTORED = lambda i: i["stacked_at_start"] is False and i["stacked_at_end"] is True  # noqa: E731


def tools(d, lo, hi):
    """Smallest distance between the two commanded tool points in steps (lo, hi], and the actions."""
    rt = sorted(glob.glob(f"{d.rsplit('/record/', 1)[0]}/rt/rt_*seed{d.rsplit('seed', 1)[1]}_{d.rsplit('/', 1)[1].split('_')[0]}.jsonl"))
    kin = AN.K.Kinematics(str(AN.RT.URDF), json.loads(open(rt[0]).readline())["robot_base_pose"]["left"])
    acts = [r["action"] for r in map(json.loads, open(f"{d}/steps.jsonl")) if lo < r.get("step", -1) <= hi and "action" in r]
    gap = [np.linalg.norm(kin.fk("left", np.asarray(a[:6]))["tcp"][:3, 3] - kin.fk("right", np.asarray(a[7:13]))["tcp"][:3, 3]) for a in acts]
    return (round(float(min(gap)), 3) if gap else None), acts


def moved(recs, hdr, lo, hi):
    p, q = AN._objects_at(recs, hdr, lo), AN._objects_at(recs, hdr, hi)
    return {b: round(float(np.linalg.norm(q[b] - p[b])), 4) for b in p}


def rows(label):
    out, log = [], {}
    f = f"{AN.OUT}/{label}/record"
    for x in map(json.loads, open(f"{f}/decisions.jsonl")):
        log[x["episode"]] = x["log"]
    own = [json.loads(x) for x in open(f"{f}/ownership.jsonl")]
    for e in map(json.loads, open(f"{f}/episodes.jsonl")):
        r = AN.episode(label, e)
        r["arm"], r["derived"] = S4.arm(e["plan"]), e["closed_by"] == "derived_from_A"
        out.append(r)
        if r["derived"]:
            continue
        src = PV.load_steps(f"{r['dir']}/steps.jsonl")
        r["steps_by"] = {s: sum(v == s for v in src.values()) for s in set(src.values())}
        hdr, recs = AN._priv_rows(r["dir"])
        by = {int(x["step"]): x for x in recs if "step" in x and x.get("objects")}
        off = next((s for s in sorted(by) if any(v[2] < AN.LB.OFF_TABLE_Z for v in AN._objects_at([by[s]], hdr, s).values())), None)
        r["first_off_table"] = None if off is None else {"step": off, "control": src.get(off)}
        if r["arm"] == "pi05":
            continue
        r["checks"] = {k: v for k, v in DA.checks(e, r, [], src).items()}
        r["ownership"] = [o for o in own if o["episode"] == e["episode"]]
        raws = e["capability"]["invocations"]
        for n, (i, raw) in enumerate(zip(r["invocations"], raws)):
            dec = log.get(e["episode"], [])[n]["decisions"] if n < len(log.get(e["episode"], [])) else raw.get("decisions", [])
            i["continuation"], i["trigger_step"] = bool(raw.get("continuation")), raw.get("trigger_step")
            i["decisions"] = [{k: d.get(k) for k in ("step", "status", "evidence", "n_actions", "wall_s", "rejected")} for d in dec]
            i["longest_call_s"] = max([d["wall_s"] or 0 for d in dec], default=0)
            i["lib"] = (re.findall(r"\[lib (.*?)\]", " ".join(d["evidence"] or "" for d in dec)) or [None])[-1]
            i["b3_on_b2"] = [AN.LB.relations("stack_blocks_three", by[s], hdr).get("b3_on_b2") if s in by else None for s in (i["start_step"], i["end_step"])]
            i["moved_m"] = moved(recs, hdr, i["start_step"], i["end_step"])
            i["tool_gap_m"], acts = tools(r["dir"], i["start_step"], i["end_step"])
            i["holding_at_end"] = bool(acts) and min(acts[-1][6], acts[-1][13]) < 0.5
            seen = [d for d in i["decisions"] if "cannot see" in (d["evidence"] or "") and d["n_actions"]]
            if seen:
                lo = seen[0]["step"]
                hi = next((d["step"] for d in i["decisions"] if "view cleared" in (d["evidence"] or "")), i["end_step"])
                i["view_clearing"] = {"from": lo, "to": hi, "stack_standing": i["stacked_at_start"], "moved_m": moved(recs, hdr, lo, hi), "tool_gap_m": tools(r["dir"], lo, hi)[0]}
    return out


def prefix_equal(a, b):
    """Same actions until the first recovery call of both."""
    n = min([i["start_step"] for r in (a, b) for i in r.get("invocations", [])], default=0)
    ax, bx = ([x["action"] for x in map(json.loads, open(f"{r['dir']}/steps.jsonl")) if "action" in x and x["step"] <= n] for r in (a, b))
    return ax == bx


def main(dst):
    st, by = S4.state(), {}
    for label, p in sorted(st["processes"].items(), key=lambda kv: "rerun" in kv[0]):
        for r in rows(label):
            if p["complete"].get(str(r["scene"])) and by.get(r["scene"], {}).get(r["arm"]) is None:
                by.setdefault(r["scene"], {})[r["arm"]] = r
    for g in by.values():
        for a in ("stored", "v4"):
            if g[a]["derived"]:
                g[a].update(success=g["pi05"]["success"], steps=g["pi05"]["steps"], invocations=[])
    ok = {a: {s: g[a]["success"] for s, g in by.items()} for a in S4.ARMS}
    pair = lambda x, y: {"gained": sorted(s for s in by if ok[x][s] and not ok[y][s]), "lost": sorted(s for s in by if ok[y][s] and not ok[x][s]), "both": sum(ok[x][s] and ok[y][s] for s in by), "neither": sorted(s for s in by if not ok[x][s] and not ok[y][s])}  # noqa: E731
    res = {"scenes": len(by), "missing": sorted(set(S4.SCENES) - set(by)), "success": {a: sum(v.values()) for a, v in ok.items()},
           "v4_vs_stored": pair("v4", "stored"), "v4_vs_pi05": pair("v4", "pi05"), "stored_vs_pi05": pair("stored", "pi05"), "arms": {}}
    for a in S4.ARMS:
        eps = [by[s][a] for s in sorted(by)]
        sim = [r for r in eps if not r["derived"]]
        inv = [(r, i) for r in sim for i in r.get("invocations", [])]
        ref = lambda r, i, **k: {"scene": r["scene"], "call": i["invocation"], **k}  # noqa: E731
        m = res["arms"][a] = {"simulated": len(sim), "steps": sum(r["steps"] for r in eps), "wall_s": round(sum(r["wall_s"] or 0 for r in sim)), "off_table": [{"scene": r["scene"], **r["first_off_table"], "success": r["success"]} for r in sim if r["first_off_table"]],
                              "steps_by": {k: sum(r["steps_by"].get(k, 0) for r in sim) for k in {k for r in sim for k in r["steps_by"]}}, "triggers": sum(len(r["triggers"]) for r in sim),
                              "not_closed_by_environment": [r["scene"] for r in sim if r["closed_by"] not in ("terminated", "truncated")], "first_chunk_differs": [r["scene"] for r in sim if r["first_chunk_sha256"] != by[r["scene"]]["pi05"]["first_chunk_sha256"]]}
        if a == "pi05":
            continue
        broken = [(r, i) for r, i in inv if i["stacked_at_start"] is False]
        standing = [(r, i) for r, i in inv if i["stacked_at_start"] is True]
        m.update(calls=len(inv), continuations=sum(i["continuation"] for _, i in inv), broken=len(broken), broken_acted=sum(i["acted"] for _, i in broken), broken_restored=sum(RESTORED(i) for _, i in broken),
                 not_restored=[ref(r, i, end=i["end"], acted=i["acted"], why=(i["decisions"] or [{}])[-1].get("evidence")) for r, i in broken if not RESTORED(i)], restored_episode_failed=sorted({r["scene"] for r, i in broken if RESTORED(i) and not r["success"]}),
                 standing=len(standing), standing_acted=sum(i["acted"] for _, i in standing), standing_disturbed=[ref(r, i, end=i["end"]) for r, i in standing if i["stacked_at_end"] is not True],
                 unclear_start=[ref(r, i) for r, i in inv if i["stacked_at_start"] is None], ends={k: sum(i["end"] == k for _, i in inv) for k in {i["end"] for _, i in inv}},
                 rejected=[ref(r, i, detail=i["detail"]) for r, i in inv if i["end"] == "rejected_action"], holding_at_end=[ref(r, i, end=i["end"], success=r["success"]) for r, i in inv if i["holding_at_end"]],
                 moved_over_1cm=[ref(r, i, moved=i["moved_m"], standing=i["stacked_at_start"], end=i["end"]) for r, i in inv if max(i["moved_m"].values()) > 0.01], view_clearing=[ref(r, i, **i["view_clearing"]) for r, i in inv if i.get("view_clearing")],
                 tool_gap_min_m=min([i["tool_gap_m"] for _, i in inv if i["tool_gap_m"] is not None], default=None), longest_call_s=max([i["longest_call_s"] for _, i in inv], default=0), recovery_steps=sum(i["steps"] for _, i in inv),
                 min_tool_height_m=min([i["tcp"]["commanded_min_z"] for _, i in inv if i.get("tcp") and i["tcp"]["commanded_min_z"]], default=None), finished_by_program=sum(r["success"] and any(i["end"] == "episode_end" for i in r["invocations"]) for r in sim),
                 rule_violations=[r["scene"] for r in sim if not (r["checks"]["external_from_vla_only"] and r["checks"]["invocations_le_2"] and not r["checks"]["capability_openings_that_initiated"] and r["checks"]["continuation_only_after_completed"] and r["checks"]["handoff_next_action_is_vla"])],
                 called_stored_code=sum("not called" not in (i["lib"] or "not called") for _, i in inv))
    first = []
    for s, g in sorted(by.items()):
        x, y = g["stored"].get("invocations") or [], g["v4"].get("invocations") or []
        if x and y:
            first.append({"scene": s, "same_until_call": prefix_equal(g["stored"], g["v4"]), "standing": x[0]["stacked_at_start"], "stored": [x[0]["end"], x[0]["acted"], x[0]["stacked_at_end"]], "v4": [y[0]["end"], y[0]["acted"], y[0]["stacked_at_end"]],
                          "task": {a: g[a]["success"] for a in S4.ARMS}})
    b = [f for f in first if f["standing"] is False]
    res["first_call"] = {"n": len(first), "same_until_call": sum(f["same_until_call"] for f in first), "broken": len(b), "stored_restored": sum(f["stored"][2] is True for f in b), "v4_restored": sum(f["v4"][2] is True for f in b), "rows": first}
    res["episodes"] = [g[a] for _, g in sorted(by.items()) for a in S4.ARMS]
    json.dump(res, open(dst, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
