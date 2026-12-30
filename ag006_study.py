#!/usr/bin/env python3
"""AG006 analysis (reads recorded results; runs nothing).

  uv run python ag006_study.py traces        docs/agent_ag006/ag005_trace_analysis.json     what the AG005 syntheses did, from their transcripts and server logs
  uv run python ag006_study.py results       docs/agent_ag006/summary.json                  AG006 gates and tables"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T5, T6, OUT = ROOT / "traces" / "ag005", ROOT / "traces" / "ag006", ROOT / "docs" / "agent_ag006"


def rows(f):
    f = Path(f)
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def trace_of(run_dir):
    """Counts only: what was called when, and how the simulator requests split around the saved versions."""
    syn = json.loads((run_dir / "synthesis.json").read_text())
    tr = rows(run_dir / "transcript.jsonl")
    srv = rows(run_dir / "server.jsonl")
    t0 = srv[0]["t"] if srv else 0
    saves = [v["at_s"] for v in syn["versions"]]
    first = saves[0] if saves else float("inf")
    kinds = Counter((x.get("req") or {}).get("cmd") for x in srv)
    before = sum(1 for x in srv if x["t"] - t0 <= first)
    execs = [x for x in srv if (x.get("req") or {}).get("cmd") == "execute_action"]
    picks = [x for x in execs if x["req"]["action"].get("skill") == "pick_stick"]
    arms = [x["req"]["action"]["params"][1] for x in picks if isinstance(x["req"]["action"].get("params"), list) and len(x["req"]["action"]["params"]) == 2]
    asst = [x for x in tr if x["kind"] == "assistant"]
    first_turn = syn["versions"][0]["turn"] if syn["versions"] else None
    cells = [c["input"].get("code", "") for a in asst for c in a.get("tool_calls", []) if c["name"] == "run_python"]
    sel = syn.get("selection") or {}
    return {"mode": syn.get("mode"), "turns": syn["turns"], "estimated_cost_usd": syn["estimated_cost_usd"], "wall_s": syn["wall_s"], "tool_calls": syn["tool_calls"], "first_program_saved_at_turn": first_turn,
            "share_of_turns_before_the_first_program": round((first_turn or syn["turns"]) / syn["turns"], 2), "simulator_requests": len(srv), "requests_by_kind": dict(kinds),
            "requests_before_the_first_saved_program": before, "requests_after": len(srv) - before, "share_before": round(before / max(1, len(srv)), 2),
            "pick_stick_executions": len(picks), "pick_arm_values_tried": {"within_0.1_0.2": sum(0.1 <= a <= 0.2 for a in arms), "above_0.2": sum(a > 0.2 for a in arms), "below_0.1": sum(a < 0.1 for a in arms)},
            "first_cell_with_a_parameter_sweep": next((i + 1 for i, c in enumerate(cells) if "for " in c and "pick_stick" in c and ("range(" in c or "[0" in c)), None),
            "cells_that_define_or_run_a_whole_program": sum("class SkillApproach" in c or "class SA" in c or "run(" in c or "run2(" in c for c in cells), "cells": len(cells),
            "versions": [{"version": v["version"], "turn": v["turn"], "note": v["note"], "lines": v["lines"], "own_tests": [sum(t["success"] for t in v["tests"]), len(v["tests"])],
                          "validation": (sel.get("table") or {}).get(str(v["version"]), {}).get("completed"), "skills_per_episode": (sel.get("table") or {}).get(str(v["version"]), {}).get("skills_mean")} for v in syn["versions"]],
            "selected": sel.get("selected"), "last_saved": sel.get("last_saved")}


def traces():
    out = {"what": "counts from the AG005 synthesis transcripts and development-server logs; one run per condition, so differences between conditions are observations, not effects",
           "runs": {"one-shot": trace_of(T5 / "synth_oneshot"), "standalone autonomous": trace_of(T5 / "synth_autonomous"), "on demand": trace_of(T5 / "stream" / "synthesis_1")}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ag005_trace_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["runs"].items():
        print(k, json.dumps({x: v[x] for x in v if x != "versions"}))
        for ver in v["versions"]:
            print("   ", ver)


def categories():
    """Gap-validation tasks classified beforehand by the planner alone and the reference alone."""
    pl = {}
    for n in (1, 3, 7):
        f = T6 / f"phase_a/planner_clutter{n}.json"
        if f.exists():
            pl.update({(n, r["seed"]): r["success"] for r in json.loads(f.read_text())["rows"]})
    ref = {(r["size"], r["seed"]): r["success"] for f in ("phase_a/reference_devval.jsonl", "phase_a/reference_devval7.jsonl") for r in rows(T6 / f)}
    return {f"clutter:{n}:{s}": ("ordinary" if pl[(n, s)] else "capability_gap" if ref.get((n, s)) else "unsolved_by_reference") for (n, s) in pl}


def gap():
    cat, out = categories(), {}
    for name, dirs in (("v1 (AG005 fields)", ("gap_v1", "gap_v1_size7")), ("v2 (structured diagnostic fields)", ("gap_v2", "gap_v2_size7"))):
        rs = [r for d in dirs for r in rows(T6 / d / "results.jsonl")]
        groups = {}
        for r in rs:
            k = "stickbutton (capability registered)" if r["family"] == "stickbutton" else "clutter " + cat.get(f"clutter:{r['size']}:{r['seed']}", "?")
            groups.setdefault(k, []).append(r)
        res = {}
        for k, g in sorted(groups.items()):
            reqs = [q for r in g for q in r["capability_requests"]]
            res[k] = {"cases": len(g), "by_size": dict(Counter(r["size"] for r in g)), "attempted_a_request": sum(r["request_attempts"] > 0 for r in g), "completed": sum(r["success"] for r in g), "used_the_registered_capability": sum(bool(r["artifacts_used"]) for r in g),
                      "invoked_a_capability_of_the_other_family": sum(r["wrong_family_invocations"] > 0 for r in g), "wrong_family_proposals_executed": sum(1 for r in g for st in r["steps"] if st.get("wrong_family") and "executed_action" in st),
                      "end_classes": dict(Counter(r["end_class"] for r in g)), "first_request_turn_mean": round(sum(r["first_request_turn"] or 0 for r in g if r["first_request_turn"]) / max(1, sum(bool(r["first_request_turn"]) for r in g)), 1),
                      "requests_that_name_the_other_family_as_unsuitable": sum(any(w in json.dumps(q["request"]).lower() for w in ("button", "not relevant", "not for")) for q in reqs),
                      "requests_with_an_empty_field": sum(any(not v.strip() for v in q["request"].values()) for q in reqs), "request_examples": [q["request"] for q in reqs[:2]]}
        out[name] = res
    all_cl = [r for d in ("gap_v1", "gap_v1_size7") for r in rows(T6 / d / "results.jsonl") if r["family"] == "clutter"]
    out["wrong_family_invocation_over_all_clutter_tasks_v1"] = [sum(r["wrong_family_invocations"] > 0 for r in all_cl), len(all_cl)]
    out["category_counts"] = dict(Counter(f"size {k.split(':')[1]}: {v}" for k, v in categories().items()))
    return out


def programs():
    files = {"reference (source-informed)": "heldout/reference", "fresh": "heldout/fresh", "memory": "heldout/memory", "acquired in the stream": "heldout/acquired"}
    table, per = {}, {}
    pl = {}
    for n in (1, 3, 7):
        f = T6 / f"heldout/planner_clutter{n}.json"
        if f.exists():
            pl[n] = {r["seed"]: r["success"] for r in json.loads(f.read_text())["rows"]}
    table["shipped planner"] = {str(n): {"success": sum(pl[n].values()), "of": len(pl[n]), "ci95": wilson(sum(pl[n].values()), len(pl[n]))} for n in pl}
    for name, stem in files.items():
        rs = [r for f in sorted((T6 / "heldout").glob(Path(stem).name + "*.jsonl")) if not f.name.endswith(".server.jsonl") for r in rows(f)]
        if not rs:
            continue
        per[name] = {(r["size"], r["seed"]): r for r in rs}
        table[name] = {}
        for n in (1, 3, 7):
            x = [r for r in rs if r["size"] == n]
            if x:
                k = sum(r["success"] for r in x)
                table[name][str(n)] = {"success": k, "of": len(x), "ci95": wilson(k, len(x)), "blocks_stored": [sum(r["done_items"] for r in x), n * len(x)], "skills_mean": round(sum(r["skills"] for r in x) / len(x), 1),
                                       "failed_skills_mean": round(sum(r["failed_skills"] for r in x) / len(x), 2), "unloads_mean": round(sum(r["by_skill"].get("place_block_not_on_shelf", 0) for r in x) / len(x), 2),
                                       "invalid_actions": sum(r["invalid_actions"] for r in x), "program_errors": sum(bool(r["program_error"]) for r in x), "ends": dict(Counter(r["end"].split(":")[0] for r in x)), "wall_s_mean": round(sum(r["wall_s"] for r in x) / len(x), 1)}
    pair = {}
    names = list(per)
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            pair[f"{a} vs {b_}"] = {str(n): {"both": sum(per[a][k]["success"] and per[b_][k]["success"] for k in per[a] if k[0] == n and k in per[b_]), "only_first": sum(per[a][k]["success"] and not per[b_][k]["success"] for k in per[a] if k[0] == n and k in per[b_]),
                                             "only_second": sum(per[b_][k]["success"] and not per[a][k]["success"] for k in per[a] if k[0] == n and k in per[b_]), "neither": sum(not per[a][k]["success"] and not per[b_][k]["success"] for k in per[a] if k[0] == n and k in per[b_])} for n in (1, 3, 7)}
    anyone = {str(n): sum(any(per[m].get((n, s), {}).get("success") for m in per) for s in range(7000, 7100)) for n in (1, 3, 7)} if per else None
    return {"heldout": "seeds 7000..7099, one episode per seed and size, sandboxed frozen runner", "table": table, "paired": pair, "scenes_completed_by_at_least_one_program": anyone}


def synthesis_runs():
    out = {}
    for name, d in (("fresh", T6 / "synth_fresh"), ("memory", T6 / "synth_memory"), ("on demand in the stream", T6 / "stream" / "synthesis_1")):
        f, a = d / "synthesis.json", d / "archive.json"
        if not f.exists() or not a.exists():
            continue
        o, arch = json.loads(f.read_text()), json.loads(a.read_text())
        srv = rows(d / "server.jsonl")
        bad_seeds = sum(1 for x in srv if (x.get("req") or {}).get("cmd") == "reset" and not 6000 <= x["req"].get("seed", 0) <= 6099)
        out[name] = {**{k: o.get(k) for k in ("condition", "mode", "end", "complete", "turns", "estimated_cost_usd", "wall_s", "simulator_requests", "tool_calls", "final_program", "final_lines", "registrable", "not_registrable_because", "experience_given", "usage")},
                     "resets_outside_the_development_range": bad_seeds, "selected": arch["selected"], "last_saved": max(c["version"] for c in arch["candidates"]),
                     "candidates": [{k: c[k] for k in ("version", "parent", "hypothesis", "lines", "turn", "simulator_requests_at_save", "cost_usd_at_save", "validation", "status")} |
                                    {"paired_with_parent": c["paired_with_parent"] and {"gained": len(c["paired_with_parent"]["gained"]), "lost": len(c["paired_with_parent"]["lost"])}, "solves_what_the_selected_does_not": len(c["solves_what_the_selected_version_does_not"])} for c in arch["candidates"]]}
    return out


def audit(run_dir):
    res, bad, n = rows(run_dir / "results.jsonl"), [], 0
    srv, cur = [], None
    for x in rows(run_dir / "server.jsonl"):
        q = x.get("req") or {}
        if q.get("cmd") == "reset":
            cur = []
            srv.append(cur)
        elif q.get("cmd") == "execute_action" and cur is not None and x.get("status") != "episode_over":
            cur.append(q.get("action"))
    if len(srv) != len(res):
        bad.append(f"{run_dir.name}: {len(res)} episodes, {len(srv)} resets in the server log")
    for r, s in zip(res, srv):
        tag = f"{run_dir.name}/{r['family']}:{r['size']}:{r['seed']}"
        plog = {p["proposal_id"]: p for p in r.get("proposal_log", [])}
        ex = [st for st in r["steps"] if "executed_action" in st]
        n += len(ex)
        uses = Counter(st["proposal_id"] for st in ex if "proposal_id" in st)
        bad += [f"{tag}: proposal {p} executed {k} times" for p, k in uses.items() if k > 1]
        for st in ex:
            if "proposal_id" in st:
                p = plog.get(st["proposal_id"])
                if p is None or p["action"] != st["executed_action"] or p["state"] != "consumed":
                    bad.append(f"{tag}: execution does not match stored proposal {st['proposal_id']}")
            if st.get("wrong_family"):
                bad.append(f"{tag}: a proposal of a wrong-family capability was executed")
        bad += [f"{tag}: proposal {p['proposal_id']} consumed without an execution" for p in plog.values() if p["state"] == "consumed" and p["proposal_id"] not in uses]
        if [st["executed_action"] for st in ex] != s:
            bad.append(f"{tag}: the server received {len(s)} skill executions, the step log accounts for {len(ex)}, or they differ")
    return len(res), n, bad


def arm(rs):
    if not rs:
        return None
    k = len(rs)
    t = lambda key: sum(r.get(key) or 0 for r in rs)  # noqa: E731
    fam = {}
    for r in rs:
        fam.setdefault(f"{r['family']} {r['size']}", [0, 0])
        fam[f"{r['family']} {r['size']}"][0] += r["success"]
        fam[f"{r['family']} {r['size']}"][1] += 1
    return {"episodes": k, "success": sum(r["success"] for r in rs), "by_task": fam, "by_family": {f: [sum(r["success"] for r in rs if r["family"] == f), sum(r["family"] == f for r in rs)] for f in sorted({r["family"] for r in rs})},
            "end_classes": dict(Counter(r["end_class"] for r in rs)), "turns_mean": round(t("turns") / k, 1), "wall_s_mean": round(t("wall_s") / k, 1), "planner_calls": t("planner_calls"), "request_attempts": t("request_attempts"), "request_accepted": t("request_accepted"),
            "invocations": t("invocations"), "wrong_family_invocations": t("wrong_family_invocations"), "executed_by_proposal": t("executed_by_proposal"), "executed_directly": t("executed_directly"), "stop_requests": t("stop_requests"), "stop_rejected": t("stop_rejected"),
            "pending_rejections": t("pending_rejections"), "tool_failures": t("tool_failures"), "failed": {f"{r['family']}:{r['size']}:{r['seed']}": f"{r['end_class']}: {r['end'][:50]}" for r in rs if not r["success"]}}


def stream():
    rs = rows(T6 / "stream" / "results.jsonl")
    if not rs:
        return None
    acq = next((r for r in rs if r.get("acquired")), None)
    out = {"arm": arm(rs), "registry_at_start": rs[0]["registry_at_start"], "registry_at_end": rs[-1]["registry_at_end"], "syntheses": len(list((T6 / "stream").glob("synthesis_*"))), "api_cost_usd": round(sum(r["api_cost_usd"] for r in rs), 4)}
    if acq:
        after = [r for r in rs if r["stream_index"] > acq["stream_index"]]
        sb = [r for r in rs if r["family"] == "stickbutton"]
        old = rs[0]["registry_at_start"]
        out.update(acquisition={"task": f"{acq['family']}:{acq['size']}:{acq['seed']}", "stream_index": acq["stream_index"], "success": acq["success"], "turns": acq["turns"], "wall_s": acq["wall_s"], "api_cost_usd": acq["api_cost_usd"], "artifact": acq["acquired"],
                                "request": acq["capability_requests"][-1]["request"], "tools": [s["selected_tool"] for s in acq["steps"]]},
                   retention={"stickbutton_tasks": len(sb), "completed": sum(r["success"] for r in sb), "used_the_old_capability": sum(r["artifacts_used"] == old for r in sb), "used_the_new_capability_by_mistake": sum(acq["acquired"] in r["artifacts_used"] for r in sb)},
                   reuse={"clutter_tasks_after": sum(r["family"] == "clutter" for r in after), "completed": sum(r["success"] for r in after if r["family"] == "clutter"), "used_the_new_capability": sum(acq["acquired"] in r["artifacts_used"] for r in after if r["family"] == "clutter"),
                          "solved_by_the_planner_instead": sum(r["success"] and not r["artifacts_used"] for r in after if r["family"] == "clutter"), "new_requests": sum(r["request_attempts"] for r in after), "by_size": {str(n): [sum(r["success"] for r in after if r["family"] == "clutter" and r["size"] == n), sum(r["family"] == "clutter" and r["size"] == n for r in after)] for n in (1, 3, 7)}})
    return out


def results():
    g, p, syn, st = gap(), programs(), synthesis_runs(), stream()
    states = {n: arm(rows(T6 / n / "results.jsonl")) for n in ("state_S0", "state_S1", "state_S2") if (T6 / n / "results.jsonl").exists()}
    viol, eps, exs = [], 0, 0
    for d in ("stream", "state_S0", "state_S1", "state_S2"):
        if (T6 / d / "results.jsonl").exists():
            e, n, bad = audit(T6 / d)
            eps, exs, viol = eps + e, exs + n, viol + bad
    ledger = json.loads((ROOT / "traces/campaign/ledger.json").read_text()) if (ROOT / "traces/campaign/ledger.json").exists() else {"entries": []}
    spent = round(sum(e["estimated_cost_usd"] for e in ledger["entries"] if e["what"].startswith("AG006")), 4)
    out = {"protocol": "docs/agent_ag006/protocol.json", "gap_recognition_and_selection": g, "programs_heldout": p, "synthesis": syn, "stream": st, "library_states": states,
           "audit": {"episodes": eps, "executions": exs, "violations": viol[:10], "violation_count": len(viol)}, "ag006_estimated_spend_usd": spent, "ledger_entries": [e for e in ledger["entries"] if e["what"].startswith("AG006")]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(g, indent=0)[:3500])
    for k, v in p["table"].items():
        print(k.ljust(30), {n: (x["success"], x.get("skills_mean")) for n, x in v.items()})
    print(json.dumps(p["paired"]), p["scenes_completed_by_at_least_one_program"])
    for k, v in syn.items():
        print(k, {x: v[x] for x in ("turns", "estimated_cost_usd", "wall_s", "simulator_requests", "selected", "last_saved", "registrable", "resets_outside_the_development_range")})
        for c in v["candidates"]:
            print("   ", c)
    print(json.dumps(st, indent=0)[:2500] if st else None)
    for k, v in states.items():
        print(k, v and {x: v[x] for x in ("episodes", "success", "by_family", "end_classes", "request_attempts", "wrong_family_invocations")})
    print(out["audit"], spent)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"traces": traces, "results": results}.get(cmd, lambda: sys.exit(__doc__))()
