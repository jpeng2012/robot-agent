#!/usr/bin/env python3
"""AG007-R experiment A: provider replacement on a COPY of the AG006 stream registry (no model call, no simulator).

  uv run python ag007r_study.py results      writes docs/agent_ag007r/results.json (ablations, patch, reserve seeds, mixed tasks, repair run)
  uv run python ag007r_study.py replace      builds traces/ag007r/registry_incumbent and registry_promoted, writes docs/agent_ag007r/experiment_a.json"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag007r_lifecycle as L  # noqa: E402

T, OUT = ROOT / "traces", ROOT / "docs/agent_ag007r"
INCUMBENT, FAMILY = "cap_a38b92b4eba5", "clutter"
rows = lambda f: [r for r in map(json.loads, open(f)) if "seed" in r]  # noqa: E731


def pairs(inc, ch):
    key = lambda r: (r["size"], r["seed"])  # noqa: E731
    i, c = {key(r): r["success"] for r in inc}, {key(r): r["success"] for r in ch}
    n = {"both": sum(i[k] and c[k] for k in i), "neither": sum(not i[k] and not c[k] for k in i), "challenger_only": sum(c[k] and not i[k] for k in i), "incumbent_only": sum(i[k] and not c[k] for k in i)}
    a, b = sum(i.values()), sum(c.values())
    return {**n, "episodes": len(i), "incumbent_completed": a, "challenger_completed": b, "absolute_improvement_points": round(100 * (b - a) / len(i), 1), "relative_improvement": round((b - a) / a, 3) if a else None,
            "incumbent_success_regression_rate": [n["incumbent_only"], a]}


def replace():
    src, inc_reg, pro_reg = T / "ag006/stream/registry", T / "ag007r/registry_incumbent", T / "ag007r/registry_promoted"
    for d in (inc_reg, pro_reg):
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(src, d)
    out = {"incumbent": INCUMBENT, "registry_copied_from": str(src.relative_to(ROOT)), "index_sha256_before": G6.sha((pro_reg / "index.json").read_text())}
    ev = L.deficiency_evidence(rows(T / "ag006/stream/results.jsonl"), INCUMBENT, FAMILY)
    out["deficiency"] = {"evidence": ev, "recorded": L.record_deficiency(pro_reg, INCUMBENT, ev), "family_state_after": L.family_state(pro_reg, FAMILY), "stickbutton_state": L.family_state(pro_reg, "stickbutton"),
                         "rule_on_the_button_capability": L.deficiency_evidence(rows(T / "ag006/stream/results.jsonl"), "cap_f147ca737910", "stickbutton")}
    code = (ROOT / "docs/agent_ag006/programs/claude_memory_v6.py").read_text()
    alt = L.add_provider(pro_reg, code, FAMILY, "alternative", "development validation: 42 of 44 episodes", "Claude autonomous synthesis (AG006 standalone, condition memory), version 6; docs/agent_ag006/synthesis/memory/archive.json")
    out["alternative"], out["repair_allowed_while_an_alternative_waits"] = alt, L.repair_allowed(pro_reg, INCUMBENT)
    v_inc, v_ch = rows(T / "ag006/stream/synthesis_1/validation_v1.jsonl"), rows(T / "ag006/synth_memory/validation_v6.jsonl")
    c_inc, c_ch = rows(T / "ag007r/diag/on_demand_v1_dev.jsonl"), rows(T / "ag007r/diag/memory_v6_dev.jsonl")
    g1, g2 = L.promotion_decision(v_inc, v_ch), L.confirmation_decision(c_inc, c_ch)
    stage1 = bool(g1["challenger_clean"] and g1["challenger_completed"] - g1["incumbent_completed"] >= L.MIN_GAIN)
    out["gate_v1_primary"] = {**g1, "paired": pairs(v_inc, v_ch)}
    out["gate_v2_exploratory"] = {"stage_1_validation": stage1, "stage_2_confirmation": {**g2, "paired": pairs(c_inc, c_ch), "sign_test_p_exact": f"{0.5 ** (g2['gained'] + g2['lost']) * sum(__import__('math').comb(g2['gained'] + g2['lost'], i) for i in range(g2['gained'], g2['gained'] + g2['lost'] + 1)):.3g}"},
                                  "promote": bool(stage1 and g2["promote"])}
    if out["gate_v2_exploratory"]["promote"]:
        obs = {"objects": {"robot": {"type": "robot", "x": 0.0, "y": 0.0}}, "goal_met": False}                              # a proposal issued by the incumbent just before the promotion
        store = G4.SkillProposalStore()
        pub = store.issue("ep", 0, obs, INCUMBENT, G6.load_registry(pro_reg)[INCUMBENT]["content_sha256"], {"skill": "s", "objects": ["robot"], "params": [0.5]}, [{"skill": "s", "object_types": ["any"], "params": {"low": [0.0], "high": [1.0]}}])
        e = L.promote(pro_reg, alt, g2)
        f = pro_reg / f"{INCUMBENT}.py"
        got, err = store.take(pub["proposal_id"], "ep", 0, obs, G6.sha(f.read_text()) if f.exists() else None)
        idx = G6.load_registry(pro_reg)
        out["promotion"] = {"active_after": sorted(idx), "supersedes": e["supersedes"], "incumbent_invocable": INCUMBENT in idx, "stale_proposal_of_the_incumbent": err and err["code"], "incumbent_preserved_with_hash": G6.sha((pro_reg / "providers" / f"{INCUMBENT}.py").read_text()),
                            "button_capability_untouched": G6.sha((pro_reg / "cap_f147ca737910.py").read_text()) == idx["cap_f147ca737910"]["content_sha256"]}
        rb = T / "ag007r/registry_rollback_check"
        if rb.exists():
            shutil.rmtree(rb)
        shutil.copytree(pro_reg, rb)
        L.rollback(rb, "rollback check")
        out["rollback"] = {"index_identical_to_the_incumbent_registry": (rb / "index.json").read_text() == (inc_reg / "index.json").read_text(), "incumbent_file_identical": (rb / f"{INCUMBENT}.py").read_text() == (inc_reg / f"{INCUMBENT}.py").read_text(),
                           "challenger_state": json.loads((rb / "lifecycle.json").read_text())["providers"][alt]["state"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experiment_a.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("deficiency",)}, indent=1, default=str)[:3500])



def _ld(pat):
    import glob
    return [r for f in sorted(glob.glob(str(T / pat))) for r in map(json.loads, open(f)) if "seed" in r]


def _by_size(inc, ch):
    import math
    key = lambda r: (r["size"], r["seed"])  # noqa: E731
    i, c, out = {key(r): r["success"] for r in inc}, {key(r): r["success"] for r in ch}, {}
    for n in sorted({k[0] for k in i}):
        ks = [k for k in i if k[0] == n]
        g, lo = sum(c[k] and not i[k] for k in ks), sum(i[k] and not c[k] for k in ks)
        out[str(n)] = {"incumbent": sum(i[k] for k in ks), "challenger": sum(c[k] for k in ks), "both": sum(i[k] and c[k] for k in ks), "neither": sum(not i[k] and not c[k] for k in ks), "challenger_only": g, "incumbent_only": lo,
                       "sign_test_p": float(f"{sum(math.comb(g + lo, x) for x in range(g, g + lo + 1)) / 2 ** (g + lo):.3g}") if g + lo else 1.0}
    return out


def _streak(rows_):
    import collections
    n, st, dis = len(rows_), [], []
    for r in rows_:
        pl = [(d["action"]["objects"][1], tuple(round(x, 3) for x in d["action"]["params"])) for d in r["decisions"] if d["action"]["skill"] == "place_block_on_shelf"]
        bad = [(d["action"]["objects"][1], tuple(round(x, 3) for x in d["action"]["params"])) for d in r["decisions"] if d["action"]["skill"] == "place_block_on_shelf" and d["status"] == "completed" and not d.get("progress")]
        st.append(max(collections.Counter(bad).values()) if bad else 0)
        dis.append(len(set(pl)))
    had = [r for r, x in zip(rows_, st) if x]
    return {"completed": sum(r["success"] for r in rows_), "of": n, "by_size": {str(k): sum(r["success"] for r in rows_ if r["size"] == k) for k in (3, 7)}, "longest_repeat_of_one_ineffective_placement": max(st), "distinct_placements_per_episode": round(sum(dis) / n, 1),
            "skills_per_episode": round(sum(r["skills"] for r in rows_) / n, 1), "episodes_with_an_ineffective_placement": len(had), "of_those_completed": sum(r["success"] for r in had)}


def results():
    import difflib
    dev = {k: _ld(f) for k, f in (("incumbent", "ag007r/diag/on_demand_v1_dev.jsonl"), ("stronger", "ag007r/diag/memory_v6_dev.jsonl"), ("patched_incumbent", "ag007r/ablation/incumbent_counts_ineffective_placement.jsonl"), ("repair_v5", "ag007r/diag/repair_v5_dev.jsonl"),
                                          ("no_obstruction_check", "ag007r/ablation/no_obstruction_check.jsonl"), ("no_floor_relocation", "ag007r/ablation/no_floor_relocation.jsonl"), ("no_failed_slot_memory", "ag007r/ablation/no_failed_slot_memory.jsonl"),
                                          ("no_putdown_regrasp", "ag007r/ablation/no_putdown_regrasp.jsonl"))}
    out = {"development_80_episodes": {k: _streak(v) for k, v in dev.items()},
           "ablations_paired_with_the_full_stronger_program": {k: pairs(dev["stronger"], dev[k]) for k in ("no_obstruction_check", "no_floor_relocation", "no_failed_slot_memory", "no_putdown_regrasp")},
           "patch_paired": {"incumbent_vs_patched": pairs(dev["incumbent"], dev["patched_incumbent"]), "patched_vs_stronger": pairs(dev["patched_incumbent"], dev["stronger"])}}
    res = {k: _ld(f"ag007r/reserve/{k}_7*.jsonl") for k in ("on_demand_v1", "memory_v6", "repair_v5")}
    out["reserve_seeds_7200_7299"] = {"incumbent_vs_existing_alternative": _by_size(res["on_demand_v1"], res["memory_v6"]), "incumbent_vs_repair_v5": _by_size(res["on_demand_v1"], res["repair_v5"]), "existing_alternative_vs_repair_v5": _by_size(res["memory_v6"], res["repair_v5"]),
                                      "skills_per_episode": {k: {str(n): round(sum(r["skills"] for r in v if r["size"] == n) / 100, 1) for n in (1, 3, 7)} for k, v in res.items()},
                                      "contract_violations": {k: sum(r.get("invalid_actions", 0) + bool(r.get("program_error")) for r in v) for k, v in res.items()}}
    mixed = {}
    for arm in ("incumbent", "promoted"):
        S = [json.loads(x) for x in open(T / f"ag007r/mixed_{arm}/results.jsonl")]
        mixed[arm] = {"completed": [sum(r["success"] for r in S), len(S)], "buttons": [sum(r["success"] for r in S if r["family"] == "stickbutton"), 8], "blocks": [sum(r["success"] for r in S if r["family"] == "clutter"), 12],
                      "providers_used": sorted({a for r in S for a in r["artifacts_used"]}), "wrong_family_invocations": sum(r["wrong_family_invocations"] for r in S), "executed_by_proposal": sum(r["executed_by_proposal"] for r in S), "executed_directly": sum(r["executed_directly"] for r in S),
                      "qwen_turns": sum(r["turns"] for r in S), "qwen_latency_s": round(sum(r["llm_latency_s"] for r in S)), "failed": [f"{r['family']}:{r['size']}:{r['seed']}:{r['end']}" for r in S if not r["success"]]}
    out["mixed_tasks_8200_8203"] = mixed
    syn, arch = json.loads((T / "ag007r/repair/synthesis.json").read_text()), json.loads((T / "ag007r/repair/archive.json").read_text())
    inc = (T / "ag007r/repair/programs/v1.py").read_text().splitlines()
    cands = []
    for c in arch["candidates"]:
        code = (T / f"ag007r/repair/programs/v{c['version']}.py").read_text().splitlines()
        kept = sum(b.size for b in difflib.SequenceMatcher(None, inc, code, autojunk=False).get_matching_blocks()) / len(inc)
        cands.append({"version": c["version"], "parent": c["parent"], "hypothesis": c["hypothesis"], "turn": c["turn"], "simulator_requests_at_save": c["simulator_requests_at_save"], "cost_usd_at_save": c["cost_usd_at_save"], "validation": c["validation"]["completed"],
                      "skills_mean": c["validation"]["skills_mean"], "lines": c["lines"], "incumbent_lines_retained": round(kept, 3), "status": c["status"],
                      "class": "incumbent" if c["version"] == 1 else "local repair" if c["parent"] and kept >= 0.8 else "structural redesign" if c["parent"] and kept >= 0.5 else "standalone synthesis (declared lineage)" if c["parent"] else "standalone synthesis"})
    g1 = L.promotion_decision(_ld("ag006/stream/synthesis_1/validation_v1.jsonl"), _ld(f"ag007r/repair/validation_v{arch['selected']}.jsonl"))
    g2 = L.confirmation_decision(dev["incumbent"], dev["repair_v5"])
    out["repair"] = {"run": {k: syn.get(k) for k in ("model", "effort", "end", "turns", "estimated_cost_usd", "wall_s", "simulator_calls", "skill_executions", "tool_calls", "usage")}, "selected": arch["selected"], "candidates": cands,
                     "gate_v1": {k: (len(v) if isinstance(v, list) else v) for k, v in g1.items()}, "gate_v2_stage_2": g2, "paired_validation": pairs(_ld("ag006/stream/synthesis_1/validation_v1.jsonl"), _ld(f"ag007r/repair/validation_v{arch['selected']}.jsonl")),
                     "paired_development_80": pairs(dev["incumbent"], dev["repair_v5"]),
                     "claim": "new program built from the incumbent (declared lineage; under half of the incumbent's lines retained), which passes both promotion gates; by the frozen rule not claimed as a repair of the incumbent"}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("development_80_episodes", "mixed_tasks_8200_8203")}, indent=0)[:2500])


if __name__ == "__main__":
    if sys.argv[1:] == ["replace"]:
        replace()
    elif sys.argv[1:] == ["results"]:
        results()
    else:
        sys.exit(__doc__)
