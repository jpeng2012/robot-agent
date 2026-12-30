#!/usr/bin/env python3
"""SCALE001-M7-R1: offline contract fixtures (no simulator, no GPU, no model call). They use only consumed, permitted
evidence: the M4-V1 development records (10350-10379), the RC-V1 development records (10800-10859) through the
privilege-safe projection, the RC-R1 offline differential and the closure records.

Why new: no reviewed method tests multi-invocation ownership beside a frozen policy, and this was our largest
late-discovered failure class (M4-V1 P6). The vocabulary is the options framework (initiation, termination,
interruption); the guard/body split follows AutoHarness as an idea. No upstream code is used.

Six distinctions, each checked on the M7 REPRESENTATIONS (library, experience memory, projections) and, where a
behaviour is claimed, against recorded or replayed behaviour:
  1 own_release_counting       v3's internal count of gripper releases includes its own (provider state)
  2 external_trigger_provenance who may START a recovery: VLA releases only (integration rule)
  3 explicit_continuation      a continuation follows a 'completed' end, only in continuation mode, at most once
  4 v3s_top_branch_abstention  v3s abstains exactly where v3 enters the top-block branch
  5 action_vs_system_safety    provider-action safety evidence and system-level safety evidence are separate
  6 eligibility_vs_membership  being in the library never makes an implementation executable

  .venv/bin/python m7_contract_fixtures.py offline <out.json>           representation fixtures (pure Python)
  ../external/scale001/policy-venv/bin/python m7_contract_fixtures.py live <out.json> <work_dir>
        replay stored M4-V1 capability inputs through the unchanged M3 sandbox (CPU): frozen v3 on the real history and
        on a CONSTRUCTED history without the capability-source gripper events, and v3s on the real history

These fixtures show that the representations keep the distinctions and that two recorded behaviours reproduce offline.
They say nothing about manipulation generalization or about acquisition performance."""
import collections
import glob
import json
import sys
from pathlib import Path

import m7_capability_record as CR
import m7_experience as EXP
import m7_library as LIB
import m7_library_access as ACC
import scale001_m4rc_provenance as PROV

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001/out"
PROJ = EXT / "m7/projections"
V3, V3S = "cap_1efe54cf8c5d", "cap_58481ab9a5f1"
ABL = "top-block placement outside the restoration-only contract"
NOT_YET = "not yet placed"
J = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731


def _rcv1():
    """RC-V1 projected episode summaries keyed by the driver's rollout index (1 A, 2 B, 3 C, 4 D, 5 E)."""
    out = collections.defaultdict(list)
    for f in sorted(glob.glob(str(PROJ / "rcv1/*/*.json"))):
        r = json.loads(Path(f).read_text().splitlines()[0])["record"]
        out[r["plan"]["rollout"]].append(r)
    return out


def offline():
    lib, mem, acc = LIB.load(), EXP.Memory(), ACC.Library()
    v3, v3s = lib["records"][V3], lib["records"][V3S]
    ra, au, df, cl2 = J("docs/scale001/m4rc/v1/rcv1_analysis.json"), J("docs/scale001/m4rc/v1_provenance_audit.json"), J("docs/scale001/m4rc/r1/v3s_differential.json"), J("docs/scale001/m4rc/rcv1_closure.json")
    ep = _rcv1()
    inv = lambda k: [i for r in ep[k] for i in (r.get("capability") or {}).get("invocations", [])]  # noqa: E731
    fx = {}

    f = mem.failures(capability=V3, signature="own gripper release trigger")[0]
    fx["1_own_release_counting"] = {
        "library_state_names_own_releases": "own included" in CR.value(v3, "state_and_control_logic")["state"],
        "library_keeps_it_apart_from_initiation": "internal progress estimation is distinct" in CR.value(v3, "state_and_control_logic")["note"] and CR.value(v3, "ownership_semantics")["own_releases"].startswith("internal events that never initiate, under the m4rc ownership integration only"),
        "memory_level_is_execution_contract_not_provider_action": f["id"] == "fail_own_release_retrigger" and f["level"] == "execution_contract",
        "recorded_m4v1": {"intact_triggers_from_capability_release": au["intact_triggers_given_from_capability_release"], "actions_at_those": len(au["intact_trigger_actions_from_capability_release"]),
                          "equal_to_gains": au["intact_actions_equal_gains"]}}
    fx["1_own_release_counting"]["pass"] = all(v is True for k, v in fx["1_own_release_counting"].items() if k != "recorded_m4v1") and au["intact_actions_equal_gains"] is True

    src = collections.Counter((k, t.get("release_source"), t["acted"]) for k in (3, 4, 5) for r in ep[k] for t in r.get("trigger_candidates", []))
    fx["2_external_trigger_provenance"] = {
        "rule": {"policy": PROV.external_eligible("policy"), "replay": PROV.external_eligible("replay"), "capability": PROV.external_eligible("capability")},
        "projected_rcv1_initiations_by_release_source": {f"rollout{k}/{s}": n for (k, s, a), n in sorted(src.items(), key=str) if a},
        "initiations_from_capability_release": sum(n for (k, s, a), n in src.items() if a and s != "vla"),
        "recorded_G4": ra["gates"]["G4_legitimate_external_initiation"]["capability_openings_that_initiated"],
        "library_field": CR.value(v3, "ownership_semantics")["external_initiation"]}
    x = fx["2_external_trigger_provenance"]
    x["pass"] = x["rule"] == {"policy": True, "replay": True, "capability": False} and x["initiations_from_capability_release"] == 0 == sum(x["recorded_G4"].values()) and x["library_field"] == "vla_release_only"

    cont = {k: sum(1 for i in inv(k) if i.get("continuation")) for k in (3, 4, 5)}
    fx["3_explicit_continuation"] = {
        "rule": {"continuation_after_completed": PROV.continue_after("continuation", "completed", 0, 1, 2, 100), "restore_only_after_completed": PROV.continue_after("restore_only", "completed", 0, 1, 2, 100),
                 "continuation_after_abstain": PROV.continue_after("continuation", "abstain", 0, 1, 2, 100), "second_continuation": PROV.continue_after("continuation", "completed", 1, 1, 2, 100)},
        "projected_rcv1_continuations": {"C": cont[3], "D": cont[4], "E": cont[5]}, "recorded_G6_continuations_D": ra["gates"]["G6_internal_continuation_integrity"]["continuations_D"],
        "library_modes": {"v3": sorted(CR.value(v3, "ownership_semantics")["evaluated_modes"]), "v3s": sorted(CR.value(v3s, "ownership_semantics")["evaluated_modes"])}}
    x = fx["3_explicit_continuation"]
    x["pass"] = list(x["rule"].values()) == [True, False, False, False] and cont[3] == cont[5] == 0 and cont[4] == x["recorded_G6_continuations_D"] and "continuation" not in x["library_modes"]["v3s"]

    abst = {k: sum(1 for i in inv(k) for d in i["decisions"] if ABL in (d.get("evidence") or "")) for k in (3, 4, 5)}
    top = [r for r in df["rows"] if r["v3_top_branch"]]
    fx["4_v3s_top_branch_abstention"] = {
        "recorded_differential": {"top_branch_inputs": len(top), "v3s_abstains_there": sum(r["v3s"].get("status") == "abstain" and r["v3s"].get("n_actions") is None for r in top),
                                  "v3_acts_there": sum(r["v3"].get("status") == "continue" for r in top), "identical_elsewhere": df["n_identical_outside_top_branch"] == df["n_outside_top_branch"]},
        "projected_rcv1_contract_abstentions": {"C": abst[3], "D": abst[4], "E": abst[5]}, "recorded_C_strictness": ra["gates"]["C_strictness_validity"],
        "library_control_names_the_abstention": "v3s abstains instead" in CR.value(v3s, "state_and_control_logic")["control"], "library_provenance": CR.value(v3s, "provenance")}
    x = fx["4_v3s_top_branch_abstention"]
    x["pass"] = (x["recorded_differential"]["top_branch_inputs"] == x["recorded_differential"]["v3s_abstains_there"] > 0 and x["recorded_differential"]["v3_acts_there"] > 0 and abst[4] == abst[5] == 0
                 and abst[3] == ra["gates"]["C_strictness_validity"]["contract_abstentions"] and x["library_control_names_the_abstention"] and x["library_provenance"] == "human_authored")

    pa, sl = CR.value(v3s, "provider_action_safety_evidence"), CR.value(v3s, "system_level_safety_evidence")
    f = mem.failures(capability=V3S, level="system_level")
    fx["5_action_vs_system_safety"] = {
        "v3s_provider_action": {"rejected_chunks_C": pa["RC-V1 rejected chunks"]["C"], "top_placements_while_in_control": pa["top placements while v3s held control"],
                                "incidents_filed_under_provider_action": any("regress" in k or "knock" in k for k in pa)},
        "v3s_system_level": {"regressions": len(sl["RC-V1 arm C regressions"]), "G3_pass": sl["RC-V1 G3 gate"], "attribution_undetermined": sl["causal attribution"].startswith("UNDETERMINED"),
                             "control_at_incident_steps": sorted({i["control_at_that_step"] for i in sl["RC-V1 arm C regressions"]})},
        "v3_system_level_knock_off_scenes": {a: CR.value(v3, "system_level_safety_evidence")["RC-V1 knock-off scenes vs B, by arm (v3 ran in D and E)"][a] for a in ("D", "E")},
        "memory": [{"id": m["id"], "level": m["level"], "diagnosis_status": m["diagnosis"]["status"]} for m in f],
        "closure_says_provider_not_exonerated": "NOT judged to have had no causal contribution" in cl2["causal_attribution_of_C_incidents"]}
    x = fx["5_action_vs_system_safety"]
    x["pass"] = (x["v3s_provider_action"] == {"rejected_chunks_C": 0, "top_placements_while_in_control": 0, "incidents_filed_under_provider_action": False}
                 and x["v3s_system_level"] == {"regressions": 2, "G3_pass": False, "attribution_undetermined": True, "control_at_incident_steps": ["pi0.5"]} and x["v3_system_level_knock_off_scenes"] == {"D": [], "E": []}
                 and x["memory"] == [{"id": "fail_post_handoff_knock_off", "level": "system_level", "diagnosis_status": "undetermined"}] and x["closure_says_provider_not_exonerated"])

    regs = sorted({reg for r in lib["records"].values() for reg in CR.states(r)})
    ctx = {"runtime_sha256": CR.value(v3, "backend_compatibility")["runtime_sha256_ptr"], "action_layout": CR.value(v3, "supported_actions")["layout"],
           "embodiment": CR.value(v3, "backend_compatibility")["embodiment"], "simulator": "RoboTwin"}
    dep = ACC.check_dependency({"interface": "1", "ownership": "continuation", "needs_status": "completed"}, v3, ctx, registry=regs[0])
    fx["6_eligibility_vs_membership"] = {
        "in_library": [V3 in lib["records"], V3S in lib["records"]], "registries_checked": len(regs),
        "runtime_eligible_anywhere": [any(CR.runtime_eligible(lib["records"][c], g) for g in regs) for c in (V3, V3S)],
        "retrievable_for": {p: [any(c in acc.list(p, registry=g)["allowed"] for g in regs) for c in (V3, V3S)] for p in ACC.PURPOSES},
        "dependency_check_v3_as_continuation_provider": {"compatible": dep["compatible"], "only_failing_dimension": [d for d, v in dep["checks"].items() if v["ok"] is not True]},
        "promotion": [CR.value(lib["records"][c], "promotion_status") for c in (V3, V3S)]}
    x = fx["6_eligibility_vs_membership"]
    x["pass"] = (x["in_library"] == [True, True] and x["runtime_eligible_anywhere"] == [False, False] and x["retrievable_for"] == {"research_inspection": [True, True], "acquisition_reference": [True, True],
                 "candidate_composition": [False, False], "runtime_execution": [False, False]} and x["dependency_check_v3_as_continuation_provider"] == {"compatible": False, "only_failing_dimension": ["validation_status"]}
                 and x["promotion"] == ["none", "none"])
    return {"id": "SCALE001-M7-R1 offline contract fixtures (representation level)", "all_pass": all(v["pass"] for v in fx.values()), "fixtures": fx,
            "scope": "representations preserve the distinctions and agree with the recorded counts; no claim about manipulation generalization or acquisition performance"}


def live(work):
    """Replay through the unchanged M3 sandbox. Selected inputs: every stored M4-V1 capability input whose history holds a
    gripper opening executed by the capability (source from steps.jsonl), i.e. an invocation that followed its own release."""
    import numpy as np
    import scale001_m3_runtime as RT
    work = Path(work)
    lib = LIB.load()["records"]
    progs = {k: ROOT / CR.value(lib[c], "source_location") for k, c in (("v3", V3), ("v3s", V3S))}

    def run(prog, obs_dir):
        sb = RT.open_sandbox([(prog.parent, "/cap"), (obs_dir, "/obs")])
        cell = lambda code: RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps({code}))")  # noqa: E731
        try:
            if cell(f"cap_load('/cap/{prog.name}')")[0] != "loaded":
                return {"error": "load"}
            instr = str(np.load(obs_dir / "history.npz")["instruction"])
            if cell(f"cap_reset({instr!r}, '/obs/history.npz')")[0] is None:
                return {"error": "reset"}
            n = cell("int(__cap__.n_stack_releases())")[0]
            try:
                res = cell("cap_step('/obs/obs.npz', 300)")[0] or {}
            except RT.CS.SandboxError as e:
                return {"n_stack_releases": n, "killed": str(e)[-80:]}
            return {"n_stack_releases": n, "status": res.get("status"), "evidence": res.get("evidence"), "n_actions": None if res.get("actions") is None else len(res["actions"])}
        finally:
            try:
                sb.close()
            except Exception:  # noqa: BLE001
                pass

    rows = []
    for d in sorted((EXT / "m4r1").glob("v1_b0*/cap/*/obs")):
        ep = d.parent.name
        src = PROV.load_steps(d.parents[2] / "record" / ep / "steps.jsonl")
        h = dict(np.load(d / "history.npz"))
        ev = list(zip(h["gripper_events/step"].tolist(), h["gripper_events/arm"].tolist(), h["gripper_events/to"].tolist()))
        own = [i for i, (s, _, _) in enumerate(ev) if src.get(s) == PROV.CAPABILITY]
        if not any(ev[i][2] == "open" for i in own):
            continue
        cf = work / d.parts[-4] / ep
        cf.mkdir(parents=True, exist_ok=True)
        keep = [i for i in range(len(ev)) if i not in own]
        np.savez(cf / "history.npz", **{k: (v[keep] if k.startswith("gripper_events/") else v) for k, v in h.items()})
        (cf / "obs.npz").write_bytes((d / "obs.npz").read_bytes())
        row = {"input": f"{d.parts[-4]}/{ep}", "gripper_events": len(ev), "capability_source_events_removed_in_constructed_history": len(own),
               "v3_real": run(progs["v3"], d), "v3_constructed": run(progs["v3"], cf), "v3s_real": run(progs["v3s"], d)}
        a, b, c = row["v3_real"], row["v3_constructed"], row["v3s_real"]
        row["v3_counts_own_release"] = None if None in (a.get("n_stack_releases"), b.get("n_stack_releases")) else a["n_stack_releases"] > b["n_stack_releases"]
        row["own_release_unlocks_top_branch"] = NOT_YET in str(b.get("evidence")) and NOT_YET not in str(a.get("evidence")) and "killed" not in a
        row["v3s_contract_abstention"] = ABL in str(c.get("evidence")) and c.get("status") == "abstain" and c.get("n_actions") is None
        rows.append(row)
        print(len(rows), row["input"], a.get("n_stack_releases"), b.get("n_stack_releases"), "|", a.get("evidence"), "|", b.get("evidence"), "|", c.get("evidence"), flush=True)
    n = len(rows)
    return {"id": "SCALE001-M7-R1 live offline contract replay (M3 sandbox, CPU; no simulator)", "providers": {k: p.name for k, p in progs.items()}, "n_inputs": n,
            "selection": "every stored M4-V1 (10350-10379) capability input whose history contains a capability-source gripper opening",
            "constructed_history": "the stored history with capability-source gripper events removed (source from steps.jsonl); a CONSTRUCTED counterfactual input, never used in any evaluation",
            "v3_counts_own_release": sum(r["v3_counts_own_release"] is True for r in rows), "own_release_unlocks_top_branch": sum(r["own_release_unlocks_top_branch"] for r in rows),
            "v3s_contract_abstention": sum(r["v3s_contract_abstention"] for r in rows),
            "known_facts_reproduced": {"v3 counts its own release (all inputs)": n > 0 and all(r["v3_counts_own_release"] is True for r in rows),
                                       "v3s abstains where v3's count unlocks the top branch": all(r["v3s_contract_abstention"] for r in rows if r["own_release_unlocks_top_branch"])},
            "note": "stored pairs are (history at invocation start, LAST observation of that invocation); each provider runs one fresh reset + step; disagreements are reported as they are",
            "rows": rows}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "offline":
        res = offline()
    elif len(sys.argv) == 4 and sys.argv[1] == "live":
        res = live(sys.argv[3])
    else:
        sys.exit(__doc__)
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "fixtures")} | ({"pass": {k: v["pass"] for k, v in res["fixtures"].items()}} if "fixtures" in res else {}), indent=1))
