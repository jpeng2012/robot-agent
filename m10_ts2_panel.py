#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S2: the frozen development PANEL, the PREPARATION launch (baseline and offline-check inputs) and
the agent's EVIDENCE folder (TRUSTED SIDE). Turn 81; CPU-tested only; nothing here has run in a simulator.
Protocol: docs/scale001/m10/turn_switch/s2/S2_PROTOCOL.md.

  policy-venv/bin/python -B m10_ts2_panel.py build      CPU: panel items (trusted), prefix files, preparation plans
  policy-venv/bin/python -B m10_ts2_panel.py manifest   what a preparation authorization must repeat
  policy-venv/bin/python -B m10_ts2_panel.py prep       ONE launch, $0: the do-nothing fixture on the 8 situations; refused
                                                        without the user's written record (not authorized in turn 81)
  policy-venv/bin/python -B m10_ts2_panel.py finish     CPU: baseline records, the agent folder, its leak check
  Amendment 1 (turn 83, S2_AMENDMENT_1.md): build_expanded (CPU, once) | manifest_prep2 | prep2 (ONE launch, 5 episodes, needs
  the user's written record; not authorized in turn 83) | finish2 (CPU: matched baselines, frozen go/no-go, expanded agent folder)

PANEL (frozen before any S2 execution, from S1 / S1b only):
  F  the S1 failures whose S1b prefix replay was faithful at step 100: 14003, 14005, 14011, 14012, 14016, 14018 (all six);
  S  the S1 successes still running after step 100 whose S1b replay was faithful: 14001, 14002;
  invalid reconstruction (kept out, not a physical failure): 14004 (finger 3.05 mm > 2 mm at step 100).
Situation names are case_01..case_08 in the order of sha256("m10ts2|<seed>"); seeds stay in the trusted items only.
Each item's prefix is S1's recorded actions 1..100 (the file S1b replayed), and its expected state at step 100 is S1's
privileged row there (the S1b fidelity rule compares every run with it).

PREPARATION (one launch, arm F with the do-nothing fixture, every call an observation that keeps pi0.5's chunk):
  - the baseline run of each situation (pi0.5 with the same trigger and budget as a candidate run);
  - the runtime's own inputs of the first call at step 100 (history.npz, obs.npz) for the agent's offline check_program;
  - its fidelity at step 100 (a situation whose baseline run is not faithful is never counted).
No retry. A situation without trigger inputs gets no offline check case; it is still scored."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ts2_score as SC  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402

EXT = TS.EXT
DATA = EXT / "out/m10ts2"
PANEL, AGENT = DATA / "panel", DATA / "agent"
ITEMS, PREFIX, BASE = PANEL / "items.json", PANEL / "prefix", PANEL / "baseline.json"
RUNS = TS.RUNS
DOCS = TS.DOCS / "s2"
LAUNCHER = DOCS / "run_ts2.sh"
PREP_LABEL, PREP_LEDGER = "ts2_prep", DATA / "gpu_ledger_prep.jsonl"
PREP_AUTH = DOCS / "prep_authorization.json"
FAIL_SEEDS, SUCC_SEEDS, INVALID = (14003, 14005, 14011, 14012, 14016, 14018), (14001, 14002), {14004: "finger 3.05 mm > 2 mm tolerance at step 100 (S1b)"}
S_PER_STEP, START_S = 0.25, 300                                  # worst-case accounting (= m10_ho_toolhost); measured S1/S1b: 0.186 s/step + 200 s
MEASURED = {"s_per_step": 0.186, "start_s": 200, "from": "S1 (10,130 steps, 2,086.3 s) and S1b (900 steps, 367.9 s)"}
GB_PER_STEP = 0.0492 / 10130                                     # measured in S1 (0.0492 GB for 10,130 steps)
GB_PER_STEP_RUN = 0.0526 / 7834                                  # measured in ts2_prep (whole launch folder: 0.0526 GB for 7,834 steps)
HIDDEN = set(range(14000, 14020)) | set(range(TS.RESERVED[0], TS.RESERVED[1] + 1)) | set(range(3100, 3120))   # S1 block, reserved block, S0 pool


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def opaque_order(seeds):
    return sorted(seeds, key=lambda s: hashlib.sha256(f"m10ts2|{s}".encode()).hexdigest())


def worst_h(n_items):
    return (n_items * TS.EPISODE_STEPS * S_PER_STEP + START_S) / 3600


def expected_h(n_items, steps=None):
    return ((steps if steps is not None else n_items * TS.EPISODE_STEPS) * MEASURED["s_per_step"] + MEASURED["start_s"]) / 3600


# ------------------------------------------------------------------ the panel (CPU)
def panel_items(s1=None):
    """The frozen panel from S1's records and S1b's fidelity result (docs/scale001/m10/turn_switch/s1_result.json)."""
    s1 = s1 or json.loads((TS.DOCS / "s1_result.json").read_text())
    fid = {e["seed"]: e for e in s1["s1b"]["episodes"]}
    eps = {e["seed"]: e for e in s1["episodes"]}
    for s in FAIL_SEEDS + SUCC_SEEDS:
        assert fid[s]["faithful_at_100"] is True, f"{s}: not a faithful reconstruction"
        assert eps[s]["success"] is (s in SUCC_SEEDS), f"{s}: wrong set"
    for s in INVALID:
        assert fid[s]["faithful_at_100"] is False
    items = []
    for n, s in enumerate(opaque_order(FAIL_SEEDS + SUCC_SEEDS), 1):
        e = eps[s]
        hdr, rows = TS.priv(RUNS / TS.S1, s, e["episode"])
        items.append({"opaque": f"case_{n:02d}", "seed": s, "set": "F" if s in FAIL_SEEDS else "S", "source_episode": e["episode"], "trigger_step": SC.T,
                      "s1": {"steps": e["steps"], "success": e["success"], "class": e["class"]},
                      "expect": {"hdr": {k: hdr[k] for k in ("articulations", "robot_active_joints")}, "row": rows[SC.T]}})
    return {"items": items, "sets": {k: [i["opaque"] for i in items if i["set"] == k] for k in SC.SETS}, "set_meaning": SC.SETS,
            "invalid_reconstruction": {str(k): v for k, v in INVALID.items()}, "rule": __doc__.split("PANEL")[1].split("PREPARATION")[0].strip()}


def prefix_files(items, d=PREFIX):
    """Recorded actions 1..T of each situation's S1 episode (the rows S1b replayed), in the frozen recorder's replay format."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for i in items:
        src = RUNS / TS.S1 / "record" / f"ep{i['source_episode']:02d}_seed{i['seed']}" / "steps.jsonl"
        rows = [r for r in SC._jsonl(src) if "action" in r and 1 <= r["step"] <= SC.T]
        assert [r["step"] for r in rows] == list(range(1, SC.T + 1))
        with open(d / f"{i['opaque']}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"step": r["step"], "action": r["action"]}) + "\n")
    return d


def build():
    if ITEMS.exists():
        raise SystemExit(f"{ITEMS} exists; the panel is built once")
    p = panel_items()
    PANEL.mkdir(parents=True, exist_ok=True)
    prefix_files(p["items"])
    ITEMS.write_text(json.dumps(p, indent=1) + "\n")
    plan = SC.plans(p["items"], "F", PREFIX, TS.ABSTAIN, stage="S2_prep")
    (PANEL / "plans_prep.json").write_text(json.dumps(plan, indent=1) + "\n")
    return {"items": [(i["opaque"], i["set"]) for i in p["items"]], "items_sha256": sha(ITEMS), "prefix": {f.name: sha(f) for f in sorted(PREFIX.glob("*.jsonl"))}}


def load():
    return json.loads(ITEMS.read_text())


# ------------------------------------------------------------------ the preparation launch (GPU; only under a written authorization)
def caps_prep():
    return {"launches": 1, "episodes": 8, "gpu_h_cap": round(worst_h(8), 3), "expected_gpu_h": round(expected_h(8), 3), "api_usd": 0, "model_requests": 0,
            "extra_storage_gb": 0.06, "program": "do-nothing fixture (docs/scale001/m4r1/fixtures/abstain.py)", "retries": 0}


def launch(label, plan, ledger, cap_s, kind):
    """The existing driver (scale001_m4rc_v1_driver.run_process) with turn_switch's configuration, S1's instructions, the S2
    launcher and the given ledger; the generator's GPU-library mount swapped as in m10_ts_s1. Returns (wall_s, rc, cleanup)."""
    V = TS.configure(TS.EP_WORST_S)
    V.LAUNCHER = str(LAUNCHER)
    V.V3 = next((p["capability"] for p in plan if "capability" in p), str(TS.ABSTAIN))
    V.LEDGER = V.DRV.LEDGER = str(ledger)
    V.CAP_S = V.DRV.CAP_S = cap_s
    return V.run_process(label, plan, min(V.CLIENT_TIMEOUT_S, cap_s - V.DRV.gpu_used_s()), kind)


def libraries(launcher=LAUNCHER):
    """The validated S1 check (m10_ts_s1.loaded_driver / libs_match): the loaded driver against the libraries the driver's
    containers mount (after m10_ts_s1.configure's swap) and those the launcher mounts."""
    V = TS.configure(TS.EP_WORST_S)
    drv = TS.loaded_driver()
    gen = [x.split(":")[0] for x in V.DRV.GPU_DOCKER if x.endswith(":/nvlibs:ro")]
    sim = [x.split("NVL=")[1].split()[0].replace("$S", str(EXT)) for x in Path(launcher).read_text().splitlines() if "NVL=" in x]
    return {"loaded_driver": drv, "generator_mount": gen, "simulator_mount": sim,
            "generator_match": len(gen) == 1 and TS.libs_match(gen[0], drv), "simulator_match": len(sim) == 1 and TS.libs_match(sim[0], drv)}


def manifest_prep():
    mods = ["m10_ts2_panel.py", "m10_ts2_score.py", "m10_ts2_client.py", "m10_ts_client.py", "m10_ts_s1.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py",
            "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "m10_ho_calling.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py",
            "scale001_m3_runtime.py", "scale001_serve_m3.py", "scale001_priv_recorder_b2b.py"]
    files = [LAUNCHER, TS.INSTR, TS.ABSTAIN, DOCS / "S2_PROTOCOL.md", TS.DOCS / "s1_result.json"]
    data = {"items.json": ITEMS, "plans_prep.json": PANEL / "plans_prep.json", **{f"prefix/{p.name}": p for p in sorted(PREFIX.glob("*.jsonl"))}}
    return {"stage": "m10_ts2_prep", "label": PREP_LABEL, "caps": caps_prep(), "modules_sha256": {m: sha(ROOT / m) for m in mods},
            "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files},
            "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()}}


def prep_refusal():
    a = json.loads(PREP_AUTH.read_text()) if PREP_AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no preparation authorization from the user"
    if a.get("manifest") != manifest_prep():
        return "the authorization is for different files or limits"
    if (RUNS / PREP_LABEL).exists() or BASE.exists():
        return "the preparation launch has already run; it runs once"
    return None


def prep():
    """ONE launch. Guards: authorization bound to the manifest, run once, the S1 libraries check, simulator, disk, GPU cap."""
    import scale001_m4_simguard as SG
    why = prep_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    lib = libraries()
    if not (lib["generator_match"] and lib["simulator_match"]) or SG.busy():
        sys.exit(f"pre-launch check failed: {lib if SG.busy() is None else SG.busy()}; nothing was run")
    plan = json.loads((PANEL / "plans_prep.json").read_text())
    cap_s = caps_prep()["gpu_h_cap"] * 3600
    wall, rc, cl = launch(PREP_LABEL, plan, PREP_LEDGER, cap_s, "ts2_prep")
    rec = {"label": PREP_LABEL, "wall_s": wall, "rc": rc, "cleanup": cl}
    (DATA / "prep_run.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ------------------------------------------------------------------ after the preparation launch (CPU, policy environment)
def npz_keys(path):
    import numpy as np
    keys = set()
    with np.load(path, allow_pickle=True) as z:
        for k in z.files:
            keys |= set(k.split("/"))
            v = z[k]
            if v.dtype == object and v.shape == ():
                o = v.item()
                stack = [o]
                while stack:
                    x = stack.pop()
                    if isinstance(x, dict):
                        keys |= set(map(str, x))
                        stack += list(x.values())
    return sorted(keys)


def library_entries():
    """The stored programs whose record declares this robot's embodiment (bimanual, 2 x 6 arm joints + 2 grippers, 14-D joint
    targets): source and the record's interface, status and termination, as Stage 2 of the handover gave its one program.
    Every other library entry is listed by id, family and declared applicability only (they were acquired for other robots
    or environments)."""
    import m7_capability_record as CR7
    import m7_library_access as ACC
    import m10_library as ML
    lib = ACC.Library(ML.load())
    usable, other = [], []
    for pid in sorted(lib.records):
        r = lib.records[pid]
        comp = CR7.value(r, "backend_compatibility")
        emb = comp.get("embodiment", "") if isinstance(comp, dict) else ""
        row = {"id": pid, "family": r.get("family"), "declared_applicability": comp if isinstance(comp, (dict, str)) else None}
        (usable if emb.startswith("bimanual, 2 x 6 arm joints + 2 grippers (14-D joint targets)") else other).append(row)
    return lib, usable, other


def build_agent(prep_dir=None, dest=AGENT):
    """The agent's /evidence: one folder per situation with the runtime's own inputs of the call at step 100 (when the
    preparation launch saved them), index.json, panel.json, library/ and an empty continuation/. Written once."""
    import m7_capability_record as CR7
    prep_dir, dest = Path(prep_dir or RUNS / PREP_LABEL), Path(dest)
    if dest.exists():
        raise SystemExit(f"{dest} exists; the agent folder is built once")
    p = load()
    eps = {e["plan"]["situation"]: e for e in SC._jsonl(prep_dir / "record/episodes.jsonl")}
    cases = []
    for i in p["items"]:
        d = dest / i["opaque"]
        d.mkdir(parents=True)
        e = eps.get(i["opaque"])
        src = prep_dir / "record" / f"ep{e['episode']:02d}_seed{e['seed']}" / "trigger_inputs" if e else None
        ok = bool(src) and (src / "history.npz").exists() and (src / "obs.npz").exists()
        if ok:
            shutil.copyfile(src / "history.npz", d / "history.npz")
            shutil.copyfile(src / "obs.npz", d / "trigger_obs.npz")
        cases.append({"case": i["opaque"], "trigger_step": SC.T, "invocation": 1, "offline_check_inputs": ok})
    (dest / "index.json").write_text(json.dumps({"note": "One folder per situation: a moment of an episode in which the policy had acted alone for "
                                                         f"{SC.T} steps and your program is called for the first time. history.npz and trigger_obs.npz are the exact "
                                                         "inputs of reset() and of the first step() at that call.", "cases": cases}, indent=1) + "\n")
    (dest / "panel.json").write_text(json.dumps({"situations": [i["opaque"] for i in p["items"]], "trigger_steps": list(range(100, 1200, 100)), "steps_after_first_trigger": SC.BUDGET,
                                                 "note": "Saving a version scores it with the policy in every situation: the episode is replayed as recorded up to step 100, "
                                                         "then runs under the policy and your program to step 1,200 or the end of the task."}, indent=1) + "\n")
    lib, usable, other = library_entries()
    for row in usable:
        d = dest / "library" / row["id"]
        d.mkdir(parents=True)
        r = lib.records[row["id"]]
        (d / "source.py").write_text(lib.read_source(row["id"], "acquisition_reference"))
        (d / "record.json").write_text(json.dumps({"id": row["id"], "status": "experimental: not validated, not qualified", "acquired_for": row["family"],
                                                   **{k: CR7.value(r, k) for k in ("functional_interface", "implementation_sha256", "termination_conditions")}}, indent=1) + "\n")
    (dest / "library" / "index.json").write_text(json.dumps({"note": "Programs acquired earlier for other tasks. The ones in folders here declare this robot's "
                                                                     "embodiment; nobody has checked whether any is useful for this task.",
                                                             "for_this_robot": [r["id"] for r in usable], "other_entries": other}, indent=1) + "\n")
    (dest / "continuation").mkdir()
    return {"cases": cases, "library_for_this_robot": [r["id"] for r in usable], "library_other": len(other)}


def finish(prep_dir=None):
    """Baseline records of the preparation launch (trusted), the agent folder and its leak check (fail closed)."""
    prep_dir = Path(prep_dir or RUNS / PREP_LABEL)
    p = load()
    rec = SC.outcomes(prep_dir, p["items"])
    missing = sorted(i["opaque"] for i in p["items"] if i["opaque"] not in rec)
    BASE.write_text(json.dumps({"label": prep_dir.name, "missing": missing, "records": rec}, indent=1, default=str) + "\n")
    out = build_agent(prep_dir)
    leaks = SC.leak_refusals(AGENT, HIDDEN, npz_keys=npz_keys)
    out.update(baseline={k: {"success": v["success"], "faithful_at_T": v["fidelity"]["ok"], "trigger_inputs": v["trigger_inputs"]} for k, v in rec.items()}, missing=missing,
               leaks=leaks, agent_files={str(f.relative_to(AGENT)): sha(f) for f in sorted(AGENT.rglob("*")) if f.is_file()})
    (PANEL / "finish.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    if leaks:
        shutil.rmtree(AGENT)
        out["agent_folder"] = "removed: the leak check failed"
    return out


# ------------------------------------------------------------------ AMENDMENT 1: EXPANSION (turn 83; S2_AMENDMENT_1.md)
# Five more preservation states (all S1 successes still running after step 100 that S1b's frozen sample did not take), one
# combined replay-fidelity + do-nothing baseline launch (ts2_prep2, not authorized in turn 83), the frozen preservation-coverage
# go/no-go, and the expanded scoring panel: every situation of the 13 whose matched baseline reconstruction is faithful.
XDIR = PANEL / "expanded"
XITEMS, XPREFIX, XBASE, XGO = XDIR / "items.json", XDIR / "prefix", XDIR / "baseline.json", XDIR / "go_no_go.json"
XAGENT = DATA / "agent_x"
PREP2_LABEL, PREP2_LEDGER, PREP2_AUTH = "ts2_prep2", DATA / "gpu_ledger_prep2.jsonl", DOCS / "prep2_authorization.json"
ADD_SEEDS = (14007, 14008, 14014, 14015, 14017)                  # = added_seeds(): checked against S1's records at build time
GO_RULE = {"min_preservation": 4, "min_preservation_after_step_200": 2, "min_improvement": 4}


def added_seeds(s1=None):
    """S1 successes still running after step 100 (S1's own steps > 100) that S1b's frozen sample (successes in seed order, at
    most 3) did not take; never the invalid reconstruction. No selection on fidelity, completion time or expected outcome."""
    s1 = s1 or json.loads((TS.DOCS / "s1_result.json").read_text())
    sampled = {e["seed"] for e in s1["s1b"]["episodes"]}
    return tuple(sorted(e["seed"] for e in s1["episodes"] if e["success"] and e["steps"] > SC.T and e["seed"] not in sampled and e["seed"] not in INVALID))


def x_order(seeds):
    return sorted(seeds, key=lambda s: hashlib.sha256(f"m10ts2x|{s}".encode()).hexdigest())


def expanded_items(s1=None):
    """All 13 situations under new opaque names (hash order with a new salt over all of them, so a name does not tell an added
    situation from an earlier one). The 8 earlier ones keep their trusted records and their earlier name (prep_case)."""
    s1 = s1 or json.loads((TS.DOCS / "s1_result.json").read_text())
    assert added_seeds(s1) == ADD_SEEDS, added_seeds(s1)
    old = {i["seed"]: i for i in load()["items"]}
    eps = {e["seed"]: e for e in s1["episodes"]}
    names = {s: f"case_{n:02d}" for n, s in enumerate(x_order(list(old) + list(ADD_SEEDS)), 1)}
    items = []
    for s in sorted(names, key=names.get):
        if s in old:
            i = old[s]
            items.append({**i, "opaque": names[s], "prep_case": i["opaque"], "added": False, "baseline_run": PREP_LABEL})
        else:
            e = eps[s]
            hdr, rows = TS.priv(RUNS / TS.S1, s, e["episode"])
            items.append({"opaque": names[s], "seed": s, "set": "S", "source_episode": e["episode"], "trigger_step": SC.T,
                          "s1": {"steps": e["steps"], "success": e["success"], "class": e["class"]},
                          "expect": {"hdr": {k: hdr[k] for k in ("articulations", "robot_active_joints")}, "row": rows[SC.T]},
                          "prep_case": None, "added": True, "baseline_run": PREP2_LABEL})
    return items


def build_expanded():
    """CPU, once: expanded items (trusted), all 13 prefix files under the new names (the 8 earlier ones byte-identical to their
    frozen files), and the plans of the one expansion launch (the 5 added situations only)."""
    if XITEMS.exists():
        raise SystemExit(f"{XITEMS} exists; the expansion is built once")
    items = expanded_items()
    XDIR.mkdir(parents=True, exist_ok=True)
    XPREFIX.mkdir(exist_ok=True)
    prefix_files([i for i in items if i["added"]], XPREFIX)
    for i in items:
        if not i["added"]:
            shutil.copyfile(PREFIX / f"{i['prep_case']}.jsonl", XPREFIX / f"{i['opaque']}.jsonl")
    XITEMS.write_text(json.dumps({"items": items, "added_seeds": list(ADD_SEEDS), "rule": added_seeds.__doc__.strip()}, indent=1) + "\n")
    plan = SC.plans([i for i in items if i["added"]], "F", XPREFIX, TS.ABSTAIN, stage="S2_prep")
    (XDIR / "plans_prep2.json").write_text(json.dumps(plan, indent=1) + "\n")
    return {"items": [(i["opaque"], i["seed"], i["prep_case"]) for i in items], "items_sha256": sha(XITEMS), "prefix": {f.name: sha(f) for f in sorted(XPREFIX.glob("*.jsonl"))}}


def load_x():
    return json.loads(XITEMS.read_text())


def caps_prep2():
    return {"launches": 1, "episodes": len(ADD_SEEDS), "gpu_h_cap": round(worst_h(len(ADD_SEEDS)), 3), "expected_gpu_h": round(expected_h(len(ADD_SEEDS)), 3),
            "api_usd": 0, "model_requests": 0, "extra_storage_gb": 0.05, "program": "do-nothing fixture (docs/scale001/m4r1/fixtures/abstain.py)", "retries": 0}


def manifest_prep2():
    mods = ["m10_ts2_panel.py", "m10_ts2_score.py", "m10_ts2_client.py", "m10_ts_client.py", "m10_ts_s1.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py",
            "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "m10_ho_calling.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py",
            "scale001_m3_runtime.py", "scale001_serve_m3.py", "scale001_priv_recorder_b2b.py"]
    files = [LAUNCHER, TS.INSTR, TS.ABSTAIN, DOCS / "S2_PROTOCOL.md", DOCS / "S2_AMENDMENT_1.md", TS.DOCS / "s1_result.json"]
    data = {"expanded/items.json": XITEMS, "expanded/plans_prep2.json": XDIR / "plans_prep2.json", **{f"expanded/prefix/{p.name}": p for p in sorted(XPREFIX.glob("*.jsonl"))}}
    return {"stage": "m10_ts2_prep2", "label": PREP2_LABEL, "caps": caps_prep2(), "go_rule": GO_RULE, "modules_sha256": {m: sha(ROOT / m) for m in mods},
            "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files},
            "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()}}


def prep2_refusal():
    a = json.loads(PREP2_AUTH.read_text()) if PREP2_AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no expansion-launch authorization from the user"
    if a.get("manifest") != manifest_prep2():
        return "the authorization is for different files or limits"
    if (RUNS / PREP2_LABEL).exists() or XBASE.exists():
        return "the expansion launch has already run; it runs once"
    return None


def prep2():
    """ONE launch (5 episodes): each added situation's prefix replay (fidelity at step 100) and its do-nothing baseline run to
    step 1,200 or success, with the step-100 runtime inputs saved. Guards as prep()."""
    import scale001_m4_simguard as SG
    why = prep2_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    lib = libraries()
    if not (lib["generator_match"] and lib["simulator_match"]) or SG.busy():
        sys.exit(f"pre-launch check failed: {lib if SG.busy() is None else SG.busy()}; nothing was run")
    plan = json.loads((XDIR / "plans_prep2.json").read_text())
    wall, rc, cl = launch(PREP2_LABEL, plan, PREP2_LEDGER, caps_prep2()["gpu_h_cap"] * 3600, "ts2_prep2")
    rec = {"label": PREP2_LABEL, "wall_s": wall, "rc": rc, "cleanup": cl}
    (DATA / "prep2_run.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def go_no_go(items, base):
    """FROZEN in turn 83 before any expansion outcome was observed. On the 13 situations with their matched baseline runs:
      preservation  = faithful at step 100 and the matched baseline completed: >= 4, of which >= 2 completed after step 200
                      (so at least two scheduled calls happened before completion);
      improvement   = faithful at step 100 and the matched baseline did not complete: >= 4;
      records       = every added situation has a baseline record.
    GO: finalize the expanded panel and the amended session manifest for the focused audit. NO-GO: stop for review; the panel
    is not changed."""
    rows = {i["opaque"]: base.get(i["opaque"]) for i in items}
    missing = sorted(k for k, r in rows.items() if r is None)
    ok = {k: r for k, r in rows.items() if r is not None and r["fidelity"]["ok"]}
    pres = sorted(k for k, r in ok.items() if r["success"])
    late = sorted(k for k in pres if (ok[k]["success_step"] or 0) > 200)
    imp = sorted(k for k, r in ok.items() if not r["success"])
    checks = {"preservation": len(pres) >= GO_RULE["min_preservation"], "preservation_after_step_200": len(late) >= GO_RULE["min_preservation_after_step_200"],
              "improvement": len(imp) >= GO_RULE["min_improvement"], "records": not missing}
    return {"go": all(checks.values()), "checks": checks, "preservation": pres, "preservation_after_step_200": late, "improvement": imp,
            "invalid_reconstruction": sorted(k for k, r in rows.items() if r is not None and not r["fidelity"]["ok"]), "missing": missing, "rule": GO_RULE}


def expanded_baseline(items, prep_base, prep2_rec):
    """Matched baseline record per expanded situation (earlier ones from ts2_prep by their earlier name, added ones from
    ts2_prep2), each with its consistency class (S1 outcome vs matched baseline outcome; descriptive)."""
    out = {}
    for i in items:
        r = prep2_rec.get(i["opaque"]) if i["added"] else prep_base.get(i["prep_case"])
        if r is not None:
            out[i["opaque"]] = {**r, "situation": i["opaque"], "consistency": SC.consistency(i["s1"]["success"], r["success"])}
    return out


def finish2(prep2_dir=None):
    """CPU after the expansion launch: matched baselines of all 13, the go/no-go (frozen), and only on GO the expanded agent folder
    (the faithful situations; runtime inputs from the matched baseline run), its leak check and the NPZ provenance audit."""
    import m10_ts2_npz_audit as AUD
    prep2_dir = Path(prep2_dir or RUNS / PREP2_LABEL)
    x = load_x()
    items = x["items"]
    prep_base = json.loads(BASE.read_text())["records"]
    rec2 = SC.outcomes(prep2_dir, [i for i in items if i["added"]])
    base = expanded_baseline(items, prep_base, rec2)
    g = go_no_go(items, base)
    XBASE.write_text(json.dumps({"runs": [PREP_LABEL, prep2_dir.name], "records": base}, indent=1, default=str) + "\n")
    XGO.write_text(json.dumps(g, indent=1) + "\n")
    out = {"go_no_go": g, "baseline": {k: {"seed_set": next(i["set"] for i in items if i["opaque"] == k), "s1_success": next(i["s1"]["success"] for i in items if i["opaque"] == k),
                                           "baseline_success": v["success"], "success_step": v["success_step"], "faithful_at_T": v["fidelity"]["ok"],
                                           "consistency": v["consistency"], "trigger_inputs": v["trigger_inputs"]} for k, v in base.items()}}
    if g["go"]:
        scoring = [i for i in items if i["opaque"] in base and base[i["opaque"]]["fidelity"]["ok"]]
        out["agent"] = build_agent_x(scoring, prep2_dir)
        out["leaks"] = SC.leak_refusals(XAGENT, HIDDEN, npz_keys=npz_keys)
        out["npz_audit"] = AUD.audit_x(scoring, prep2_dir)
        if out["leaks"] or out["npz_audit"]["findings"]:
            shutil.rmtree(XAGENT)
            out["agent_folder"] = "removed: the leak check or the provenance audit failed"
    (XDIR / "finish2.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def scoring_items():
    """The expanded scoring panel (after finish2 on GO): the situations whose matched baseline run is faithful."""
    base = json.loads(XBASE.read_text())["records"]
    return [{**i, "consistency": base[i["opaque"]]["consistency"]} for i in load_x()["items"] if i["opaque"] in base and base[i["opaque"]]["fidelity"]["ok"]]


def build_agent_x(scoring, prep2_dir, dest=XAGENT):
    """As build_agent, for the expanded scoring panel: each case folder holds the step-100 runtime inputs of its matched
    baseline run (copied from the earlier agent folder for the 8 earlier situations, from ts2_prep2 for the added ones)."""
    dest = Path(dest)
    if dest.exists():
        raise SystemExit(f"{dest} exists; the expanded agent folder is built once")
    eps = {e["plan"]["situation"]: e for e in SC._jsonl(Path(prep2_dir) / "record/episodes.jsonl")}
    cases = []
    for i in scoring:
        d = dest / i["opaque"]
        d.mkdir(parents=True)
        if i["added"]:
            e = eps.get(i["opaque"])
            src = Path(prep2_dir) / "record" / f"ep{e['episode']:02d}_seed{e['seed']}" / "trigger_inputs" if e else None
            pairs = [(src / "history.npz", "history.npz"), (src / "obs.npz", "trigger_obs.npz")] if src else []
        else:
            pairs = [(AGENT / i["prep_case"] / f, f) for f in ("history.npz", "trigger_obs.npz")]
        ok = bool(pairs) and all(s.exists() for s, _ in pairs)
        for s, f in pairs if ok else []:
            shutil.copyfile(s, d / f)
        cases.append({"case": i["opaque"], "trigger_step": SC.T, "invocation": 1, "offline_check_inputs": ok})
    (dest / "index.json").write_text(json.dumps({"note": json.loads((AGENT / "index.json").read_text())["note"], "cases": cases}, indent=1) + "\n")
    panel = json.loads((AGENT / "panel.json").read_text())
    (dest / "panel.json").write_text(json.dumps({**panel, "situations": [i["opaque"] for i in scoring]}, indent=1) + "\n")
    shutil.copytree(AGENT / "library", dest / "library")
    (dest / "continuation").mkdir()
    return {"cases": cases, "library": json.loads((dest / "library/index.json").read_text())["for_this_robot"]}


def worst_h_x(n=None):
    return worst_h(n if n is not None else len(load_x()["items"]))


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"build": build, "manifest": manifest_prep, "prep": prep, "finish": finish, "build_expanded": build_expanded, "manifest_prep2": manifest_prep2,
         "prep2": prep2, "finish2": finish2}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__)
