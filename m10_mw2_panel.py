#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse, stages E1/E2: the open_microwave development PANEL, the E1 preparation launch (replay
fidelity, matched baselines, offline-check inputs) and the two arms' EVIDENCE folders (TRUSTED SIDE). Turn 101; CPU-tested only.
NOT AUTHORIZED: E1 needs the user's written record that repeats manifest_prep(). Protocol: docs/scale001/m10/external_skills/e1/E1_E2_PROTOCOL.md.

A task adapter over the audited turn_switch S2 files, which are imported and never edited:
  m10_ts2_score   plans, outcomes, the S1b fidelity rule at step 100 (m10_ts_s1.compare, frozen tolerances), the amended pair
                  rule (paired_x, totals_x), the agent record, feedback, export and leak check
  m10_ts2_panel   prefix_files, build_agent, library_entries, npz_keys, worst_h
  m10_mw_e0       the open_microwave driver configuration, instructions and library check validated in E0
  m10_ts3_launch  the launch adapter and frozen launcher run_ts3r3.sh that E0 ran on this task
New here, and nothing else: the selection rule, this task's leak words and hidden numbers, the file listing, the shelf copy for arm B.

  policy-venv/bin/python -B m10_mw2_panel.py select | build | manifest | prep | finish

SELECTION RULE (frozen before any E1 execution; from E0's committed result only):
  strata      S7167 official successes on variant 7167 (quota 4); F7167 official failures on 7167 (quota 3); F7310 official
              failures on 7310 (quota 5). Every E0 episode ran more than 100 steps, so all 20 are candidates.
  order       inside a stratum by sha256("m10mw2|<seed>"), ascending. Nothing else enters: no door angle, no failure pattern.
  E1          one launch replays all 20 candidates (the do-nothing fixture after step 100).
  panel       in each stratum the first <quota> candidates, in that order, whose E1 run is faithful at step 100. A stratum one short
              is accepted and reported; a larger shortfall stops for review (go_no_go).
Situation names are case_01..case_20 over all 20 in the same hash order; seeds, variants and strata stay in trusted files."""
import contextlib
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_mw_e0 as E  # noqa: E402
import m10_ts2_panel as P  # noqa: E402
import m10_ts2_score as SC  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402

STAGE, TASK = "m10_mw2", E.TASK
EXT, RUNS = E.EXT, TS.RUNS
DOCS = E.DOCS.parent / "e1"
DATA = EXT / "out/m10mw2"
PANEL = DATA / "panel"
ITEMS, PREFIX, PLANS, BASE, GO, FINISH = PANEL / "items.json", PANEL / "prefix", PANEL / "plans_prep.json", PANEL / "baseline.json", PANEL / "go_no_go.json", PANEL / "finish.json"
SELECTION = DOCS / "panel_selection.json"                          # committed copy of the frozen selection (trusted side, no state rows)
AGENT = {"A": DATA / "agent_A", "B": DATA / "agent_B"}
SHELF, SHELF_DIR = DATA / "shelf", "external"                      # built by m10_mw2_shelf; copied into arm B's folder as /evidence/external
E0_RUN, E0_RESULT = RUNS / E.LABEL, E.RESULT
PREP_LABEL, PREP_LEDGER, PREP_CLAIM, PREP_RECORD = "mw2_prep", DATA / "gpu_ledger_prep.jsonl", DATA / "e1.claim", DATA / "prep_run.json"
PREP_AUTH = DOCS / "e1_authorization.json"
LAUNCHER, LAUNCHER_SHA256 = E.LAUNCHER, E.LAUNCHER_SHA256           # run_ts3r3.sh, as E0
QUOTA = {"S7167": 4, "F7167": 3, "F7310": 5}
MIN_PANEL = {"S7167": 3, "F7167": 2, "F7310": 4}                   # one short per stratum is accepted and reported
HIDDEN = set(E.SEEDS) | set(range(E.RESERVED[0], E.RESERVED[1] + 1)) | {7167, 7310}
LEAK_WORDS = ("qpos", "articulation", "044_microwave", "privileged", "oracle", "contact", "fidelity", "faithful", "simulator truth", "is_success", "no_contact",
              "partial_opening", "seed", "door", "hinge", "handle", "knob", "variant", "joint_0", "threshold", "pull", "diagnos", "stall")
PREP_EPISODES = len(E.SEEDS)
PREP_STORAGE_GB = 0.25


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rank(seed):
    return hashlib.sha256(f"m10mw2|{seed}".encode()).hexdigest()


@contextlib.contextmanager
def task():
    """The audited S2 scoring code names privileged files through m10_ts_s1.TASK and reads its leak words from its own module.
    Inside this block (this process only; no file is edited) both are this task's; they are restored on exit."""
    old = TS.TASK, SC.LEAK_WORDS
    TS.TASK, SC.LEAK_WORDS = TASK, LEAK_WORDS
    try:
        yield
    finally:
        TS.TASK, SC.LEAK_WORDS = old


# ------------------------------------------------------------------ selection (CPU; E0's committed result only)
def stratum(e):
    """S7167 | F7167 | F7310, or None for an episode outside the three strata (not official, or a 7310 success)."""
    ok = {"official_success": "S", "official_failure": "F"}.get(e["status"])
    s = f"{ok}{e['variant']}" if ok and e.get("variant") in ("7167", "7310") else None
    return s if s in QUOTA else None


def select(e0=None):
    """The 20 candidates in hash order with their stratum and rank inside it, and the provisional panel (the first <quota> of
    each stratum, before fidelity is known)."""
    e0 = e0 or json.loads(E0_RESULT.read_text())
    eps = sorted((e for e in e0["episodes"] if stratum(e) and e["steps"] > SC.T), key=lambda e: _rank(e["seed"]))
    rank, out = {k: 0 for k in QUOTA}, []
    for n, e in enumerate(eps, 1):
        s = stratum(e)
        rank[s] += 1
        out.append({"opaque": f"case_{n:02d}", "seed": e["seed"], "stratum": s, "rank": rank[s], "provisional": rank[s] <= QUOTA[s],
                    "e0": {"success": e["status"] == "official_success", "steps": e["steps"], "variant": e["variant"]}})
    return {"rule": "strata S7167/F7167/F7310 from E0's official outcome and object variant; order sha256('m10mw2|<seed>') ascending; quota 4/3/5; "
                    "panel = the first <quota> of each stratum that are faithful at step 100 in E1",
            "quota": QUOTA, "minimum": MIN_PANEL, "candidates": out, "available": {k: sum(c["stratum"] == k for c in out) for k in QUOTA}}


def items_from(sel, run=None):
    """Trusted items: each candidate with its E0 episode number, set (S/F by E0's official outcome) and the state expected at
    step 100 (E0's privileged header and row there; the fidelity rule compares every later run with it)."""
    run = Path(run or E0_RUN)
    ep = {e["seed"]: e["episode"] for e in TS.episodes(run)}
    out = []
    with task():
        for c in sel["candidates"]:
            hdr, rows = TS.priv(run, c["seed"], ep[c["seed"]])
            if hdr is None or SC.T not in rows:
                raise SystemExit(f"no privileged row at step {SC.T} for a candidate; nothing was built")
            out.append({**c, "set": "S" if c["e0"]["success"] else "F", "source_episode": ep[c["seed"]], "expect": {"hdr": hdr, "row": rows[SC.T]}})
    return out


def build():
    """CPU, once: the trusted items, the prefix files (E0's recorded actions 1..100) and the E1 plans. Nothing is launched."""
    if ITEMS.exists():
        raise SystemExit(f"{ITEMS} exists; the panel candidates are built once")
    sel = select()
    its = items_from(sel)
    PANEL.mkdir(parents=True, exist_ok=True)
    old = P.RUNS, TS.S1
    P.RUNS, TS.S1 = RUNS, E.LABEL                                  # prefix_files reads <RUNS>/<S1>/record/...: here E0's launch
    try:
        P.prefix_files(its, PREFIX)
    finally:
        P.RUNS, TS.S1 = old
    ITEMS.write_text(json.dumps({"selection": {k: v for k, v in sel.items() if k != "candidates"}, "items": its}, indent=1) + "\n")
    PLANS.write_text(json.dumps(SC.plans(its, "F", PREFIX, E.ABSTAIN, stage="S2_prep"), indent=1) + "\n")
    DOCS.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps({**sel, "trusted_side": "never show this to an agent", "items_sha256": sha(ITEMS),
                                     "prefix_sha256": {f.name: sha(f) for f in sorted(PREFIX.glob("*.jsonl"))}, "plans_sha256": sha(PLANS)}, indent=1) + "\n")
    return json.loads(SELECTION.read_text())


def load():
    return json.loads(ITEMS.read_text())


# ------------------------------------------------------------------ launches (GPU; only under a written authorization)
def worst_s(n):
    return n * E.EPISODE_STEPS * P.S_PER_STEP + P.START_S


def caps_prep():
    return {"launches": 1, "episodes": PREP_EPISODES, "gpu_h_cap": round(worst_s(PREP_EPISODES) / 3600, 3), "api_usd": 0, "model_requests": 0,
            "extra_storage_gb": PREP_STORAGE_GB, "program": "do-nothing fixture (docs/scale001/m4r1/fixtures/abstain.py)", "retries": 0, "simulation_only": True}


def configure(program, ledger, cap_s):
    """E0's validated driver configuration for this task, with this launch's program, ledger and cap. Every attribute is set."""
    V = E.configure()
    V.V3 = str(program)
    V.LEDGER = V.DRV.LEDGER = str(ledger)
    V.CAP_S = V.DRV.CAP_S = cap_s
    return V


def effective_ok(V, program, ledger, cap_s):
    return E.effective(V) == {**E.expected(), "program": str(program), "ledger": str(ledger), "driver_ledger": str(ledger), "cap_s": cap_s, "driver_cap_s": cap_s}


def launch(label, plan, ledger, cap_s, kind, claim):
    """One launch through the S3 launch adapter (as E0): (wall_s, rc, cleanup). A refusal before any process gives rc None and
    the reason under cleanup["refused"]. The signature is m10_ts2_panel.launch's plus the claim this process holds."""
    import m10_ts3_launch as LA
    program = next((p["capability"] for p in plan if "capability" in p), str(E.ABSTAIN))
    V = configure(program, ledger, cap_s)
    if not effective_ok(V, program, ledger, cap_s):
        return 0.0, None, {"refused": "the driver's effective configuration is not this launch's"}
    used = sum(x["wall_s"] for x in TS.jl(ledger))
    r = LA.run_process(V, label, plan, min(V.CLIENT_TIMEOUT_S, cap_s - used - LA.TEARDOWN_RESERVE_S), kind, claim=claim)
    if "refused" in r:
        return 0.0, None, {"refused": r["refused"]}
    return r["wall_s"], r["rc"], r["cleanup"]


def manifest_prep():
    mods = ["m10_mw2_panel.py", "m10_mw_e0.py", "m10_ts2_panel.py", "m10_ts2_score.py", "m10_ts3_launch.py", "m10_ts3_client.py", "m10_ts2_client.py", "m10_ts_client.py", "m10_ts_s1.py",
            "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "m10_ho_calling.py",
            "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_runtime.py"]
    files = [LAUNCHER, E.INSTR, E.ABSTAIN, E0_RESULT, SELECTION, DOCS / "E1_E2_PROTOCOL.md"]
    data = {"items.json": ITEMS, "plans_prep.json": PLANS, **{f"prefix/{p.name}": p for p in sorted(PREFIX.glob("*.jsonl"))}}
    return json.loads(json.dumps({"stage": f"{STAGE}_prep", "label": PREP_LABEL, "task": TASK, "caps": caps_prep(), "quota": QUOTA, "minimum": MIN_PANEL,
                                  "modules_sha256": {m: sha(ROOT / m) for m in mods},
                                  "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files},
                                  "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()}}))


def prep_traces():
    t = {"claim": PREP_CLAIM, "run record": PREP_RECORD, "launch folder": RUNS / PREP_LABEL, "baseline": BASE}
    return [k for k, p in t.items() if p.exists()]


def prep_refusal():
    a = json.loads(PREP_AUTH.read_text()) if PREP_AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no E1 authorization from the user"
    if a.get("manifest") != manifest_prep():
        return "the authorization is for different files or limits"
    if prep_traces():
        return "E1 has already run; it runs once"
    if sha(LAUNCHER) != LAUNCHER_SHA256:
        return "the frozen launcher differs from its hash"
    return None


def prep():
    """ONE launch, $0: the do-nothing fixture on all 20 candidates. Guards: authorization bound to the manifest, run once (atomic
    claim), the library check, simulator, disk, GPU cap. No retry."""
    import m10_ts3_launch as LA
    import scale001_m4_simguard as SG
    why = prep_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    lib = E.libraries()
    if not (lib["generator_match"] and lib["simulator_match"]) or SG.busy():
        sys.exit(f"pre-launch check failed: {lib if SG.busy() is None else SG.busy()}; nothing was run")
    DATA.mkdir(parents=True, exist_ok=True)
    if not LA.claim(PREP_CLAIM):
        sys.exit("E1 has already been claimed; it runs once; nothing was run")
    rec = {"label": PREP_LABEL, "phase": "intent", "t_intent_wall": time.time()}
    PREP_RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    wall, rc, cl = launch(PREP_LABEL, json.loads(PLANS.read_text()), PREP_LEDGER, caps_prep()["gpu_h_cap"] * 3600, f"{STAGE}_prep", PREP_CLAIM)
    rec.update(phase="ended", wall_s=wall, rc=rc, cleanup=cl, t_end_wall=time.time())
    PREP_RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ------------------------------------------------------------------ after E1 (CPU, policy environment)
def choose(items, base):
    """The frozen panel rule on E1's records: per stratum the first <quota> candidates in rank order that are faithful at step
    100. Returns (panel names in case order, per-stratum report)."""
    rep, names = {}, []
    for s, q in QUOTA.items():
        cand = sorted((i for i in items if i["stratum"] == s), key=lambda i: i["rank"])
        ok = [i["opaque"] for i in cand if (base.get(i["opaque"]) or {}).get("fidelity", {}).get("ok")]
        rep[s] = {"quota": q, "candidates": len(cand), "faithful": len(ok), "taken": ok[:q], "short_by": max(0, q - len(ok)),
                  "not_faithful": [i["opaque"] for i in cand if i["opaque"] in base and i["opaque"] not in ok], "no_record": [i["opaque"] for i in cand if i["opaque"] not in base]}
        names += ok[:q]
    return sorted(names), rep


def go_no_go(rep):
    """Prospective, frozen in turn 101. GO when every stratum reaches its minimum (one short of the quota at most)."""
    checks = {s: len(r["taken"]) >= MIN_PANEL[s] for s, r in rep.items()}
    return {"go": all(checks.values()), "checks": checks, "panel_size": sum(len(r["taken"]) for r in rep.values()), "adjustment": {s: r["short_by"] for s, r in rep.items() if r["short_by"]},
            "rule": {"quota": QUOTA, "minimum": MIN_PANEL}}


def scoring_items():
    """The scoring panel after finish() on GO, each item with its consistency class (E0 outcome vs matched baseline; trusted)."""
    b = json.loads(BASE.read_text())
    return [{**i, "consistency": b["records"][i["opaque"]]["consistency"]} for i in load()["items"] if i["opaque"] in b["panel"]]


def listing(dest):
    """files.json: every file of an agent folder at the start of the session, by path and size. The sandbox has no directory
    listing, so this is how either arm sees what exists. Paths and sizes only; nothing is described."""
    dest = Path(dest)
    rows = [{"path": str(p.relative_to(dest)), "bytes": p.stat().st_size} for p in sorted(dest.rglob("*")) if p.is_file() and p.relative_to(dest) != Path("files.json")]
    (dest / "files.json").write_text(json.dumps({"note": "Every file under /evidence at the start of the session (path, size in bytes). Files written later, such as "
                                                         "/evidence/continuation/..., are not listed here.", "files": rows}, indent=1) + "\n")
    return len(rows)


def build_agents(scoring, prep_dir, shelf=None, dest=None):
    """Both arms' /evidence from the same inputs. Arm A: m10_ts2_panel.build_agent unchanged (case folders with the step-100
    runtime inputs of the matched baseline run, index.json, panel.json, library/, continuation/) plus files.json. Arm B: a byte
    copy of arm A plus the shelf under external/, and its own files.json. Each is written once."""
    dest, shelf = dest or AGENT, Path(shelf or SHELF)
    if not (shelf / "index.json").exists():
        raise SystemExit("the external shelf is not built (m10_mw2_shelf.py build); nothing was written")
    old = P.load
    P.load = lambda: {"items": scoring}
    try:
        with task():
            out = P.build_agent(prep_dir, dest["A"])
    finally:
        P.load = old
    if Path(dest["B"]).exists():
        raise SystemExit(f"{dest['B']} exists; the agent folder is built once")
    shutil.copytree(dest["A"], dest["B"])
    shutil.copytree(shelf, Path(dest["B"]) / SHELF_DIR, symlinks=False)
    return {**out, "files": {a: listing(dest[a]) for a in ("A", "B")}}


def arms_differ_only_by_shelf(dest=None, shelf=None):
    """Findings (empty when sound): arm B minus external/ and files.json equals arm A minus files.json byte for byte; arm B's
    external/ equals the built shelf byte for byte; no link anywhere; each files.json lists exactly its folder's files."""
    dest, shelf, bad = dest or AGENT, Path(shelf or SHELF), []
    tree = lambda d, skip=(): {str(p.relative_to(d)): sha(p) for p in sorted(Path(d).rglob("*")) if p.is_file() and str(p.relative_to(d)) not in skip}  # noqa: E731
    a, b = tree(dest["A"], ("files.json",)), tree(dest["B"], ("files.json",))
    ext = {k[len(SHELF_DIR) + 1:]: v for k, v in b.items() if k.startswith(SHELF_DIR + "/")}
    rest = {k: v for k, v in b.items() if not k.startswith(SHELF_DIR + "/")}
    bad += [] if rest == a else [f"arm B differs from arm A outside {SHELF_DIR}/: {sorted(set(a.items()) ^ set(rest.items()))[:4]}"]
    bad += [] if ext == tree(shelf) else [f"arm B's {SHELF_DIR}/ differs from the built shelf"]
    bad += [f"arm A holds {SHELF_DIR}/"] if any(k.startswith(SHELF_DIR + "/") for k in a) else []
    for x in ("A", "B"):
        bad += [f"arm {x}: link {p.relative_to(dest[x])}" for p in Path(dest[x]).rglob("*") if p.is_symlink()]
        listed = {r["path"] for r in json.loads((Path(dest[x]) / "files.json").read_text())["files"] if (Path(dest[x]) / r["path"]).is_file()}
        bad += [] if listed == set(tree(dest[x], ("files.json",))) else [f"arm {x}: files.json does not list exactly the folder's files"]
    return bad


def npz_audit(scoring, prep_dir, agent=None):
    """m10_ts2_npz_audit.audit_case, unchanged, on every case folder with offline inputs: each array of history.npz and
    trigger_obs.npz against its declared source in the matched baseline run, and the hidden-number scan with this task's numbers."""
    import m10_ts2_npz_audit as AUD
    agent, prep_dir = Path(agent or AGENT["A"]), Path(prep_dir)
    idx = {c["case"]: c for c in json.loads((agent / "index.json").read_text())["cases"]}
    ep = {e["plan"]["situation"]: e["episode"] for e in SC._jsonl(prep_dir / "record/episodes.jsonl")}
    instr = json.loads(E.INSTR.read_text())["pairs"]
    old = P.HIDDEN
    P.HIDDEN = HIDDEN
    try:
        with task():
            rows = [AUD.audit_case(i["opaque"], {**i, "ep": ep[i["opaque"]]}, agent, prep_dir, instr, prefix=PREFIX) for i in scoring if idx[i["opaque"]]["offline_check_inputs"]]
    finally:
        P.HIDDEN = old
    same = len({json.dumps(r.pop("base_pose")) for r in rows}) <= 1
    return {"cases_audited": [r["case"] for r in rows], "rows": rows, "base_pose_identical_across_cases": same, "findings": sum(len(r["findings"]) for r in rows) + (not same)}


def finish(prep_dir=None):
    """CPU after E1: matched baselines of all candidates (trusted), the frozen panel rule and go/no-go, and only on GO the two
    agent folders with their checks (leak check on arm A; arm B = arm A + shelf). A failed check removes both folders."""
    prep_dir = Path(prep_dir or RUNS / PREP_LABEL)
    its = load()["items"]
    with task():
        rec = SC.outcomes(prep_dir, its)
    by = {i["opaque"]: i for i in its}
    base = {k: {**r, "consistency": SC.consistency(by[k]["e0"]["success"], r["success"])} for k, r in rec.items()}
    names, rep = choose(its, base)
    g = go_no_go(rep)
    BASE.write_text(json.dumps({"label": prep_dir.name, "panel": names, "strata": rep, "records": base}, indent=1, default=str) + "\n")
    GO.write_text(json.dumps(g, indent=1) + "\n")
    out = {"go_no_go": g, "strata": rep, "baseline": {k: {"stratum": by[k]["stratum"], "e0_success": by[k]["e0"]["success"], "baseline_success": v["success"],
                                                           "success_step": v["success_step"], "faithful_at_T": v["fidelity"]["ok"], "consistency": v["consistency"],
                                                           "trigger_inputs": v["trigger_inputs"]} for k, v in base.items()}}
    if g["go"]:
        out["agent"] = build_agents(scoring_items(), prep_dir)
        with task():
            out["leaks_arm_A"] = SC.leak_refusals(AGENT["A"], HIDDEN, npz_keys=P.npz_keys)
        out["arm_difference"] = arms_differ_only_by_shelf()
        out["npz_audit"] = npz_audit(scoring_items(), prep_dir)
        if out["leaks_arm_A"] or out["arm_difference"] or out["npz_audit"]["findings"]:
            for d in AGENT.values():
                shutil.rmtree(d, ignore_errors=True)
            out["agent_folders"] = "removed: a check failed"
    FINISH.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"select": select, "build": build, "manifest": manifest_prep, "prep": prep, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__)
