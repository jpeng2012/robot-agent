#!/usr/bin/env python3
"""SCALE001-M10 block handover, resumed acquisition m10ho_resume1: the evaluation PANEL, the agent's EVIDENCE folder and the
set-B BASELINE launch (TRUSTED SIDE). IMPLEMENTED 2026-12-12 (turn 72), CPU only; nothing here has run in a simulator.
Design: docs/scale001/m10/handover/RESUME_DESIGN.md; implementation notes: docs/scale001/m10/handover/RESUME_IMPLEMENTATION.md.

  policy-venv/bin/python -B m10_ho_resume_panel.py build       CPU: panel items, prefix files, baseline-launch plans, agent folder
  policy-venv/bin/python -B m10_ho_resume_panel.py check       CPU: leak and preservation checks of the agent folder
  policy-venv/bin/python -B m10_ho_resume_panel.py manifest    what a baseline authorization must repeat
  policy-venv/bin/python -B m10_ho_resume_panel.py baseline    ONE launch (arm A on 01, 07, 11); refused without the user's record
  policy-venv/bin/python -B m10_ho_resume_panel.py finish      CPU: the merged baseline and the set-B prefix traces

The functions without a simulator or numpy (panel_items, prefix_trace, pair_match, line, feedback, export, leak_refusals,
results) are imported by the session (m10_ho_resume) and the tool host (m10_ho_resume_toolhost) as well.

PANEL (frozen here, before any execution):
  set A  the 10 frozen continuation situations, unchanged (items, prefix files, Stage 1C arm A baseline, fidelity rule).
  set B  every agent-visible local situation not in set A (rule fixed before any outcome): case_01, 07, 08, 11, 15. Items
         from Stage 1R (m10ho_r/trusted/items.json) unchanged; prefix files written by m10_ho_cont.prefix_files. Baseline
         (pi0.5 alone, arm A): 08 and 15 from turn 70 (ho_v3c_sA); 01, 07, 11 from one new launch (BASELINE_LABEL).
PAIR RULE (PAIR_RULE, frozen): a pair counts only if it is comparable. Set A: the candidate run passes the frozen prefix-fidelity
rule at T (m10_ho_fidelity, as Stage 1C and turn 70; the baseline passed it). Set B: both runs have a privileged record at every
step 0..T and the block pose and the measured robot joint positions are identical at every one of them (turn 70's check).
A pair that is not comparable is reported with its outcomes and never counted as kept, gained, lost or not gained; the
denominator of comparable pairs is reported per set. Sets A and B are never added together."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "docs/scale001/m10/handover"
EXT = ROOT.parent / "external/scale001/out"
DATA = EXT / "m10ho"
RES = DATA / "resume"
AGENT, PANEL = RES / "agent", RES / "panel"
S2_AGENT, LOCAL = DATA / "stage2/agent", DATA / "stage2/stage1/items_agent.json"                  # = m10_ho.S2 / "agent", m10_ho.LOCAL
S2_FILES = DATA / "stage2/stage1/agent_files.json"
FROZEN_ITEMS, FROZEN_PREFIX = DATA / "stage2/trusted/items_cont.json", EXT / "m10ho_r/stage1c_prep/prefix"     # = m10_ho.CONT_ITEMS, CONT_PREFIX
BASELINE_A = DOCS / "stage1c/records_A.json"                                                     # = m10_ho.CONT_BASELINE
SUPP_SRC = EXT / "m10ho_r/trusted/items.json"                                                    # = m10_ho_v3cont.SUPP_SRC
ACQ2 = DOCS / "stage2_acquire2"
V3, V3_SHA = ACQ2 / "programs/v3.py", "6e576ed3bbc46e89c4fae6548dc390e08af99e5b669d99bdf188352886c28c9b"      # = m10_ho_v3cont.PROGRAM, PROGRAM_SHA
T70 = {"run_F": EXT / "m4r1/ho_v3c_F", "run_sA": EXT / "m4r1/ho_v3c_sA", "run_sF": EXT / "m4r1/ho_v3c_sF", "rec_F": DOCS / "v3cont/records_frozen_F.json",
       "rec_sA": DOCS / "v3cont/records_supp_A.json", "rec_sF": DOCS / "v3cont/records_supp_F.json", "prefix": DATA / "v3cont_prep/prefix"}
T70_BASELINE_B = ("case_08", "case_15")                                                           # the two situations turn 70 ran arm A on
BASELINE_LABEL, BASELINE_LEDGER = "ho_res_bA", DATA / "gpu_ledger_resume_baseline.jsonl"
BASELINE_AUTH = DOCS / "m10ho_resume_baseline_authorization.json"
TASK, BUDGET, EPISODE_STEPS = "handover_block", 600, 1200                                        # = m10_ho_cont.TASK, BUDGET, EPISODE_STEPS
S_PER_STEP, START_S, LOCAL_WORST_H = 0.25, 300, 0.5                                              # = m10_ho_toolhost.CONT_S_PER_STEP, CONT_START_S, LOCAL_WORST_H
PEAK_GB, CEILING_GB, MARGIN_GB = 0.5, 45.0, 20.0                                                 # = scale001_m4r1_toolhost.PEAK_GB, PROJECT_CEILING_GB, DISK_MARGIN_GB
TEST_SCENES = range(13000, 13040)                                                                # = m10_ho_data.TEST_SCENES (Stage 3; never in a panel)
PAIR_RULE = ("set A: comparable if the candidate run passes the frozen prefix-fidelity rule at T (m10_ho_fidelity, as Stage 1C); set B: comparable if both runs "
             "have a privileged record at every step 0..T and the block pose and the measured robot joint positions are identical at every one of them (turn 70)")
CLAIM = "one stochastic run per arm and situation: a paired difference is an observation, not a causal improvement"
NOTE = "One run per arm: the policy is not exactly repeatable, so one gained or lost situation can be its own variation."
NOT_COMPARABLE = "not comparable (the two runs differed before the trigger)"

# ------------------------------------------------------------------ what the agent may receive (fixed lists)
FRAME = re.compile(r"^s(\d{4})(_[a-z]+)?_(head|left|right)_camera\.jpg$")
STEP_KEYS = ("step", "source", "action", "state")                                                  # robot commands and measurements; who acted
CALL_KEYS = ("kind", "step", "end", "call_kind", "accepted_steps", "executed_steps", "policy_queue_kept", "release_step", "release_index", "arm", "to", "source", "counts", "state")
INVOCATION_KEYS = ("invocation", "start_step", "end_step", "end", "kind", "steps", "detail")
DECISION_KEYS = ("step", "status", "evidence", "n_actions")
PRIVILEGED_KEYS = {"objects", "box", "target_box", "contacts", "touching", "tilt", "tilt_deg", "lying", "upright", "z_m", "prefix_fidelity", "immediate", "final", "is_success", "reward",
                   "terminated", "truncated", "seed", "env_seed", "oracle", "oracle_status", "privileged", "trigger_candidates", "success_signal_seen", "handback_states", "executed"}
HARNESS_WORDS = ("fallen", "lying", "tipped", "upright", "oracle", "privileged", "on_target", "heldout", "held_out", "disrupted", "intact", "simulator record", "tilt",   # = m10_ho_data.FORBIDDEN
                 "retract", "clearance", "release the block", "move away", "collision", "contact", "diagnos")
AGENT_OWN = ("resume/notes.json", "resume/programs/", "resume/local_scores/")     # the agent's own notes and programs, and texts it already received: no word list


def _jsonl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p)] if p.exists() else []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ the panel
def panel_items():
    """Set A then set B, every item unchanged from its source; sets by the frozen rule."""
    a = json.loads(FROZEN_ITEMS.read_text())["items"]
    local = sorted(i["opaque"] for i in json.loads(LOCAL.read_text())["items"])
    b_ids = sorted(set(local) - {i["opaque"] for i in a})
    src = {i["opaque"]: i for i in json.loads(SUPP_SRC.read_text())["items"]}
    b = [src[k] for k in b_ids]
    return {"items": a + b, "sets": {"A": [i["opaque"] for i in a], "B": b_ids}, "rule": "A: the frozen continuation set; B: every agent-visible local situation not in A",
            "pair_rule": PAIR_RULE, "sources": {"A": str(FROZEN_ITEMS.relative_to(EXT)), "B": str(SUPP_SRC.relative_to(EXT))}}


def worst_h(items, launches=1):
    """= (m10_ho_cont.steps_bound(items, 1) * S_PER_STEP + START_S) / 3600 per launch: the tool host's worst case."""
    return launches * (sum(min(len(i["prefix"]) + BUDGET, EPISODE_STEPS) for i in items) * S_PER_STEP + START_S) / 3600


def baseline_items(panel=None):
    """Set-B situations without a recorded pi0.5-alone run from their replay: the new launch."""
    p = panel or panel_items()
    return [i for i in p["items"] if i["opaque"] in p["sets"]["B"] and i["opaque"] not in T70_BASELINE_B]


# ------------------------------------------------------------------ pairing (trusted)
def _step_hash(r):
    if r is None:
        return None
    return hashlib.sha256(json.dumps([r["objects"]["box"], r["robot_qpos_measured"]["left"]], separators=(",", ":")).encode()).hexdigest()[:20]


def prefix_trace(run_dir, situation):
    """Per step 0..T of one situation's episode in a launch: a hash of the block pose and the measured robot joint positions
    (privileged record; None where a step has no record)."""
    run_dir = Path(run_dir)
    e = next(e for e in _jsonl(run_dir / "record/episodes.jsonl") if e["plan"]["situation"] == situation)
    T = int(e["plan"]["replay"]["until"])
    rows = {r["step"]: r for r in _jsonl(run_dir / "privileged" / f"priv_{TASK}_seed{e['seed']}_ep{e['episode']:02d}.jsonl")[1:] if "step" in r}
    return [_step_hash(rows.get(k)) for k in range(T + 1)]


def pair_match(a, b):
    """The set-B pair rule on two prefix traces."""
    differ = [k for k, (x, y) in enumerate(zip(a or [], b or [])) if x is None or y is None or x != y]
    ok = bool(a) and len(a) == len(b or []) and not differ
    return {"comparable": ok, "steps_compared": min(len(a or []), len(b or [])), "differ_at_steps": differ[:20], "lengths": [len(a or []), len(b or [])]}


def comparable(sets, rec, traces_base, traces_cand):
    """Per situation: is the pair comparable (PAIR_RULE)? rec: trusted candidate records; traces: set-B prefix traces."""
    out = {}
    for k in sets["A"]:
        if k in rec:
            out[k] = {"set": "A", "comparable": bool((rec[k].get("prefix_fidelity") or {}).get("ok")), "rule": "prefix fidelity at T"}
    for k in sets["B"]:
        if k in rec:
            out[k] = {"set": "B", **pair_match(traces_base.get(k), traces_cand.get(k)), "rule": "identical through T"}
    return out


# ------------------------------------------------------------------ what the agent gets after a continuation score
def line(r, comparable_=True):
    """m10_ho_toolhost.line (the Stage 2 per-situation text, same words), with the pair replaced when it is not comparable."""
    import m10_ho_calling as CR
    c = r["calls"]
    return (f"{r['outcome']}; policy alone: {r['baseline']}; pair: {r['paired'] if comparable_ else NOT_COMPARABLE}; calls: {c.get('observation', 0)} declined, {CR.moved_text(c)}, "
            f"{c.get('failed', 0)} failed before moving; your steps {r['steps_under_program']}; policy steps after your last actions {r['policy_steps_after_handback']}; "
            f"grippers open (left, right) at hand-back {r['grippers_open_at_handback']}, at the end {r['grippers_open_at_end']}")


def set_totals(rows, ids, comp):
    """Totals of one set over its comparable pairs; outcomes over all its situations."""
    ok = [k for k in ids if k in rows and comp.get(k, {}).get("comparable")]
    t = {"situations": sum(k in rows for k in ids), "comparable_pairs": len(ok), **{p: sum(rows[k]["paired"] == p for k in ok) for p in ("kept", "gained", "lost", "not_gained")}}
    t.update({o: sum(rows[k]["outcome"] == o for k in ids if k in rows) for o in ("completed_by_program", "completed_after_handback", "completed_by_policy")})
    return t


def _totals_text(t):
    return (f"{t['comparable_pairs']} of {t['situations']} pairs comparable: kept {t['kept']}, gained {t['gained']}, lost {t['lost']}, not gained {t['not_gained']}; "
            f"completed by your program {t['completed_by_program']}, after hand-back {t['completed_after_handback']}, by the policy {t['completed_by_policy']}")


def feedback(rows, sets, comp, label):
    """The agent's continuation result, in the shape the session's score path passes on (criteria: totals per set as text;
    outcomes: one line per situation, labelled by set). rows: m10_ho_cont.agent_record per situation."""
    tot = {s: set_totals(rows, sets[s], comp) for s in ("A", "B")}
    items = {k: f"{s}: {line(rows[k], comp.get(k, {}).get('comparable', False))}" for s in ("A", "B") for k in sets[s] if k in rows}
    return {"criteria": {"set_A": _totals_text(tot["A"]), "set_B": _totals_text(tot["B"])},
            "outcomes": {"items": items, "evidence": f"/evidence/continuation/{label}/", "note": NOTE}}, tot


def export(run_dir, sets, dest, rows=None, lines=None):
    """Robot-observable files of one continuation launch, from each situation's trigger step T on, by fixed lists: camera
    frames (frames/, frames_native/), the robot's steps after T (STEP_KEYS), the call log (CALL_KEYS; the program's own
    invocation records, INVOCATION_KEYS), and the agent record and line already returned. Nothing before T, nothing
    privileged. Returns the characters written (about the bytes)."""
    run_dir, dest = Path(run_dir), Path(dest)
    eps = {e["plan"]["situation"]: e for e in _jsonl(run_dir / "record/episodes.jsonl")}
    calling = _jsonl(run_dir / "record/calling.jsonl")
    n = 0
    for k in [x for s in ("A", "B") for x in sets[s] if x in eps]:
        e, out = eps[k], dest / k
        T, ed = int(e["plan"]["replay"]["until"]), run_dir / "record" / f"ep{e['episode']:02d}_seed{e['seed']}"
        for sub in ("frames", "frames_native"):
            (out / sub).mkdir(parents=True, exist_ok=True)
            for p in sorted((ed / sub).glob("*.jpg")):
                m = FRAME.match(p.name)
                if m and int(m.group(1)) >= T:
                    shutil.copyfile(p, out / sub / p.name)
                    n += p.stat().st_size
        with open(out / "steps.jsonl", "w") as f:
            for r in _jsonl(ed / "steps.jsonl"):
                if r.get("step", 0) > T:
                    n += f.write(json.dumps({x: r[x] for x in STEP_KEYS if x in r}) + "\n")
        with open(out / "calls.jsonl", "w") as f:
            for r in calling:
                if r.get("episode") == e["episode"] and r.get("step", 0) >= T:
                    n += f.write(json.dumps({"log": "runtime", **{x: r[x] for x in CALL_KEYS if x in r}}) + "\n")
            for c in e["capability"]["invocations"]:
                n += f.write(json.dumps({"log": "your_program", **{x: c[x] for x in INVOCATION_KEYS if x in c},
                                         "decisions": [{x: d[x] for x in DECISION_KEYS if x in d} for d in c.get("decisions") or []]}) + "\n")
        info = {"situation": k, "set": "A" if k in sets["A"] else "B", "trigger_step": T, "steps_after_trigger": BUDGET,
                **({"result": rows[k]} if rows and k in rows else {}), **({"line": lines[k]} if lines and k in lines else {})}
        n += (out / "outcome.json").write_text(json.dumps(info, indent=1) + "\n")
    n += write_index(dest)
    return n


def write_index(folder):
    """The analysis sandbox has no directory listing: an index.json lists every file below folder (relative paths)."""
    folder = Path(folder)
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p != folder / "index.json")
    return (folder / "index.json").write_text(json.dumps({"files": files}, indent=0) + "\n")


def leak_refusals(folder, hidden=(), root=None):
    """Agent-side files: only allowed types; no privileged key in any JSON; no hidden number (scene seeds, Stage 3 scenes) as a
    JSON value or as text; no harness-written text with a word that names a state or suggests a remedy (the agent's own notes,
    programs and score texts, and its programs' evidence strings in calls.jsonl, are exempt from the word list, not from the
    rest). Paths are relative to root (default: folder). Returns refusals."""
    folder, bad = Path(folder), []
    root = Path(root or folder)
    hidden = set(hidden) | set(TEST_SCENES)
    as_text = re.compile(r"(?<![\d.])(" + "|".join(str(int(v)) for v in sorted(hidden)) + r")(?!\d)")

    def walk(x, rel):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in PRIVILEGED_KEYS:
                    bad.append(f"{rel}: key {k!r}")
                walk(v, rel)
        elif isinstance(x, list):
            for v in x:
                walk(v, rel)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and x in hidden:
            bad.append(f"{rel}: value {x}")
    for p in sorted(folder.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            bad.append(f"{rel}: link")
        if not p.is_file():
            continue
        if p.suffix not in (".jpg", ".json", ".jsonl", ".txt", ".py"):
            bad.append(f"{rel}: file type")
            continue
        if p.suffix == ".jpg":
            continue
        text = p.read_text()
        if p.suffix in (".json", ".jsonl"):
            for ln in (text.splitlines() if p.suffix == ".jsonl" else [text]):
                if ln.strip():
                    walk(json.loads(ln), rel)
        if p.suffix != ".py" and as_text.search(text):
            bad.append(f"{rel}: a scene number as text")
        if p.suffix in (".json", ".txt") and not rel.startswith(AGENT_OWN):
            bad += [f"{rel}: word {w!r}" for w in HARNESS_WORDS if w in text.lower()]
    return bad


# ------------------------------------------------------------------ the agent folder (CPU, policy-venv: needs m10_ho_cont)
def acq2_record():
    """From session m10ho_acquire2's own transcript: each save's note and code, and the exact result text the session got."""
    rows = [json.loads(x) for x in open(ACQ2 / "session_transcript.jsonl")]
    calls = [(r["turn"], c) for r in rows if r.get("kind") == "assistant" for c in r.get("tool_calls") or [] if c["name"] == "save_program"]
    results = [r for r in rows if r.get("kind") == "tool" and r.get("name") == "save_program"]
    assert len(calls) == len(results)
    return [{"attempt": k, "turn": t, "note": c["input"].get("note", ""), "code_sha256": hashlib.sha256(c["input"]["code"].encode()).hexdigest(), "result": res["result"],
             "saved": not res["is_error"]} for k, ((t, c), res) in enumerate(zip(calls, results), 1)]


def build_agent(dest=AGENT, panel=None):
    """The agent's /evidence: the Stage 2 folder (cases, index.json, library) byte for byte, without the Stage 2 continuation.json
    (it names a tool this session does not have), plus resume/. Writes nothing outside dest."""
    import m10_ho_cont as C
    dest, p = Path(dest), panel or panel_items()
    if dest.exists():
        raise SystemExit(f"{dest} exists; the agent folder is built once")
    shutil.copytree(S2_AGENT, dest, ignore=lambda d, names: ["continuation.json"] if Path(d) == S2_AGENT else [])
    r = dest / "resume"
    (r / "programs").mkdir(parents=True)
    (r / "local_scores").mkdir()
    (dest / "continuation").mkdir()
    saves = acq2_record()
    vers = [s for s in saves if s["saved"]]
    for n, s in enumerate(vers, 1):
        src = ACQ2 / "programs" / f"v{n}.py"
        assert sha(src) == s["code_sha256"], f"v{n}: the archived program is not the saved one"
        shutil.copyfile(src, r / "programs" / f"v{n}.py")
        (r / "local_scores" / f"v{n}.txt").write_text(s["result"] + "\n")
    assert sha(r / "programs/v3.py") == V3_SHA
    notes, n = [], 0
    for s in saves:
        n += s["saved"]
        notes.append({"version": n if s["saved"] else None, "save_attempt": s["attempt"], "saved": s["saved"], "note": s["note"],
                      **({} if s["saved"] else {"what_happened": "not saved and not scored: the session's budget rule refused it (its code is not kept)"})})
    (r / "notes.json").write_text(json.dumps({"session": "the earlier session", "notes": notes}, indent=1) + "\n")
    prov = {"earlier_session": "m10ho_acquire2", "model": "claude-opus-5-5", "date": "2026-12-11", "versions": [
        {"version": n, "file": f"programs/v{n}.py", "sha256": sha(r / "programs" / f"v{n}.py"), "parent": n - 1 or None, "saved_at_turn": s["turn"]} for n, s in enumerate(vers, 1)],
        "your_version_1": {"is": "version 3 of the earlier session, unchanged", "sha256": V3_SHA}, "conversation": "not available"}
    (r / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    (r / "panel.json").write_text(json.dumps({"set_A": p["sets"]["A"], "set_B": p["sets"]["B"], "steps_after_trigger": BUDGET,
                                               "note": "Saving a version scores it with the policy on both sets. Set A: the episode replays as recorded up to the trigger. "
                                                       "Set B: the replay is not exactly the recorded episode; the policy alone was run from the same replay, and a pair "
                                                       "counts only if both runs reached the trigger in the same state."}, indent=1) + "\n")
    t70 = r / "continuation_turn70"
    sets70 = {"A": p["sets"]["A"], "B": list(T70_BASELINE_B)}
    base = {**json.loads(BASELINE_A.read_text()), **json.loads(T70["rec_sA"].read_text())}
    cand = {**json.loads(T70["rec_F"].read_text()), **json.loads(T70["rec_sF"].read_text())}
    rows = {k: C.agent_record(cand[k], base[k]) for k in cand}
    traces_b = {k: prefix_trace(T70["run_sA"], k) for k in sets70["B"]}
    traces_c = {k: prefix_trace(T70["run_sF"], k) for k in sets70["B"]}
    comp = comparable(sets70, cand, traces_b, traces_c)
    fb, tot = feedback(rows, sets70, comp, "turn70")
    fb["outcomes"]["evidence"] = "/evidence/resume/continuation_turn70/"
    lines = fb["outcomes"]["items"]
    (t70 / "A").mkdir(parents=True)
    (t70 / "B").mkdir()
    export(T70["run_F"], {"A": sets70["A"], "B": []}, t70 / "A", rows, lines)
    export(T70["run_sF"], {"A": [], "B": sets70["B"]}, t70 / "B", rows, lines)
    (t70 / "result.json").write_text(json.dumps({"program": "your version 1 (the earlier session's version 3)", "when": "before this session, once", **fb}, indent=1) + "\n")
    write_index(r)
    return {"cases": sorted(x.name for x in dest.iterdir() if x.name.startswith("case_")), "notes": len(notes), "versions": len(vers), "turn70_totals": tot, "turn70_comparable": comp}


def build(panel_dir=PANEL, agent_dir=AGENT):
    """CPU: panel items, prefix files, set-B baseline plans and the agent folder. Prefix files of set A are the frozen ones
    (copied, byte-identical); set B's are written by m10_ho_cont.prefix_files from the unchanged Stage 1R items."""
    import m10_ho_cont as C
    panel_dir = Path(panel_dir)
    p = panel_items()
    if panel_dir.exists():
        raise SystemExit(f"{panel_dir} exists; the panel is built once")
    (panel_dir / "prefix").mkdir(parents=True)
    (panel_dir / "trusted").mkdir()
    for k in p["sets"]["A"]:
        shutil.copyfile(FROZEN_PREFIX / f"{k}.jsonl", panel_dir / "prefix" / f"{k}.jsonl")
    C.prefix_files([i for i in p["items"] if i["opaque"] in p["sets"]["B"]], panel_dir / "prefix")
    (panel_dir / "items.json").write_text(json.dumps(p, indent=1) + "\n")
    (panel_dir / "plans_baseline.json").write_text(json.dumps(C.plans(baseline_items(p), "A", panel_dir / "prefix"), indent=1) + "\n")
    return {"panel": {s: v for s, v in p["sets"].items()}, "baseline_launch": [i["opaque"] for i in baseline_items(p)], "agent": build_agent(agent_dir, p)}


def check(panel_dir=PANEL, agent_dir=AGENT):
    """Preservation and isolation of the built folders (CPU)."""
    p = json.loads((Path(panel_dir) / "items.json").read_text())
    want = json.loads(S2_FILES.read_text())
    bad = []
    for rel, h in want.items():
        if rel.startswith("continuation.json"):
            continue
        f = Path(agent_dir) / rel
        if not f.exists() or sha(f) != h:
            bad.append(f"{rel}: not the Stage 2 file")
    extra = sorted(str(f.relative_to(agent_dir)) for f in Path(agent_dir).rglob("*") if f.is_file() and not str(f.relative_to(agent_dir)).startswith(("resume/", "continuation/"))
                   and str(f.relative_to(agent_dir)) not in want)
    bad += [f"{x}: not a Stage 2 file" for x in extra]
    hidden = {int(i["seed"]) for i in p["items"]} | {int(i["archive"]["policy_seed"]) for i in p["items"] if (i.get("archive") or {}).get("policy_seed") is not None}
    bad += leak_refusals(Path(agent_dir) / "resume", hidden, agent_dir) + leak_refusals(Path(agent_dir) / "continuation", hidden, agent_dir)
    bad += [f"Stage 3 scene {i['seed']} in the panel" for i in p["items"] if int(i["seed"]) in TEST_SCENES]
    for k in p["sets"]["A"]:
        if sha(Path(panel_dir) / "prefix" / f"{k}.jsonl") != sha(FROZEN_PREFIX / f"{k}.jsonl"):
            bad.append(f"prefix {k}: not the frozen file")
    for k in T70_BASELINE_B:
        if sha(Path(panel_dir) / "prefix" / f"{k}.jsonl") != sha(T70["prefix"] / f"{k}.jsonl"):
            bad.append(f"prefix {k}: not the file turn 70 replayed")
    return bad


# ------------------------------------------------------------------ the set-B baseline launch (GPU; only under a written authorization)
def baseline_caps():
    return {"launches": 1, "gpu_h": round(worst_h(baseline_items()) + 0.005, 2), "api_usd": 0, "model_requests": 0, "extra_storage_gb": 0.05, "training": False, "downloads": 0}


def baseline_manifest():
    mods = ["m10_ho_resume_panel.py", "m10_ho_cont.py", "m10_ho_fidelity.py", "m10_ho_calling.py", "m10_ho_data.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py",
            "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_runtime.py",
            "scale001_priv_recorder_b2b.py", "docs/scale001/m10/handover/run_ho.sh", "docs/scale001/m10/handover/instructions_ho.json"]
    plans = PANEL / "plans_baseline.json"
    return {"stage": "ho_resume_baseline", "label": BASELINE_LABEL, "arm": "A", "situations": [i["opaque"] for i in baseline_items()], "caps": baseline_caps(),
            "budget_after_trigger": BUDGET, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "panel_items_sha256": sha(PANEL / "items.json") if (PANEL / "items.json").exists() else "missing",
            "plans_sha256": sha(plans) if plans.exists() else "missing", "prefix_sha256": {f.name: sha(f) for f in sorted((PANEL / "prefix").glob("*.jsonl"))},
            "policy": {"checkpoint": str(ROOT.parent / "external/scale001/checkpoints/pi05_robotwin_m0a2")}}


def baseline_refusal():
    a = json.loads(BASELINE_AUTH.read_text()) if BASELINE_AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no set-B baseline authorization from the user"
    if a.get("manifest") != baseline_manifest():
        return "the authorization is for different files or limits"
    if (PANEL / "trusted/baseline.json").exists():
        return "the merged baseline exists; the baseline launch runs once"
    return None


def guard(items, cap_h):
    """= m10_ho_v3cont.guard: GPU allowance, the acquisition tool host's disk guard, one simulator at a time."""
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    need = worst_h(items) * 3600
    if DRV.gpu_used_s() + need > cap_h * 3600:
        return f"GPU limit ({DRV.gpu_used_s():.0f} s used, {need:.0f} s needed)"
    free = shutil.disk_usage(DRV.OUT).free / 1e9
    if DRV.footprint_gb() + PEAK_GB > CEILING_GB or free - PEAK_GB < MARGIN_GB:
        return f"disk guard: footprint {DRV.footprint_gb():.2f} GB (+{PEAK_GB}) vs {CEILING_GB} GB, free {free:.1f} GB vs {MARGIN_GB} GB"
    return SG.busy() or None


def baseline():
    why = baseline_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    import m10_ho_cont as C
    import scale001_m4r1_driver as DRV
    cap_h = baseline_caps()["gpu_h"]
    DRV.LEDGER = str(BASELINE_LEDGER)
    why = guard(baseline_items(), cap_h)
    if why:
        sys.exit(f"{why}; nothing was run")
    wall, rc, cl = C.launch(BASELINE_LABEL, json.loads((PANEL / "plans_baseline.json").read_text()), BASELINE_LEDGER, cap_h * 3600, "ho_resume_baseline")
    out = {"label": BASELINE_LABEL, "wall_s": wall, "rc": rc, "cleanup": cl}
    (PANEL / "trusted/baseline_run.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def finish_baseline(out=None, panel_dir=PANEL):
    """CPU, after the baseline launch: the merged pi0.5-alone baseline of all 15 situations (set A: Stage 1C arm A unchanged;
    08, 15: turn 70; 01, 07, 11: the new launch) and the set-B prefix traces the pair rule compares against."""
    import m10_ho_cont as C
    import scale001_m4r1_driver as DRV
    out, panel_dir = Path(out or DRV.OUT), Path(panel_dir)
    p = json.loads((panel_dir / "items.json").read_text())
    new = C.outcomes(out / BASELINE_LABEL, baseline_items(p))
    import m10_ho_v3cont as V
    bad = [f"{k}: a program call in arm A" for k, v in new.items() if any(v["calls"].values())] + V.checks(out / BASELINE_LABEL, new, baseline_items(p), False)
    base = {**json.loads(BASELINE_A.read_text()), **{k: v for k, v in json.loads(T70["rec_sA"].read_text()).items() if k in T70_BASELINE_B},
            **{k: {x: y for x, y in v.items() if x != "executed"} for k, v in new.items()}}
    traces = {k: prefix_trace(T70["run_sA"] if k in T70_BASELINE_B else out / BASELINE_LABEL, k) for k in p["sets"]["B"] if k in base}
    (panel_dir / "trusted/baseline.json").write_text(json.dumps(base, indent=1) + "\n")
    (panel_dir / "trusted/baseline_prefix_B.json").write_text(json.dumps(traces) + "\n")
    return {"situations": sorted(base), "engineering_failures": bad, "complete": sorted(base) == sorted(p["sets"]["A"] + p["sets"]["B"])}


# ------------------------------------------------------------------ after the session (trusted, CPU)
def results(runs):
    """runs: [{"version", "label", "trusted": continuation_trusted.json}]: per version and set, the comparable-pair
    denominator, the paired outcomes over comparable pairs, the outcomes over all situations, and the pairs set aside."""
    out = []
    for r in runs:
        t = r["trusted"]
        rows = {k: {"paired": t["paired"][k], "outcome": v["outcome"]} for k, v in t["records"].items()}
        comp, sets = t["comparable"], t["sets"]
        out.append({"version": r["version"], "label": r["label"], **{f"set_{s}": {**set_totals(rows, sets[s], comp), "not_comparable": sorted(k for k in sets[s] if k in rows and not comp[k]["comparable"])}
                                                                    for s in ("A", "B")}, "claim_limit": CLAIM})
    return out


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"build": build, "check": check, "manifest": baseline_manifest, "baseline": baseline, "finish": finish_baseline}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__, file=sys.stderr if cmd == "baseline" else sys.stdout)
