#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse, stage E3: the discovery-first pilot. Two fresh acquisition sessions on open_microwave.
  arm B   pi0.5, the internal capability library, the acquisition tools and the external shelf; runs FIRST
  arm A   the same without the shelf; the matched control, run only if arm B investigated the shelf (decision rule below)
Both arms get ONE added instruction paragraph (KNOWLEDGE, below), identical in both. Nothing else differs from E2.
IMPLEMENTED 2026-12-14 (turn 110), CPU tests only; NOT AUTHORIZED: each paid session needs the user's written record.
Protocol (frozen): docs/scale001/m10/external_skills/e3/E3_PROTOCOL.md.

A thin adapter: no E2 file is edited and no session, tool, guard or reservation code is written here. m10_mw2.py is loaded a
second time under the name m10_mw2_e3 (the same bytes, its own module object) and five of its names are bound to E3's values:
  EXPERIMENT   "m10_mw3" (a library grant for E2 is refused here, and E3's is refused by E2)
  paths, OUT   E3's own agent folders, run folders, ledgers, access logs, authorization records and labels (mw3A_*, mw3B_*)
  edits        E2's instruction edits plus the KNOWLEDGE paragraph in front of HOW TO WORK
  MwSession    E2's session with E3's agent folder as its default evidence folder
  instructions_file
E2's own module object (m10_mw2) is not touched: its paths, texts and gate stay E2's. The tool host is m10_mw2_toolhost,
unchanged; it reads its arm's folder, ledger and access log from the environment the adapter's paths() gives it.
New here: the agent folders' build (a byte copy of E2's frozen inputs, checked against E2's committed launch manifests), the
discovery-load feasibility scenarios, the launch gate (E2's checks on E3's folders, the inputs compared with E2's manifests,
the order B then A with the frozen decision rule, and a completed arm's exports either sound or verifiably archived) and the
manifest. Post-session analysis: m10_mw3_provenance.py.

  .venv/bin/python m10_mw3.py prompt A|B | build | check | discovery A|B | manifest A|B | decision | run A|B   (prints to stderr)"""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import m10_mw2 as E2                                               # E2's module object: read for comparison only, never changed
import m10_mw2_panel as MP
import m10_mw2_shelf as SH

ROOT = Path(__file__).resolve().parent
EXPERIMENT = "m10_mw3"
DOCS = MP.DOCS.parent / "e3"
DATA = MP.EXT / "out/m10mw3"
AGENT = {"A": DATA / "agent_A", "B": DATA / "agent_B"}
ARMS, ORDER = E2.ARMS, ("B", "A")
ARCHIVE_INDEX = ROOT / "docs/scale001/archive/archive_index.json"
E2_MANIFEST = {a: MP.DOCS / f"manifest_e2_{a}.json" for a in ARMS}   # committed before E2 ran: what E3's inputs are compared with

KNOWLEDGE = """KNOWLEDGE FIRST. Before you save your first version, investigate the stored knowledge this session gives you: every index
file that /evidence/files.json lists for a collection of programs or skills, and the entries in them that could bear on this
task. Open the entries themselves, not only the index. In the note of your first version, add a part headed KNOWLEDGE that
says: which indexes and entries you opened; for each entry you looked into, what it does, any idea or component in it that you
could use, and whether it could work with this robot, these observations and this program interface, and why; and your
decision (adapt something you found, combine stored programs, or write your own) with the reason. Nothing requires you to
reuse: if nothing fits, say so and why. In the note of each later version, say whether the scores changed that decision; you
need not read anything again unless the scores give you a reason to."""
ANCHOR = "\n\nHOW TO WORK. "


def paths(arm):
    return {"evidence": AGENT[arm], "run": DATA / "runs" / f"m10mw3_acquire_{arm}", "ledger": DATA / f"gpu_ledger_session_{arm}.jsonl",
            "access_log": DATA / "access" / f"access_{arm}.jsonl", "auth": DOCS / f"m10mw3_acquire_{arm}_authorization.json", "label_prefix": f"mw3{arm}"}


def _adapter():
    spec = importlib.util.spec_from_file_location("m10_mw2_e3", ROOT / "m10_mw2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["m10_mw2_e3"] = m
    spec.loader.exec_module(m)
    base_edits, Base = m.edits, m.MwSession

    class Session(Base):
        def __init__(self, run_dir, step, host, items, cases, evidence=None, arm="A", **k):
            Base.__init__(self, run_dir, step, host, items, cases, evidence=evidence or AGENT[arm], arm=arm, **k)

    m.EXPERIMENT, m.OUT, m.paths, m.MwSession = EXPERIMENT, DATA / "runs", paths, Session
    m.edits = lambda arm: base_edits(arm) + [(ANCHOR, "\n\n" + KNOWLEDGE + ANCHOR)]
    m.instructions_file = lambda arm: DOCS / f"agent_instructions_{arm}.txt"
    return m


M = _adapter()
CFG, CAPS = M.CFG, M.CAPS                                          # E2's values, unchanged


def prompt(arm):
    return M.prompt(arm)


def text_refusals():
    """Findings (empty when sound): each arm's text is E2's text of that arm with the one paragraph added before HOW TO WORK and
    nothing else changed; the paragraph is the same in both arms and names no skill, path under a collection, task advice or E2 result."""
    bad = []
    for a in ARMS:
        old, new = E2.prompt(a), prompt(a)
        if old.count(ANCHOR) != 1 or new != old.replace(ANCHOR, "\n\n" + KNOWLEDGE + ANCHOR):
            bad.append(f"arm {a}: the instruction text is not E2's with the one paragraph added")
    words = ("external", "library/", "cap_", "unitree", "microwave", "door", "handle", "release", "gripper", "expert", "mw2", "E2")
    return bad + [f"the paragraph contains {w!r}" for w in words if w in KNOWLEDGE]


# ------------------------------------------------------------------ agent folders: E2's frozen inputs, copied
def tree_sha256(d):
    t = M.frozen_tree(d)
    return hashlib.sha256("".join(f"{r}:{h}\n" for r, h in sorted(t.items())).encode()).hexdigest() if t else "missing"


def build(src=None, dest=None):
    """Both arms' /evidence for E3: a byte copy of E2's frozen inputs (every file of E2's arm folder outside continuation/, where
    E2's own scores were exported), with an empty continuation/. Each is written once and must hash to the value E2's committed
    launch manifest holds for that arm, so the panel, observations, library files and shelf are exactly E2's and nothing of
    E2's sessions is in them."""
    src, dest, out = src or MP.AGENT, dest or AGENT, {}
    for a in ARMS:
        if Path(dest[a]).exists():
            raise SystemExit(f"{dest[a]} exists; an agent folder is built once")
    for a in ARMS:
        for rel in M.frozen_tree(src[a]):
            p = Path(dest[a]) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(src[a]) / rel, p)
        (Path(dest[a]) / M.EXPORTS).mkdir()
        out[a] = {"files": len(M.frozen_tree(dest[a])), "tree_sha256": tree_sha256(dest[a])}
    return out


def inputs_refusals(dest=None, new=None):
    """Findings (empty when sound): E3's inputs are E2's. Against each arm's committed E2 launch manifest: the agent folder's
    frozen inputs, every data file (panel items, matched baseline, go/no-go, selection, launcher, prefix files, the library, the
    shelf manifest), every module E2 ran under, the tools, the settings (apart from the score-label prefix) and the limits.
    new: {arm: m10_mw2's manifest of the files on disk now}, computed here when not given."""
    dest, bad = dest or AGENT, []
    for a in ARMS:
        old, now = json.loads(E2_MANIFEST[a].read_text()), (new or {}).get(a) or M.manifest(a)
        if tree_sha256(dest[a]) != old["agent_folder_sha256"]:
            bad.append(f"arm {a}: the agent folder's frozen inputs are not E2's")
        for k in ("data_sha256", "modules_sha256"):
            diff = sorted(x for x in old[k] if now[k].get(x) != old[k][x])
            bad += [f"arm {a}: {k} differs from E2's manifest: {diff[:4]}"] if diff else []
        if now["tools_sha256"] != old["tools_sha256"] or now["caps"] != old["caps"] or {**now["cfg"], "label_prefix": ""} != {**old["cfg"], "label_prefix": ""}:
            bad.append(f"arm {a}: tools, settings or limits differ from E2's manifest")
    return bad


# ------------------------------------------------------------------ feasibility with discovery reading (CPU, scripted provider)
RESULT_CAP_CHARS = 8000                                            # acquisition_harness_v2.RESULT_CHARS["other"]: the text one run_python result can return
NOTE_OUT = 1000                                                 # added to every save reply: the KNOWLEDGE part of the note
DISCOVERY = {"3 reading cells + 4 analysis cells, 2 versions": (7, 2, 2, 1700), "4 reading + 4 analysis (the whole allowance), 2 versions": (8, 3, 2, 1700),
             "4 reading + 4 analysis, 3 versions": (8, 3, 3, 1700), "4 reading + 4 analysis, 3 versions, 3k analysis replies": (8, 3, 3, 3000)}


def discovery_feasibility(arm, caps=(5.0,)):
    """E2's scripted feasibility run (m10_mw2.simulate: the real session, cost guard, reservations and request-slot check under
    token_bound) with discovery reading as load: EVERY run_python result before and between versions is at the result limit
    (8,000 characters, where E2's profile assumes 4,800 and E2's sessions averaged about 2,500), and every save reply carries
    1,000 more output tokens for the KNOWLEDGE part. Reading cells and analysis cells cost the same in this model, so a
    scenario is named by how its cells before the first version would be split. The three scripted values are set for the
    duration of this call only."""
    import m10_ho_resume as RES
    import m10_ts2 as T2
    old = RES.PROFILE["analysis_result_chars"], dict(T2.SCENARIOS), dict(T2.PROFILE["save_out"]), T2.N_ITEMS
    RES.PROFILE["analysis_result_chars"] = RESULT_CAP_CHARS
    T2.SCENARIOS.update(DISCOVERY)
    T2.PROFILE["save_out"] = {k: v + NOTE_OUT for k, v in old[2].items()}
    T2.N_ITEMS = M.n_items()
    try:
        rows = [M.simulate(arm, n, m, c) for c in caps for m in old[2] for n in DISCOVERY]
    finally:
        RES.PROFILE["analysis_result_chars"], T2.PROFILE["save_out"], T2.N_ITEMS = old[0], old[2], old[3]
        for k in DISCOVERY:
            T2.SCENARIOS.pop(k)
    at = [r for r in rows if r["cap_usd"] == CFG["max_cost_usd"]]
    return {"cap_usd": CFG["max_cost_usd"], "load": {"run_python_result_chars": RESULT_CAP_CHARS, "save_reply_out_added": NOTE_OUT}, "scenarios": rows,
            "lowest_results_read_at_cap": min(r["results_read"] for r in at), "highest_spend_at_cap_usd": max(r["spent_usd"] for r in at),
            "fits": all(r["results_read"] >= 2 for r in at),
            "note": "estimates under the stated load, not guarantees: the runtime guard decides on every request; 'fits' asks that the first score AND one revision's score reach the agent"}


# ------------------------------------------------------------------ manifest and launch gate
def unit(arm):
    return f"m10mw3_{arm}_closed"                                  # scale001_archive.py: that arm's score launch folders and its exports


def exports_archived(arm, dest=None, index=None):
    """True when arm's score exports were archived by the established tool and nothing else is there: the archive index records
    a passing verify and a removal that kept no changed file for unit(arm), and continuation/ holds only the tool's note."""
    d = Path((dest or AGENT)[arm]) / M.EXPORTS
    index = Path(index or ARCHIVE_INDEX)
    u = (json.loads(index.read_text())["units"].get(unit(arm)) or {}) if index.exists() else {}
    return (d.is_dir() and [p.name for p in d.iterdir()] == ["ARCHIVED.txt"] and (u.get("verify") or {}).get("ok") is True
            and (u.get("remove") or {}).get("kept_changed") == 0 and (u.get("remove") or {}).get("kept_nonwritable_dir") == 0)


def evidence_refusals(a, dest=None, shelf=None, runs=None, index=None):
    """E2's evidence checks on E3's folders for a launch of arm a: both arms' frozen inputs compared (m10_mw2.frozen_refusals);
    arm a's own exports checked as E2 checks them (none before its session); the OTHER arm's exports either pass the same check
    or were verifiably archived (exports_archived), so a completed arm B may be archived before arm A is launched."""
    dest, other = dest or AGENT, next(x for x in ARMS if x != a)
    bad = M.frozen_refusals(dest, shelf) + M.export_refusals(a, dest, runs)
    return bad + ([] if exports_archived(other, dest, index) else M.export_refusals(other, dest, runs))


def order_refusal(a, decision=None):
    """Arm B first. Arm A only after arm B's session, and only when the frozen rule, computed from arm B's own trusted records
    at launch time (m10_mw3_provenance.decision), says so. Nothing of arm B is given to arm A's session: this reads a verdict."""
    if a == "B":
        return "arm A has started; arm B runs first" if paths("A")["run"].exists() else None
    import m10_mw3_provenance as PV3
    d = decision or PV3.decision()
    return None if d["decision"] == PV3.RUN_A else f"arm A is not to run: {d['decision']} ({d['why']})"


def manifest(arm):
    m = M.manifest(arm)
    same = not inputs_refusals(new={arm: json.loads(json.dumps(m))}) if all(AGENT[x].exists() for x in ARMS) else False      # before the E3 keys are added
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest() if Path(f).exists() else "missing"  # noqa: E731
    m.update(stage=f"mw3_acquire_{arm}", agent_folder_sha256=tree_sha256(AGENT[arm]))
    m["modules_sha256"].update({f: sha(ROOT / f) for f in ("m10_mw3.py", "m10_mw3_provenance.py", "m10_mw2_provenance.py")})
    m["data_sha256"].update({"E3_PROTOCOL.md": sha(DOCS / "E3_PROTOCOL.md"), f"manifest_e2_{arm}.json": sha(E2_MANIFEST[arm])})
    m["e3"] = {"experiment": EXPERIMENT, "order": list(ORDER), "knowledge_paragraph_sha256": hashlib.sha256(KNOWLEDGE.encode()).hexdigest(),
               "text_is_e2_plus_the_paragraph": not text_refusals(), "inputs_are_e2s": same, "discovery_feasibility": discovery_feasibility(arm)}
    return json.loads(json.dumps(m))


def arm(a):
    """What m10_compose3.run reads from a stage, for one arm."""
    p = paths(a)
    return NS(ARM=a, STAGE=f"mw3_acquire_{a}", RUN=p["run"].name, EXPERIMENT=EXPERIMENT, AUTH=p["auth"], OUT=DATA / "runs", CFG={**CFG, "label_prefix": p["label_prefix"]}, CAPS=CAPS,
              names=lambda: [f"acquire_{a}"], session=lambda name, d, step, host=None, evidence=None: M.session(a, d, step, host, evidence),
              manifest=lambda: manifest(a), feasibility=lambda: M.feasibility(a))


def launch_refusal(a, decision=None):
    p = paths(a)
    auth = json.loads(p["auth"].read_text()) if p["auth"].exists() else {}
    go = json.loads(MP.GO.read_text()).get("go") if MP.GO.exists() else None
    mine = auth.get("stage") == f"mw3_acquire_{a}" and auth.get("run") == p["run"].name
    return (M.grant_exact_refusal(auth.get("library_execution")) or (None if mine else f"the authorization record is not arm {a}'s")
            or (None if MP.BASE.exists() else "E1 has not run") or (None if go is True else "the frozen panel go/no-go is not GO")
            or (None if all(AGENT[x].exists() for x in ARMS) else "the agent folders are not built (m10_mw3.py build)")
            or ("; ".join(text_refusals()) or None) or ("; ".join(inputs_refusals()) or None) or ("; ".join(evidence_refusals(a)) or None)
            or ("; ".join(SH.verify(MP.SHELF)) or None) or ("; ".join(M.isolation()) or None) or order_refusal(a, decision))


def launch(a):
    import m10_compose3 as RUNNER
    why = launch_refusal(a)
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=arm(a))


def check():
    built = all(AGENT[x].exists() for x in ARMS)
    return {"text": text_refusals(), "isolation": M.isolation(), "inputs_are_e2s": inputs_refusals() if built else ["the agent folders are not built"],
            "launch_refusal": {a: launch_refusal(a) for a in ORDER}, "n_items": M.n_items(), "caps_per_arm": CAPS}


if __name__ == "__main__":
    cmd, a = (sys.argv[1:] or [""])[0], (sys.argv[2:] or [""])[0]
    if cmd == "prompt" and a in ARMS:
        DOCS.mkdir(parents=True, exist_ok=True)
        M.instructions_file(a).write_text(prompt(a) + "\n")
    if cmd == "decision":
        import m10_mw3_provenance as PV3
        r = PV3.decision()
    else:
        f = {"prompt": prompt, "discovery": discovery_feasibility, "manifest": manifest, "run": launch, "transport": M.transport_report}.get(cmd) if a in ARMS else {"check": check, "build": build}.get(cmd)
        r = (f(a) if a in ARMS else f()) if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
