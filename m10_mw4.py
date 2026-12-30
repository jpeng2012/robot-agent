#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse, stage E4: knowledge abstraction and grounding. ONE fresh acquisition session on
open_microwave with the internal capability library and the external shelf (E2's and E3's arm B inputs). No control arm.
A mechanism-feasibility experiment, not an estimate of reuse benefit.
IMPLEMENTED 2026-12-14 (turn 113), CPU tests only; NOT AUTHORIZED: the paid session needs the user's written record.
Protocol (frozen): docs/scale001/m10/external_skills/e4/E4_PROTOCOL.md.

A thin adapter, built as m10_mw3.py was: no E2 or E3 file is edited and no session, tool, guard or reservation code is written
here. m10_mw2.py is loaded once more under the name m10_mw2_e4 (the same bytes, its own module object) and five of its names
are bound to E4's values:
  EXPERIMENT   "m10_mw4" (a library grant for E2 or E3 is refused here, and E4's is refused by them)
  paths, OUT   E4's own agent folder, run folder, ledger, access log, authorization record and labels (mw4B_*)
  edits        E2's instruction edits, E3's KNOWLEDGE paragraph (the same object, unchanged) and the TRANSFER text after it
  MwSession    E2's session with E4's agent folder as its default evidence folder
  instructions_file
The session is called arm "B" throughout because the unchanged E2 modules name the shelf arm so; there is no arm A in E4 and
a launch of any other arm is refused.
New here: the TRANSFER text, the agent folder's build (a byte copy of E2's frozen arm B inputs, checked against E2's committed
launch manifest), the exposure check (nothing of E2's or E3's sessions and none of the trusted evaluation files in the folder),
the feasibility scenarios with supporting-document reading and the transfer note as load, the launch gate and the manifest.
Post-session analysis: m10_mw4_provenance.py.

  .venv/bin/python m10_mw4.py prompt | build | check | feasibility | manifest | run     (prints to stderr)"""
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import m10_mw2 as E2                                               # E2's module object: read for comparison only, never changed
import m10_mw2_panel as MP
import m10_mw2_shelf as SH
import m10_mw3 as E3                                               # E3's module object: its paragraph, anchor and helpers, never changed

ROOT = Path(__file__).resolve().parent
EXPERIMENT, ARM = "m10_mw4", "B"
DOCS = MP.DOCS.parent / "e4"
DATA = MP.EXT / "out/m10mw4"
AGENT = {ARM: DATA / "agent_B"}
E2_MANIFEST = E3.E2_MANIFEST[ARM]                                  # committed before E2 ran: what E4's inputs are compared with
E3_MANIFEST = E3.DOCS / "manifest_e3_B.json"                       # committed before E3 ran: holds the KNOWLEDGE paragraph's hash
PRINCIPLES, REFERENCE, PROTOCOL = DOCS / "E4_PRINCIPLES.json", DOCS / "reference_set.json", DOCS / "E4_PROTOCOL.md"
KNOWLEDGE, ANCHOR = E3.KNOWLEDGE, E3.ANCHOR

TRANSFER = """KNOWLEDGE IN DEPTH. When you judge a stored skill or program relevant, do not rely only on its index entry or its main
description: also examine the supporting material stored with it that bears on this task, such as implementation notes,
examples or lessons. You need not read everything: search inside the files and read the parts that matter.

TRANSFER NOTE. Stored knowledge may have been written for another robot, other sensors or other tools. For each piece of
knowledge you judge relevant, write a transfer note with four parts: (1) PRINCIPLE: what it teaches, in words that do not
depend on the robot it was written for, and the file it comes from; (2) SOURCE-SPECIFIC: what in the source belongs to that
robot, its sensors, its tools or its setting and does not carry over; (3) MAPPING: for each quantity or motion the principle
needs, which of your own observations or motion primitives stands for it here, or that none does; (4) EVIDENCE: what you
expect to see in a score or in the recorded data if the principle acts as intended. Put a transfer note on record before you
write the program lines that rely on it: print it under the heading TRANSFER NOTE in a run_python call made before you save
that version (the same call may do other work), and repeat it in that version's note. In the note of every version, list the
principles the version implements and the functions that implement them, or say that it implements none. A principle that
cannot be mapped is a valid result: say so and why. Nothing requires you to reuse."""
HEADING = "TRANSFER NOTE"
FORBIDDEN = (r"external", r"library/", r"cap_", r"unitree", r"r1d", r"r17a", r"microwave", r"\bdoor", r"hinge", r"handle", r"\barc\b", r"\bpull", r"\bpush", r"release",
             r"gripper", r"expert", r"\.md\b", r"references/", r"mw[23]", r"(?-i:SKILL)", r"(?-i:\bE[23]\b)")     # no skill, supporting file, procedure, strategy or earlier stage is named


def paths(arm):
    return {"evidence": DATA / f"agent_{arm}", "run": DATA / "runs" / f"m10mw4_acquire_{arm}", "ledger": DATA / f"gpu_ledger_session_{arm}.jsonl",
            "access_log": DATA / "access" / f"access_{arm}.jsonl", "auth": DOCS / f"m10mw4_acquire_{arm}_authorization.json", "label_prefix": f"mw4{arm}"}


def _adapter():
    spec = importlib.util.spec_from_file_location("m10_mw2_e4", ROOT / "m10_mw2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["m10_mw2_e4"] = m
    spec.loader.exec_module(m)
    base_edits, Base = m.edits, m.MwSession

    class Session(Base):
        def __init__(self, run_dir, step, host, items, cases, evidence=None, arm=ARM, **k):
            Base.__init__(self, run_dir, step, host, items, cases, evidence=evidence or AGENT[ARM], arm=arm, **k)

    m.EXPERIMENT, m.OUT, m.paths, m.MwSession = EXPERIMENT, DATA / "runs", paths, Session
    m.edits = lambda arm: base_edits(arm) + [(ANCHOR, "\n\n" + KNOWLEDGE + "\n\n" + TRANSFER + ANCHOR)]
    m.instructions_file = lambda arm: DOCS / f"agent_instructions_{arm}.txt"
    return m


M = _adapter()
CFG, CAPS = M.CFG, M.CAPS                                          # E2's values, unchanged


def prompt():
    return M.prompt(ARM)


def text_refusals():
    """Findings (empty when sound): the text is E3's arm B text with TRANSFER added after the KNOWLEDGE paragraph and nothing else
    changed; the KNOWLEDGE paragraph is byte-identical to the one E3 ran with (its hash in E3's committed manifest); TRANSFER
    names no skill, supporting file, procedure, manipulation strategy or earlier stage."""
    bad, old, new = [], E3.prompt(ARM), prompt()
    key = KNOWLEDGE + ANCHOR
    if old.count(key) != 1 or new != old.replace(key, KNOWLEDGE + "\n\n" + TRANSFER + ANCHOR):
        bad.append("the instruction text is not E3's arm B text with the transfer text added")
    want = json.loads(E3_MANIFEST.read_text())["e3"]["knowledge_paragraph_sha256"] if E3_MANIFEST.exists() else None
    if hashlib.sha256(KNOWLEDGE.encode()).hexdigest() != want:
        bad.append("the KNOWLEDGE paragraph is not the one in E3's committed manifest")
    return bad + [f"the transfer text matches {w!r}" for w in FORBIDDEN if re.search(w, TRANSFER, re.I)]


# ------------------------------------------------------------------ agent folder: E2's frozen arm B inputs, copied
tree_sha256 = E3.tree_sha256


def build(src=None, dest=None):
    """/evidence for E4: a byte copy of E2's frozen arm B inputs (every file of E2's folder outside continuation/), with an empty
    continuation/. Written once; it must hash to the value E2's committed launch manifest holds for arm B, so the panel,
    observations, library files and shelf are exactly E2's and nothing of E2's or E3's sessions is in it."""
    src, dest = Path(src or MP.AGENT[ARM]), Path(dest or AGENT[ARM])
    if dest.exists():
        raise SystemExit(f"{dest} exists; an agent folder is built once")
    for rel in M.frozen_tree(src):
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, p)
    (dest / M.EXPORTS).mkdir()
    return {"files": len(M.frozen_tree(dest)), "tree_sha256": tree_sha256(dest)}


def inputs_refusals(dest=None, new=None):
    """Findings (empty when sound): E4's inputs are E2's arm B inputs. Against E2's committed launch manifest: the agent folder's
    frozen inputs, every data file (panel, matched baseline, go/no-go, launcher, prefix files, the library, the shelf manifest),
    every module E2 ran under, the tools, the settings (apart from the score-label prefix) and the limits."""
    old, now, bad = json.loads(E2_MANIFEST.read_text()), new or M.manifest(ARM), []
    if tree_sha256(dest or AGENT[ARM]) != old["agent_folder_sha256"]:
        bad.append("the agent folder's frozen inputs are not E2's arm B inputs")
    for k in ("data_sha256", "modules_sha256"):
        diff = sorted(x for x in old[k] if now[k].get(x) != old[k][x])
        bad += [f"{k} differs from E2's manifest: {diff[:4]}"] if diff else []
    if now["tools_sha256"] != old["tools_sha256"] or now["caps"] != old["caps"] or {**now["cfg"], "label_prefix": ""} != {**old["cfg"], "label_prefix": ""}:
        bad.append("tools, settings or limits differ from E2's manifest")
    return bad


def evidence_refusals(dest=None, shelf=None, runs=None):
    """E2's evidence checks for the one folder: no link; files.json lists exactly the frozen files; external/ equals the built
    shelf; the session's own exports checked as E2 checks them (none before the session; afterwards only this session's)."""
    d, bad = Path(dest or AGENT[ARM]), []
    X = MP.SHELF_DIR + "/"
    t = M.frozen_tree(d, ("files.json",))
    bad += [f"link {p.relative_to(d)}" for p in d.rglob("*") if p.is_symlink()]
    bad += [] if {r["path"] for r in json.loads((d / "files.json").read_text())["files"]} == set(t) else ["files.json does not list exactly the folder's frozen files"]
    bad += [] if {k[len(X):]: v for k, v in t.items() if k.startswith(X)} == M.frozen_tree(shelf or MP.SHELF) else [f"{X} differs from the built shelf"]
    return bad + M.export_refusals(ARM, {ARM: d}, runs)


def trusted_files():
    """What no agent may see: the earlier sessions' programs, records and reports (E2, E3), and E4's evaluation files."""
    old = [p for d in (MP.DOCS / "e2_run", E3.DOCS / "e3_run") for p in sorted(d.rglob("*")) if p.is_file()]
    return old + [p for p in (PRINCIPLES, REFERENCE, PROTOCOL, MP.DOCS / "E2_RESULTS.md", E3.DOCS / "E3_RESULTS.md") if p.exists()]


def exposure_refusals(dest=None):
    """Findings (empty when sound): no file of the agent folder has the content of a trusted file (an earlier program, record or
    report, the frozen principle list, the reference set, the protocol), and no file name carries an earlier stage's score label."""
    d = Path(dest or AGENT[ARM])
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    held = {sha(p): p.name for p in trusted_files() if p.stat().st_size}
    bad = [f"{r} has the content of {held[h]}" for r, h in M.frozen_tree(d).items() if h in held]
    return bad + [f"{p.relative_to(d)} carries an earlier stage's label" for p in d.rglob("*") if any(x in p.name for x in ("mw2A", "mw2B", "mw3A", "mw3B"))]


# ------------------------------------------------------------------ feasibility with supporting-document reading and the transfer note
NOTE_OUT = 2500                                                 # added to every save reply: the KNOWLEDGE part, the transfer note repeated, the principle list
PLANNING = {"8 cells before the first version (the allowance), 1,200-token replies (E3's measured mean was 670 to 1,140), 3 versions": (8, 3, 3, 1200),
            "8 cells, 2,500-token replies (a transfer note printed in every cell), 2 versions": (8, 3, 2, 2500),
            "8 cells, 2,500-token replies, 3 versions": (8, 3, 3, 2500)}
STRESS = {"8 cells, 4,000-token replies in every cell, 3 versions": (8, 3, 3, 4000)}
SCENARIOS = {**PLANNING, **STRESS}


def feasibility(caps=(5.0,)):
    """E3's discovery-load run (m10_mw3.discovery_feasibility over m10_mw2.simulate: the real session, cost guard, reservations
    and request-slot check with a scripted provider) with E4's text and a heavier load: EVERY run_python result at the result
    limit of 8,000 characters (supporting documents read at full length; E3's measured mean was 2,800), every save reply 2,500
    more output tokens (E3's scenarios added 1,000), and the analysis replies of each scenario's name. E3's function is called
    unchanged; its three module values are set for the duration of this call only. The scripted agent does not react to a
    refusal: it goes on asking for cells, which are answered with the refusal and still cost a request. A real agent is told
    to save a version. The stress scenario is reported apart and does not enter 'fits'."""
    old = E3.DISCOVERY, E3.NOTE_OUT, E3.M
    E3.DISCOVERY, E3.NOTE_OUT, E3.M = SCENARIOS, NOTE_OUT, M
    try:
        r = E3.discovery_feasibility(ARM, caps)
    finally:
        E3.DISCOVERY, E3.NOTE_OUT, E3.M = old
    plan = [x for x in r["scenarios"] if x["scenario"] in PLANNING]
    stress = [x for x in r["scenarios"] if x["scenario"] in STRESS]
    return {**r, "fits": all(x["results_read"] >= 2 for x in plan), "lowest_results_read_at_cap": min(x["results_read"] for x in plan),
            "highest_spend_at_cap_usd": max(x["spent_usd"] for x in plan), "stress": {"results_read": [x["results_read"] for x in stress], "refused_cells": [len(x["refused"]) for x in stress]},
            "requests_max": CFG["max_requests"], "most_requests_used": max(x["requests"] for x in r["scenarios"]),
            "e3_actual": {"usd": [1.7343, 1.7959], "requests": [25, 27], "run_python_reply_tokens_mean": [1140, 673], "run_python_result_chars_mean": [2693, 2834]},
            "planning_estimate_usd": "about 2.2 to 2.5: E3's 1.73 and 1.80 plus three to five supporting-document cells and the transfer note written twice"}


# ------------------------------------------------------------------ manifest and launch gate
def manifest():
    m = M.manifest(ARM)
    same = not inputs_refusals(new=json.loads(json.dumps(m))) if AGENT[ARM].exists() else False        # before the E4 keys are added
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest() if Path(f).exists() else "missing"  # noqa: E731
    m.update(stage=f"mw4_acquire_{ARM}", agent_folder_sha256=tree_sha256(AGENT[ARM]))
    m["modules_sha256"].update({f: sha(ROOT / f) for f in ("m10_mw4.py", "m10_mw4_provenance.py", "m10_mw3.py", "m10_mw3_provenance.py", "m10_mw2_provenance.py")})
    m["data_sha256"].update({"E4_PROTOCOL.md": sha(PROTOCOL), "E4_PRINCIPLES.json": sha(PRINCIPLES), "reference_set.json": sha(REFERENCE),
                             "manifest_e2_B.json": sha(E2_MANIFEST), "manifest_e3_B.json": sha(E3_MANIFEST)})
    m["e4"] = {"experiment": EXPERIMENT, "sessions": 1, "control_arm": None, "knowledge_paragraph_sha256": hashlib.sha256(KNOWLEDGE.encode()).hexdigest(),
               "transfer_text_sha256": hashlib.sha256(TRANSFER.encode()).hexdigest(), "text_is_e3_plus_the_transfer_text": not text_refusals(), "inputs_are_e2s": same,
               "nothing_of_earlier_sessions_or_evaluation_files": not exposure_refusals() if AGENT[ARM].exists() else False, "feasibility": feasibility()}
    return json.loads(json.dumps(m))


def stage():
    """What m10_compose3.run reads from a stage."""
    p = paths(ARM)
    return NS(ARM=ARM, STAGE=f"mw4_acquire_{ARM}", RUN=p["run"].name, EXPERIMENT=EXPERIMENT, AUTH=p["auth"], OUT=DATA / "runs", CFG={**CFG, "label_prefix": p["label_prefix"]}, CAPS=CAPS,
              names=lambda: [f"acquire_{ARM}"], session=lambda name, d, step, host=None, evidence=None: M.session(ARM, d, step, host, evidence),
              manifest=manifest, feasibility=lambda: M.feasibility(ARM))


def launch_refusal():
    p = paths(ARM)
    auth = json.loads(p["auth"].read_text()) if p["auth"].exists() else {}
    go = json.loads(MP.GO.read_text()).get("go") if MP.GO.exists() else None
    mine = auth.get("stage") == f"mw4_acquire_{ARM}" and auth.get("run") == p["run"].name
    frozen = all(x.exists() for x in (PRINCIPLES, REFERENCE, PROTOCOL))
    return (M.grant_exact_refusal(auth.get("library_execution")) or (None if mine else "the authorization record is not E4's")
            or (None if MP.BASE.exists() else "E1 has not run") or (None if go is True else "the frozen panel go/no-go is not GO")
            or (None if AGENT[ARM].exists() else "the agent folder is not built (m10_mw4.py build)")
            or (None if frozen else "the principle list, the reference set or the protocol is missing: they are frozen before execution")
            or ("; ".join(text_refusals()) or None) or ("; ".join(inputs_refusals()) or None) or ("; ".join(evidence_refusals()) or None)
            or ("; ".join(exposure_refusals()) or None) or ("; ".join(SH.verify(MP.SHELF)) or None) or ("; ".join(M.isolation()) or None))


def launch():
    import m10_compose3 as RUNNER
    why = launch_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=stage())


def check():
    built = AGENT[ARM].exists()
    return {"text": text_refusals(), "isolation": M.isolation(), "inputs_are_e2s": inputs_refusals() if built else ["the agent folder is not built"],
            "evidence": evidence_refusals() if built else ["the agent folder is not built"], "exposure": exposure_refusals() if built else ["the agent folder is not built"],
            "launch_refusal": launch_refusal(), "n_items": M.n_items(), "caps": CAPS}


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "prompt":
        DOCS.mkdir(parents=True, exist_ok=True)
        M.instructions_file(ARM).write_text(prompt() + "\n")
    f = {"prompt": prompt, "feasibility": feasibility, "manifest": manifest, "run": launch, "check": check, "build": build, "transport": lambda: M.transport_report(ARM)}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
