#!/usr/bin/env python3
"""SCALE001-M10 cumulative capability acquisition, stage K1: ONE acquisition session on open_microwave in which the three
retained microwave programs (E2 arm A version 2, E3 arm A version 2, E4 version 3) are stored capabilities the agent may read,
call, combine, adapt or ignore. No shelf, no control arm. A mechanism experiment, not an estimate of reuse benefit.
PREPARED 2026-12-15 (user turn 123, K0), CPU only; NOT AUTHORIZED: the paid session needs the user's written record.
Protocol (frozen): docs/scale001/m10/cumulative/K_PROTOCOL.md.

A thin adapter, built as m10_mw3.py and m10_mw4.py were: no E2, E3 or E4 file is edited and no session, tool, guard,
reservation or library code is written here. m10_mw2.py is loaded once more under the name m10_mw2_k1 (the same bytes, its
own module object) and these of its names are bound to K1's values:
  EXPERIMENT    "m10_k1" (a grant for any other experiment is refused here, and K1's is refused by them)
  ML            the experiment-scoped library docs/scale001/m10/transfer/library (m10_tr_library, built in turn 118 with the
                M7 builder and unchanged): the M10 library plus the three microwave programs, each pinned by its hash
  LIBRARY_IDS   the three programs every M10 agent has been granted so far and the three microwave programs
  paths, OUT    K1's own agent folder, run folder, ledger, access log, authorization record and labels (k1A_*)
  edits         E2's instruction edits, E3's KNOWLEDGE paragraph (the same object, unchanged) and three sentences that said
                no program exists for this task and no stored program was acquired for it (no longer true)
  MwSession     E2's session with K1's agent folder as its default evidence folder
  instructions_file
The session is arm "A" throughout: the unchanged E2 modules name the arm without the shelf so; a launch of another arm is refused.
New here: the three sentences, the agent folder's build (E2's frozen arm A inputs byte for byte, with library/ rewritten
by the unchanged m10_ts2_panel.library_entries over the experiment-scoped library), the checks, the launch gate, the manifest.
Nothing here names a composition, a call order or a manipulation strategy.

  .venv/bin/python m10_k1.py prompt | build | check | feasibility | manifest | grant | run     (prints to stderr)"""
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import m7_capability_record as CR
import m7_library_access as ACC
import m10_library as ML10
import m10_mw2_panel as MP
import m10_mw3 as E3                                               # its paragraph, anchor and helpers, never changed
import m10_mw4 as E4                                               # its list of trusted files, never changed
import m10_tr_library as TL
import m10_ts2_panel as T2P

ROOT = Path(__file__).resolve().parent
EXPERIMENT, ARM = "m10_k1", "A"
DOCS = ROOT / "docs/scale001/m10/cumulative"
DATA = MP.EXT / "out/m10k1"
AGENT = {ARM: DATA / "agent_A"}
PROTOCOL = DOCS / "K_PROTOCOL.md"
CRITERIA = DOCS / "K_CRITERIA.json"                               # the evidence classes and the minimum K1 evidence for K2, frozen before execution
E2_MANIFEST = E3.E2_MANIFEST[ARM]                                  # committed before E2 ran: what K1's inputs are compared with
E3_MANIFEST = E3.DOCS / "manifest_e3_A.json"
KNOWLEDGE, ANCHOR = E3.KNOWLEDGE, E3.ANCHOR
SOURCES = TL.SOURCES                                               # E2 A v2, E3 A v2, E4 v3
LIBRARY_IDS = TL.STACKING + SOURCES

# the three sentences that are no longer true (one of the task paragraph, two of the library paragraph), and what replaces them
LIB_EDITS = [("No program has been written for this task. Find out,",
              "Earlier sessions wrote programs for this task; they are in the library described below, and none is validated. Find out,"),
             ("Programs acquired earlier, for other tasks, are stored in the capability library.", "Programs acquired earlier are stored in the capability library."),
             ("None was acquired for this task, and nobody has checked whether any of it is\nuseful here.",
              "Each record says what its program was\nacquired for; some were acquired for this task in earlier sessions. All are experimental: none is validated or qualified.")]
INDEX_NOTE = ("Programs acquired earlier. The ones in folders here declare this robot's embodiment; each record says what its program was acquired for. "
              "All are experimental: none is validated or qualified.")
# what each source's own session was told about it: completed situations of this same panel (official outcome only)
EVIDENCE = {"cap_743f6c494ab4": 6, "cap_e3581c95d4d7": 8, "cap_94029faa8960": 9}
EVIDENCE_TEXT = ("completed {n} of the 12 situations of this panel when it was scored once in the session that wrote it; the policy alone completed 3 of 12 in the "
                 "matched run; the policy varies between runs")
FORBIDDEN = (r"external", r"unitree", r"\bdoor", r"hinge", r"handle", r"\barc\b", r"\bpull", r"\bpush", r"release", r"gripper", r"grasp", r"expert", r"\bcombine", r"\bfirst\b",
             r"\bthen\b", r"\bbest\b", r"prefer", r"should", r"(?-i:\bE[234]\b)")     # no strategy, order, preference or earlier stage is named in the new text


def paths(arm):
    return {"evidence": DATA / f"agent_{arm}", "run": DATA / "runs" / f"m10k1_acquire_{arm}", "ledger": DATA / f"gpu_ledger_session_{arm}.jsonl",
            "access_log": DATA / "access" / f"access_{arm}.jsonl", "auth": DOCS / f"m10k1_acquire_{arm}_authorization.json", "label_prefix": f"k1{arm}"}


def _adapter():
    spec = importlib.util.spec_from_file_location("m10_mw2_k1", ROOT / "m10_mw2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["m10_mw2_k1"] = m
    spec.loader.exec_module(m)
    base_edits, Base = m.edits, m.MwSession

    class Session(Base):
        def __init__(self, run_dir, step, host, items, cases, evidence=None, arm=ARM, **k):
            Base.__init__(self, run_dir, step, host, items, cases, evidence=evidence or AGENT[ARM], arm=arm, **k)

    m.EXPERIMENT, m.OUT, m.paths, m.MwSession = EXPERIMENT, DATA / "runs", paths, Session
    m.ML, m.LIBRARY_IDS = NS(load=TL.load), LIBRARY_IDS
    m.edits = lambda arm: base_edits(arm) + [(ANCHOR, "\n\n" + KNOWLEDGE + ANCHOR)] + LIB_EDITS
    m.instructions_file = lambda arm: DOCS / f"agent_instructions_{arm}.txt"
    return m


M = _adapter()
CFG, CAPS = M.CFG, M.CAPS                                          # E2's values, unchanged ($5.00, 30 requests, 3 scores, 3.35 GPU-h, 0.35 GB)
tree_sha256 = E3.tree_sha256


def prompt():
    return M.prompt(ARM)


def text_refusals():
    """Findings (empty when sound): the text is E3's arm A text with the two library sentences replaced and the list of stored
    ids extended, nothing else; the KNOWLEDGE paragraph is the one E3 ran with; the new text names no strategy, order or preference."""
    bad, want, new = [], E3.prompt(ARM), prompt()
    for a, b in LIB_EDITS:
        if want.count(a) != 1:
            bad.append(f"E3's text does not hold {a[:40]!r} once")
        want = want.replace(a, b)
    ids = ", ".join(TL.STACKING)
    if want.count(ids) != 1 or new != want.replace(ids, ", ".join(LIBRARY_IDS)):
        bad.append("the instruction text is not E3's arm A text with the library sentences and the id list changed")
    ok = json.loads(E3_MANIFEST.read_text())["e3"]["knowledge_paragraph_sha256"] if E3_MANIFEST.exists() else None
    if hashlib.sha256(KNOWLEDGE.encode()).hexdigest() != ok:
        bad.append("the KNOWLEDGE paragraph is not the one in E3's committed manifest")
    added = " ".join([b for _, b in LIB_EDITS] + [INDEX_NOTE, EVIDENCE_TEXT])
    return bad + [f"the new text matches {w!r}" for w in FORBIDDEN if re.search(w, added, re.I)]


# ------------------------------------------------------------------ the stored programs the agent sees
def entries():
    """m10_ts2_panel.library_entries, unchanged, over the experiment-scoped library (its load is bound for this call only)."""
    old = ML10.load
    ML10.load = TL.load
    try:
        return T2P.library_entries()
    finally:
        ML10.load = old


def library_files():
    """{relative path under library/: text}: source and record of every stored program declaring this robot, written as
    m10_ts2_panel.build_agent writes them, with one more record field for the three microwave programs (EVIDENCE)."""
    lib, usable, other = entries()
    out = {}
    for row in usable:
        r, pid = lib.records[row["id"]], row["id"]
        rec = {"id": pid, "status": "experimental: not validated, not qualified", "acquired_for": row["family"],
               **{k: CR.value(r, k) for k in ("functional_interface", "implementation_sha256", "termination_conditions")}}
        if pid in EVIDENCE:
            rec["development_evidence"] = EVIDENCE_TEXT.format(n=EVIDENCE[pid])
        out[f"{pid}/source.py"] = lib.read_source(pid, "acquisition_reference")
        out[f"{pid}/record.json"] = json.dumps(rec, indent=1) + "\n"
    out["index.json"] = json.dumps({"note": INDEX_NOTE, "for_this_robot": [r["id"] for r in usable], "other_entries": other}, indent=1) + "\n"
    return out


def build(src=None, dest=None):
    """/evidence for K1: E2's frozen arm A inputs byte for byte (case folders, index.json, panel.json), library/ from
    library_files(), an empty continuation/ and files.json. Written once."""
    src, dest = Path(src or MP.AGENT[ARM]), Path(dest or AGENT[ARM])
    if dest.exists():
        raise SystemExit(f"{dest} exists; an agent folder is built once")
    for rel in M.frozen_tree(src):
        if rel == "files.json" or rel.split("/")[0] == "library":
            continue
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, p)
    for rel, text in library_files().items():
        p = dest / "library" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (dest / M.EXPORTS).mkdir()
    return {"files": MP.listing(dest), "tree_sha256": tree_sha256(dest), "library": sorted(p.name for p in (dest / "library").iterdir())}


def _rest(tree):
    return {k: v for k, v in tree.items() if k != "files.json" and k.split("/")[0] != "library"}


def inputs_refusals(dest=None, new=None, src=None):
    """Findings (empty when sound): apart from library/ and files.json, K1's inputs are E2's arm A inputs. E2's own folder still
    hashes to the value in E2's committed launch manifest; every other file of K1's folder equals it byte for byte; every data
    file, module, tool, setting and limit E2 ran under is unchanged (the library file is compared apart, below)."""
    old, now, bad = json.loads(E2_MANIFEST.read_text()), new or M.manifest(ARM), []
    src, dest = Path(src or MP.AGENT[ARM]), Path(dest or AGENT[ARM])
    if tree_sha256(src) != old["agent_folder_sha256"]:
        bad.append("E2's arm A folder is not the one in E2's committed manifest")
    if _rest(M.frozen_tree(dest)) != _rest(M.frozen_tree(src)):
        bad.append("outside library/ and files.json the agent folder is not E2's arm A folder")
    for k in ("data_sha256", "modules_sha256"):
        diff = sorted(x for x in old[k] if now[k].get(x) != old[k][x])
        bad += [f"{k} differs from E2's manifest: {diff[:4]}"] if diff else []
    if now["tools_sha256"] != old["tools_sha256"] or now["caps"] != old["caps"] or {**now["cfg"], "label_prefix": ""} != {**old["cfg"], "label_prefix": ""}:
        bad.append("tools, settings or limits differ from E2's manifest")
    return bad


def library_refusals(dest=None):
    """Findings (empty when sound): the experiment-scoped library is the committed product of its builder; library/ in the agent
    folder is exactly library_files(); each stored source there is the file its record and the grant proposal pin (the three
    microwave programs: the original session programs, byte for byte); no stored program asks for another."""
    import m7_library_execution as LX
    d, bad = Path(dest or AGENT[ARM]) / "library", []
    bad += [f"the experiment-scoped library differs from its builder's product: {n}" for n, t in TL.products().items() if (TL.OUT / n).read_text() != t]
    want = library_files()
    got = {str(p.relative_to(d)): p.read_text() for p in sorted(d.rglob("*")) if p.is_file()} if d.exists() else {}
    bad += [] if got == want else ["library/ is not the built set of stored programs"]
    recs, grant = TL.load()["records"], M.grant_proposal()["programs"]
    if tuple(grant) != LIBRARY_IDS:
        bad.append("the grant proposal does not name exactly the six programs")
    for pid in LIBRARY_IDS:
        raw = (ROOT / CR.value(recs[pid], "source_location")).read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        if not h == CR.value(recs[pid], "implementation_sha256") == grant.get(pid) == hashlib.sha256(want.get(f"{pid}/source.py", "").encode()).hexdigest():
            bad.append(f"{pid}: file, record, grant proposal and agent copy do not carry one hash")
        if LX.asked_for(raw.decode()):
            bad.append(f"{pid} itself asks for another stored program")
    return bad


def evidence_refusals(dest=None, runs=None):
    d, bad = Path(dest or AGENT[ARM]), []
    t = M.frozen_tree(d, ("files.json",))
    bad += [f"link {p.relative_to(d)}" for p in d.rglob("*") if p.is_symlink()]
    bad += [] if {r["path"] for r in json.loads((d / "files.json").read_text())["files"]} == set(t) else ["files.json does not list exactly the folder's frozen files"]
    bad += ["the folder holds a shelf"] if (d / MP.SHELF_DIR).exists() else []
    return bad + M.export_refusals(ARM, {ARM: d}, runs)


def trusted_files():
    """What the agent may not see: every program, record and report of the earlier sessions and stages EXCEPT the three granted
    source files, E4's and K's evaluation files, and the transfer baselines' records."""
    keep = {(ROOT / CR.value(TL.load()["records"][pid], "source_location")).resolve() for pid in SOURCES}
    more = [p for d in (E4.DOCS / "e4_run", DOCS, ROOT / "docs/scale001/m10/transfer/t1", ROOT / "docs/scale001/m10/transfer/cabinet") if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    more += [p for p in (E4.DOCS / "E4_RESULTS.md", E4.DOCS / "E4_CLOSURE.md") if p.exists()]
    return [p for p in E4.trusted_files() + more if p.resolve() not in keep and p.name != f"agent_instructions_{ARM}.txt"]


def exposure_refusals(dest=None):
    """Findings (empty when sound): no file of the agent folder has the content of a trusted file, and no file name carries an
    earlier stage's score label. The three granted sources are the only earlier programs in the folder."""
    d = Path(dest or AGENT[ARM])
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    held = {sha(p): p.name for p in trusted_files() if p.stat().st_size}
    bad = [f"{r} has the content of {held[h]}" for r, h in M.frozen_tree(d).items() if h in held]
    return bad + [f"{p.relative_to(d)} carries an earlier stage's label" for p in d.rglob("*") if any(x in p.name for x in ("mw2A", "mw2B", "mw3A", "mw3B", "mw4B"))]


# ------------------------------------------------------------------ feasibility under the unchanged $5.00 limit
NOTE_OUT = 2500                                                    # added to every save reply: the KNOWLEDGE part over six stored programs
PLANNING = {"8 cells before the first version (the allowance), 1,200-token replies, 3 versions": (8, 3, 3, 1200),
            "8 cells, 2,500-token replies, 2 versions": (8, 3, 2, 2500),
            "8 cells, 2,500-token replies, 3 versions": (8, 3, 3, 2500)}
STRESS = {"8 cells, 4,000-token replies in every cell, 3 versions": (8, 3, 3, 4000)}
SCENARIOS = {**PLANNING, **STRESS}
ACTUAL = {"E2 arm A": {"usd": 1.8107, "requests": 24}, "E2 arm B": {"usd": 1.4596, "requests": 26}, "E3 arm B": {"usd": 1.7343, "requests": 25}, "E3 arm A": {"usd": 1.7959, "requests": 27},
          "E4": {"usd": 1.8492, "requests": 25, "storage_gb": 0.2513, "gpu_h": 2.09}}       # from E2_RESULTS.md, E3_RESULTS.md and E4_RESULTS.md


def feasibility(caps=(5.0,)):
    """E3's discovery-load run (m10_mw3.discovery_feasibility over m10_mw2.simulate: the real session, cost guard, reservations
    and request-slot check with a scripted provider), called unchanged with K1's text and E4's load: every run_python result at
    the limit of 8,000 characters and every save reply 2,500 more output tokens. Its three module values are set for this
    call only. The stress scenario is reported apart and does not enter 'fits'."""
    old = E3.DISCOVERY, E3.NOTE_OUT, E3.M
    E3.DISCOVERY, E3.NOTE_OUT, E3.M = SCENARIOS, NOTE_OUT, M
    try:
        r = E3.discovery_feasibility(ARM, caps)
    finally:
        E3.DISCOVERY, E3.NOTE_OUT, E3.M = old
    plan = [x for x in r["scenarios"] if x["scenario"] in PLANNING]
    stress = [x for x in r["scenarios"] if x["scenario"] in STRESS]
    src = {k: len(v) for k, v in library_files().items() if k.endswith("source.py")}
    return {**r, "fits": all(x["results_read"] >= 2 for x in plan), "lowest_results_read_at_cap": min(x["results_read"] for x in plan),
            "highest_spend_at_cap_usd": max(x["spent_usd"] for x in plan), "stress": {"results_read": [x["results_read"] for x in stress], "refused_cells": [len(x["refused"]) for x in stress]},
            "requests_max": CFG["max_requests"], "most_requests_used": max(x["requests"] for x in r["scenarios"]),
            "stored_source_chars": src, "cells_to_read_every_stored_source_once": sum(-(-n // 8000) for n in src.values()),
            "actual_earlier_sessions": ACTUAL}


# ------------------------------------------------------------------ manifest and launch gate
def manifest():
    m = M.manifest(ARM)
    built = AGENT[ARM].exists()
    same = not inputs_refusals(new=json.loads(json.dumps(m))) if built else False
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest() if Path(f).exists() else "missing"  # noqa: E731
    m.update(stage=f"k1_acquire_{ARM}", agent_folder_sha256=tree_sha256(AGENT[ARM]) if built else "missing")
    m["modules_sha256"].update({f: sha(ROOT / f) for f in ("m10_k1.py", "m10_mw3.py", "m10_mw4.py", "m10_tr_library.py", "m10_mw2_provenance.py", "m10_mw4_provenance.py")})
    m["data_sha256"].update({"K_PROTOCOL.md": sha(PROTOCOL), "K_CRITERIA.json": sha(CRITERIA), "experiment_library.json": sha(TL.OUT / "library.json"), "experiment_library_sources.json": sha(TL.OUT / "sources.json"),
                             "manifest_e2_A.json": sha(E2_MANIFEST), "manifest_e3_A.json": sha(E3_MANIFEST)})
    m["k1"] = {"experiment": EXPERIMENT, "sessions": 1, "control_arm": None, "shelf": None, "knowledge_paragraph_sha256": hashlib.sha256(KNOWLEDGE.encode()).hexdigest(),
               "library_sentences_sha256": hashlib.sha256(json.dumps(LIB_EDITS).encode()).hexdigest(), "stored_programs": list(LIBRARY_IDS), "sources": list(SOURCES),
               "development_evidence": EVIDENCE, "text_is_e3_arm_A_plus_the_library_sentences": not text_refusals(), "inputs_are_e2s_outside_the_library": same,
               "library_is_pinned": not library_refusals() if built else False, "nothing_else_of_earlier_sessions": not exposure_refusals() if built else False,
               "feasibility": feasibility()}
    return json.loads(json.dumps(m))


def stage():
    """What m10_compose3.run reads from a stage."""
    p = paths(ARM)
    return NS(ARM=ARM, STAGE=f"k1_acquire_{ARM}", RUN=p["run"].name, EXPERIMENT=EXPERIMENT, AUTH=p["auth"], OUT=DATA / "runs", CFG={**CFG, "label_prefix": p["label_prefix"]}, CAPS=CAPS,
              names=lambda: [f"acquire_{ARM}"], session=lambda name, d, step, host=None, evidence=None: M.session(ARM, d, step, host, evidence),
              manifest=manifest, feasibility=lambda: M.feasibility(ARM))


def launch_refusal():
    p = paths(ARM)
    auth = json.loads(p["auth"].read_text()) if p["auth"].exists() else {}
    go = json.loads(MP.GO.read_text()).get("go") if MP.GO.exists() else None
    mine = auth.get("stage") == f"k1_acquire_{ARM}" and auth.get("run") == p["run"].name
    return (M.grant_exact_refusal(auth.get("library_execution")) or (None if mine else "the authorization record is not K1's")
            or (None if auth.get("manifest") == manifest() else "the authorization is for different files or limits")
            or (None if not p["run"].exists() else "K1 has already run; it runs once")
            or (None if MP.BASE.exists() else "E1 has not run") or (None if go is True else "the frozen panel go/no-go is not GO")
            or (None if AGENT[ARM].exists() else "the agent folder is not built (m10_k1.py build)")
            or (None if PROTOCOL.exists() and CRITERIA.exists() else "the protocol or the criteria file is missing: they are frozen before execution")
            or ("; ".join(text_refusals()) or None) or ("; ".join(inputs_refusals()) or None) or ("; ".join(library_refusals()) or None)
            or ("; ".join(evidence_refusals()) or None) or ("; ".join(exposure_refusals()) or None) or ("; ".join(M.isolation()) or None))


def launch():
    import m10_compose3 as RUNNER
    why = launch_refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=stage())


def check():
    built = AGENT[ARM].exists()
    no = ["the agent folder is not built"]
    return {"text": text_refusals(), "isolation": M.isolation(), "inputs_are_e2s_outside_the_library": inputs_refusals() if built else no,
            "library": library_refusals() if built else no, "evidence": evidence_refusals() if built else no, "exposure": exposure_refusals() if built else no,
            "launch_refusal": launch_refusal(), "n_items": M.n_items(), "caps": CAPS, "cfg": {k: CFG[k] for k in ("max_cost_usd", "max_requests", "max_score_calls")}}


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "prompt":
        DOCS.mkdir(parents=True, exist_ok=True)
        M.instructions_file(ARM).write_text(prompt() + "\n")
    f = {"prompt": prompt, "feasibility": feasibility, "manifest": manifest, "run": launch, "check": check, "build": build, "grant": M.grant_proposal}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
