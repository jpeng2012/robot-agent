#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse, stage E3: DISCOVERY ANALYSIS (TRUSTED SIDE, CPU, after a session). Turn 110; tested on
constructed sessions and, for the reading of records, on E2's finished sessions. Protocol (frozen):
docs/scale001/m10/external_skills/e3/E3_PROTOCOL.md sections 3 to 5.

A small extension of m10_mw2_provenance (unchanged; M1 to M5 stay its own): that module's access analysis looks at the
external shelf only, and E3 asks the same question of every stored collection, the internal library included.
  D1 investigation          per collection of /evidence/files.json: was its index opened, and entries of it, before the first
                            version was saved? From the tool host's access log, with the paths written in the code as cross-check.
  D2 relevance assessment   the KNOWLEDGE part of the first version's note: present, and which opened entries it names. Whether
                            what it says of an entry is an assessment is the reviewer's rule (protocol 3); this module lists.
  D3 adaptation decision    the decision words in that part and whether later notes come back to it. The reviewer classifies.
  D4 traceable contribution existing measures only: a distinctive shelf element (m10_mw2_provenance.adaptation, M3), a library("id")
                            call or a copied library function (m10_ho.reuse_trace) in a saved version.
  D5 efficiency             descriptive counts: requests and money before the first version, requests that read knowledge, bytes.
Reading a document is D1 and nothing more: no grade above "investigated" follows from access alone.
decision() is the frozen rule for arm A (protocol 5), computed from arm B's own trusted records.

  .venv/bin/python m10_mw3_provenance.py report A|B | decision     (prints to stdout)"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_mw2_provenance as PV  # noqa: E402

RUN_A, STOP_NONCOMPLIANT, STOP_REVIEW, NOT_RUN = "run arm A", "stop before arm A (arm B did not investigate the external shelf)", "stop for review", "arm B has not run"
EXTERNAL = "external"
LIBRARY_CALL = re.compile(r"""library\(\s*["'](cap_[0-9a-f]+)["']\s*\)""")
DECISION = {"adapt": r"\badapt", "combine": r"\bcombin|\bcompos", "write own": r"\b(my|its|our) own\b|\bfrom scratch\b|\bnothing (here )?fits\b|\bnone (of (it|them) )?fits\b|\bwrite (a )?new\b"}
E2_REFERENCE = {"A": {"requests": 24, "usd": 1.8107, "first_save_request": 4, "scores": 3}, "B": {"requests": 26, "usd": 1.4596, "first_save_request": 5, "scores": 3}}


def jl(p):
    return [json.loads(x) for x in open(p)] if Path(p).exists() else []


def collections(files):
    """{name: {"index": path, "entries": {path: bytes}}} from files.json's rows: a collection is a directory directly under
    /evidence that holds an index.json; its entries are its other files. (/evidence/index.json lists the situations.)"""
    size = {r["path"]: r["bytes"] for r in files}
    return {p.split("/")[0]: {"index": p, "entries": {q: b for q, b in size.items() if q.startswith(p.split("/")[0] + "/") and q != p}}
            for p in sorted(size) if p.count("/") == 1 and p.endswith("/index.json")}


def opened(log, transcript):
    """Every /evidence file the access log shows opened: {path: first request, first call, opens}, matched to requests as
    m10_mw2_provenance.access matches them (each log row takes the next run_python call with its code hash); and the same
    cross-checks. The log's limits are that function's: a record of open() calls in Python, not a boundary."""
    calls = [(t, hashlib.sha256((i.get("code") or "").encode()).hexdigest()) for t, n, i in PV.code_calls(transcript) if n == "run_python"]
    named = {PV.norm(p)[len("/evidence/"):] for t, n, i in PV.code_calls(transcript) if n == "run_python" for p in PV.PATH.findall(i.get("code") or "")}
    files, reading, at = {}, [], 0
    for row in log:
        j = next((k for k in range(at, len(calls)) if calls[k][1] == row["code_sha256"]), None)
        turn, at = (None, at) if j is None else (calls[j][0], j + 1)
        got = [PV.norm(p)[len("/evidence/"):] for p in row.get("opened") or [] if PV.norm(p).startswith("/evidence/")]
        reading.append({"call": row["n"], "turn": turn, "opened": got})
        for rel in got:
            f = files.setdefault(rel, {"first_call": row["n"], "first_turn": turn, "opens": 0})
            f["opens"] += 1
    return {"files": files, "calls": reading, "calls_without_access_record": [r["n"] for r in log if r.get("opened") is None],
            "log_rows_not_in_transcript": sum(r["turn"] is None for r in reading), "named_in_code_but_not_logged": sorted(named - set(files))}


def saves(transcript):
    """The save_program calls in order, each with its request (turn), its note and whether it was accepted (its tool result is
    not an error); accepted saves are the versions 1, 2, 3."""
    out, pending = [], []
    for r in transcript:
        if r.get("kind") == "assistant":
            pending = [(r.get("turn"), c) for c in r.get("tool_calls") or []]
        elif r.get("kind") == "tool" and pending:
            turn, c = pending.pop(0)
            if c["name"] == "save_program":
                out.append({"turn": turn, "note": str((c.get("input") or {}).get("note", "")), "accepted": not r.get("is_error")})
    k = 0
    for s in out:
        k += s["accepted"]
        s["version"] = k if s["accepted"] else None
    return out


def _before(f, turn):
    return f is not None and f["first_turn"] is not None and (turn is None or f["first_turn"] < turn)


def d1(cols, acc, first_save_turn):
    """Per collection: 'investigated before the first version' (its index and at least one entry opened in requests before the
    first accepted save, or by the end when nothing was saved), 'investigated late', 'index only' or 'not opened'."""
    out = {}
    for name, c in cols.items():
        got = {p: acc["files"][p] for p in c["entries"] if p in acc["files"]}
        early = sorted(p for p, f in got.items() if _before(f, first_save_turn))
        idx = acc["files"].get(c["index"])
        grade = ("investigated before the first version" if early and _before(idx, first_save_turn) else "investigated late" if got and idx else
                 "index only" if idx else "entries opened without the index" if got else "not opened")
        out[name] = {"grade": grade, "index_opened": idx is not None, "index_request": idx and idx["first_turn"], "entries_opened": len(got), "entries_opened_before_the_first_version": early,
                     "entries_in_collection": len(c["entries"]), "bytes_opened": sum(c["entries"][p] for p in got), "bytes_in_collection": sum(c["entries"].values())}
    return out


def units(col):
    """{unit name: [entry paths]} of one collection: a unit is a directory of the collection that not every entry lies in and
    whose name is not an ordinary word (it has a digit, a hyphen or an underscore), e.g. a library id or a skill's folder."""
    paths = list(col["entries"])
    parts = {p: p.split("/")[1:-1] for p in paths}
    common = set.intersection(*(set(v) for v in parts.values())) if parts else set()
    out = {}
    for p, comp in parts.items():
        for x in comp:
            if x not in common and len(x) >= 6 and re.search(r"[\d_\-]", x):
                out.setdefault(x, []).append(p)
    return out


def knowledge_part(note):
    i = note.find("KNOWLEDGE")
    return note[i:] if i >= 0 else ""


def d2(cols, acc, first):
    """The first version's KNOWLEDGE part against what was opened before it. Mechanical only: 'recorded' means the part is there
    and names at least one unit of every collection whose entries were opened; units named without any of their files opened
    are listed (an assessment of something unread). Whether a named unit is ASSESSED is the reviewer's rule."""
    part = knowledge_part(first["note"]) if first else ""
    rows = {}
    for name, c in cols.items():
        u = units(c)
        read = {k for k, ps in u.items() if any(_before(acc["files"].get(p), first and first["turn"]) for p in ps)}
        said = {k for k in u if k in part}
        rows[name] = {"units": len(u), "units_read_before": sorted(read), "named_and_read": sorted(said & read), "named_but_not_read": sorted(said - read), "read_but_not_named": sorted(read - said)}
    ok = bool(part) and all(r["named_and_read"] for r in rows.values() if r["units_read_before"])
    return {"part_present": bool(part), "part_chars": len(part), "collections": rows, "recorded": ok, "part": part[:4000],
            "reviewer_rule": "a unit is ASSESSED when the part says what it does and judges, with a reason, whether it fits at least one of: this robot, these observations, this program interface"}


def d3(all_saves):
    acc = [s for s in all_saves if s["accepted"]]
    part = knowledge_part(acc[0]["note"]) if acc else ""
    words = sorted(k for k, rx in DECISION.items() if re.search(rx, part, re.I))
    later = [{"version": s["version"], "comes_back_to_the_decision": bool(re.search(r"KNOWLEDGE|\bdecision\b", s["note"]))} for s in acc[1:]]
    return {"stated": bool(words), "decision_words": words, "later_versions": later, "reconsidered_in_every_later_note": all(x["comes_back_to_the_decision"] for x in later),
            "reviewer_rule": "the reviewer reads the part and classifies the decision as adapt, combine, write own or unclear; the words found here only point at it"}


def library_trace(versions, sources, acc):
    """Per saved version and library program: a library("<id>") call written in the code, functions copied from the program's
    source (m10_ho.reuse_trace, the S2 closure's measure), and whether the source file was opened before the save."""
    import m10_ho as HO
    rows = []
    for v in versions:
        called = set(LIBRARY_CALL.findall(v["code"]))
        for pid, src in sources.items():
            try:
                copied = [c["stored"] for c in HO.reuse_trace(v["code"], {pid: src})["copied"]]
            except SyntaxError:
                copied = []
            if pid in called or copied:
                rows.append({"version": v["version"], "id": pid, "called": pid in called, "copied_functions": copied,
                             "source_opened_before_save": _before(acc["files"].get(f"library/{pid}/source.py"), v["turn"])})
    return rows


def d5(arm, transcript, acc, cols, all_saves):
    a = [r for r in transcript if r.get("kind") == "assistant"]
    first = next((s["turn"] for s in all_saves if s["accepted"]), None)
    know = set().union(*({c["index"], *c["entries"]} for c in cols.values())) if cols else set()
    reading = sorted({c["turn"] for c in acc["calls"] if c["turn"] is not None and set(c["opened"]) & know})
    return {"requests": len(a), "usd": round(sum(r.get("cost_usd") or 0 for r in a), 4), "first_version_request": first,
            "usd_before_the_first_version": round(sum(r.get("cost_usd") or 0 for r in a if first is None or r["turn"] < first), 4),
            "requests_that_read_knowledge": reading, "versions": sum(s["accepted"] for s in all_saves),
            "e2_same_arm_for_reference": E2_REFERENCE.get(arm), "note": "descriptive; one session per arm, and E2 is another session, not a control"}


def report(arm, files, log, transcript, versions=(), library_sources=None, shelf_rows=(), submitted=None):
    """D1 to D5 and the grades of protocol 4 for one arm, kept apart. versions: [{"version", "turn", "code"}] of the accepted
    saves; shelf_rows: m10_mw2_provenance.adaptation's rows (arm B). M4, M5 and B1 to B3 are that module's and the protocol's:
    they are read beside this report, never from it."""
    cols, acc, sv = collections(files), opened(log, transcript), saves(transcript)
    ok = [s for s in sv if s["accepted"]]
    first = ok[0] if ok else None
    D1, D2, D3 = d1(cols, acc, first and first["turn"]), d2(cols, acc, first), d3(sv)
    lib = library_trace(list(versions), library_sources or {}, acc)
    dist = [r for r in shelf_rows if r.get("distinctive")]
    D4 = {"library": lib, "shelf_distinctive": [{k: r[k] for k in ("element", "kind", "version", "shelf_files")} for r in dist],
          "versions_with_a_trace": sorted({r["version"] for r in lib} | {r["version"] for r in dist}),
          "in_submitted_version": submitted is not None and submitted in ({r["version"] for r in lib} | {r["version"] for r in dist})}
    every = bool(D1) and all(c["grade"] == "investigated before the first version" for c in D1.values())
    none = all(c["grade"] in ("not opened", "index only") for c in D1.values()) and not D2["part_present"]
    compliance = "compliant" if every and D2["recorded"] and D3["stated"] else "non-compliant" if none else "partial"
    return {"arm": arm, "D1_investigation": D1, "D2_relevance_assessment": D2, "D3_adaptation_decision": D3, "D4_traceable_contribution": D4,
            "D5_efficiency": d5(arm, transcript, acc, cols, sv),
            "access_cross_check": {k: acc[k] for k in ("calls_without_access_record", "log_rows_not_in_transcript", "named_in_code_but_not_logged")},
            "grades": {"discovery_compliance": compliance,
                       "informed_non_reuse_candidate": compliance != "non-compliant" and D3["decision_words"] == ["write own"] and not D4["versions_with_a_trace"],
                       "reuse_traceable": bool(D4["versions_with_a_trace"]),
                       "functional_contribution": "not graded here: M4 and M5 of the version holding the trace (m10_mw2_provenance.execution, progress, m5) and the grade table of E2 amendment 1",
                       "preliminary_benefit": "not graded here: B1 to B3 between the arms, only when arm A ran"},
            "limits": ["reading is not reuse: D1 and D2 show investigation and a record of it, nothing about the program",
                       "D2 and D3 are the agent's own statements; the mechanical parts say that something was written, the reviewer says what",
                       "a trace (D4) shows where code came from relative to this session's files, not that it ran or helped",
                       "the access log is a record, not a boundary (m10_mw2_toolhost)"]}


# ------------------------------------------------------------------ the frozen decision rule for arm A (protocol 5)
def decision(run=None, log=None, files=None):
    """RUN_A when arm B's session is valid and its access log shows the external shelf investigated at any time in the session
    (the shelf's index and at least one of its other files opened), whatever arm B then decided, wrote or scored.
    STOP_NONCOMPLIANT when the session is valid and the log shows less (nothing, or the index only) and nothing says the log is
    incomplete. STOP_REVIEW when the session is not valid, its accounts do not reconcile, or the log shows less than
    investigation while it is incomplete (a call without an access record, or a shelf path written in the code and not logged).
    Arguments are for the tests; by default arm B's own paths."""
    import m10_mw3 as X
    p = X.paths("B")
    run, log, files = Path(run or p["run"]), Path(log or p["access_log"]), Path(files or p["evidence"] / "files.json")
    if not (run / "run_record.json").exists():
        return {"decision": NOT_RUN, "why": "no run record of arm B"}
    rec = json.loads((run / "run_record.json").read_text())
    s = (rec.get("sessions") or {}).get("acquire_B") or {}
    if rec.get("end") != "complete" or s.get("valid") is not True or (s.get("reconciliation") or {}).get("ok") is not True:
        return {"decision": STOP_REVIEW, "why": f"arm B's session is not a valid, reconciled, complete run (run end {rec.get('end')!r}, session end {s.get('end')!r}, valid {s.get('valid')!r})"}
    transcript = jl(run / "acquire_B" / "transcript.jsonl")
    cols, acc = collections(json.loads(files.read_text())["files"]), opened(jl(log), transcript)
    if EXTERNAL not in cols:
        return {"decision": STOP_REVIEW, "why": "arm B's file list holds no external collection"}
    first = next((x["turn"] for x in saves(transcript) if x["accepted"]), None)
    g = d1({EXTERNAL: cols[EXTERNAL]}, acc, first)[EXTERNAL]
    if g["grade"] in ("investigated before the first version", "investigated late"):
        return {"decision": RUN_A, "why": f"external shelf: {g['grade']} ({g['entries_opened']} entries opened)", "d1_external": g}
    gaps = acc["calls_without_access_record"] or [x for x in acc["named_in_code_but_not_logged"] if x.startswith(EXTERNAL + "/")]
    if gaps:
        return {"decision": STOP_REVIEW, "why": f"external shelf: {g['grade']} by the log, and the log is incomplete ({gaps[:4]})", "d1_external": g}
    return {"decision": STOP_NONCOMPLIANT, "why": f"external shelf: {g['grade']}", "d1_external": g}


def session_report(arm):
    """report() from one finished E3 arm's own records (run folder, access log, agent folder, library sources)."""
    import m10_mw3 as X
    p = X.paths(arm)
    d = p["run"] / f"acquire_{arm}"
    transcript, files = jl(d / "transcript.jsonl"), json.loads((p["evidence"] / "files.json").read_text())["files"]
    ok = [s for s in saves(transcript) if s["accepted"]]
    versions = [{"version": s["version"], "turn": s["turn"], "code": (d / "programs" / f"v{s['version']}.py").read_text()} for s in ok]
    src = {q.parent.name: q.read_text() for q in sorted((p["evidence"] / "library").glob("*/source.py"))}
    named = [r for r in transcript if r.get("kind") == "agent_named_version"]
    rows = []
    if arm == "B" and PV.TOKENS.exists():                           # M3's rule, unchanged: the frozen shelf-only tokens, arm A's versions when arm A ran
        other = X.paths("A")["run"] / "acquire_A"
        va = [{"version": s["version"], "turn": s["turn"], "code": (other / "programs" / f"v{s['version']}.py").read_text()} for s in saves(jl(other / "transcript.jsonl")) if s["accepted"]]
        shelf = {f["path"][len(EXTERNAL) + 1:] for f in files if f["path"].startswith(EXTERNAL + "/")}
        rows = PV.adaptation(versions, va, json.loads(PV.TOKENS.read_text()), PV.access(jl(p["access_log"]), transcript, shelf))
    return report(arm, files, jl(p["access_log"]), transcript, versions, src, rows, submitted=(named[-1].get("version") if named else None))


if __name__ == "__main__":
    cmd, a = (sys.argv[1:] or [""])[0], (sys.argv[2:] or [""])[0]
    r = decision() if cmd == "decision" else session_report(a) if cmd == "report" and a in ("A", "B") else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
