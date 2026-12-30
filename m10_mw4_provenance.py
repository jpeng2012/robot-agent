#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse, stage E4: ABSTRACTION AND GROUNDING ANALYSIS (TRUSTED SIDE, CPU, after the session).
Turn 113; tested on constructed sessions and on the reference set. Protocol (frozen):
docs/scale001/m10/external_skills/e4/E4_PROTOCOL.md sections 4 to 6.

A small extension of m10_mw3_provenance and m10_mw2_provenance (both unchanged; D1 to D5 and M1 to M5 stay theirs):
  reference_check   the class of every frozen principle (common / not found / process), computed from the committed reference
                    set: the programs and statements of the four earlier sessions, shelf-free ones apart
  transfer_events   every place the session put a transfer note on record, with its request: a run_python call whose RECORDED
                    RESULT shows the heading (code that holds a note and printed none is listed apart by not_emitted), and
                    the note of an accepted save
  parts             which of the four labelled parts an event holds and which /evidence files it names
  citations         the files of the agent folder an event's text names, resolved to one file each or listed as ambiguous
  pointers          per frozen principle: the events and saved versions whose text matches its patterns. A pointer for the
                    reviewer, never a grade
  chronology        the evidence order for one reviewer claim (principle, note event, version): the source THE NOTE CITES
                    opened, then the note on record, then the version saved, by request number
  score_evidence    the trusted score record and door progress of each scored version (m10_mw2_provenance.execution,
                    progress and m5, unchanged), tied to the version by the session's own score list
  report            T1 to T5 laid out apart, mechanical parts filled, reviewer parts named
Turn 114 (three corrections after the audits of 44bd28a, e4/E4_PROVENANCE_CORRECTIONS.md; no frozen definition changed):
the order uses the cited source and the emitted note; the frozen class of a listed principle cannot be replaced by a reviewer's
label, an unlisted principle is a novel observation reported apart and never distinct by this report, and a process principle
has no T3 to T5; session_report reads the score evidence itself, and missing evidence is 'unknown', not 'no'.
Turn 115 (two more, same record): the ordered procedure O1 needs the reviewer's explicit statement that the program performs
P1 before P2; a missing episode journal or door record makes physical progress and T5 unknown and leaves T4 as it is.
Reading is D1 and nothing more. A stated principle is T1 and nothing more: it is not adaptation and not execution.

  .venv/bin/python m10_mw4_provenance.py reference | report     (prints to stdout)"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_mw2_provenance as PV  # noqa: E402
import m10_mw3_provenance as PV3  # noqa: E402

DOCS = PV.MP.DOCS.parent / "e4"
PRINCIPLES, REFERENCE = DOCS / "E4_PRINCIPLES.json", DOCS / "reference_set.json"
HEADING = "TRANSFER NOTE"
PARTS = ("PRINCIPLE", "SOURCE-SPECIFIC", "MAPPING", "EVIDENCE")
ORDERED, SAME, LATE, NO_SOURCE, NO_NOTE, UNSURE = ("ordered", "note and implementation in the same request", "note after the implementation",
                                                   "source not opened before the note", "no note on record", "not established: the access log is incomplete")
NO_CITATION, AMBIGUOUS = "the note cites no source of the principle", "not established: the note's source citation is ambiguous"
EMITTED = re.compile(rf"(?m)^[^A-Za-z0-9\n]*{HEADING}")           # the heading at the start of a line of the recorded result
NAMED = re.compile(r"[A-Za-z0-9_./\-]*[A-Za-z0-9_\-]\.[A-Za-z][A-Za-z0-9]{0,5}\b")          # a file name or path written in a note
UNKNOWN, NOT_SHOWN, NOT_APPLICABLE = "unknown", "not established", "not applicable"


def _text(s):
    return "\n".join(str(v) for x in s["statements"] for k, v in x.items() if k != "request")


def reference_check(principles=None, reference=None):
    """{principle id: {"class", "programs": {session: matches}, "statements": {session: matches}}} from the committed files.
    common: the reference pattern matches a program of a shelf-free session. not found: it matches no program of any session
    and no statement of a shelf-free session. process: the list says so (no code pattern). Anything else is 'named only':
    reported with where it was named, and treated as common."""
    pr = principles or json.loads(PRINCIPLES.read_text())["principles"]
    ref = reference or json.loads(REFERENCE.read_text())
    out = {}
    for p in pr:
        rx = re.compile(p["reference_pattern"], re.I)
        code = {s["id"]: sum(len(rx.findall((ROOT / q["path"]).read_text())) for q in s["programs"]) for s in ref["sessions"]}
        said = {s["id"]: len(rx.findall(_text(s))) for s in ref["sessions"]}
        free = {s["id"] for s in ref["sessions"] if s["shelf_free"]}
        cls = ("process" if p.get("code_pattern") is None else "common" if any(code[k] for k in free) else
               "not found" if not any(code.values()) and not any(said[k] for k in free) else "named only")
        out[p["id"]] = {"class": cls, "programs": code, "statements": said, "named_after_shelf_access_in": sorted(k for k in said if said[k] and k not in free)}
    return out


def reference_refusals(reference=None):
    """Findings (empty when sound): every program of the reference set is the committed file with the recorded hash."""
    import hashlib
    ref = reference or json.loads(REFERENCE.read_text())
    return [f"{q['path']} is not the recorded file" for s in ref["sessions"] for q in s["programs"]
            if not (ROOT / q["path"]).exists() or hashlib.sha256((ROOT / q["path"]).read_bytes()).hexdigest() != q["sha256"]]


def _calls(transcript):
    """[(request, tool name, input, recorded result text, is_error)]: every tool call with the tool row that answered it, paired
    in order within a request as m10_mw3_provenance.saves pairs them."""
    out, pending = [], []
    for r in transcript:
        if r.get("kind") == "assistant":
            pending = [(r.get("turn"), c) for c in r.get("tool_calls") or []]
        elif r.get("kind") == "tool" and pending:
            turn, c = pending.pop(0)
            out.append((turn, c["name"], c.get("input") or {}, str(r.get("result") or ""), bool(r.get("is_error"))))
    return out


def transfer_events(transcript):
    """[{"k", "request", "where", "version", "text"}] in session order: every run_python call whose RECORDED RESULT shows the
    heading at the start of a line (the note was emitted; the event's text is the result from there on), and every accepted
    save's note that holds it. Code that holds a note and printed none (commented out, in a branch that did not run, lost to
    an error before the print, or cut off by the result limit) is no event: not_emitted lists it."""
    out = []
    for turn, name, i, res, err in _calls(transcript):
        m = EMITTED.search(res) if name == "run_python" else None
        if m:
            out.append({"request": turn, "where": "run_python", "version": None, "text": res[m.start():], "call_error": err})
    for s in PV3.saves(transcript):
        if s["accepted"] and HEADING in s["note"]:
            out.append({"request": s["turn"], "where": "note", "version": s["version"], "text": s["note"]})
    out.sort(key=lambda e: (e["request"] is None, e["request"] or 0, e["where"] == "note"))
    return [{"k": k, **e} for k, e in enumerate(out)]


def not_emitted(transcript):
    """run_python calls whose code holds the heading and whose recorded result does not show it as a heading: not a note on
    record. Listed for the reviewer, never an event."""
    return [{"request": t, "is_error": err, "heading_elsewhere_in_result": HEADING in res} for t, name, i, res, err in _calls(transcript)
            if name == "run_python" and HEADING in (i.get("code") or "") and not EMITTED.search(res)]


def parts(text):
    """The four labelled parts found after the heading and the /evidence files the text names."""
    t = text[text.find(HEADING):] if HEADING in text else ""
    return {"labelled": [p for p in PARTS if re.search(rf"\b{re.escape(p)}\b", t)], "complete": all(re.search(rf"\b{re.escape(p)}\b", t) for p in PARTS),
            "files_named": sorted({PV.norm(x)[len("/evidence/"):] for x in PV.PATH.findall(t)}), "chars": len(t)}


def citations(text, files):
    """Which files of the agent folder an event's text names. A name counts when, normalised as the access log's paths are, it
    is a file's path (with or without /evidence/) or ends exactly one file's path at a directory boundary. A name that ends
    several files' paths (a bare 'lessons.md') is ambiguous and cites nothing. Mechanical: spelling only, no meaning."""
    t, files = text[text.find(HEADING):] if HEADING in text else "", set(files)
    cited, unclear = set(), {}
    for raw in set(PV.PATH.findall(t)) | set(NAMED.findall(t)):
        n = PV.norm(raw) if raw.startswith("/") else PV.norm("/" + raw)
        n = n[len("/evidence/"):] if n.startswith("/evidence/") else n.lstrip("/")
        hit = [n] if n in files else sorted(f for f in files if f.endswith("/" + n))
        if len(hit) == 1:
            cited.add(hit[0])
        elif hit:
            unclear[n] = hit
    return {"cited": sorted(cited), "ambiguous": unclear}


def pointers(principles, events, versions):
    """Per frozen principle: events and versions whose text matches its patterns, and the first version that does. Mechanical
    and coarse (a word, not a behaviour): the reviewer reads the lines."""
    out = {}
    for p in principles:
        note_rx = re.compile(p["reference_pattern"], re.I)
        ev = [e["k"] for e in events if note_rx.search(e["text"][e["text"].find(HEADING):])]
        vs = [v["version"] for v in versions if p.get("code_pattern") and re.search(p["code_pattern"], v["code"], re.I)]
        out[p["id"]] = {"events": ev, "versions": vs, "first_version": min(vs) if vs else None}
    return out


def chronology(acc, events, versions, claim, principles=(), files=None):
    """The order of evidence for one reviewer claim {"principle", "event" (k of a transfer event, or None), "version",
    "sources" (paths under /evidence: for a principle that is not listed; a listed principle keeps its frozen sources)}:
      source   the sources of the principle that THE NOTE ITSELF CITES (citations), each with the request of its first open in
               an access-log row matched to a request. Every one of them must have been opened in a request before the note.
               Another source of the principle opened earlier and not cited is no substitute
      note     the request of the transfer event the reviewer names (an emitted note: transfer_events)
      version  the request in which the implementing version was saved
    ORDERED needs source < note < version, strictly, by request. A note that cites no source of the principle is NO_CITATION;
    one whose only candidate citation fits several files is AMBIGUOUS; neither supports T3. A note that is only in the
    implementing version's own note is SAME: written in one reply with the code, so 'before' is not shown.
    Granularity: the citation is read from the whole event (one printed result or one save note), not from one sentence of it."""
    listed = next((p for p in principles if p["id"] == claim.get("principle")), None)
    src = [s["path"] for s in listed["sources"]] if listed else list(claim.get("sources") or [])
    ev = next((e for e in events if e["k"] == claim.get("event")), None)
    cite = citations(ev["text"], set(files or ()) | set(acc["files"]) | set(src)) if ev else {"cited": [], "ambiguous": {}}
    rel = sorted(set(cite["cited"]) & set(src))
    maybe = sorted(n for n, hit in cite["ambiguous"].items() if set(hit) & set(src))
    first = {f: (acc["files"].get(f) or {}).get("first_turn") for f in rel}
    r_note = ev["request"] if ev else None
    r_src = max(first.values()) if rel and all(v is not None for v in first.values()) else None
    r_impl = next((v["turn"] for v in versions if v["version"] == claim.get("version")), None)
    if r_note is None:
        grade = NO_NOTE
    elif not rel:
        grade = AMBIGUOUS if maybe else NO_CITATION
    elif r_src is None or r_src >= r_note:
        grade = UNSURE if acc.get("calls_without_access_record") and r_src is None else NO_SOURCE
    elif r_impl is None:
        grade = "no implementing version"
    else:
        grade = ORDERED if r_note < r_impl else SAME if r_note == r_impl else LATE
    return {"principle": claim.get("principle"), "listed": listed is not None, "source_files": src, "cited_sources": rel, "cited_source_requests": first, "ambiguous_citations": maybe,
            "source_request": r_src, "note_request": r_note, "note_where": ev and ev["where"], "version": claim.get("version"), "version_request": r_impl, "order": grade}


# ------------------------------------------------------------------ trusted execution and door progress, per scored version
def score_evidence(session_dir, prefix, runs=None):
    """{"labels": {version: label}, "execution": {version: ...}, "m5": {version: ...}, "progress": {version: ...},
    "unavailable": {version: why}} from the session's own score list (ts2_record.json: version, label) and each label's launch
    folder. Readers unchanged: m10_mw2_provenance.execution (the trusted score record), progress and m5 (the trusted door
    record). A version's evidence is used only when the label is this session's label for that version, the trusted record
    carries that label and names that version's program file. Anything else is 'unavailable' with the reason, never a 'no'."""
    session_dir, runs = Path(session_dir), Path(runs or PV.MP.RUNS)
    f = session_dir / "ts2_record.json"
    out = {"labels": {}, "execution": {}, "m5": {}, "progress": {}, "unavailable": {}}
    if not f.exists():
        return {**out, "unavailable": {"session": "no score list (ts2_record.json) in the session folder"}}
    for row in json.loads(f.read_text()).get("continuation_scores") or []:
        v, label = row.get("version"), str(row.get("label"))
        d = runs / label
        t = d / "continuation_trusted.json"
        if not re.fullmatch(rf"{re.escape(prefix)}_score\d+_v{v}", label):
            why = f"label {label} is not this session's label for version {v}"
        elif not t.exists():
            why = f"no trusted score record in {label}" + (" (the folder is archived: restore it first)" if (d / "ARCHIVED.txt").exists() else "")
        else:
            rec = json.loads(t.read_text())
            why = (f"the trusted record of {label} carries the label {rec.get('label')!r}" if rec.get("label") != label else
                   f"the trusted record of {label} names the program {Path(str(rec.get('program'))).name}, not v{v}.py" if Path(str(rec.get("program"))).name != f"v{v}.py" else None)
        if why:
            out["unavailable"][v] = why
            continue
        out["labels"][v] = label
        out["execution"].update(PV.execution({v: rec}))
        try:
            prog = PV.progress(d) if (d / "record/episodes.jsonl").exists() else {}
        except (OSError, KeyError, ValueError) as e:
            out["unavailable"][f"{v}: door progress"] = f"{type(e).__name__}: {e}"[:200]
            continue
        out["progress"][v], m = prog, PV.m5(prog)
        # no rise is a finding only where the door record covers the situation: one the score record holds and the episode
        # journal does not, or a call that moved the robot without a readable angle at its start, is 'not measurable'
        gaps = (set(rec.get("records") or {}) - set(prog)) | {k for k, r in prog.items() if any(c["gain_rad"] is None for c in r["calls"]) and not r["progress_under_program"]}
        out["m5"][v] = {**m, "not_measurable": sorted(set(m["not_measurable"]) | gaps)}
        if not prog:
            out["unavailable"][f"{v}: door progress"] = f"no episode journal (record/episodes.jsonl) with episodes in {label}"
    return out


def _functional(c, t3, ex, m):
    """T4, T5 and the four things kept apart for one claim whose T3 is t3; ex and m are the version's execution and m5 rows or
    None. True / False / None: None is 'unknown' or 'not established' and the status says which. No record says which line of
    a program ran: the trusted records are per version and per program call."""
    moved = (ex or {}).get("moved_the_robot_in") or []
    if not t3:
        run = {"status": NOT_APPLICABLE, "why": "no traceable adaptation (T3) to execute"}
    elif ex is None:
        run = {"status": UNKNOWN, "why": "no trusted score record for this version"}
    elif not moved:
        run = ({"status": "not supported", "why": "the version moved the robot in no scored situation"} if ex.get("complete") is not False else
               {"status": UNKNOWN, "why": "the score record is incomplete and shows no situation in which the version moved the robot"})
    elif c.get("ran") is True:
        run = {"status": "supported", "why": "the version moved the robot in scored situations (trusted record) and the reviewer reads the named lines as having run"}
    elif c.get("ran") is False:
        run = {"status": "not supported", "why": "the reviewer reads the named lines as not having run"}
    else:
        run = {"status": NOT_SHOWN, "why": "the version moved the robot; nothing on record shows that the named lines did (robot movement of the same candidate is not that evidence)"}
    run.update(version_moved_the_robot_in=moved, granularity="version and program call (trusted record); the named lines by the reviewer's reading of the program's own reports only")
    t4 = {"supported": True, "not supported": False, NOT_APPLICABLE: False}.get(run["status"])
    hit = (m or {}).get("situations") or []
    if m is None:
        door = {"status": UNKNOWN, "why": "no trusted door record read for this version"}
    elif hit:
        door = {"status": "observed", "situations": hit}
    elif m.get("not_measurable") or set(moved) - set(m.get("largest_angle", moved)):
        door = {"status": UNKNOWN, "why": "no rise seen, and the door record does not cover every situation (not measurable, or absent for a situation in which the version moved the robot)"}
    else:
        door = {"status": "not observed"}
    door["granularity"] = "calls of the version that moved the robot (M5, unchanged); not one function of it"
    t5 = False if t4 is False or door["status"] == "not observed" else True if t4 and door["status"] == "observed" else None
    done = ({"status": UNKNOWN} if ex is None else {"status": "completed in some situations" if ex.get("official_success") else "none completed", "situations": ex.get("official_success") or [],
                                                     "pairs": ex.get("pairs") or {}, "note": "the official outcome of the whole episode, policy included; not a grade here"})
    return {"T4_execution": t4, "T5_functional_contribution": t5, "candidate_contains_adapted_mechanism": bool(t3), "execution_evidence": run,
            "physical_progress": door, "official_completion": done}


CONFIRMED, REVERSED = "P1 before P2, confirmed by the reviewer", "P2 before P1 by the reviewer's reading: not the procedure"


def _sequence(x):
    """The reviewer's statement of an order, read strictly: ["P1", "P2"] (the arc pull, then the inner-face push) confirms,
    ["P2", "P1"] is the reverse, anything else (absent, one part, another spelling, a hedge) is unknown."""
    x = [str(k) for k in x] if isinstance(x, (list, tuple)) else None
    return CONFIRMED if x == ["P1", "P2"] else REVERSED if x == ["P2", "P1"] else UNKNOWN


def _procedure(proc, rows, stated):
    """The ordered procedure (O1) per version, by the frozen rule: 'traced when a saved version implements P2 after P1 in one
    program', 'distinct when its P2 part is'. Both parts in one version do not show their order. The order is the reviewer's
    explicit statement on a claim {"principle": "O1", "version", "implementation_order": ["P1", "P2"], "order_lines": where the
    program's text shows it, "execution_order": optional}. Without a confirming statement the order is unknown and O1 is not
    traced. implementation_order is the order in the program's text; execution_order is what ran, which no record shows (the
    trusted records are per program call): it is reported apart, unknown unless the reviewer reads it from the program's own
    reports, and it is not needed for 'traced'. No control flow is analysed here."""
    out = []
    for v in sorted({r["version"] for r in rows if r["principle"] in ("P1", "P2") and r["version"] is not None} | {c.get("version") for c in stated if c.get("version") is not None}):
        has_p1 = any(r["principle"] == "P1" and r["version"] == v and r.get("lines") for r in rows)
        p2 = [r for r in rows if r["principle"] == "P2" and r["version"] == v and r["T3_traceable_adaptation"]]
        said = [c for c in stated if c.get("version") == v]
        impl = {_sequence(c.get("implementation_order")) for c in said}
        impl = impl.pop() if len(impl) == 1 else UNKNOWN            # no statement, or statements that disagree
        ran = {_sequence(c.get("execution_order")) for c in said}
        ran = ran.pop() if len(ran) == 1 else UNKNOWN
        traced = has_p1 and bool(p2) and impl == CONFIRMED
        out.append({"version": v, "P1_claim_with_lines": has_p1, "P2_traceable": bool(p2), "implementation_order": impl, "order_lines": [c.get("order_lines") for c in said if c.get("order_lines")],
                    "execution_order": ran if has_p1 and p2 else UNKNOWN, "traced": traced, "distinct": any(r["T3_kind"] == "distinct" for r in p2) if traced else None})
    return {"id": proc.get("id"), "rule": proc.get("rule"), "versions": out, "traced_in_versions": [x["version"] for x in out if x["traced"]], "distinct": any(x["distinct"] for x in out),
            "order_unknown_in_versions": [x["version"] for x in out if x["P1_claim_with_lines"] and x["P2_traceable"] and x["implementation_order"] == UNKNOWN],
            "from": "the P1 and P2 claims of one version and the reviewer's explicit statement that the program performs the arc pull before the inner-face push",
            "limits": "implementation order is the reviewer's reading of the program text; execution order is reported apart and no record establishes it"}


def report(files, log, transcript, versions=(), claims=(), library_sources=None, shelf_rows=(), submitted=None, execution=None, m5=None, evidence=None):
    """T1 to T5 for the session, kept apart, on top of E3's D1 to D5 report (unchanged). claims: the reviewer's list, one per
    principle the reviewer finds abstracted, each {"principle", "event", "version", "t1", "t2", "lines", "ran"} with t1 and t2
    the reviewer's yes/no by the frozen rules. execution and m5: m10_mw2_provenance.execution and m5 per version (session_report
    reads them; a version without a row is 'unknown').
    Classes: a listed principle has the class computed from the frozen list and reference set, whatever the claim says. A
    process principle (P6) is graded T1 and T2 only. The ordered procedure is graded through its P2 part and needs the
    reviewer's explicit statement of the order on a claim named O1 (_procedure). A principle that is not on the list is a NOVEL OBSERVATION: reported apart with the claim's own sources
    ("sources"), the class computed from its "reference_pattern", the listed principles whose patterns its note, lines or
    statement match, and the reviewer's "equivalent_to"; it never makes the mechanism 'demonstrated' in this report."""
    doc = json.loads(PRINCIPLES.read_text()) if PRINCIPLES.exists() else {}
    pr, proc = doc.get("principles") or [], doc.get("ordered_procedure") or {}
    ref = reference_check(pr) if pr and REFERENCE.exists() else {}
    base = PV3.report("B", files, log, transcript, versions, library_sources, shelf_rows, submitted)
    acc, ev = PV3.opened(log, transcript), transfer_events(transcript)
    known = {r["path"] for r in files}
    rows, novel, skipped = [], [], []
    for c in claims:
        pid, v = c.get("principle"), c.get("version")
        if proc and pid == proc.get("id"):
            skipped.append(c)                                      # not a principle claim: the reviewer's statement of the order, read below
            continue
        ch = chronology(acc, ev, list(versions), c, pr, known)
        cls = (ref.get(pid) or {}).get("class")
        row = {**ch, "class": cls, "T1_abstraction": c.get("t1"), "T2_grounding": c.get("t2")}
        if cls == "process":
            na = {"status": NOT_APPLICABLE, "why": "a process principle is graded T1 and T2 only"}
            rows.append({**row, "T3_traceable_adaptation": None, "T3_kind": None, "T4_execution": None, "T5_functional_contribution": None, "candidate_contains_adapted_mechanism": None,
                         "execution_evidence": na, "physical_progress": na, "official_completion": na})
            continue
        t3 = ch["order"] == ORDERED and bool(c.get("lines"))
        row.update(T3_traceable_adaptation=t3, lines=c.get("lines"), **_functional(c, t3, (execution or {}).get(v), (m5 or {}).get(v)),
                   T5_attribution=c.get("t5_attribution", "version-level unless the program's own step reports separate the principle's calls"))
        if ch["listed"]:
            rows.append({**row, "T3_kind": ("distinct" if cls == "not found" else "conceptual, origin not established") if t3 else None})
            continue
        e = next((x for x in ev if x["k"] == c.get("event")), None)
        own = "\n".join(str(x) for x in ((e or {}).get("text", ""), c.get("lines") or "", c.get("statement") or ""))
        like = sorted(p["id"] for p in pr if re.search(p["reference_pattern"], own, re.I) or (p.get("code_pattern") and re.search(p["code_pattern"], own, re.I)))
        pat = c.get("reference_pattern")
        computed = reference_check([{"id": "claim", "reference_pattern": pat, "code_pattern": c.get("code_pattern", pat)}])["claim"]["class"] if pat and REFERENCE.exists() else "not classified"
        said = sorted({str(c[k]) for k in ("class", "class_listed_after_the_session") if c.get(k)})
        novel.append({**row, "class": computed, "class_from": "reference_check on the claim's reference_pattern" if pat else "no reference_pattern given",
                      "class_given_by_the_reviewer_and_not_used": said, "matches_listed_principles": like, "equivalent_to": c.get("equivalent_to"),
                      "T3_kind": "novel observation; distinctness not established by this report" if t3 else None,
                      "review_needed": "read against the reference set's programs and statements and against the listed principles it matches before any claim of distinct origin"})
    o1 = _procedure(proc, rows, skipped)
    demo = [r for r in rows if r["T1_abstraction"] and r["T2_grounding"] and r["T5_functional_contribution"] and r["class"] == "not found"]
    part = [r for r in rows + novel if r["T1_abstraction"] and r["T2_grounding"]]
    return {"discovery": base, "transfer_events": [{**{k: e[k] for k in ("k", "request", "where", "version")}, **parts(e["text"]), **citations(e["text"], known)} for e in ev],
            "notes_in_code_not_emitted": not_emitted(transcript),
            "reference_classes": {k: v["class"] for k, v in ref.items()}, "pointers": pointers(pr, ev, list(versions)), "claims": rows, "novel_observations": novel,
            "ordered_procedure": o1,
            "score_evidence": {k: (evidence or {}).get(k) for k in ("labels", "unavailable")} if evidence is not None else "handed to report() by the caller",
            "mechanism": "demonstrated for a principle not found in the reference set" if demo else "partly: abstraction and grounding stated" if part else "not demonstrated",
            "mechanism_is_from": "listed principles only; novel observations are for separate review",
            "reviewer_rules": {"T1": "a transfer event states a principle from a source opened before it, without the source robot's names, tools or numbers, and separately names at least one thing that belongs to the source's robot, sensors, tools or setting",
                               "T2": "for that principle the event names the observation fields or motion primitives of THIS interface that stand for what it needs, or says that none does and why",
                               "T3": "the order is 'ordered' (the source the note cites, the emitted note, the save) and the reviewer names the program lines that implement the mapping; distinct only for a class 'not found' of the frozen list",
                               "T4": "those lines ran in a scored situation in which the program moved the robot: the trusted record shows the version moved the robot, the reviewer's 'ran' says the lines did",
                               "T5": "during calls of that version the trusted door angle rose by M5's margin in at least one situation"},
            "limits": ["a stated principle (T1) is not adaptation; a mapping (T2) is not execution",
                       "absence from the reference set supports attribution and does not exclude independent rediscovery or knowledge the model already had",
                       "T1 and T2 are one reviewer's reading of the agent's text against rules frozen beforehand",
                       "the citation is read from a whole event, by spelling: it shows which file the note names, not that the principle is in that file",
                       "execution and door progress are recorded per version and per program call; that the named lines ran is the reviewer's reading, and door progress is not attributed to one function",
                       "T4 or T5 of None means unknown or not established (see the status), not 'no'; official completion is the whole episode's outcome and no grade here",
                       "one session: a first instance, no causal claim of reuse benefit",
                       "the access log is a record, not a boundary (m10_mw2_toolhost)"]}


def session_report(claims=(), runs=None):
    """report() from the finished E4 session's own records, with the trusted score record and door progress of every scored
    version read here (score_evidence). A score folder that is absent or archived makes that version's T4 and T5 unknown."""
    import m10_mw4 as X
    p = X.paths(X.ARM)
    d = p["run"] / f"acquire_{X.ARM}"
    transcript, files = PV3.jl(d / "transcript.jsonl"), json.loads((p["evidence"] / "files.json").read_text())["files"]
    ok = [s for s in PV3.saves(transcript) if s["accepted"]]
    versions = [{"version": s["version"], "turn": s["turn"], "code": (d / "programs" / f"v{s['version']}.py").read_text()} for s in ok]
    src = {q.parent.name: q.read_text() for q in sorted((p["evidence"] / "library").glob("*/source.py"))}
    named = [r for r in transcript if r.get("kind") == "agent_named_version"]
    ref = [{"version": f"{s['id']}:{Path(q['path']).stem}", "turn": 0, "code": (ROOT / q["path"]).read_text()} for s in json.loads(REFERENCE.read_text())["sessions"] if s["shelf_free"] for q in s["programs"]]
    shelf = {f["path"][len("external") + 1:] for f in files if f["path"].startswith("external/")}
    rows = PV.adaptation(versions, ref, json.loads(PV.TOKENS.read_text()), PV.access(PV3.jl(p["access_log"]), transcript, shelf)) if PV.TOKENS.exists() else []
    se = score_evidence(d, p["label_prefix"], runs)
    for s in ok:
        if s["version"] not in se["labels"]:
            se["unavailable"].setdefault(s["version"], "this version has no score in the session's score list")
    return report(files, PV3.jl(p["access_log"]), transcript, versions, claims, src, rows, submitted=(named[-1].get("version") if named else None),
                  execution=se["execution"], m5=se["m5"], evidence=se)


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    r = {"classes": reference_check(), "files": reference_refusals()} if cmd == "reference" else session_report() if cmd == "report" else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
