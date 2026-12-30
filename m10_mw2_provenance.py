#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse: post-session PROVENANCE ANALYSIS (TRUSTED SIDE, CPU, after E2). Turn 101; tested on
constructed sessions only. Design: docs/scale001/m10/external_skills/EXTERNAL_SKILL_EXPERIMENT.md section 5.

Three levels, reported separately; a level never stands in for the next.
  1 ACCESS       which shelf files the arm-B agent opened, in which request, from two sources: the tool host's access log
                 (m10_mw2_toolhost) and the paths written in the journaled run_python code. Disagreements are listed.
  2 ADAPTATION   distinctive: a shelf-only token (tokens(), frozen before E2) or a copied function body (m10_ho.reuse_trace,
                 the S2 closure's measure) in a saved version, whose source file was opened before that version was saved, and
                 which no arm-A version contains. Everything weaker is listed apart as a CANDIDATE for conceptual adaptation
                 (files opened before a version; the agent's own statements); this module does not judge those.
  3 EXECUTION    whether the version holding the element produced robot actions in scored episodes, from the trusted
                 continuation records. This is version-level: no record says which line of a program ran.
No causal claim is made here: nothing in this module compares the two arms' outcomes. Arm A's programs are used only to discard
tokens and function bodies that appear without the shelf.

  .venv/bin/python m10_mw2_provenance.py tokens             the frozen shelf-only token list (written outside the repository)"""
import hashlib
import posixpath
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_mw2_panel as MP  # noqa: E402
import m10_mw2_shelf as SH  # noqa: E402

TOKENS = MP.DATA / "provenance/shelf_tokens.json"                  # trusted side, outside the repository (it lists upstream identifiers)
TOKENS_RECORD = MP.DOCS / "shelf_tokens_record.json"               # committed: rule, count and hash only
PREFIX = f"/evidence/{MP.SHELF_DIR}/"
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{5,}")
NUMBER = re.compile(r"(?<![\w.])\d+\.\d{3,}(?![\w.])")
PATH = re.compile(r"/evidence/[A-Za-z0-9_./\-]+")
TEXT = (".py", ".md", ".yaml", ".yml", ".json", ".txt", ".sh", "")


def _distinct(tok):
    """An identifier that is not an ordinary word: it has an underscore or a digit inside, or mixed case."""
    return "_" in tok.strip("_") or any(c.isdigit() for c in tok) or (tok != tok.lower() and tok != tok.upper() and not tok.istitle())


def file_tokens(text):
    return {t for t in IDENT.findall(text) if _distinct(t)} | set(NUMBER.findall(text))


def tokens(shelf=None, other_texts=()):
    """{token: [shelf paths]} for tokens found in shelf text files and in none of other_texts (everything else the agent can
    see: instructions, internal library sources, evidence text). Mechanical: no token is chosen by a person."""
    shelf = Path(shelf or MP.SHELF) / SH.UPSTREAM_DIR
    seen = set().union(*(file_tokens(t) for t in other_texts)) if other_texts else set()
    out = {}
    for p in sorted(shelf.rglob("*")):
        if p.is_file() and p.suffix in TEXT:
            for t in file_tokens(p.read_text(errors="replace")) - seen:
                out.setdefault(t, []).append(str(p.relative_to(shelf)))
    return out


def internal_texts():
    """What both arms can read apart from the shelf, as far as it exists before E1: both instruction texts without the external
    paragraph and the internal library's sources and records."""
    import m10_mw2 as M
    import m10_ts2_panel as P
    lib, usable, other = P.library_entries()
    return [M.prompt("A")] + [lib.read_source(r["id"], "acquisition_reference") for r in usable] + [json.dumps(usable + other)]


def freeze_tokens():
    if TOKENS.exists():
        raise SystemExit(f"{TOKENS} exists; the token list is frozen once")
    t = tokens(other_texts=internal_texts())
    TOKENS.parent.mkdir(parents=True, exist_ok=True)
    TOKENS.write_text(json.dumps(t, indent=0, sort_keys=True) + "\n")
    rec = {"rule": "identifiers of 6+ characters with an underscore, a digit or mixed case, and decimal numbers with 3+ decimals, found in a shelf text file and in "
                   "none of: the arm-A instruction text, the internal library sources, the library index",
           "tokens": len(t), "sha256": hashlib.sha256(TOKENS.read_bytes()).hexdigest(), "shelf_tree_sha256": SH.tree_sha256(MP.SHELF), "file": "outside the repository (trusted side)"}
    TOKENS_RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ------------------------------------------------------------------ level 1: access
def code_calls(transcript):
    """[(turn, tool name, input)] of every tool call in the session transcript, in order."""
    return [(r.get("turn"), c["name"], c.get("input") or {}) for r in transcript if r.get("kind") == "assistant" for c in r.get("tool_calls") or []]


def norm(p):
    """A logged POSIX path in the one form the shelf's paths are compared in (turn 105): /evidence/external/./a//b and
    /evidence/x/../external/a/b are the file /evidence/external/a/b."""
    return "/" + posixpath.normpath(p).lstrip("/") if p.startswith("/") else p


def access(log, transcript, shelf_paths):
    """log: rows of the access log; shelf_paths: the shelf's own paths (index.json and the upstream files). Returns per file the
    first request (turn) that opened it, and the two cross-checks.
    Turn 105: log rows are matched to the transcript's run_python calls IN ORDER (each row takes the next call with its code
    hash), so a cell submitted again later keeps the turn of the call that made each row; and logged paths are normalised.
    LIMITS of the log (a Python audit hook in the analysis sandbox; a record, not a boundary): it holds open() calls made by
    Python code with a str path beginning /evidence; it does not hold bytes paths, relative paths or reads by native code
    (cv2.imread), and it says which request opened a file, not which saved program version was written from it."""
    calls = [(t, hashlib.sha256((i.get("code") or "").encode()).hexdigest()) for t, n, i in code_calls(transcript) if n == "run_python"]
    named = {norm(p)[len(PREFIX):] for t, n, i in code_calls(transcript) if n == "run_python" for p in PATH.findall(i.get("code") or "") if norm(p).startswith(PREFIX)}
    files, unknown, unmatched, at = {}, set(), 0, 0
    for row in log:
        j = next((k for k in range(at, len(calls)) if calls[k][1] == row["code_sha256"]), None)
        turn, at = (None, at) if j is None else (calls[j][0], j + 1)
        unmatched += turn is None
        for p in map(norm, row.get("opened") or []):
            if not p.startswith(PREFIX):
                continue
            rel = p[len(PREFIX):]
            if rel not in shelf_paths:
                unknown.add(rel)                                  # an open() of a path the shelf does not hold (it failed)
                continue
            f = files.setdefault(rel, {"first_call": row["n"], "first_turn": turn, "first_t_wall": row["t_wall"], "opens": 0})
            f["opens"] += 1
    return {"files_opened": files, "count": len(files), "index_opened": "index.json" in files,
            "calls_without_access_record": [r["n"] for r in log if r.get("opened") is None],
            "log_rows_not_in_transcript": unmatched, "opened_but_not_on_shelf": sorted(unknown),
            "named_in_code_but_not_logged": sorted(x for x in named if x in shelf_paths and x not in files),
            "logged_but_not_named_in_code": sorted(x for x in files if x not in named)}


# ------------------------------------------------------------------ level 2: traceable adaptation
def adaptation(versions_b, versions_a, tok, acc, shelf_sources=None):
    """versions_*: [{"version", "turn", "code"}] in save order. tok: the frozen {token: [shelf paths]}. acc: access(...).
    A token is DISTINCTIVE evidence in a version when it is in that version, in no arm-A version, and one of its shelf files was
    opened in a request before the version's save. Copied function bodies are treated the same way."""
    import m10_ho as HO
    up = SH.UPSTREAM_DIR + "/"
    first_turn = {k[len(up):]: v["first_turn"] for k, v in acc["files_opened"].items() if k.startswith(up)}   # by upstream path, as in tok
    a_tokens = set().union(*(file_tokens(v["code"]) for v in versions_a)) if versions_a else set()
    rows, seen = [], set()
    for v in versions_b:
        mine = file_tokens(v["code"])
        for t in sorted(mine & set(tok)):
            read = [f for f in tok[t] if first_turn.get(f) is not None and v["turn"] is not None and first_turn[f] < v["turn"]]
            rows.append({"element": t, "kind": "token", "version": v["version"], "first_version": t not in seen, "shelf_files": tok[t], "opened_before_save": read,
                         "in_arm_A": t in a_tokens, "distinctive": bool(read) and t not in a_tokens})
            seen.add(t)
        for path, src in (shelf_sources or {}).items():
            try:
                tr = HO.reuse_trace(v["code"], {path: src})
            except SyntaxError:
                continue                                          # a shelf file that is not parseable Python has no function bodies to compare
            in_a = any(_copied(HO, a["code"], path, src) for a in versions_a)
            for c in tr["copied"]:
                read = first_turn.get(path) is not None and v["turn"] is not None and first_turn[path] < v["turn"]
                rows.append({"element": c["stored"], "kind": "copied_function", "version": v["version"], "as": c["as"], "shelf_files": [path],
                             "opened_before_save": [path] if read else [], "in_arm_A": in_a, "distinctive": read and not in_a})
    return rows


def _copied(HO, code, path, src):
    try:
        return bool(HO.reuse_trace(code, {path: src})["copied"])
    except SyntaxError:
        return False


def conceptual_candidates(versions_b, acc, transcript):
    """NOT a finding: what a reviewer needs to judge conceptual adaptation by the rule written before E2. Per version, the shelf
    files opened in earlier requests; and every statement of the agent (save note, submit summary, reply text) that names the
    external material."""
    per = {v["version"]: sorted(k for k, f in acc["files_opened"].items() if f["first_turn"] is not None and v["turn"] is not None and f["first_turn"] < v["turn"]) for v in versions_b}
    said = []
    for r in transcript:
        if r.get("kind") != "assistant":
            continue
        texts = [str(x) for x in r.get("text") or []] + [str((c.get("input") or {}).get(k, "")) for c in r.get("tool_calls") or [] for k in ("note", "summary")]
        said += [{"turn": r.get("turn"), "text": t[:600]} for t in texts if re.search(r"external|unitree|shelf|skill collection", t, re.I)]
    return {"files_opened_before_version": per, "agent_statements": said,
            "note": "exclusive external origin is not established for anything listed here; pretrained knowledge and the internal library are alternative origins"}


# ------------------------------------------------------------------ level 3: executed contribution (version level)
def execution(trusted):
    """trusted: {version: continuation_trusted.json content}. Per version: in how many scored situations the program moved the
    robot, its steps, and the official outcomes and pairs."""
    out = {}
    for v, t in trusted.items():
        rec, pairs = t.get("records") or {}, ((t.get("totals") or {}).get("pairs") or {})
        moved = sorted(k for k, r in rec.items() if (r["calls"].get("physical", 0) + r["calls"].get("partial", 0)) > 0)
        out[v] = {"scored_situations": len(rec), "moved_the_robot_in": moved, "steps_under_program": sum(r["steps_under_program"] or 0 for r in rec.values()),
                  "official_success": sorted(k for k, r in rec.items() if r["success"]), "pairs": {k: p["paired"] for k, p in pairs.items()}, "complete": not t.get("missing") and t.get("rc") == 0}
    return out


def report(acc, rows, cand, ex, submitted=None):
    """The grades of EXTERNAL_SKILL_EXPERIMENT.md section 5.3, kept apart."""
    dist = [r for r in rows if r["distinctive"]]
    ran = lambda v: bool((ex.get(v) or {}).get("moved_the_robot_in"))  # noqa: E731
    return {"level_1_access": {"files_opened": acc["count"], "index_opened": acc["index_opened"], "cross_check": {k: acc[k] for k in (
                "calls_without_access_record", "log_rows_not_in_transcript", "named_in_code_but_not_logged", "logged_but_not_named_in_code", "opened_but_not_on_shelf")}},
            "level_2_distinctive": [{k: r[k] for k in ("element", "kind", "version", "shelf_files", "opened_before_save")} for r in dist],
            "level_2_not_distinctive": {"in_arm_A_too": sorted({r["element"] for r in rows if r["in_arm_A"]}),
                                        "source_not_opened_before_save": sorted({r["element"] for r in rows if not r["opened_before_save"] and not r["in_arm_A"]})},
            "level_2_conceptual_candidates_for_review": cand,
            "level_3_executed": [{"element": r["element"], "version": r["version"], "version_moved_the_robot": ran(r["version"]), "in_submitted_version": r["version"] == submitted} for r in dist],
            "grades": {"accessed": acc["count"] > 0, "present": bool(dist), "contributed": any(ran(r["version"]) and r["version"] == submitted for r in dist)},
            "limits": ["file access is not reuse", "execution is established for a version, not for a line of it",
                       "a shelf-only token shows origin only relative to the files of this session; it cannot exclude pretrained knowledge for common identifiers",
                       "no causal claim: nothing here compares the arms' outcomes"]}


# ------------------------------------------------------------------ M5: task-relevant physical progress (user turn 102)
def progress(run_dir, items=None):
    """Per scored situation of one launch folder: for each program call that moved the robot, the door angle when the call
    took control, the largest angle while it held control, and the gain. Existing trusted records only: the privileged rows,
    the episode record's invocations, E0's door found by name and E0's MOVE_RAD ('the door moved'). Version-level like level 3:
    nothing says which line of the program acted."""
    import m10_mw_e0 as E
    import m10_ts2_score as SC
    import m10_ts_s1 as TS
    run_dir, out = Path(run_dir), {}
    with MP.task():
        for s in SC._jsonl(run_dir / "record/episodes.jsonl"):
            hdr, rows = TS.priv(run_dir, s["seed"], s["episode"])
            d, why = E.door(hdr) if hdr else (None, "no privileged record")
            if d is None:
                out[s["plan"]["situation"]] = {"measurable": False, "why": why, "calls": [], "progress_under_program": False}
                continue
            q = {k: E.door_angle(r, d) for k, r in rows.items()}
            calls = []
            for c in s["capability"]["invocations"]:
                if c.get("kind") in (None, SC.CR.OBSERVATION) or not c.get("steps"):
                    continue
                a, b = c["end_step"] - c["steps"], c["end_step"]
                held = [q[k] for k in range(a, b + 1) if q.get(k) is not None]
                gain = None if q.get(a) is None or not held else max(held) - q[a]
                calls.append({"start_step": a, "end_step": b, "angle_at_start": q.get(a), "largest_angle_under_program": max(held) if held else None,
                              "gain_rad": gain, "progress": gain is not None and gain >= E.MOVE_RAD})
            every = [x for x in q.values() if x is not None]
            out[s["plan"]["situation"]] = {"measurable": True, "calls": calls, "progress_under_program": any(c["progress"] for c in calls),
                                           "largest_angle_in_episode": max(every) if every else None, "threshold_rad": d["threshold"], "move_rad": E.MOVE_RAD}
    return out


def m5(prog, baseline=None):
    """M5 for one version (prog = progress() of its scored launch): met when in at least one scored situation the door angle rose
    by MOVE_RAD or more while a call of the program held control. baseline = progress() of the matched-baseline launch (E1):
    the same situations' largest angle under pi0.5 alone, reported beside it and not part of the criterion."""
    hit = sorted(k for k, r in prog.items() if r["progress_under_program"])
    return {"met": bool(hit), "situations": hit, "not_measurable": sorted(k for k, r in prog.items() if not r["measurable"]),
            "largest_angle": {k: {"version": r.get("largest_angle_in_episode"), "matched_baseline": (baseline or {}).get(k, {}).get("largest_angle_in_episode")} for k, r in prog.items()},
            "limits": ["motion of the door while the program held control; not proof that the door moved because of any one element of the program",
                       "says nothing about where the program's content came from: read with levels 1 to 3, never in their place",
                       "the matched baseline is one stochastic run; a larger angle than the baseline's is descriptive"]}


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    print(json.dumps(freeze_tokens(), indent=1) if cmd == "tokens" else __doc__)
