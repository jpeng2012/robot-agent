#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S3 attempt 3 (turn 93): the ONE outcome validator (TRUSTED SIDE, CPU only).

Used by launch classification, recovery eligibility and final result collection (m10_ts3.classify / admitted / finish), so the
three can never disagree. It reconciles the trusted evidence of each planned episode, read from the launch folder as the recorder
stack (scale001_eval_recorder_m4 / _m10ho), the server's privileged recorder (scale001_priv_recorder_b2b) and the launcher write it:

  record/episodes.jsonl            the client's episode summary (closed_by, steps, success_signal_seen, plan, instruction, calls)
  record/events.jsonl              guard, reset, capability_start / capability_end, evaluator_start / evaluator_exit
  record/calling.jsonl             m10ho call rows: external_initiation / call_end per episode
  record/epNN_seedS/steps.jsonl    the client's step rows 0..N with terminated / truncated / is_success
  privileged/priv_<task>_seedS_epNN.jsonl   the server's rows 0..M (written and flushed BEFORE the server replies to a step)
  rt/, cap/                        runtime sidecar and program work folders (presence only: evidence that an episode started)
  eval.log, markers.txt            the evaluator's final traceback; the launcher's eval_exit marker

Episode status (S3_AMENDMENT_1.md §1-2, revision 2):
  official_success   summary terminated + success; client and server rows contiguous 0..N, success first and only at N
  official_failure   summary truncated at N = 1,200 without success; client and server rows contiguous 0..1,200, no success anywhere
  interrupted        summary "evaluator exit" before the budget, no success anywhere, client rows 0..N, server rows 0..N or 0..N+1
                     (at most the one unanswered request), N+1 < 1,200 (so N <= 1,198: the unanswered request can never be the
                     budget step), no program call open; a CANDIDATE for recovery only: the launch must also show a verified
                     transport failure (classify())
  unstarted          no artefact of the episode anywhere (summary, reset/step/capability events, call rows, step folder,
                     privileged, runtime or program files); a guard event alone is allowed (written before the reset request)
  ambiguous          anything else: missing, malformed, truncated, conflicting or misattributed evidence; fails closed
closed_by, terminated or truncated alone is never proof of an outcome.

Turn 94 (Codex re-audit of e4e7bcf; Neon N1, N2), strict evidence:
  - every flag is read by TYPE: the summary's success flag, each client row's terminated / truncated / is_success (rows 1..N)
    and each server row's is_success (rows 1..M; row 0 carries null) must be actual Booleans and present. A missing flag is
    never read as False and a string such as "false" is never read as True; either makes the episode ambiguous.
  - step indices and the summary's step count must be integers (a Boolean is not an index).
  - the reset event's plan entry must equal the planned entry, like the summary's.
  - the server's trailer, when present, must report recorder_errors 0 (an integer). It is not required: the server writes
    it only when the episode is closed (the next reset or shutdown), so a success the client received just before a
    transport failure legitimately has none (verified with the real recorder, tests/m10_ts3_record_drive.py).
  - evidence(): the sha256 of every file whose content decides outcomes, recovery eligibility or attribution; recorded at
    classification and verified again by final collection (m10_ts3.collect), which re-runs classify() itself.

Turn 95 (Codex re-audit of 33db085), one evidence snapshot:
  - Snapshot(run) reads every evidence file's bytes ONCE. Its hashes(), the classifier (launch / classify / episode_status)
    and m10_ts3's metric extraction all consume those same bytes; nothing opens an evidence file again after the snapshot was
    taken. A file changed afterwards can therefore never be used: a result is computed from the verified bytes or not at all.
  - every function that took a launch folder also takes a Snapshot (a folder is snapshotted on entry)."""
import fnmatch
import hashlib
import json
import re
from pathlib import Path

import m10_ts_s1 as TS

TASK, EPISODE_STEPS = TS.TASK, TS.EPISODE_STEPS
OFFICIAL_SUCCESS, OFFICIAL_FAILURE, INTERRUPTED, UNSTARTED, AMBIGUOUS = "official_success", "official_failure", "interrupted", "unstarted", "ambiguous"
OFFICIAL = (OFFICIAL_SUCCESS, OFFICIAL_FAILURE)
INFRA_ERRORS = ("TimeoutError", "ConnectionError", "ConnectionResetError", "ConnectionRefusedError", "BrokenPipeError", "EOFError")
TRANSPORT_FRAMES = ("lerobot/env_server/client.py", "lerobot/transport/")
UNCAUGHT_EXCEPTION_RC = 1                                      # a Python process ending in an uncaught exception exits with 1
TB_HEAD = "Traceback (most recent call last):"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")                     # progress-bar cursor controls after the traceback are not log activity
SHUTDOWN_WARNING = re.compile(r"^\[W\d{4} \d\d:\d\d:\d\d\.\d+ [\w.]+:\d+\] Warning: ")   # PyTorch's native exit warning (every S1-S3 log ends with one)
# Files whose content decides official outcomes, recovery eligibility or capability attribution (frames, videos, predicted chunks
# and the samplers' text files do not): bound by hash at classification, verified at final collection.
EVIDENCE_GLOBS = ("record/*.jsonl", "record/ep*/steps.jsonl", "record/ep*/summary.json", "privileged/*.jsonl", "rt/*.jsonl", "cap/**/*", "eval.log", "markers.txt")
EXC_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Expired|Iteration))(?::(?:\s|$)|$)")


# ------------------------------------------------------------------ strict readers (never raise on bad content)
class Snapshot:
    """One launch's evidence, read ONCE: the bytes of every EVIDENCE_GLOBS file plus the names under the folders that show an
    episode started. Hash verification, classification and metric extraction all read from it, never from the folder again."""

    def __init__(self, run):
        self.run = run = Path(run)
        files = sorted({f for g in EVIDENCE_GLOBS for f in run.glob(g) if f.is_file()})
        self.data = {str(f.relative_to(run)): f.read_bytes() for f in files}
        self.names = sorted({str(f.relative_to(run)) for g in ("record/ep*", "privileged/*", "rt/*", "cap/ep*") for f in run.glob(g)})

    def hashes(self):
        """{relative path: sha256} of exactly the bytes this snapshot holds."""
        return {k: hashlib.sha256(v).hexdigest() for k, v in self.data.items()}

    def get(self, p):
        """The snapshotted bytes of a file (absolute under the launch folder, or relative), or None when it was not there."""
        p = Path(p)
        try:
            p = p.relative_to(self.run)
        except ValueError:
            pass
        return self.data.get(str(p))

    def glob(self, pattern):
        return [self.run / n for n in self.names if fnmatch.fnmatchcase(n, pattern)]

    def jsonl(self, p):
        return parse_jsonl(self.get(p))

    def text(self, p):
        d = self.get(p)
        return None if d is None else d.decode(errors="replace")


def snapshot(run):
    return run if isinstance(run, Snapshot) else Snapshot(run)


def read_jsonl(p):
    """(rows, problem) of a file on disk; see parse_jsonl."""
    p = Path(p)
    return parse_jsonl(p.read_bytes() if p.is_file() else None)


def parse_jsonl(data):
    """(rows, problem). problem: None, "missing" (data None), or why the content cannot be trusted whole (rows parsed before it
    are returned)."""
    if data is None:
        return [], "missing"
    if not data:
        return [], None
    rows = []
    lines = data.split(b"\n")
    for k, line in enumerate(lines[:-1] if data.endswith(b"\n") else lines):
        if not line.strip():
            return rows, f"blank line {k + 1}"
        try:
            r = json.loads(line)
        except ValueError:
            return rows, f"malformed line {k + 1}"
        if not isinstance(r, dict):
            return rows, f"line {k + 1} is not an object"
        rows.append(r)
    if data and not data.endswith(b"\n"):
        return rows, "last line not terminated (writer interrupted)"
    return rows, None


def final_exception(log_path):
    """The evaluator's FINAL fatal exception: the exception line of the LAST traceback in the log (bare names included), whether
    that traceback passes through the environment-server client or transport, and whether it ends the log. None: no traceback."""
    p = Path(log_path)
    return _final_exception(p.read_text(errors="replace") if p.is_file() else None)


def _final_exception(text):
    if text is None:
        return None
    text = text.replace("\r", "\n")
    i = text.rfind(TB_HEAD)
    if i < 0:
        return None
    tail = text[i + len(TB_HEAD):].split("\n")
    frames = [x for x in tail if x.startswith("  File ")]
    k = next((j for j, x in enumerate(tail) if x.strip() and not x[0].isspace()), None)
    line = tail[k] if k is not None else ""
    m = EXC_LINE.match(line)
    return {"type": m.group(1).rsplit(".", 1)[-1] if m else "unknown", "line": line[:300],
            "transport": any(f in x for x in frames for f in TRANSPORT_FRAMES),
            "ends_log": k is not None and not any(ANSI.sub("", x).strip() and not SHUTDOWN_WARNING.match(ANSI.sub("", x).strip()) for x in tail[k + 1:])}


def eval_exit_marker(run):
    """The launcher's eval_exit marker values (run_ts3r3.sh captures the evaluator's own status)."""
    text = snapshot(run).text("markers.txt")
    return [x.split("eval_exit=", 1)[1].strip() for x in text.splitlines() if "eval_exit=" in x] if text is not None else []


def load(run):
    snap = snapshot(run)
    f = {k: snap.jsonl(f"record/{k}.jsonl") for k in ("episodes", "events", "calling")}
    return {"run": snap.run, "snapshot": snap, **{k: v[0] for k, v in f.items()}, "problems": {k: v[1] for k, v in f.items() if v[1] not in (None, "missing")}}


def evidence(run):
    """{relative path: sha256} of the launch's evidence files (EVIDENCE_GLOBS), as they are now (or as a Snapshot holds them)."""
    return snapshot(run).hashes()


# ------------------------------------------------------------------ one episode
def _flags(r):
    """(terminated, truncated, is_success) as the row states them, or None unless all three are present, actual Booleans."""
    v = tuple(r.get(k) for k in ("terminated", "truncated", "is_success"))
    return v if all(type(x) is bool for x in v) else None


def _index(rows):
    """True when the rows' step fields are exactly the integers 0..len-1 (a Boolean or a float is not a step index)."""
    return all(type(r.get("step")) is int for r in rows) and [r.get("step") for r in rows] == list(range(len(rows)))


def _started(run, i, seed, L):
    """Every artefact that shows episode i (or seed) began, by source (names as the snapshot listed them)."""
    run = L["snapshot"]
    ev = [e.get("kind") for e in L["events"] if e.get("episode") == i and e.get("kind") != "guard"]
    files = {"step folder": sorted(run.glob(f"record/ep{i:02d}_*")), "privileged": sorted(set(run.glob(f"privileged/priv_*_seed{seed}_ep*.jsonl")) |
                                                                                           set(run.glob(f"privileged/priv_*_ep{i:02d}.jsonl"))),
             "runtime": sorted(set(run.glob(f"rt/rt_*_seed{seed}_ep*.jsonl")) | set(run.glob(f"rt/rt_*_ep{i:02d}.jsonl"))), "program folder": sorted(run.glob(f"cap/ep{i:02d}_*"))}
    out = {k: v for k, v in files.items() if v}
    if ev:
        out["events"] = ev
    if any(c.get("episode") == i or c.get("seed") == seed for c in L["calling"]):
        out["call rows"] = True
    if any(e.get("episode") == i or e.get("seed") == seed for e in L["episodes"]):
        out["summary"] = True
    return out


def episode_status(run, i, planned, instruction, L=None):
    """Status of planned episode i of a launch (module docstring). Never raises on bad content."""
    L = L or load(run)
    snap = L["snapshot"]
    run = snap.run
    seed = planned["env_seed"]
    base = {"index": i, "seed": seed}

    def amb(why):
        return {**base, "status": AMBIGUOUS, "reason": why}

    started = _started(snap, i, seed, L)
    if not started:
        return {**base, "status": UNSTARTED, "reason": None}
    summ = [e for e in L["episodes"] if e.get("episode") == i]
    if len(summ) != 1:
        return amb(f"started ({', '.join(sorted(started))}) but {'no' if not summ else len(summ)} episode summar{'y' if len(summ) < 2 else 'ies'}")
    s = summ[0]
    try:
        plan = dict(s.get("plan") or {})
        plan.pop("evaluator_seed_replaced", None)
        if s.get("seed") != seed or plan != planned:
            return amb("summary is not the planned episode (seed or plan entry differs)")
        if s.get("instruction") != instruction:
            return amb("summary instruction differs from the frozen instruction file")
        resets = [e for e in L["events"] if e.get("kind") == "reset" and e.get("episode") == i]
        if len(resets) != 1 or resets[0].get("seed") != seed:
            return amb(f"{len(resets)} reset events for the episode (one with the planned seed required)")
        rplan = dict(resets[0].get("plan") or {})
        rplan.pop("evaluator_seed_replaced", None)
        if rplan != planned:
            return amb("the reset event's plan entry is not the planned one")
        d = run / "record" / f"ep{i:02d}_seed{seed}"
        if started.get("step folder") != [d]:
            return amb("step folder missing or not the planned one")
        pf = TS.priv_file(run, seed, i)
        if started.get("privileged") != [pf]:
            return amb("privileged record missing or not the planned one")
        steps, sp = snap.jsonl(d / "steps.jsonl")
        if sp:
            return amb(f"client step record: {sp}")
        n = s.get("steps")
        if type(n) is not int or not _index(steps) or len(steps) - 1 != n:
            return amb("client step rows are not contiguous 0..N with N the summary's steps")
        fl = [_flags(r) for r in steps[1:]]
        if any(x is None for x in fl):
            return amb("a client step row has a missing or non-Boolean terminated / truncated / is_success flag")
        prow, pp = snap.jsonl(pf)
        if pp:
            return amb(f"privileged record: {pp}")
        if not prow or prow[0].get("kind") != "header" or prow[0].get("seed") != seed:
            return amb("privileged record has no header for the planned seed")
        trailer = prow[-1] if len(prow) > 1 and prow[-1].get("kind") == "trailer" else None
        body = prow[1:-1] if trailer is not None else prow[1:]
        m = len(body) - 1
        if m < 0 or not _index(body):
            return amb("privileged rows are not contiguous 0..M")
        if "is_success" not in body[0] or not (body[0]["is_success"] is None or body[0]["is_success"] is False) \
                or any(type(r.get("is_success")) is not bool for r in body[1:]):
            return amb("a server row has a missing or non-Boolean is_success flag")
        if trailer is not None and not (type(trailer.get("recorder_errors")) is int and trailer["recorder_errors"] == 0):
            return amb("the server's recorder trailer does not report zero recorder errors")
        inv = (s.get("capability") or {}).get("invocations")
        if not isinstance(inv, list):
            return amb("summary has no capability record")
        calls = [c for c in L["calling"] if c.get("episode") == i]
        inits, ends = sum(c.get("kind") == "external_initiation" for c in calls), sum(c.get("kind") == "call_end" for c in calls)
        starts = sum(e.get("kind") == "capability_start" and e.get("ok") for e in L["events"] if e.get("episode") == i)
        cap_ends = sum(e.get("kind") == "capability_end" for e in L["events"] if e.get("episode") == i)
        if any(c.get("seed") not in (seed, None) for c in calls) or not (inits == ends == len(inv)) or starts != cap_ends:
            return amb(f"program-call records do not reconcile (initiations {inits}, call ends {ends}, summary calls {len(inv)}, "
                       f"starts {starts}, capability ends {cap_ends})")
        psucc = [r["step"] for r in body if r["is_success"] is True]
        closed, succ = s.get("closed_by"), s.get("success_signal_seen")
        if type(succ) is not bool:
            return amb("the summary's success flag is missing or not a Boolean")
        out = {**base, "steps": n, "server_steps": m}
        if closed == "terminated":
            if not (succ is True and 1 <= n <= EPISODE_STEPS and fl and fl[-1][0] and fl[-1][2] and (n == EPISODE_STEPS or not fl[-1][1])
                    and not any(any(x) for x in fl[:-1]) and m == n and psucc == [n]):
                return amb("terminated without consistent success evidence (client step N terminated with success, server success first "
                           "and only at N, rows to N on both sides)")
            return {**out, "status": OFFICIAL_SUCCESS, "reason": None, "success": True}
        if closed == "truncated":
            if not (succ is False and n == EPISODE_STEPS and fl[-1] == (False, True, False) and not any(any(x) for x in fl[:-1])
                    and m == n and not psucc):
                return amb("truncated without consistent budget evidence (client and server rows to 1,200, truncated at 1,200, no success)")
            return {**out, "status": OFFICIAL_FAILURE, "reason": None, "success": False}
        if closed == "evaluator exit":
            if succ or psucc or any(any(x) for x in fl):
                return amb("success or termination evidence in an episode closed by the evaluator exit")
            if n + 1 >= EPISODE_STEPS or m >= EPISODE_STEPS:
                return amb("the budget was reached, or the unanswered request was the budget step (N+1 < 1,200 required)")
            if m not in (n, n + 1):
                return amb(f"server rows end at {m}, client rows at {n} (at most one unanswered request is consistent)")
            if any(c.get("end") == "episode_end" for c in inv):
                return amb("a program call was running when the evaluator stopped")
            return {**out, "status": INTERRUPTED, "reason": f"evaluator exit at step {n}" + (" (server processed one unanswered step)" if m == n + 1 else ""),
                    "success": False}
        return amb(f"closed by {closed!r}")
    except (TypeError, ValueError, KeyError, AttributeError, IndexError) as e:
        return amb(f"record could not be read: {type(e).__name__}")


def launch(run, plan, instructions):
    """All planned episodes of one launch plus launch-level evidence. instructions: {seed: instruction}."""
    L = load(run)
    snap = L["snapshot"]
    eps = [episode_status(snap, i, p, instructions.get(p["env_seed"]), L) for i, p in enumerate(plan)]
    problems = [f"{k}.jsonl: {v}" for k, v in L["problems"].items()]
    extra = [e.get("episode") for e in L["episodes"] if e.get("episode") not in range(len(plan))]
    if extra:
        problems.append(f"summaries outside the plan: {extra[:5]}")
    ev = L["events"]
    return {"episodes": eps, "problems": problems, "guard_refused": any(e.get("kind") == "guard" and e.get("ok") is not True for e in ev),
            "evaluator_exit_last": bool(ev) and ev[-1].get("kind") == "evaluator_exit" and sum(e.get("kind") == "evaluator_exit" for e in ev) == 1,
            "exception": _final_exception(snap.text("eval.log")), "eval_exit_marker": eval_exit_marker(snap)}


def classify(run, plan, instructions, result):
    """S3_AMENDMENT_1.md §2 (revision 2). result: the launch adapter's {"rc", "cleanup"}. complete | engineering (one recovery may
    run plan[k:], k = the leading official episodes) | stop (with the reason; officials stay valid)."""
    st = launch(run, plan, instructions)
    eps = st["episodes"]
    stat = [e["status"] for e in eps]
    k = next((j for j, x in enumerate(stat) if x not in OFFICIAL), len(stat))
    out = {"planned": len(plan), "official": sum(x in OFFICIAL for x in stat), "statuses": stat, "problems": st["problems"],
           "episodes": [{x: e.get(x) for x in ("index", "seed", "status", "reason", "steps", "server_steps")} for e in eps],
           "exception": st["exception"], "eval_exit_marker": st["eval_exit_marker"]}
    rc, cl = result.get("rc"), result.get("cleanup") or {}

    def stop(why):
        return {**out, "state": "stop", "why": why}

    if cl.get("error") or cl.get("container_removed") is not True or cl.get("clients_left") != []:
        return stop(f"cleanup failure {cl}")
    if st["problems"]:
        return stop(f"review: launch records malformed or outside the plan ({'; '.join(st['problems'])})")
    if st["guard_refused"]:
        return stop("the recorder's guard refused an episode (deadline, disk or memory floor)")
    if [str(rc)] != st["eval_exit_marker"] and rc != "timeout":
        return stop(f"review: launcher status {rc} does not match its eval_exit marker {st['eval_exit_marker']}")
    exc = st["exception"]
    if k == len(stat):
        if rc == 0 and exc is None and st["evaluator_exit_last"]:
            return {**out, "state": "complete", "why": None}
        return stop(f"review: every episode official, but evaluator status {rc}, final exception {exc and exc['type']}, "
                    f"evaluator exit recorded {st['evaluator_exit_last']}")
    amb = [e for e in eps if e["status"] == AMBIGUOUS]
    if amb:
        return stop(f"review: seed {amb[0]['seed']} ambiguous: {amb[0]['reason']}")
    if stat[k + (stat[k] == INTERRUPTED):] != [UNSTARTED] * (len(stat) - k - (stat[k] == INTERRUPTED)):
        return stop("review: episodes after the first non-official one are not all unstarted")
    if rc == "timeout" or rc == 124:
        return stop(f"review: watchdog timeout ({rc}); no positive transport-failure evidence (never recovered automatically)")
    if rc != UNCAUGHT_EXCEPTION_RC:
        return stop(f"review: evaluator status {rc} is not an uncaught exception")
    if not (exc and exc["type"] in INFRA_ERRORS and exc["transport"] and exc["ends_log"] and st["evaluator_exit_last"]):
        return stop(f"review: no verified infrastructure failure (final exception {exc}, evaluator exit recorded {st['evaluator_exit_last']})")
    bad = eps[k]
    where = f"seed {bad['seed']}: {bad['reason']}" if bad["status"] == INTERRUPTED else f"no episode started after {k}"
    return {**out, "state": "engineering", "why": f"infrastructure failure ({exc['type']} in the environment-server transport; {where})",
            "retry_seed": bad["seed"] if bad["status"] == INTERRUPTED else None, "rerun": plan[k:]}
