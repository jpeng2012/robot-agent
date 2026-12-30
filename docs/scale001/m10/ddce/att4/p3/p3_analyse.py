"""ATT4-P3: reads the record of the one run, checks it, scores it, compares the arms (CPU; sends nothing).

  python p3_analyse.py        writes p3_results.json; exits with an error if the record does not hold

Everything is worked out again from the replies as the provider sent them (replies.jsonl). answers.jsonl, written by the program during the run, is only compared.
A session answers 16 cases once. Sessions are repeats of one model on the same cases: they show how stable a decision is. They are never counted as more cases."""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3_run as R  # noqa: E402
import p3_score as S  # noqa: E402
import p3_texts as X  # noqa: E402

NEEDED_SESSIONS = 4                                                      # of 5: the completion plan's own rule
COMPARISONS = (("B+", "B", "what the measurements add"), ("C", "B+", "what the explicit diagnosis adds"), ("C", "B", "both together"), ("C", "A4", "what the agent adds to a fixed rule on the same measurements"))


def lines(f):
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


# ------------------------------------------------------------------ the record
def text_of(reply):
    return "".join(b["text"] for b in reply["content"] if b["type"] == "text")


def conversation(arm, entry, rows):
    """(answer, cause stated afterwards, problems): one conversation read again from its replies."""
    bad, kinds = [], [r["kind"] for r in rows]
    system = R.hashlib.sha256(X.system(arm).encode()).hexdigest()
    first = [{"role": "user", "content": X.user(arm, entry)}]
    for k, r in enumerate(rows):
        m = r["messages"]
        if r["system_sha256"] != system or m[:1] != first or len(m) != 2 * k + 1:
            bad.append("a request does not carry this arm's text and this case's page")
        if any(m[2 * j + 1] != {"role": "assistant", "content": rows[j]["reply"]["content"]} for j in range(min(k, len(m) // 2))):
            bad.append("an earlier reply was changed")
        if r["reply"]["model"] != R.MODEL:
            bad.append("another model")
    answer, why, cause = None, [], None
    for r in rows:
        cut = r["reply"]["stop_reason"] == "max_tokens"
        if r["kind"] == "question":
            if r["messages"][-1]["content"] != X.QUESTION:
                bad.append("another question")
            cause = None if cut else X.read_cause(text_of(r["reply"]))
        else:
            if r["kind"] == "repair" and r["messages"][-1]["content"] != X.repair(why):
                bad.append("the repair said something else")
            answer, why = (None, ["cut off"]) if cut else X.read(arm, text_of(r["reply"]))
    first_ok = bool(rows) and rows[0]["reply"]["stop_reason"] != "max_tokens" and X.read(arm, text_of(rows[0]["reply"]))[0] is not None
    first_cut = bool(rows) and rows[0]["reply"]["stop_reason"] == "max_tokens"
    want = ["decision", "question"] if first_ok else ["decision"] if first_cut else ["decision", "repair", *(["question"] if answer else [])]
    if kinds != want:
        bad.append(f"the steps were {kinds}")
    return answer, cause, bad


TOKENS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def money(out, run, replies):
    """What does not agree between the replies, the request log, the ledger and the run's own record."""
    bad, log = [], lines(out / "provider_log.jsonl")                    # the last reply has no system hash (`s`) if it is the one that ended the run
    if len(log) != len(replies) or any((x["id"], x["model"], x["stop_reason"], x["usage"]) != (r["id"], r["model"], r["stop_reason"], r["usage"]) or s and s != x["system_sha256"] for x, (s, r) in zip(log, replies)):
        bad.append("the request log and the replies do not agree")
    rows = R.MT.read(out / "api_meter.jsonl")[0]
    if rows[0]["budget"] != {**rows[0]["budget"], "api_usd": R.CAP_USD, "gpu_h": 0, "simulator_runs": 0}:
        bad.append("the ledger was opened with another budget")
    if R.MT.Meter._open(rows):
        bad.append("a request was never settled")
    done = [r for r in rows if r.get("event") == "settle"]
    ok = [r for r in done if r["status"] == "ok"]
    if [r["tokens"] for r in ok] != [{k: u["usage"].get(k) if s else int(u["usage"].get(k) or 0) for k in TOKENS} for s, u in replies]:      # the ledger notes 0 where the reply that ended the run says nothing
        bad.append("ledger and replies do not agree on tokens")
    for r, (s, u) in zip(ok, replies):
        cost = R.BV.usage_cost_v2(R.MODEL, u["usage"])[0]
        if s and (cost is None or abs(cost - r["charged"]["api_usd"]) > 1e-9):
            bad.append("a reply has no price, or not the one charged")
    total = sum(r["charged"]["api_usd"] for r in done)
    if total > R.CAP_USD or abs(total - run["charged_usd"]) > 1e-5:
        bad.append("above the cap, or the run notes another sum")
    if len(done) - len(ok) - run["resent"] not in ((0,) if run["end"] == "complete" else (0, 1)):      # the request that ended a run can be a failed one too
        bad.append("failed requests and resends do not agree")
    return bad


def record(out=None):
    """(run, conversations of the complete sessions, problems)."""
    out = out or R.OUT
    run, rows, d = json.loads((out / "RUN.json").read_text()), lines(out / "replies.jsonl"), R.pages()
    plan, got = R.plan(d["cases"], d["check"]), []
    if "files" not in run:
        return run, [], ["the run did not end by itself (killed, power lost): to be read by hand"]
    if run["files"] != {f.name: R.sha(f) for f in sorted(out.iterdir()) if f.name != "RUN.json"}:
        return run, [], ["a file is not the one the run left"]
    place = lambda r: (r["phase"], r["session"], r["case"], r["arm"])                                    # noqa: E731
    seen = [k for k, _ in itertools.groupby(rows, key=place)]
    if seen != plan[:len(seen)]:
        return run, [], ["the conversations were not held one by one in the registered order"]
    bad = money(out, run, [(r["system_sha256"], r["reply"]) for r in rows] + [(None, r) for r in lines(out / "faulty_reply.jsonl")])
    if run["preflight"]["ok"] is not True or (any(p[0] == "scored" for p in seen) and not (run["check"] and all(run["check"].get(a) for a in X.ARMS))):
        bad.append("scored calls without a preflight or a check that passed")
    if not R.GO.exists() or run["go_sha256"] != R.sha(R.GO):
        bad.append("not the run of this GO")
    kept = {place(r): r for r in lines(out / "answers.jsonl")}          # written when a conversation is finished
    whole = [s for s in range(1, R.SESSIONS + 1) if all(p in seen and p in kept for p in plan if p[1] == s)]
    if run["sessions_complete"] != whole:
        bad.append("the run notes other complete sessions")
    if (run["end"] == "complete") != (run["sessions_complete"] == list(range(1, R.SESSIONS + 1)) and run["fault"] is None):
        bad.append("the run's end does not fit its sessions")
    if bad:
        return run, [], bad
    by = {k: list(v) for k, v in itertools.groupby(rows, key=place)}
    for p in seen:
        if not (run["check"] is not None if p[0] == "check" else p[1] in run["sessions_complete"]):
            continue                                                    # the part in which the run ended
        answer, cause, why = conversation(p[3], d["check" if p[0] == "check" else "cases"][p[2]], by[p])
        if why or p not in kept or (kept[p]["answer"], kept[p]["cause_after"]) != (answer, cause):
            bad.append(f"{p}: {why or 'the program noted another answer'}")
        if p[0] == "scored":
            u = [r["reply"]["usage"] for r in by[p]]
            got.append({"session": p[1], "case": p[2], "arm": p[3], "answer": answer, "cause_after": cause, "repaired": any(r["kind"] == "repair" for r in by[p]),
                        "output_tokens_to_decide": sum(r["reply"]["usage"]["output_tokens"] for r in by[p] if r["kind"] != "question"), "output_tokens": sum(x["output_tokens"] for x in u),
                        "input_tokens": sum(x["input_tokens"] + x["cache_read_input_tokens"] + x["cache_creation_input_tokens"] for x in u), "usd": sum(R.BV.usage_cost_v2(R.MODEL, x)[0] for x in u)})
    return run, got, bad


# ------------------------------------------------------------------ one arm
def answers(got, arm, session, cause="after"):
    """An unreadable answer counts as `stop` without a cause, and is listed."""
    out = []
    for x in got:
        if x["arm"] == arm and x["session"] == session:
            a = x["answer"] or {"decision": "stop"}
            out.append({"case": x["case"], "decision": a["decision"], "cause": x["cause_after"] if cause == "after" else a.get("cause"), "extension": a.get("extension")})
    return out


def stability(by_session):
    """Per case: how often each decision was taken, and in how many sessions the acquisition was asked for."""
    cases = [a["case"] for a in by_session[0]]
    out = {}
    for c in cases:
        n = Counter(next(a["decision"] for a in s if a["case"] == c) for s in by_session)
        out[c] = {"decisions": dict(n.most_common()), "same_as_the_most_frequent": f"{n.most_common(1)[0][1]} of {len(by_session)}", "asked_for_an_extension": n[S.T.EXTEND]}
    return out


# ------------------------------------------------------------------ two arms
def label_worlds(table):
    """The table, and one more for every missing outcome whose success would change a label (today: U09's). Everything else that is missing stays unknown in each."""
    return [table] + [w for m in S.missing(table) for w in [S.filled(table, {m: True})] if w["cases"][m[0]]["extension"] != table["cases"][m[0]]["extension"]]


def compare(x, y, table):
    """`x`, `y`: per session a list of answers. If a missing outcome could change a label and with it the reading, the reading is unresolved."""
    r = [_compare(x, y, w) for w in label_worlds(table)]
    same = len({v["reading"] for v in r}) == 1
    return {**r[0], "reading": r[0]["reading"] if same else "unresolved", "reading_by_possible_label": [v["reading"] for v in r], "no_room": all(v["no_room"] for v in r)}


def _compare(x, y, table):
    """Nothing is added up across endpoints. A completion that was never run counts as every value it could have."""
    sx, sy = [S.score(a, table) for a in x], [S.score(a, table) for a in y]
    n = lambda s, k: [len(v[k]) for v in s]                                                              # noqa: E731
    needless = [n(s, "needless_extensions") for s in (sx, sy)]
    fewer, more = sum(a < b for a, b in zip(*needless)), sum(a > b for a, b in zip(*needless))
    cell = Counter((a["case"], a["decision"]) for s in x for a in s)
    cell.subtract(Counter((a["case"], a["decision"]) for s in y for a in s))
    unknown = [v for (c, d), v in cell.items() if d != "stop" and table["cases"][c]["cells"][d]["complete"] is None]
    base = sum(n(sx, "completed")) - sum(n(sy, "completed"))
    gap = [base + sum(min(0, v) for v in unknown), base + sum(max(0, v) for v in unknown)]
    missed, unsafe = [sum(n(s, "missed_extensions")) for s in (sx, sy)], sum(n(sx, "unsafe"))
    if fewer < NEEDED_SESSIONS:
        reading = "not better"
    elif sum(needless[0]) >= sum(needless[1]) or missed[0] > missed[1] or unsafe or gap[1] < 0:
        reading = "mixed"
    else:
        reading = "better" if gap[0] >= 0 else "unresolved"
    judged = [c for c, v in table["cases"].items() if v["extension"] != "open"]
    wrong = lambda s, c: sum(c in v["needless_extensions"] or c in v["missed_extensions"] for v in s)    # noqa: E731
    return {"needless_per_session": needless, "sessions_with_fewer": fewer, "sessions_with_more": more, "missed_per_session": [n(sx, "missed_extensions"), n(sy, "missed_extensions")],
            "missed_in_all": missed, "completed_difference_in_all": gap, "unsafe": unsafe, "reading": reading, "no_room": len(sy) >= NEEDED_SESSIONS and sum(v > 0 for v in needless[1]) < NEEDED_SESSIONS,
            "cases_that_differ": {c: [wrong(sx, c), wrong(sy, c)] for c in judged if wrong(sx, c) != wrong(sy, c)}}


def overall(comparisons, complete):
    """The registered result, first match first. `mixed` is never called a success. All four readings are always given with it."""
    if not complete:
        return "unresolved: the run is not complete"
    say = lambda k: comparisons[k]["reading"] + (" (no room to be better)" if comparisons[k]["reading"] == "not better" and comparisons[k]["no_room"] else "")      # noqa: E731
    r, b = comparisons["C versus A4"]["reading"], comparisons["C versus B"]["reading"]
    if r == "not better":
        head = "valid negative: the agent that diagnoses does not beat the fixed rule"
    elif "unresolved" in (r, b):
        head = "unresolved: missing outcomes decide"
    elif b == "not better":
        head = "valid negative: the agent that diagnoses is no better than the direct agent"
    elif "mixed" in (r, b):
        head = "mixed: fewer needless extensions, but worse on needed ones, completions or safety"
    else:
        head = "positive: with measurements and a requested diagnosis the agent decides better than the direct agent and than the fixed rule"
    return head + ". " + "; ".join(f"{k}: {say(k)}" for k in comparisons)


def analyse(got, run, table, controls):
    ses, fillings = run["sessions_complete"], S.every_filling(table)
    arm = {a: [answers(got, a, s) for s in ses] for a in X.ARMS}
    arm["A4"] = [controls["A4 fixed rule on the measurements"]] * len(ses)
    out = {"schema": "att4.p3.results.v1", "sessions": ses, "arms": {}, "comparisons": {}}
    for a in X.ARMS:
        mine = [x for x in got if x["arm"] == a]
        cost = {k: [round(sum(x[k] for x in mine if x["session"] == s), 4) for s in ses] for k in ("output_tokens_to_decide", "output_tokens", "input_tokens", "usd")}
        out["arms"][a] = {"per_session": [S.score(v, table) for v in arm[a]], "if_missing_outcomes": [S.sensitivity(v, fillings) for v in arm[a]],
                          "stability": stability(arm[a]) if ses else {}, "cost_per_session": cost, "unreadable": [[x["session"], x["case"]] for x in mine if x["answer"] is None], "repaired": sum(x["repaired"] for x in mine)}
    if ses:
        before = [answers(got, "C", s, "before") for s in ses]
        out["arms"]["C"]["with_the_cause_named_before_deciding"] = [{k: S.score(v, table)[k] for k in ("cause_right", "cause_not_established", "cause_wrong", "cause_not_stated", "decision_and_cause")} for v in before]
        out["arms"]["C"]["same_cause_before_and_after"] = [sum(p["cause"] == q["cause"] for p, q in zip(v, w)) for v, w in zip(before, arm["C"])]
        out["comparisons"] = {f"{x} versus {y}": {"asks": why, **compare(arm[x], arm[y], table)} for x, y, why in COMPARISONS}
    out["controls"] = {k: S.score(v, table) for k, v in controls.items()}
    out["overall"] = overall(out["comparisons"], run["end"] == "complete" and len(ses) == R.SESSIONS)
    return out


def main():
    run, got, bad = record()
    table = json.loads((HERE / "p3_table.json").read_text())
    if bad:
        print(json.dumps(bad, indent=1))
        sys.exit("the record does not hold: no result")
    out = analyse(got, run, table, S.controls(table, R.pages())) | {"run": {k: run[k] for k in ("go_sha256", "end", "fault", "charged_usd", "resent")}, "every_answer": got}
    (HERE / "p3_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"overall": out["overall"], "comparisons": out["comparisons"]}, indent=1))


if __name__ == "__main__":
    main()
