"""ATT4-P3: the program that holds the agents' conversations. Text only: no tool, no robot, no simulator, no GPU.

  python p3_run.py status        is it authorized, and has it run
  python p3_run.py estimate      cost by number of sessions (CPU)
  python p3_run.py go-template   the contents of a GO for the present files
  python p3_run.py preflight     every check that `launch` makes first; sends nothing
  python p3_run.py launch        (`python3`, the environment with the provider's SDK 2.14.0) once, only with GO_att4_p3.json; needs ANTHROPIC_API_KEY in the environment

One conversation = one case, one arm, one session, from an empty history: the facts; the decision; at most one repair of the format; then, with the decision closed, the question
about the cause. Reused unchanged: the request itself and its retry rule (acquisition_harness_v2.claude_step_v2), the ledger that reserves the highest possible cost before every
request (m8_meter), prices (acquisition_budget_v2, p1b_prices). New here: the conversation, the schedule, the one-use authorization.

  check     the 2 cases outside the panel, every arm, before any scored call. If it fails, nothing of the panel has been asked
  sessions  SESSIONS x 16 cases x 3 arms. A session is balanced by itself: all arms of a case directly after each other, in rotating order. A session begins only if the
            money left covers its highest possible cost, so the cap can never cut one in half"""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "att3/p1b"), str(ROOT)]
_stdout = os.dup(1)                                                     # one of the reused modules sends the process's output to stderr when it is imported
import acquisition_budget_v2 as BV  # noqa: E402
import acquisition_harness_v2 as HV  # noqa: E402
import m8_meter as MT  # noqa: E402
import p1b_prices as PR  # noqa: E402  (registers the model's price)
import p3_texts as X  # noqa: E402
os.dup2(_stdout, 1)
os.close(_stdout)

EXPERIMENT = "ATT4-P3"
GO, PROTOCOL, OUT = HERE / "GO_att4_p3.json", HERE / "ATT4_P3_PROTOCOL.md", ROOT / "out/att4_p3"
MODEL, EFFORT, TTL, TIMEOUT_S = PR.MODEL, "medium", "5m", 600
DECISION_TOKENS, QUESTION_TOKENS = 8000, 2000                           # output limit per reply, thinking included; the same in every arm
SESSIONS, CAP_USD, CHECK_USD = 5, 30.0, 2.0
RESENDS = 5                                                             # in the whole run: requests that brought no reply at all
CHARS_PER_TOKEN = 2.0                                                   # for the highest possible cost only: pages are mostly numbers
P, D = "docs/scale001/m10/ddce/att4/p3/", "docs/scale001/m10/ddce/att3/p1b/"
SIM_PYTHON = "/home/user/miniconda3/envs/robocasa/bin/python"       # has the planners the pages are rebuilt with; the provider's SDK is only in the other environment
SDK = "2.14.0"                                                          # the one ATT3-P1b's sessions ran with
TESTS = {"tests/test_m10_att4_p3.py": SIM_PYTHON, "tests/test_m10_att4_p3_run.py": sys.executable}
CODE = (*(P + f for f in ("p3_texts.py", "p3_run.py", "p3_analyse.py", "p3_score.py", "p3_table.py", "p3_table.json", "p3_pages.py", "p3_pages.json", "p3_controls.json", "ATT4_P3_AGENT_TEXTS.md")),
        D + "p1b_prices.py", D + "p1b_model_check_att2.json", "acquisition_harness_v2.py", "acquisition_budget_v2.py", "m8_meter.py", "m8_real.py", "scale001_m3_coder.py", "ag001_coder.py", "src/robot_agent/coding_agent.py", *TESTS,
        "acquisition_autoscore.py", "ag001_blackbox.py", "scale001_m4a1_coder.py", "scale001_m4r1_coder.py",      # only loaded along with the above
        "ag007r_lifecycle.py", "ag_capability_deps.py", "m7_capability_record.py", "m7_experience.py", "m7_library.py", "m7_library_access.py", "m7_trace_projection.py", "m8_boundary.py", "m8_harness.py", "m8_insert.py",      # and with the first request
        *(f"src/robot_agent/{f}.py" for f in ("__init__", "agent_tools", "code_sandbox", "env", "executor", "feasibility", "goals", "helper_sandbox", "helper_validation", "llm", "plan_check", "planner", "policies", "program_child", "skills", "world")))


class Fault(Exception):
    """Something of the machinery, not of the question: the run ends, everything is kept."""


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def pages():
    return json.loads((HERE / "p3_pages.json").read_text())


# ------------------------------------------------------------------ the schedule
def schedule(cases, session):
    """[(case, arm)]: the order of the cases drawn per session, the same for all arms; the arms rotate, so that each goes first, second and last about equally often."""
    order = sorted(cases)
    random.Random(f"{EXPERIMENT} session {session}").shuffle(order)
    return [(c, X.ARMS[(j + session + k) % 3]) for j, c in enumerate(order) for k in range(3)]


def plan(cases, check, sessions=SESSIONS):
    return [("check", 0, *x) for x in schedule(check, 0)] + [("scored", s, *x) for s in range(1, sessions + 1) for x in schedule(cases, s)]


# ------------------------------------------------------------------ cost
def bound(system, messages, limit):
    """No request can cost more: our own words at 2 characters per token, every earlier reply at its full limit, nothing from the cache, the whole output limit used."""
    ours = len(system) + sum(len(m["content"]) for m in messages if m["role"] == "user")
    return round(BV.request_bound_usd(MODEL, math.ceil(ours / CHARS_PER_TOKEN) + 50 + DECISION_TOKENS * sum(m["role"] == "assistant" for m in messages), limit, TTL), 6)


def dump(x):
    return x.model_dump(mode="json") if hasattr(x, "model_dump") else x


LONGEST_REPAIR = "x" * 600


def requests(arm, entry):
    """The highest possible cost of decision, repair and question."""
    m = [{"role": "user", "content": X.user(arm, entry)}, {"role": "assistant"}, {"role": "user", "content": LONGEST_REPAIR}, {"role": "assistant"}, {"role": "user", "content": X.QUESTION}]
    s = X.system(arm)
    return bound(s, m[:1], DECISION_TOKENS), bound(s, m[:3], DECISION_TOKENS), bound(s, m, QUESTION_TOKENS)


def highest(arm, entry):
    """No conversation of this arm and case can cost more."""
    return sum(requests(arm, entry))


def session_usd(entries, resends=RESENDS):
    """What must be left before a session begins, the resends still allowed included (each at the dearest single request)."""
    every = [(a, e) for a in X.ARMS for e in entries.values()]
    return sum(highest(a, e) for a, e in every) + resends * max(requests(a, e)[1] for a, e in every)


def expected(arm, entry, tokens, question=500):
    """With `tokens` of output for the decision, no repair; about 2.6 characters per token of the page."""
    p, n = BV.PRICES_V2[MODEL], (len(X.system(arm)) + len(X.user(arm, entry))) / 2.6
    return (n * p["cache_write_5m"] + tokens * p["output"] + n * p["cache_read"] + tokens * p["cache_write_5m"] + question * p["output"]) / 1e6


def estimate():
    d, out = pages(), {}
    one = {a: {t: sum(expected(a, e, t) for e in d["cases"].values()) for t in (1500, 3000, 5000)} for a in X.ARMS}
    top = session_usd(d["cases"])
    for n in (1, 3, 5, 8, 10):
        out[n] = {"conversations": n * 48, **{f"usd at {t} output tokens per decision": round(n * sum(one[a][t] for a in X.ARMS), 2) for t in (1500, 3000, 5000)},
                  "last session may start (all earlier ones at 3000 / 5000)": [(n - 1) * sum(one[a][t] for a in X.ARMS) + sum(expected(a, e, t) for a in X.ARMS for e in d["check"].values()) + top <= CAP_USD for t in (3000, 5000)]}
    return {"usd per arm and session": {a: {t: round(v, 3) for t, v in x.items()} for a, x in one.items()}, "highest possible usd per session": round(top, 2), "by sessions": out,
            "check, highest possible usd": round(session_usd(d["check"], 0), 2)}


# ------------------------------------------------------------------ one conversation
def words(r):
    return "".join(b.text for b in r.content if b.type == "text")


def converse(arm, entry, ask, note):
    """`ask(system, messages, kind)` returns the provider's reply. `note(kind, messages, reply)` keeps it word for word."""
    system, messages = X.system(arm), [{"role": "user", "content": X.user(arm, entry)}]

    def turn(kind):
        r = ask(system, messages, kind)
        note(kind, messages, r)
        return r
    r = turn("decision")
    answer, why = (None, ["cut off at the output limit"]) if r.stop_reason == "max_tokens" else X.read(arm, words(r))
    if answer is None and r.stop_reason != "max_tokens":
        messages += [{"role": "assistant", "content": r.content}, {"role": "user", "content": X.repair(why)}]
        r = turn("repair")
        answer, why = (None, ["cut off at the output limit"]) if r.stop_reason == "max_tokens" else X.read(arm, words(r))
    if answer is None:
        return {"answer": None, "why": why, "cause_after": None}
    messages += [{"role": "assistant", "content": r.content}, {"role": "user", "content": X.QUESTION}]
    r = turn("question")
    return {"answer": answer, "why": [], "cause_after": None if r.stop_reason == "max_tokens" else X.read_cause(words(r))}


def no_reply(e):
    """A lost connection, a timeout, an overloaded or failing server, before or in the middle of a reply. The request code hands over whole replies only, so nothing of the answer
    was seen or kept. Everything else is a fault."""
    import anthropic
    import httpx2
    if isinstance(e, (anthropic.APIConnectionError, httpx2.TransportError)):
        return True
    body = getattr(e, "body", None)
    err = body.get("error") if isinstance(body, dict) else None        # an error sent inside a reply that had begun carries status 200
    return getattr(e, "status_code", None) in (408, 429, 500, 502, 503, 504, 529) or isinstance(err, dict) and err.get("type") in ("overloaded_error", "api_error", "rate_limit_error", "timeout_error")


class Asker:
    """Sends one request at a time through the ledger, checks what came back, counts the resends. A reply that is a fault is kept as well (`keep`)."""

    def __init__(self, meter, log, transport=None, keep=lambda r: None):
        self.keep = keep
        make = transport or HV.claude_step_v2
        cfg = lambda n: {"model": MODEL, "effort": EFFORT, "max_tokens": n, "request_timeout_s": TIMEOUT_S}                      # noqa: E731
        self.step = {n: HV.metered_step(meter, "p3", MODEL, make(cfg(n), str(log)), "evaluation_model_call") for n in (DECISION_TOKENS, QUESTION_TOKENS)}
        self.resent = 0

    def __call__(self, system, messages, kind):
        n = QUESTION_TOKENS if kind == "question" else DECISION_TOKENS
        p = {"max_tokens": n, "ttl": TTL, "bound_usd": bound(system, messages, n)}
        while True:
            try:
                r = self.step[n](system, messages, None, p)
                break
            except Exception as e:
                if not no_reply(e) or self.resent >= RESENDS:
                    raise Fault(f"request failed: {type(e).__name__}, status {getattr(e, 'status_code', None)}") from None
                self.resent += 1
                time.sleep(10 * self.resent)                            # 150 s in all: a short break of the network does not use up every resend at once
        cost, why = BV.usage_cost_v2(MODEL, r.usage.model_dump())
        bad = f"served by {r.model}" if r.model != MODEL else f"usage cannot be priced: {why}" if cost is None else "a reply cost more than the highest possible cost calculated for it" if cost > p["bound_usd"] + 1e-9 else \
            f"the reply ended with {r.stop_reason}" if r.stop_reason not in ("end_turn", "max_tokens") else None
        if bad:
            self.keep(r)
            raise Fault(bad)
        return r


# ------------------------------------------------------------------ authorization
def impl_hashes():
    return {f: sha(ROOT / f) for f in CODE}


def go_template():
    return {"experiment": EXPERIMENT, "model": MODEL, "effort": EFFORT, "output_tokens": [DECISION_TOKENS, QUESTION_TOKENS], "arms": list(X.ARMS), "sessions": SESSIONS, "cases": 16, "hard_cap_api_usd": CAP_USD, "resends": RESENDS, "sdk": SDK,
            "gpu_worker_hours": 0, "simulator_runs": 0, "use": "once", "protocol_sha256": sha(PROTOCOL), "sha256": impl_hashes()}


def go_problems(g):
    want = go_template()
    why = [f"{k} differs from the program's" for k in want if k not in ("sha256", "protocol_sha256") and (g.get(k) != want[k] or type(g.get(k)) is not type(want[k]) and k != "hard_cap_api_usd")]
    if g.get("protocol_sha256") != want["protocol_sha256"]:
        why.append("the protocol differs from the authorized one")
    if g.get("sha256") != want["sha256"]:
        why.append("code, texts, pages or tests differ from the authorized hashes")
    if not isinstance(g.get("authorized_by"), str) or not g["authorized_by"].strip():
        why.append("it does not say who authorized it")
    return why


def go_check():
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: {EXPERIMENT} is not authorized to run"]}
    try:
        g = json.loads(GO.read_text())
        why = go_problems(g) if isinstance(g, dict) else ["not a record"]
    except ValueError:
        g, why = {}, ["not readable"]
    if (OUT / "RUN.json").exists():
        why.append("used: a run is on record")
    return {"ok": not why, "why": why, "go_sha256": sha(GO)}


def credential_problems(env=None):
    """By name only: no value is read into a message."""
    env = os.environ if env is None else env
    return ([] if env.get("ANTHROPIC_API_KEY") else ["ANTHROPIC_API_KEY is not set"]) + [f"{k} is set: requests could go elsewhere" for k in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL") if env.get(k)]


def tests():
    """The program's own tests, each file in the environment it needs, in processes without any credential."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")} | {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1", "NUMBA_CACHE_DIR": "/tmp/numba", "MPLCONFIGDIR": "/tmp/mpl"}
    out = {}
    for f, python in TESTS.items():
        r = subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
        out[f] = {"ok": r.returncode == 0, "summary": (r.stdout.strip().splitlines() or [""])[-1]}
    return {"ok": all(x["ok"] for x in out.values()), "files": out}


def sdk():
    import anthropic
    return anthropic.__version__


def committed():
    r = subprocess.run(["git", "status", "--porcelain", "--", *CODE, str(PROTOCOL), str(GO)], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip()


def preflight(run_tests=tests, is_committed=committed, env=None):
    import p3_pages
    d, bad = pages(), []
    if len(d["cases"]) != 16 or set(d["check"]) & set(d["cases"]):
        bad.append("the panel is not the 16 cases, or the check uses one of them")
    if any(p3_pages.leaks([e["page"], e["measurements"]]) for x in ("cases", "check") for e in d[x].values()):
        bad.append("a page names something it must not")
    if PR.check_problems(json.loads(PR.MODEL_CHECK.read_text())):
        bad.append("no valid record of the model's existence")
    if not is_committed():
        bad.append("a file of the run is not committed")
    if sdk() != SDK:
        bad.append("another version of the provider's SDK")
    bad += credential_problems(env)
    t = run_tests()
    return {"ok": not bad and t["ok"], "why": bad + ([] if t["ok"] else ["the program's tests fail"]), "tests": t}


# ------------------------------------------------------------------ the run
def launch(transport=None, check=preflight, clock=time.time):
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = check()
    if not pf["ok"]:
        sys.exit(f"preflight failed, nothing was sent, the GO is unused: {pf['why']}")
    OUT.mkdir(parents=True, exist_ok=True)
    os.close(os.open(OUT / "RUN.json", os.O_CREAT | os.O_EXCL))         # one launcher, once: from here on the GO is used
    d = pages()
    run = {"experiment": EXPERIMENT, "go_sha256": g["go_sha256"], "started": clock(), "preflight": pf, "sessions_complete": [], "check": None, "end": "incomplete", "fault": None, "resent": 0}

    def save():
        (OUT / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    save()
    meter = MT.Meter(OUT / "api_meter.jsonl", {"authorized_by": json.loads(GO.read_text())["authorized_by"], "api_usd": CAP_USD, "gpu_h": 0, "simulator_runs": 0})

    def write(name, row):
        with open(OUT / name, "a") as f:
            f.write(json.dumps(row, default=dump) + "\n")
    ask = Asker(meter, OUT / "provider_log.jsonl", transport, lambda r: write("faulty_reply.jsonl", r))

    def block(phase, session, entries):
        """All conversations of one session."""
        need = session_usd(entries, 0 if phase == "check" else RESENDS - ask.resent)
        if need > CHECK_USD if phase == "check" else meter.committed()["api_usd"] + need > CAP_USD:
            raise Fault(f"{phase} {session}: the money left does not cover its highest possible cost of {need:.2f} USD")
        got = []
        for n, (case, arm) in enumerate(schedule(entries, session)):
            where = {"phase": phase, "session": session, "n": n, "case": case, "arm": arm}
            note = lambda kind, messages, r: write("replies.jsonl", {**where, "kind": kind, "t": clock(), "system_sha256": hashlib.sha256(X.system(arm).encode()).hexdigest(), "messages": messages, "reply": r})      # noqa: E731
            x = converse(arm, entries[case], ask, note)
            write("answers.jsonl", {**where, **x})
            got.append((arm, x))
            run["resent"] = ask.resent
        return got
    try:
        got = block("check", 0, d["check"])
        run["check"] = {a: sum(x["answer"] is not None for b, x in got if b == a) for a in X.ARMS}
        save()
        if not all(run["check"].values()):
            raise Fault("the check: an arm gave no readable answer at all")
        for s in range(1, SESSIONS + 1):
            block("scored", s, d["cases"])
            run["sessions_complete"].append(s)
            save()
        run["end"] = "complete"
    except (Fault, MT.Refused, MT.LedgerError) as e:
        run["fault"] = str(e)
    except BaseException as e:                                          # anything else, an interruption included: also the end, and also on record
        run["fault"] = f"{type(e).__name__} in the program"
        raise
    finally:
        run.update({"finished": clock(), "charged_usd": meter.spent()["api_usd"], "resent": ask.resent, "files": {f.name: sha(f) for f in sorted(OUT.iterdir()) if f.name != "RUN.json"}})
        save()
    return run


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(go_check(), indent=1))
    elif cmd == "estimate":
        print(json.dumps(estimate(), indent=1))
    elif cmd == "go-template":
        print(json.dumps(go_template(), indent=1))
    elif cmd == "preflight":
        print(json.dumps(preflight(), indent=1))
    elif cmd == "launch":
        r = launch()
        print(json.dumps({k: r[k] for k in ("end", "fault", "sessions_complete", "charged_usd", "resent")}, indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
