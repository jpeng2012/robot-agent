#!/usr/bin/env python3
"""AG012-B: reply-budget sensitivity of the AG012 direct-execution baseline (exploratory, AMP-inspired; not AMP1).

ONE controlled change against AG012: the reply allowance per episode is 36 instead of 12. Everything else is AG012's
frozen harness (ag012_direct.py, unchanged and imported): the model and its settings, the briefing text apart from the
number of replies, the interpreter, the action check, the physical decision and step limits, the episode order, the ten
configurations, the $0.60 episode cap with its pessimistic pre-call bound, the conversation and cell deadlines.
A paired sensitivity study on the same ten configurations, not a new sample. No memory between episodes; nothing of
AG012's conversations, outcomes or strategies is given to the model.

  uv run python ag012b_direct.py briefing        the briefing as the model will read it
  uv run python ag012b_direct.py dryrun <name>   zero API: scripted model, development seeds, more than 12 replies
  uv run python ag012b_direct.py pilot           PAID: the ten episodes; refuses unless docs/agent_ag012b/protocol.json is frozen"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_coder as C1  # noqa: E402
import ag012_direct as D  # noqa: E402

EXPERIMENT, PROTOCOL, OUT = "AG012B", ROOT / "docs/agent_ag012b/protocol.json", ROOT / "traces/ag012b"
LIMITS = {**D.LIMITS, "max_turns": 36}
assert {k for k in LIMITS if LIMITS[k] != D.LIMITS[k]} == {"max_turns"}          # the one controlled change
ORDER, PROVIDER = D.ORDER, D.PROVIDER
D.LIMITS, D.EXPERIMENT = LIMITS, EXPERIMENT                                    # in THIS process: the briefing's reply count and the ledger key; ag012_direct.py itself is not edited


def series(server, cases, model_step, out_dir, ledger, budget=None):
    return D.run_series(server, cases, model_step, out_dir, ledger, limits=LIMITS, budget=budget)


def dryrun(name):
    """Zero API: fifteen scripted cells (more than AG012's 12 replies) through the paid path, development seeds, private ledger."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "budget.json").write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {EXPERIMENT: 6.0}}))
    n = {"i": 0}

    def step(system, messages, tools):
        n["i"] += 1
        if n["i"] % 16 == 0:
            return C1.fake_response(("tool", "finish", {"summary": "dry run"}), usage=(1500, 300))
        return C1.fake_response(("tool", "run_python", {"code": "k = globals().get('k', 0) + 1\nprint(k, sim.observe()['steps_used'])"}), usage=(1500, 300))
    srv = D.Server(d / "server.jsonl", D.DEV_RANGE)
    try:
        rows = series(srv, [(3, 6000), (7, 6001)], step, d, str(d / "ledger.json"), budget=str(d / "budget.json"))
    finally:
        srv.close()
    print(json.dumps([{k: r.get(k) for k in ("size", "seed", "turns", "end", "estimated_cost_usd", "cells")} for r in rows]))


def frozen_protocol():
    p = json.loads(PROTOCOL.read_text()) if PROTOCOL.exists() else {}
    if not str(p.get("status", "")).startswith("FROZEN"):
        sys.exit("the AG012-B protocol is not frozen")
    bad = [f for f, h in p["files_sha256"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    if p["limits"] != LIMITS or p["episode_order"] != [list(x) for x in ORDER] or p["provider"] != PROVIDER:
        sys.exit("the code does not match the frozen protocol")
    return p


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["briefing"]:
        s = D.Server(OUT / "briefing_server.jsonl", D.DEV_RANGE)
        try:
            s.call("reset", family=D.FAMILY, size=3, seed=6000)
            print(D.briefing(s.call("available_actions")["actions"]))
        finally:
            s.close()
    elif len(a) == 2 and a[0] == "dryrun":
        dryrun(a[1])
    elif a == ["pilot"]:
        frozen_protocol()
        if (OUT / "pilot" / "rows.jsonl").exists():
            sys.exit("AG012-B has been run: it is not repeated")
        srv = D.Server(OUT / "pilot" / "server.jsonl", D.PILOT_RANGE)
        try:
            series(srv, ORDER, C1.claude_step(LIMITS), OUT / "pilot", str(ROOT / "traces/campaign/ledger.json"))
        finally:
            srv.close()
    else:
        sys.exit(__doc__)
