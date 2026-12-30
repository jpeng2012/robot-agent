#!/usr/bin/env python3
"""SCALE001-M8-R1: trusted resource accounting for the outer loop (pure Python; makes no model call itself).

Every operation that can cost something is RESERVED before it starts and SETTLED when it ends, in one append-only,
hash-chained ledger that lives outside every proposer workspace and every sandbox:

  reserve(kind, who, bound)   refused (Refused) unless spent + open reservations + bound stays within the budget that
                              a person authorized; nothing is started on a refusal
  settle(rid, status, ...)    actual use. A model call is charged from the token usage the API RESPONSE reports, priced
                              with the project price table; a failed or interrupted operation without a usage report is
                              charged at its bound (never at zero)
  model_step(who, cfg, step)  wraps a model_step(system, messages, tools) so that each request is reserved at the
                              pessimistic pre-call bound (scale001_m3_coder.cost_bound) and settled from the response

KINDS: meta_proposer_call, inner_coder_call, evaluation_model_call, simulator_run. Nothing here reads what a proposer,
a harness candidate or generated code reports about itself: the numbers come from the API response object and from
the trusted tool host. A reservation that was never settled (crash, kill) is closed as `interrupted` at its bound the
next time the ledger is opened.

The budget is fixed when the ledger is created and is part of its first row; reopening with another budget is refused.
No candidate-reachable value enters it (m8_harness has no key for it)."""
import hashlib
import json
import math
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from robot_agent.coding_agent import PRICES, estimate_cost  # noqa: E402

VERSION = "m8-meter/1"
KINDS = ("meta_proposer_call", "inner_coder_call", "evaluation_model_call", "simulator_run")
LIMITED = ("api_usd", "gpu_h", "simulator_runs")
RESOURCES = LIMITED + ("model_calls", "wall_s")
TOKENS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
GENESIS = "0" * 64


class Refused(Exception):
    """The reservation would exceed the authorized budget; the operation must not start."""


class LedgerError(Exception):
    pass


def _num(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def _res(r):
    if not isinstance(r, dict) or set(r) - set(RESOURCES) or not all(_num(v) for v in r.values()):
        raise ValueError("resources: finite non-negative numbers for " + ", ".join(RESOURCES))
    return {k: r.get(k, 0) for k in RESOURCES}


def read(path):
    """The verified rows of a ledger. LedgerError if a line is not JSON, the chain is broken or a row was edited."""
    rows, prev = [], GENESIS
    for i, line in enumerate(Path(path).read_text().splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise LedgerError(f"ledger row {i}: not JSON") from None
        if not isinstance(row, dict) or row.get("prev") != prev or row.get("n") != i:
            raise LedgerError(f"ledger row {i}: chain broken")
        prev = hashlib.sha256(line.encode()).hexdigest()
        rows.append(row)
    return rows, prev


class Meter:
    def __init__(self, path, budget, disk_paths=()):
        self.path, self.disk_paths = Path(path), [Path(p) for p in disk_paths]
        if not isinstance(budget, dict) or set(budget) != {"authorized_by", *LIMITED} or not all(_num(budget[k]) for k in LIMITED) or not str(budget["authorized_by"]).strip():
            raise ValueError("budget: authorized_by, api_usd, gpu_h, simulator_runs (set by a person)")
        self.budget = budget
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
            self._append({"event": "open", "version": VERSION, "budget": budget, "prices": {m: PRICES[m] for m in sorted(PRICES)}})
        rows, _ = read(self.path)
        if not rows or rows[0].get("event") != "open" or rows[0]["budget"] != json.loads(json.dumps(budget)):
            raise LedgerError("this ledger was opened with another budget; a ledger is reopened only with the same one")
        for rid, row in self._open(rows).items():                       # a crash left it open: charged at the bound, never at zero
            self._append({"event": "settle", "rid": rid, "kind": row["kind"], "who": row["who"], "status": "interrupted", "charged": row["bound"], "note": "never settled; closed at its bound on reopen"})

    # ------------------------------------------------------------------ ledger
    def _append(self, row):
        rows, prev = read(self.path)
        line = json.dumps({"n": len(rows), "t": round(time.time(), 3), **row, "prev": prev}, sort_keys=True, allow_nan=False)
        with open(self.path, "a") as f:
            f.write(line + "\n")
        return len(rows)

    @staticmethod
    def _open(rows):
        o = {r["rid"]: r for r in rows if r.get("event") == "reserve"}
        for r in rows:
            if r.get("event") == "settle":
                o.pop(r["rid"], None)
        return o

    def head(self):
        """sha256 of the last row: what a seal stores to pin the ledger's state."""
        return read(self.path)[1]

    def mark(self):
        return len(read(self.path)[0])

    def since(self, mark=0, kinds=None):
        """Settled use from row `mark` on (optionally only some kinds), plus token totals and the rows' statuses.
        Two accounts, never mixed: the RESOURCES keys are the AUTHORIZATION account (what was charged against the
        budget; a failed operation is charged at its bound). `elapsed_s` is the CONSUMPTION account for time: wall
        time from reservation to settlement of every operation, failed ones included (an upper bound on the GPU
        time it could have used); `charged_at_bound` counts the operations whose charge is the bound, not a measurement."""
        every = read(self.path)[0]
        t0 = {r["rid"]: r["t"] for r in every if r.get("event") == "reserve"}
        rows = [r for r in every[mark:] if r.get("event") == "settle" and (kinds is None or r["kind"] in kinds)]
        out = {k: round(sum(r["charged"].get(k, 0) for r in rows), 6) for k in RESOURCES}
        out["simulator_runs"], out["model_calls"] = int(out["simulator_runs"]), int(out["model_calls"])
        return {**out, "tokens": {k: sum((r.get("tokens") or {}).get(k, 0) for r in rows) for k in TOKENS}, "not_ok": sum(r["status"] != "ok" for r in rows),
                "disk_bytes": sum(r.get("disk_bytes", 0) for r in rows), "by_kind": {k: sum(r["kind"] == k for r in rows) for k in KINDS},
                "elapsed_s": round(sum(r["t"] - t0[r["rid"]] for r in rows if r["status"] != "interrupted"), 2), "charged_at_bound": sum(r["status"] != "ok" for r in rows)}

    def spent(self):
        return {k: self.since(0)[k] for k in RESOURCES}

    def committed(self):
        """Spent plus the bounds of reservations still open: what a new reservation is checked against."""
        rows = read(self.path)[0]
        s = self.spent()
        return {k: s[k] + sum(r["bound"].get(k, 0) for r in self._open(rows).values()) for k in LIMITED}

    def _disk(self):
        return sum(f.stat().st_size for p in self.disk_paths if p.exists() for f in p.rglob("*") if f.is_file() and not f.is_symlink())

    # ------------------------------------------------------------------ operations
    def reserve(self, kind, who, bound):
        if kind not in KINDS or not isinstance(who, str) or not who:
            raise ValueError("reserve: kind and who")
        bound = _res(bound)
        c = self.committed()
        over = [k for k in LIMITED if c[k] + bound[k] > self.budget[k] + 1e-12]
        if over:
            self._append({"event": "refused", "kind": kind, "who": who, "bound": bound, "over": over})
            raise Refused(f"{kind}: bound exceeds the authorized budget on {over}")
        rid = f"r{self.mark():06d}"
        self._append({"event": "reserve", "rid": rid, "kind": kind, "who": who, "bound": bound, "disk_before": self._disk()})
        return rid

    def settle(self, rid, status, used=None, tokens=None, note=None):
        rows = read(self.path)[0]
        row = self._open(rows).get(rid)
        if row is None or status not in ("ok", "failed", "interrupted"):
            raise LedgerError("settle: no such open reservation, or status")
        charged = _res(used) if used is not None else row["bound"]      # no trusted usage report: the bound
        self._append({"event": "settle", "rid": rid, "kind": row["kind"], "who": row["who"], "status": status, "charged": charged, "over_bound": [k for k in LIMITED if charged[k] > row["bound"][k] + 1e-12],
                      **({"tokens": {k: int(tokens.get(k, 0)) for k in TOKENS}} if tokens else {}), "disk_bytes": max(0, self._disk() - row["disk_before"]), **({"note": str(note)[:200]} if note else {})})
        return charged

    def model_step(self, who, cfg, step, kind="inner_coder_call", remaining=None):
        """A model_step that cannot run unreserved. Usage and price come from the response and the price table.
        `remaining()` is the caller's own allowance in USD; a request whose bound exceeds it is refused before it is sent."""
        import scale001_m3_coder as M3
        from ag001_coder import _usage
        prev = {"v": None}

        def metered(system, messages, tools):
            bound, toks = M3.cost_bound(cfg, system, messages, tools, prev["v"])
            if remaining is not None and bound > remaining():
                raise Refused(f"{who}: the next request could cost {bound:.4f}, more than the {remaining():.4f} left of its own allowance")
            rid = self.reserve(kind, who, {"api_usd": bound, "model_calls": 1})
            t = time.time()
            try:
                r = step(system, messages, tools)
            except BaseException as e:
                self.settle(rid, "failed", note=f"request raised {type(e).__name__}; charged at the bound")
                raise
            u = _usage(r)
            cost = estimate_cost(cfg["model"], u)
            self.settle(rid, "ok", None if cost is None else {"api_usd": cost, "model_calls": 1, "wall_s": round(time.time() - t, 2)}, tokens=u, note=None if cost is not None else "model not in the price table; charged at the bound")
            prev["v"] = {"tokens": toks, "t": time.time()}
            return r
        return metered
