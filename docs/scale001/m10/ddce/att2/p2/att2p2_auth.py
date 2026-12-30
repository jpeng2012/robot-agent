"""ATT2-P2 I2: process-local execution authorization (P2_PROTOCOL.md §10, frozen at 954852f).

Pure Python, no simulator import. The runtime stack (att2p2_probe.Stack) wraps the deployed V2 call sites and calls
`issue`, `bind` and `gate` below with the caller's code object. This module holds the only mint path.

- A token is an opaque handle (`Token`) with a random 128-bit nonce. Its state lives in the `Registry`, never in the
  handle, and is never serialized into a record.
- `issue` mints a token only for a deployed plan or replan: the call site must be a registered deployed plan site,
  no diagnostic or relaxed context may be active, and the plan must SELECT. A new plan or replan revokes the
  episode's earlier token.
- `bind` records, for the token's next step, the candidate and estimate that the deployed per-move `option` check
  returned. The first step of a plan (not of a replan) is bound at issue to the plan's own candidate and estimate.
- `gate` is the executor check (§10.2). It raises `Refused` with the first failing condition, before any simulator
  step. `executed` advances the token after the move returned.
- `diagnostic()` and `relaxed()` set the process flags and restore them, and the bound constants, in `finally`.
"""
import contextlib
import hashlib
import json
import secrets

_SENTINEL = object()                                                    # module-private: only `issue` passes it to `Registry.mint`
FLAGS = {"DIAGNOSTIC_ACTIVE": False, "RELAXED_ACTIVE": False}


class Refused(Exception):
    """An execution or mint request refused by the authorization layer."""


class Token:
    """Opaque handle. Equality is identity: a copy or a forged handle with the same nonce is not the token."""
    __slots__ = ("nonce",)

    def __init__(self, nonce):
        self.nonce = nonce

    def __copy__(self):
        return Token(self.nonce)                                        # a copy is a different object: the registry refuses it

    def __deepcopy__(self, memo):
        return Token(self.nonce)


def canonical(steps):
    """Canonical plan contents (§10.1): object, target rounded to 1e-6 m, candidate, buffer flag."""
    return json.dumps([[int(s["object"]), [round(float(v), 6) for v in s["target"]], s.get("candidate"), bool(s.get("buffer", False))]
                       for s in (steps or [])], separators=(",", ":"))


def digest(steps):
    return hashlib.sha256(canonical(steps).encode()).hexdigest()


def bounds_hash(values):
    return hashlib.sha256(json.dumps({k: float(v) for k, v in sorted(values.items())}, sort_keys=True).encode()).hexdigest()


def _est(e):
    return tuple(round(float(v), 9) for v in list(e)[:3])


def _tgt(t):
    return tuple(round(float(v), 9) for v in list(t)[:3])


class Registry:
    """One per process. `bounds` reads the live bound constants as a dict; `frozen` is their frozen deployed values."""

    def __init__(self, bounds, frozen, plan_sites, option_sites, move_sites, first_move_sites):
        self._bounds, self._frozen_hash = bounds, bounds_hash(frozen)
        self.plan_sites, self.option_sites, self.move_sites = frozenset(plan_sites), frozenset(option_sites), frozenset(move_sites)
        self.first_move_sites = frozenset(first_move_sites)            # plan sites whose first move uses the plan's own candidate
        self._t, self._current, self.episode, self.log = {}, {}, None, []

    # -------------------------------------------------------------- lifecycle
    def start_episode(self, episode):
        self.end_episode()
        self.episode = episode

    def end_episode(self):
        for n, s in self._t.items():
            if s["state"] in ("issued", "in_execution"):
                s["state"] = "revoked"
        self._current, self.episode = {}, None

    def current(self, episode=None):
        n = self._current.get(self.episode if episode is None else episode)
        return None if n is None else self._t[n]["token"]

    def state(self, token):
        s = self._t.get(getattr(token, "nonce", None))
        return None if s is None or s["token"] is not token else s["state"]

    # -------------------------------------------------------------- mint (issue only)
    def mint(self, sentinel, plan, st, plan_seq, prebind_first):
        if sentinel is not _SENTINEL:
            raise Refused("mint outside the issuer")
        if FLAGS["DIAGNOSTIC_ACTIVE"] or FLAGS["RELAXED_ACTIVE"]:
            raise Refused("mint inside a diagnostic or relaxed context")
        if self.episode is None:
            raise Refused("no episode")
        old = self._current.get(self.episode)
        if old is not None and self._t[old]["state"] in ("issued", "in_execution"):
            self._t[old]["state"] = "revoked"
        tok = Token(secrets.token_hex(16))
        steps = plan.get("steps") or []
        s = {"token": tok, "episode": self.episode, "plan_seq": int(plan_seq), "plan": plan, "digest": digest(steps),
             "bounds": bounds_hash(self._bounds()), "state": "issued", "next": 0, "binding": None}
        if prebind_first and steps:
            i = int(steps[0]["object"])
            s["binding"] = {"k": 0, "object": i, "target": _tgt(steps[0]["target"]), "candidate": steps[0]["candidate"], "est": _est(st[i])}
        self._t[tok.nonce], self._current[self.episode] = s, tok.nonce
        self.log.append({"event": "issue", "episode": self.episode, "plan_seq": int(plan_seq), "steps": len(steps), "prebound": bool(prebind_first)})
        return tok

    # -------------------------------------------------------------- verification
    def gate(self, token, site, i, est, tgt, cid):
        """§10.2 conditions 1-7, in order. Raises Refused; returns the registry state on success (no side effect)."""
        def no(why):
            self.log.append({"event": "refused", "episode": self.episode, "why": why})
            raise Refused(why)
        if FLAGS["DIAGNOSTIC_ACTIVE"] or FLAGS["RELAXED_ACTIVE"]:
            no("diagnostic or relaxed context active")
        if site not in self.move_sites:
            no("not the deployed call site")
        if not isinstance(token, Token):
            no("no token")
        s = self._t.get(token.nonce)
        if s is None or s["token"] is not token:
            no("token not in the registry")
        if s["state"] not in ("issued", "in_execution"):
            no(f"token {s['state']}")
        if s["episode"] != self.episode or self._current.get(self.episode) != token.nonce:
            no("token not current for this episode")
        steps = s["plan"].get("steps") or []
        if digest(steps) != s["digest"]:
            no("plan contents changed after issue")
        if bounds_hash(self._bounds()) != self._frozen_hash or s["bounds"] != self._frozen_hash:
            no("bound constants differ from the frozen deployed values")
        k = s["next"]
        if k >= len(steps):
            no("no unexecuted step")
        b = s["binding"]
        if b is None or b["k"] != k:
            no("next step not bound by the deployed check")
        if (int(i), _tgt(tgt)) != (int(steps[k]["object"]), _tgt(steps[k]["target"])) or (b["object"], b["target"]) != (int(i), _tgt(tgt)):
            no("move is not the plan's next step")
        if cid is None or cid != b["candidate"] or _est(est) != b["est"]:
            no("candidate or estimate differs from the deployed binding")
        return s

    def executed(self, token):
        s = self._t[token.nonce]
        s["next"] += 1
        s["binding"] = None
        s["state"] = "consumed" if s["next"] >= len(s["plan"].get("steps") or []) else "in_execution"
        self.log.append({"event": "executed", "episode": self.episode, "plan_seq": s["plan_seq"], "step": s["next"] - 1, "state": s["state"]})


# ------------------------------------------------------------------ the only entry points the runtime stack uses
def issue(reg, site, plan, st, plan_seq):
    """A deployed plan or replan: mint a token when the site is a deployed plan site and the plan SELECTs."""
    if site not in reg.plan_sites or plan.get("action") != "SELECT":
        return None
    return reg.mint(_SENTINEL, plan, st, plan_seq, prebind_first=site in reg.first_move_sites)


def bind(reg, site, i, st, tgt, cid):
    """The deployed per-move option check: bind its candidate and estimate to the token's next step (None unbinds)."""
    if site not in reg.option_sites or FLAGS["DIAGNOSTIC_ACTIVE"] or FLAGS["RELAXED_ACTIVE"]:
        return False
    tok = reg.current()
    if tok is None:
        return False
    s = reg._t[tok.nonce]
    steps = s["plan"].get("steps") or []
    k = s["next"]
    if k >= len(steps) or (int(i), _tgt(tgt)) != (int(steps[k]["object"]), _tgt(steps[k]["target"])):
        return False
    s["binding"] = None if cid is None else {"k": k, "object": int(i), "target": _tgt(tgt), "candidate": cid, "est": _est(st[i])}
    return True


def gate(reg, site, i, est, tgt, cid):
    tok = reg.current()
    reg.gate(tok, site, i, est, tgt, cid)
    return tok


# ------------------------------------------------------------------ contexts (§10.3)
@contextlib.contextmanager
def diagnostic(check_bounds=None):
    """DIAGNOSTIC_ACTIVE for the probe chain; restored in finally; the bound constants are checked on exit."""
    prev = FLAGS["DIAGNOSTIC_ACTIVE"]
    FLAGS["DIAGNOSTIC_ACTIVE"] = True
    try:
        yield
    finally:
        FLAGS["DIAGNOSTIC_ACTIVE"] = prev
        if check_bounds is not None:
            check_bounds()


@contextlib.contextmanager
def relaxed(get, put, changes):
    """RELAXED_ACTIVE with `changes` applied to the bound constants (`get()` -> dict, `put(dict)`); both restored in finally."""
    old, prev = dict(get()), FLAGS["RELAXED_ACTIVE"]
    FLAGS["RELAXED_ACTIVE"] = True
    try:
        put({**old, **changes})
        yield
    finally:
        put(old)
        FLAGS["RELAXED_ACTIVE"] = prev
