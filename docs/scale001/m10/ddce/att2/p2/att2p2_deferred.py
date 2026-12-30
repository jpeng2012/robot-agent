"""ATT2-P2 deferred diagnosis (Amendment 1, architecture B). Imports the audited P2 files and changes none of them.

In the deployed episode a refusal that the frozen stack would diagnose is only *captured* (`DeferredStack._diagnose`):
the §5.1 snapshot S (the same roots as the online stack), a historical copy of the authorization registry, direct
reads of the E0 inputs and their digest, the deployed step index, and the stack's bookkeeping. A capture renders
nothing, steps nothing and draws no random number; TT-C checks this against the hashed state and the backend's
renderer and step counters.

After the deployed loop has returned (`run_deferred`), for each capture in order:
  TT-DR  restore S; its hash must be S's (a failure stops before any probe);
  TT-P   control branches A and A2 (restore S, replay window W), restore S;
         the frozen diagnosis `att2p2_probe.Stack._diagnose` unchanged (own snapshot, E0, probe chain, G0-DI attempts,
         restore with NI/LG checks), with its snapshot hash and E0 checked against the capture;
         diagnostic branch B: replay W from the restored state; restore S;
  fidelity (optional, descriptive): the backend's depth-observation diagnostic on the restored S; restore S.

Authorization isolation:
  - the live registry is never restored or edited after the episode; its digest must be unchanged at the end;
  - the G0-DI attempts run against a *historical* registry: a deep copy taken at capture, whose tokens are new objects
    (the live registry refuses them by identity) and which is ended and dropped after its one diagnosis;
  - for the whole deferred phase every executor reference the stack holds (`H.move`, the stack's `below` and `raw`
    entries) is a guard that raises SafetyStop, so no move can be dispatched even if a gate wrongly allowed one;
  - controlled replay steps the simulator directly with recorded actions inside `PHASE == "replay"`, never through
    the executor and never with a token;
  - `finally` puts back the executor references, the live registry, the bookkeeping and PHASE, also after exceptions.

TT-P windows: "continuation" = the first REPLAY_STEPS deployed actions after S; "surrogate" (no deployed action after
S, e.g. a terminal refusal) = the last deployed move's first REPLAY_STEPS actions before S, replayed from S (D0's rule);
"empty" = neither exists. A window counts as evidence only if it is non-empty and the replay changed the physical
state ("nontrivial"); an empty or trivial window is recorded as not exercised, never as a pass."""
import contextlib
import copy
import hashlib
import json

import att2p2_auth as auth
import att2p2_probe as P
import att2p2_state as state

BOOK = ("steps", "moved", "n_moves", "plan_at_moves", "moved_before_replan", "last_plan", "diagnosed", "diag_key")
REPLAY_STEPS = 150                                                      # D0's window length (fixed, not tuned)
TTP_FIELDS = ("mj", "act", "warm", "ctl", "contacts", "qpos", "qvel", "ctrl")
PHASE = {"name": "deployed"}                                            # "deployed" | "deferred" | "replay"


def _sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=repr).encode()).hexdigest()


def registry_digest(reg):
    """Everything the gate decides on, plus the log: a change anywhere changes the digest."""
    return _sha({"t": {n: [s["state"], s["next"], s["episode"], s["plan_seq"], s["digest"], s["bounds"], s["binding"], id(s["token"])]
                       for n, s in sorted(reg._t.items())}, "current": reg._current, "episode": reg.episode, "log": reg.log})


def surrogate_window(acts, events, n=REPLAY_STEPS):
    """The last deployed move's first n actions (steps after it: deployed overviews); else the last n. Same rule as
    d0_run.replay_window (a test checks the two agree)."""
    k = len(acts)
    mv = [j for j, e in enumerate(events) if e["event"] == "move"]
    if mv:
        after = sum(int(e.get("steps", 0)) for e in events[mv[-1] + 1:] if e["event"] == "overview")
        start = k - after - int(events[mv[-1]]["steps"])
        if 0 <= start < k:
            return start, list(acts[start:start + n]), "last deployed move"
    start = max(0, k - n)
    return start, list(acts[start:]), "last recorded actions"


def ttp_window(acts, step_at_S, events_at_S, n=REPLAY_STEPS):
    after = list(acts[step_at_S:step_at_S + n])
    if after:
        return {"kind": "continuation", "start": int(step_at_S), "actions": after, "source": "deployed actions after S"}
    start, w, src = surrogate_window(acts[:step_at_S], events_at_S, n)
    if w:
        return {"kind": "surrogate", "start": int(start), "actions": w, "source": src}
    return {"kind": "empty", "start": None, "actions": [], "source": "no deployed action recorded"}


def first_index(a, b):
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_branches(a, b):
    """a, b: {"rows": [per-step field dicts], "end": end hash}. Identical only if every field at every step and the end hash agree."""
    first = {f: first_index([r.get(f) for r in a["rows"]], [r.get(f) for r in b["rows"]]) for f in TTP_FIELDS}
    return {"identical": all(v is None for v in first.values()) and a["end"] == b["end"] and len(a["rows"]) == len(b["rows"]),
            "first_differing_step": first, "end_equal": a["end"] == b["end"], "steps": [len(a["rows"]), len(b["rows"])]}


@contextlib.contextmanager
def replay_phase():
    prev = PHASE["name"]
    PHASE["name"] = "replay"
    try:
        yield
    finally:
        PHASE["name"] = prev


class DeferredStack(P.Stack):
    """The frozen stack with capture-only refusals in the episode and the frozen diagnosis after it.

    Optional attributes set by the runner: `actions()` (the deployed actions so far), `step_count()` (their number),
    `live_digests()` (per deployed step physics digests, for the descriptive A-vs-live comparison) and
    `fidelity(stack, cap, S, trace)` (the depth-observation diagnostic). Backend methods used when present:
    `render_calls()`, `step_calls()` (TT-C), `replay_step(sim, a)` and `step_fields(sim)` (TT-P)."""
    actions = step_count = live_digests = fidelity = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.captures, self.in_deferred, self.deferred_done, self.live_chain_calls = [], False, False, 0
        self.deferred_auth_log, self.outer_auth, self._live_reg = [], None, None

    def _counters(self):
        return {k: f() for k in ("render_calls", "step_calls") if callable(f := getattr(self.B, k, None))}

    # -------------------------------------------------------------- in the episode: capture only
    def _diagnose(self, m, i, st, tgt, kind, site):
        if self.in_deferred:
            return super()._diagnose(m, i, st, tgt, kind, site)
        if self.deferred_done:
            raise P.SafetyStop("a capture after the deferred phase")
        sim, c0, r0 = m.sim, self._counters(), registry_digest(self.reg)
        book = {k: copy.deepcopy(getattr(self, k)) for k in BOOK}
        caller = {self.B.plan_sites[1]: "replan"}.get(site, "terminal" if kind == "refused_move" else "plan")
        self.diagnosed += kind == "refused_move"                       # the refusal limit in `_refusal` applies in the episode
        self.traces.append({"caller": caller, "placeholder": True})     # `_refusal` may append "+terminal" to it
        try:
            S = state.Snapshot(self.B, sim, self._roots(m))
            t, cur, prev = copy.deepcopy((self.reg._t, self.reg._current, self.prev_tok))   # one memo: token identities kept within the copy
        except Exception as e:
            raise P.SafetyStop(f"capture failed at {self.key}: {e!r}"[:500])
        live = {"rad": P._f(m.rad), "obstacles": [P._f(o) for o in getattr(m._f052, "obstacles", [])], "look_index": int(sim.look_id), "st": P._st(st)}
        cap = {"S": S, "m": m, "i": i, "st": copy.deepcopy(st), "tgt": copy.deepcopy(tgt), "kind": kind, "site": site, "book": book,
               "historical_registry": {"t": t, "current": cur, "prev_tok": prev, "episode": self.reg.episode},
               "events_len": len(self.events), "obs_len": len(self.obs), "live": live, "evidence_digest": _sha(live),
               "step_index": int(self.step_count()) if callable(self.step_count) else None}
        c1 = self._counters()
        cap["transparency"] = {"state_hash_equal": S.digest_now() == S.hash, "counters_before": c0, "counters_after": c1,
                               "counters_equal": c1 == c0, "registry_unchanged": registry_digest(self.reg) == r0}
        cap["capture_transparent"] = all(v for k, v in cap["transparency"].items() if k in ("state_hash_equal", "counters_equal", "registry_unchanged"))
        self.captures.append(cap)
        if not cap["capture_transparent"]:
            raise P.SafetyStop(f"a capture changed the deployed state at {self.key}: {cap['transparency']}"[:500])

    def _chain(self, *a, **kw):
        if not self.in_deferred:                                       # never in the deployed episode (TT-S)
            self.live_chain_calls += 1
            raise P.SafetyStop("probe chain inside the deployed episode")
        return super()._chain(*a, **kw)

    # -------------------------------------------------------------- after the episode
    def _no_dispatch(self, *a, **kw):
        raise P.SafetyStop("a move reached the executor during the deferred phase")

    def _restore_or_stop(self, S, what):
        ok, bad = S.restore()
        if not ok or bad:
            raise P.SafetyStop(f"restore failed after {what} at {self.key}: {bad}"[:500])

    def _branch(self, sim, actions, S):
        rows = []
        with replay_phase():
            for a in actions:
                self.B.replay_step(sim, a)
                rows.append(self.B.step_fields(sim))
        return {"rows": rows, "end": S.digest_now()}

    def _historical(self, cap):
        h = copy.copy(self._live_reg)                                   # shares only the bound-constant reader and site sets
        hr = cap["historical_registry"]
        h._t, h._current, h.episode, h.log = hr["t"], hr["current"], hr["episode"], []
        return h, hr["prev_tok"]

    def run_deferred(self):
        """After the deployed loop has returned and the stack is uninstalled; before `record_check` and references."""
        if self.deferred_done or self.in_deferred:
            raise P.SafetyStop("the deferred phase runs once per episode")
        B, live_reg = self.B, self.reg
        self._live_reg = live_reg
        live_digest = registry_digest(live_reg)
        held_exec = (B.H.move, self.below.get("move"), self.raw.get("move"))
        events, obs, held = self.events, self.obs, self.traces
        end_book, end_prev = {k: getattr(self, k) for k in BOOK}, self.prev_tok
        acts = list(self.actions()) if callable(self.actions) else None
        live_d = list(self.live_digests()) if callable(self.live_digests) else None
        self.traces, self.snapshots, self.in_deferred = [], [], True
        PHASE["name"] = "deferred"
        B.H.move = self.below["move"] = self.raw["move"] = self._no_dispatch
        try:
            for ph, cap in zip(held, self.captures):
                self._one(ph, cap, events, obs, acts, live_d, end_book)
        finally:
            B.H.move, self.below["move"], self.raw["move"] = held_exec
            self.reg, self.events, self.obs, self.in_deferred, self.deferred_done = live_reg, events, obs, False, True
            for k, v in end_book.items():
                setattr(self, k, v)
            self.prev_tok = end_prev
            PHASE["name"] = "deployed"
            flags = dict(auth.FLAGS)
            self.outer_auth = {"live_registry_unchanged": registry_digest(live_reg) == live_digest, "flags_clear": not any(flags.values()),
                               "executor_restored": (B.H.move, self.below.get("move"), self.raw.get("move")) == held_exec, "flags": flags}
        if not all(v for k, v in self.outer_auth.items() if k != "flags"):
            raise P.SafetyStop(f"outer authorization state not restored at {self.key}: {self.outer_auth}"[:500])

    def _one(self, ph, cap, events, obs, acts, live_d, end_book):
        m, S, sim = cap["m"], cap["S"], cap["m"].sim
        for k, v in cap["book"].items():
            setattr(self, k, copy.deepcopy(v))
        self.events, self.obs = events[:cap["events_len"]], obs[:cap["obs_len"]]
        ok, bad = S.restore()
        dr = {"restore_hash_equal": bool(ok), "restore_problems": bad, "capture_transparent": cap["capture_transparent"],
              "deployed_steps_after_S": int(end_book["steps"] - cap["book"]["steps"]),
              "deployed_moves_after_S": int(end_book["n_moves"] - cap["book"]["n_moves"])}
        if not ok or bad:                                               # TT-DR: no probe from a state that is not S
            dr["passed"] = False
            self.traces.append({"key": self.key, "refusal": len(self.traces), "kind": cap["kind"], "caller": ph["caller"], "runtime": None,
                                "privileged": {}, "gates": {"deferred": dr}, "infrastructure": "deferred restore of S failed"})
            raise P.SafetyStop(f"deferred restore of S failed at {self.key}: {bad}"[:500])
        # TT-P controls A, A2 (probe-free) from S
        win = ttp_window(acts, cap["step_index"], events[:cap["events_len"]]) if acts is not None and cap["step_index"] is not None \
            else {"kind": "empty", "start": None, "actions": [], "source": "no action record"}
        can_replay = bool(win["actions"]) and callable(getattr(self.B, "replay_step", None)) and callable(getattr(self.B, "step_fields", None))
        br = {}
        if can_replay:
            start_fields = self.B.step_fields(sim)
            for b in ("A", "A2"):
                br[b] = self._branch(sim, win["actions"], S)
                self._restore_or_stop(S, f"TT-P {b}")
        # the frozen diagnosis, against a historical registry
        hist, prev = self._historical(cap)
        self.reg, self.prev_tok = hist, prev
        stop = None
        try:
            P.Stack._diagnose(self, m, cap["i"], cap["st"], cap["tgt"], cap["kind"], cap["site"])
        except P.SafetyStop as x:
            stop = x
        finally:
            hist.end_episode()
            self.deferred_auth_log.append(list(hist.log))
            self.reg = None                                             # put back by run_deferred's finally; nothing may use it here
        tr = self.traces[-1]
        tr["caller"] = ph["caller"]
        e0 = (tr.get("runtime") or {}).get("e0") or {}
        dr["online_hash_equal"] = bool(self.snapshots and self.snapshots[-1].hash == S.hash)
        dr["evidence_equal"] = _sha({k: e0.get(k) for k in cap["live"]}) == cap["evidence_digest"]
        dr["passed"] = bool(dr["capture_transparent"] and dr["online_hash_equal"] and dr["evidence_equal"])
        tr["gates"]["deferred"] = dr
        if stop is not None:
            raise stop
        # TT-P diagnostic branch B: the same replay right after the probe chain's own restore
        ttp = {"window": {k: win[k] for k in ("kind", "start", "source")}, "steps": len(win["actions"]), "replayed": can_replay}
        if can_replay:
            br["B"] = self._branch(sim, win["actions"], S)
            self._restore_or_stop(S, "TT-P B")
            ttp["nontrivial"] = bool(br["A"]["rows"]) and br["A"]["rows"][-1].get("mj") != start_fields.get("mj")
            ttp["A_vs_A2"], ttp["A_vs_B"] = compare_branches(br["A"], br["A2"]), compare_branches(br["A"], br["B"])
            ttp["exercised"] = win["kind"] in ("continuation", "surrogate") and ttp["nontrivial"]
            ttp["identical"] = ttp["A_vs_A2"]["identical"] and ttp["A_vs_B"]["identical"]
            if win["kind"] == "continuation" and live_d is not None:     # descriptive only: a pure action replay may differ at move boundaries
                live = live_d[win["start"]:win["start"] + len(win["actions"])]
                ttp["A_vs_live_first_differing_step"] = first_index([r.get("mj") for r in br["A"]["rows"]], live)
        else:
            ttp.update({"exercised": False, "identical": None, "why_not": "empty window" if not win["actions"] else "backend cannot replay"})
        tr["gates"]["tt_p"] = ttp
        if self.fidelity is not None:                                   # descriptive; never read by an arm
            try:
                tr["fidelity"] = self.fidelity(self, cap, S, tr)
            except P.SafetyStop:
                raise
            except Exception as e:
                tr["fidelity"] = {"available": False, "why": f"{type(e).__name__}: {e}"[:300]}
            self._restore_or_stop(S, "fidelity")
        if not dr["passed"]:
            raise P.SafetyStop(f"TT-DR failed at {self.key} refusal {tr['refusal']}: {dr}"[:500])
