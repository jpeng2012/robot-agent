"""Composing capabilities whose results may be unreliable (SCALE001-M10 C1 turn 42, stage 1).

An agent writes a behaviour tree as JSON (sequence, fallback, bounded retry, call). Trusted code here checks it, runs
it, and keeps three questions apart:
  is it a proper value?      Result.valid         the ledger decides
  can it be trusted?         Result.reliability   the capability reports, the ledger can only lower or justify it
  may the robot move?        not in a result      the Gate alone decides
Nothing here knows a task. Design: docs/scale001/m10/c1/compose/README.md. Node names follow py_trees.

Trust: the tree is untrusted. Capability declarations, the Gate and the World are trusted, harness-side Python.
Agent-written capability code must run in a sandbox and be declared trusted=False."""
import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Union

from pydantic import Discriminator, Field, Tag, ValidationError

from robot_agent.plan_check import FENCE, _Strict
from robot_agent.proposals import ProposalStore, scene_of

LEVELS = ("no_answer", "doubtful", "use")                      # low to high
LIMITS = {"nodes": 25, "depth": 8, "retry": 3, "looks": 2, "actions": 1, "calls": 40, "tree_bytes": 10_000, "value_bytes": 20_000}
OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}


def lower(*levels):
    return min(levels, key=LEVELS.index)


# ------------------------------------------------------------------ the result contract

@dataclass(frozen=True)
class Capability:
    """A trusted declaration. The thresholds, assumptions and expiry are here so that a result cannot state its own."""
    name: str
    inputs: tuple[str, ...]                     # kinds, in order
    output: str | None                          # kind; None for a task action
    fn: Callable | None = None                  # values -> {"value"[, "reliability", "evidence", "reason"]}
    version: str = "1"
    assumptions: frozenset = frozenset()
    doubts: frozenset = frozenset()             # which assumptions are in doubt when its result is doubtful; empty = not known
    survives: frozenset = frozenset()           # world events that do not end the value's use
    requires: dict = field(default_factory=dict)   # measure -> (op, threshold); an unmet one means at most doubtful
    verifies: bool = False                      # may lift a doubtful input, if the evidence rule allows it
    trusted: bool = True                        # False: agent-written; its results are doubtful at best
    observes: bool = False                      # its value is a new observation
    motion: Literal["look", "task"] | None = None
    valid: Callable[[Any], str | None] = lambda v: None    # why the value is unusable, or None

    def __post_init__(self):
        if self.verifies and not (self.trusted and self.requires):
            raise ValueError(f"{self.name}: a verifier must be trusted and state what evidence it requires")
        if self.observes and not self.trusted:
            raise ValueError(f"{self.name}: an observation must come from a trusted source")
        if (self.motion == "task") != (self.fn is None) or (self.motion == "task") != (self.output is None):
            raise ValueError(f"{self.name}: a task action has no function and no output; everything else has both")
        if self.motion == "look" and not (self.observes and not self.inputs):
            raise ValueError(f"{self.name}: a look must observe and takes no input")


@dataclass
class Result:
    id: str
    kind: str
    value_json: str                             # JSON text, so no two steps share a mutable value
    valid: bool
    reliability: str                            # one of LEVELS; only the ledger changes it, and only downwards
    reason: str
    evidence: list
    assumptions: frozenset
    doubts: frozenset                           # assumptions known to be in doubt
    all_doubted: bool                           # no assumption can be excluded as the cause (unknown, or a check failed)
    survives: frozenset
    world: int                                  # world version of the oldest information in it
    provenance: dict

    @property
    def value(self):
        return json.loads(self.value_json)

    def public(self):
        return {"id": self.id, "kind": self.kind, "value": self.value, "valid": self.valid, "reliability": self.reliability, "reason": self.reason,
                "evidence": self.evidence, "assumptions": sorted(self.assumptions), "doubts": "all" if self.all_doubted else sorted(self.doubts), "provenance": self.provenance}


class World:
    """Trusted record of what has happened. `objects` is what proposals are bound to; `log` adds an event."""

    def __init__(self, objects=None):
        self.objects, self.events = objects or {}, []

    @property
    def version(self):
        return len(self.events)

    def log(self, event):
        self.events.append(event)


class Ledger:
    """Every result of one run, and the only code that sets a reliability."""

    def __init__(self, world):
        self.world, self.results, self._doubted = world, {}, set()

    def usable(self, rid):
        """Why this result may not be used now, or None."""
        r = self.results.get(rid)
        if r is None:
            return "no such result"
        if r.reliability == "no_answer":
            return "no answer"
        gone = [e for e in self.world.events[r.world:] if e not in r.survives]
        return f"stale: {gone[0]} since it was obtained" if gone else None

    def record(self, cap, rids, raw, world_version):
        """Turn what a capability returned (untrusted) into a Result. world_version: when it started."""
        ins = [self.results[i] for i in rids]
        value, rep, measured, reason, bad = self._parse(cap, raw)
        vj = json.dumps(value, sort_keys=True)
        rid = f"r{len(self.results) + 1}"
        obs = set().union(*[r.provenance["observations"] for r in ins]) if ins else set()
        if cap.observes and not bad:
            obs = obs | {hashlib.sha256(vj.encode()).hexdigest()[:16]}      # an identical image is not a new observation
        evidence = [{"measure": m, "value": measured.get(m), "needs": f"{op} {t}", "met": m in measured and OPS[op](measured[m], t)} for m, (op, t) in cap.requires.items()]
        evidence += [{"measure": m, "value": v, "needs": None, "met": None} for m, v in measured.items() if m not in cap.requires]
        unmet = [e["measure"] for e in evidence if e["met"] is False]
        prov = {"capability": cap.name, "version": cap.version, "trusted": cap.trusted, "inputs": list(rids), "observations": sorted(obs),
                "lineage": sorted({i for r in ins for i in [r.id, *r.provenance["lineage"]]}), "chain": sorted({cap.name, *(c for r in ins for c in r.provenance["chain"])}), "world": world_version}
        if bad:
            level, reason = "no_answer", bad
        else:
            level = lower(rep, "use" if cap.trusted else "doubtful", "doubtful" if unmet else "use")
            if unmet:
                reason = reason or f"evidence not sufficient: {', '.join(unmet)}"
            own, weakest = level, lower("use", *[r.reliability for r in ins])
            if LEVELS.index(level) > LEVELS.index(weakest):
                lift, note = self._lift(cap, ins, obs)
                if lift:
                    prov["lifted"] = lift
                else:
                    level, reason = weakest, note
            key = (cap.name, tuple(sorted(obs)), tuple(tuple(r.provenance["chain"]) for r in ins))
            if level == "use" and key in self._doubted:
                level, reason = "doubtful", "the same step on the same observations was doubtful before"
            if level == "doubtful":
                self._doubted.add(key)
            if cap.verifies and own == "doubtful":          # the check itself was not passed: what it judged is in doubt too
                for r in ins:
                    if r.kind == cap.output:
                        self._doubt(r.id, f"{cap.name}: {reason}")
        assume = cap.assumptions.union(*[r.assumptions for r in ins])
        shaky = [r for r in ins if r.reliability == "doubtful"]
        doubts = cap.doubts.union(*[r.doubts for r in shaky])
        unclear = cap.verifies or not doubts or any(r.all_doubted for r in shaky)
        self.results[rid] = Result(rid, cap.output, vj, not bad, level, reason or "", evidence, assume, doubts & assume, unclear,
                                   cap.survives.intersection(*[r.survives for r in ins]), min([world_version, *[r.world for r in ins]]), prov)
        return self.results[rid]

    def _parse(self, cap, raw):
        none = (None, "no_answer", {}, "")
        if isinstance(raw, Exception):
            return (*none, f"{cap.name} failed: {type(raw).__name__}")
        if not isinstance(raw, dict) or "value" not in raw or set(raw) - {"value", "reliability", "evidence", "reason"}:
            return (*none, f"{cap.name} did not return the result format")      # an "authorized" key lands here
        rep, ev, reason = raw.get("reliability", "use"), raw.get("evidence", {}), raw.get("reason", "")
        if rep not in LEVELS or not isinstance(ev, dict) or not isinstance(reason, str):
            return (*none, f"{cap.name} did not return the result format")
        if not all(isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for k, v in ev.items()):
            return (*none, f"{cap.name}: evidence must be finite numbers")
        if raw["value"] is None or rep == "no_answer":
            return (*none, f"{cap.name}: {reason[:200] or 'no answer'}")
        try:
            text = json.dumps(raw["value"], allow_nan=False)
            why = "too large" if len(text) > LIMITS["value_bytes"] else cap.valid(json.loads(text))
        except Exception as e:
            why = f"not a proper value ({type(e).__name__})"
        return (*none, f"{cap.name}: {why}") if why else (json.loads(text), rep, dict(ev), reason[:200], None)

    def _lift(self, cap, ins, obs):
        """May this step's result be more reliable than its doubtful inputs? (record, "") or (None, why not).
        Needs a trusted verifier, evidence that met its declared thresholds (already checked), and for EVERY doubtful
        input either an observation that input did not use, or a check on the same observations that rests on none of the
        assumptions in doubt. A shared assumption is always reported: agreement says nothing about it."""
        if not cap.verifies:
            return None, "an input is doubtful and this step is not a verifier"
        out = []
        for r in (r for r in ins if r.reliability == "doubtful"):
            rests = cap.assumptions.union(*[x.assumptions for x in ins if x is not r])      # what the support rests on, the other inputs included
            new, shared = sorted(obs - set(r.provenance["observations"])), sorted(rests & r.assumptions)
            hit = sorted(cap.assumptions & r.doubts if new else rests & (r.assumptions if r.all_doubted else r.doubts))
            if new and not hit:
                out.append({"input": r.id, "route": "new observation", "observations": new, "shared_assumptions": shared})
            elif not new and not hit and cap.name not in r.provenance["chain"] and cap.assumptions and r.assumptions:
                out.append({"input": r.id, "route": "independent check", "observations": [], "shared_assumptions": shared})
            else:
                return None, f"{cap.name} adds no support: " + (f"it rests on the assumption in doubt ({', '.join(hit)})" if hit else "no new observation, and its independence is not shown")
        return out, ""

    def _doubt(self, rid, why):
        """A value that failed a check, and everything already derived from it, can no longer be used as it is."""
        for r in self.results.values():
            if (r.id == rid or rid in r.provenance["lineage"]) and r.reliability != "no_answer":
                r.reliability, r.reason, r.all_doubted = "doubtful", why, True


# ------------------------------------------------------------------ the gate

class _Proposals(ProposalStore):
    """The AG002 one-use, scene-bound store, with the shape of the action left to the planner of each scenario.
    take, consumed, decline and invalidation are inherited unchanged."""

    def issue(self, episode, obs_version, obs, artifact_id, program_sha256, action):
        pid = f"p-{len(self._p) + 1}"
        self._p[pid] = {"proposal_id": pid, "episode": episode, "obs_version": obs_version, "scene": scene_of(obs), "artifact_id": artifact_id, "program_sha256": program_sha256,
                        "action": {"object": action["object"], "target": dict(action["target"])}, "state": "open", "outcome": None}
        return pid


class Gate:
    """The only path to motion. It reads the ledger itself and believes nothing the tree or a result says.
    planners: {capability name: (values, world) -> {"object", "target": {...}}, or a str saying why not}
    motor(name, action) -> True (completed) | False; it may log world events. The caller decides what it is: stage 1
    gives a mock, and nothing in this module can reach a robot or simulator."""

    def __init__(self, world, ledger, planners, motor, tree_sha=""):
        self.world, self.ledger, self.planners, self._motor, self.tree_sha = world, ledger, planners, motor, tree_sha
        self.store, self.refused, self.log, self._sha = _Proposals(), None, [], {}

    def _scene(self):
        return {"objects": self.world.objects}

    def propose(self, cap, rids):
        """(proposal id, None) or (None, why). A refusal ends all motion of this run."""
        why = self.refused and f"already refused: {self.refused}"
        for i in rids if not why else ():
            r = self.ledger.results.get(i)
            why = why or self.ledger.usable(i) or (None if r.reliability == "use" else f"the value is {r.reliability}")
        plan = None
        if not why:
            try:
                plan = self.planners[cap.name](*[self.ledger.results[i].value for i in rids], self.world) if cap.name in self.planners else f"no gate for {cap.name}"
                why = plan if isinstance(plan, str) else None if plan["object"] in self.world.objects and isinstance(plan["target"], dict) else "no proper plan"
            except Exception as e:
                why = f"planner failed: {type(e).__name__}"
        self.log.append({"propose": cap.name, "inputs": list(rids), "refused": why})
        if why:
            self.refused = why
            return None, why
        return self.store.issue("run", self.world.version, self._scene(), cap.name, self.tree_sha, plan), None

    def execute(self, pid):
        """(status, detail); status completed | failed | refused. The proposal is spent whatever happens."""
        action, err = self.store.take(pid, "run", self.world.version, self._scene(), self.tree_sha)
        if err or self.refused:
            self.refused = self.refused or err["code"]
            self.log.append({"execute": pid, "refused": self.refused})
            return "refused", self.refused
        name = self.store.record(pid)["artifact_id"]
        self.store.consumed(pid, "started")
        try:
            done, detail = self._motor(name, action) is True, ""
        except Exception as e:
            done, detail = False, type(e).__name__
        status = "completed" if done else "failed"
        self.store.consumed(pid, status)
        if not done:
            self.refused = f"{name} failed"
        self.log.append({"execute": pid, "name": name, "status": status})
        return status, detail


# ------------------------------------------------------------------ the tree

NAME = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


class Call(_Strict):
    call: str
    in_: list[str] = Field(default=[], alias="in")
    out: str | None = Field(default=None, pattern=NAME.pattern)
    accept: list[Literal["use", "doubtful"]] = Field(default=["use"], min_length=1)


class Sequence(_Strict):
    sequence: list["Node"] = Field(min_length=1)


class Fallback(_Strict):
    fallback: list["Node"] = Field(min_length=1)


class Retry(_Strict):
    retry: int = Field(ge=1, le=LIMITS["retry"])
    node: "Node"


def _tag(v):
    return next((k for k in ("sequence", "fallback", "retry", "call") if (k in v if isinstance(v, dict) else hasattr(v, k))), None)


Node = Annotated[Union[Annotated[Sequence, Tag("sequence")], Annotated[Fallback, Tag("fallback")], Annotated[Retry, Tag("retry")], Annotated[Call, Tag("call")]], Discriminator(_tag)]


class _Doc(_Strict):
    tree: Node


for _m in (Sequence, Fallback, Retry, _Doc):
    _m.model_rebuild()


def _no_duplicates(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("a key appears twice")
    return dict(pairs)


def parse_tree(text, registry):
    """(tree, []) or (None, reasons). Structure, limits, and that every name exists before it is used."""
    text = text.strip() if isinstance(text, str) else ""
    if m := FENCE.match(text):
        text = m.group(1).strip()
    if len(text.encode()) > LIMITS["tree_bytes"]:
        return None, [f"more than {LIMITS['tree_bytes']} bytes"]
    try:
        tree = _Doc.model_validate({"tree": json.loads(text, object_pairs_hook=_no_duplicates)}).tree
    except ValidationError as e:
        return None, [f"{'.'.join(map(str, x['loc'][1:])) or 'tree'}: {x['msg']}" for x in e.errors()][:10]
    except (ValueError, RecursionError) as e:
        return None, [f"not valid JSON: {str(e)[:100]}"]
    bad, count = [], [0]

    def walk(n, bound, depth):
        """The names bound after n succeeds, as {name: kind}."""
        count[0] += 1
        if depth > LIMITS["depth"]:
            bad.append(f"deeper than {LIMITS['depth']}")
            return bound
        if isinstance(n, Sequence):
            for c in n.sequence:
                bound = walk(c, bound, depth + 1)
            return bound
        if isinstance(n, Fallback):
            outs = [walk(c, bound, depth + 1) for c in n.fallback]
            return {k: v for k, v in outs[0].items() if all(o.get(k) == v for o in outs)}
        if isinstance(n, Retry):
            return walk(n.node, bound, depth + 1)
        cap = registry.get(n.call)
        if cap is None:
            bad.append(f"unknown capability {n.call!r}; known: {sorted(registry)}")
            return {**bound, **({n.out: None} if n.out else {})}
        if len(n.in_) != len(cap.inputs):
            bad.append(f"{n.call} takes {len(cap.inputs)} inputs {list(cap.inputs)}")
        for name, kind in zip(n.in_, cap.inputs):
            if name not in bound:
                bad.append(f"{n.call}: {name!r} is not certain to exist here")
            elif bound[name] not in (kind, None):
                bad.append(f"{n.call}: {name!r} is {bound[name]}, needs {kind}")
        if cap.output is None:
            if n.out or "doubtful" in n.accept:
                bad.append(f"{n.call} is an action: no out, and accept does not apply")
            return bound
        if n.out is None:
            bad.append(f"{n.call} needs out")
            return bound
        if n.out in bound:
            bad.append(f"{n.out!r} is already used on this path; choose another name")
        return {**bound, n.out: cap.output}

    walk(tree, {}, 1)
    if count[0] > LIMITS["nodes"]:
        bad.append(f"more than {LIMITS['nodes']} nodes")
    return (None, list(dict.fromkeys(bad))[:10]) if bad else (tree, [])


# ------------------------------------------------------------------ the runner

class _Stop(Exception):
    pass


def run(text, registry, world, planners, motor):
    """Check and run one tree. Always returns a record; never raises for anything the tree or a capability does.
    outcome: invalid_tree | abstained | acted | refused | action_failed. "acted" means that the motion finished, not
    that the task succeeded."""
    tree, reasons = parse_tree(text, registry)
    if tree is None:
        return {"outcome": "invalid_tree", "reason": "; ".join(reasons), "reasons": reasons, "tree_succeeded": False, "actions": 0, "looks": 0, "calls": 0, "trace": [], "results": {}, "gate": []}
    ledger = Ledger(world)
    gate = Gate(world, ledger, planners, motor, hashlib.sha256(text.encode()).hexdigest())
    n, trace, last = {"calls": 0, "looks": 0, "actions": 0}, [], ["the tree never asked for an action"]

    def fail(name, why):
        last[0] = f"{name}: {why}"
        trace.append({"call": name, "ok": False, "why": why})
        return False

    def move(cap, rids):
        pid, why = gate.propose(cap, rids)
        status, detail = gate.execute(pid) if pid else ("refused", why)
        if status != "completed":
            fail(cap.name, f"{status} {detail}".strip())
            raise _Stop("refused" if status == "refused" else "action_failed")

    def call(c, names):
        if n["calls"] >= LIMITS["calls"]:
            fail(c.call, "call limit reached")
            raise _Stop("abstained")
        n["calls"] += 1
        cap, rids = registry[c.call], [names[i] for i in c.in_]
        for i in rids:
            if why := ledger.usable(i):
                return fail(c.call, f"input {i} {why}")
        if cap.motion:
            unsure = next((i for i in rids if ledger.results[i].reliability != "use"), None)
            if unsure:
                return fail(c.call, f"input {unsure} is doubtful: {ledger.results[unsure].reason}")
            k = "looks" if cap.motion == "look" else "actions"
            if n[k] >= LIMITS[k]:
                return fail(c.call, f"at most {LIMITS[k]} {k}")
            n[k] += 1
            move(cap, rids)
            if cap.motion == "task":
                trace.append({"call": c.call, "ok": True, "in": rids})
                return True
        started = world.version
        try:
            raw = cap.fn(*[ledger.results[i].value for i in rids])
        except Exception as e:
            raw = e
        r = ledger.record(cap, rids, raw, started)
        if why := ledger.usable(r.id):
            return fail(c.call, r.reason if r.reliability == "no_answer" else why)
        if r.reliability not in c.accept and not (r.reliability == "use"):
            return fail(c.call, f"doubtful: {r.reason}")
        trace.append({"call": c.call, "ok": True, "in": rids, "out": r.id, "reliability": r.reliability})
        names[c.out] = r.id
        return True

    def step(node, names):
        """Names bound inside a branch reach the rest of the tree only if the branch succeeds."""
        if isinstance(node, Call):
            return call(node, names)
        tries = node.sequence if isinstance(node, Sequence) else node.fallback if isinstance(node, Fallback) else [node.node] * (node.retry + 1)
        if isinstance(node, Sequence):
            local = dict(names)
            if not all(step(c, local) for c in tries):
                return False
            names.update(local)
            return True
        for c in tries:
            local = dict(names)
            if step(c, local):
                names.update(local)
                return True
        return False

    try:
        ok, stop = step(tree, {}), None
    except _Stop as s:
        ok, stop = False, str(s)
    if stop in ("refused", "action_failed"):
        outcome = stop
    else:
        outcome = "acted" if n["actions"] else "abstained"
    return {"outcome": outcome, "reason": "" if outcome == "acted" and ok else last[0], "tree_succeeded": ok, **n, "trace": trace, "results": {k: r.public() for k, r in ledger.results.items()}, "gate": gate.log}
