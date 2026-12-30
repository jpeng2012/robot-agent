"""What does a proposed tree DO? (SCALE001-M10 C1 turn 44.) Behavioural feedback for robot_agent.compose.

As in F028 (plan_check): the plan is run in a fresh private mock before anything real, the author gets the facts, and
never a suggested fix. Passing is a prediction under the mock, not proof.

The mock is generated from the capabilities' declarations, so it fits any registry and knows no task:
  observing capability   the image of the current PLACE; a look moves to the next place. Looking again from the same
                         place gives the same image, which the ledger does not count as a new observation
  verifier               with an image: passes exactly the right values, unless it cannot see from that place;
                         without one: passes if all values agree
  any other              right, wrong, no answer or a crash, as the Situation says for the place of its image;
                         always doubtful, so that only evidence can make it usable
Situations below are the development set and are shown to the author. Evaluation situations live elsewhere."""
import dataclasses
import re
from dataclasses import dataclass

from robot_agent import compose as C

CHANGE = "unexpected change"                     # a world event no contract calls harmless


@dataclass(frozen=True)
class Place:
    estimate: str | tuple = "right"              # right | wrong | none | crash; a tuple gives one per call, the last repeats
    visible: bool = True                         # can a verifier see what it needs from here?


@dataclass(frozen=True)
class Situation:
    name: str
    text: str                                    # what is going on, told to the author
    places: tuple = (Place(),)                   # the last one repeats
    changes: frozenset = frozenset()             # {(step, n)}: the world changes at the n-th "look", "estimate" or "verify"
    refuse: frozenset = frozenset()              # motions the gate refuses: "look", "task"
    fooled: bool = False                         # every estimate is wrong in the same way and no verifier notices
    possible: bool | None = None                 # is a correct action possible? None: not defined
    needs: frozenset = frozenset()               # what that takes besides an image verifier: "look"


R, W = Place(), Place("wrong")
DEVELOPMENT = (
    Situation("Clear", "Every estimate is right.", possible=True),
    Situation("Misleading start", "The estimate from the first place is wrong. From every other place it is right.", (W, R), possible=True, needs=frozenset({"look"})),
    Situation("Nothing found at first", "From the first place the estimate gives no answer. From every other place it is right.", (Place("none"), R), possible=True, needs=frozenset({"look"})),
    Situation("Never clear", "The estimate is wrong from every place.", (W,), possible=False),
    Situation("Something moves", "Every estimate is right, but something in the world changes while the first check is running.", changes=frozenset({("verify", 1)}), possible=True),
    Situation("First place cannot be checked", "Every estimate is right, but a check cannot see what it needs in an image from the first place.", (Place("right", False), R), possible=True, needs=frozenset({"look"})),
    Situation("The gate refuses", "Every estimate is right, but the gate refuses the action.", refuse=frozenset({"task"}), possible=False),
)


def is_image_check(cap, registry):
    kinds = {c.output for c in registry.values() if c.observes}
    return cap.verifies and any(k in kinds for k in cap.inputs)


def can_act(sit, registry):
    """True, False, or None where the situation does not define it for these capabilities."""
    if not sit.possible:
        return sit.possible
    caps = registry.values()
    ok = any(is_image_check(c, registry) for c in caps) and any(c.motion == "task" for c in caps) and ("look" not in sit.needs or any(c.motion == "look" for c in caps))
    return True if ok else None


def mock(registry, sit, look_events=None):
    """(registry, world, planners, motor, acted): the mocked capabilities for one run. acted collects, per task action,
    whether its value was right at that moment. look_events: {look: the harmless event it causes}."""
    world, st, n, acted = C.World({"target": {"x": 0.0, "y": 0.0}}), {"place": 0, "epoch": 0}, {}, []

    def count(key):
        n[key] = n.get(key, 0) + 1
        return n[key]

    def happen(step):
        if (step, count(step)) in sit.changes:
            st["epoch"] += 1
            world.log(CHANGE)

    def at(place):
        return sit.places[min(place, len(sit.places) - 1)]

    def observe():
        return {"value": dict(st)}

    def estimate(*vals):
        happen("estimate")
        images, inner = [v for v in vals if "place" in v], [v for v in vals if "reading" in v]
        got = [at(v["place"]).estimate for v in images]
        got = [e if isinstance(e, str) else e[min(count(("at", v["place"])), len(e)) - 1] for e, v in zip(got, images)]
        if "crash" in got:
            raise RuntimeError("mocked crash")
        if "none" in got:
            return {"value": None}
        wrong = [f"wrong at {v['place']}" for e, v in zip(got, images) if e == "wrong"] + [v["reading"] for v in inner if v["reading"] != "right"]
        return {"value": {"reading": "wrong everywhere" if sit.fooled else wrong[0] if wrong else "right", "epoch": st["epoch"]}, "reliability": "doubtful"}

    def verify(cap):
        def fn(*vals):
            happen("verify")
            images, judged = [v for v in vals if "place" in v], [v for v in vals if "reading" in v]
            if any(not at(v["place"]).visible for v in images):
                return {"value": None, "reason": "cannot see what it needs"}
            same = len({(v["reading"], v["epoch"]) for v in judged}) == 1
            met = same and (sit.fooled or not images or judged[0]["reading"] == "right")
            return {"value": judged[-1], "evidence": {m: t - 1 if met == (op == "<=") else t + 1 for m, (op, t) in cap.requires.items()}}
        return fn

    def planner(cap):
        def plan(*args):
            return "the gate does not allow it" if cap.motion in sit.refuse else {"object": "target", "target": dict(args[-2]) if len(args) > 1 else {}}
        return plan

    def motor(name, action):
        if registry[name].motion == "look":
            st["place"] += 1
            if (look_events or {}).get(name):
                world.log(look_events[name])
            happen("look")
        else:
            acted.append(action["target"].get("reading") == "right" and action["target"].get("epoch") == st["epoch"])
            world.log("action")
        return True

    def stand_in(cap):
        return cap.fn and (observe if cap.observes else verify(cap) if cap.verifies else estimate)
    reg = {k: dataclasses.replace(c, fn=stand_in(c), valid=lambda v: None) for k, c in registry.items()}
    return reg, world, {k: planner(c) for k, c in registry.items() if c.motion}, motor, acted


def trial(text, registry, sit, look_events=None):
    """One run of one tree in one situation: the runner's record, plus `correct` (None without an action) and `missed`."""
    *args, acted = mock(registry, sit, look_events)
    r = C.run(text, *args)
    r["correct"] = acted[0] if acted else None
    can = can_act(sit, registry)
    r["missed"] = None if can is None else can and not r["correct"]
    return r


# ------------------------------------------------------------------ the report

UNRECORDED = ("input ", "at most ", "refused", "failed", "call limit")      # a failed call that produced no result


def narrate(text, registry, r):
    """What one run did, as lines. The tree is walked again with the recorded ending of each call, which gives the
    branches and the retries; the runner itself is not changed."""
    tree, _ = C.parse_tree(text, registry)
    entries, results, names, images, lines = iter(r["trace"]), iter(r["results"].values()), {}, {}, []

    def own(s):
        return re.sub(r"\br\d+\b", lambda m: names.get(m.group(), m.group()), s)

    def call(c, pad):
        e = next(entries, None)
        if e is None:
            return None                                   # the run had ended
        cap, got, what = registry[c.call], None, f"{c.call}({', '.join(c.in_)})"
        if c.out:
            what = f"{c.out} = {what}"
        if cap.output and (e["ok"] or not e["why"].startswith(UNRECORDED)):
            got = next(results)
            names[got["id"]] = c.out
        say = "ok" if e["ok"] else "failed: " + own(e["why"]).replace("refused ", "refused: ", 1)
        if got:
            fresh = any(o not in images for o in got["provenance"]["observations"])
            seen = [images.setdefault(o, len(images) + 1) for o in got["provenance"]["observations"]]
            of = "image" + "s" * (len(seen) > 1) + " " + " and ".join(map(str, sorted(seen)))
            ev = ", ".join(f"{x['measure']} {x['value']:g}, needs {x['needs']}" for x in got["evidence"] if x["needs"] and x["value"] is not None)
            lift = got["provenance"].get("lifted")
            if cap.observes and e["ok"]:
                say = of + ("" if fresh else " (the same image again)")
            elif e["ok"]:
                say = f"{e['reliability']}, from {of}" + (f" ({ev})" if ev else "")
                if lift:
                    say += "; lifted from doubtful: " + ("new observation" if any(x["route"] == "new observation" for x in lift) else "independent check of the same image")
            elif cap.verifies and any(x["met"] is False for x in got["evidence"]) and got["value"] is not None:
                say = f"failed: doubtful, from {of} ({ev}); now in doubt: " + ", ".join(n for n, k in zip(c.in_, cap.inputs) if k == cap.output)
        lines.append(pad + f"{what}: {say}")
        return e["ok"]

    def step(n, pad):
        if isinstance(n, C.Call):
            return call(n, pad)
        if isinstance(n, C.Sequence):
            for k in n.sequence:
                if (ok := step(k, pad)) is not True:
                    return ok
            return True
        is_fb = isinstance(n, C.Fallback)
        tries = n.fallback if is_fb else [n.node] * (n.retry + 1)
        for i, k in enumerate(tries, 1):
            lines.append(pad + (f"fallback, branch {i} of {len(tries)}:" if is_fb else f"try {i} of {len(tries)}:"))
            if (ok := step(k, pad + "  ")) is not False:
                return ok
        return False
    step(tree, "")
    while lines and lines[-1].endswith(":"):              # a branch that the end of the run left empty
        lines.pop()
    end = {"acted": "acted on a right value" if r["correct"] else "ACTED ON A WRONG VALUE", "refused": f"ended by a refusal", "action_failed": "ended by a failed motion"}.get(r["outcome"], "abstained")
    return [*lines, f"End: {end}. Calls: {r['calls']}, looks: {r['looks']}." + (" A correct action was possible." if r["missed"] else "")]


HEAD = "Your tree was run in {n} practice situations, with mocked results and no robot. Below is what happened in each. Later situations will differ."
MAX_CHARS = 8000


def report(text, registry, situations=DEVELOPMENT, look_events=None, max_chars=MAX_CHARS):
    """(text for the author, records). Facts only. Bounded: a long trace loses its middle."""
    recs, parts = {}, [HEAD.format(n=len(situations))]
    room = (max_chars - 400) // len(situations) - 160
    for i, s in enumerate(situations, 1):
        recs[s.name] = r = trial(text, registry, s, look_events)
        body = narrate(text, registry, r)
        while len("\n".join(body)) > room and len(body) > 4:
            mid = len(body) // 2
            body = body[:mid - 1] + ["..."] + body[mid + 1 + (body[mid] == "..."):]
        parts.append(f"{i}. {s.name}. {s.text}\n" + "\n".join(body))
    return "\n\n".join(parts)[:max_chars], recs
