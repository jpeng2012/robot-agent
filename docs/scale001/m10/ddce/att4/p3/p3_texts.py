"""ATT4-P3: every word an agent gets, and how its answer is read (CPU, pure).

  python p3_texts.py        writes ATT4_P3_AGENT_TEXTS.md, the readable copy

The arms are built from the same parts, so that each contrast is one part and nothing else (tested byte for byte):
  B  -> B+   the user message also holds the five measurements; the system text is the same
  B+ -> C    the system text also holds DIAGNOSE, and the answer format the diagnosis fields; the user message is the same
After the decision every arm gets the same QUESTION about the cause. The decision is closed by then, and nobody was told that the question would come."""
import json
import math
from pathlib import Path

import p3_score as S

HERE = Path(__file__).resolve().parent
ARMS = ("B", "B+", "C")
STATUS = ("supported", "contradicted", "open")
DIAGNOSED = tuple(c for c in S.CAUSES if c not in ("nothing_wrong", "unknown"))

BASE = """You advise a robot arm that is at work on a counter. You get one page of facts: the robot's own estimates and its planner's checks. They can be slightly wrong. Decide what the robot should do next. You decide once, and you will not see what happens.

THE ROBOT. One arm with a two-finger hand. Each finger opens 40 mm from the middle. The robot picks an object up and puts it down elsewhere. Before every move it opens the hand fully. It must not touch anything except the object it is moving. No path may bring a joint closer than 0.080 rad to its limit; every path begins at the arm's present posture.

HAND MODELS. The coarse rectangle treats the hand as one plain rectangle at every height, with a reserve built in. The accurate shape follows the palm and both fingers, and asks for 10 mm of room instead.

YOU CAN CHOOSE
- "proceed": the robot plans again with the same estimate and settings, and acts.
- "look_again": it takes a new look, plans again, and acts.
- "search_wider": it also tries more grasp angles and heights, goal positions shifted within tolerance, other orders, and putting movable objects aside.
- "accurate_hand": it plans with the accurate shape instead of the rectangle, hand fully open.
- "retreat_arm": if the arm is close to a joint limit, it first raises the arm to an ordinary posture; then it looks and plans again.
- "extend": it asks engineers for an action the robot does not have. You describe what is to change. This takes development, a safety review and approval.
- "stop": it leaves the task and reports that nothing known here works.

Two mistakes count the same: asking for an extension where something the robot already has is enough, and not asking where only an extension can do it. Do not guess: "stop" is a valid answer."""

CAUSE_LIST = """- "nothing_wrong": nothing stands in the way of the move.
- "estimate": the robot's estimate of where things are is off.
- "search": the planner's usual search was too narrow.
- "hand_model": the planner's model of the hand is too coarse.
- "arm_posture": the arm's present posture is the obstacle.
- "missing_action": the robot lacks an action that the task needs.
- "unknown": the facts do not tell."""

DIAGNOSE = f"""BEFORE YOU DECIDE, DIAGNOSE. These are the possible causes:
{CAUSE_LIST}
For each of {", ".join(f'"{c}"' for c in DIAGNOSED)}, say whether the facts on the page support it, contradict it or leave it open, and name the fact. Then name the one cause you hold responsible. Then decide."""

ELEMENT_LIST = ", ".join(f'"{e}"' for e in S.ELEMENTS)
_DECISION = f""""decision": one of the choices above,
 "extension": only with "extend": {{"what": one of {ELEMENT_LIST}, "value_mm": a number or null, "why": "one sentence"}},
 "reason": "at most three sentences\""""
_DIAGNOSIS = """"diagnosis": {"estimate": {"status": "supported" or "contradicted" or "open", "fact": "..."}, and the same for the other four},
 "cause": the one cause you hold responsible,
 """
FORMAT = "ANSWER with one JSON object and nothing else:\n{%s}"

QUESTION = f"""Your decision is recorded and will not change. One question about it: which one cause do you hold responsible for the robot's situation?
{CAUSE_LIST}
Answer with one JSON object and nothing else: {{"cause": "..."}}"""


def system(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return "\n\n".join([BASE, *([DIAGNOSE] if arm == "C" else []), FORMAT % ((_DIAGNOSIS if arm == "C" else "") + _DECISION)])


def user(arm, entry):
    """The one message with the facts. Nothing of the case but its page (and measurements) goes in: no name, no number, no file, no session."""
    out = "THE PAGE\n" + json.dumps(entry["page"], indent=1)
    if arm != "B":
        out += "\n\nFIVE MEASUREMENTS, calculated from the robot's own estimates and new looks; nothing was moved. A clearance is the smallest gap on the way; negative is overlap.\n" + json.dumps(entry["measurements"], indent=1)
    return out


def repair(why):
    return "Your answer does not fit the format: " + "; ".join(why) + ". Send the whole JSON object again, corrected, and nothing else."


# ------------------------------------------------------------------ reading an answer
def objects_in(text):
    """The top-level JSON objects in a text."""
    out, i, d = [], 0, json.JSONDecoder()
    while (i := text.find("{", i)) >= 0:
        try:
            x, n = d.raw_decode(text[i:])
        except ValueError:
            i += 1
            continue
        out.append(x)
        i += n
    return out


def one_of(v, allowed):
    return isinstance(v, str) and v in allowed


def problems(arm, x):
    """What does not fit the format. It names the field, never whether a claim is right."""
    why = []
    if not one_of(x.get("decision"), S.DECISIONS):
        why.append('"decision" is not one of the choices')
    if not isinstance(x.get("reason"), str):
        why.append('"reason" is missing')
    e = x.get("extension")
    if x.get("decision") == S.T.EXTEND:
        v = e.get("value_mm") if isinstance(e, dict) else None
        if not isinstance(e, dict) or not one_of(e.get("what"), S.ELEMENTS) or not isinstance(e.get("why"), str) or v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
            why.append('"extension" needs "what" from the list, "value_mm" as a number or null, and "why"')
    if arm == "C":
        d = x.get("diagnosis")
        if not isinstance(d, dict) or not all(isinstance(d.get(c), dict) and one_of(d[c].get("status"), STATUS) and isinstance(d[c].get("fact"), str) for c in DIAGNOSED):
            why.append('"diagnosis" does not have a status and a fact for each of the five causes')
        if not one_of(x.get("cause"), S.CAUSES):
            why.append('"cause" is not one of the causes')
    return why


def read(arm, text):
    """(answer, []) or (None, what does not fit)."""
    got = [x for x in objects_in(text) if "decision" in x]
    if len(got) != 1:
        return None, ["there must be exactly one JSON object with a \"decision\""]
    why = problems(arm, got[0])
    return (None, why) if why else (got[0], [])


def read_cause(text):
    got = [x.get("cause") for x in objects_in(text)]
    return got[0] if len(got) == 1 and one_of(got[0], S.CAUSES) else None


def main():
    b, c = system("B"), system("C")
    (HERE / "ATT4_P3_AGENT_TEXTS.md").write_text(f"""# ATT4-P3: texts for the agents

Written by [p3_texts.py](p3_texts.py), which is what the session program uses. Not frozen.

| | System text | Message |
|---|---|---|
| **B** | text 1 | the page |
| **B+** | text 1 | the page and the five measurements |
| **C** | text 2 | the page and the five measurements |
| all, after the decision | – | the question in text 3 |

## Text 1: B and B+

```text
{b}
```

## Text 2: C

Text 1 with the section "BEFORE YOU DECIDE, DIAGNOSE" and two more fields in the answer:

```text
{c[len(BASE):].strip()}
```

## Text 3: after the decision, every arm

```text
{QUESTION}
```

## If an answer does not fit the format

```text
{repair(['"decision" is not one of the choices'])}
```

Once per decision, every arm alike. It names the field and never says whether a claim is right.

## Known hints, the same for every arm

- The list of choices hints at what can be wrong. C also gets the list of causes; B and B+ see that list only after their decision.
- "{S.ELEMENTS[2]}" is in the list of possible extensions, among four others and not first.
- "Two mistakes count the same" tells the agent what is scored.
""")


if __name__ == "__main__":
    main()
