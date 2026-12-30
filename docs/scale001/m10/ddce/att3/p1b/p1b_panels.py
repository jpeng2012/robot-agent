#!/usr/bin/env python3
"""ATT3-P1b panels (CPU; archived P2 development evidence only; designer-only output).

  python3 p1b_panels.py            print the panels and the disjointness checks
  python3 p1b_panels.py write      write p1b_panels.json (designer-only; never readable by a session)

Panels (decision D2):
  development 15   the 15 refusals of the P1a panel that no library or P1a arm resolved (p1b_gap_analysis.json)
  regression 5     the other 5 P1a panel refusals (resolved by the library or by P1a arms)
  unexposed 16     one terminal refusal per P2-development terminal task that is not in the P1a panel, the one
                   with the smallest sha256(key) (P1a's frozen ordering, `p1a_pilot._order`)
Disjointness is checked by task id (the key without '@level', so the clean and nominal variants of one task are the
same task) and by task seed. Case labels are opaque (D01.., R01.., U01..) and ordered by sha256(key), so a label
reveals nothing about the task. Entries carry the P1a manifest fields needed to regenerate the capture (list_index,
task_seed, caller, match); P1a's helpers are imported unchanged."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A = HERE.parent / "p1a"
if str(P1A) not in sys.path:
    sys.path.insert(0, str(P1A))

OUT = HERE / "p1b_panels.json"
GAP = HERE / "p1b_gap_analysis.json"
P1A_MANIFEST = P1A / "P1A_PILOT_MANIFEST.json"
SIZES = {"development": 15, "regression": 5, "unexposed": 16}
PREFIX = {"development": "D", "regression": "R", "unexposed": "U"}


def task_of(key):
    return key.split("@")[0]


def _order(key):                                                       # = p1a_pilot._order (pinned by a test)
    return hashlib.sha256(key.encode()).hexdigest()


def select_unexposed(terminal_rows, exposed_tasks):
    """One row per terminal task outside `exposed_tasks`: the smallest sha256(key)."""
    best = {}
    for r in terminal_rows:
        t = task_of(r["key"])
        if t in exposed_tasks:
            continue
        if t not in best or _order(r["key"]) < _order(best[t]["key"]):
            best[t] = r
    return sorted(best.values(), key=lambda r: _order(r["key"]))


def label(entries, prefix):
    return [dict(e, case=f"{prefix}{i + 1:02d}") for i, e in enumerate(sorted(entries, key=lambda e: _order(e["key"])))]


def disjointness(panels):
    """Pairwise: no shared key, task id or task seed. Returns a list of problems (empty when disjoint)."""
    bad, names = [], list(panels)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for what, f in (("key", lambda e: e["key"]), ("task", lambda e: task_of(e["key"])), ("seed", lambda e: int(e["task_seed"]))):
                common = {f(e) for e in panels[a]} & {f(e) for e in panels[b]}
                if common:
                    bad.append(f"{a} and {b} share {what}: {sorted(map(str, common))}")
    for n, es in panels.items():
        tasks = [task_of(e["key"]) for e in es]
        if len(tasks) != len(set(tasks)):
            bad.append(f"{n} has a task twice")
        if len(es) != SIZES[n]:
            bad.append(f"{n} has {len(es)} cases, expected {SIZES[n]}")
    return bad


def protected_tokens(panels):
    """Strings and integers a generated program must not contain (runner.static_problems): every panel key, task id
    and task seed. They identify cases; an artifact naming one is case-specific by construction."""
    toks = set()
    for es in panels.values():
        for e in es:
            toks |= {e["key"], task_of(e["key"]), str(int(e["task_seed"])), int(e["task_seed"])}
    return sorted(toks, key=lambda x: (str(x), type(x).__name__))   # int before str on equal text: hash-seed independent (F15)


def build():
    import p1a_pilot as PP                                              # archived-evidence helpers, imported unchanged
    man = json.loads(P1A_MANIFEST.read_text())
    gap = json.loads(GAP.read_text())
    dev_keys = set(gap["cases"])
    p1a = {e["key"]: e for e in man["panel"]}
    assert dev_keys <= set(p1a), "a development case is not in the P1a panel"
    p0 = json.loads(PP.P0_JSON.read_text())
    rows = [r for r in p0["part1_rows"] if r["terminal"]]
    exposed = {task_of(k) for k in p1a}
    picked = select_unexposed(rows, exposed)
    dev = PP._evidence()
    keys = PP.RUN.DEFS["episodes"]["keys"]
    unexposed = []
    for r in picked:
        ev, tr = dev[r["key"]]
        e0 = tr["runtime"]["e0"]
        unexposed.append({"key": r["key"], "list_index": keys.index(r["key"]), "level": r["level"], "task_seed": ev["seed"], "caller": tr["caller"],
                          "match": {"caller_class": "replan" if tr["caller"] == "replan" else "terminal", "object": int(e0["object"]), "moves_before": int(tr["moves_before"])},
                          "archived": {"episode_end": ev["episode"]["end"], "episode_seconds": round(ev["seconds"], 1)}})
    keep = ("key", "list_index", "level", "task_seed", "caller", "match")
    panels = {"development": label([{**{k: p1a[x][k] for k in keep}, "archived": {"episode_seconds": p1a[x]["archived"]["episode_seconds"]}} for x in dev_keys], "D"),
              "regression": label([{**{k: p1a[x][k] for k in keep}, "archived": {"episode_seconds": p1a[x]["archived"]["episode_seconds"]}} for x in set(p1a) - dev_keys], "R"),
              "unexposed": label(unexposed, "U")}
    return {"schema": "att3.p1b.panels.v1", "access": "designer only: never readable by a session, never in a view or a bundle",
            "rule": {"development": "the 15 P1a panel refusals no library or P1a arm resolved (p1b_gap_analysis.json cases)",
                     "regression": "the other 5 P1a panel refusals",
                     "unexposed": "one terminal refusal per P2-development terminal task not in the P1a panel: the smallest sha256(key)",
                     "labels": "opaque, ordered by sha256(key) within a panel",
                     "disjointness": "no shared key, task id (key without @level: clean and nominal variants are one task) or task seed between panels"},
            "sources": {"p1a_manifest_sha256": PP.sha(P1A_MANIFEST), "gap_analysis_sha256": PP.sha(GAP), "p0_analysis_sha256": PP.sha(PP.P0_JSON),
                        "terminal_rows": len(rows), "terminal_tasks": len({task_of(r["key"]) for r in rows})},
            "panels": panels, "disjointness_problems": disjointness(panels), "protected_tokens": protected_tokens(panels)}


def load():
    return json.loads(OUT.read_text())


if __name__ == "__main__":
    out = build()
    for n, es in out["panels"].items():
        print(n, len(es), [(e["case"], e["key"], e["task_seed"], e["match"]["caller_class"]) for e in es])
    print("disjointness problems:", out["disjointness_problems"] or "none")
    print("sources:", out["sources"])
    if sys.argv[1:] == ["write"]:
        if out["disjointness_problems"]:
            sys.exit("not written: panels not disjoint")
        OUT.write_text(json.dumps(out, indent=1) + "\n")
        print("wrote", OUT)
