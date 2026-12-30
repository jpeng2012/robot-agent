#!/usr/bin/env python3
"""AG007-R: capability lifecycle on top of the AG006 registry (registry operations only; no model call, no simulator).

The agent's registry (index.json + <id>.py) keeps its format and holds ACTIVE providers only, so ag006_agent runs
unchanged. Everything else lives beside it:

  lifecycle.json      every provider ever known for the registry, with its state, hash, family, validation evidence,
                      parent and origin; deficiency records; an append-only event list
  providers/<id>.py   the source of every provider that is not active (alternatives, candidates, superseded ones)

States of a task family:   missing | adequate | potentially_inadequate
States of a provider:      active | alternative (validated, not active) | candidate (not yet validated) | superseded

A superseded provider's file leaves the active directory, so a proposal it issued can no longer be executed (the
proposal store compares the hash of the registered file with the hash the proposal was made from) and the agent cannot
invoke it. Promotion needs paired validation evidence; being newer is not a reason. Rollback restores the previous
active provider byte for byte."""
import hashlib
import json
import time
from pathlib import Path

MIN_FAILED_TASKS, MIN_EXECUTIONS, MIN_GAIN, MAX_LOST = 3, 4, 3, 1
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731


def _load(reg_dir):
    f = Path(reg_dir) / "lifecycle.json"
    return json.loads(f.read_text()) if f.exists() else {"providers": {}, "deficiencies": {}, "events": []}


def _save(reg_dir, lc, event=None):
    if event:
        lc["events"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event})
    (Path(reg_dir) / "lifecycle.json").write_text(json.dumps(lc, indent=1) + "\n")


def _index(reg_dir):
    f = Path(reg_dir) / "index.json"
    return json.loads(f.read_text()) if f.exists() else {}


def family_state(reg_dir, family):
    act = [a for a, e in _index(reg_dir).items() if e.get("family") == family and e.get("status") == "validated"]
    if not act:
        return "missing"
    return "potentially_inadequate" if any(a in _load(reg_dir)["deficiencies"] for a in act) else "adequate"


def deficiency_evidence(records, artifact_id, family):
    """Evidence from finished episodes that the active provider falls short, or None. A task counts only if the provider
    was really used (several executed proposals), nothing else completed the task, and the episode ran into a limit or an
    accepted stop, i.e. the agent's own recovery was exhausted. One failed execution is never evidence."""
    rows = [r for r in records if r.get("family") == family and artifact_id in (r.get("artifacts_used") or [])]
    failed = [r for r in rows if not r.get("success") and r.get("executed_by_proposal", 0) >= MIN_EXECUTIONS and r.get("end_class") in ("limit", "agent_stop")]
    if len(failed) < MIN_FAILED_TASKS:
        return None
    return {"tasks_using_the_provider": len(rows), "completed": sum(bool(r.get("success")) for r in rows), "failed_after_recovery": [f"{r['family']}:{r['size']}:{r['seed']}" for r in failed],
            "requests_refused_because_a_capability_exists": sum(1 for r in rows for q in r.get("capability_requests") or [] if str(q.get("decision", "")).startswith("rejected: a capability")),
            "rule": f"at least {MIN_FAILED_TASKS} tasks failed at a limit or an accepted stop with at least {MIN_EXECUTIONS} executed proposals of this provider"}


def record_deficiency(reg_dir, artifact_id, evidence):
    """Mark an active provider as potentially inadequate. Once per provider hash (deduplicated)."""
    lc, idx = _load(reg_dir), _index(reg_dir)
    if artifact_id not in idx or evidence is None:
        raise ValueError("a deficiency needs an active provider and evidence")
    if artifact_id in lc["deficiencies"]:
        return False
    lc["deficiencies"][artifact_id] = {"content_sha256": idx[artifact_id]["content_sha256"], "evidence": evidence, "repair_syntheses_started": 0}
    _save(reg_dir, lc, {"event": "deficiency_recorded", "provider": artifact_id})
    return True


def lineage_root(lc, artifact_id):
    seen = set()
    while artifact_id not in seen and (lc["providers"].get(artifact_id) or {}).get("parent"):
        seen.add(artifact_id)
        artifact_id = lc["providers"][artifact_id]["parent"]
    return artifact_id


def repair_allowed(reg_dir, artifact_id, max_per_lineage=1, max_total=2):
    """A paid repair may start only for a recorded deficiency, when no validated alternative is waiting, at most
    `max_per_lineage` times for a provider and everything repaired from it (a repaired provider has a new hash, so a
    per-hash limit alone could be passed again and again), and at most `max_total` times in the registry."""
    lc = _load(reg_dir)
    d = lc["deficiencies"].get(artifact_id)
    if d is None:
        return False, "no deficiency is recorded for this provider"
    fam = _index(reg_dir)[artifact_id]["family"]
    if any(p["family"] == fam and p["state"] == "alternative" for p in lc["providers"].values()):
        return False, "a validated alternative provider exists; decide on its promotion first"
    root = lineage_root(lc, artifact_id)
    started = {a: x["repair_syntheses_started"] for a, x in lc["deficiencies"].items()}
    if sum(n for a, n in started.items() if lineage_root(lc, a) == root) >= max_per_lineage:
        return False, "the repair budget for this provider's lineage is used up"
    if sum(started.values()) >= max_total:
        return False, "the repair budget for this registry is used up"
    return True, None


def repair_started(reg_dir, artifact_id):
    lc = _load(reg_dir)
    lc["deficiencies"][artifact_id]["repair_syntheses_started"] += 1
    _save(reg_dir, lc, {"event": "repair_synthesis_started", "provider": artifact_id})


def add_provider(reg_dir, code, family, state, validation, origin, parent=None):
    """Keep a provider that is not active: `alternative` (validated) or `candidate` (not yet validated)."""
    assert state in ("alternative", "candidate")
    reg_dir, aid = Path(reg_dir), "cap_" + sha(code)[:12]
    lc = _load(reg_dir)
    (reg_dir / "providers").mkdir(parents=True, exist_ok=True)
    (reg_dir / "providers" / f"{aid}.py").write_text(code)
    lc["providers"][aid] = {"family": family, "state": state, "content_sha256": sha(code), "validation": validation, "origin": origin, "parent": parent}
    _save(reg_dir, lc, {"event": "provider_added", "provider": aid, "state": state})
    return aid


def promotion_decision(incumbent_rows, challenger_rows, min_gain=MIN_GAIN, max_lost=MAX_LOST):
    """Paired comparison on the SAME validation episodes (development seeds only). Promote only if the challenger has no
    program error or invalid action, completes at least `min_gain` more episodes, and loses at most `max_lost` episodes
    that the incumbent completes."""
    key = lambda r: (r["size"], r["seed"])  # noqa: E731
    inc, ch = {key(r): r for r in incumbent_rows}, {key(r): r for r in challenger_rows}
    if set(inc) != set(ch):
        return {"promote": False, "reason": "the two providers were not validated on the same episodes"}
    gained = sorted(k for k in inc if ch[k]["success"] and not inc[k]["success"])
    lost = sorted(k for k in inc if inc[k]["success"] and not ch[k]["success"])
    clean = not any(r.get("program_error") or r.get("invalid_actions") for r in challenger_rows)
    d = {"episodes": len(inc), "incumbent_completed": sum(r["success"] for r in incumbent_rows), "challenger_completed": sum(r["success"] for r in challenger_rows), "gained": gained, "lost": lost, "challenger_clean": clean,
         "rule": f"clean, at least {min_gain} more episodes completed, at most {max_lost} lost"}
    d["promote"] = bool(clean and len(gained) - len(lost) >= min_gain and len(lost) <= max_lost)
    d["reason"] = None if d["promote"] else "not clean" if not clean else "regression on episodes the incumbent completes" if len(lost) > max_lost else "no meaningful improvement"
    return d


def confirmation_decision(incumbent_rows, challenger_rows, alpha=0.05, max_lost_share=0.10, min_net=MIN_GAIN):
    """Gate v2 (proposed after gate v1 refused a provider that lost two validation episodes while gaining seven): a paired
    comparison on a LARGER set of development episodes. Promote only if the challenger is clean, the exact one-sided sign
    test on the discordant pairs gives p < alpha, the net gain is at least `min_net`, and the challenger loses at most
    `max_lost_share` of the episodes the incumbent completes. Development seeds only; never held-out seeds."""
    from math import comb
    key = lambda r: (r["size"], r["seed"])  # noqa: E731
    inc, ch = {key(r): r for r in incumbent_rows}, {key(r): r for r in challenger_rows}
    if set(inc) != set(ch):
        return {"promote": False, "reason": "the two providers were not run on the same episodes"}
    g = sum(1 for k in inc if ch[k]["success"] and not inc[k]["success"])
    lost = sum(1 for k in inc if inc[k]["success"] and not ch[k]["success"])
    n, done = g + lost, sum(bool(r["success"]) for r in incumbent_rows)
    p = sum(comb(n, i) for i in range(g, n + 1)) / 2 ** n if n else 1.0
    clean = not any(r.get("program_error") or r.get("invalid_actions") for r in challenger_rows)
    d = {"episodes": len(inc), "incumbent_completed": done, "challenger_completed": sum(bool(r["success"]) for r in challenger_rows), "gained": g, "lost": lost, "sign_test_p": round(p, 5), "challenger_clean": clean,
         "rule": f"clean, sign test p < {alpha}, net gain at least {min_net}, at most {max_lost_share:.0%} of the incumbent's completed episodes lost"}
    d["promote"] = bool(clean and p < alpha and g - lost >= min_net and lost <= max_lost_share * done)
    d["reason"] = None if d["promote"] else "not clean" if not clean else "regression on episodes the incumbent completes" if lost > max_lost_share * done else "no significant improvement"
    return d


_n = lambda x: x if isinstance(x, int) else len(x or [])  # noqa: E731


def promote(reg_dir, challenger, decision):
    """Make a non-active provider the active one for its family. The incumbent becomes `superseded` and is preserved."""
    reg_dir = Path(reg_dir)
    lc, idx = _load(reg_dir), _index(reg_dir)
    p = lc["providers"].get(challenger)
    if p is None or p["state"] not in ("alternative", "candidate"):
        raise ValueError("unknown or already active provider")
    if not decision.get("promote"):
        raise ValueError("promotion refused: " + str(decision.get("reason")))
    code = (reg_dir / "providers" / f"{challenger}.py").read_text()
    if sha(code) != p["content_sha256"]:
        raise ValueError("the stored provider does not match its recorded hash")
    old = [a for a, e in idx.items() if e.get("family") == p["family"]]
    for a in old:                                                    # the incumbent leaves the active directory
        (reg_dir / "providers").mkdir(exist_ok=True)
        (reg_dir / f"{a}.py").rename(reg_dir / "providers" / f"{a}.py")
        e = idx.pop(a)
        lc["providers"][a] = {"family": e["family"], "state": "superseded", "content_sha256": e["content_sha256"], "validation": e.get("validation"), "origin": e.get("origin"), "parent": lc["providers"].get(a, {}).get("parent"), "index_entry": e}
    like = lc["providers"][old[0]]["index_entry"] if old else {}
    (reg_dir / f"{challenger}.py").write_text(code)
    (reg_dir / "providers" / f"{challenger}.py").unlink()
    idx[challenger] = {"artifact_id": challenger, "content_sha256": p["content_sha256"], "family": p["family"], "description": like.get("description", f"program tool for tasks of the kind `{p['family']}`"), "applicability": like.get("applicability", f"tasks of the kind `{p['family']}`"),
                       "origin": p["origin"], "validation": p["validation"], "known_failure_modes": [], "requested_as": None, "generation_cost_usd": None, "lineage": p.get("parent"), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": "validated",
                       "supersedes": old}
    p["state"] = "active"
    (reg_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    _save(reg_dir, lc, {"event": "promoted", "provider": challenger, "superseded": old, "decision": {k: v for k, v in decision.items() if k not in ("gained", "lost")}, "gained": _n(decision.get("gained")), "lost": _n(decision.get("lost"))})
    return idx[challenger]


def rollback(reg_dir, reason):
    """Undo the last promotion: the superseded incumbent is active again, the challenger becomes an alternative."""
    reg_dir = Path(reg_dir)
    lc, idx = _load(reg_dir), _index(reg_dir)
    ev = next((e for e in reversed(lc["events"]) if e["event"] in ("promoted", "rolled_back")), None)
    if ev is None or ev["event"] != "promoted":
        raise ValueError("there is no promotion to undo")
    ch = ev["provider"]
    (reg_dir / f"{ch}.py").rename(reg_dir / "providers" / f"{ch}.py")
    idx.pop(ch)
    lc["providers"][ch]["state"] = "alternative"
    for a in ev["superseded"]:
        code = (reg_dir / "providers" / f"{a}.py").read_text()
        if sha(code) != lc["providers"][a]["content_sha256"]:
            raise ValueError("the preserved incumbent does not match its recorded hash")
        (reg_dir / "providers" / f"{a}.py").rename(reg_dir / f"{a}.py")
        idx[a] = lc["providers"][a].pop("index_entry")
        lc["providers"][a]["state"] = "active"
    (reg_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    _save(reg_dir, lc, {"event": "rolled_back", "provider": ch, "restored": ev["superseded"], "reason": reason})
