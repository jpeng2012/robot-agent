#!/usr/bin/env python3
"""Generic automatic save-and-score for capability-acquisition harnesses (SCALE001-M4-R0; adopted from the S0 proposal
scale001_s0_coder.py, which stays unchanged as the proposal record).

Mix into any acquisition Synthesis (left of it in the bases) whose tool() implements
  save_program   static/security check FIRST; appends {"version", "sha256", ...} to self.versions on success
  score_program  charges self.score_calls against cfg["max_score_calls"] and scores self.versions[-1] on the tool
                 host's ACQUISITION pool (the host holds no development or confirmation partition)
and whose autonomous() owns the paid-request loop, the hard cost guard and the turn limit (all unchanged here).

Adds only:
  * every statically valid save is scored automatically while the score budget remains, in the SAME tool call (no
    extra paid request), charged to the same budget;
  * a save cap (default max_score_calls + 4): no unlimited generation; saves after the budget is spent are kept,
    marked unscored, and never silently selected under the scored-only rule (selection_pool);
  * an identical implementation (sha256) under an identical evaluation (evaluation hash + condition) is not saved again
    and reuses the cached score without a charge;
  * compact functional feedback (no per-item list, no images);
  * an append-only journal (autoscore.jsonl) written as events happen, so it survives every termination: finish, cost
    guard, turn limit, model stop, harness exception."""
import hashlib
import json
import time

AUTO_CONDITION = "rgbd"
FEEDBACK_CHARS = 5000
SELECTION_RULES = ("scored_in_session", "post_session_all")


def evaluation_hash(files, items, extra=None):
    """What an acquisition score depends on besides the implementation: scorer/runner/sandbox sources, item set, settings."""
    h = {"files": {str(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}, "items": hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest(), "extra": extra}
    return hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()


def compact(fb):
    """Criteria, selection distance, subgroup recalls and outcome counts of a score result; never per-item rows or images."""
    if not isinstance(fb, dict):
        return str(fb)[:FEEDBACK_CHARS]
    rep = fb.get("reported") or {}
    keep = {"criteria": {k: (v or {}).get("value") if isinstance(v, dict) else v for k, v in (fb.get("criteria") or {}).items()}, "selection_D": fb.get("selection_D"),
            "eligible": fb.get("eligible"), "subgroups": {k: v.get("value") for k, v in rep.items() if k.startswith("recall_") and isinstance(v, dict)},
            "outcomes": fb.get("outcomes") or rep.get("outcomes"), "lowest_scenes": dict(sorted((rep.get("scene_recall") or {}).items(), key=lambda kv: kv[1])[:6])}
    return json.dumps({k: v for k, v in keep.items() if v not in (None, {}, [])}, default=str)[:FEEDBACK_CHARS]


def _text(res):
    return res[0]["text"] if isinstance(res, list) and res and isinstance(res[0], dict) else str(res)


class AutoScore:
    def autoscore_setup(self, eval_hash, max_saves=None, selection_rule="scored_in_session", condition=AUTO_CONDITION):
        assert selection_rule in SELECTION_RULES
        self.eval_hash, self.selection_rule, self.auto_condition = eval_hash, selection_rule, condition   # condition: the harness's acquisition-pool label (M4-R1)
        self.max_saves = max_saves if max_saves is not None else self.cfg["max_score_calls"] + 4
        self.score_cache = {}
        self.auto_events = []
        self._journal = open(self.dir / "autoscore.jsonl", "a")
        self._event("setup", eval_hash=eval_hash, max_saves=self.max_saves, max_score_calls=self.cfg["max_score_calls"], selection_rule=selection_rule, condition=self.auto_condition)

    def _event(self, kind, **kw):
        row = {"event": kind, "turn": self.turns, "score_calls": getattr(self, "score_calls", 0), "t": round(time.time() - self.t0, 2), **kw}
        self.auto_events.append(row)
        self._journal.write(json.dumps(row, default=str) + "\n")
        self._journal.flush()

    def tool(self, name, args):
        if name == "score_program" and self.versions:                       # explicit scores feed the duplicate cache too
            out, err = super().tool(name, args)
            if not err:
                try:
                    self.score_cache[(self.versions[-1]["sha256"], self.eval_hash, str(args.get("condition", self.auto_condition)))] = compact(json.loads(_text(out)))
                except ValueError:
                    pass
            return out, err
        if name != "save_program":
            return super().tool(name, args)
        sha = hashlib.sha256(str(args.get("code", "")).encode()).hexdigest()
        dup = next((v for v in self.versions if v["sha256"] == sha), None)
        if dup is not None:
            fb = self.score_cache.get((sha, self.eval_hash, self.auto_condition))
            self._event("duplicate", of_version=dup["version"], reused_score=fb is not None, charged=False)
            return (f"Identical to version {dup['version']}: not saved again." + (f" Its acquisition score (cached; not charged):\n{fb}" if fb is not None
                    else " It has no acquisition score (saved after the score budget was used up).")), False
        if len(self.versions) >= self.max_saves:
            self.counts[name] = self.counts.get(name, 0) + 1
            self._event("refused_save_cap", max_saves=self.max_saves)
            return f"Not saved: the limit of {self.max_saves} saved versions is reached.", True
        out, err = super().tool(name, args)                                 # the harness's static/security check runs first
        if err:
            self._event("rejected_static", detail=str(out)[:300])
            return out, err
        v = self.versions[-1]
        if self.score_calls >= self.cfg["max_score_calls"]:
            v["auto_score"] = None
            self._event("saved_unscored", version=v["version"], sha256=sha, reason="score budget used up")
            return out + (" Not scored: the score budget is used up. It is kept; under the scored-only selection rule an unscored version"
                          " cannot be selected." if self.selection_rule == "scored_in_session" else " Not scored now: the score budget is used up (it is scored after the session)."), False
        res, serr = super().tool("score_program", {"condition": self.auto_condition})
        if serr:
            v["auto_score"] = {"score_call": self.score_calls, "error": _text(res)[:300]}
            self._event("score_error", version=v["version"], detail=_text(res)[:300])
            return out + f" Automatic scoring failed (charged, {self.score_calls}/{self.cfg['max_score_calls']}): {_text(res)[:500]}", False
        try:
            fb = compact(json.loads(_text(res)))
        except ValueError:
            fb = _text(res)[:FEEDBACK_CHARS]
        self.score_cache[(sha, self.eval_hash, self.auto_condition)] = fb
        v["auto_score"] = {"score_call": self.score_calls, "condition": self.auto_condition, "eval_hash": self.eval_hash}
        self._event("scored", version=v["version"], sha256=sha, score_call=self.score_calls)
        return out + (f" Automatic acquisition score of version {v['version']} ({self.auto_condition}; charged to the score budget, now "
                      f"{self.score_calls}/{self.cfg['max_score_calls']}):\n{fb}"), False

    def autonomous(self):
        try:
            out = super().autonomous()
        except BaseException as e:
            self._event("session_end", end=f"harness exception: {type(e).__name__}")
            self._journal.close()
            raise
        self._event("session_end", end=out.get("end"))
        self._journal.close()
        out.update(autoscore={"eval_hash": self.eval_hash, "max_saves": self.max_saves, "selection_rule": self.selection_rule,
                              "events": self.auto_events, "pool": selection_pool(out.get("lineage") or self.versions, self.selection_rule)})
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


def selection_pool(lineage, rule):
    """Which saved versions an acquisition-only selection may consider. 'scored_in_session': only versions with an
    in-session acquisition score; every other version is listed as excluded with its reason (never silently selected).
    'post_session_all' (the P2 rule): every saved version is scored by the harness after the session at no API cost,
    and versions without in-session feedback are flagged."""
    assert rule in SELECTION_RULES
    pool, excluded = [], []
    for v in lineage:
        a = v.get("auto_score")
        scored = bool(a) and "error" not in a
        if rule == "scored_in_session" and not scored:
            excluded.append({"version": v["version"], "reason": "score error" if a else "unscored (score budget used up)"})
        else:
            pool.append({"version": v["version"], "sha256": v["sha256"], "in_session_score": scored})
    return {"rule": rule, "selectable": pool, "excluded": excluded}
