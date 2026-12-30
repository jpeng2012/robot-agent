#!/usr/bin/env python3
"""SCALE001-M8-R0: cheap screening INTERFACES for harness candidates, and the statistics a later calibration study
needs (pure Python; no model call, no simulator, $0).

Three screens, in increasing cost, all deterministic:
  static(config)                 the editable-surface validation (schema, limits, text scan)
  compatibility(config, work)    the candidate builds on the frozen harness: the prompt is H0's plus a suffix, tools and
                                 cost ceiling are H0's, limits are not above H0, the suffix fits the size limit
  historical(config)             which RECORDED failures of the candidate's lineage its retrieval puts in front of the
                                 coder (coverage of the M7 failure memory, by level)

What these are not. None of them predicts acquisition performance: whether a higher `historical` coverage or a clean
`compatibility` goes with better acquisition is exactly what the calibration study has to measure. Until then a screen
may only REFUSE a candidate that is invalid or incompatible; it must not rank candidates, and no multi-fidelity
scheduler is built on it.

Calibration statistics (used with real outcomes only after the study is frozen; tested here on synthetic numbers):
  spearman, topk_recall, false_rejection, calibration_report"""
import tempfile
import time

import m7_experience as EXP
import m8_harness as H


def static(config):
    try:
        H.validate(config)
        return {"ok": True, "reasons": []}
    except (H.Invalid, H.B.BoundaryError) as e:
        return {"ok": False, "reasons": [str(e)]}


def compatibility(config, work=None):
    s = static(config)
    if not s["ok"]:
        return {"ok": False, "checks": {"static": False}, "reasons": s["reasons"]}
    with tempfile.TemporaryDirectory() as t:
        m = H.manifest("candidate", config, work or t)
    checks = {"static": True, "prompt_is_h0_template_plus_suffix": m["system_prompt_is_h0_template_plus_suffix"], "suffix_within_limit": m["suffix_chars"] <= H.MAX_CONTEXT_CHARS + sum(H.TEXT_KEYS.values()) + len(H.CONTRACT_TEXT) + len(H.HEAD) + 200,
              "cost_ceiling_is_h0": m["limits_equal_h0"]["max_cost_usd"], "limits_not_above_h0": all(m["limits"][k] <= H.A1.DEFAULTS[k] for k in H.LIMIT_KEYS), "h0_unchanged": not m["h0_verify_differences"]}
    return {"ok": all(checks.values()), "checks": checks, "suffix_chars": m["suffix_chars"], "reasons": [k for k, v in checks.items() if not v]}


def historical(config):
    """Coverage of the lineage's recorded failures by the candidate's retrieval. Descriptive; not a quality score."""
    r = config.get("retrieval", {})
    if not r.get("enabled"):
        return {"lineage": None, "recorded": 0, "covered": [], "missing": [], "coverage": None, "by_level": {}}
    known = EXP.Memory().failures(lineage=r["lineage"], k=1000)
    got = set(H.build_context(config)[1]["failures"])
    by = {}
    for f in known:
        c = by.setdefault(f["level"], {"recorded": 0, "covered": 0})
        c["recorded"] += 1
        c["covered"] += f["id"] in got
    return {"lineage": r["lineage"], "recorded": len(known), "covered": sorted(got), "missing": sorted(f["id"] for f in known if f["id"] not in got),
            "coverage": round(len(got) / len(known), 4) if known else None, "by_level": by}


def screen(config):
    t = time.time()
    c = compatibility(config)
    return {"static": static(config), "compatibility": c, "historical": historical(config) if c["ok"] else None, "refuse": not c["ok"],
            "cost": {"api_usd": 0.0, "gpu_h": 0.0, "simulator_runs": 0, "wall_s": round(time.time() - t, 3)}, "use": "refusal of invalid or incompatible candidates only; not a ranking"}


# ------------------------------------------------------------------ calibration statistics

def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r, i = [0.0] * len(v), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1                       # average rank for ties
        i = j + 1
    return r


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties; None when undefined (fewer than 3 pairs or a constant side)."""
    if len(x) != len(y) or len(x) < 3:
        return None
    a, b = _ranks(x), _ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va, vb = sum((p - ma) ** 2 for p in a), sum((q - mb) ** 2 for q in b)
    return None if va == 0 or vb == 0 else sum((p - ma) * (q - mb) for p, q in zip(a, b)) / (va * vb) ** 0.5


def topk_recall(screen_scores, true_scores, k):
    """Share of the screen's top-k that belongs to the true top-k (by full evaluation), counting ties at the k-th
    true score as members. k is capped at the number of candidates; None when there is none."""
    k = min(k, len(true_scores))
    if k < 1:
        return None
    top = lambda v: set(sorted(range(len(v)), key=lambda i: (-v[i], i))[:k])  # noqa: E731
    cut = sorted(true_scores, reverse=True)[k - 1]                     # anything tied with the k-th true score is an equally valid member
    return len([i for i in top(screen_scores) if true_scores[i] >= cut]) / k


def false_rejection(passed, true_scores, useful_at):
    """Among candidates whose full evaluation reaches `useful_at`, the share the screen refused; None if there is none."""
    useful = [p for p, s in zip(passed, true_scores) if s >= useful_at]
    return None if not useful else sum(not p for p in useful) / len(useful)


def calibration_report(screen_scores, passed, true_scores, k, useful_at, screen_cost, full_cost):
    n = len(true_scores)
    if n == 0 or not any(passed):
        return {"n": n, "note": "nothing passed the screen: no selection, no statistic"}
    sel = max((i for i in range(n) if passed[i]), key=lambda i: (screen_scores[i], -i))     # the screen can only select what it let through
    kept = sum(passed)
    return {"n": n, "spearman": spearman(screen_scores, true_scores), "topk_recall": topk_recall(screen_scores, true_scores, k), "k": k, "false_rejection": false_rejection(passed, true_scores, useful_at),
            "selected_by_screen_true_score": true_scores[sel], "best_true_score": max(true_scores), "selection_regret": max(true_scores) - true_scores[sel],
            "cost_with_screen": n * screen_cost + kept * full_cost, "cost_without_screen": n * full_cost,
            "note": "with n this small every statistic needs an interval (exact permutation for Spearman, Clopper-Pearson for the rates); Spearman 0.8 is a target, not a gate"}
