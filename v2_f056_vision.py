#!/usr/bin/env python3
"""V2-F056: identity confidence for F055's RGB-D observers. Pure numpy; no simulator is imported here, and nothing in
this file can read an object pose, a segmentation id or an object size. (V1 has unrelated files named f056*; this
milestone is v2_f056_*.)

F055's measurements are unchanged (v2_f055_vision: colour of a depth cluster relative to the counter, the catalogue of
reference colours, the task's descriptions). What changes is how the measurements are combined into a decision, after the diagnosis
of F055's abstentions (v2_f056_study, `diagnosis`): most were caused by a limit, not by missing evidence. Here

  view      a cluster is seen WELL or POORLY: poorly when the camera that gives most of its points cuts it at the image
            border, or when it has few points. In development every colour outlier of a true cluster was such a view
  first look  F055's assignment with two changes. (1) The round / box margin is asked for only where colour does not
            already separate the round objects from the boxes; in F055 it vetoed 11 of 14 abstaining first looks at
            the nominal level although colour had identified every object. (2) A poorly seen left-over cluster is a
            possible look-alike on its height and a wider colour limit: a look-alike is never ruled out by a poor
            measurement (F055's one wrong naming). F055's colour limit and margin are kept
  fit       of a cluster to a track (later looks): colour, footprint and height differences against the track's first
            look as ONE distance in units of their scales, instead of three separate limits
  uncertain an abstention is marked as one that a better view might resolve, or not (clusters seen well and the task
            does not say which of two look-alikes it means)

Identical objects stay indistinguishable: a look-alike is found by size and plausible colour, never ruled out by a
better colour fit, and only the task's designation (first look) or an object that stayed in place (later) tells them
apart."""
import itertools

import numpy as np

import v2_f055_vision as F

POOR_POINTS = 100                                                       # fewer points: seen poorly
APP_MAX_POOR = 0.17                                                     # a POORLY seen cluster this close to a reference colour may still be that object (development: every true cluster within 0.167)
SIGMA_T = (0.025, 0.006, 0.002)                                         # track fit: scales of the colour distance, the footprint half-side (m) and the height (m) against the first look's
FIT_MAX = 3.0                                                           # a cluster within this distance of a track may be that object (development: 99% of true clusters seen well, 93% seen poorly; 0.1% of other objects)
COLOUR_DIFFERS = {"well": 0.075, "poor": 0.15}                          # a cluster standing where a track is expected is another object only when its colour is this far from the track's


def view(d):
    """'well' or 'poor' (see the module text)."""
    pc = d.get("per_camera") or [d["points"]]
    main = int(np.argmax(pc))
    return "poor" if d["points"] < POOR_POINTS or bool((d.get("cut_by_image") or [False] * len(pc))[main]) else "well"


def _consistent(desc, dets, a, cost):
    """F055's shape and size-rank test of an assignment, except that the round / box margin is asked for only where
    colour does not already separate the round objects from the boxes: where the cluster named round could not be any
    of the task's boxes by colour, and no cluster named a box could be the round object."""
    rnd = [i for i, x in enumerate(desc) if x["class"] == "round"]
    box = [i for i, x in enumerate(desc) if x["class"] != "round"]
    by_colour = all(cost[j, a[i]] > F.APP_MAX and cost[i, a[j]] > F.APP_MAX for i in rnd for j in box)
    if rnd and box and not by_colour and min(dets[a[j]]["fill"] for j in box) - max(dets[a[i]]["fill"] for i in rnd) < F.FILL_GAP:
        return False
    for i, x in enumerate(desc):
        if x["class"] == "cube" and abs(dets[a[i]]["rect_half"][0] - dets[a[i]]["rect_half"][1]) > F.SQUARE_TOL_M:
            return False
    for i, x in enumerate(desc):
        for j, y in enumerate(desc):
            if x["type"] == y["type"] and x["rank"] < y["rank"] and F._size(dets[a[j]], y["class"] == "round") - F._size(dets[a[i]], x["class"] == "round") < F.SIZE_GAP_M:
                return False
    return True


def may_be(x_cost, d, mine):
    """Could the left-over cluster d be a second object of the kind whose cluster is `mine`? F055's test (one size,
    colour within the limit); and for a POORLY seen cluster, whose colour and footprint are not to be trusted: one
    height and a colour within the wider limit. A look-alike is never ruled out by a poor measurement."""
    if x_cost is None:
        return bool(F.alike(d, mine))
    if F.alike(d, mine) and x_cost <= F.APP_MAX:
        return True
    return bool(view(d) == "poor" and abs(d["height"] - mine["height"]) <= F.ALIKE_SIZE_M and x_cost <= APP_MAX_POOR)


def assign(desc, dets, feats):
    """First look: which cluster is which task object. Returns (assignment or None, record). v2_f055_vision.assign with
    the two changes above; limits and margins are F055's. The confidence of an accepted assignment is the colour margin
    to the next hypothesis. `record['uncertain']` says whether an abstention might be resolved by a better view: True
    unless every candidate is seen well and the task does not say which of two look-alikes it means."""
    n, ks = len(desc), [k for k, f in enumerate(feats) if f is not None]
    cost = {(i, k): F.distance(feats[k], F.CATALOGUE[desc[i]["name"]]) for i in range(n) for k in ks}
    hyp = []
    for a in itertools.permutations(ks, n):
        if all(cost[i, a[i]] <= F.APP_MAX for i in range(n)) and _consistent(desc, dets, a, cost):
            hyp.append((sum(cost[i, a[i]] for i in range(n)), a))
    poor = any(view(d) == "poor" for d in dets)
    rec = {"hypotheses": len(hyp), "colour_distance": [[None if (i, k) not in cost else round(cost[i, k], 4) for k in range(len(dets))] for i in range(n)], "views": [view(d) for d in dets]}
    if not hyp:
        rec.update({"why": "no assignment of the clusters fits the task's object descriptions", "uncertain": True})
        return None, rec
    hyp.sort()
    close = [a for c, a in hyp if c - hyp[0][0] < F.APP_MARGIN]

    def look_alikes(a):
        out = []
        for i in range(n):
            ks_i = {b[i] for b in close if b[i] != a[i]}
            ks_i |= {k for k in range(len(dets)) if k not in a and may_be(cost.get((i, k)), dets[k], dets[a[i]])}
            out.append(sorted(ks_i))
        return out
    ok = [(a, look_alikes(a)) for a in close]
    ok = [(a, la) for a, la in ok if F._designated(desc, dets, a, la)]
    rec.update({"hypotheses_not_told_apart_by_colour": len(close), "confidence": float(hyp[1][0] - hyp[0][0]) if len(hyp) > 1 else None})
    if len(ok) == 1:
        a, la = ok[0]
        who = [i for i in range(n) if la[i]]
        rec.update({"by": "the task's spatial designation of a look-alike" if who else "appearance and shape", "look_alikes": who})
        return list(a), rec
    rec.update({"why": "look-alike clusters that neither colour, shape nor the task's description tells apart", "uncertain": bool(poor)})
    return None, rec


def fit(sig, d):
    """Distance of cluster d from a track's first-look signature: colour, footprint and height differences, each in
    units of its scale, as one number. The colour term is left out when either colour is unknown. F055 asked for each
    difference to be inside its own limit, with a footprint limit (4 mm) that one true cluster in ten missed."""
    sc, sh, sz = SIGMA_T
    a, b = sig["appearance"], d.get("appearance")
    zc = 0.0 if a is None or b is None else F.distance(a, b) / sc
    zh = max(abs(d["rect_half"][0] - sig["half"][0]), abs(d["rect_half"][1] - sig["half"][1])) / sh
    zz = abs(d["height"] - sig["height"]) / sz
    return float(np.sqrt(zc * zc + zh * zh + zz * zz))


def colour_differs(sig, d):
    """Is the cluster confidently NOT the track's object by colour? A poorly seen cluster needs a larger difference."""
    a, b = sig["appearance"], d.get("appearance")
    return bool(a is not None and b is not None and F.distance(a, b) > COLOUR_DIFFERS[view(d)])
