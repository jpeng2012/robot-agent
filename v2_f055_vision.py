#!/usr/bin/env python3
"""V2-F055: RGB appearance of depth clusters and identity assignment. Pure numpy; no simulator is imported here, and
nothing in this file can read an object pose, a segmentation id or an object size. (V1 has unrelated files named
f055*; this milestone is v2_f055_*.)

Appearance of a cluster: the median colour of the image pixels whose depth points fall on the cluster, relative to the
colour of the counter in the same image, as two opponent channels and a brightness. Depth says WHERE an object is and how large; colour only says WHICH one it is.

What an observer is told about a task object (`describe`): the type named in the task ('cookie dough ball', 'ice cube',
'sugar cube'), which gives a coarse shape class; a reference colour of the named object from a catalogue measured on
development scenes; a size rank among the task's objects of the same type ('medium' before 'large'); and, where the
task names one of two look-alikes, a spatial designation ('the left one'). No object size is given."""
import itertools

import numpy as np

RGB_NOISE = {"clean": 0.0, "nominal": 0.02}                             # per-channel Gaussian noise of one frame (colour in 0..1)
RGB_GAIN, RGB_BALANCE = {"clean": 0.0, "nominal": 0.08}, {"clean": 0.0, "nominal": 0.03}     # per task and camera: exposure error, and white-balance error per channel
LUMA_WEIGHT = 0.5                                                       # brightness counts half: it changes with exposure and shading, colour does not
COUNTER_BAND_M, COUNTER_MIN_PIXELS = 0.004, 200                        # counter pixels: points this close to the counter's height; fewer: no reference for that camera
PATCH_FRAC, MIN_PIXELS = 0.8, 12                                        # pixels within this fraction of the footprint's half-width of its centre; fewer pixels: no appearance
# reference colours (red-green, yellow-blue, weighted brightness; relative to the counter) of the objects a task may name: medians over the development scenes on clean images
CATALOGUE = {"cookie_dough": [0.190, 0.349, 0.300], "ice_cube_s": [0.000, 0.000, 0.434], "ice_cube_m": [-0.040, -0.067, 0.402], "ice_cube_l": [0.000, 0.001, 0.378], "sugar_cube": [0.126, 0.165, 0.298]}
TYPES = {"cookie_dough": ("cookie_dough", "round", 0), "ice_cube_s": ("ice_cube", "cube", 0), "ice_cube_m": ("ice_cube", "cube", 1), "ice_cube_l": ("ice_cube", "cube", 2), "sugar_cube": ("sugar_cube", "cube", 0)}     # family, shape class, size rank within the family: from the NAMES
APP_MAX, APP_MARGIN = 0.065, 0.04                                        # a cluster further than this from a type's reference colour is not of that type; two assignments closer than the margin are not told apart by colour
APP_TRACK = 0.08                                                        # later looks: a cluster this close to an object's own first-look colour may be that object
FILL_GAP, SIZE_GAP_M, SQUARE_TOL_M = 0.03, 0.0012, 0.008                # F052's margins between round and box and between size ranks; a 'cube' has a footprint with sides this close
ALIKE_SIZE_M = 0.004                                                    # clusters whose footprint sides and height differ by less than this are of one size (F051's size tolerance)
REL_MARGIN_M = 0.03                                                     # 'the left one': left of its look-alike by at least this much


def perturb_rgb(rgb, level, task_seed, look, cam, frame):
    """One colour frame (float, 0..1) as the camera returns it at `level`: exposure and white-balance errors fixed per
    task and camera, pixel noise new in every frame. Occlusion needs nothing here: a pixel without a depth return has
    no point, and its colour is never read."""
    x = np.asarray(rgb, float)
    if RGB_GAIN[level] or RGB_BALANCE[level]:
        r = np.random.default_rng([55, 1, int(task_seed), int(cam)])
        x = x * (1 + r.uniform(-1, 1) * RGB_GAIN[level]) * (1 + r.uniform(-1, 1, 3) * RGB_BALANCE[level])
    if RGB_NOISE[level]:
        x = x + np.random.default_rng([55, 2, int(task_seed), int(look), int(cam), int(frame)]).normal(size=x.shape) * RGB_NOISE[level]
    return np.clip(x, 0.0, 1.0)


def feature(colours):
    """(red-green, yellow-blue, weighted brightness) of the median colour of an (N, 3) array."""
    r, g, b = np.median(np.asarray(colours, float), axis=0)
    return [float(r - g), float((r + g) / 2 - b), float(LUMA_WEIGHT * (r + g + b) / 3)]


def distance(f, g):
    return float(np.linalg.norm(np.asarray(f, float) - np.asarray(g, float)))


def references(views, images, table_z, area):
    """Per camera, the median colour of the counter inside the work area as that camera sees it (None with too few
    counter pixels). Object colours are divided by it: the counter is the same in every scene, so an exposure or
    white-balance error of the camera cancels."""
    out = []
    for (P, px, *_), img in zip(views, images):
        on = (np.abs(P[:, 2] - table_z) <= COUNTER_BAND_M) & (P[:, 0] >= area[0][0]) & (P[:, 0] <= area[0][1]) & (P[:, 1] >= area[1][0]) & (P[:, 1] <= area[1][1])
        out.append(np.median(img[px[on, 0], px[on, 1]], axis=0) if on.sum() >= COUNTER_MIN_PIXELS else None)
    return out


def appearance(d, views, images, table_z, refs):
    """Appearance of the described cluster `d`: the colours, relative to the counter's, at the pixels of the points of
    every camera that lie over the middle of its footprint. `views`: per camera (points, pixels, ...); `images`: per
    camera an (H, W, 3) array; `refs`: references(). None with too few pixels."""
    c, r = np.asarray(d["rect_centre"], float), PATCH_FRAC * float(min(d["rect_half"]))
    cols = []
    for (P, px, *_), img, ref in zip(views, images, refs):
        if ref is None:
            continue
        near = (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) <= r) & (P[:, 2] >= table_z + 0.006) & (P[:, 2] <= table_z + d["height"] + 0.004)
        cols.append(img[px[near, 0], px[near, 1]] / np.maximum(ref, 1e-3))
    cols = np.concatenate(cols) if cols else np.zeros((0, 3))
    return feature(cols) if len(cols) >= MIN_PIXELS else None


def describe(objects, relations=None):
    """The task's object descriptions from their names (see the module text). `relations`: {object index: 'left' |
    'right' | 'near' | 'far'} where the task designates one of two look-alikes."""
    return [{"name": o, "type": TYPES[o][0], "class": TYPES[o][1], "rank": TYPES[o][2], "relation": (relations or {}).get(i) or (relations or {}).get(str(i))} for i, o in enumerate(objects)]


def _size(d, round_):
    return (d["ring_radius"] or d["circle_radius"]) if round_ else float(np.sqrt(d["rect_half"][0] * d["rect_half"][1]))


def _consistent(desc, dets, a):
    """Is the assignment a (object -> cluster) consistent with the shapes and size ranks of the descriptions?"""
    rounds = [dets[a[i]]["fill"] for i, x in enumerate(desc) if x["class"] == "round"]
    boxes = [dets[a[i]]["fill"] for i, x in enumerate(desc) if x["class"] != "round"]
    if rounds and boxes and min(boxes) - max(rounds) < FILL_GAP:
        return False
    for i, x in enumerate(desc):
        if x["class"] == "cube" and abs(dets[a[i]]["rect_half"][0] - dets[a[i]]["rect_half"][1]) > SQUARE_TOL_M:
            return False
    for i, x in enumerate(desc):
        for j, y in enumerate(desc):
            if x["type"] == y["type"] and x["rank"] < y["rank"] and _size(dets[a[j]], y["class"] == "round") - _size(dets[a[i]], x["class"] == "round") < SIZE_GAP_M:
                return False
    return True


def _designated(desc, dets, a, others):
    """Does object i's cluster in assignment a satisfy the task's designation against the clusters it could be
    confused with (`others[i]`)? Objects without a designation fail when they have such a cluster."""
    for i, x in enumerate(desc):
        if not others[i]:
            continue
        if not x["relation"]:
            return False
        axis, sign = (1, 1) if x["relation"] == "left" else (1, -1) if x["relation"] == "right" else (0, -1) if x["relation"] == "near" else (0, 1)
        mine = dets[a[i]]["rect_centre"][axis]
        if any(sign * (mine - dets[k]["rect_centre"][axis]) < REL_MARGIN_M for k in others[i]):
            return False
    return True


def alike(a, b):
    """Are two clusters of one size?"""
    return bool(abs(a["rect_half"][0] - b["rect_half"][0]) <= ALIKE_SIZE_M and abs(a["rect_half"][1] - b["rect_half"][1]) <= ALIKE_SIZE_M and abs(a["height"] - b["height"]) <= ALIKE_SIZE_M)


def assign(desc, dets, feats):
    """First look: which cluster is which task object. Returns (assignment or None, record). Every assignment of the
    objects to different clusters whose colours fit the named objects and whose shapes and size ranks are consistent
    is a hypothesis; its cost is the summed colour distance. A cluster is a LOOK-ALIKE of an object's cluster when the
    object takes it in another hypothesis within APP_MARGIN of the best, or when it is left over, is of the same size,
    and its colour fits the object (or could not be measured). The best hypothesis is accepted when no object has a
    look-alike - or when the task's spatial designation picks the object out among its look-alikes. Otherwise nothing
    is assigned: shape estimates are too noisy to rule a look-alike out."""
    n, ks = len(desc), [k for k, f in enumerate(feats) if f is not None]
    cost = {(i, k): distance(feats[k], CATALOGUE[desc[i]["name"]]) for i in range(n) for k in ks}
    hyp = []
    for a in itertools.permutations(ks, n):
        if all(cost[i, a[i]] <= APP_MAX for i in range(n)) and _consistent(desc, dets, a):
            hyp.append((sum(cost[i, a[i]] for i in range(n)), a))
    rec = {"hypotheses": len(hyp), "colour_distance": [[None if (i, k) not in cost else round(cost[i, k], 4) for k in range(len(dets))] for i in range(n)]}
    if not hyp:
        rec["why"] = "no assignment of the clusters fits the task's object descriptions"
        return None, rec
    hyp.sort()
    close = [a for c, a in hyp if c - hyp[0][0] < APP_MARGIN]

    def look_alikes(a):
        out = []
        for i in range(n):
            ks_i = {b[i] for b in close if b[i] != a[i]}
            ks_i |= {k for k in range(len(dets)) if k not in a and alike(dets[k], dets[a[i]]) and (feats[k] is None or cost[i, k] <= APP_MAX)}
            out.append(sorted(ks_i))
        return out
    ok = [(a, look_alikes(a)) for a in close]
    ok = [(a, la) for a, la in ok if _designated(desc, dets, a, la)]
    rec["hypotheses_not_told_apart_by_colour"] = len(close)
    if len(ok) == 1:
        a, la = ok[0]
        who = [i for i in range(n) if la[i]]
        rec.update({"by": "the task's spatial designation of a look-alike" if who else "appearance and shape", "look_alikes": who, "margin": float(hyp[1][0] - hyp[0][0]) if len(hyp) > 1 else None})
        return list(a), rec
    rec["why"] = "look-alike clusters that neither colour, shape nor the task's description tells apart"
    return None, rec
