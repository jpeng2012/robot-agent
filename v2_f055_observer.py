#!/usr/bin/env python3
"""V2-F055: object identity for F052's robust observer. (V1 has unrelated files named f055*; this milestone is
v2_f055_*.)

Depth gives geometry exactly as in F052 (its corrections, clustering, footprints and quality checks are reused
unchanged). Two observers are added:

  RGBDObserver      identity at the FIRST look from colour, shape and the task's descriptions (v2_f055_vision.assign):
                    any number of clusters may stand in the task's region; those that are not task objects become
                    obstacles for the planner. Later looks are F052's (clusters taken by position).
  TrackingObserver  the same first look; at later looks every known thing on the counter - task objects and obstacles -
                    is a track with a position, a colour and a size. A cluster is accepted for a track where the track
                    is expected (F052's checks, and its colour must fit). Whatever is left - a track without a cluster,
                    a cluster without a track - is looked at again on new frames, and then resolved by colour and size:
                      re-acquired  exactly one unexplained cluster fits the track, and it fits no other open track
                      held / predicted  nothing fits and nothing is unaccounted for (F052's rule: hidden, or not
                                   seen since it was carried)
                      lost         the object is not seen where it stood (or what stands there has another colour)
                                   and there are clusters nothing accounts for: it is not assumed to stand where it
                                   stood; the look abstains if it is the object to grasp
                      abstain      several clusters fit, or one cluster fits several open tracks: the identity cannot
                                   be told from what is seen, and the look returns no state
                    An object that stayed where it was is matched first, so of two look-alikes the one that moved is
                    identified by elimination; when both have moved nothing identifies them.
No simulator pose, size, colour table or segmentation is read: see tests/test_v2_f055.py."""
import numpy as np

import v2_f052_observer as O
import v2_f055_vision as F

V, W = O.V, O.W
TABLE_Z, AREA = O.TABLE_Z, O.AREA


class RGBDObserver(O.RobustObserver):
    def __init__(self, cam, t, frames=O.FRAMES):
        super().__init__(cam, t, frames)
        self.desc = F.describe(self.objs, t.get("relations"))
        self.meta = [("round" if d["class"] == "round" else "box", d["rank"]) for d in self.desc]
        self.sig, self.obst_sig, self._seen = [None] * self.n, [], None

    def _detect(self):
        cap = self.cam.capture(self.frames)
        vs, info = O.views(cap)
        dets, scene = V.detect(vs, TABLE_Z, AREA)
        imgs = [np.median(np.stack(c["rgb"]), axis=0) for c in cap]
        self._seen = (vs, imgs, TABLE_Z, F.references(vs, imgs, TABLE_Z, AREA))
        dets = [d for d in dets if d["height"] < V.BAND_M[1] - O.BAND_TOP_MARGIN_M]
        for d in dets:
            d["appearance"] = F.appearance(d, *self._seen)
        return dets, scene, info

    @staticmethod
    def _signature(d):
        return {"appearance": d.get("appearance"), "half": [float(x) for x in d["rect_half"]], "height": float(d["height"])}

    def _first(self, dets, rec):
        cand = [k for k, d in enumerate(dets) if self._inside(d) and d["points"] >= W.MIN_QUALITY_POINTS]
        rec["candidates"], rec["outside_the_region"] = len(cand), len(dets) - len(cand)
        if len(cand) < self.n:
            rec["why_abstain"] = f"{len(cand)} clusters inside the task's region for {self.n} task objects"
            return False
        sub = [dets[k] for k in cand]
        a, rec["identity"] = F.assign(self.desc, sub, [d["appearance"] for d in sub])
        if a is None:
            rec["why_abstain"] = rec["identity"]["why"]
            return False
        geo, period = {}, []
        for i, o in enumerate(self.objs):
            _, (hx, hy, hz) = self._state(i, sub[a[i]])
            geo[o] = {"half": [hx, hy, hz], "rest_z": TABLE_Z + hz}
            order = O.R41.symmetry_order(O.M.SHAPE[o], [hx, hy, hz])
            period.append(2 * np.pi / order if order else None)
        self.geometry, self.period, self.rest_z = geo, period, [geo[o]["rest_z"] for o in self.objs]
        for i in range(self.n):
            self.est[i], self.sig[i] = self._state(i, sub[a[i]])[0], self._signature(sub[a[i]])
        rec["objects"] = [{"status": "accepted", "cluster": sub[a[i]]} for i in range(self.n)]
        rest = [d for k, d in enumerate(dets) if k not in [cand[j] for j in a]]
        self.obstacles, self.obst_sig = [self._obstacle(d) for d in rest], [self._signature(d) for d in rest]
        rec["obstacles"] = len(self.obstacles)
        return True


class TrackingObserver(RGBDObserver):
    def _fits(self, sig, d):
        """May cluster d be the thing with signature sig, wherever it stands? Colour (when both are known), footprint
        and height against the signature."""
        a, b = sig["appearance"], d.get("appearance")
        if a is not None and b is not None and F.distance(a, b) > F.APP_TRACK:
            return False
        return bool(d["points"] >= W.MIN_QUALITY_POINTS and abs(d["rect_half"][0] - sig["half"][0]) <= W.SIZE_TOL_M and abs(d["rect_half"][1] - sig["half"][1]) <= W.SIZE_TOL_M and abs(d["height"] - sig["height"]) <= W.HEIGHT_TOL_M)

    def _why(self, i, d):
        why = list(self._quality(i, d))
        a, b = self.sig[i]["appearance"], d.get("appearance")
        if a is not None and b is not None and F.distance(a, b) > F.APP_TRACK:
            why.append("colour")
        return why

    def _associate(self):
        """One observation: every track against the clusters where it is expected. Returns the clusters, per task
        object (cluster or None, reasons), per obstacle (cluster index or None), and the clusters nothing accounts for."""
        dets, scene, info = self._detect()
        pred = [e[:2] for e in self.est] + [o[:2] for o in self.obstacles]
        m = V.match(dets, pred, W.MATCH_MAX_M)
        parts = V.split(scene, pred[:self.n], range(self.n), W.MATCH_MAX_M)
        task, used = [], set()
        for i in range(self.n):
            k = m.get(i)
            d = dets[k] if k is not None else parts.get(i)
            if d is not None and "appearance" not in d:
                d["appearance"] = F.appearance(d, *self._seen)
            why = ["missing"] if d is None else self._why(i, d)
            task.append((d, why))
            if k is not None and not why:
                used.add(k)
        obst = []
        for j in range(len(self.obstacles)):
            k = m.get(self.n + j)
            a, b = self.obst_sig[j]["appearance"], None if k is None else dets[k].get("appearance")
            ok = k is not None and not (a is not None and b is not None and F.distance(a, b) > F.APP_TRACK)
            obst.append(k if ok else None)
            if ok:
                used.add(k)
        return dets, task, obst, [k for k in range(len(dets)) if k not in used], info

    def look(self, need=()):
        if self.geometry is None or self.gave_up:
            return super().look(need)
        rec = {"index": len(self.looks), "first": False}
        dets, task, obst, free, info = self._associate()
        first = [list(why) for _, why in task]
        if any(why for _, why in task) or any(k is None for k in obst) or free:
            rec["reobserved"] = True                                    # something is not where it is expected, or something is there that nothing accounts for: NEW frames before anything is decided
            dets, task, obst, free, info = self._associate()
        rec.update({"clusters": len(dets), "corrections": info})
        open_t = [i for i in range(self.n) if task[i][1]]
        open_o = [j for j in range(len(obst)) if obst[j] is None]
        fit_t = {i: [k for k in free if self._fits(self.sig[i], dets[k])] for i in open_t}
        fit_o = {j: [k for k in free if self._fits(self.obst_sig[j], dets[k])] for j in open_o}
        claims = {}
        for key, ks in [(("t", i), fit_t[i]) for i in open_t] + [(("o", j), fit_o[j]) for j in open_o]:
            for k in ks:
                claims.setdefault(k, []).append(key)
        own = {id(d) for d, why in task if d is not None and why and "colour" not in why}     # a cluster standing where its object is expected that only fails a size or stillness check is that object seen badly, not something new
        unclaimed = [k for k in free if k not in claims and id(dets[k]) not in own]
        objs, new, abstain, why_abstain = [], list(self.est), False, None
        for i in range(self.n):
            d, why = task[i]
            o = {"status": "accepted", "cluster": d}
            if why:
                o.update({"first_status": "missing" if d is None else "request", "why": why, "fits": len(fit_t[i])})
                ks = fit_t[i]
                if len(ks) == 1 and len(claims[ks[0]]) == 1:
                    o.update({"status": "reacquired", "cluster": dets[ks[0]], "moved_m": float(np.hypot(dets[ks[0]]["rect_centre"][0] - self.est[i][0], dets[ks[0]]["rect_centre"][1] - self.est[i][1]))})
                elif ks:
                    o.update({"status": "ambiguous", "cluster": None})
                    abstain, why_abstain = True, "an object's identity cannot be told from what is seen: look-alike clusters, none where it is expected"
                elif not self.moved[i] and not (unclaimed and (d is None or "colour" in why)):
                    o.update({"status": "held", "cluster": None})
                elif not self.moved[i]:
                    o.update({"status": "lost", "cluster": None})      # not where it was, and something on the counter is unaccounted for: it is not assumed to stand where it stood
                    if i in need:
                        abstain, why_abstain = True, why_abstain or "the object to grasp is not where it was and is not recognised among what is seen"
                else:
                    o.update({"status": "predicted", "cluster": None})
                    if i in need:
                        abstain, why_abstain = True, why_abstain or "the object to grasp has no accepted estimate since the robot last carried it"
            elif first[i]:
                o["reobserved"] = True
            if o["status"] in ("accepted", "reacquired"):
                new[i] = self._state(i, o["cluster"])[0]
            objs.append(o)
        obstacles, sigs, taken = [], [], {id(o["cluster"]) for o in objs if o["cluster"] is not None}
        for j, k in enumerate(obst):
            if k is None and len(fit_o[j]) == 1 and len(claims[fit_o[j][0]]) == 1:
                k = fit_o[j][0]                                         # the obstacle has moved and is found again
            if k is not None:
                obstacles.append(self._obstacle(dets[k])), sigs.append(self.obst_sig[j]), taken.add(id(dets[k]))
            elif not self.obst_sig[j].get("late"):
                obstacles.append(self.obstacles[j]), sigs.append(self.obst_sig[j])     # seen at the first look and not now: it is assumed to stand where it was
        for k in free:
            if id(dets[k]) not in taken and id(dets[k]) not in own:     # nothing accounts for it: an obstacle for as long as it is seen, wherever it came from
                obstacles.append(self._obstacle(dets[k])), sigs.append({**self._signature(dets[k]), "late": True})
        rec.update({"objects": objs, "abstain": bool(abstain), "obstacles": len(obstacles), "unexplained_clusters": len(free)})
        self.looks.append(rec)
        if abstain:
            rec["why_abstain"] = why_abstain
            return None, rec
        self.obstacles, self.obst_sig = obstacles, sigs
        for i in range(self.n):
            if new[i] is not self.est[i]:
                self.est[i], self.moved[i] = new[i], False
        return tuple(self.est), rec
