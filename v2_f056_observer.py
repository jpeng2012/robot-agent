#!/usr/bin/env python3
"""V2-F056: confidence-aware tracking on F055's tracking observer. (V1 has unrelated files named f056*; this milestone
is v2_f056_*.) F055's observers and F052's geometry are imported unchanged; `ConfidentObserver` with both switches off
decides exactly as v2_f055_observer.TrackingObserver (tests/test_v2_f056.py).

  calibrated  the decisions of v2_f056_vision: the first look's assignment with the round / box margin as evidence and
              view-aware look-alikes; at later looks one fit distance in place of three limits, and a colour difference
              that counts against a track only when it is large for the view it was measured in
  selective   an identity is kept while nothing says the object has moved. A track is OPENED for re-association only
              when no cluster stands where it is expected, or the cluster standing there is confidently another
              object. A cluster that stands there and merely fails a size or stillness check (in development: an object
              cut by the hand camera's image border after the hand has come close) is that object seen badly: the
              estimate is held as in F052, and clusters elsewhere that nothing accounts for do not put it in doubt.
              New frames are taken only when a track is open or the object to grasp has no accepted estimate
  uncertain   every abstention's record says whether a better view might resolve it. The observer never moves the
              robot; v2_f056_worker may then take the hand camera up for an overview and ask once more (`retry`)
No simulator pose, size, colour table or segmentation is read: see tests/test_v2_f056.py."""
import numpy as np

import v2_f055_observer as C
import v2_f056_vision as Q

O, F, V, W = C.O, C.F, C.V, C.W
TABLE_Z = C.TABLE_Z


class ConfidentObserver(C.TrackingObserver):
    calibrated, selective = False, False

    def retry(self):
        """A new view has been taken: a first look that gave up may be attempted again."""
        self.gave_up = None

    # ---------------------------------------------------------------------------------------------------- first look
    def _first(self, dets, rec):
        if not self.calibrated:
            return super()._first(dets, rec)
        cand = [k for k, d in enumerate(dets) if self._inside(d) and d["points"] >= W.MIN_QUALITY_POINTS]
        rec["candidates"], rec["outside_the_region"] = len(cand), len(dets) - len(cand)
        if len(cand) < self.n:
            rec.update({"why_abstain": f"{len(cand)} clusters inside the task's region for {self.n} task objects", "uncertain": True})
            return False
        sub = [dets[k] for k in cand]
        a, rec["identity"] = Q.assign(self.desc, sub, [d["appearance"] for d in sub])
        if a is None:
            rec.update({"why_abstain": rec["identity"]["why"], "uncertain": rec["identity"]["uncertain"]})
            return False
        rec.pop("uncertain", None)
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

    # --------------------------------------------------------------------------------------------------- later looks
    def _differs(self, sig, d):
        if self.calibrated:
            return Q.colour_differs(sig, d)
        a, b = sig["appearance"], d.get("appearance")
        return bool(a is not None and b is not None and F.distance(a, b) > F.APP_TRACK)

    def _fits(self, sig, d):
        if self.calibrated:
            return bool(d["points"] >= W.MIN_QUALITY_POINTS and Q.fit(sig, d) <= Q.FIT_MAX)
        return super()._fits(sig, d)

    def _why(self, i, d):
        return list(self._quality(i, d)) + (["colour"] if self._differs(self.sig[i], d) else [])

    def _is_open(self, d, why):
        if not self.selective:
            return bool(why)
        return d is None or ("colour" in why and (self.calibrated or Q.view(d) == "well"))

    def _associate(self):
        """v2_f055_observer.TrackingObserver._associate with this class's colour test for the obstacles."""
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
            ok = k is not None and not self._differs(self.obst_sig[j], dets[k])
            obst.append(k if ok else None)
            if ok:
                used.add(k)
        return dets, task, obst, [k for k in range(len(dets)) if k not in used], info

    def look(self, need=()):
        if self.geometry is None or self.gave_up:
            return O.RobustObserver.look(self, need)
        rec = {"index": len(self.looks), "first": False}
        dets, task, obst, free, info = self._associate()
        first = [list(why) for _, why in task]
        if self.selective:
            again = any(self._is_open(d, why) for d, why in task) or any(task[i][1] for i in need)
        else:
            again = any(why for _, why in task) or any(k is None for k in obst) or bool(free)
        if again:
            rec["reobserved"] = True                                    # NEW frames before anything is decided
            dets, task, obst, free, info = self._associate()
        rec.update({"clusters": len(dets), "corrections": info})
        open_t = [i for i in range(self.n) if task[i][1] and self._is_open(*task[i])]
        open_o = [j for j in range(len(obst)) if obst[j] is None]
        fit_t = {i: [k for k in free if self._fits(self.sig[i], dets[k])] for i in open_t}
        fit_o = {j: [k for k in free if self._fits(self.obst_sig[j], dets[k])] for j in open_o}
        claims = {}
        for key, ks in [(("t", i), fit_t[i]) for i in open_t] + [(("o", j), fit_o[j]) for j in open_o]:
            for k in ks:
                claims.setdefault(k, []).append(key)
        if self.selective:
            own = {id(d) for i, (d, why) in enumerate(task) if d is not None and why and i not in open_t}
        else:
            own = {id(d) for d, why in task if d is not None and why and "colour" not in why}
        unclaimed = [k for k in free if k not in claims and id(dets[k]) not in own]
        objs, new, abstain, why_abstain = [], list(self.est), False, None
        for i in range(self.n):
            d, why = task[i]
            o = {"status": "accepted", "cluster": d}
            if why and i in open_t:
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
                    o.update({"status": "lost", "cluster": None})
                    if i in need:
                        abstain, why_abstain = True, why_abstain or "the object to grasp is not where it was and is not recognised among what is seen"
                else:
                    o.update({"status": "predicted", "cluster": None})
                    if i in need:
                        abstain, why_abstain = True, why_abstain or "the object to grasp has no accepted estimate since the robot last carried it"
            elif why:                                                   # selective: it stands where it is expected and is seen badly; F052's rule
                o.update({"first_status": "request", "why": why, "kept": True, "cluster": None, "status": "predicted" if self.moved[i] else "held"})
                if self.moved[i] and i in need:
                    abstain, why_abstain = True, why_abstain or "the object to grasp has no accepted estimate since the robot last carried it"
            elif first[i]:
                o["reobserved"] = True
            if o["status"] in ("accepted", "reacquired"):
                new[i] = self._state(i, o["cluster"])[0]
            objs.append(o)
        obstacles, sigs, taken = [], [], {id(o["cluster"]) for o in objs if o["cluster"] is not None}
        for j, k in enumerate(obst):
            if k is None and len(fit_o[j]) == 1 and len(claims[fit_o[j][0]]) == 1:
                k = fit_o[j][0]
            if k is not None:
                obstacles.append(self._obstacle(dets[k])), sigs.append(self.obst_sig[j]), taken.add(id(dets[k]))
            elif not self.obst_sig[j].get("late"):
                obstacles.append(self.obstacles[j]), sigs.append(self.obst_sig[j])
        for k in free:
            if id(dets[k]) not in taken and id(dets[k]) not in own:
                obstacles.append(self._obstacle(dets[k])), sigs.append({**self._signature(dets[k]), "late": True})
        rec.update({"objects": objs, "abstain": bool(abstain), "obstacles": len(obstacles), "unexplained_clusters": len(free)})
        self.looks.append(rec)
        if abstain:
            rec.update({"why_abstain": why_abstain, "uncertain": True})     # a later abstention is always about something not seen well enough or not found; whether a new view helps is for the view to show
            return None, rec
        self.obstacles, self.obst_sig = obstacles, sigs
        for i in range(self.n):
            if new[i] is not self.est[i]:
                self.est[i], self.moved[i] = new[i], False
        return tuple(self.est), rec


class Calibrated(ConfidentObserver):
    calibrated = True


class Selective(ConfidentObserver):
    selective = True


class Both(ConfidentObserver):
    calibrated, selective = True, True
