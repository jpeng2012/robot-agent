#!/usr/bin/env python3
"""V2-F057: the state correction of F056's combined observer. (V1 has unrelated files named f057*; this milestone is
v2_f057_*.) F056's observer, its decision functions and thresholds, the association and F055's and F052's observers are
imported unchanged; `Corrected` differs from v2_f056_observer.Both only in which estimates a look may return.

The defect (F055's tracker, inherited by F056). At a later look a task object without an accepted cluster kept its
last estimate (status `held`) unless a cluster nothing accounted for was in view. An object reported `lost` because
such a cluster was in view was still returned at its old place when it was not the object to grasp; that cluster was
then adopted as an obstacle, so at the NEXT look nothing was unaccounted for any more and the object was `held` at the
place it had left, also as the object to grasp. (`held` here means "the estimate is held", not "held in the gripper".)

The rule here: an estimate is returned only with support in the look that returns it.

  status       support                                                     returned
  accepted     a cluster where the object is expected that passes the checks   observed pose
  reacquired   the one cluster elsewhere that fits the object's first look      observed pose
  held         a cluster stands where the object is expected, not confidently   last accepted pose (F056's selective
               another object, seen badly (`kept`)                              rule, unchanged)
  predicted    the robot grasped the object and released it at the target       the commanded target (as F051-F056)
               (the executor's verified grasp and release), not seen since
  occluded     nothing: no cluster where it is expected, nothing unaccounted    NO state: the look abstains
  lost         nothing: not where it was and something else is, or a grasp or   NO state: the look abstains
               release of it failed, or it was lost before and not found since
  ambiguous    several clusters fit, or one cluster fits several tracks         NO state (as F055, F056)

`lost` is kept (`unverified`) until a cluster is accepted for the object: no later look can turn it into `held` or
`predicted`. The object's first-look signature and its last accepted pose are kept as history for re-association and
are never returned as a state. A look that abstains commits nothing, so the cluster of a displaced object is not
adopted as an obstacle and stays a candidate for the next look. Every abstention of a later look is marked `uncertain`
as in F056: the worker may take the overview and ask once more.
No simulator pose, size, colour table or segmentation is read: see tests/test_v2_f057.py."""
import numpy as np

import v2_f056_observer as N

O, F, V, W = N.O, N.F, N.V, N.W
SUPPORT = {"accepted": "cluster", "reacquired": "cluster", "held": "cluster in place, seen badly", "predicted": "verified grasp and release"}


class Corrected(N.Both):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.unverified = [False] * self.n                              # the object's estimate has no support until a cluster is accepted for it
        self.history = [[] for _ in range(self.n)]                      # per object: (look, status); identity history, never a state

    def note_move(self, i, tgt, grasped=True, released=True):
        """The executor has finished a move of object i. Only a verified grasp AND release put the object at the
        commanded target without its being seen. A grasp that failed leaves the estimate where it was and without
        support (the hand has been at the object); a release that failed leaves it expected near the target and
        without support. Either way the next look must see it."""
        if grasped:
            super().note_move(i, tgt)
        if not (grasped and released):
            self.unverified[i] = True
        self.history[i].append((len(self.looks), "carried and released" if grasped and released else "grasped, release not verified" if grasped else "grasp failed"))

    def look(self, need=()):
        if self.geometry is None or self.gave_up:
            out = O.RobustObserver.look(self, need)
            if out[0] is not None:
                out[1]["support"] = ["cluster"] * self.n
                for i in range(self.n):
                    self.history[i].append((out[1].get("index", 0), "accepted"))
            return out
        rec = {"index": len(self.looks), "first": False}
        dets, task, obst, free, info = self._associate()
        first = [list(why) for _, why in task]
        if any(self._is_open(d, why) for d, why in task) or any(task[i][1] for i in need) or any(self.unverified[i] and task[i][1] for i in range(self.n)):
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
        own = {id(d) for i, (d, why) in enumerate(task) if d is not None and why and i not in open_t}
        unclaimed = [k for k in free if k not in claims and id(dets[k]) not in own]
        objs, new, reasons = [], list(self.est), []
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
                    reasons.append("an object's identity cannot be told from what is seen: look-alike clusters, none where it is expected")
                elif self.moved[i] and not self.unverified[i]:
                    o.update({"status": "predicted", "cluster": None})
                    if i in need:
                        reasons.append("the object to grasp has no accepted estimate since the robot last carried it")
                elif self.unverified[i] or self.moved[i] or d is not None or unclaimed:
                    o.update({"status": "lost", "cluster": None})      # it is not assumed to stand where it stood, at this look or at any later one
                    reasons.append("a task object is not where it was and is not recognised among what is seen")
                else:
                    o.update({"status": "occluded", "cluster": None})  # nothing says it has gone, and nothing shows it: no state without seeing it
                    reasons.append("a task object is not seen where it is expected")
            elif why:                                                   # it stands where it is expected and is seen badly
                o.update({"first_status": "request", "why": why, "kept": True, "cluster": None})
                if self.unverified[i]:
                    o["status"] = "lost"
                    reasons.append("a task object whose grasp or release failed, or that was lost, is not seen well enough to be accepted")
                else:
                    o["status"] = "predicted" if self.moved[i] else "held"
                    if self.moved[i] and i in need:
                        reasons.append("the object to grasp has no accepted estimate since the robot last carried it")
            elif first[i]:
                o["reobserved"] = True
            if o["status"] in ("accepted", "reacquired"):
                new[i] = self._state(i, o["cluster"])[0]
            if o["status"] == "lost":
                self.unverified[i] = True
            o["support"] = SUPPORT.get(o["status"])
            self.history[i].append((rec["index"], o["status"]))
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
        rec.update({"objects": objs, "abstain": bool(reasons), "obstacles": len(obstacles), "unexplained_clusters": len(free), "support": [o["support"] for o in objs], "unverified": list(self.unverified)})
        self.looks.append(rec)
        if reasons:
            rec.update({"why_abstain": reasons[0], "uncertain": True})
            return None, rec
        self.obstacles, self.obst_sig = obstacles, sigs
        for i in range(self.n):
            if objs[i]["status"] in ("accepted", "reacquired"):
                self.unverified[i] = False
            if new[i] is not self.est[i]:
                self.est[i], self.moved[i] = new[i], False
        return tuple(self.est), rec
