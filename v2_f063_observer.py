#!/usr/bin/env python3
"""V2-F063: identity containment for F057's corrected observer. (V1 has unrelated files named f063*; this milestone is
v2_f063_*.) F057's observer, F056's decision functions and thresholds, and F055's and F052's observers are imported
unchanged; `Contained` differs from v2_f057_observer.Corrected in two association decisions and in nothing else.

The two defects (F062; traced in docs/v2_f063/trace.json):

  A  first look. The task names one of two look-alikes by a spatial designation ('the left one'). The designation is
     the only evidence that tells identical objects apart, and it is evidence only when it is checked against the
     other look-alike. F055's assignment (kept by F056 and F057) checked it against the look-alike clusters it found
     and accepted the assignment when it found none - also for a designated object, whose twin was then simply not
     among the candidates (too few points, or no cluster at all). The one twin seen got the designated identity.
     Rule here: an assignment in which a designated object has no look-alike cluster is not accepted. The look
     abstains as `uncertain` (a better view may show the twin), exactly as F056's other uncertain first looks: the
     worker may take the overview and ask once more. Objects without a designation are accepted on one hypothesis as
     before; nothing is inferred from the missing twin.

  B  later looks. A cluster that stands where a tracked object is expected and only fails a size or stillness check
     is that object seen badly (F056's selective rule: the estimate is held). F055's association left that cluster
     among the clusters "nothing accounts for", so another object that had gone missing could be re-acquired onto it.
     Rule here: a cluster kept for a track is accounted for. It is not a candidate for any other track or obstacle.
     The missing object is then `occluded` or `lost` by F057's unchanged rules, and the look abstains.

Neither rule creates a state, a held status or a pose. Rule A only withholds an assignment. Rule B only removes a
candidate cluster; where the removed cluster was one of several that fitted a missing object, the object may now be
re-acquired onto the one cluster left, which is F057's unchanged rule applied to the clusters nothing else accounts
for. No simulator pose, size, colour table or segmentation is read: see tests/test_v2_f063.py."""
import numpy as np

import v2_f057_observer as X

N = X.N
O, F, V, W, Q = X.O, X.F, X.V, X.W, N.Q
TABLE_Z = N.TABLE_Z
UNCHECKED = "the task designates one of two look-alikes and no look-alike is seen to check the designation against"


def unchecked(desc, identity):
    """Task objects with a spatial designation that the accepted assignment did not check against any look-alike."""
    return [i for i, x in enumerate(desc) if x["relation"] and i not in (identity.get("look_alikes") or [])]


class Contained(X.Corrected):
    containment = True

    # ---------------------------------------------------------------------------------------------------- first look
    def _first(self, dets, rec):
        """v2_f056_observer.ConfidentObserver._first (calibrated) with rule A after the assignment."""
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
        if self.containment and unchecked(self.desc, rec["identity"]):      # rule A
            rec["identity"].update({"designation_unchecked": unchecked(self.desc, rec["identity"]), "why": UNCHECKED, "uncertain": True})
            rec.update({"why_abstain": UNCHECKED, "uncertain": True})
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
    def _associate(self):
        """F056's association; rule B: the cluster kept for a track (it stands where the track is expected and the
        track is not opened) is accounted for and leaves the clusters offered to other tracks."""
        dets, task, obst, free, info = super()._associate()
        if self.containment:
            kept = {id(d) for d, why in task if d is not None and why and not self._is_open(d, why)}
            free = [k for k in free if id(dets[k]) not in kept]
        return dets, task, obst, free, info


class ContainedOff(Contained):
    """The ablation: both rules switched off. Must decide exactly as v2_f057_observer.Corrected."""
    containment = False
