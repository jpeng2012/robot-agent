"""V2-F061: F057's observer with one difference: the footprint size it hands to the planner.

`Sized` is v2_f057_observer.Corrected. Its detection, identification, tracking, quality checks, statuses, abstentions
and position estimates are inherited unchanged. The differences are

  1. the half sides of a box-shaped TASK object in `geometry` (fixed at the first look, read by the planner for the
     footprint radius and the grasp candidates) are the cluster's `size_half` (v2_f061_vision.extent: the union
     extent minus the displacement measured between the cameras) instead of F051's union extent `rect_half`;
  2. the radius of an obstacle (a cluster that is not a task object) is the half diagonal of its `size_half`.

A round object's radius (F051's ring fit), every height and resting height, and the symmetry period are unchanged.
The quality checks of later looks keep comparing a cluster's `rect_half` with the first look's `rect_half`
(`seen_geometry`): what the observer accepts, holds or abstains on does not depend on the new size.
No simulator pose, size or segmentation is read."""
import numpy as np

import v2_f057_observer as X57
import v2_f061_vision as S

V = X57.V


class Sized(X57.Corrected):
    seen_geometry, correct = None, True

    def _detect(self):
        old = V.detect
        V.detect = S.detect                                             # F051's detect with `size_half` added to every cluster; everything else it returns is F051's
        try:
            return super()._detect()
        finally:
            V.detect = old

    def _first(self, dets, rec):
        ok = super()._first(dets, rec)
        if ok:
            self.seen_geometry = self.geometry
        if ok and self.correct:
            self.geometry = {o: ({**g} if self.meta[i][0] == "round" else {**g, "half": [*[float(x) for x in rec["objects"][i]["cluster"]["size_half"]], g["half"][2]]})
                             for i, (o, g) in enumerate(self.geometry.items())}
        return ok

    def _quality(self, i, d):
        g, self.geometry = self.geometry, self.seen_geometry
        try:
            return super()._quality(i, d)
        finally:
            self.geometry = g

    @staticmethod
    def _obstacle(d):
        return (float(d["rect_centre"][0]), float(d["rect_centre"][1]), float(np.hypot(*d.get("size_half", d["rect_half"]))))


class SizedOff(Sized):
    """The ablation: the same class with the correction switched off. The planner is handed F057's sizes."""
    correct = False
    _obstacle = staticmethod(X57.Corrected._obstacle)
