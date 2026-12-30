"""VABAR-005: OUR generated layout extension for the official two-model wrench task (tool_hanging/wrenches).

The official task document has no sampler: every episode index is the same scene. This sampler is NOT part of the
benchmark. It reuses the benchmark's own layout vocabulary and magnitudes (tasks/tool_hanging/layouts.py): the level-1
position jitter (+-2 cm per axis) and the level-2 yaw jitter (+-5 degrees), applied to each wrench about its official
pose, with the benchmark's own footprint test for the table edge and for overlap. Hooks, arms and everything else stay
official. Imported only inside the simulator process (VABAR's interpreter)."""
import numpy as np

POS_M, YAW_DEG = 0.02, 5.0


def jitter(task, episode_id, rng, **_):
    from tasks.tool_hanging import layouts as L
    half = np.asarray(L.CELL.half[:2], dtype=float)
    out, occupied = {}, []
    for obj in (o for o in task.objects if not o.static):
        nominal = np.asarray(obj.pose[:2], dtype=float)
        for _ in range(4096):
            xy = nominal + rng.uniform(-POS_M, POS_M, size=2)
            yaw = float(rng.uniform(-np.deg2rad(YAW_DEG), np.deg2rad(YAW_DEG)))
            fp = L._corners(xy, "wrench", yaw)
            if np.all(fp.min(axis=0) >= -half) and np.all(fp.max(axis=0) <= half) and not any(L._overlap(fp, x) for x in occupied):
                occupied.append(fp)
                out[obj.name] = L._object_xform(obj, xy, yaw)
                break
        else:
            raise RuntimeError(f"no valid pose for {obj.name}")
    return {"object_xforms": out}


SAMPLERS = {"jitter": jitter}
