#!/usr/bin/env python3
"""PER002, read-only investigation of the difference between the hook's DECLARED shank axis and the axis estimated
from rendered depth. Nothing is modified: no asset, annotation, evaluator or estimator. Runs under VABAR's interpreter.

  cd ../external/vabar_study/VABAR && uv run python <this file> sim       reads the built scene: hook placement, shapes, declared feature in world
  <VABAR python> per002_shank_check.py analyse                             mesh sections, rendered points against the mesh, estimator against both axes

Three geometries are kept apart:
  declared   the `shank` feature of the asset record (what the task's own evaluator reads)
  visible    the hook's mesh as rendered (hook_2.stl at the entity's placement)
  collision  the shapes the physics collides
Inputs for `analyse`: the mesh file, docs/per002/shank_sim_shapes.json (from `sim`), and the existing development
renders and estimates under traces/per002 (not regenerated)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VABAR = ROOT.parent / "external/vabar_study/VABAR"
MESH = VABAR / "tasks/tool_hanging/assets/scissor_holders/hook_2.stl"
SIM_OUT, OUT = ROOT / "docs/per002/shank_sim_shapes.json", ROOT / "docs/per002/shank_axis_investigation.json"
DEV = ROOT / "traces/per002/dev"
ARM_X_MM = (15.0, 54.0)                                                  # the straight part of the arm, read off the sections below


def sim():
    import vabar
    vabar.install()
    import newton
    from robosimstudio.assetlib.semantics.snapshot import Snapshot
    from robosimstudio_bench.envs.env import get_task, make_env
    from robosimstudio_bench.goals.query import query
    out = {}
    for task_name, hook in (("tool_hanging/wrenches_level1", "wrench_hook_1"),):
        env = make_env(get_task(task_name))
        env.reset(episode_id=0)
        h, m = (env.handles if hasattr(env, "handles") else env.scene.handles), env.model
        e = h.entity(hook)
        geo = {int(getattr(newton.GeoType, k)): k for k in dir(newton.GeoType) if k.isupper()}
        flags = {k: int(getattr(newton.ShapeFlags, k)) for k in dir(newton.ShapeFlags) if k.isupper()}
        st, sf, sc, tr = m.shape_type.numpy(), m.shape_flags.numpy(), m.shape_scale.numpy(), m.shape_transform.numpy()
        shapes = []
        for i in e.shapes:
            v = np.asarray(m.shape_source[i].vertices)
            shapes.append({"index": int(i), "label": m.shape_label[i], "type": geo[int(st[i])], "flags": [k for k, b in flags.items() if int(sf[i]) & b], "scale": [float(x) for x in sc[i]], "transform_xyz_qxyzw": [float(x) for x in tr[i]],
                           "source_vertices": int(len(v)), "source_bounds": [v.min(0).round(4).tolist(), v.max(0).round(4).tolist()]})
        feat = query(Snapshot(ctx=env.make_context()), "geometry", f"{hook}.shank", doc=env.doc)
        out[hook] = {"task": task_name, "static": bool(e.static), "entity_xform_xyz_qxyzw": [float(x) for x in np.asarray(e.xform)], "shapes": shapes, "visual_shapes": [int(i) for i in e.visual_shapes],
                     "collision_shapes": [int(i) for i in e.collision_shapes], "declared_shank_world": {"axis": [[float(x) for x in p] for p in feat["axis"]], "radius": float(feat["radius"])}}
    SIM_OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1), file=sys.__stdout__)


def dist(x):
    x = np.asarray(x, dtype=np.float64)
    return {"n": int(len(x)), "median": round(float(np.median(x)), 3), "min": round(float(x.min()), 3), "max": round(float(x.max()), 3)} if len(x) else None


def analyse():
    import trimesh
    from scipy.spatial.transform import Rotation
    import per002_estimate as E
    sys.path.insert(0, str(VABAR / "tasks/tool_hanging/assets"))
    mesh = trimesh.load(MESH)
    simrec = json.loads(SIM_OUT.read_text())["wrench_hook_1"]
    # 1. the mesh in its own frame [mm]: section of the arm at stations along the reach
    sections = []
    for x in (15, 20, 30, 40, 50, 54, 56, 58, 60):
        p2, T = mesh.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0]).to_2D()
        poly = max(p2.polygons_full, key=lambda p: p.area)
        c = (T @ np.r_[np.array(poly.centroid.coords[0]), 0, 1])[:3]
        v = (T @ np.c_[np.array(poly.exterior.coords), np.zeros(len(poly.exterior.coords)), np.ones(len(poly.exterior.coords))].T).T[:, :3]
        sections.append({"x_mm": x, "centroid_y_mm": round(float(c[1]), 3), "centroid_z_mm": round(float(c[2]), 3), "y_extent_mm": [round(float(v[:, 1].min()), 3), round(float(v[:, 1].max()), 3)],
                         "z_extent_mm": [round(float(v[:, 2].min()), 3), round(float(v[:, 2].max()), 3)], "area_mm2": round(float(poly.area), 3)})
    arm = [s for s in sections if ARM_X_MM[0] <= s["x_mm"] <= ARM_X_MM[1]]
    arm_c = np.array([np.mean([s["centroid_y_mm"] for s in arm]), np.mean([s["centroid_z_mm"] for s in arm])])
    # the declared feature, read from the asset record's text (not imported: the record module needs the simulator)
    src = (VABAR / "tasks/tool_hanging/assets/records.py").read_text()
    half_t = float(src.split("HOOK_ARM_HALF_THICKNESS = ")[1].split()[0])
    centre_y = float(src.split("HOOK_ARM_CENTER_Y = ")[1].split()[0])
    declared_local_mm = {"axis": [[61.1, centre_y * 1e3, half_t * 1e3], [0.0, centre_y * 1e3, half_t * 1e3]], "radius": half_t * 1e3}
    # 2. frames: local [mm] -> world [m]
    xf = np.array(simrec["entity_xform_xyz_qxyzw"])
    R, t, s = Rotation.from_quat(xf[3:7]).as_matrix(), xf[:3], simrec["shapes"][0]["scale"][0]
    to_world = lambda P: (np.atleast_2d(P) * s) @ R.T + t                  # noqa: E731
    to_local = lambda W: ((np.atleast_2d(W) - t) @ R) / s                  # noqa: E731
    decl_w = np.array(simrec["declared_shank_world"]["axis"])
    decl_from_record = to_world(np.array(declared_local_mm["axis"]))
    vis_axis_local = np.array([[61.092, arm_c[0], arm_c[1]], [0.0, arm_c[0], arm_c[1]]])     # the straight arm's centroid line, over the same reach
    vis_w = to_world(vis_axis_local)
    frames = {"local_axes_in_world": {k: R[:, i].round(4).tolist() for i, k in enumerate("xyz")}, "scale": s,
              "declared_axis_world_from_feature_query": decl_w.round(6).tolist(), "declared_axis_world_from_record_and_placement": decl_from_record.round(6).tolist(),
              "feature_query_minus_record_placement_mm": round(float(np.abs(decl_w - decl_from_record).max()) * 1e3, 4),
              "visible_arm_centroid_axis_world": vis_w.round(6).tolist(), "declared_minus_visible_world_mm": ((decl_w[0] - vis_w[0]) * 1e3).round(3).tolist()}
    # 3. rendered observations against the mesh and against both axes
    meta = json.loads((DEV / "meta.json").read_text())
    est = json.loads((ROOT / "traces/per002/dev_estimates.json").read_text())["scenes"]
    ids = {n: int(i) for i, n in meta["segmentation_names"].items()}
    world_mesh = trimesh.Trimesh(to_world(mesh.vertices), mesh.faces, process=False)
    mid_decl, mid_vis = decl_w.mean(0), vis_w.mean(0)
    ax = (decl_w[1] - decl_w[0]) / np.linalg.norm(decl_w[1] - decl_w[0])
    per_cam = {}
    for cam in meta["cameras"]:
        surf, rows = [], []
        for scene in ("d0_reset", "d1_table_yaw40", "d5_lifted_roll25"):      # the hook is unoccluded by the wrench in these
            z = np.load(DEV / scene / f"{cam}.npz")
            hm = z["seg"] == ids[E.HOOK]
            e = est[scene][cam]["hook_M1"]
            if hm.sum() < E.MIN_ROD_POINTS or not e["available"]:
                continue
            P = E.backproject(z["depth"], z["K"], z["camera_to_world"], hm)[0]
            sub = P[np.random.default_rng(0).choice(len(P), min(len(P), 3000), replace=False)]
            surf.append(np.abs(trimesh.proximity.closest_point(world_mesh, sub)[1]) * 1e3)
            a, d = np.array(e["axis_point"]), np.array(e["axis_direction"])
            off = lambda m: (lambda rel: rel - (rel @ d) * d)(a - m)          # noqa: E731  from the reference point to the estimated line
            row = {"scene": scene, "to_declared_mm": round(float(np.linalg.norm(off(mid_decl))) * 1e3, 3), "to_declared_world_z_mm": round(float(off(mid_decl)[2]) * 1e3, 3),
                   "to_visible_mm": round(float(np.linalg.norm(off(mid_vis))) * 1e3, 3), "to_visible_world_z_mm": round(float(off(mid_vis)[2]) * 1e3, 3), "radius_mm": round(e["radius"] * 1e3, 3)}
            # the same cylinder fit on the straight arm only, and on the arm with the upturned tip
            L = to_local(P)
            for name, sel in (("straight_arm_only", (L[:, 0] > ARM_X_MM[0]) & (L[:, 0] < ARM_X_MM[1]) & (L[:, 1] < 6.0)), ("arm_and_tip", (L[:, 0] > ARM_X_MM[0]) & (L[:, 1] < 9.0))):
                Q = P[sel]
                if len(Q) < E.MIN_ROD_POINTS:
                    continue
                c = Q.mean(0)
                dd = np.linalg.svd(Q - c, full_matrices=False)[2][0]
                a2, d2, r2, _ = E.cylinder_fit(Q, c, dd, z["camera_to_world"][:3, 3])
                o = (lambda rel: rel - (rel @ d2) * d2)(a2 - mid_vis)
                row[name] = {"points": int(len(Q)), "to_visible_mm": round(float(np.linalg.norm(o)) * 1e3, 3), "to_visible_world_z_mm": round(float(o[2]) * 1e3, 3), "radius_mm": round(r2 * 1e3, 3),
                             "angle_deg": round(float(np.degrees(np.arccos(min(1.0, abs(float(d2 @ ax)))))), 3)}
            rows.append(row)
        if rows:
            per_cam[cam] = {"rendered_point_to_mesh_surface_mm": dist(np.concatenate(surf)), "estimates": rows}
    allrows = [r for c in per_cam.values() for r in c["estimates"]]
    out = {"what": "read-only investigation; no asset, annotation, evaluator or estimator was changed",
           "mesh_local_mm": {"file": str(MESH.relative_to(VABAR)), "vertices": int(len(mesh.vertices)), "triangles": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight), "bounds": mesh.bounds.round(3).tolist(), "sections": sections,
                             "straight_arm_x_range": list(ARM_X_MM), "straight_arm_centroid_y_z": arm_c.round(3).tolist()},
           "declared_local_mm": declared_local_mm,
           "declared_minus_arm_centroid_local_mm": {"y": round(centre_y * 1e3 - float(arm_c[0]), 3), "z": round(half_t * 1e3 - float(arm_c[1]), 3)},
           "frames": frames, "collision": {"shapes": simrec["shapes"], "visual_shapes": simrec["visual_shapes"], "collision_shapes": simrec["collision_shapes"]},
           "observations": per_cam,
           "summary": {"estimate_to_declared_mm": dist([r["to_declared_mm"] for r in allrows]), "estimate_to_declared_world_z_mm": dist([r["to_declared_world_z_mm"] for r in allrows]),
                       "estimate_to_visible_mm": dist([r["to_visible_mm"] for r in allrows]), "estimate_to_visible_world_z_mm": dist([r["to_visible_world_z_mm"] for r in allrows]),
                       "straight_arm_only_to_visible_mm": dist([r["straight_arm_only"]["to_visible_mm"] for r in allrows if "straight_arm_only" in r]),
                       "straight_arm_only_world_z_mm": dist([r["straight_arm_only"]["to_visible_world_z_mm"] for r in allrows if "straight_arm_only" in r]),
                       "arm_and_tip_to_visible_mm": dist([r["arm_and_tip"]["to_visible_mm"] for r in allrows if "arm_and_tip" in r]),
                       "arm_and_tip_world_z_mm": dist([r["arm_and_tip"]["to_visible_world_z_mm"] for r in allrows if "arm_and_tip" in r])}}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("declared_minus_arm_centroid_local_mm", "frames", "summary")}, indent=1))
    for cam, v in per_cam.items():
        print(cam, v["rendered_point_to_mesh_surface_mm"], json.dumps(v["estimates"][0]))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("sim", "analyse"):
        sys.exit(__doc__)
    {"sim": sim, "analyse": analyse}[sys.argv[1]]()
