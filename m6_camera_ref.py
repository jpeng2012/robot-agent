"""Reference camera model of the simulated cloth scene (SCALE001-M6-A0 amendment 4; nonprivileged robot description).
numpy only, so it can be copied into a capability. It takes the "camera_calibration" part of
/evidence/robot_description.json and, for the wrist cameras, a Robot of /evidence/robot_kinematics.py (embed what you
need in your program: a capability cannot read files). Nothing here knows about the cloth or the goal.

  C = Cameras(calibration, robot)       calibration = robot_description["camera_calibration"]; robot = Robot(kinematics)
  C.world_from_camera(name, row)        4x4 pose of a camera in the world frame (row: the 14-number state; the fixed
                                        camera ignores it)
  uv, depth, visible = C.project(name, points_xyz, row)   pixel coordinates (u right, v down, from the image's top-left
                                        corner; pixel [i, j] of the image array covers u in [j, j+1), v in [i, i+1)),
                                        distance in front of the camera along its optical axis (m), and whether the
                                        point is in front of the near plane and inside the image
  origin, dirs = C.ray(name, uv, row)   world origin and unit directions of the viewing rays through pixel coordinates

Camera frame (as the renderer uses it): x right, y up, the camera looks along -z. An ideal pinhole without distortion:
u = cx + fx * x / -z,  v = cy - fy * y / -z."""
import numpy as np


class Cameras:
    def __init__(self, calibration, robot=None):
        self.cal, self.robot = calibration, robot
        self.width, self.height = int(calibration["image"]["width"]), int(calibration["image"]["height"])
        self.near = float(calibration["near_clip_m"])

    def K(self, name):
        c = self.cal["cameras"][name]
        return np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])

    def world_from_camera(self, name, row=None):
        c = self.cal["cameras"][name]
        P = np.asarray(c["parent_from_camera"], dtype=np.float64)
        if c["parent_body_index"] is None:
            return P
        if self.robot is None or row is None:
            raise ValueError(f"{name} rides body {c['parent_body']}: give the Robot and the 14-number row")
        R, p = self.robot.fk(self.robot.q16(row))
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R[c["parent_body_index"]], p[c["parent_body_index"]]
        return M @ P

    def project(self, name, points, row=None):
        c = self.cal["cameras"][name]
        W = self.world_from_camera(name, row)
        x = np.linalg.solve(W[:3, :3], (np.asarray(points, dtype=np.float64).reshape(-1, 3) - W[:3, 3]).T).T   # world -> camera frame (exact inverse of the pose)
        depth = -x[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([c["cx"] + c["fx"] * x[:, 0] / depth, c["cy"] - c["fy"] * x[:, 1] / depth], axis=1)
        visible = (depth > self.near) & (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
        return uv, depth, visible

    def ray(self, name, uv, row=None):
        c = self.cal["cameras"][name]
        W = self.world_from_camera(name, row)
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        d = np.stack([(uv[:, 0] - c["cx"]) / c["fx"], -(uv[:, 1] - c["cy"]) / c["fy"], -np.ones(len(uv))], axis=1) @ W[:3, :3].T
        return W[:3, 3].copy(), d / np.linalg.norm(d, axis=1, keepdims=True)
