"""SCALE001-M10 D0 oracle client: TRUSTED, run only by m10_d0_host.py, in the benchmark's own environment. The
episode's simulator RPC credential arrives on stdin (never in an argument or an environment variable, never printed). Read only: sim_geom_points for
the peg and hole body frames (two small named geoms, so no mesh vertices are sent) and sim_info for live progress.
Prints one JSON line. Never started for a deployable (F2) run.
m10_oracle_client/2 (amendment 3): argument "tcp" reads only the simulator TCP; the full read adds the hand body frame
(robot0_right_hand) to the same sim_geom_points call as the peg, so peg-in-hand is one simulator state.
m10_oracle_client/3 (amendment 5, 2026-12-08): sim_geom_points returns a body frame only for a body whose geoms it
iterates, and robot0_right_hand carries no geom, so /2 never received a hand frame (VD0: in_hand_synchronized null).
The full read now names the rigid gripper's collision geom (gripper0_hand_collision, 102 mesh vertices), which returns
the gripper0_right_gripper body frame from the same locked read as the peg; the TCP (gripper0_grip_site) is its
identity-rotation child at (0, 0, 0.097) m (robosuite panda_gripper.xml)."""
import json
import sys

import msgpack
import zmq


def rpc(method, cred, params=None, timeout=5.0):
    s = zmq.Context.instance().socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.setsockopt(zmq.RCVTIMEO, int(timeout * 1000))
    s.connect("tcp://127.0.0.1:5656")
    s.send(msgpack.packb({"method": method, "params": params or {}, "token": cred}))
    r = msgpack.unpackb(s.recv(), raw=False)
    s.close()
    if not r["success"]:
        raise RuntimeError(str(r.get("error"))[:200])
    return r["result"]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"                  # amendment 3: "tcp" = only the simulator TCP and time (the bracket before an observation)
    k = sys.stdin.readline().strip()
    if mode == "tcp":
        i = rpc("sim_info", k)
        print(json.dumps({"sim_tcp_world": i.get("tcp_world"), "sim_time": i.get("sim_time")}, default=str))
        sys.exit(0)
    g = rpc("sim_geom_points", k, {"geoms": ["peg_grip", "hole_floor_pad", "gripper0_hand_collision"], "visible_only": False})   # one locked read: peg, hole, gripper
    i = rpc("sim_info", k)
    print(json.dumps({"frames": {k: g["frames"][k] for k in ("held_asset", "fixed_asset", "gripper0_right_gripper") if k in g["frames"]}, "geoms": sorted(set(g.get("geoms") or []))[:8],
                      "sim_tcp_world": i.get("tcp_world"), "progress": i.get("progress"), "metrics": i.get("metrics"), "sim_time": i.get("sim_time"), "success": i.get("success")}, default=str))
