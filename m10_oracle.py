"""SCALE001-M10 D0 oracle: TRUSTED DIAGNOSTIC CODE ONLY (plan §12.3, user decisions A8 and B, 2026-12-08).

Privileged simulator geometry never reaches a deployable controller, a coding agent, retrieved memory or an F2 run.
It exists only along this path, every step of which is trusted code started by the trusted D0 runner (m10_d0.py):

  m10_d0_host.py (a proxy around the frozen insertion host's episode)
    -> m10_oracle_client.py, a separate process in the benchmark's own environment, the only reader of the episode's
       simulator RPC token, asking sim_geom_points (peg and hole body frames) and sim_info (live progress)
    -> truth(): peg end, peg axis, hole top, hole axis in the agent's world frame; frame_check() against eef_pose
    -> deliver(): what the T1 diagnostic program receives as observation["oracle"] (optionally offset, for D1)
    -> the full truth row goes only to the trusted oracle log (<run>/trusted/oracle/...), never to a trace

The T1 diagnostic PROGRAM is diagnostic_program(): the deployable insert_f2.py, byte for byte, followed by ORACLE_APPENDIX,
which redefines make_geometry(). insert_f2.py itself contains no oracle reader. Under any host other than
m10_d0_host.py the observation has no "oracle" key (the frozen host's projection allowlists its fields), so the
appendix fails closed ("oracle_absent").

Tier names: T1 = oracle peg end and hole (diagnostic program, oracle delivered). "V under D0" = the deployable program
unchanged, run under m10_d0_host.py with nothing delivered and the truth logged; with the fixture-mounted cameras of
this benchmark it is the T2 tier of the user's request (oracle hole frame + sensor-derived peg) — see plan §12.11."""
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOYABLE = ROOT / "insert_f2.py"
HOLE_DEPTH = 0.025
HAND = "gripper0_right_gripper"                                              # amendment 5: the rigid gripper body (its geom is read; robot0_right_hand has none)
GRIP_SITE_M = 0.097                                                         # the TCP (gripper0_grip_site): identity-rotation child of HAND at (0, 0, 0.097) m
W_FROM_B = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))        # eef_pose base vector -> world
INTEGRITY = {"peak_force_n": 30.0, "tcp_displacement_m": 0.002, "oracle_s_max": 5.0, "deadline_slack_s": 60.0,   # D0 per-episode stop thresholds (m10_d0_host.integrity; frozen plan values)
             "rest_tcp_m": 0.00005}                                # amendment 3: an observation is "at rest" if the simulator TCP moved <= 0.05 mm across it
MARK = "\n\n# ===== m10_oracle.ORACLE_APPENDIX: TRUSTED D0 DIAGNOSTIC ONLY - never part of the deployable controller =====\n"
ORACLE_APPENDIX = MARK + '''
class OracleGeometry:
    """D0 tier T1. Reads observation["oracle"], which only the trusted D0 host adds. Fails closed when it is absent."""
    src = "or"

    def estimate(self, obs, tcp, R_tcp, measure):
        o = obs.get("oracle")
        if not isinstance(o, dict) or not {"hole_top", "hole_axis", "peg_end", "peg_axis"} <= set(o):
            return {"valid": False, "src": "or", "note": "oracle_absent"}
        ht = np.asarray(o["hole_top"], dtype=np.float64).reshape(3)
        return {"valid": True, "r": np.asarray(o["peg_end"], dtype=np.float64).reshape(3) - ht, "hole_axis": unit(o["hole_axis"]),
                "peg_axis": unit(o["peg_axis"]), "sigma": 0.0, "src": "or"}


def make_geometry():
    return OracleGeometry()
'''
TIERS = {"T1": "oracle peg end and hole top delivered to the T1 diagnostic program",
         "VD0": "nothing delivered; the deployable program runs unchanged and the truth is logged (T2 under fixture-mounted cameras)"}


def deployable_source():
    return DEPLOYABLE.read_text()


def diagnostic_program():
    """The T1 diagnostic program text: the deployable controller unchanged, then the oracle provider."""
    return deployable_source() + ORACLE_APPENDIX


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def truth(frames, eef_pose):
    """sim_geom_points body frames (robot0_link0 axes and origin, taken as the agent world: base origin, sim world axes)
    -> peg end (held_asset origin = peg base), peg axis, hole top, hole axis, TCP, in the agent's world frame."""
    import numpy as np
    peg, hole = frames["held_asset"], frames["fixed_asset"]
    hr = np.asarray(hole["rot"], dtype=np.float64)
    hb = np.asarray(hole["pos"], dtype=np.float64)
    out = {"peg_end": np.asarray(peg["pos"], dtype=np.float64), "peg_axis": np.asarray(peg["rot"], dtype=np.float64)[:, 2],
           "hole_top": hb + HOLE_DEPTH * hr[:, 2], "hole_axis": hr[:, 2], "tcp": np.array(W_FROM_B) @ np.asarray(eef_pose, dtype=np.float64)[:3]}
    if HAND in frames:                                                    # amendment 3/5: the gripper body frame from the same locked read as the peg (atomic peg-in-hand)
        out["hand_pos"], out["hand_rot"] = np.asarray(frames[HAND]["pos"], dtype=np.float64), np.asarray(frames[HAND]["rot"], dtype=np.float64)
    e = np.asarray(eef_pose, dtype=np.float64)                            # amendment 5: TCP orientation from eef_pose (extrinsic xyz), world axes, for the frame validation
    ca, sa, cb, sb, cc, sc = math.cos(e[3]), math.sin(e[3]), math.cos(e[4]), math.sin(e[4]), math.cos(e[5]), math.sin(e[5])
    rz, ry, rx = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]), np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]), np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    out["tcp_rot"] = np.array(W_FROM_B) @ rz @ ry @ rx
    return out


def frame_check(t):
    """The oracle frame must agree with eef_pose: the held peg end hangs below the TCP (rigid grasp, hand facing down;
    benchmark init: 32.4 mm +- 3 mm below the finger ends). A wrong frame assumption fails this by centimetres."""
    d = t["tcp"] - t["peg_end"]
    return bool(math.hypot(d[0], d[1]) < 0.008 and 0.015 < d[2] < 0.06)


def _rot(v, axis, ang):
    import numpy as np
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * (k @ v) * (1 - math.cos(ang))


def deliver(t, inject=None):
    """observation["oracle"] for T1. inject (D1 only, pre-registered per item): {"e_m": [dx, dy], "tilt_deg", "azimuth_deg"}
    offsets the hole top in the horizontal plane and tilts the hole axis by tilt_deg about the horizontal axis at
    azimuth_deg. The peg values are never altered."""
    import numpy as np
    ht, ha = np.array(t["hole_top"], dtype=np.float64), np.array(t["hole_axis"], dtype=np.float64)
    if inject:
        e = inject.get("e_m") or [0.0, 0.0]
        ht = ht + np.array([float(e[0]), float(e[1]), 0.0])
        if inject.get("tilt_deg"):
            az = math.radians(float(inject.get("azimuth_deg", 0.0)))
            ha = _rot(ha, [math.cos(az), math.sin(az), 0.0], math.radians(float(inject["tilt_deg"])))
    return {"hole_top": ht, "hole_axis": ha, "peg_end": np.array(t["peg_end"], dtype=np.float64), "peg_axis": np.array(t["peg_axis"], dtype=np.float64)}
