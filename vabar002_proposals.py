"""VABAR-002: state-bound single-use proposals for 3D scenes. The contract and states are those of AG002/AG004
(robot_agent.proposals.ProposalStore, ag004_agent.SkillProposalStore); only what a proposal is bound to changes.

A proposal is bound to: the episode identity, the state version (a counter the harness advances after every executed
or attempted action, timeout and reset), the provider (program hash), and a QUANTIZED key of the relevant robot and
object state. The key does not rely on exact floating-point equality: positions are compared on a 2 mm grid,
orientations on a 0.02 grid after fixing the quaternion's sign, the gripper on a 5% grid, and the comparison accepts a
neighbouring cell so that a value sitting on a grid boundary does not flip the key between two readings of the same
state."""
import secrets

from ag004_agent import SkillProposalStore

POS, ROT, GRIP = 0.002, 0.02, 0.05


def _cell(v, step):
    return int(round(float(v) / step))


def scene_key3d(obs):
    """{object name: tuple of grid cells} for every arm and object in the observation."""
    key = {}
    for n, o in sorted(obs["objects"].items()):
        q = [float(o.get(k, 0.0)) for k in ("qw", "qx", "qy", "qz")]
        lead = next((x for x in q if abs(x) > 1e-6), 1.0)
        if lead < 0:
            q = [-x for x in q]                                   # q and -q are the same orientation
        key[n] = tuple(_cell(o.get(k, 0.0), POS) for k in ("x", "y", "z")) + tuple(_cell(x, ROT) for x in q) + ((_cell(o["gripper_position"], GRIP),) if o.get("gripper_position") is not None else ())
    return key


def same_scene(a, b):
    """Equal up to one grid cell per component, for the same set of objects."""
    return set(a) == set(b) and all(len(a[n]) == len(b[n]) and all(abs(x - y) <= 1 for x, y in zip(a[n], b[n])) for n in a)


class PoseProposalStore(SkillProposalStore):
    def issue(self, episode, obs_version, obs, artifact_id, program_sha256, action, actions=None, check=None):  # noqa: D102
        bad = check(action, obs, actions) if check else None
        if bad:
            raise ValueError(bad)
        frozen = {"skill": action["skill"], "objects": list(action["objects"]), "params": [float(p) for p in action["params"]]}
        pid = "p-" + secrets.token_hex(3)
        while pid in self._p:
            pid = "p-" + secrets.token_hex(3)
        self._p[pid] = {"proposal_id": pid, "episode": episode, "obs_version": obs_version, "scene": scene_key3d(obs), "artifact_id": artifact_id, "program_sha256": program_sha256, "action": frozen, "state": "open", "outcome": None}
        return self.public(pid)

    def take(self, pid, episode, obs_version, obs, program_sha256_now):
        p = self._p.get(pid) if isinstance(pid, str) else None
        if p is None:
            return None, {"code": "UNKNOWN_PROPOSAL", "detail": "no such proposal id"}
        if p["episode"] != episode:
            return None, {"code": "CROSS_EPISODE", "detail": "this proposal belongs to another episode"}
        if p["state"] != "open":
            return None, {"code": "PROPOSAL_CONSUMED", "detail": f"this proposal is no longer valid ({p['state']}); ask for a new one"}
        if program_sha256_now != p["program_sha256"]:
            self._close(p, "invalidated: program changed")
            return None, {"code": "PROGRAM_CHANGED", "detail": "the registered program is not the one that made this proposal"}
        if obs_version != p["obs_version"] or not same_scene(scene_key3d(obs), p["scene"]):
            self._close(p, "invalidated: stale")
            return None, {"code": "STALE_PROPOSAL", "detail": "the scene changed since this proposal was made; ask for a new one"}
        return {"skill": p["action"]["skill"], "objects": list(p["action"]["objects"]), "params": list(p["action"]["params"])}, None
