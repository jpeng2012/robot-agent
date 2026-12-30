"""AG002: immutable, single-use, state-bound action proposals (harness side).

A registered program proposes an action; the harness keeps the authoritative parameters and gives the agent only an
id and a summary. The agent can execute the proposal by id, decline it, or let it lapse. It cannot change it.

A proposal is bound to the episode, the observation version, the scene it was made for and the program's content
hash. It is consumed by the first execution attempt whatever the outcome (completed, failed, refused, stopped), by a
decline, and by any detected mismatch. Consumption is not completion: the outcome is recorded separately."""
import math
import secrets

MOVED_M, MOVED_RAD = 0.001, 0.01          # an object farther than this from where the proposal saw it makes the proposal stale


def scene_of(obs: dict) -> dict:
    return {n: (float(o["x"]), float(o["y"]), float(o.get("yaw", 0.0))) for n, o in obs["objects"].items()}


def scene_changed(a: dict, b: dict) -> str | None:
    """Why scene b is not the scene a was taken from, or None."""
    if set(a) != set(b):
        return "the set of objects changed"
    for n in sorted(a):
        dyaw = abs((a[n][2] - b[n][2] + math.pi) % (2 * math.pi) - math.pi)
        if math.hypot(a[n][0] - b[n][0], a[n][1] - b[n][1]) > MOVED_M or dyaw > MOVED_RAD:
            return f"{n} moved"
    return None


def check_action(action, obs: dict) -> str | None:
    """Why a program's action is not a well-formed pick_place for this observation, or None. Shape only: feasibility
    is the executor's check, made at execution time."""
    if not isinstance(action, dict):
        return "the action is not a dict"
    if action.get("object") not in obs["objects"]:
        return f"unknown object {action.get('object')!r}"
    t = action.get("target")
    if t == "goal":
        return None
    if not isinstance(t, dict) or not all(isinstance(t.get(k), (int, float)) and not isinstance(t.get(k), bool) and math.isfinite(t[k]) for k in ("x", "y")):
        return 'the target must be "goal" or {"x": number, "y": number[, "yaw": number]}'
    if "yaw" in t and not (isinstance(t["yaw"], (int, float)) and not isinstance(t["yaw"], bool) and math.isfinite(t["yaw"])):
        return "yaw must be a number"
    ws = obs["workspace"]
    if not (ws["x"][0] <= t["x"] <= ws["x"][1] and ws["y"][0] <= t["y"] <= ws["y"][1]):
        return "target outside the workspace"
    return None


def summary(action: dict) -> str:
    t = action["target"]
    return f"move {action['object']} to its goal" if t == "goal" else f"move {action['object']} to the temporary spot ({t['x']:.3f}, {t['y']:.3f})"


class ProposalStore:
    """All proposals of a run. Ids are random; the stored action never leaves except through `take`."""

    def __init__(self):
        self._p: dict[str, dict] = {}

    def issue(self, episode: str, obs_version: int, obs: dict, artifact_id: str, program_sha256: str, action: dict) -> dict:
        bad = check_action(action, obs)
        if bad:
            raise ValueError(bad)
        t = action["target"]
        frozen = {"object": action["object"], "target": "goal" if t == "goal" else {k: float(t[k]) for k in ("x", "y", "yaw") if k in t}}
        pid = "p-" + secrets.token_hex(3)
        while pid in self._p:
            pid = "p-" + secrets.token_hex(3)
        self._p[pid] = {"proposal_id": pid, "episode": episode, "obs_version": obs_version, "scene": scene_of(obs), "artifact_id": artifact_id,
                        "program_sha256": program_sha256, "action": frozen, "state": "open", "outcome": None}
        return self.public(pid)

    def public(self, pid: str) -> dict:
        p = self._p[pid]
        return {"proposal_id": pid, "summary": summary(p["action"]), "from": p["artifact_id"], "valid_for": "one use, in the current scene only"}

    def open_in(self, episode: str) -> dict | None:
        return next((p for p in self._p.values() if p["episode"] == episode and p["state"] == "open"), None)

    def record(self, pid: str) -> dict | None:
        return self._p.get(pid)

    def _close(self, p: dict, state: str, outcome=None):
        p["state"], p["outcome"] = state, outcome

    def take(self, pid, episode: str, obs_version: int, obs: dict, program_sha256_now: str | None):
        """(stored action, None) when the proposal may be executed now, else (None, {"code", "detail"}).
        A proposal found stale or with a changed program is invalidated here. A returned action is NOT yet consumed:
        the caller must call `consumed` with the outcome of its one execution attempt."""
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
        why = scene_changed(p["scene"], scene_of(obs))
        if why or obs_version != p["obs_version"]:
            self._close(p, "invalidated: stale")
            return None, {"code": "STALE_PROPOSAL", "detail": f"the scene changed since this proposal was made ({why or 'a newer observation exists'}); ask for a new one"}
        if p["action"]["object"] not in obs["objects"]:
            self._close(p, "invalidated: stale")
            return None, {"code": "STALE_PROPOSAL", "detail": "the object is no longer in the scene"}
        return {"object": p["action"]["object"], "target": p["action"]["target"] if p["action"]["target"] == "goal" else dict(p["action"]["target"])}, None

    def consumed(self, pid: str, outcome: str):
        self._close(self._p[pid], "consumed", outcome)

    def decline(self, pid, episode: str, reason: str = ""):
        p = self._p.get(pid) if isinstance(pid, str) else None
        if p is None or p["episode"] != episode:
            return {"code": "UNKNOWN_PROPOSAL", "detail": "no such proposal id in this episode"}
        if p["state"] != "open":
            return {"code": "PROPOSAL_CONSUMED", "detail": f"this proposal is no longer valid ({p['state']})"}
        self._close(p, "declined", str(reason)[:200])
        return None

    def invalidate_open(self, episode: str, why: str):
        for p in self._p.values():
            if p["episode"] == episode and p["state"] == "open":
                self._close(p, "invalidated: " + why)

    def log(self, episode: str) -> list[dict]:
        return [{k: v for k, v in p.items() if k != "scene"} for p in self._p.values() if p["episode"] == episode]
