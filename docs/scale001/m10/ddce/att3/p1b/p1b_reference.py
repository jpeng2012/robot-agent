"""ATT3-P1b immutable references and recorded-action replay (P1B_REPLAY_CONTRACT.md; approved in principle by the user
2026-12-21: "the simplest reliable replay mechanism using existing recorded actions, per-step digests and snapshot
infrastructure").

A REFERENCE is one development refusal, captured once in an export worker and sealed. A fresh process re-creates it by
running the UNCHANGED deployed loop from the same reset while the policy channel answers each `act` request from the
reference's recorded replies (no policy inference). Everything else is recomputed by the deployed code itself and then
compared, component by component, with the reference:

  what is replayed            the two inputs that rendering makes non-reproducible across processes, and nothing else:
                              the policy's replies (D09: the wrist-camera image, hence the policy's output), and the
                              colour images the observers are given (IQ attempt 1: a colour statistic of one cluster
                              differed at an identical physical state; P1B_REPLAY_CONTRACT.md §8.1 and §9)
  what is recomputed          every physical action and step (the controllers), the controller counters and seeds, the
                              observer's looks and estimates, the planner's plans, refusals and loop state, the
                              decision view the agent is given
  what is verified, exactly   EXACT below: nothing is tolerance-based, and physical equality alone never admits a replay

Nothing is restored from serialized observer or planner state: both are rebuilt by the deployed code from the replayed
trajectory and must then equal the reference. Stored observations are the run-time records the deployed loop itself
produced at the decision (the estimate, the looks, the plans); the reference holds no simulator truth (the physics
digests are one-way hashes used for integrity only, and no reference field is agent evidence: agents read the exported
snapshot, as before).

The cross-process digest. The in-process snapshot's graph digest (att2p2_state) differs between processes at
bit-identical physics and randomness. In the ten D09 captures, rows with equal physics at S are equal in every field
except the wall-clock ones (TIMING_KEYS); `canon` therefore drops exactly those keys, by name, and nothing else, and a
component lists its fields explicitly (`observe`). An object identity, a memory address or a process id is never part
of a component.

The intervention boundary. Both recorded channels serve only while the sealed reference trajectory is being
re-created. They are locked from the moment the replay's components are read until every component has been verified;
`admit` then closes them for good (the recorded store is dropped) and everything after it - every observer image,
every policy call, every fresh look - is live. A replay therefore establishes exact reconstruction CONDITIONAL ON THE
RECORDED OBSERVATION INPUTS; it does not show that native rendering is deterministic (it is not), and the native
images are compared with the recorded ones and reported only.

A replay that fails any check is an integrity stop (a SafetyStop: no arm runs on it, and the live policy channel stays
locked); it is an infrastructure outcome, never a scientific negative."""
import contextlib
import gzip
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "att3.p1b.reference.v2"                                         # v2: the recorded observer-colour channel (v1 references are not replayed)
TIMING_KEYS = ("seconds", "planning_s", "inference_s", "inf_s")         # wall-clock values: the ONLY keys left out of a digest
TRUTH_KEYS = ("goals_met",)                                             # with every key containing "truth": never stored (`runtime_only`)
# every component is compared exactly (equal canonical digests); the order is the report's
EXACT = ("task", "initial_scene", "provenance", "actions", "step_digests", "policy_channel", "physics", "rng", "controller",
         "observer", "planner", "decision", "observer_channel")
REPORTED = ("images", "observer_images")                                # compared and reported, never a criterion (rendering is not process-reproducible)
OBSERVER_FIELDS = ("index", "camera", "look", "step", "shape", "dtype", "sha256")   # what binds one recorded observer image
WHAT = {
    "task": "task specification: key, list index, id, seed and the digest of the task record given to the deployed loop",
    "initial_scene": "the episode's reset: validity, the reset's state hash and the physics digest after it",
    "provenance": "simulator and controller configuration, policy checkpoint identity, implementation hashes, library versions",
    "actions": "every action the deployed controllers passed to the simulator, in order",
    "step_digests": "the physics digest after every deployed step, and the step index of S",
    "policy_channel": "every policy request's non-image fields (state, goal, task, shape, seed) and the reply it received",
    "physics": "the physics digest at S",
    "rng": "the digest of the global random-number generators at S (numpy, random, torch when loaded)",
    "controller": "the controllers' seed and counters at S (the policy client itself is restarted at every move)",
    "observer": "the observer's memory at S: radii, obstacles, look index and estimates, and the counts of looks and events",
    "planner": "the deployed loop's state at S: the episode record so far, moved set, refused object and target, replan state",
    "decision": "the decision context the agent is given: the run-time view of the refusal, the view id and the snapshot",
    "observer_channel": "every colour image the observers were given up to S: its sequence index, camera, look, deployed step, shape, type and content digest",
}


class ReplayError(Exception):
    """A reference or a replay that fails its contract."""


def canon(x):
    """The canonical JSON value of a run-time record: dict keys as strings, TIMING_KEYS dropped (by name, at any
    depth), tuples as lists, sets sorted, arrays as lists, non-finite floats by name. Any other type is an error: a
    component never contains an object whose value cannot be written down."""
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items() if k not in TIMING_KEYS}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((canon(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True))
    if x is None or isinstance(x, (bool, str, int)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else {"__float__": repr(x)}
    if isinstance(x, (bytes, bytearray)):
        return {"__bytes__": bytes(x).hex()}
    if hasattr(x, "tolist") and type(x).__module__.split(".")[0] == "numpy":
        return canon(x.tolist())
    raise TypeError(f"not a canonical value: {type(x).__name__}")


def digest(x):
    return hashlib.sha256(json.dumps(canon(x), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


# ------------------------------------------------------------------ the policy channel
def _request(line):
    q = json.loads(line)
    return q, {"exact": digest({k: v for k, v in q.items() if k != "images"}),
               "images": {c: hashlib.sha256(v.encode()).hexdigest() for c, v in sorted((q.get("images") or {}).items())}}


class Channel:
    """The policy client's pipes. `record`: every `act` exchange is passed through and logged (the request's exact
    fields digest, its image hashes, the reply's chunk) until `freeze`. `replay`: every `act` request is checked
    against the reference (its index and its exact fields) and answered from it without reaching the server; the image
    hashes are compared and reported only. The live server is reached again only after `release` (called once the
    whole replay has been verified): a request the reference does not hold raises before then, and so does any
    request between `freeze` (the replay's components are being read) and `release`."""

    def __init__(self, mode, exchanges=None, error=ReplayError):
        assert mode in ("record", "replay")
        self.mode, self.ref, self.error = mode, [dict(e) for e in exchanges or []], error      # copies: the reference is never written to
        self.log, self.frozen, self.released, self.images_differ, self._reply, self._pending = [], False, False, [], None, None
        self.live_after = 0                                             # policy requests that reached the live server after the boundary

    def freeze(self):
        self.frozen = True

    def release(self):
        if self.mode == "replay" and len(self.log) != len(self.ref):
            raise self.error(f"replay: {len(self.log)} policy requests replayed, the reference holds {len(self.ref)}")
        self.released = True
        self.ref = []                                                   # the boundary: no recorded reply exists in this process any more

    def accounting(self):
        return {"mode": self.mode, "exchanges": len(self.log), "released": self.released, "recorded_left": len(self.ref) if self.mode == "replay" else 0,
                "live_after_boundary": self.live_after}

    def served(self):
        return [{"exact": e["exact"], "chunk": e["chunk"]} for e in self.log]

    # the two pipe ends
    def write(self, f, line):
        q, fields = _request(line)
        if q.get("op") != "act" or self.released:
            self.live_after += int(q.get("op") == "act")
            return f.write(line)
        if self.frozen and self.mode == "replay":                       # replay complete, not yet verified: nothing reaches the live server
            raise self.error("replay: a policy request after the replay was completed and before its state was verified (the live channel is locked)")
        if self.mode == "record":
            if not self.frozen:                                         # after S the arms' own requests pass through unlogged
                self._pending = fields
            return f.write(line)
        i = len(self.log)
        if i >= len(self.ref):
            raise self.error(f"replay: policy request {i} is not in the reference ({len(self.ref)} requests) and the replay is not verified")
        want = self.ref[i]
        if fields["exact"] != want["exact"]:
            raise self.error(f"replay: policy request {i} differs from the reference in its non-image fields (state, goal, task, shape or seed)")
        diff = sorted(c for c in set(fields["images"]) | set(want.get("images") or {}) if fields["images"].get(c) != (want.get("images") or {}).get(c))
        if diff:
            self.images_differ.append({"request": i, "cameras": diff})
        self.log.append({**fields, "chunk": want["chunk"]})
        self._reply = json.dumps({"ok": True, "chunk": want["chunk"], "inference_s": 0.0}) + "\n"
        return len(line)

    def flush(self, f):
        if self._reply is None:
            f.flush()

    def readline(self, f, *a):
        if self._reply is not None:
            line, self._reply = self._reply, None
            return line
        line = f.readline(*a)
        if self._pending is not None:
            fields, self._pending = self._pending, None
            rep = json.loads(line)
            if rep.get("ok") and "chunk" in rep:
                self.log.append({**fields, "chunk": rep["chunk"]})
        return line

    def stdin(self, f):
        return _End(self, f)

    def stdout(self, f):
        return _End(self, f)


class _End:
    def __init__(self, ch, f):
        self._ch, self._f = ch, f

    def write(self, line):
        return self._ch.write(self._f, line)

    def flush(self):
        return self._ch.flush(self._f)

    def readline(self, *a):
        return self._ch.readline(self._f, *a)

    def __getattr__(self, name):
        return getattr(self._f, name)


# ------------------------------------------------------------------ the observer-colour channel
def _sha(b):
    return hashlib.sha256(bytes(b)).hexdigest()


def _size(shape, dtype):
    import numpy as np
    return int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize


def store_problems(records, store):
    """Why recorded observer images are not the complete, ordered, intact sequence their records describe (empty: they
    are). `records`: the sealed component; `store`: {index: bytes}."""
    if not isinstance(records, list):
        return ["the observer channel is not a list of records"]
    out = []
    for i, r in enumerate(records):
        if not isinstance(r, dict) or set(r) != set(OBSERVER_FIELDS):
            out.append(f"record {i}: not an observer record")
            continue
        if r["index"] != i:
            out.append(f"record {i}: carries index {r['index']} (missing, duplicated or reordered)")
        b = store.get(i)
        if b is None:
            out.append(f"record {i}: no image stored")
        elif len(b) != _size(r["shape"], r["dtype"]):
            out.append(f"record {i}: the stored image has not the recorded dimensions or type")
        elif _sha(b) != r["sha256"]:
            out.append(f"record {i}: the stored image is not the recorded one (content digest)")
    extra = sorted(k for k in store if not (isinstance(k, int) and 0 <= k < len(records)))
    return out + ([f"stored images without a record: {extra[:5]}"] if extra else [])


class ObserverChannel:
    """The colour images given to the observers (one per camera at each new look), handled as the policy replies are.
    `record`: every native image is passed through and logged with its binding (OBSERVER_FIELDS) until `freeze`.
    `replay`: every image request is checked against the reference - its sequence index, camera, look, deployed step,
    dimensions and type - and answered with the recorded image, whose bytes are checked against the recorded digest;
    the native image is hashed and reported only. A request the reference does not hold, a request out of order, and
    any request between `freeze` and `release` raise. `release` (once the whole replay is verified, and only when
    every recorded image was consumed) drops the recorded store: after it every image is the native one."""

    def __init__(self, mode, records=None, store=None, seal=None, error=ReplayError):
        assert mode in ("record", "replay")
        self.mode, self.error, self.seal = mode, error, seal
        self.ref, self.store = [dict(r) for r in records or []], dict(store or {})          # copies: the reference is never written to
        self.log, self.native, self.frozen, self.released = [], [], False, False
        self.live_after, self.unlogged_after_freeze = 0, 0
        if mode == "replay":
            bad = store_problems(self.ref, self.store)
            if bad:
                raise error(f"replay: the recorded observer images are not valid: {'; '.join(bad[:3])}"[:400])

    def freeze(self):
        self.frozen = True

    def check(self):
        if self.mode == "replay" and len(self.log) != len(self.ref):
            raise self.error(f"replay: {len(self.log)} observer images replayed, the reference holds {len(self.ref)}")

    def release(self):
        self.check()
        self.released = True
        self.ref, self.store = [], {}                                   # the boundary: no recorded image exists in this process any more

    def served(self):
        return [{k: e[k] for k in OBSERVER_FIELDS} for e in self.log]

    def differing(self):
        return [i for i, (e, n) in enumerate(zip(self.log, self.native)) if e["sha256"] != n]

    def accounting(self):
        return {"mode": self.mode, "images": len(self.log), "released": self.released, "recorded_left": len(self.store) if self.mode == "replay" else 0,
                "native_differing": self.differing(), "live_after_boundary": self.live_after, "seal": self.seal}

    def exchange(self, camera, look, step, shape, dtype, data):
        """One native image (`data`: its bytes) on its way to the observers; returns the bytes they are given."""
        data = bytes(data)
        if self.released:
            self.live_after += 1
            return data
        if self.frozen:
            if self.mode == "replay":                                   # replay complete, not yet verified: nothing live reaches an observer
                raise self.error("replay: an observer image after the replay was completed and before its state was verified (the live channel is locked)")
            self.unlogged_after_freeze += 1                             # after S a recording worker's own looks pass through unlogged
            return data
        i = len(self.log)
        mine = {"index": i, "camera": str(camera), "look": look, "step": step, "shape": [int(x) for x in shape], "dtype": str(dtype)}
        if len(data) != _size(mine["shape"], mine["dtype"]):
            raise self.error(f"observer image {i}: its bytes are not its dimensions and type")
        self.native.append(_sha(data))
        if self.mode == "record":
            self.log.append({**mine, "sha256": self.native[-1]})
            self.store[i] = data
            return data
        if i >= len(self.ref):
            raise self.error(f"replay: observer image {i} is not in the reference ({len(self.ref)} images) and the replay is not verified")
        want = self.ref[i]
        diff = [k for k in ("index", "camera", "look", "step", "shape", "dtype") if want.get(k) != mine[k]]
        if diff:
            raise self.error(f"replay: observer image {i} differs from the reference in its {', '.join(diff)}")
        blob = self.store.get(i)
        if blob is None or _sha(blob) != want["sha256"]:
            raise self.error(f"replay: the recorded observer image {i} is missing or is not the recorded one")
        self.log.append(dict(want))
        return blob


def store_path(reference_file):
    p = Path(reference_file)
    return p.with_name(p.name.replace(".reference.json.gz", ".observer.npz"))


def write_store(path, channel):
    """The recorded observer images of a recording channel, written next to its reference (compressed, one array per
    record). Returns what the reference seals: the file's name and digest, the number of records and their bytes."""
    import numpy as np
    recs = channel.served()
    bad = store_problems(recs, channel.store)
    if bad or channel.mode != "record":
        raise ReplayError(f"the recorded observer images cannot be stored: {'; '.join(bad[:3]) or 'not a recording channel'}")
    np.savez_compressed(path, **{f"r{r['index']:06d}": np.frombuffer(channel.store[r["index"]], dtype=r["dtype"]).reshape(r["shape"]) for r in recs})
    return {"file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "records": len(recs),
            "image_bytes": sum(len(b) for b in channel.store.values()), "file_bytes": Path(path).stat().st_size}


def load_store(path, ref, error=ReplayError):
    """{index: bytes} of a reference's recorded observer images: the very file the reference seals, every record
    present once with the recorded dimensions, type and content."""
    import numpy as np
    recs, bound = ref["components"]["observer_channel"], ref.get("observer_store")
    p = Path(path)
    if not recs and bound is None and not p.exists():                   # a reference without observer images holds no store (its replay serves none)
        return {}
    if not bound or not p.exists() or bound.get("file") != p.name or hashlib.sha256(p.read_bytes()).hexdigest() != bound.get("sha256"):
        raise error(f"the recorded observer images of {p.name} are missing or are not the file the reference seals")
    try:
        with np.load(p, allow_pickle=False) as z:
            names = sorted(z.files)
            store = {}
            for n in names:
                i = int(n[1:])
                if n != f"r{i:06d}" or i >= len(recs) or str(z[n].dtype) != recs[i]["dtype"] or list(z[n].shape) != recs[i]["shape"]:
                    raise error(f"the recorded observer image {n} of {p.name} has no record or not its dimensions and type")
                store[i] = z[n].tobytes()
    except (OSError, ValueError, KeyError) as x:
        raise error(f"the recorded observer images of {p.name} cannot be read: {type(x).__name__}") from None
    bad = store_problems(recs, store)
    if bad:
        raise error(f"the recorded observer images of {p.name} are not valid: {'; '.join(bad[:3])}"[:400])
    return store


# ------------------------------------------------------------------ the components at S
def runtime_only(x):
    """`x` without any key naming simulator truth (the deployed loop stores, for its own record only, checks made on
    the truth after a decision: `harness_move_check_on_truth`, `harness_plan_on_truth`, `goals_met`). A reference
    holds what was available at the decision; the physics digests bind the true state without disclosing it."""
    if isinstance(x, dict):
        return {k: runtime_only(v) for k, v in x.items() if "truth" not in str(k) and str(k) not in TRUTH_KEYS}
    if isinstance(x, (list, tuple)):
        return [runtime_only(v) for v in x]
    return x


def observe(state, B, env, cap, task, target, runtime, view_id, snapshot, provenance, episode=lambda rec: rec, jsonable=lambda x: x):
    """The components of THIS process's refusal at S (after S has been restored): the values, listed field by field.
    Run-time records and integrity digests only; pure reads. `state` is the session's (`session`); `episode` is the
    deployed record's own projection (a4's `_episode`) and `jsonable` its serializer, applied to the loop's records."""
    rec, ch, och, ctl_a = B.recorder, state["channel"], state["observer_channel"], state["ctl"][0]
    L, live = env.L, cap.get("live") or {}
    rp = L.get("replan")
    ch.freeze()
    och.freeze()
    return {
        "task": {"key": target["key"], "list_index": target["list_index"], "id": task.get("id"), "seed": task.get("seed"),
                 "specification_sha256": digest(task)},             # the scene definition is bound, not copied (it places the objects)
        "initial_scene": state.get("initial_scene"),
        "provenance": provenance,
        "actions": [a for a in rec.actions],
        "step_digests": {"digests": list(rec.digests), "step_index_at_S": cap.get("step_index"), "counts": dict(rec.counts)},
        "policy_channel": ch.served(),
        "physics": env.S.parts.get("physics"),
        "rng": env.S.parts.get("rng"),
        "controller": {"seed": getattr(ctl_a, "seed", None), "cnt": {k: ctl_a.cnt.get(k) for k in ("n", "seed", "inf_n")}},
        "observer": {"rad": live.get("rad"), "obstacles": live.get("obstacles"), "look_index": live.get("look_index"), "st": live.get("st"),
                     "obs_len": cap.get("obs_len"), "events_len": cap.get("events_len")},
        "planner": runtime_only({"kind": cap.get("kind"), "site": L["site"], "episode": episode(L["rec"]), "moved": L["moved"], "i": L["i"],
                                 "tgt": L["tgt"], "st_c": L["st_c"], "cond": L["cond"], "oracle": L["oracle"], "active": L["active"],
                                 "replan": None if rp is None else {"p": jsonable(rp["p"]), "left": rp["left"], "st": rp["st"]}}),
        "decision": {"runtime": runtime_only(runtime), "view_id": view_id, "snapshot_sha256": digest(snapshot)},
        "observer_channel": och.served(),
        "images": [e["images"] for e in ch.log],
        "observer_images": list(och.native),
    }


def truth_paths(x, path=""):
    """Paths of keys naming simulator truth (`runtime_only` leaves none)."""
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{path}.{k}" if path else str(k)
            out += [p] if ("truth" in str(k) or str(k) in TRUTH_KEYS) else truth_paths(v, p)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            out += truth_paths(v, f"{path}[{i}]")
    return out


def missing(components):
    """Components a reference or a replay cannot do without (an absent randomness or physics digest never passes)."""
    out = [c for c in EXACT if components.get(c) is None]
    out += [c for c in ("physics", "rng") if c not in out and not (isinstance(components.get(c), str) and components[c])]
    sc = components.get("initial_scene") or {}
    out += ["initial_scene"] if "initial_scene" not in out and not (sc.get("valid") is True and sc.get("state_hash") and sc.get("physics_digest")) else []
    out += ["observer_channel"] if "observer_channel" not in out and not isinstance(components.get("observer_channel"), list) else []
    return out


def build(components, opportunity=None, observer_store=None):
    """The sealed reference from one process's components. `opportunity`: the library arms' decisions recomputed at
    this S (bound by the seal; a deterministic function of S, not re-verified in a replay). `observer_store`: what
    `write_store` returned for the recorded observer images (the seal binds that file's digest)."""
    bad = missing(components)
    if bad:
        raise ReplayError(f"a reference needs every component: missing {bad}")
    leak = truth_paths({c: components[c] for c in ("task", "controller", "observer", "planner", "decision", "observer_channel")})
    if leak:
        raise ReplayError(f"a reference holds no simulator truth: {leak[:5]}")
    recs = components["observer_channel"]
    if any(not isinstance(r, dict) or set(r) != set(OBSERVER_FIELDS) for r in recs) or [r["index"] for r in recs] != list(range(len(recs))):
        raise ReplayError("the observer channel is not an ordered sequence of observer records")
    if (observer_store or {}).get("records", 0) != len(recs):
        raise ReplayError("the stored observer images are not the recorded sequence")
    ref = {"schema": SCHEMA, "exact": list(EXACT), "timing_keys": list(TIMING_KEYS),
           "digests": {c: digest(components[c]) for c in EXACT}, "components": canon({c: components[c] for c in EXACT}),
           "reported": {"images": components.get("images"), "observer_images": components.get("observer_images")},
           "observer_store": canon(observer_store), "opportunity": canon(runtime_only(opportunity))}
    ref["seal"] = digest({k: v for k, v in ref.items() if k != "seal"})
    return ref


def problems(ref):
    """Why a loaded reference is not the immutable record it claims to be (empty: intact)."""
    if not isinstance(ref, dict) or ref.get("schema") != SCHEMA:
        return ["not a reference of this schema"]
    out = []
    if ref.get("seal") != digest({k: v for k, v in ref.items() if k != "seal"}):
        out.append("the seal does not match the reference's content (modified after capture)")
    if ref.get("exact") != list(EXACT) or ref.get("timing_keys") != list(TIMING_KEYS):
        out.append("the reference was sealed under another contract (components or timing keys)")
    comp, dg = ref.get("components") or {}, ref.get("digests") or {}
    out += [f"{c}: the recorded digest is not its content's" for c in EXACT if c in comp and dg.get(c) != digest(comp[c])]
    out += [f"{c}: missing" for c in missing(comp)]
    recs = comp.get("observer_channel")
    if isinstance(recs, list) and (ref.get("observer_store") or {}).get("records", 0) != len(recs):
        out.append("observer_channel: the sealed store is not the recorded sequence")
    return out


def write(path, ref):
    with gzip.open(path, "wt") as f:
        json.dump(ref, f)
    return {"file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "seal": ref["seal"],
            "digests": ref["digests"], "steps": len(ref["components"]["actions"]), "policy_requests": len(ref["components"]["policy_channel"]),
            "observer_images": len(ref["components"]["observer_channel"]), "observer_store": ref.get("observer_store"),
            "file_bytes": Path(path).stat().st_size}


def load(path, expect=None, error=ReplayError):
    """The reference at `path`, intact (`problems`) and, when `expect` is the export row's record of it, the very file
    and seal that row recorded."""
    p = Path(path)
    if not p.exists():
        raise error(f"no reference at {p.name}: nothing to replay")
    try:
        with gzip.open(p, "rt") as f:
            ref = json.load(f)
    except Exception as x:  # noqa: BLE001
        raise error(f"the reference {p.name} cannot be read: {type(x).__name__}") from None
    bad = problems(ref)
    if expect is not None and (expect.get("seal") != ref.get("seal") or expect.get("sha256") != hashlib.sha256(p.read_bytes()).hexdigest()):
        bad.append("the reference is not the one its export row recorded")
    if bad:
        raise error(f"the reference {p.name} is not valid: {'; '.join(bad)}"[:500])
    return ref


def _first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) if len(a) != len(b) else None)


def _first_path(a, b, path=""):
    """The path of the first value at which two canonical values differ (the path only: no value is reported)."""
    if type(a) is not type(b):
        return path or "."
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}"
            q = _first_path(a[k], b[k], f"{path}.{k}")
            if q is not None:
                return q
        return None
    if isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            q = _first_path(x, y, f"{path}[{i}]")
            if q is not None:
                return q
        return f"{path}#length" if len(a) != len(b) else None
    return None if a == b else (path or ".")


def compare(ref, components):
    """Every EXACT component of a replay against the reference: {"verified", "differs": [...], "detail", "images"}.
    Equal physics never stands in for another component: each is compared on its own digest."""
    lack = missing(components)
    live = {c: (digest(components[c]) if components.get(c) is not None else None) for c in EXACT}
    differs = [c for c in EXACT if c in lack or live[c] != ref["digests"].get(c)]
    detail, rc = {}, ref["components"]
    if "actions" in differs and components.get("actions") is not None:
        detail["first_differing_action"] = _first_diff(rc["actions"], canon(components["actions"]))
    if "step_digests" in differs and components.get("step_digests") is not None:
        detail["first_differing_step_digest"] = _first_diff(rc["step_digests"]["digests"], canon(components["step_digests"]["digests"]))
    if "policy_channel" in differs and components.get("policy_channel") is not None:
        detail["first_differing_policy_exchange"] = _first_diff(rc["policy_channel"], canon(components["policy_channel"]))
    if "observer_channel" in differs and isinstance(components.get("observer_channel"), list):
        detail["first_differing_observer_image"] = _first_diff(rc["observer_channel"], canon(components["observer_channel"]))
    for c in differs:                                                   # where a record differs (the path only), so a stop is diagnosable from its row
        if c not in lack and isinstance(rc.get(c), dict):
            detail[f"{c}_first_differing_path"] = _first_path(rc[c], canon(components[c]))
    ri, li = (ref.get("reported") or {}).get("images") or [], components.get("images") or []
    img = [i for i, (x, y) in enumerate(zip(ri, li)) if x != y]
    ro, lo = [r["sha256"] for r in rc.get("observer_channel") or [] if isinstance(r, dict)], components.get("observer_images") or []
    return {"verified": not differs, "differs": differs, "missing": lack, "detail": detail, "digests": live,
            "images": {"requests": len(li), "differing_requests": img, "note": "reported only: rendering is not reproducible across processes (D09)"},
            "observer_images": {"images": len(lo), "native_differing": [i for i, (x, y) in enumerate(zip(ro, lo)) if x != y],
                                "note": "reported only: the native colour render against the recorded image the observers were given"}}


def admit(state, components, error=ReplayError):
    """The replay's gate, before any arm: the reference is intact, every EXACT component equals it, and every recorded
    policy reply and every recorded observer image was consumed; only then are both recorded channels closed and the
    live policy and the live cameras released. Raises `error` otherwise (both channels stay locked). Returns the
    replay record written into the row."""
    ref, ch, och = state["ref"], state["channel"], state["observer_channel"]
    bad = problems(ref)
    if bad:
        raise error(f"replay not admitted: the reference is not valid: {'; '.join(bad)}"[:500])
    if och.mode != "replay" or och.seal != ref["seal"]:
        raise error("replay not admitted: the observer channel is not this reference's")
    r = compare(ref, components)
    if not r["verified"]:
        raise error(f"replay not admitted: {', '.join(r['differs'])} differ from the reference ({json.dumps(r['detail'])})"[:500])
    och.check()                                                         # every recorded image consumed (nothing is released on a partial replay)
    ch.release()
    och.release()
    return {"verified": True, "seal": ref["seal"], "components": list(EXACT), "digests": r["digests"], "images": r["images"],
            "observer_images": r["observer_images"], "policy_requests_replayed": len(ch.log), "policy_inferences_avoided": len(ch.log),
            "observer_images_replayed": len(och.log), "channel_released": ch.released, "observer_released": och.released,
            "boundary": boundary(state)}


def boundary(state):
    """The two recorded channels' accounting: what was served from the reference, what is left of it in this process
    (nothing, once admitted) and how many live requests and images passed after the boundary."""
    return {"policy": state["channel"].accounting(), "observer": state["observer_channel"].accounting()}


def boundary_problems(b):
    """Why an accounting taken after the arms does not show a clean intervention boundary (empty: it does)."""
    out = []
    for name in ("policy", "observer"):
        a = (b or {}).get(name) or {}
        if a.get("mode") != "replay" or a.get("released") is not True:
            out.append(f"{name}: the recorded channel was not closed")
        if a.get("recorded_left") != 0:
            out.append(f"{name}: recorded data was still available after the boundary")
    return out


# ------------------------------------------------------------------ the worker's hooks
@contextlib.contextmanager
def session(state):
    """Record or replay in this worker process (`state`: {"mode": "record"} or {"mode": "replay", "ref": reference}).
    Hooks, restored after: the backend factory (to reach the reset and the controllers), the episode's reset (the
    initial scene; a replay from another initial scene stops at once) and the controllers' policy client (the channel).
    The deployed loop, the controllers, the observers and the planner run unchanged."""
    import att2p2_probe as P
    import p1a_pilot as PP
    import numpy as np
    import v2_f055_worker as W55
    A = PP.A
    mk0, held = A.make_backend, []
    stop = state["error"] = type("ReplayStop", (P.SafetyStop,), {})
    replay = state["mode"] == "replay"
    och = state["observer_channel"] = ObserverChannel(state["mode"], state["ref"]["components"]["observer_channel"] if replay else None,
                                                      state.pop("observer_store", None) if replay else None, state["ref"]["seal"] if replay else None, error=stop)
    raw0 = W55.Sim55.raw

    def raw(sim):
        """The sensor before perturbation; a NEW render's colour images pass through the observer channel."""
        fresh = sim._raw is None
        out = raw0(sim)
        if fresh:
            B = state.get("backend")
            rec = getattr(B, "recorder", None) if B is not None else None
            step = len(rec.actions) if rec is not None else None
            for c, cam in zip(out, W55.H.CAMERAS):
                u8 = np.rint(np.asarray(c["rgb"]) * 255.0).astype(np.uint8)
                if not np.array_equal(u8.astype(float) / 255.0, c["rgb"]):
                    raise stop("an observer colour image is not an 8-bit render: it cannot be recorded exactly")
                got = och.exchange(cam, int(sim.look_id), step, u8.shape, "uint8", u8.tobytes())
                c["rgb"] = np.frombuffer(got, dtype=np.uint8).reshape(u8.shape).astype(float) / 255.0
        return out
    W55.Sim55.raw = raw

    def make_backend():
        B = state["backend"] = mk0()
        F52, H = B.W59.F52, B.H
        reset0, c0 = F52.reset, H._controllers
        held.append((F52, reset0, H, c0))

        def reset(sim, t, *a, **kw):
            r0 = reset0(sim, t, *a, **kw)
            state["n_resets"] = state.get("n_resets", 0) + 1
            if "initial_scene" not in state:                            # the episode's reset (a later one is only counted)
                state["initial_scene"] = {"valid": bool(r0.get("valid")), "state_hash": r0.get("state_hash"), "physics_digest": B.physics_digest(sim)}
                if replay and digest(state["initial_scene"]) != state["ref"]["digests"]["initial_scene"]:
                    raise stop("replay: the initial scene is not the reference's")
            return r0

        def controllers(*a, **kw):
            out = c0(*a, **kw)
            pol = out[3]
            if pol is None or getattr(pol, "proc", None) is None:
                raise stop("no policy channel to record or replay")
            ch = state["channel"] = Channel(state["mode"], state["ref"]["components"]["policy_channel"] if replay else None, error=stop)
            if replay:                                                  # the recorded image hashes, for the report
                for e, im in zip(ch.ref, (state["ref"].get("reported") or {}).get("images") or []):
                    e["images"] = im
            pol.proc.stdin, pol.proc.stdout = ch.stdin(pol.proc.stdin), ch.stdout(pol.proc.stdout)
            state["ctl"] = out
            return out
        F52.reset, H._controllers = reset, controllers
        return B
    A.make_backend = make_backend
    try:
        yield state
    finally:
        A.make_backend = mk0
        W55.Sim55.raw = raw0
        state.pop("backend", None)
        for F52, reset0, H, c0 in held:
            F52.reset, H._controllers = reset0, c0
