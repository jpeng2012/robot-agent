"""ATT2-P2 I1 (part): the decision snapshot S and its in-place restoration (P2_PROTOCOL.md §5.1, §5.4).

The V2 loop keeps references to the observer, its camera, the planning model (and bound methods of the model's
obstacle helper). Replacing any of them by a copy would break those references, so the snapshot never replaces an
object. It walks every mutable node reachable from the roots (objects with a __dict__, lists, dicts, sets, deques,
numpy arrays, numpy generators) and saves each node's contents shallowly; restoring writes the saved contents back
into the same node objects. Children are restored as nodes of their own, so the whole reachable state returns, with
every identity unchanged.

Not walked (opaque, kept by reference): modules, functions, methods, classes, and objects of simulator, renderer and
deep-learning libraries (robosuite, mujoco, torch, ...), unless given as a root. A root of such a type has its own
__dict__ captured (one level: e.g. the robosuite env's step counter, the arm controllers' goals); a function root
(the V2 controller closures) has its attributes captured (`seed`, the policy-start counter `cnt`). State held only in
a closure cell (the policy client) is not reachable and is not restored: the client is restarted at every move. Physics (MuJoCo
integration state and derived kinematics) and the global random generators are saved separately by the backend.
Model-definition XML elements (MJCF, no __dict__) are not restored; a hash of each element's serialization is
checked at restore, and any change is a restore problem (Stage 0 attempt 2 correction).

`digest()` hashes the contents reachable from the roots, the physics state and the generators, so a restore can be
checked: digest after restore == digest at capture (G0-NI). Pure Python plus numpy."""
import collections
import copy
import datetime
import decimal
import fractions
import hashlib
import io
import pathlib
import random
import re
import sys
import threading
import types
import weakref
import xml.etree.ElementTree as _ET

import numpy as np

OPAQUE_PACKAGES = ("robosuite", "mujoco", "robocasa", "torch", "OpenGL", "glfw", "PIL", "zmq", "lerobot", "transformers", "safetensors")
_ATOMS = (type(None), bool, int, float, complex, str, bytes, np.generic)
_SKIP_TYPES = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType, type, property,
               staticmethod, classmethod, types.CodeType, types.FrameType, types.GeneratorType)


# Types without a __dict__ that hold no restorable decision state (immutable values, synchronization primitives, I/O
# handles, weak references). Any other non-opaque type without a __dict__ or __slots__ is recorded as unrestorable and
# fails the restore check (R147-F6).
_IMMUTABLE = (pathlib.PurePath, re.Pattern, range, slice, type(Ellipsis), datetime.date, datetime.time, datetime.timedelta,
              datetime.tzinfo, decimal.Decimal, fractions.Fraction, np.dtype, io.IOBase, weakref.ref, type(threading.Lock()),
              type(threading.RLock()), memoryview)


def _slot_names(tp):
    out = []
    for k in tp.__mro__:
        sl = k.__dict__.get("__slots__", ())
        for n in ((sl,) if isinstance(sl, str) else sl):
            if n not in ("__dict__", "__weakref__") and n not in out:
                out.append(n)
    return out


def _slots(v):
    return {n: getattr(v, n) for n in _slot_names(type(v)) if hasattr(v, n)}


def _opaque(v):
    if isinstance(v, _SKIP_TYPES):
        return True
    mod = (getattr(type(v), "__module__", "") or "").split(".")[0]
    return mod in OPAQUE_PACKAGES


class Graph:
    """Shallow per-node snapshot of everything reachable from `roots` (a name -> object dict)."""

    def __init__(self, roots, opaque_ids=()):
        self.roots, self.nodes, self.opaque = dict(roots), {}, set(opaque_ids)
        self.shared = collections.Counter()                             # opaque types met (kept by reference; reported)
        self.unrestorable = collections.Counter()                       # non-opaque state the graph cannot restore: fails the restore check
        self.static = collections.Counter()                             # model-definition XML: verified unchanged at restore, not restored
        for name in sorted(self.roots):
            self._root(self.roots[name])

    def _root(self, o):
        if isinstance(o, types.FunctionType):                         # a controller closure: its attributes (seed, counters) are state
            if id(o) not in self.nodes:
                self.nodes[id(o)] = (o, "obj", (dict(o.__dict__), None))
                for v in list(o.__dict__.values()):
                    self._walk(v)
            return
        if hasattr(o, "__dict__") and _opaque(o) and not isinstance(o, _SKIP_TYPES):
            if id(o) not in self.nodes:
                self.nodes[id(o)] = (o, "obj", (dict(o.__dict__), None))
                for v in list(o.__dict__.values()):
                    if not _opaque(v):
                        self._walk(v)
            return
        self._walk(o)

    def _walk(self, v):
        stack = [v]
        while stack:
            v = stack.pop()
            if isinstance(v, _ATOMS) or id(v) in self.nodes or id(v) in self.opaque:
                continue
            if isinstance(v, np.ndarray):
                self.nodes[id(v)] = (v, "array", v.copy())
                if v.dtype == object:
                    stack.extend(v.ravel().tolist())
                continue
            if isinstance(v, np.random.Generator):
                self.nodes[id(v)] = (v, "gen", copy.deepcopy(v.bit_generator.state))
                continue
            if isinstance(v, np.random.RandomState):
                self.nodes[id(v)] = (v, "rs", v.get_state())
                continue
            if isinstance(v, random.Random):                            # its Mersenne state is not in __dict__
                self.nodes[id(v)] = (v, "pyrandom", (v.getstate(), dict(v.__dict__)))
                stack.extend(v.__dict__.values())
                continue
            if isinstance(v, bytearray):
                self.nodes[id(v)] = (v, "bytearray", bytes(v))
                continue
            if isinstance(v, (tuple, frozenset)):
                stack.extend(v)
                continue
            if isinstance(v, list):
                self.nodes[id(v)] = (v, "list", list(v))
                stack.extend(v)
                continue
            if isinstance(v, collections.deque):
                self.nodes[id(v)] = (v, "deque", list(v))
                stack.extend(v)
                continue
            if isinstance(v, dict):
                self.nodes[id(v)] = (v, "dict", dict(v))
                stack.extend(v.keys())
                stack.extend(v.values())
                continue
            if isinstance(v, set):
                self.nodes[id(v)] = (v, "set", set(v))
                stack.extend(v)
                continue
            if isinstance(v, _ET.Element):                              # MJCF model definition (no __dict__): checked, not restored
                self.nodes[id(v)] = (v, "xml", _xml_hash(v))
                self.static[type(v).__module__ + "." + type(v).__name__] += 1
                continue
            if _opaque(v):
                self.shared[type(v).__module__ + "." + type(v).__name__] += 1
                continue
            d = getattr(v, "__dict__", None)
            sl = _slots(v) if _slot_names(type(v)) else None
            if isinstance(d, dict) or sl is not None:
                self.nodes[id(v)] = (v, "obj", (dict(d) if isinstance(d, dict) else None, sl))
                stack.extend((d or {}).values())
                stack.extend((sl or {}).values())
            elif isinstance(v, _IMMUTABLE):
                self.shared[type(v).__module__ + "." + type(v).__name__] += 1
            else:
                self.unrestorable[type(v).__module__ + "." + type(v).__name__] += 1

    def restore(self):
        """Write every saved node back in place. Arrays whose shape or dtype changed are reported (their owners'
        saved references restore the original array objects)."""
        bad = []
        for o, kind, saved in self.nodes.values():
            try:                                                        # any failure is a restore problem (safety stop), not a crash
                if kind == "obj":
                    d, sl = saved
                    if d is not None:
                        o.__dict__.clear()
                        o.__dict__.update(d)
                    if sl is not None:
                        for n in _slot_names(type(o)):
                            if n in sl:
                                object.__setattr__(o, n, sl[n])          # also frozen (slotted) dataclasses
                            elif hasattr(o, n):
                                object.__delattr__(o, n)
                elif kind == "pyrandom":
                    o.setstate(saved[0])
                    o.__dict__.clear()
                    o.__dict__.update(saved[1])
                elif kind == "bytearray":
                    o[:] = saved
                elif kind == "list":
                    o[:] = saved
                elif kind == "dict":
                    o.clear()
                    o.update(saved)
                elif kind == "set":
                    o.clear()
                    o.update(saved)
                elif kind == "deque":
                    o.clear()
                    o.extend(saved)
                elif kind == "array":
                    if o.shape == saved.shape and o.dtype == saved.dtype:
                        if o.flags.writeable:
                            np.copyto(o, saved)
                    else:
                        bad.append(f"array reshaped: {o.shape} vs {saved.shape}")
                elif kind == "gen":
                    o.bit_generator.state = copy.deepcopy(saved)
                elif kind == "rs":
                    o.set_state(saved)
                elif kind == "xml":
                    if _xml_hash(o) != saved:
                        bad.append(f"model-definition XML element <{o.tag}> changed since the snapshot")
            except Exception as x:
                bad.append(f"restore of {type(o).__module__}.{type(o).__name__} raised {x!r}"[:300])
        return bad


def _xml_hash(e):
    return hashlib.sha256(_ET.tostring(e)).hexdigest()


def _h(h, x):
    h.update(x if isinstance(x, bytes) else str(x).encode())
    h.update(b"\x00")


def digest_of(roots, opaque_ids=()):
    """Content hash of everything reachable from the roots (same traversal rules as Graph). Deterministic order:
    roots by name, dict items by repr of key; a node met again hashes as a back-reference by visit order."""
    h, seen = hashlib.sha256(), {}
    opaque = set(opaque_ids)

    def go(v, root=False):
        if isinstance(v, _ATOMS):
            _h(h, f"{type(v).__name__}:{v!r}")
            return
        if id(v) in seen:
            _h(h, f"ref:{seen[id(v)]}")
            return
        if id(v) in opaque:
            _h(h, f"opaque-id:{type(v).__name__}")
            return
        seen[id(v)] = len(seen)
        if isinstance(v, _ET.Element):
            _h(h, f"xml:{_xml_hash(v)}")
            return
        if isinstance(v, np.ndarray):
            _h(h, f"nd:{v.dtype}:{v.shape}")
            if v.dtype == object:
                for x in v.ravel().tolist():
                    go(x)
            else:
                _h(h, np.ascontiguousarray(v).tobytes())
            return
        if isinstance(v, np.random.Generator):
            _h(h, repr(v.bit_generator.state))
            return
        if isinstance(v, np.random.RandomState):
            st = v.get_state()
            _h(h, repr(st[0]))
            _h(h, st[1].tobytes())
            _h(h, repr(st[2:]))
            return
        if isinstance(v, random.Random):
            _h(h, repr(v.getstate()))
        if isinstance(v, bytearray):
            _h(h, b"bytearray:" + bytes(v))
            return
        if isinstance(v, (list, tuple, collections.deque)):
            _h(h, f"{type(v).__name__}:{len(v)}")
            for x in v:
                go(x)
            return
        if isinstance(v, (set, frozenset)):
            _h(h, f"{type(v).__name__}:{len(v)}")
            for x in sorted(v, key=repr):
                go(x)
            return
        if isinstance(v, dict):
            _h(h, f"dict:{len(v)}")
            for k in sorted(v, key=repr):
                _h(h, repr(k))
                go(v[k])
            return
        if _opaque(v) and not (root and hasattr(v, "__dict__") and (isinstance(v, types.FunctionType) or not isinstance(v, _SKIP_TYPES))):
            _h(h, f"opaque:{type(v).__module__}.{type(v).__name__}")
            return
        d = getattr(v, "__dict__", None)
        _h(h, f"obj:{type(v).__module__}.{type(v).__name__}")
        if isinstance(d, dict):
            for k in sorted(d, key=repr):
                _h(h, repr(k))
                x = d[k]
                if root and _opaque(x):
                    _h(h, f"opaque:{type(x).__name__}")
                else:
                    go(x)
        for n in _slot_names(type(v)):
            _h(h, f"slot:{n}")
            if hasattr(v, n):
                go(getattr(v, n))
            else:
                _h(h, "unset")
    for name in sorted(roots):
        _h(h, f"root:{name}")
        go(roots[name], root=True)
    return h.hexdigest()


def rng_capture():
    out = {"numpy": np.random.get_state(), "random": random.getstate()}
    t = sys.modules.get("torch")
    if t is not None:
        out["torch"] = t.get_rng_state().clone()
        if t.cuda.is_available() and t.cuda.is_initialized():
            out["torch_cuda"] = [s.clone() for s in t.cuda.get_rng_state_all()]
    return out


def rng_restore(s):
    np.random.set_state(s["numpy"])
    random.setstate(s["random"])
    t = sys.modules.get("torch")
    if t is not None and "torch" in s:
        t.set_rng_state(s["torch"])
        if "torch_cuda" in s:
            t.cuda.set_rng_state_all(s["torch_cuda"])


def rng_digest(s):
    h = hashlib.sha256()
    st = s["numpy"]
    _h(h, repr(st[0]))
    _h(h, st[1].tobytes())
    _h(h, repr(st[2:]))
    _h(h, repr(s["random"]))
    if "torch" in s:
        _h(h, bytes(s["torch"].numpy().tobytes()))
    for c in s.get("torch_cuda", []):
        _h(h, bytes(c.numpy().tobytes()))
    return h.hexdigest()


class Snapshot:
    """S: physics (backend), the reachable Python state of `roots`, and the global generators."""

    def __init__(self, backend, sim, roots, opaque_ids=()):
        self.backend, self.sim, self.roots, self.opaque_ids = backend, sim, dict(roots), tuple(opaque_ids)
        self.physics = backend.physics_get(sim)
        self.graph = Graph(self.roots, self.opaque_ids)
        self.rng = rng_capture()
        self.parts = self.components()
        self.hash = self.digest_now()

    def components(self):
        """Per-part digests (physics, graph, generators, and each root alone), so a failed restore names what differs."""
        out = {"physics": self.backend.physics_digest(self.sim), "graph": digest_of(self.roots, self.opaque_ids), "rng": rng_digest(rng_capture())}
        for name in sorted(self.roots):
            out[f"root:{name}"] = digest_of({name: self.roots[name]}, self.opaque_ids)
        return out

    def digest_now(self):
        h = hashlib.sha256()
        _h(h, self.backend.physics_digest(self.sim))
        _h(h, digest_of(self.roots, self.opaque_ids))
        _h(h, rng_digest(rng_capture()))
        return h.hexdigest()

    def restore(self):
        """Graph first, then generators, then physics last (physics wins over any array view of simulator data).
        Returns (hash_ok, problems)."""
        bad = self.graph.restore()
        rng_restore(self.rng)
        self.backend.physics_set(self.sim, self.physics)
        ok = self.digest_now() == self.hash
        if not ok:                                                      # name the differing parts (diagnosis only; the check is the hash)
            now = self.components()
            bad = bad + [f"digest differs: {k}" for k in self.parts if now.get(k) != self.parts[k]]
        return ok, bad
