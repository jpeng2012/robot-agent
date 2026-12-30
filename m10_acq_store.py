#!/usr/bin/env python3
"""SCALE001-M10 C1 agent-facing experience memory (plan section 12.21; user turn 16 C). CPU only, standard library.

Read-only views over validated m10-experience/1 directories (a collection's experience/ root, and later each candidate's
adaptation experiences), so an acquisition agent can retrieve summaries, compare episodes, inspect one phase and fetch
keyframes without every raw record being placed in every model request. Nothing here reads a trusted file: the store
opens only experience roots whose manifest matches and, within them, only the experiences the trusted export check lists
(m10_export_policy, user turn 18 A: provenance-verified records); a withheld record is never opened, so no view can carry
it. Every text it returns passes the outbound gate before it can reach a model: the trusted vocabulary withholds it (fail
closed); a coincidence with a trusted value is recorded as a diagnostic warning on the trusted side (self.warnings), never
shown and no longer a withholding reason, because every number in a view is computed from verified records.

  index()                         one line per experience: origin, outcome, end reason, phases, duration, events
  summary(eid)                    outcome, phase timeline with per-phase statistics, estimates, motion events
  phase(eid, phase, fields)       the observations, decisions and chunks of one phase (bounded)
  compare(eids)                   per-phase statistics side by side
  keyframes(eid, observation|phase, cameras, limit)   PNG images of recorded keyframes (at most 3 per call)
  overview()                      the deterministic initial comparison placed in the first request (user turn 20 A):
                                  per-phase medians by the trusted label inserted, and one line per record

Byte binding (user turn 20 F): a root is opened only if its manifest has the sha256 the trusted runner approved (when one
is given); every record.json is read ONCE, at construction, from the bytes whose hash matched the manifest, and every
frames.npz is hashed again against the manifest each time it is read. So what is served is what was approved, also if a
file changes on disk during the session.

Units in every output: mm, N, s, deg. Positions are in the robot's world frame as the task text defines it (z up)."""
import hashlib
import json
import math
import struct
import zipfile
import zlib
from pathlib import Path

import m10_experience as X

MAX_CHARS = 12_000
MAX_IMAGES = 3
STEP_FIELDS = ("elapsed_s", "eef_pose", "wrench", "soft_force_n", "pad_gap_m", "tip_force_n", "tip_lever_arm_torque_nm", "mode", "fault")


class StoreError(Exception):
    pass


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def _mm(v):
    return [_r(1e3 * x, 2) for x in v]


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _phase_of(dec):
    m = X.EVID.search(dec.get("evidence") or "")
    return m.group("ph") if m else None


FORMS = {"m": [(1e3, 0.005)], "rad": [(180.0 / math.pi, 0.005), (1.0, 0.00005)]}   # (scale, rounding/2): mm and deg at 0.01, rad at 0.0001


def _numbers(x, out):
    if isinstance(x, bool):
        return out
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)
    return out


def _scaled_hits(out, values):
    """Trusted values in m or rad that reappear, in the store's mm, deg or rad and at its rounding, as a number of either sign
    (the record-level scan compares numbers in the trusted unit only)."""
    nums = _numbers(out, [])
    bad = []
    for v, unit in values:
        for scale, tol in FORMS.get(unit, ()) if v is not None else ():
            t = abs(float(v) * scale)
            if t >= 200 * tol and any(abs(abs(x) - t) <= tol + 1e-12 for x in nums):    # >= 3 significant digits at the rounding, as the text forms
                bad.append(f"trusted value {v} {unit} as {t:.4f} at scale {scale:g}")
    return bad


class Store:
    """roots: [(origin, path)], e.g. [("baseline", .../experience), ("candidate 1", .../c1/experience)]. ids: the
    export-validated experiences; only these are served (no list = nothing is served). values: {eid: [(value, unit)]}
    trusted values for the diagnostic warnings (supplied by the trusted runner, never shown)."""

    def __init__(self, roots, values=None, ids=(), manifests=None):
        """manifests: {str(root): approved sha256 of its manifest.json} (a listed root with another manifest is refused)."""
        self.origin, self.dir, self.values, self.warnings = {}, {}, values or {}, []
        self._rec, self._sha = {}, {}
        for origin, root in roots:
            root = Path(root)
            mb = (root / "manifest.json").read_bytes()
            want = (manifests or {}).get(str(root))
            if manifests is not None and hashlib.sha256(mb).hexdigest() != want:
                raise StoreError(f"{root.name}: the manifest is not the approved one")
            man = json.loads(mb)["experiences"]
            for eid, files in man.items():
                if eid not in ids:
                    continue
                d = root / eid
                data = {f.name: f.read_bytes() for f in sorted(d.iterdir())}
                if {k: hashlib.sha256(v).hexdigest() for k, v in data.items()} != files:
                    raise StoreError(f"{eid}: files differ from the manifest")
                self.origin[eid], self.dir[eid], self._sha[eid] = origin, d, files
                self._rec[eid] = json.loads(data["record.json"])                 # the verified bytes; the file is not read again
        self.manifest_sha256 = {str(Path(r)): hashlib.sha256((Path(r) / "manifest.json").read_bytes()).hexdigest() for _, r in roots}

    def add(self, origin, root, values=None, ids=()):
        """A further validated experience root (a candidate's adaptation episodes); ids as in the constructor."""
        more = Store([(origin, root)], values, ids)
        for k in ("origin", "dir", "_rec", "_sha", "manifest_sha256"):
            getattr(self, k).update(getattr(more, k))
        self.values.update(values or {})

    # ---------------------------------------------------------------- internals
    def rec(self, eid):
        if eid not in self._rec:
            raise StoreError(f"unknown experience {eid!r}")
        return self._rec[eid]

    def release(self, text):
        """The outbound vocabulary gate for a text that is not a store view (score feedback, tool errors, admission
        results): the text, or a fixed notice when it matches the trusted vocabulary (fail closed)."""
        return "[withheld: this text matched the trusted vocabulary gate and was not released]" if X.leak_refusals({"text": str(text)}) else text

    def _obs_phase(self, rec):
        """Phase of every observation: the controller's own ph= token in the decision taken at that observation."""
        ph = {}
        for d in rec["decisions"]:
            p = _phase_of(d)
            if p:
                ph[d["observation"]] = p
        last, out = None, []
        for i in range(len(rec["steps"])):
            last = ph.get(i, last)
            out.append(last)
        return out

    def _phases(self, rec):
        obs_ph, spans = self._obs_phase(rec), []
        for i, p in enumerate(obs_ph):
            if p is None:
                continue
            if spans and spans[-1]["phase"] == p and spans[-1]["last_observation"] == i - 1:
                spans[-1]["last_observation"] = i
            else:
                spans.append({"phase": p, "first_observation": i, "last_observation": i})
        return spans

    def _stats(self, rec, span):
        st = rec["steps"][span["first_observation"]:span["last_observation"] + 1]
        a, b = span["first_observation"], span["last_observation"]
        ch = [c for c in rec["chunks"] if a <= c["after_observation"] <= b]
        cmd = [sum((c["commanded_translation_m"] or [0, 0, 0])[k] for c in ch) for k in range(3)]
        real = [sum((c["realized_translation_m"] or [0, 0, 0])[k] for c in ch) for k in range(3)]
        f = [_norm(s["wrench"][:3]) for s in st]
        fz = [s["wrench"][2] for s in st]
        p0, p1 = (X._world(st[0]["eef_pose"][:3]), X._world(st[-1]["eef_pose"][:3])) if st else (None, None)
        est = [e for e in rec["estimates"] if a <= e["observation"] <= b]
        return {"phase": span["phase"], "observations": [a, b], "duration_s": _r(st[-1]["elapsed_s"] - st[0]["elapsed_s"], 1) if st else None,
                "chunks": len(ch), "rows": sum(len(c["rows"]) for c in ch), "incomplete_chunks": sum(1 for c in ch if c["status"] != "completed"),
                "commanded_mm": _mm(cmd), "realized_mm": _mm(real),
                "realized_fraction": _r(sum(x * y for x, y in zip(cmd, real)) / sum(x * x for x in cmd), 2) if _norm(cmd) > 1e-9 else None,
                "eef_displacement_mm": _mm([q - p for p, q in zip(p0, p1)]) if st else None,
                "force_n": {"max": _r(max(f)), "mean": _r(sum(f) / len(f)), "last": _r(f[-1])} if f else None,
                "force_z_n": {"min": _r(min(fz)), "max": _r(max(fz))} if fz else None,
                "soft_force_n": sorted({_r(s["soft_force_n"], 1) for s in st}),
                "estimates": [{"observation": e["observation"], "src": e["src"], "r_est_mm": _mm(e["r_est_m"])} for e in (est[:1] + est[-1:] if len(est) > 1 else est)]}

    def _gate(self, out, eids):
        txt = json.dumps(out, sort_keys=True)
        if X.leak_refusals(json.loads(txt)):                                   # trusted vocabulary: fail closed
            return {"withheld": "this output matched the trusted vocabulary gate and was not released"}
        vals = [v for e in eids for v in self.values.get(e, [])] + [v for e, vs in self.values.items() if e not in self.dir for v in vs]   # and every withheld record's
        hits = X.leak_refusals(json.loads(txt), vals) + _scaled_hits(out, vals)
        if hits:
            self.warnings.append({"experiences": sorted(eids), "value_coincidences": hits[:20]})     # diagnostic, trusted side only
        if len(txt) > MAX_CHARS:
            return {"truncated": True, "text": txt[:MAX_CHARS]}
        return out

    # ---------------------------------------------------------------- tools
    def index(self):
        rows = []
        for eid in sorted(self.dir, key=lambda e: (self.origin[e], e)):
            r = self.rec(eid)
            sp = self._phases(r)
            rows.append({"id": eid, "origin": self.origin[eid], "inserted": r["outcome"]["inserted"], "end_reason": r["outcome"]["end_reason"],
                         "controller_claim": r["outcome"]["controller_claim"], "peak_force_band": r["outcome"]["peak_force_band"],
                         "safety_eligible": r["outcome"]["safety_eligible"], "phases": [s["phase"] for s in sp], "last_phase": sp[-1]["phase"] if sp else None,
                         "observations": len(r["steps"]), "chunks": len(r["chunks"]), "duration_s": _r(r["steps"][-1]["elapsed_s"], 1) if r["steps"] else None,
                         "motion_events": [f"{e['type']}:{e['cause']}" for e in r["motion_events"]], "keyframes": len(r["keyframes"]),
                         "missing": [m["artifact"] for m in r["missing"]]})
        return self._gate({"experiences": rows}, list(self.dir))

    def summary(self, eid):
        r = self.rec(eid)
        sp = self._phases(r)
        return self._gate({"id": eid, "origin": self.origin[eid], "outcome": r["outcome"], "controller": r["provenance"]["controller_version"],
                           "transitions": r["phases"], "phases": [self._stats(r, s) for s in sp],
                           "final_decision": r["decisions"][-1]["evidence"] if r["decisions"] else None,
                           "motion_events": r["motion_events"], "keyframe_observations": sorted({k["observation"] for k in r["keyframes"]}),
                           "missing": r["missing"]}, [eid])

    def phase(self, eid, phase, fields=None, first=0, limit=40):
        r = self.rec(eid)
        sp = [s for s in self._phases(r) if s["phase"] == phase]
        if not sp:
            return {"error": f"{eid} has no phase {phase!r}; phases: {[s['phase'] for s in self._phases(r)]}"}
        fields = [f for f in (fields or STEP_FIELDS) if f in STEP_FIELDS]
        obs = [i for s in sp for i in range(s["first_observation"], s["last_observation"] + 1)][first:first + limit]
        steps = []
        for i in obs:
            s, row = r["steps"][i], {"observation": i}
            for f in fields:
                v = s[f]
                if f == "eef_pose":
                    v = {"position_mm": _mm(X._world(v[:3])), "rotation_rad": [_r(x, 4) for x in v[3:]]}
                elif f in ("pad_gap_m",):
                    v = _r(1e3 * v, 3)
                elif isinstance(v, list):
                    v = [_r(x, 3) for x in v]
                elif isinstance(v, float):
                    v = _r(v, 3)
                row[f if f != "pad_gap_m" else "pad_gap_mm"] = v
            steps.append(row)
        dec = [{"observation": d["observation"], "status": d["status"], "evidence": d["evidence"]} for d in r["decisions"] if d["observation"] in obs]
        ch = [{"index": c["index"], "after_observation": c["after_observation"], "status": c["status"], "rows": [[_r(1e3 * x, 3) for x in w[:3]] + [_r(x, 4) for x in w[3:6]] + [_r(w[6], 2), _r(w[7], 1)] for w in c["rows"]],
               "commanded_mm": _mm(c["commanded_translation_m"]) if c["commanded_translation_m"] else None,
               "realized_mm": _mm(c["realized_translation_m"]) if c["realized_translation_m"] else None} for c in r["chunks"] if c["after_observation"] in obs]
        return self._gate({"id": eid, "phase": phase, "observations": obs, "more": len([i for s in sp for i in range(s["first_observation"], s["last_observation"] + 1)]) > first + limit,
                           "row_format": "dx_mm, dy_mm, dz_mm (command frame), rx, ry, rz (rad), duration_s, soft_force_n (0 = keep)",
                           "steps": steps, "decisions": dec, "chunks": ch}, [eid])

    def overview(self):
        """The deterministic initial comparison (user turn 20 A): statistics computed from the served records only, grouped
        by the trusted label inserted; no interpretation, no method. Sorted by id; the same records give the same text."""
        def med(v):
            v = sorted(x for x in v if x is not None)
            return None if not v else _r((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2, 2)
        rows, groups = [], {"inserted": [], "not_inserted": []}
        for eid in sorted(self.dir):
            r = self.rec(eid)
            st = [self._stats(r, s) for s in self._phases(r)]
            groups["inserted" if r["outcome"]["inserted"] else "not_inserted"].append(st)
            last = st[-1] if st else {}
            rows.append({"id": eid, "inserted": r["outcome"]["inserted"], "end_reason": r["outcome"]["end_reason"], "phases": ">".join(s["phase"] for s in st),
                         "duration_s": _r(r["steps"][-1]["elapsed_s"], 1) if r["steps"] else None, "peak_force_band": r["outcome"]["peak_force_band"],
                         "last_phase": {"phase": last.get("phase"), "duration_s": last.get("duration_s"), "force_max_n": (last.get("force_n") or {}).get("max"),
                                        "realized_fraction": last.get("realized_fraction")}})
        out = {}
        for g, eps in groups.items():
            names = sorted({s["phase"] for st in eps for s in st})
            per = {}
            for ph in names:
                tot = [[s for s in st if s["phase"] == ph] for st in eps]
                tot = [t for t in tot if t]
                per[ph] = {"records": len(tot), "median_duration_s": med([sum(s["duration_s"] or 0 for s in t) for t in tot]),
                           "median_force_max_n": med([max((s["force_n"] or {}).get("max") or 0 for s in t) for t in tot]),
                           "median_realized_fraction": med([s["realized_fraction"] for t in tot for s in t])}
            out[g] = {"records": len(eps), "phases": per}
        return self._gate({"by_trusted_label": out, "records": rows}, list(self.dir))

    def compare(self, eids):
        out = []
        for e in eids[:6]:
            r = self.rec(e)
            out.append({"id": e, "origin": self.origin[e], "inserted": r["outcome"]["inserted"], "end_reason": r["outcome"]["end_reason"],
                        "phases": [{k: v for k, v in self._stats(r, s).items() if k in ("phase", "observations", "duration_s", "chunks", "realized_fraction", "eef_displacement_mm", "force_n", "estimates")}
                                   for s in self._phases(r)]})
        return self._gate({"compared": out}, list(eids[:6]))

    def keyframes(self, eid, observation=None, phase=None, cameras=None, limit=MAX_IMAGES):
        """Returns (meta, [(name, png_bytes)]). observation: that keyframe; phase: the keyframes inside the phase."""
        r = self.rec(eid)
        ks = r["keyframes"]
        if observation is not None:
            ks = [k for k in ks if k["observation"] == int(observation)]
        elif phase is not None:
            sp = [s for s in self._phases(r) if s["phase"] == phase]
            ks = [k for k in ks if any(s["first_observation"] <= k["observation"] <= s["last_observation"] for s in sp)]
        if cameras:
            ks = [k for k in ks if k["camera"] in cameras]
        ks = ks[:min(int(limit), MAX_IMAGES)]
        imgs = []
        import io
        fb = (self.dir[eid] / "frames.npz").read_bytes() if ks else b""
        if ks and hashlib.sha256(fb).hexdigest() != self._sha[eid].get("frames.npz"):
            raise StoreError(f"{eid}: frames differ from the approved manifest")
        with zipfile.ZipFile(io.BytesIO(fb)) if ks else _Empty() as z:
            for k in ks:
                imgs.append((k["array"], png(z.read(k["array"] + ".npy"))))       # record names omit the member suffix
        return {"id": eid, "images": [{"observation": k["observation"], "camera": k["camera"]} for k in ks],
                "available": sorted({(k["observation"], k["camera"]) for k in r["keyframes"]})}, imgs


class _Empty:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def png(npy_bytes):
    """A uint8 240x320x3 .npy array -> PNG bytes (standard library)."""
    n = int.from_bytes(npy_bytes[8:10], "little")
    data = npy_bytes[10 + n:]
    h, w = X.FRAME_SHAPE[0], X.FRAME_SHAPE[1]
    if len(data) != h * w * 3:
        raise StoreError("keyframe is not a uint8 240x320x3 array")
    raw = b"".join(b"\x00" + data[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t, b):
        return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
