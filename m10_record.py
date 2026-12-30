"""SCALE001-M10 compact episode record m10-episode/1 (plan §12.7; user decision F, 2026-12-08). Trusted code.

One record per episode, successes and failures alike, in TWO namespaces stored in separate directories:
  observable/<id>.json.gz   what the controller itself saw and did: the recorder's numeric trace (pose, joints, wrench,
                            fingertip values per observation; commands per chunk), its keyframes (by reference to the
                            trace's frames file), every decision's evidence (phases, transitions, sensor-derived
                            estimates), the outcome label (inserted or not) and the controller's own completion claim
  trusted/<id>.json         provenance, seed, oracle truth and every value derived from it (alignment, perception and
                            slip errors, depth, press fit, contact onset), the scorer's full row
Ceiling: EPISODE_CEILING_BYTES across both namespaces, the trace's keyframes included.

ISOLATION. promote() is the only way a record enters deployable capability memory. It refuses any record whose
provenance is not deployable (every D0/D1 record is "oracle_diagnostic", whatever its tier), and any observable part
in which leak_scan() finds a trusted field name or a trusted numeric value of the episode. Retrieval keys are the
opaque episode id and sensor-derived quantities only."""
import gzip
import json
import re
from pathlib import Path

SCHEMA = "m10-episode/1"
EPISODE_CEILING_BYTES = 3_000_000
DEPLOYABLE = "deployable"
DIAGNOSTIC = "oracle_diagnostic"
TRUSTED_NAMES = ("oracle", "seed", "r_true", "peg_end", "hole_top", "hole_axis", "peg_axis", "xy_dist_m", "z_disp_m", "insertion_depth_m", "press_engaged",
                 "frame_check", "delivered", "inject", "task.json", "fixed_pos", "held_noise", "ik_err", "run_dir", "sim_tcp_world", "delta", "difficulty")


class LeakError(Exception):
    pass


def _numbers(o, out):
    if isinstance(o, bool):
        return out
    if isinstance(o, (int, float)):
        out.append(float(o))
    elif isinstance(o, dict):
        for v in o.values():
            _numbers(v, out)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _numbers(v, out)
    return out


def _keys(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            out.append(str(k))
            _keys(v, out)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _keys(v, out)
    return out


def trusted_values(trusted):
    """The distinctive numbers of an episode's trusted part: its seed and every oracle coordinate (mm-scale or larger
    magnitudes only; small common numbers such as 0 or 1 are not distinctive)."""
    vals = [v for v in _numbers({k: trusted.get(k) for k in ("seed", "oracle_rows")}, []) if abs(v) >= 1e-4 and v not in (1.0, -1.0)]
    return sorted(set(round(v, 6) for v in vals))


def leak_scan(observable, values, tol=5e-7):
    """Hits of trusted names (as keys or inside strings) and trusted values (as numbers, or printed to 4+ decimals) in
    an observable object. Empty = clean."""
    hits = [f"key:{k}" for k in _keys(observable, []) if any(n == k.lower() for n in TRUSTED_NAMES)]
    text = json.dumps(observable, default=str).lower()
    hits += [f"name:{n}" for n in TRUSTED_NAMES if f'"{n}"' in text]
    nums = _numbers(observable, [])
    vs = sorted(values)
    for x in nums:
        for v in vs:
            if abs(x - v) <= tol and abs(v) >= 1e-3:
                hits.append(f"value:{v}")
    for v in vs:
        if abs(v) >= 1e-3 and ("%.4f" % v) in text and len(("%.4f" % v).strip("-0.")) >= 3:
            hits.append(f"text:{v}")
        mm = "%.2f" % (1e3 * v)                                        # evidence strings print millimetres to 2 decimals
        if abs(v) >= 1e-3 and re.search(r"(?<![\d.])" + re.escape(mm) + r"(?![\d])", text):
            hits.append(f"text_mm:{mm}")
    return sorted(set(hits))[:20]


def build(episode_id, provenance, observable, trusted, also_scan=()):
    """provenance: {"kind": deployable | oracle_diagnostic, "tier", "stage", "controller_sha256", "program_sha256"}.
    also_scan: observable files the record refers to (e.g. the trace's numeric arrays), scanned with it."""
    if provenance.get("kind") not in (DEPLOYABLE, DIAGNOSTIC):
        raise ValueError("provenance kind")
    hits = leak_scan([observable, *also_scan], trusted_values(trusted))
    return {"schema": SCHEMA, "id": episode_id, "provenance": provenance, "observable": observable, "trusted": trusted, "leak_hits": hits}


def write(rec, root, extra_bytes=0):
    """observable and trusted parts to separate directories; returns sizes and whether the ceiling holds."""
    root = Path(root)
    (root / "observable").mkdir(parents=True, exist_ok=True)
    (root / "trusted").mkdir(parents=True, exist_ok=True)
    ob = root / "observable" / f"{rec['id']}.json.gz"
    with gzip.GzipFile(ob, "wb", mtime=0) as g:
        g.write(json.dumps({"schema": SCHEMA, "id": rec["id"], "provenance": rec["provenance"], "observable": rec["observable"]}, sort_keys=True, default=str).encode())
    tr = root / "trusted" / f"{rec['id']}.json"
    tr.write_text(json.dumps({"schema": SCHEMA, "id": rec["id"], "provenance": rec["provenance"], "trusted": rec["trusted"], "leak_hits": rec["leak_hits"]}, sort_keys=True, default=str) + "\n")
    n = ob.stat().st_size + tr.stat().st_size + int(extra_bytes)
    return {"bytes": n, "within_ceiling": n <= EPISODE_CEILING_BYTES}


def promote(observable_file, memory_dir):
    """Copy one observable record into deployable capability memory. Refuses diagnostic provenance and leaks."""
    with gzip.open(observable_file, "rb") as f:
        rec = json.loads(f.read())
    prov = rec.get("provenance") or {}
    if prov.get("kind") != DEPLOYABLE or prov.get("tier") not in (None, "V"):
        raise LeakError(f"provenance {prov.get('kind')!r} / tier {prov.get('tier')!r} is never promoted into deployable memory")
    names = leak_scan(rec.get("observable"), [])
    if names:
        raise LeakError(f"observable part names trusted fields: {names[:5]}")
    d = Path(memory_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = d / Path(observable_file).name
    if out.exists():
        raise FileExistsError(str(out))
    out.write_bytes(Path(observable_file).read_bytes())
    return out

