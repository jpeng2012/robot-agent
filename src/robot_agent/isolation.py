"""Three-way separation of task instances for capability acquisition, and freezing of generated artifacts.

  development   instances the coding agent may reset, probe and test on
  selection     private instances on which the harness chooses among the frozen candidates
  reserve       instances used only for the independent evaluation of the selected candidate

The separation is enforced where instances are served: each role gets its own simulator-server process, started with
that role's seed ranges only, and the server refuses every other seed. The coding agent's sandbox only ever holds a
client of the development server. The selection and reserve servers are started by the harness after the artifacts
are frozen, and nothing they return (seeds, traces, outcomes) is written where a synthesis conversation can read it.

AG005-AG008 chose candidates on a validation suite that lay INSIDE the development range; AG007 showed that this
overstates quality. Those records are kept as they are; this module is for experiments from AG010 on."""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROLES = ("development", "selection", "reserve")


def _spans(spec):
    out = [tuple(int(x) for x in r.split("-")) for r in str(spec).split(",") if r]
    if not out or any(len(s) != 2 or s[0] > s[1] for s in out):
        raise ValueError(f"bad seed ranges {spec!r}")
    return out


@dataclass(frozen=True)
class SeedPlan:
    development: str
    selection: str
    reserve: str

    def __post_init__(self):
        spans = {r: _spans(getattr(self, r)) for r in ROLES}
        for a in ROLES:
            for b in ROLES:
                if a < b and any(lo1 <= hi2 and lo2 <= hi1 for lo1, hi1 in spans[a] for lo2, hi2 in spans[b]):
                    raise ValueError(f"the {a} and {b} seed ranges overlap")

    def ranges(self, role):
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        return getattr(self, role)

    def role_of(self, seed):
        return next((r for r in ROLES if any(lo <= int(seed) <= hi for lo, hi in _spans(getattr(self, r)))), None)

    def seeds(self, role):
        return [s for lo, hi in _spans(self.ranges(role)) for s in range(lo, hi + 1)]

    def public(self):
        """What may be shown to a coding agent: the development ranges and nothing about the other two."""
        return {"development": self.development}


def audit_requests(server_log, plan, role):
    """Seeds reset on a server, read from its request log, that do not belong to `role`. Must be empty."""
    bad = []
    for line in Path(server_log).read_text().splitlines():
        req = (json.loads(line).get("req") or {})
        if req.get("cmd") == "reset" and "seed" in req and plan.role_of(req["seed"]) != role:
            bad.append(req["seed"])
    return bad


sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def freeze(programs_dir, note=""):
    """Record the hash of every candidate and make the files read-only. Selection and evaluation run only on frozen
    candidates; a candidate saved, changed or removed afterwards is a violation that `verify_frozen` reports."""
    d = Path(programs_dir)
    files = sorted(p for p in d.glob("*.py"))
    if not files:
        raise ValueError("nothing to freeze")
    rec = {"note": note, "candidates": {p.name: sha(p.read_bytes()) for p in files}}
    for p in files:
        os.chmod(p, 0o444)
    f = d / "frozen.json"
    if f.exists():
        raise ValueError("these candidates are already frozen")
    f.write_text(json.dumps(rec, indent=1) + "\n")
    os.chmod(f, 0o444)
    return rec


def verify_frozen(programs_dir):
    """Raise if any candidate differs from what was frozen, is missing, or was added later. Returns the record."""
    d = Path(programs_dir)
    f = d / "frozen.json"
    if not f.exists():
        raise ValueError("the candidates were not frozen")
    rec = json.loads(f.read_text())
    now = {p.name: sha(p.read_bytes()) for p in sorted(d.glob("*.py"))}
    changed = sorted(n for n in rec["candidates"] if n in now and now[n] != rec["candidates"][n])
    missing, added = sorted(set(rec["candidates"]) - set(now)), sorted(set(now) - set(rec["candidates"]))
    if changed or missing or added:
        raise ValueError(f"frozen candidates were altered: changed {changed}, missing {missing}, added {added}")
    return rec
