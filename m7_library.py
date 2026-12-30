#!/usr/bin/env python3
"""SCALE001-M7-R1: canonical capability library, DERIVED read-only from the authoritative records (pure Python; no
model call, no simulator; nothing is promoted, activated or written into any existing registry).

Authoritative sources, never edited here:
  1. every lifecycle.json written by ag007r_lifecycle / ag_capability_deps / ag_lineage_park (LIFECYCLES)
  2. every AG registry index.json (active providers of that registry) under traces/ag*/
  3. for implementations that are in NO registry (v3, v3s): docs/scale001/m7/library_sources.json, a pointer spec
     whose every value is extracted from, or verified against, a cited record at build time

The library (docs/scale001/m7/library/{library.json, index.json, metadata_gaps.json}) is a build product: it has no
timestamps, is byte-identical on every rebuild from unchanged sources, and `check` fails when it differs from a fresh
build. A missing source, a pointer that no longer resolves, a quoted text that no longer occurs, or an implementation
file whose sha256 differs from the recorded one stops the build (fail closed). The pattern (an index file plus
per-skill records the agent reads) follows the ASPIRE skill library and the Voyager skill manager; no code of either
is used (docs/scale001/m7/literature_provenance.json).

  .venv/bin/python m7_library.py build     rebuild the three files
  .venv/bin/python m7_library.py check     exit 1 if the stored files differ from a fresh build"""
import ast
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import m7_capability_record as CR

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs/scale001/m7/library"
SPEC = "docs/scale001/m7/library_sources.json"
LIFECYCLES = ["docs/scale001/m4r0/lineage_registry/lifecycle.json", "docs/scale001/m3/registry_lifecycle.json", "traces/scale001_m3/registry/lifecycle.json",
              "traces/ag007r/registry_promoted/lifecycle.json", "traces/ag007r/registry_repair/lifecycle.json", "traces/ag007r/registry_rollback_check/lifecycle.json",
              "traces/ag011q/stream/registry/lifecycle.json"]
INDEX_GLOB = "traces/ag*/**/index.json"
NOT_RECORDED = "not recorded in the registry entry (the registry predates contract metadata)"
AUTONOMOUS = ("autonomous synthesis", "coding-agent session", "paid session", "repair synthesis")
LOOKS_LIKE_REF = re.compile(r"^(\w+|\{F\})#/")
REF = re.compile(r"^([A-Z0-9]+|\{F\})(#/|::)(.*)$", re.S)


class BuildError(Exception):
    pass


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def pointer(doc, ptr):
    for part in [p.replace("~1", "/").replace("~0", "~") for p in ptr.split("/")[1:]]:
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def code_structure(path):
    t = ast.parse((ROOT / path).read_text())
    imp = sorted({a.name.split(".")[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module})
    return {"primitives (top-level functions)": [n.name for n in t.body if isinstance(n, ast.FunctionDef)],
            "classes": {c.name: [m.name for m in c.body if isinstance(m, ast.FunctionDef)] for c in t.body if isinstance(c, ast.ClassDef)}, "imports": imp}


class Builder:
    def __init__(self):
        self.sources, self.json = {}, {}

    def load(self, path):
        if not (ROOT / path).is_file():
            raise BuildError(f"missing source {path}")
        self.sources[path] = sha(path)
        if path.endswith(".json") and path not in self.json:
            self.json[path] = json.loads((ROOT / path).read_text())
        return self.json.get(path)

    def basis(self, path, ptr=None, text=None):
        """A verified basis entry and the extracted value (None for a text basis)."""
        doc = self.load(path)
        if ptr is not None:
            try:
                return {"from": path, "ptr": ptr}, pointer(doc, ptr)
            except (KeyError, IndexError, ValueError, TypeError):
                raise BuildError(f"{path}#{ptr} does not resolve") from None
        if text not in (ROOT / path).read_text():
            raise BuildError(f"text not found in {path}: {text[:60]!r}")
        return {"from": path, "text": text}, None

    # ---------------------------------------------------------------- curated pointer spec (v3, v3s)
    def ref(self, s, aliases, own):
        m = REF.match(s)
        if not m or (m.group(1) != "{F}" and m.group(1) not in aliases):
            raise BuildError(f"not a reference to a known source: {s[:60]!r}")
        path = own if m.group(1) == "{F}" else aliases[m.group(1)]
        return self.basis(path, ptr="/" + m.group(3)) if m.group(2) == "#/" else self.basis(path, text=m.group(3))

    def subst(self, v, aliases, own, used):
        """Replace every 'ALIAS#/ptr' string inside a normalized value by the extracted value."""
        if isinstance(v, dict):
            return {k: self.subst(x, aliases, own, used) for k, x in v.items()}
        if isinstance(v, list):
            return [self.subst(x, aliases, own, used) for x in v]
        if isinstance(v, str) and LOOKS_LIKE_REF.match(v):                  # a mistyped alias must not survive as a literal value
            b, val = self.ref(v, aliases, own)
            used.append(b)
            return val
        return v

    def field(self, f, aliases, own):
        if "unavailable" in f:
            return CR.unavailable(f["unavailable"])
        if "ptr" in f:
            b, v = self.ref(f["ptr"], aliases, own)
            return {"value": v, "basis": [b], "kind": "extracted"}
        if "ptrs" in f:
            out, bs = {}, []
            for label, r in f["ptrs"].items():
                if r.startswith("UNAVAILABLE"):
                    if not re.fullmatch(r"UNAVAILABLE: [^;]+", r):          # a gap marker states a gap and nothing else
                        raise BuildError(f"malformed gap marker {r[:50]!r}")
                    out[label] = r
                    continue
                b, v = self.ref(r, aliases, own)
                out[label] = v
                bs.append(b)
            return {"value": out, "basis": bs, "kind": "extracted"}
        bs = [self.ref(r, aliases, own)[0] for r in f["basis"]]
        v = self.subst(f["value"], aliases, own, bs)
        if "code_structure_of" in f:
            v = {**v, "code_structure": code_structure(own)}
        return {"value": v, "basis": [b for i, b in enumerate(bs) if b not in bs[:i]], "kind": "normalized"}

    def curated(self):
        spec = self.load(SPEC)
        out = {}
        for cid, c in spec["capabilities"].items():
            self.load(c["file"])
            rec = {"schema": CR.SCHEMA_VERSION, "id": cid, "family": c["family"], "fields": {k: self.field(f, spec["aliases"], c["file"]) for k, f in c["fields"].items()}}
            if self.sources[c["file"]] != CR.value(rec, "implementation_sha256") or cid != "cap_" + self.sources[c["file"]][:12]:
                raise BuildError(f"{cid}: implementation file sha256 differs from the recorded one")
            out[cid] = rec
        return out

    # ---------------------------------------------------------------- registries (lifecycle.json, index.json)
    def registries(self):
        """{id: [(registry file, pointer prefix, entry, state, lifecycle doc or None)]}; lifecycle.json is authoritative for
        the state, an index.json entry of a registry without a lifecycle record of that id means active there."""
        found = {}
        for f in LIFECYCLES:
            lc = self.load(f)
            for pid, e in lc["providers"].items():
                found.setdefault(pid, []).append((f, f"/providers/{pid}", e, e["state"], lc))
        for f in sorted(glob.glob(INDEX_GLOB, root_dir=ROOT, recursive=True)):
            idx = json.loads((ROOT / f).read_text())
            entries = {k: v for k, v in idx.items() if isinstance(v, dict) and "content_sha256" in v} if isinstance(idx, dict) else {}
            lcf = str(Path(f).with_name("lifecycle.json"))
            known = self.json.get(lcf, {}).get("providers", {})
            for pid, e in entries.items():
                if pid not in known:
                    self.load(f)
                    found.setdefault(pid, []).append((f, f"/{pid}", e, "active" if e.get("status") == "validated" else str(e.get("status")), None))
        return found

    def registry_record(self, pid, hits):
        f0, p0, e, _, lc = hits[0]
        B = lambda ptr, f=f0: self.basis(f, ptr=ptr)[0]  # noqa: E731
        ex = lambda key: {"value": e[key], "basis": [B(f"{p0}/{key}")], "kind": "extracted"} if key in e else None  # noqa: E731
        na = CR.unavailable(NOT_RECORDED)
        src = next((str(c) for f, *_ in hits for c in (Path(f).parent / "providers" / f"{pid}.py", Path(f).parent / f"{pid}.py") if (ROOT / c).is_file()), None)
        if src and sha(src) != e["content_sha256"]:
            raise BuildError(f"{pid}: {src} does not hash to the recorded content_sha256")
        origin = str(e.get("origin", ""))
        iface = {k: v for k, v in (("interface", (lc or {}).get("interfaces", {}).get(pid)), ("kind", e.get("kind")), ("description", e.get("description") or e.get("index_entry", {}).get("description"))) if v}
        ibasis = [b for k, b in (("interface", f"/interfaces/{pid}"), ("kind", f"{p0}/kind"), ("description", f"{p0}/description" if "description" in e else f"{p0}/index_entry/description")) if k in iface]
        appl = (lc or {}).get("applicability", {}).get(pid) or e.get("applicability") or e.get("index_entry", {}).get("applicability")
        aptr = f"/applicability/{pid}" if (lc or {}).get("applicability", {}).get(pid) else f"{p0}/applicability" if "applicability" in e else f"{p0}/index_entry/applicability"
        spec = (lc or {}).get("specs", {}).get(e.get("family"))
        lim, lb = {}, []
        for label, f, ptr in ([("rejected_because", f0, f"{p0}/rejected_because")] if "rejected_because" in e else []) + ([("known_failure_modes", f0, f"{p0}/known_failure_modes")] if e.get("known_failure_modes") else []) \
                + [(f"deficiency recorded in {f}", f, f"/deficiencies/{pid}") for f, _, _, _, l in hits if l and pid in l.get("deficiencies", {})] \
                + [(f"lineage parked: {fam}", f, f"/parked/{fam}") for f, _, _, _, l in hits if l for fam, pk in l.get("parked", {}).items() if pid in pk.get("providers_at_parking", {})]:
            b, v = self.basis(f, ptr=ptr)
            lim[label] = v
            lb.append(b)
        reg = [{"registry": str(Path(f).parent), "state": s} for f, _, _, s, _ in hits]
        sb = [self.basis(f, ptr=p + ("/state" if l else "/status"))[0] for f, p, _, _, l in hits]
        fields = {k: na for k in CR.FIELDS}
        fields.update({
            "identifier": {"value": pid, "basis": [B(p0)], "kind": "extracted"},
            "version": CR.unavailable("no version field in the registry entry (the origin text may name one)"),
            "implementation_sha256": ex("content_sha256"),
            "source_location": {"value": src, "basis": [B(f"{p0}/content_sha256")], "kind": "extracted"} if src else CR.unavailable("no provider file found beside the registry"),
            "provenance": {"value": "autonomously_acquired", "basis": [B(f"{p0}/origin")], "kind": "normalized"} if any(a in origin for a in AUTONOMOUS)
            else CR.unavailable("the origin text does not state how the implementation was produced"),
            "functional_interface": {"value": iface, "basis": [B(b) for b in ibasis], "kind": "extracted"} if iface else na,
            "state_and_control_logic": {"value": {"code_structure": code_structure(src), "state": "UNAVAILABLE: not described in the registry", "control": "UNAVAILABLE: not described in the registry"},
                                        "basis": [{"from": src, "text": "def "}], "kind": "extracted"} if src else na,
            "dependencies": {"value": spec, "basis": [B(f"/specs/{e.get('family')}")], "kind": "extracted"} if spec else CR.unavailable("no dependency spec declared for this family in the registry"),
            "backend_compatibility": {"value": {"applicability": appl}, "basis": [B(aptr)], "kind": "extracted"} if appl else na,
            "validation_evidence": ex("validation") or na,
            "known_limitations": {"value": lim, "basis": lb, "kind": "extracted"} if lim else CR.unavailable("no rejection, deficiency, failure mode or parking recorded for this implementation"),
            "lifecycle_status": {"value": {"registries": reg}, "basis": sb, "kind": "extracted"},
            "promotion_status": {"value": {"active_in": [r["registry"] for r in reg if r["state"] == "active"]}, "basis": sb, "kind": "normalized"},
        })
        if src:
            self.sources[src] = sha(src)
        return {"schema": CR.SCHEMA_VERSION, "id": pid, "family": next((h[2]["family"] for h in hits if h[2].get("family")), "UNAVAILABLE: no family in any registry entry"), "fields": fields}

    def build(self):
        recs = {pid: self.registry_record(pid, hits) for pid, hits in self.registries().items()}
        cur = self.curated()
        if set(cur) & set(recs):
            raise BuildError(f"curated ids already in a registry: {sorted(set(cur) & set(recs))}")
        recs.update(cur)
        for r in recs.values():
            bad = CR.validate(r)
            if bad:
                raise BuildError(f"{r['id']}: {bad}")
        return {"schema": "m7-capability-library/1", "note": "derived; rebuild with m7_library.py; never edit; membership does not imply runtime eligibility", "n_records": len(recs),
                "records": dict(sorted(recs.items())), "sources": dict(sorted(self.sources.items()))}


def inner_gaps(v, path=""):
    if isinstance(v, dict):
        return [g for k, x in v.items() for g in inner_gaps(x, f"{path}/{k}")]
    if isinstance(v, list):
        return [g for i, x in enumerate(v) for g in inner_gaps(x, f"{path}/{i}")]
    return [path] if isinstance(v, str) and v.startswith("UNAVAILABLE") else []


def index_of(lib):
    """The small file retrieval reads first (ASPIRE / Voyager pattern): one line of facts per record."""
    out = {}
    for pid, r in lib["records"].items():
        fi = CR.value(r, "functional_interface", {})
        out[pid] = {"family": r["family"], "provenance": CR.value(r, "provenance", "UNAVAILABLE"), "states": CR.states(r), "validated_in_some_registry": CR.validated_anywhere(r),
                    "description": fi.get("description") if isinstance(fi, dict) else fi, "implementation_sha256": CR.value(r, "implementation_sha256"), "n_unavailable_fields": len(CR.gaps(r))}
    return out


def gaps_of(lib):
    per = {pid: {"unavailable_fields": CR.gaps(r), "unavailable_inside_fields": sorted(g for k, f in r["fields"].items() if not CR.is_unavailable(f) for g in inner_gaps(f["value"], k))}
           for pid, r in lib["records"].items()}
    by_field = {k: sum(k in p["unavailable_fields"] for p in per.values()) for k in CR.FIELDS}
    return {"n_records": len(per), "records_missing_each_field": by_field, "per_record": per}


def products():
    lib = Builder().build()
    dump = lambda o: json.dumps(o, indent=1, sort_keys=True, ensure_ascii=False) + "\n"  # noqa: E731
    return {"library.json": dump(lib), "index.json": dump(index_of(lib)), "metadata_gaps.json": dump(gaps_of(lib))}


def load():
    return json.loads((OUT / "library.json").read_text())


if __name__ == "__main__":
    p = products()
    if sys.argv[1:] == ["build"]:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, text in p.items():
            (OUT / name).write_text(text)
        print({n: hashlib.sha256(t.encode()).hexdigest()[:16] for n, t in p.items()})
    elif sys.argv[1:] == ["check"]:
        diff = [n for n, t in p.items() if not (OUT / n).exists() or (OUT / n).read_text() != t]
        print({"differs": diff})
        sys.exit(1 if diff else 0)
    else:
        sys.exit(__doc__)
