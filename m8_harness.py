#!/usr/bin/env python3
"""SCALE001-M8-R0: acquisition-harness candidates as DATA, applied on top of the frozen H0 harness without editing it
(pure Python; no model call, no simulator).

A candidate harness is one JSON document (schema m8-harness/1). It is never code: the trusted process only reads
values from it, so validating it is a schema check, not a sandbox problem. Meta-Harness searches over harness CODE;
this is the deliberate narrowing for R0 (docs/scale001/m8/literature_provenance.json).

  H0   {}                                   the frozen M4-A1 harness, byte-identical system prompt, tools and limits
  H1   H0 + retrieval                       M7 failure memory and capability-library references appended as a block
  H2+  a parent + a proposed modification   produced by a proposer, validated here, archived by m8_loop

EDITABLE SURFACE (every key optional; anything else is refused):
  instructions_addendum   text appended to the acquisition instructions
  diagnostic_strategy     text: how the coder should diagnose a failed score
  repair_strategy         text: how the coder should revise a candidate capability
  retrieval               which M7 failure records are retrieved (lineage, signature, levels, k, lessons)
  context                 how the retrieved material is laid out (library references, order, size limit)
  search_policy           coder search and stopping limits; each may only be LOWERED from the H0 value
  contract_proposal       ask the coder to state a capability-state / execution-contract proposal with each version
                          (a proposal is text in the session record; it never writes a registry)

NOT EDITABLE, by construction (no key reaches them): model, price table, cost ceiling, tools and tool host, scoring
items, scorer, selection rule, guards, sandbox, runtime bounds, protocols, partitions.

  .venv/bin/python m8_harness.py manifests     write docs/scale001/m8/{h0,h1}_config_manifest.json
  .venv/bin/python m8_harness.py check         the stored manifests equal a fresh build; H0 config == frozen H0"""
import hashlib
import json
import re
import sys
from pathlib import Path

import m7_experience as EXP
import m7_library_access as ACC
import m8_boundary as B
import scale001_m4a1_coder as A1

SCHEMA = "m8-harness/1"
ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m8"
ID = re.compile(r"[a-z][a-z0-9_]{0,57}\Z")                  # 58 characters: an archive id c000_<name> stays within 64
TEXT_KEYS = {"instructions_addendum": 4000, "diagnostic_strategy": 2000, "repair_strategy": 2000}
LIMIT_KEYS = ("max_analysis_per_cycle", "max_saves", "max_score_calls", "max_turns")
MAX_CONTEXT_CHARS = 12000
SECTIONS = ("experience", "lessons", "library")
H0 = {}
H1 = {"retrieval": {"enabled": True, "lineage": "restore_block_stack", "k": 8, "include_lessons": True}, "context": {"library": True, "order": list(SECTIONS), "max_chars": MAX_CONTEXT_CHARS}}
TRANSFER = ("This material comes from a DIFFERENT task and robot (restoring a block stack with a bimanual arm). No experience with the present task exists yet. Use it for what carries over "
            "(how to work with scores, sandboxes, action validation and execution contracts), not for task-specific geometry or thresholds.\n")
CONTRACT_TEXT = ("\n\nCONTRACT PROPOSAL. In the note of every version you save, state in one line each: when the capability should be invoked, when it ends, what it does with events "
                 "it caused itself, and what it must leave unchanged. This is a proposal for review; it changes no registry and no evaluation.")
HEAD = ("\n\nREFERENCE MATERIAL (prior acquisition experience; closed, consumed development experiments). It reports outcomes of earlier experiments and is not part of your "
        "evaluation. Entries marked REJECTED HYPOTHESIS are recorded so they are not proposed again. Library entries are references only: none is executable or validated for you.\n")


class Invalid(Exception):
    pass


def _obj(v, allowed, where):
    if not isinstance(v, dict) or set(v) - set(allowed):
        raise Invalid(f"{where}: allowed keys {sorted(allowed)}")
    return v


def validate(config):
    """The config if it stays inside the editable surface; Invalid otherwise. Fail closed: unknown key, wrong type,
    a limit above H0, or text that names a credential, a privileged field / path or a protected partition."""
    try:
        return _validate(config)
    except (TypeError, ValueError, KeyError, AttributeError) as e:      # an odd nested value is invalid, not a crash
        raise Invalid(f"malformed value ({type(e).__name__})") from None


def _validate(config):
    c = _obj(config, list(TEXT_KEYS) + ["retrieval", "context", "search_policy", "contract_proposal"], "harness")
    for k, n in TEXT_KEYS.items():
        if k in c:
            if not isinstance(c[k], str) or not c[k].strip() or len(c[k]) > n:
                raise Invalid(f"{k}: non-empty text of at most {n} characters")
            if B.scan_text(c[k]):
                raise Invalid(f"{k}: {B.scan_text(c[k])}")
    if "retrieval" in c:
        r = _obj(c["retrieval"], ("enabled", "lineage", "signature", "levels", "k", "include_lessons"), "retrieval")
        if not isinstance(r.get("enabled"), bool) or not isinstance(r.get("include_lessons", False), bool):
            raise Invalid("retrieval.enabled / include_lessons: true | false")
        if ("lineage" in r or r["enabled"]) and not (isinstance(r.get("lineage"), str) and ID.match(r["lineage"]) and not B.scan_text(r["lineage"])):
            raise Invalid("retrieval.lineage: a lineage name (retrieval is lineage-specific; there is no general-lessons query)")
        if "signature" in r and (not isinstance(r["signature"], str) or len(r["signature"]) > 200 or B.scan_text(r["signature"])):
            raise Invalid("retrieval.signature")
        if "levels" in r and (not isinstance(r["levels"], list) or not r["levels"] or set(r["levels"]) - set(EXP.LEVELS)):
            raise Invalid(f"retrieval.levels: from {EXP.LEVELS}")
        if type(r.get("k", 5)) is not int or not 1 <= r.get("k", 5) <= 8:
            raise Invalid("retrieval.k: 1..8")
    if "context" in c:
        x = _obj(c["context"], ("library", "order", "max_chars"), "context")
        if not isinstance(x.get("library", False), bool):
            raise Invalid("context.library: true | false")
        if "order" in x and (not isinstance(x["order"], list) or sorted(x["order"]) != sorted(SECTIONS)):
            raise Invalid(f"context.order: a permutation of {SECTIONS}")
        if type(x.get("max_chars", MAX_CONTEXT_CHARS)) is not int or not 500 <= x.get("max_chars", MAX_CONTEXT_CHARS) <= MAX_CONTEXT_CHARS:
            raise Invalid(f"context.max_chars: 500..{MAX_CONTEXT_CHARS}")
    if "search_policy" in c:
        for k, v in _obj(c["search_policy"], LIMIT_KEYS, "search_policy").items():
            if type(v) is not int or not 1 <= v <= A1.DEFAULTS[k]:
                raise Invalid(f"search_policy.{k}: 1..{A1.DEFAULTS[k]} (a candidate may lower an H0 limit, never raise it)")
    if "contract_proposal" in c and not isinstance(c["contract_proposal"], bool):
        raise Invalid("contract_proposal: true | false")
    return c


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normal(config):
    """The config with everything removed that changes nothing: disabled retrieval, false flags, limits equal to H0,
    default layout values. Two configs with the same normal form are the same harness (used to refuse duplicates, so
    a baseline cannot be re-drawn under another spelling)."""
    c = {k: v for k, v in config.items() if k in TEXT_KEYS}
    r = config.get("retrieval", {})
    if r.get("enabled"):
        c["retrieval"] = {"enabled": True, "lineage": r["lineage"], "k": r.get("k", 5), **({"signature": r["signature"]} if r.get("signature") else {}),
                          **({"levels": sorted(set(r["levels"]))} if "levels" in r else {}), **({"include_lessons": True} if r.get("include_lessons") else {})}
        x = config.get("context", {})
        ctx = {**({"library": True} if x.get("library") else {}), **({"order": x["order"]} if x.get("order", list(SECTIONS)) != list(SECTIONS) else {}),
               **({"max_chars": x["max_chars"]} if x.get("max_chars", MAX_CONTEXT_CHARS) != MAX_CONTEXT_CHARS else {})}
        if ctx:
            c["context"] = ctx
    sp = {k: v for k, v in config.get("search_policy", {}).items() if v != A1.DEFAULTS[k]}
    if sp:
        c["search_policy"] = sp
    if config.get("contract_proposal"):
        c["contract_proposal"] = True
    return c


def backend(name):
    """What differs between acquisition environments, and nothing else. `stack` is the frozen M4-A1 harness itself;
    `insert` is m8_insert (M8-R1). Both use A1's loop, tools, cycle, limits and automatic scoring."""
    if name == "stack":
        return {"name": name, "base": A1.A1AutoScore, "fake_host": A1.FakeHost, "lineage": "restore_block_stack", "h1": H1}
    if name == "insert":
        import m8_insert as IN
        return {"name": name, "base": IN.InsertAutoScore, "fake_host": IN.FakeHost, "lineage": IN.LINEAGE, "h1": H1}      # H1 retrieves the only rich manipulation memory there is; it is marked as transferred
    raise Invalid(f"unknown backend {name!r}")


def build_context(config, lineage="restore_block_stack"):
    """(text appended to the system prompt, record of what was retrieved). The M7 products are verified against their
    sources first; nothing is built from a library or memory that differs from a fresh build. `lineage` is the
    backend's own lineage: material retrieved from another lineage is labelled as transferred."""
    r, x = config.get("retrieval", {}), config.get("context", {})
    if not r.get("enabled"):
        return "", {"retrieval": "disabled"}
    memory_sha = B.verify_memory()
    mem = EXP.Memory()
    fails = [f for lv in (r.get("levels") or [None]) for f in mem.failures(lineage=r["lineage"], signature=r.get("signature"), level=lv, k=r.get("k", 5))][:r.get("k", 5)]
    parts = {"experience": EXP.render(fails), "lessons": "", "library": ""}
    lessons, refs = [], []
    if r.get("include_lessons"):
        lessons = mem.lessons_for(fails)
        parts["lessons"] = "\n".join(f"Lesson ({l['epistemic']}; supported by {', '.join(l['supported_here_by'])}): {l['statement']}" for l in lessons)
    if x.get("library"):
        lib = ACC.Library()
        refs = [{"id": pid, "usable_as": why} for pid, why in sorted(lib.list("acquisition_reference", family=r["lineage"])["allowed"].items())]
        parts["library"] = "\n".join(f"Library reference {e['id']} ({e['usable_as']})" for e in refs)
    body = "\n\n".join(parts[s] for s in x.get("order", SECTIONS) if parts[s])[:x.get("max_chars", MAX_CONTEXT_CHARS)]
    found = B.scan_text(body)
    if any(f.startswith(("credential", "protected")) for f in found):
        raise B.BoundaryError(f"retrieved context: {found}")
    head = HEAD + (TRANSFER if r["lineage"] != lineage else "")
    return (head + body if body else ""), {"memory_sha256": memory_sha, **({"transferred_from": r["lineage"]} if r["lineage"] != lineage else {}), "failures": [f["id"] for f in fails], "lessons": [l["id"] for l in lessons], "library": [e["id"] for e in refs],
                                            "chars": len(body), "text_sha256": hashlib.sha256(body.encode()).hexdigest(), "text_scan": found}


class _Applied:
    """A validated candidate config applied to a backend's frozen harness class (BASE). With config {} every method is BASE's."""
    BASE, BACKEND = None, None

    def __init__(self, run_dir, config, model_step=None, host=None, items=(), cases=None, **cfg):
        self.config = validate(config)
        self.context_text, self.context_record = build_context(self.config, backend(self.BACKEND)["lineage"])
        lim = {k: min(v, cfg.get(k, A1.DEFAULTS[k])) for k, v in self.config.get("search_policy", {}).items()}   # never above what the caller allows either
        self.BASE.__init__(self, run_dir, model_step=model_step, host=host, items=items, cases=cases, **{**cfg, **lim})
        self.cfg.update(lim)                                         # A1AutoScore takes max_saves as its own argument; the prompt and the save limit read cfg

    def system(self):
        c = self.config
        extra = "".join(f"\n\n{title}\n{c[k]}" for k, title in (("instructions_addendum", "ADDITIONAL INSTRUCTIONS."), ("diagnostic_strategy", "DIAGNOSTIC STRATEGY."), ("repair_strategy", "REPAIR STRATEGY.")) if k in c)
        return self.BASE.system(self) + extra + (CONTRACT_TEXT if c.get("contract_proposal") else "") + self.context_text


class Harness(_Applied, A1.A1AutoScore):
    """The frozen M4-A1 harness with a candidate config (backend `stack`)."""
    BASE, BACKEND = A1.A1AutoScore, "stack"


def harness_class(name):
    if name == "stack":
        return Harness
    b = backend(name)
    return type(f"Harness_{name}", (_Applied, b["base"]), {"BASE": b["base"], "BACKEND": name, "__doc__": f"The {name} backend's harness with a candidate config."})


def manifest(name, config, work, backend_name="stack"):
    """Configuration manifest of one harness: what it is, its hashes, and how it differs from the backend's H0."""
    import m7_h0_manifest as H0M
    b, cls = backend(backend_name), harness_class(backend_name)
    mk = lambda c, tag, k=cls: k(Path(work) / f"{backend_name}_{name}{tag}", *(() if c is None else (c,)), model_step=lambda *a: None, host=b["fake_host"](), items=[], cases=[])  # noqa: E731
    h, base, tpl = mk(config, ""), mk(None, "_h0", b["base"]), mk({k: v for k, v in config.items() if k == "search_policy"}, "_tpl")
    s, s0 = h.system(), base.system()
    return {"schema": SCHEMA, "name": name, **({} if backend_name == "stack" else {"backend": backend_name}), "config": config, "config_sha256": sha(config),
            "h0_baseline_manifest_sha256": hashlib.sha256(H0M.OUT.read_bytes()).hexdigest(), "h0_verify_differences": H0M.verify(),
            "system_prompt_sha256": hashlib.sha256(s.encode()).hexdigest(), "h0_system_prompt_sha256": hashlib.sha256(s0.encode()).hexdigest(),
            "system_prompt_is_h0_plus_suffix": s.startswith(s0), "suffix_chars": len(s) - len(tpl.system()),
            "system_prompt_is_h0_template_plus_suffix": s.startswith(tpl.system()),      # the H0 template states its limits, so a lowered limit changes those numbers and nothing else
            "limits": {k: h.cfg[k] for k in LIMIT_KEYS + ("max_cost_usd",)}, "limits_equal_h0": {k: h.cfg[k] == base.cfg[k] for k in LIMIT_KEYS + ("max_cost_usd",)},
            "model": h.cfg["model"], "tools_sha256": sha(A1.TOOLS), "context": h.context_record,
            "note": "system prompt hashes use the frozen runtime bounds read through the dry-run tool host; no model call, no simulator"}


def manifests(work, backend_name="stack"):
    pre = "" if backend_name == "stack" else backend_name + "_"
    return {f"{pre}h0_config_manifest.json": manifest("H0", H0, work, backend_name), f"{pre}h1_config_manifest.json": manifest("H1", backend(backend_name)["h1"], work, backend_name)}


def cli(cmd, backend_name="stack"):
    import tempfile
    docs = DOCS if backend_name == "stack" else ROOT / "docs/scale001/m8r1"
    with tempfile.TemporaryDirectory() as t:
        m = {n: json.dumps(v, indent=1, sort_keys=True, ensure_ascii=False) + "\n" for n, v in manifests(t, backend_name).items()}
    if cmd == "manifests":
        docs.mkdir(parents=True, exist_ok=True)
        for n, text in m.items():
            (docs / n).write_text(text)
        print({n: hashlib.sha256(t.encode()).hexdigest()[:16] for n, t in m.items()})
        return 0
    diff = [n for n, text in m.items() if not (docs / n).exists() or (docs / n).read_text() != text]
    h0 = json.loads(next(v for n, v in m.items() if n.endswith("h0_config_manifest.json")))
    ok = not diff and h0["system_prompt_sha256"] == h0["h0_system_prompt_sha256"] and all(h0["limits_equal_h0"].values()) and not h0["h0_verify_differences"]
    print({"differs": diff, "h0_reproduced": ok})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1]) if sys.argv[1:] in (["manifests"], ["check"]) else __doc__)
