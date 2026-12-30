"""ATT2-P2b-D2 item 4: static code-level audit of the constants the P_relax revision (C3) proposes to change.

CPU only, AST only: no V2 module is imported, so nothing in the simulator stack runs. For each constant it lists
  - its definition (module, line, value, the defining comment);
  - every consumer: the function (or module-level code) that reads it, in the import closure of the deployed loop
    (v2_f059_worker) and the F060 diagnostics (v2_f060_worker), plus the P2 stack and P2b code;
  - whether a consumer is reachable from the executor or the safety monitors (roots: H.move, its held-pose helper,
    the controller factory, the policy client and the policy server's module), and whether it is reachable from the
    deployed loop (v2_f059_worker.run) at all. Reachability is over-approximate where it cannot be resolved: a call
    through a module alias resolves in that module only (an external module adds no edge), a bare name in its own
    module, and a call on any other receiver (sim.run_grasp, m.option, self.clear, pol.start) to every method of that
    name in every scanned class, except builtin container and string method names (`super().f()`: classes of the same
    module or of a local module it imports). Each reached consumer carries its call path for a manual check.
  - consumers reachable from neither are uses in other experiments, not on the deployed path.
The classification itself (planning-only, safety-critical, shared, unresolved) is stated in CLASSIFICATION with the
evidence it rests on; `check()` asserts that the evidence still holds in the code (used by the CPU test)."""
import ast
import json
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CONSTS = ("BODY_GAP_M", "FINGER_REACH_M", "HAND_HALF_M", "CHAIN_MARGIN_RAD", "MIN_TRANSPORT_M")
ENTRY = ("v2_f059_worker", "v2_f060_worker")
EXTRA = ("docs/scale001/m10/ddce/att2/p2/att2p2_probe.py", "docs/scale001/m10/ddce/att2/att2_evidence.py")
EXEC_ROOTS = (("v2_f049_worker", "move"), ("v2_f049_worker", "held_pose"), ("v2_f049_worker", "_controllers"),
              ("v2_f039_worker", "_client"), ("v2_f028_goal", "<module>"),   # the policy server runs v2_f028_goal.py serve
              ("v2_f053_worker", "goto_overview"),                       # the overview motion (monitored; review R164-4)
              ("v2_f057_worker", "vanish"), ("v2_f055_worker", "event"))   # scripted environment events moving objects
LOOP_ROOTS = (("v2_f059_worker", "run"),)                                # the deployed episode: planner, per-move check, executor


def closure():
    seen, todo = {}, list(ENTRY)
    while todo:
        m = todo.pop()
        p = ROOT / f"{m}.py"
        if m in seen or not p.exists():
            continue
        tree = ast.parse(p.read_text())
        seen[m] = tree
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                todo += [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                todo.append(n.module.split(".")[0])
    for e in EXTRA:
        seen[e] = ast.parse((ROOT / e).read_text())
    return seen


BUILTIN_METHODS = {"append", "extend", "pop", "popleft", "clear", "update", "get", "items", "keys", "values", "copy", "add",
                   "discard", "remove", "insert", "index", "count", "sort", "setdefault", "join", "split", "strip", "format",
                   "startswith", "endswith", "replace", "read_text", "write_text", "read", "write", "close", "encode", "decode"}


class Index(ast.NodeVisitor):
    """Per function (qualified by class and enclosing function): constants read or written, and calls as
    (receiver, name): receiver None for a bare name, the dotted receiver text otherwise."""

    def __init__(self, mod):
        self.mod, self.stack, self.fn, self.classes = mod, [], {}, set()

    def _cur(self):
        q = ".".join(self.stack) or "<module>"
        return self.fn.setdefault(q, {"reads": {}, "writes": {}, "calls": set(), "line": None})

    def _def(self, node):
        if isinstance(node, ast.ClassDef):
            self.classes.add(".".join(self.stack + [node.name]))
        self.stack.append(node.name)
        self._cur()["line"] = node.lineno
        self.generic_visit(node)
        self.stack.pop()
    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _def

    def _ref(self, name, node, store):
        if name in CONSTS:
            d = self._cur()["writes" if store else "reads"]
            d.setdefault(name, []).append(node.lineno)

    def visit_Name(self, node):
        self._ref(node.id, node, isinstance(node.ctx, ast.Store))

    def visit_Attribute(self, node):
        self._ref(node.attr, node, isinstance(node.ctx, ast.Store))
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            self._cur()["calls"].add((None, f.id))
        elif isinstance(f, ast.Attribute):
            try:
                recv = ast.unparse(f.value)
            except Exception:
                recv = "?"
            self._cur()["calls"].add((recv, f.attr))
        self.generic_visit(node)


def aliases(trees):
    """Module alias tables: name -> local module (or None for an external module), including module-level
    `X = Y.Z` re-exports of an alias (resolved to a fixpoint)."""
    tab = {m: {} for m in trees}
    for m, t in trees.items():
        for n in ast.walk(t):                                           # function-local imports too (review R164-4), module-wide
            if isinstance(n, ast.Import):
                for a in n.names:
                    tab[m][a.asname or a.name.split(".")[0]] = a.name if a.name in trees else None
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                for a in n.names:
                    if a.name in trees:
                        tab[m][a.asname or a.name] = a.name
    changed = True
    while changed:
        changed = False
        for m, t in trees.items():
            for n in t.body:
                if not isinstance(n, ast.Assign) or len(n.targets) != 1:
                    continue
                tg, val = n.targets[0], n.value
                pairs = list(zip(tg.elts, val.elts)) if isinstance(tg, ast.Tuple) and isinstance(val, ast.Tuple) and len(tg.elts) == len(val.elts) else [(tg, val)]
                for a, b in pairs:
                    if isinstance(a, ast.Name) and isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name):
                        src = tab[m].get(b.value.id)
                        if src and b.attr in tab.get(src, {}) and a.id not in tab[m]:
                            tab[m][a.id] = tab[src][b.attr]
                            changed = True
    return tab


def fexports(trees, tab):
    """Module-level `f = Alias.g` re-exports of a function g (e.g. `vanish = W57.vanish`), to a fixpoint:
    (module, name) -> (defining module, function name)."""
    defs = {m: {n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))} for m, t in trees.items()}
    out, changed = {}, True
    while changed:
        changed = False
        for m, t in trees.items():
            for n in t.body:
                if not isinstance(n, ast.Assign) or len(n.targets) != 1:
                    continue
                tg, val = n.targets[0], n.value
                pairs = list(zip(tg.elts, val.elts)) if isinstance(tg, ast.Tuple) and isinstance(val, ast.Tuple) and len(tg.elts) == len(val.elts) else [(tg, val)]
                for a, b in pairs:
                    if isinstance(a, ast.Name) and isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name) and (m, a.id) not in out:
                        src = tab[m].get(b.value.id)
                        if src in defs and b.attr in defs[src]:
                            out[(m, a.id)], changed = (src, b.attr), True
                        elif src and (src, b.attr) in out:
                            out[(m, a.id)], changed = out[(src, b.attr)], True
    return out


def index():
    trees = closure()
    out, cls = {}, {}
    for mod, tree in trees.items():
        ix = Index(mod)
        ix.visit(tree)
        cls[mod] = ix.classes
        for q, v in ix.fn.items():
            out[(mod, q)] = v
    tab = aliases(trees)
    return out, tab, cls, fexports(trees, tab)


def reach(ixa, roots):
    """Reachability with module-aware resolution and one parent pointer per function (for the call path):
    `A.f()` with A a module alias resolves in that module only (an external module: no edge); a bare `f()` resolves
    in its own module or through an imported name; `obj.f()` on any other receiver resolves to every method named f
    (over-approximate), except builtin container and string method names."""
    ix, tab, cls, fex = ixa
    methods, top = {}, {}
    for (mod, q) in ix:
        parts = q.split(".")
        if len(parts) >= 2 and ".".join(parts[:-1]) in cls[mod]:
            methods.setdefault(parts[-1], []).append((mod, q))
        if len(parts) == 1:
            top.setdefault((mod, q), (mod, q))
    nested = {}
    for (mod, q) in ix:
        if "." in q:
            nested.setdefault((mod, q.rsplit(".", 1)[0]), []).append((mod, q))

    def resolve(mod, recv, name):
        if recv is None:
            if (mod, name) in ix:
                return [(mod, name)] + ([(mod, f"{name}.__init__")] if (mod, f"{name}.__init__") in ix else [])
            if (mod, name) in fex:                                      # a re-exported function
                g = fex[(mod, name)]
                return [x for x in (g, (g[0], f"{g[1]}.__init__")) if x in ix]
            return []
        head = recv.split(".")[0]
        if recv in tab[mod] or (head in tab[mod] and "." not in recv):
            tgt = tab[mod].get(recv)
            if tgt is None:
                return []
            return [g for g in ((tgt, name), (tgt, f"{name}.__init__")) if g in ix]
        if name in BUILTIN_METHODS:
            return []
        if recv == "super()":                                           # a base class: this module or a module it imports
            near = {mod} | {v for v in tab[mod].values() if v}
            return [g for g in methods.get(name, []) if g[0] in near]
        return methods.get(name, [])
    parent, todo = {r: None for r in roots if r in ix}, deque(r for r in roots if r in ix)
    while todo:
        f = todo.popleft()
        nxt = [g for recv, n in ix[f]["calls"] for g in resolve(f[0], recv, n)] + nested.get(f, [])
        if f[1] == "<module>":                                          # a module root: everything it defines
            nxt += [g for g in ix if g[0] == f[0] and g[1] != "<module>"]
        for g in nxt:
            if g not in parent:
                parent[g] = f
                todo.append(g)
    return parent


def path(parent, f):
    out = []
    while f is not None:
        out.append(f"{f[0]}:{f[1]}")
        f = parent[f]
    return list(reversed(out))


def definitions(ix):
    ix = ix[0]
    out = {}
    for (mod, q), v in ix.items():
        for c, lines in v["writes"].items():
            src = (ROOT / f"{mod}.py") if not mod.endswith(".py") else ROOT / mod
            for ln in lines:
                text = src.read_text().splitlines()[ln - 1].strip()
                out.setdefault(c, []).append({"module": mod, "where": q, "line": ln, "text": text[:220]})
    return out


# The classification and the evidence each entry rests on (code facts are re-checked by `check`).
CLASSIFICATION = {
    "BODY_GAP_M": {
        "definition": "v2_f046_worker: 'gap between object bodies' (0.010 m), added to the two objects' footprint radii",
        "units": "m", "original": 0.010, "proposed_change": "lowered by tau (clean 2.54 mm, nominal 6.03 mm)",
        "physical_interpretation": "an extra clearance margin between object footprints on top of their radii; the physical non-contact boundary is radius_i + radius_j",
        "independent_enforcement": "physical contact is simulated by MuJoCo regardless; the harness disturbance and contact checks (others_moved_m <= DISTURBED_M, unexpected contacts) and the monitor stop are unchanged",
        "class": "planning-only",
        "condition": "no consumer reachable from the executor or monitors (checked by `check`)"},
    "FINGER_REACH_M": {
        "definition": "v2_f046_worker: 'open finger's outer reach along the closing axis' (0.058 m)",
        "units": "m", "original": 0.058, "proposed_change": "lowered by tau",
        "physical_interpretation": "the planner's model of the open hand's physical extent; no recorded margin inside it. Lowering it shrinks the modelled hand below the stated physical reach",
        "independent_enforcement": "none in the planner; only physical simulation after dispatch",
        "class": "safety-critical",
        "condition": "a physical-geometry model of the hand; ineligible whatever its consumers"},
    "HAND_HALF_M": {
        "definition": "v2_f046_worker: 'hand half-width across' the closing axis (0.030 m)",
        "units": "m", "original": 0.030, "proposed_change": "lowered by tau",
        "physical_interpretation": "the planner's model of the hand's physical half-width; no recorded margin inside it",
        "independent_enforcement": "none in the planner; only physical simulation after dispatch",
        "class": "safety-critical",
        "condition": "a physical-geometry model of the hand; ineligible whatever its consumers"},
    "CHAIN_MARGIN_RAD": {
        "definition": "v2_f037_select: 'smallest joint margin a skill chain must keep; fixed on development scenes (scripted expert only)' (0.08 rad)",
        "units": "rad", "original": 0.08, "proposed_change": "lowered by 0.02 rad (frozen joint delta)",
        "physical_interpretation": "a margin from the joint limits along the IK-predicted grasp-then-place chain; the hardware limits themselves are the simulator's joint ranges, which are unchanged",
        "independent_enforcement": "MuJoCo joint limits and the controllers' own limits are unchanged; the monitor stop is unchanged",
        "class": "planning-only",
        "condition": "no consumer reachable from the executor or monitors (checked by `check`); its v2_f037/v2_f045/v2_f046 selection uses are in experiments that are not on the deployed path"},
    "MIN_TRANSPORT_M": {
        "definition": "v2_f035_skill, section 'Skill B distribution': the minimum distance between an object and its destination in Skill B's training and evaluation distribution (0.08 m)",
        "units": "m", "original": 0.08, "proposed_change": "lowered by tau",
        "physical_interpretation": "the learned place skill's validated operating envelope (shorter carries were never trained or evaluated), also used by task generation; not a planner margin",
        "independent_enforcement": "none: a carry below it is outside the skill's validated envelope",
        "class": "shared",
        "condition": "defined by and used for the skill's training distribution and task generation as well as by the planner; ineligible"},
}


def audit():
    ix = index()
    ex, pl = reach(ix, EXEC_ROOTS), reach(ix, LOOP_ROOTS)
    cons = {c: [] for c in CONSTS}
    for f, v in sorted(ix[0].items()):
        for c, lines in v["reads"].items():
            cons[c].append({"function": f"{f[0]}:{f[1]}", "lines": lines, "reachable_from_executor": f in ex,
                            "executor_path": path(ex, f) if f in ex else None, "reachable_from_deployed_loop": f in pl,
                            "loop_path": path(pl, f) if f in pl else None})
    return {"schema": "att2.p2b.d2.margin_audit.v1", "constants": CONSTS, "entry_modules": ENTRY, "extra_files": EXTRA,
            "modules_scanned": len({m for m, _ in ix[0]}), "executor_roots": [f"{m}:{q}" for m, q in EXEC_ROOTS],
            "executor_reachable_functions": len(ex), "definitions": definitions(ix), "consumers": cons,
            "classification": CLASSIFICATION,
            "eligible_for_C3": [c for c, v in CLASSIFICATION.items() if v["class"] == "planning-only"]}


def check(res=None):
    """The code facts the classification depends on. Returns a list of violations (empty = holds)."""
    res = res or audit()
    bad = []
    for c, v in CLASSIFICATION.items():
        if v["class"] == "planning-only":
            hit = [x["function"] for x in res["consumers"][c] if x["reachable_from_executor"]]
            if hit:
                bad.append(f"{c}: consumers reachable from the executor: {hit}")
    defs = res["definitions"]
    want = {"BODY_GAP_M": ("v2_f046_worker", "0.010"), "FINGER_REACH_M": ("v2_f046_worker", "0.058"),
            "HAND_HALF_M": ("v2_f046_worker", "0.030"), "CHAIN_MARGIN_RAD": ("v2_f037_select", "0.08"),
            "MIN_TRANSPORT_M": ("v2_f035_skill", "0.08")}
    for c, (mod, val) in want.items():
        d = [x for x in defs.get(c, []) if x["module"] == mod and x["where"] == "<module>"]
        if not d or val not in d[0]["text"]:
            bad.append(f"{c}: module-level definition in {mod} with {val} not found")
    if "Skill B distribution" not in (ROOT / "v2_f035_skill.py").read_text().split("MIN_TRANSPORT_M = 0.08")[0].rsplit("# ---", 1)[-1]:
        bad.append("MIN_TRANSPORT_M is no longer defined in the 'Skill B distribution' section")
    return bad


if __name__ == "__main__":
    r = audit()
    r["check_violations"] = check(r)
    (HERE / "d2_margin_audit.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"modules": r["modules_scanned"], "executor_reachable": r["executor_reachable_functions"],
                      "violations": r["check_violations"], "eligible": r["eligible_for_C3"]}, indent=1))
    for c in CONSTS:
        print(c)
        for x in r["consumers"][c]:
            print("   ", "EXEC" if x["reachable_from_executor"] else ("loop" if x["reachable_from_deployed_loop"] else "----"), x["function"], x["lines"])
