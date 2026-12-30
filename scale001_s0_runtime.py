#!/usr/bin/env python3
"""SCALE001-M3-P2-S0 end-to-end runtime feasibility of a geometry + semantic-identity provider (policy-venv; CPU).

  python scale001_s0_runtime.py probes                 write the latency-probe providers (v4 verbatim + identity calls)
  python scale001_s0_runtime.py latency <n_items>      cold start + steady-state total provider latency, 3 variants

The sandbox is the unchanged M3 sandbox with the S0 child (scale001_s0_cap_child.py: the M3 child + one RPC) and the
semantic_identity.IdentityService handler. Each item is executed exactly as the P2 runner does (fresh module and
instance per image), with `score_object_identity` injected as a module global of the provider (the proposed
dependency-injection point). Latency = host wall clock of the item's cell: loading the image, executing the module,
v4's geometry, crop extraction, preprocessing and ResNet-18 inference in the host, RPC serialisation and the result.
The probes return v4's output UNCHANGED: they measure cost, they are not detectors."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_m3_runtime as RT  # noqa: E402
import scale001_p2_runner as RU  # noqa: E402
import scale001_p2_scorer as S  # noqa: E402
import semantic_identity as SI  # noqa: E402

from robot_agent import code_sandbox as CS  # noqa: E402

CHILD = ROOT / "scale001_s0_cap_child.py"
V4 = ROOT / "docs/scale001/p2/session/selected.py"
PROBES = ROOT / "docs/scale001/s0/probes"
OUT = S.OUT / "s0"
_INJECT_OLD = '''    g = {"__name__": "__provider__", "__builtins__": __builtins__}
    exec(_D["code"], g)                                   # fresh module and instance for every item: stateless'''
_INJECT_NEW = '''    g = {"__name__": "__provider__", "__builtins__": __builtins__, "score_object_identity": score_object_identity}
    exec(_D["code"], g)                                   # fresh module and instance for every item: stateless'''
assert _INJECT_OLD in RU.PRELUDE
PRELUDE = RU.PRELUDE.replace(_INJECT_OLD, _INJECT_NEW)

PROBE_TAIL = '''

# ---- S0 LATENCY PROBE (appended; everything above is P2 v4 verbatim). Returns v4's output UNCHANGED. ----
_V4 = ObjectDetector


class ObjectDetector(_V4):
    CAPABILITIES = dict(_V4.CAPABILITIES)
    N_REGIONS = {n}

    def detect(self, observation, query):
        out = _V4.detect(self, observation, query)
        if out.get("status") == "detected":
            x0, y0, x1, y1 = out["bbox"]
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                r = score_object_identity([[x0, y0, x1, y1]] * self.N_REGIONS, "mug")
                out["note"] = "probe identity %.4f" % r[0]["score"]
        return out
'''


def open_sandbox(binds, handler, limits=None):
    orig, orig_sp = CS._bwrap_argv, CS.subprocess
    CS._bwrap_argv, CS.subprocess = RT._argv_factory(binds), RT._CleanEnvSubprocess
    try:
        return CS.Sandbox(handler=handler, limits={**RT.LIMITS, "max_rpcs": 1_000_000, **(limits or {})}, child=CHILD)
    finally:
        CS._bwrap_argv, CS.subprocess = orig, orig_sp


def write_probes():
    PROBES.mkdir(parents=True, exist_ok=True)
    src = V4.read_text()
    for n in (1, 4):
        (PROBES / f"probe_{n}.py").write_text(src + PROBE_TAIL.format(n=n))
    (PROBES / "README.md").write_text("Latency probes: P2 v4 (sha256 83a41836...) verbatim + an appended wrapper that calls score_object_identity on v4's own box "
                                      "1 or 4 times per image and returns v4's output unchanged. Not detectors; not candidates.\n")


class Runner:
    def __init__(self, provider, part, service):
        self.provider, self.service = Path(provider).resolve(), service
        self.roots = {coll: inp for _, coll, inp, _ in S.roots(part)}
        binds = [(self.provider.parent, "/cap")] + [(inp, f"/src/{coll}") for coll, inp in self.roots.items()]
        self.sb = open_sandbox(binds, service.handler, {"cell_timeout_s": 10.0})
        r = self.sb.run_cell(PRELUDE)
        assert not r["error"], r["error"][-300:]
        res, err, _, _ = RT._cell(self.sb, f"print({RT.SENT!r} + _j.dumps(p2_load('/cap/{self.provider.name}')))")
        assert not err, err[-400:]

    def item(self, iid):
        src, coll, ep, step = iid.split("/")
        self.service.begin(np.load(self.roots[coll] / ep / f"{step}.npz")["rgb_head_camera"])
        t = time.perf_counter()
        res, err, _, wall = RT._cell(self.sb, f"print({RT.SENT!r} + _j.dumps(p2_item('/src/{coll}/{ep}/{step}.npz', 'raw', 0, {RU.QUERY!r})))")
        total = time.perf_counter() - t
        acct = self.service.end()
        return {"item": iid, "cell_wall_s": round(wall, 5), "host_total_s": round(total, 5), "error": (err or "").strip().splitlines()[-1:] or None, "result": res, "identity": acct}

    def close(self):
        rss = RU.tree_hwm_kb(self.sb.proc.pid)
        self.sb.close()
        return rss


def latency(n):
    write_probes()
    ids = sorted(S.items("acquisition"), key=lambda i: hashlib.sha256(f"scale001-s0|latency|{i}".encode()).hexdigest())[:int(n)]
    t0 = time.perf_counter()
    scorer = SI.IdentityScorer()
    load_s = time.perf_counter() - t0
    out = {"items": len(ids), "model_load_s": round(load_s, 3), "variants": {}}
    for name, prov in (("v4_alone", V4), ("v4_plus_1_region", PROBES / "probe_1.py"), ("v4_plus_4_regions", PROBES / "probe_4.py")):
        svc = SI.IdentityService(scorer)
        t = time.perf_counter()
        rn = Runner(prov, "acquisition", svc)
        open_s = time.perf_counter() - t
        recs = [rn.item(i) for i in ids]
        rss = rn.close()
        w = np.array([r["cell_wall_s"] for r in recs])
        sem = np.array([r["identity"]["seconds"] for r in recs if r["identity"]["calls"]])
        out["variants"][name] = {"sandbox_open_and_load_s": round(open_s, 3), "first_item_s": round(float(w[0]), 4), "steady_p50_s": round(float(np.median(w[1:])), 4),
                                 "steady_p95_s": round(float(np.percentile(w[1:], 95)), 4), "max_s": round(float(w.max()), 4), "errors": sum(bool(r["error"]) for r in recs),
                                 "items_with_identity_calls": int(len(sem)), "host_inference_p50_s": round(float(np.median(sem)), 4) if len(sem) else None,
                                 "host_inference_p95_s": round(float(np.percentile(sem, 95)), 4) if len(sem) else None, "sandbox_peak_rss_mb": round(rss / 1024, 1)}
    out["host_peak_rss_mb_incl_model"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    out["cold_start_s_model_plus_sandbox_plus_first_item"] = round(load_s + out["variants"]["v4_plus_4_regions"]["sandbox_open_and_load_s"] + out["variants"]["v4_plus_4_regions"]["first_item_s"], 3)
    (ROOT / "docs/scale001/s0/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs/scale001/s0/results/latency.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["probes"]:
        write_probes()
    elif len(a) == 2 and a[0] == "latency":
        latency(a[1])
    else:
        sys.exit(__doc__)
