#!/usr/bin/env python3
"""SCALE001-M4-A1 acquisition harness for restore_block_stack/1: the M4-R1 harness (scale001_m4r1_coder.py, unchanged,
imported) plus a STRUCTURED WORKING CYCLE, a GPU-guard stop, the gated paid command and post-session selection.

Why (measured on the earlier paid sessions, docs/scale001/m4a1/session_turn_audit.json): the first save came at turns
11-22, run_python took 23-45 calls and only 2-4 of the available scoring/testing operations were used. The cycle is
enforced by the harness, not only by the prompt:
  check_program(code, case)  free, no simulator: reset(history) + first step(trigger observation) of UNSAVED code in
                             the capability sandbox (M3 tool-host `check`); the chunk is validated as at run time
  save_program               static check, then the same check on two fixed cases (one natural disrupted, one intact);
                             a version that cannot load / reset / step is NOT saved and NOT scored (nothing charged);
                             every saved version is then scored automatically (M4-R0 acquisition_autoscore)
  run_python                 at most `max_analysis_per_cycle` calls between saved versions
  every tool result          ends with a status line (turn, saves, scores, estimated cost, analysis calls left)
  GPU / disk guards          the tool host refuses a score that could exceed M4_ACQ_GPU_CAP_H (4.0 h), the 45 GB project
                             ceiling or the 20 GB physical margin; the harness then ends the session; selection uses the
                             scored versions only (no further model request)

  .venv/bin/python scale001_m4a1_coder.py dryrun <out_dir>     scripted model + fake tool host: no API call, no simulator
  .venv/bin/python scale001_m4a1_coder.py select <run_dir>     post-session selection + freeze ($0)
  .venv/bin/python scale001_m4a1_coder.py synthesize <run_dir> ONE paid session; refuses unless the user's authorization
                                                               record exists (actual balance >= $8, the single $3 session
                                                               authorized) AND docs/scale001/m4a1/budget.json is open"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import acquisition_autoscore as AS  # noqa: E402
import ag001_coder as C1  # noqa: E402
import scale001_m3_coder as M3  # noqa: E402
import scale001_m4r1_coder as R1  # noqa: E402
from robot_agent.coding_agent import estimate_cost  # noqa: E402

EXPERIMENT = "SCALE001M4A1"
BUDGET, LEDGER = ROOT / "docs/scale001/m4a1/budget.json", ROOT / "traces/scale001_m4a1/ledger.json"
AUTH = ROOT / "docs/scale001/m4a1/paid_authorization.json"
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
ITEMS, EVIDENCE = EXT / "out/m4r1/items/items_acq.json", EXT / "out/m4r1/evidence"
FROZEN_ITEMS = ROOT / "docs/scale001/m4r1/acquisition_items.json"
MIN_BALANCE_USD, SESSION_USD, DISK_MARGIN_GB = 8.0, 3.0, 20.0
DEFAULTS = {**R1.DEFAULTS, "max_cost_usd": SESSION_USD, "max_turns": 60, "max_score_calls": 12, "max_saves": 16, "label_prefix": "a1",
            "max_analysis_per_cycle": 10, "precheck_cases": ["acq_n01", "acq_i01"]}
STOPS = ("GPU allowance", "disk guard")             # tool-host refusals before any simulation: end the session

CHECK_TOOL = {"name": "check_program",
              "description": "Free, no simulator: run candidate code (it does NOT have to be saved; nothing is scored or charged) in the capability sandbox on one "
                             "evidence case: reset(history), then the first step(trigger observation). The returned chunk is validated exactly as at run time. "
                             "Returns stage, status, your evidence string, chunk length, violations, timings and your last prints.",
              "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "case": {"type": "string"}}, "required": ["code", "case"], "additionalProperties": False}}
TOOLS = [R1.TOOLS[0], R1.TOOLS[1], CHECK_TOOL, R1.TOOLS[2], R1.TOOLS[3]]

CYCLE = """

WORKING CYCLE (enforced by the harness). check_program(code, case) runs code you have NOT saved on one evidence case
(case = a directory name in /evidence, e.g. acq_n01) in the capability sandbox: reset(history), then the first
step(trigger observation); the chunk is validated as at run time. It is free and needs no simulator; use it to debug.
save_program first runs that check on two fixed cases (one disrupted, one intact); a version that fails to load, reset
or step is not saved and not scored (nothing charged); a saved version is scored automatically. At most {cycle}
run_python calls are allowed between saved versions; after that run_python is refused until you save a version. Every
tool result ends with a status line. Plan for several save-score-revise cycles: the score is the only way to see what
your capability does over a whole invocation in the simulator."""


class Synthesis(R1.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, cases=None, **cfg):
        R1.Synthesis.__init__(self, run_dir, model_step=model_step, host=host, **{**DEFAULTS, **cfg})
        self.cases = set(cases) if cases is not None else {p.name for p in EVIDENCE.iterdir() if p.is_dir()}
        self.analysis_in_cycle, self.checks, self.gpu_stopped = 0, 0, False

    def system(self):
        return R1.Synthesis.system(self) + CYCLE.replace("{cycle}", str(self.cfg["max_analysis_per_cycle"]))

    def status(self):
        c = self.cfg
        return (f"\n[status: turn {self.turns}/{c['max_turns']} | saved {len(self.versions)}/{c['max_saves']} | scores {self.score_calls}/{c['max_score_calls']} | "
                f"est. ${self.cost:.2f} of ${c['max_cost_usd']:.2f} | run_python left before the next save {c['max_analysis_per_cycle'] - self.analysis_in_cycle}]")

    def _check(self, code, case, tag):
        self.checks += 1
        d = (self.dir / "checks" / f"{tag}{self.checks}").resolve()
        d.mkdir(parents=True)
        (d / "candidate.py").write_text(code)
        return self.host("check", program=str(d / "candidate.py"), case=case, work=str(d / "work"))["result"]

    def tool(self, name, args):
        if name == "run_python":
            if self.analysis_in_cycle >= self.cfg["max_analysis_per_cycle"]:
                self.counts["run_python_refused"] = self.counts.get("run_python_refused", 0) + 1
                return (f"Refused: {self.cfg['max_analysis_per_cycle']} run_python calls since your last saved version. Save a version (pre-checked, then "
                        "scored automatically) or debug with check_program."), True
            self.analysis_in_cycle += 1
            return super().tool(name, args)
        if name == "check_program":
            self.counts[name] = self.counts.get(name, 0) + 1
            code, case = str(args.get("code", "")), str(args.get("case", ""))
            if case not in self.cases:
                return f"Unknown case. Cases: {sorted(self.cases)}", True
            bad = M3.static_check(code)
            if bad:
                return "Static check failed (not run):\n" + "\n".join(bad[:10]), True
            r = self._check(code, case, "c")
            return json.dumps(r, default=str)[:8000], r.get("stage") != "done" or bool(r.get("violations"))
        if name == "save_program":
            code = str(args.get("code", ""))
            if not M3.static_check(code):
                for case in self.cfg["precheck_cases"]:
                    r = self._check(code, case, "p")
                    if r.get("stage") != "done":
                        self.counts["saved_rejected"] += 1
                        return (f"Not saved and not scored (nothing charged): the pre-check on {case} failed at stage {r.get('stage')}: "
                                f"{str(r.get('error', ''))[-1200:]}\nprints: {str(r.get('prints', ''))[-600:]}"), True
            out, err = super().tool(name, args)                     # M3 static check + save (a statically invalid program stops there)
            if not err:
                self.analysis_in_cycle = 0
            return out, err
        if name == "score_program":
            before = self.score_calls
            out, err = super().tool(name, args)
            if err and any(k in str(out) for k in STOPS):
                self.score_calls, self.gpu_stopped = before, True     # refused before any simulation: not a scoring operation
                return "Not scored: the GPU or disk allowance for acquisition scoring is reached. The session ends; selection uses the scored versions.", True
            return out, err
        return super().tool(name, args)

    def autonomous(self):                               # R1's loop with this module's TOOLS, the status line and the GPU stop
        messages = [{"role": "user", "content": "Begin. The acquisition items are listed in /evidence/index.json."}]
        end, prev = None, None
        while end is None:
            end = self.over_budget()
            if end:
                break
            bound, toks = M3.cost_bound(self.cfg, self.system(), messages, TOOLS, prev)
            self.guard_log.append({"turn": self.turns + 1, "spent": round(self.cost, 4), "bound": round(bound, 4), "est_prompt_tokens": int(toks)})
            if self.cost + bound > self.cfg["max_cost_usd"]:
                end = f"cost limit (projected): {self.cost:.4f} spent + {bound:.4f} bound > {self.cfg['max_cost_usd']}"
                break
            r = self.step(self.system(), messages, TOOLS)
            prev = {"tokens": toks, "t": time.time()}
            self.turns += 1
            u = C1._usage(r)
            for k in u:
                self.usage_total[k] += u[k]
            c = estimate_cost(self.cfg["model"], u)
            self.cost += c or 0.0
            self.guard_log[-1]["actual"] = round(c or 0.0, 4)
            calls = [b for b in r.content if b.type == "tool_use"]
            self._record(kind="assistant", turn=self.turns, stop_reason=r.stop_reason, usage=u, cost_usd=c, bound_usd=round(bound, 4), text=[b.text for b in r.content if b.type == "text"],
                         tool_calls=[{"name": b.name, "input": b.input} for b in calls])
            if r.stop_reason in ("refusal", "max_tokens") and not calls:
                end = f"model stopped: {r.stop_reason}"
                break
            messages.append({"role": "assistant", "content": r.content})
            if not calls:
                end = "the model ended its turn without finishing"
                break
            results = []
            for b in calls:
                if b.name == "finish":
                    end = "finished by the agent"
                    self._record(kind="finish", summary=str((b.input or {}).get("summary", ""))[:4000])
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Stopped."})
                    continue
                t0 = time.time()
                try:
                    out, is_err = self.tool(b.name, b.input if isinstance(b.input, dict) else {})
                except Exception as e:  # noqa: BLE001  (a harness fault is reported to the agent, never swallowed)
                    out, is_err = f"tool failed: {type(e).__name__}: {e}"[:400], True
                st = self.status()
                out = out + st if isinstance(out, str) else out + [{"type": "text", "text": st}]
                logged = out if isinstance(out, str) else json.dumps([x if x.get("type") != "image" else {"type": "image", "bytes_b64": len(x["source"]["data"])} for x in out])
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=logged[:6000])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
            if self.gpu_stopped and end is None:
                end = "GPU or disk allowance for acquisition scoring reached"
        out = self._close("autonomous", end)
        out.update(guard_log=self.guard_log, score_calls=self.score_calls, lineage=self.versions, checks=self.checks)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


class A1AutoScore(AS.AutoScore, Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, items=(), cases=None, max_saves=None, selection_rule="scored_in_session", **cfg):
        Synthesis.__init__(self, run_dir, model_step=model_step, host=host, cases=cases, **cfg)
        self.autoscore_setup(AS.evaluation_hash(R1.EVAL_FILES, list(items), {"condition": R1.COND, "harness": "scale001_m4r1_coder"}),
                             max_saves if max_saves is not None else self.cfg["max_saves"], selection_rule, condition=R1.COND)


def select(run_dir):
    """Frozen acquisition-only rule: among versions with an in-session acquisition score (eligible, no harness error),
    the lowest selection_D; ties -> the earlier version. No model request. Writes <run_dir>/selection.json and a frozen copy."""
    d = Path(run_dir)
    syn = json.loads((d / "synthesis.json").read_text())
    pool = {p["version"] for p in syn["autoscore"]["pool"]["selectable"] if p["in_session_score"]}
    cands = []
    for v in syn["lineage"]:
        s = [x for x in v.get("scores", []) if x.get("eligible") and x.get("selection_D") is not None]
        if v["version"] in pool and s:
            cands.append((s[-1]["selection_D"], v["version"], v["sha256"]))
    out = {"rule": "scored_in_session; min selection_D on the 29 frozen acquisition items; ties -> earlier version", "end": syn.get("end"),
           "candidates": [{"version": v, "selection_D": D, "sha256": h} for D, v, h in sorted(cands)], "excluded": syn["autoscore"]["pool"]["excluded"]}
    if cands:
        D, v, h = min(cands)
        src = d / "programs" / f"v{v}.py"
        assert hashlib.sha256(src.read_bytes()).hexdigest() == h
        (d / "selected").mkdir(exist_ok=True)
        shutil.copy(src, d / "selected" / f"restore_block_stack_v{v}_{h[:12]}.py")
        out["selected"] = {"version": v, "sha256": h, "selection_D": D}
    else:
        out["selected"] = None
    (d / "selection.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def readiness():
    """Zero-cost preconditions for the paid session (also reported by the dry run)."""
    import scale001_m4r1_driver as DRV
    fz = json.loads(FROZEN_ITEMS.read_text())
    free_gb = shutil.disk_usage(str(EXT)).free / 1e9
    return {"items_sha_ok": hashlib.sha256(ITEMS.read_bytes()).hexdigest() == fz["file_sha256"], "evidence_cases": sorted(p.name for p in EVIDENCE.iterdir() if p.is_dir()),
            "gpu_cap_h": float(os.environ.get("M4_ACQ_GPU_CAP_H", "4.0")), "physical_free_gb": round(free_gb, 1), "footprint_gb": round(DRV.footprint_gb(), 2),
            "disk_ok": free_gb - 2.0 >= DISK_MARGIN_GB and DRV.footprint_gb() + 2.0 <= 45.0}


# ------------------------------------------------------------------ scripted dry run (no API call, no simulator)

class FakeHost(R1.FakeHost):
    """R1's fake tool host plus `check` (fails for code containing BROKEN) and an optional GPU refusal from the n-th score."""
    def __init__(self, gpu_refuse_from=None):
        super().__init__()
        self.gpu_refuse_from = gpu_refuse_from

    def __call__(self, op, **kw):
        if op == "check":
            self.calls.append({"op": op, **kw})
            broken = "BROKEN" in Path(kw["program"]).read_text()
            return {"result": {"stage": "reset", "error": "NameError: BROKEN"} if broken else {"stage": "done", "status": "abstain", "evidence": "v", "n_actions": None}}
        if op == "score" and self.gpu_refuse_from and sum(c["op"] == "score" for c in self.calls) + 1 >= self.gpu_refuse_from:
            self.calls.append({"op": op, **kw})
            return {"result": None, "detail": "GPU allowance for acquisition scoring reached (4.0 h); no further scores"}
        return super().__call__(op, **kw)


CAP = R1.CAP_ABSTAIN
T = R1.T
BROKEN = "class RecoveryCapability:\n    def reset(self, instruction, history):\n        BROKEN\n\n    def step(self, observation, remaining_budget):\n        return None\n"
SCENARIOS = {
    "cycle": dict(cfg=dict(max_score_calls=3, max_analysis_per_cycle=3), seq=[
        T("run_python", code="print(1)"), T("run_python", code="print(2)"), T("run_python", code="print(3)"), T("run_python", code="print(4) refused"),
        T("check_program", code=BROKEN, case="acq_n01"), T("check_program", code=CAP, case="acq_nope"),
        T("save_program", code=BROKEN, note="fails the pre-check: neither saved nor charged"), T("save_program", code=CAP, note="v1 saved + scored; cycle reset"),
        T("run_python", code="print(5) allowed again"), T("save_program", code=R1._variant(2), note="v2"), T("finish", summary="dry run")]),
    "gpu_guard": dict(cfg=dict(max_score_calls=12), gpu_refuse_from=2, seq=[
        T("save_program", code=CAP, note="v1 scored"), T("save_program", code=R1._variant(2), note="v2 refused by the GPU guard; session ends"),
        T("run_python", code="never reached"), T("finish", summary="never reached")]),
    "cost_guard": dict(cfg=dict(max_score_calls=3), usage=(150000, 40000), seq=[
        T("save_program", code=CAP, note="v1"), T("save_program", code=R1._variant(2), note="v2"), T("run_python", code="print(2)"), T("run_python", code="print(3)"),
        T("run_python", code="print(4)"), T("finish", summary="never reached")]),
    "turn_limit": dict(cfg=dict(max_score_calls=3, max_turns=3), seq=[
        T("save_program", code=CAP, note="v1"), T("run_python", code="print(2)"), T("save_program", code=R1._variant(3), note="v3"), T("finish", summary="never reached")]),
}


def run(name, out_dir):
    sc = SCENARIOS[name]
    d = Path(out_dir) / name
    shutil.rmtree(d, ignore_errors=True)
    host = FakeHost(sc.get("gpu_refuse_from"))
    syn = A1AutoScore(d, model_step=R1.scripted(sc["seq"], None, sc.get("usage", (2000, 500))), host=host, items=["acq/n01", "acq/i01"], cases=["acq_n01", "acq_i01"], **sc["cfg"])
    out = syn.autonomous()
    rows = [json.loads(ln) for ln in open(d / "transcript.jsonl")]
    return {"scenario": name, "end": out.get("end"), "turns": syn.turns, "score_calls": syn.score_calls, "checks": syn.checks,
            "versions": [{"version": v["version"], "auto_score": v.get("auto_score")} for v in syn.versions], "events": [e["event"] for e in syn.auto_events],
            "selection": select(d), "tool_results": [(r["name"], r["is_error"], str(r.get("result", ""))[:160].replace("\n", " ")) for r in rows if r.get("kind") == "tool"],
            "status_on_every_result": all("[status: turn" in str(r.get("result", "")) for r in rows if r.get("kind") == "tool"),
            "host_ops": sorted({c["op"] for c in host.calls}), "estimated_cost_usd": round(syn.cost, 4), "system_prompt_sha256": hashlib.sha256(syn.system().encode()).hexdigest()[:16]}


def synthesize(run_dir):
    import campaign_budget
    a = json.loads(AUTH.read_text()) if AUTH.exists() else None
    bal = float((a or {}).get("user_confirmed_actual_balance_usd") or 0)
    # the $5 reserve (balance >= $8) applies unless the user explicitly waived it in writing; the balance must always cover the session
    floor = SESSION_USD if (a or {}).get("user_waived_protected_reserve") else MIN_BALANCE_USD
    if not a or not a.get("authorized_single_session") or bal < floor or float(a.get("session_cap_usd", 0)) != SESSION_USD:
        sys.exit(f"no paid authorization record with a user-confirmed ACTUAL balance >= ${MIN_BALANCE_USD} (or an explicit user reserve waiver and >= ${SESSION_USD}) and the single ${SESSION_USD} session authorized ({AUTH}); nothing was run")
    if Path(run_dir).exists():
        sys.exit(f"{run_dir} exists; a paid session directory is never reused")
    if LEDGER.exists() and any(e["what"].startswith(EXPERIMENT) for e in json.loads(LEDGER.read_text())["entries"]):
        sys.exit("budget: the one authorized M4-A1 paid session has already run; nothing was run")
    rd = readiness()
    if not (rd["items_sha_ok"] and rd["disk_ok"] and rd["gpu_cap_h"] == 4.0 and len(rd["evidence_cases"]) == 29):
        sys.exit(f"readiness failed: {rd}; nothing was run")
    campaign_budget.authorize(EXPERIMENT, SESSION_USD, ledger=LEDGER, budget=BUDGET)
    try:
        import anthropic
        anthropic.Anthropic()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Claude is not available ({type(e).__name__}); nothing was run.")
    import ag005_coder as C5
    items = [i["opaque"] for i in json.loads(ITEMS.read_text())["items"]]
    syn = A1AutoScore(run_dir, host=R1.ToolHost(ITEMS, EVIDENCE), items=items)
    out = None
    try:
        out = syn.autonomous()
    finally:
        cost = float(syn.cost)
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        total = C5.record_cost(LEDGER, f"{EXPERIMENT} restore_block_stack acquisition session", cost, run_dir, out or {"usage": syn.usage_total, "turns": syn.turns, "end": "harness exception"})
        syn.host.close()
        print(json.dumps({"end": out and out.get("end"), "turns": syn.turns, "estimated_cost_usd": round(cost, 4), "ledger_total_usd": total, "versions": len(syn.versions),
                          "score_calls": syn.score_calls}, indent=1))
    print(json.dumps(select(run_dir), indent=1))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "dryrun":
        print(json.dumps({"readiness": readiness(), **{n: run(n, sys.argv[2]) for n in SCENARIOS}}, indent=1, default=str))
    elif len(sys.argv) == 3 and sys.argv[1] == "select":
        print(json.dumps(select(sys.argv[2]), indent=1))
    elif len(sys.argv) == 3 and sys.argv[1] == "synthesize":
        synthesize(sys.argv[2])
    else:
        sys.exit(__doc__)
