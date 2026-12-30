#!/usr/bin/env python3
"""SCALE001-M3-P1-R1 repair session: Claude repairs the rejected P1 provider (cap_b08ea4845d47, lineage version 3) in
the same lineage. Reuses the P1 coder (scale001_p1_coder.py, unchanged): same sandbox, static check, cost guard and
loop; R1 changes only the budget/ledger, the task text (frozen repair request), the lineage start (inherited v3 is
version 3; repaired versions are 4, 5, ...), the diagnostics tools and a budget status line on every tool result.

  .venv/bin/python scale001_r1_coder.py synthesize <run_dir>       ONE paid repair session (R1 budget file and ledger)
  .venv/bin/python scale001_r1_coder.py dryrun <run_dir>           scripted model, no API call, every tool exercised
  .venv/bin/python scale001_r1_coder.py task                       print the frozen repair request (system text)

Tools: run_python, save_program, check_program, score_program (P1 feedback + R1 diagnostics), sequence (one acquisition
episode, causally ordered, from the last score run), catalogue (acquisition event list), finish."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import ag001_coder as C1  # noqa: E402
import scale001_m3_coder as M3  # noqa: E402
import scale001_p1_coder as P1  # noqa: E402
from robot_agent.coding_agent import estimate_cost  # noqa: E402

BUDGET, LEDGER = ROOT / "docs/scale001/p1r1/budget.json", ROOT / "traces/scale001_p1r1/ledger.json"
EXPERIMENT = "SCALE001P1R1"
PROTO = json.loads((ROOT / "docs/scale001/p1r1/frozen_protocol_r1.json").read_text())
V3 = ROOT / PROTO["inherited"]["program"]
DEFAULTS = {**P1.DEFAULTS, "max_cost_usd": 4.0, "max_turns": 60, "max_score_calls": 12, "max_wall_s": 4 * 3600}
FEEDBACK_CHARS = 14000
BUCKET_RANK = {">=100mm": 3, "<100mm": 2, "<50mm": 1}

REPAIR = """\

=== REPAIR REQUEST (SCALE001-M3-P1-R1) ===
The specification above is the ORIGINAL request of a previous session. That session produced the provider below
(lineage version 3, already loaded: check_program / score_program run it until you save a new version). It was
evaluated on held-out development scenes with the frozen gate and REJECTED:

  held-out development:  visible median 10.45 mm (limit 10), p90 227 mm (limit 25), coverage 1.00, absent abstention 1.00
  acquisition (yours):   visible median 10 mm, p90 47 mm, coverage 1.00, absent abstention 1.00

Your task is to REPAIR it in the same lineage (reuse, modify or replace any part). Failure families found on the
held-out scenes (high-level only; you will never see those scenes):
  A. STALE LOCALIZATION. In one held-out scene the robot put the mug down and the episode went on for about 900 more
     steps (~45 keyframes) with the mug standing in clear view of the head camera, while a gripper repeatedly opened and
     closed without holding it. The provider kept reporting a position 0.2-0.3 m away from the mug as "localized" until
     the episode ended. Held-out episodes run up to 1200 steps (acquisition episodes end by step 460), so long
     post-release periods, empty grasps and re-grasps are much more frequent there. In acquisition the same family
     appears as frozen estimates kept while the mug is hidden or after empty grasps (see catalogue / stale diagnostics),
     and as confident positions after the mug fell off the table.
  B. ERRORS WHILE A GRIPPER IS NEAR OR HOLDING THE MUG. From the approach (a gripper within roughly 10-15 cm, before the
     mug moves) through grasp, lift and transport, errors were typically 30-50 mm on held-out scenes; before the approach
     and after the arm withdrew they were 5-10 mm. Two held-out scenes that consist mostly of manipulation failed the
     tail requirement for this reason alone. The acquisition phase diagnostics show the same pattern.

Repair objectives:
  A. Temporal reliability: never keep reporting a stale position as reliable after release, loss of attachment or
     contradictory visual evidence.
  B. Geometric robustness: better geometric-centre estimates across mug appearances, orientations and partially
     observed geometry, in particular while a gripper occludes or holds the mug.
  C. Uncertainty and abstention: distinguish directly observed estimates from propagated hypotheses (say so in "note"
     and "uncertainty_m"); abstain when no reliable localization can be established. Coverage of VISIBLE mugs must stay
     >= 0.80, so do not abstain indiscriminately.
  D. Sensor robustness: keep or improve behaviour under missing depth, depth noise and edge dropout.

Extra tools: score_program now also returns "r1": errors by manipulation PHASE (untouched, approach, carried, contact,
released, off_table; phases come from evaluation-side labels), per-episode and scene-balanced quantiles, stale runs
(>= 3 consecutive reports > 50 mm that barely move), reacquisition after release events, errors after gripper-state
changes, confident-wrong counts, and uncertainty calibration. sequence(episode, show) returns the causally ordered
keyframes of one acquisition episode from the LAST score run: your output, proprioception, phase, error bucket, flags
(and up to 4 head-camera images with your estimate drawn). catalogue() lists acquisition episodes/steps per event type.
None of these ever gives a true position, offset or direction.

How to work (budget is limited): score the inherited version early, then iterate in short cycles: hypothesis ->
focused change -> save -> score. Prefer executable improvements over long analysis; drop changes that do not help.
Save intermediate versions (every saved version is kept).

SELECTION (frozen; your last version is NOT automatically the result): after the session every saved version
(including version 3) is re-scored locally on the acquisition data with the frozen scorer (rgbd). Eligible versions have
visible coverage >= 0.80, absent abstention >= 0.90, runner errors <= 2 %, no frame errors, p95 latency <= 2 s and no
privileged access. The eligible version with the smallest J = max(median / 10 mm, p90 / 25 mm) is selected, and only if
it beats version 3 by at least 0.05. That version alone is then evaluated once on held-out scenes. A better median with
a worse tail does not win. The held-out scenes contain other scenes and mug instances: prefer general mechanisms over
tuning to these acquisition items.

INHERITED VERSION 3 (also at check/score until you save):
"""

TOOLS = [dict(t) for t in P1.TOOLS if t["name"] != "finish"] + [
    {"name": "sequence", "description": "Causally ordered keyframes of ONE acquisition episode from the LAST score_program run: your output (status, position, frame, uncertainty, note), proprioception (gripper, TCP), visibility, manipulation phase, error bucket, flags (stale_run, gripper_change); optional head-camera images (<= 4 steps) with your estimate drawn. Free (no score call).",
     "input_schema": {"type": "object", "properties": {"episode": {"type": "string"}, "show": {"type": "array", "items": {"type": "integer"}, "maxItems": 4}}, "required": ["episode"], "additionalProperties": False}},
    {"name": "catalogue", "description": "List the acquisition events by type (approach/carry, release events, off-table, mug unobservable, gripper closes without lifting) as episode + step ranges.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {**next(t for t in P1.TOOLS if t["name"] == "finish"), "description": "Stop. Every saved version is kept; the frozen selection rule picks the result."}]
for t in TOOLS:
    if t["name"] == "score_program":
        t["description"] = ("Score the latest saved version (version 3 until you save) on all acquisition items under an input condition. Frozen-scorer aggregates and per-item buckets, "
                            "plus 'r1' failure diagnostics (phases, stale runs, reacquisition, per episode). Counts against the score budget.")


class ToolHost(M3.ToolHost):
    """scale001_r1_toolhost.py in the policy environment, started without any ANTHROPIC* variable."""

    def __init__(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
        self.p = subprocess.Popen([str(M3.POLICY_PY), str(ROOT / "scale001_r1_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def inherited_code():
    code = V3.read_text()
    if hashlib.sha256(code.encode()).hexdigest() != PROTO["inherited"]["sha256"]:
        raise SystemExit("inherited v3 does not match its frozen sha256; nothing was run")
    return code


def task_text(cfg):
    G, F = P1.frozen()["gate"], P1.frozen()
    kw = dict(g_med=G["visible_median_m"], g_p90=G["visible_p90_m"], g_cov=G["visible_coverage"], g_abs=G["absent_abstention"], g_err=G["max_runner_error_rate"], g_lat=G["latency_p95_s"],
              primary=F["primary_condition"], imports=", ".join(P1.ALLOWED), max_score=cfg["max_score_calls"], max_turns=cfg["max_turns"], max_cost=f"{cfg['max_cost_usd']:.2f}")
    base = P1.TASK.replace("Save early and\noften: the last saved version is the result.", "Save early and\noften: every saved version is kept (selection rule below).")
    assert base != P1.TASK, "P1 task text changed; R1 wording replacement failed"
    text = base + REPAIR + inherited_code()
    for k, v in kw.items():
        text = text.replace("{" + k + "}", str(v))
    return text


class Synthesis(P1.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, **cfg):
        super().__init__(run_dir, model_step, host or ToolHost(), **{**DEFAULTS, **cfg})
        code = inherited_code()
        (self.dir / "programs" / "v3.py").write_text(code)
        self.versions.append({"version": 3, "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": "inherited (cap_b08ea4845d47, rejected)", "inherited": True, "at_s": 0.0, "turn": 0,
                              "lines": code.count("\n") + 1, "tests": []})

    def system(self):
        return task_text(self.cfg)

    def status(self):
        return (f"[budget: turn {self.turns}/{self.cfg['max_turns']}, score calls {self.score_calls}/{self.cfg['max_score_calls']}, "
                f"estimated spend ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}; latest version {self.versions[-1]['version']}]")

    def tool(self, name, args):
        if name == "save_program":
            self.counts[name] = self.counts.get(name, 0) + 1
            code = str(args.get("code", ""))
            bad = P1.static_check(code)
            if bad:
                self.counts["saved_rejected"] += 1
                return "Not saved:\n" + "\n".join(bad[:10]), True
            v = self.versions[-1]["version"] + 1
            (self.dir / "programs" / f"v{v}.py").write_text(code)
            self.versions.append({"version": v, "parent": self.versions[-1]["version"], "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": str(args.get("note", ""))[:200],
                                  "at_s": round(time.time() - self.t0, 1), "turn": self.turns, "lines": code.count("\n") + 1, "tests": []})
            return f"Saved as version {v}.", False
        if name == "sequence":
            self.counts[name] = self.counts.get(name, 0) + 1
            r = self.host("sequence", episode=str(args.get("episode", "")), show=[int(s) for s in (args.get("show") or [])][:4])
            if "host_error" in r:
                return r["host_error"], True
            text = json.dumps(r["result"], default=str, separators=(",", ":"))[:FEEDBACK_CHARS]
            return [{"type": "text", "text": text}] + [M3._img(d, "image/jpeg") for d in r.get("images", [])], "error" in r["result"]
        if name == "catalogue":
            self.counts[name] = self.counts.get(name, 0) + 1
            r = self.host("catalogue")
            return json.dumps(r.get("result", r), default=str)[:FEEDBACK_CHARS], "host_error" in r
        if name == "score_program":
            self.counts[name] = self.counts.get(name, 0) + 1
            if self.score_calls >= self.cfg["max_score_calls"]:
                return "The score_program budget is used up.", True
            cond = str(args.get("condition", "rgbd"))
            if cond not in P1.CONDITIONS:
                return f"Unknown condition; one of {list(P1.CONDITIONS)}", True
            ver = self.versions[-1]
            prog = str((self.dir / "programs" / f"v{ver['version']}.py").resolve())
            self.score_calls += 1
            work = (self.dir / "scores" / f"v{ver['version']}_{self.score_calls}").resolve()
            r = self.host("score", program=prog, condition=cond, show=[i for i in (args.get("show") or []) if i in self.items][:4], work=str(work))
            if "host_error" in r:
                return r["host_error"], True
            fb = r["result"]
            ver["tests"].append({"score_call": self.score_calls, "condition": cond, "visible": (fb.get("error_m") or {}).get("visible"), "coverage": fb.get("coverage"), "absent_abstention": fb.get("absent_abstention")})
            self.tests.write(json.dumps({"origin": "agent score_program", "program_version": ver["version"], **ver["tests"][-1]}, default=str) + "\n")
            self.tests.flush()
            per = fb.pop("per_item", {})
            head = json.dumps(fb, default=str, separators=(",", ":"))
            keep = {k: v for k, v in per.items() if (v["outcome"] != "report" and v["visibility"] != "absent") or v.get("error_bucket") in (">=100mm", "<100mm", "<50mm")}
            room = max(0, FEEDBACK_CHARS - len(head) - 200)
            lst = json.dumps(keep, separators=(",", ":"))
            note = f"per_item: {len(per)} items; listed: non-reports on mug scenes and errors >= 25 mm" + ("" if len(lst) <= room else " (truncated)")
            if len(lst) > room:                            # keep whole entries, worst first, until the room is used
                order = sorted(keep, key=lambda k: (keep[k]["outcome"] == "report", -BUCKET_RANK.get(keep[k].get("error_bucket"), 0), k))
                sel, used = {}, 2
                for k in order:
                    n = len(json.dumps({k: keep[k]}, separators=(",", ":")))
                    if used + n > room:
                        break
                    sel[k], used = keep[k], used + n
                lst = json.dumps(dict(sorted(sel.items())), separators=(",", ":"))
            text = head[:-1] + f',"per_item_note":"{note}","per_item":' + lst + "}"
            return [{"type": "text", "text": text}] + [M3._img(d, "image/jpeg") for d in r.get("images", [])], False
        return super().tool(name, args)

    def autonomous(self):
        messages = [{"role": "user", "content": "Begin. Version 3 (the inherited provider) is loaded; /data/index.json lists the acquisition items."}]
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
                except Exception as e:  # noqa: BLE001  (harness fault -> failed tool call, never swallowed)
                    out, is_err = f"tool failed: {type(e).__name__}: {e}"[:400], True
                out = (out + "\n" + self.status()) if isinstance(out, str) else out + [{"type": "text", "text": self.status()}]
                logged = out if isinstance(out, str) else json.dumps([x if x.get("type") != "image" else {"type": "image", "bytes_b64": len(x["source"]["data"])} for x in out])
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=logged[:20000])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
        out = self._close("autonomous", end)
        out.update(guard_log=self.guard_log, score_calls=self.score_calls, lineage=[{k: v for k, v in x.items() if k != "tests"} | {"tests": x["tests"]} for x in self.versions])
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


def record_cost(what, cost, run_dir, out):
    import ag005_coder as C5
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    return C5.record_cost(LEDGER, what, cost, run_dir, out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "task":
        print(task_text(DEFAULTS))
        sys.exit(0)
    run_dir = sys.argv[2]
    if cmd == "dryrun":                         # scripted model: every tool once, no API call, nothing booked
        host = ToolHost()
        first = sorted(host("items")["items"])[0]
        ep = first.split("/")[1]
        v3 = inherited_code()
        script = iter([
            C1.fake_response(("tool", "score_program", {"condition": "rgbd", "show": [first]})),
            C1.fake_response(("tool", "catalogue", {})),
            C1.fake_response(("tool", "sequence", {"episode": ep, "show": [0, 100]})),
            C1.fake_response(("tool", "run_python", {"code": "print(open('/proc/1/environ').read().split(chr(0)))\nfor p in ('/labels/x', '/home/x', '/lineage/x'):\n    try:\n        open(p)\n        print('READ', p)\n    except Exception as e:\n        print(p, type(e).__name__)\n"})),
            C1.fake_response(("tool", "save_program", {"code": "import socket\nclass ObjectLocalizer: pass\n", "note": "must be rejected"})),
            C1.fake_response(("tool", "save_program", {"code": v3 + "\n# dry-run stand-in for a repaired version\n", "note": "v3 + comment (dry run)"})),
            C1.fake_response(("tool", "check_program", {"item": first})),
            C1.fake_response(("tool", "score_program", {"condition": "depth_edges"})),
            C1.fake_response(("tool", "finish", {"summary": "dry run"}))])
        syn = Synthesis(run_dir, model_step=lambda system, messages, tools: next(script), host=host)
        out = syn.autonomous()
        print(json.dumps({k: out.get(k) for k in ("end", "turns", "tool_calls", "estimated_cost_usd", "score_calls")} | {"lineage": [(x["version"], x["sha256"][:12], x.get("parent")) for x in syn.versions]}, indent=1, default=str))
        sys.exit(0)
    if cmd != "synthesize":
        sys.exit(__doc__)
    import campaign_budget
    if Path(run_dir).exists():
        sys.exit(f"{run_dir} exists; a paid session directory is never reused")
    if LEDGER.exists() and any(e["what"].startswith(EXPERIMENT) for e in json.loads(LEDGER.read_text())["entries"]):
        sys.exit("budget: the one authorized R1 repair session has already run; nothing was run")
    campaign_budget.authorize(EXPERIMENT, DEFAULTS["max_cost_usd"], ledger=LEDGER, budget=BUDGET)
    try:
        import anthropic
        anthropic.Anthropic()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Claude is not available ({type(e).__name__}); nothing was run.")
    syn = Synthesis(run_dir)
    out = None
    try:
        out = syn.autonomous()
    finally:
        cost = float(syn.cost)
        total = record_cost(f"{EXPERIMENT} M3-P1-R1 localize_object repair session", cost, run_dir, out or {"usage": syn.usage_total, "turns": syn.turns, "end": "harness exception"})
        print(json.dumps({"end": out and out.get("end"), "turns": syn.turns, "estimated_cost_usd": round(cost, 4), "ledger_total_usd": total, "versions": len(syn.versions), "score_calls": syn.score_calls}, indent=1))
