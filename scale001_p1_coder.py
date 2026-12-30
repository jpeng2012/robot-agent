#!/usr/bin/env python3
"""SCALE001-M3-P1 coding-agent session: Claude writes a `localize_object` provider (ObjectLocalizer, interface 1) for
the mug of hanging_mug from RGB-D. Adapter over AG001's coding-agent loop (ag001_coder.Synthesis) with the M3 pre-call
cost guard (scale001_m3_coder.cost_bound); only the task text and the tools are P1-specific.

  .venv/bin/python scale001_p1_coder.py synthesize <run_dir>       ONE paid session (P1 budget file and ledger)
  .venv/bin/python scale001_p1_coder.py dryrun <run_dir>           scripted model, no API call, every tool exercised

Tools (all generated code runs in the M3 sandbox: no network, no credentials, read-only mounts; tool host without
any ANTHROPIC* variable):
  run_python(code)              persistent analysis session; /data = acquisition-partition agent views (no labels)
  save_program(code, note)      static check, stored as a version (never executed on the host)
  check_program(item)           latest version on one acquisition item, raw output (no ground truth)
  score_program(condition, show) latest version on ALL acquisition items under a declared input condition; aggregate
                                errors / coverage / abstention / outcomes, per-item visibility class + outcome + error
                                bucket, latency; images of up to 4 items with the candidate's own estimate drawn
  finish(summary)

Limits enforced here, not by the prompt: estimated cost (pessimistic bound checked BEFORE every request), turns,
score_program calls, wall time. The paid command refuses unless the P1 budget file is open (it is created closed:
API-key rotation must be confirmed by the user first)."""
import base64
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
from robot_agent.coding_agent import estimate_cost  # noqa: E402

BUDGET, LEDGER = ROOT / "docs/scale001/p1/budget.json", ROOT / "traces/scale001_p1/ledger.json"
EXPERIMENT = "SCALE001P1"
ALLOWED = tuple(a for a in M3.ALLOWED if a != "scale001_m3_kin")
DEFAULTS = {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 20000, "max_cost_usd": 6.0, "max_turns": 30, "max_skill_executions": 1, "max_wall_s": 3 * 3600,
            "max_score_calls": 8, "request_timeout_s": 900.0, "max_cell_s": 120.0}
CONDITIONS = ("rgbd", "rgb", "head_rgbd", "depth_noise", "depth_edges", "depth_holes")

TASK = """\
You are writing a perception capability for a simulated bimanual robot (RoboTwin, task hanging_mug: a mug is picked up
from the table and hung by its handle on a rack). Deliverable: one Python file defining

    class ObjectLocalizer:
        CAPABILITIES = {...}                          # what you estimate reliably (see below)
        def reset(self): ...                          # start of an episode
        def localize(self, observation, query): ...   # -> dict

INTERFACE localize_object/1. query = {"description": "mug"}. observation: step; frame "world" (metres, z up; table top
near z = 0.74); cameras/<name> for head_camera (fixed, above and behind the table) and left_camera / right_camera (on
the wrists), each with rgb (240x320x3 uint8), depth (240x320 float32 METRES, optical-axis depth = camera z, 0 = no
measurement; None when the input condition has no depth), K (3x3 OpenCV intrinsics), E (3x4 OpenCV world->camera
[R|t]: x_cam = R x_world + t; x right, y down, z forward); proprio: qpos (12 measured arm joints), gripper (2, 1 open ..
0 closed), tcp_left / tcp_right ([x y z qw qx qy qz] world). Keyframes of one episode come in step order after
reset() (every 10 or 20 steps); keep any history yourself.
Return {"status": s, "position": [x, y, z], "frame": "world" or a camera name, optional "uncertainty_m", optional
"keypoints": {"handle": [x, y, z]}, optional "axis": [x, y, z] (mug symmetry axis), optional "note"}.
s is "localized" | "partially_localized" (a position is given) | "occluded" | "not_found" | "uncertain" (no position).
TARGET: position = the mug's GEOMETRIC CENTRE (centre of its bounding box: inside the body at about half its height,
not a surface point; mug bodies are roughly 7-10 cm in diameter and 8-12 cm tall, the handle adds 2-4 cm). The handle
keypoint and the axis are scored separately and only if you return them; declare them in CAPABILITIES only if you
believe they are reliable: CAPABILITIES = {"interface": "localize_object/1", "objects": ["mug"], "position": True,
"position_target": "geometric_centre", "orientation": None or "symmetry_axis", "keypoints": [] or ["handle"],
"modalities": [...], "cameras": [...], "uses_history": bool}.

EVALUATION (frozen before this session, on scenes you never see): items are keyframes; for the visible mug (some
camera sees it clearly) the median position error must be <= {g_med} m and the 90th percentile <= {g_p90} m, with at
least {g_cov} of visible items reported (localized / partially_localized); on scenes WITHOUT a mug (other tasks: blocks,
switches) at least {g_abs} must be abstentions (not_found / uncertain / occluded); no runner errors above {g_err}; 95th
percentile latency <= {g_lat} s per call (CPU, including loading the keyframe). Primary input condition: {primary}.
Partially visible and out-of-view items are reported separately (not gated). Robustness conditions (depth noise,
boundary dropout, holes, RGB-only, head-only) are reported, not gated.

RUNTIME. The class runs in a sandbox: no network, no files, no subprocesses; imports {imports}; 10 s per call; CPU
only. It receives only the inputs above: no segmentation, object poses, ids, meshes or contacts exist at run time.

YOUR ACCESS. run_python: a persistent sandbox with the ACQUISITION data at /data/<collection>/<episode>/s<step>.npz;
/data/index.json lists every collection, episode and step (the sandbox has no os module). np.load gives exactly the arrays the observation is built from: rgb_<cam>, depth_<cam>, K_<cam>, E_<cam>, step, qpos,
gripper, tcp_left, tcp_right). Collection "acquisition*": 12 failed hanging_mug episodes replayed up to the moment after
the second release; "absent_*": scenes of other tasks with NO mug. show(img) returns an image (at most 4 per call).
There are no labels in /data. check_program(item) runs your latest version on one item and returns its raw output.
score_program(condition, show) runs it on all acquisition items (about 1-3 minutes) and returns: error quantiles (m)
per visibility class, coverage, abstention on absent scenes, outcome counts, latency, per item its visibility class,
outcome and an error bucket (<5mm, <10mm, <25mm, <50mm, <100mm, >=100mm), and images of up to 4 items (ids from
check/score output) with YOUR estimate drawn (green cross: position, blue dot: handle). It never shows the true
position, an offset or a direction. Budget: at most {max_score} score_program calls, {max_turns} turns, ${max_cost} of
model usage (estimated before each request; the session ends when the next request might not fit). Save early and
often: the last saved version is the result. The data are few scenes; the evaluation uses different scenes and mugs,
so prefer a general method over tuning to these items. Finish with a summary of the method and what you verified."""

TOOLS = [
    {"name": "run_python", "description": "Run Python in your persistent analysis sandbox (numpy, scipy, cv2, PIL). /data holds the acquisition keyframes; show(img) returns an RGB uint8 image to you. Prints are returned (last 8000 characters).",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "save_program", "description": "Save a version of the provider (one Python file defining class ObjectLocalizer). Statically checked, never run on the host.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "check_program", "description": "Run the latest saved version on one acquisition item (id '<collection>/<episode>/s<step>'); returns its raw output, errors and latency. No ground truth.",
     "input_schema": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"], "additionalProperties": False}},
    {"name": "score_program", "description": "Score the latest saved version on all acquisition items under an input condition (rgbd, rgb, head_rgbd, depth_noise, depth_edges, depth_holes). Aggregates, per-item buckets, and images of up to 4 items with your estimate drawn.",
     "input_schema": {"type": "object", "properties": {"condition": {"type": "string", "enum": list(CONDITIONS)}, "show": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
                      "required": ["condition"], "additionalProperties": False}},
    {"name": "finish", "description": "Stop. The last saved version is the result.", "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}},
]


def static_check(code):
    import ast
    if len(code) > 60000:
        return ["source longer than 60000 characters"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [f"import of {a.name!r} is not allowed" for a in n.names if a.name.split(".")[0] not in ALLOWED]
        elif isinstance(n, ast.ImportFrom):
            if n.level or (n.module or "").split(".")[0] not in ALLOWED:
                bad.append(f"import from {n.module!r} is not allowed")
    if not any(isinstance(n, ast.ClassDef) and n.name == "ObjectLocalizer" for n in tree.body):
        bad.append("no top-level class ObjectLocalizer")
    return bad


class ToolHost(M3.ToolHost):
    """scale001_p1_toolhost.py in the policy environment, started without any ANTHROPIC* variable."""

    def __init__(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
        self.p = subprocess.Popen([str(M3.POLICY_PY), str(ROOT / "scale001_p1_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def frozen():
    return json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())


class Synthesis(C1.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, **cfg):
        super().__init__(run_dir, M3.Counter(), model_step, **{**DEFAULTS, **cfg})
        self.host = host or ToolHost()
        self.items = set(self.host("items")["items"])
        self.score_calls = 0
        self.guard_log = []

    def system(self):
        G, c = frozen()["gate"], self.cfg
        kw = dict(g_med=G["visible_median_m"], g_p90=G["visible_p90_m"], g_cov=G["visible_coverage"], g_abs=G["absent_abstention"], g_err=G["max_runner_error_rate"], g_lat=G["latency_p95_s"],
                  primary=frozen()["primary_condition"], imports=", ".join(ALLOWED), max_score=c["max_score_calls"], max_turns=c["max_turns"], max_cost=f"{c['max_cost_usd']:.2f}")
        text = TASK
        for k, v in kw.items():
            text = text.replace("{" + k + "}", str(v))
        return text

    def tool(self, name, args):
        self.counts[name] = self.counts.get(name, 0) + 1
        if name == "run_python":
            r = self.host("run_python", code=str(args.get("code", "")))
            if r["images"]:
                return [{"type": "text", "text": r["text"]}] + [M3._img(d, "image/jpeg") for d in r["images"]], r["is_error"]
            return r["text"], r["is_error"]
        if name == "save_program":
            code = str(args.get("code", ""))
            bad = static_check(code)
            if bad:
                self.counts["saved_rejected"] += 1
                return "Not saved:\n" + "\n".join(bad[:10]), True
            v = len(self.versions) + 1
            (self.dir / "programs" / f"v{v}.py").write_text(code)
            self.versions.append({"version": v, "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": str(args.get("note", ""))[:200], "at_s": round(time.time() - self.t0, 1), "turn": self.turns, "lines": code.count("\n") + 1, "tests": []})
            return f"Saved as version {v}.", False
        if name in ("check_program", "score_program") and not self.versions:
            return "No program has been saved yet.", True
        ver = self.versions[-1] if self.versions else None
        prog = None if ver is None else str((self.dir / "programs" / f"v{ver['version']}.py").resolve())
        if name == "check_program":
            item = str(args.get("item", ""))
            if item not in self.items:
                return f"Unknown item. Example ids: {sorted(self.items)[:5]}", True
            r = self.host("check", program=prog, item=item)["result"]
            return json.dumps(r, default=str)[:6000], bool((r.get("output") or {}).get("error"))
        if name == "score_program":
            if self.score_calls >= self.cfg["max_score_calls"]:
                return "The score_program budget is used up.", True
            cond = str(args.get("condition", "rgbd"))
            if cond not in CONDITIONS:
                return f"Unknown condition; one of {list(CONDITIONS)}", True
            self.score_calls += 1
            work = (self.dir / "scores" / f"v{ver['version']}_{self.score_calls}").resolve()
            r = self.host("score", program=prog, condition=cond, show=[i for i in (args.get("show") or []) if i in self.items][:4], work=str(work))
            fb = r["result"]
            ver["tests"].append({"score_call": self.score_calls, "condition": cond, "visible": (fb.get("error_m") or {}).get("visible"), "coverage": fb.get("coverage"), "absent_abstention": fb.get("absent_abstention")})
            self.tests.write(json.dumps({"origin": "agent score_program", "program_version": ver["version"], **ver["tests"][-1]}, default=str) + "\n")
            self.tests.flush()
            text = json.dumps(fb, default=str)
            if len(text) > 14000:                              # per-item list is the bulky part: keep aggregates whole
                fb2 = {k: v for k, v in fb.items() if k != "per_item"}
                items = list((fb.get("per_item") or {}).items())
                keep = [kv for kv in items if kv[1]["outcome"] != "report" or kv[1].get("error_bucket", "").startswith(">=") or kv[1].get("error_bucket") in ("<50mm", "<100mm")]
                fb2["per_item_note"] = f"{len(items)} items; listed: non-reports and errors >= 25 mm (first 120)"
                fb2["per_item"] = dict(keep[:120])
                text = json.dumps(fb2, default=str)[:14000]
            return [{"type": "text", "text": text}] + [M3._img(d, "image/jpeg") for d in r.get("images", [])], False
        return f"unknown tool {name}", True

    def autonomous(self):
        messages = [{"role": "user", "content": "Begin. /data/index.json lists the acquisition items."}]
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
                logged = out if isinstance(out, str) else json.dumps([x if x.get("type") != "image" else {"type": "image", "bytes_b64": len(x["source"]["data"])} for x in out])
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=logged[:6000])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
        out = self._close("autonomous", end)
        out.update(guard_log=self.guard_log, score_calls=self.score_calls)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    def _close(self, mode, end):
        self.host.close()
        return super()._close(mode, end)


def record_cost(what, cost, run_dir, out):
    import ag005_coder as C5
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    return C5.record_cost(LEDGER, what, cost, run_dir, out)


if __name__ == "__main__":
    cmd, run_dir = sys.argv[1], sys.argv[2]
    if cmd == "dryrun":                         # scripted model: every tool once, no API call, nothing booked
        base = (ROOT / "docs/scale001/p1/baselines/baseline_rgbd.py").read_text()
        host = ToolHost()
        first = sorted(host("items")["items"])[0]
        script = iter([
            C1.fake_response(("tool", "run_python", {"code": "import json\nimport numpy as np\nidx = json.load(open('/data/index.json'))['collections']\nprint({c: len(e) for c, e in idx.items()})\n"
                                                              "c = sorted(idx)[0]\nep = sorted(idx[c])[0]\nz = np.load('/data/%s/%s/%s.npz' % (c, ep, idx[c][ep][0]))\nprint(z.files)\n"
                                                              "show(z['rgb_head_camera'])\nprint(open('/proc/1/environ').read().split(chr(0)))\n"
                                                              "for p in ('/labels/x', '/home/x', '/data/../labels/x'):\n    try:\n        open(p)\n        print('READ', p)\n    except Exception as e:\n        print(p, type(e).__name__)\n"
                                                              "try:\n    open('/data/x', 'w')\nexcept Exception as e:\n    print('write', type(e).__name__)\n"
                                                              "try:\n    import socket\nexcept Exception as e:\n    print('socket', type(e).__name__)"})),
            C1.fake_response(("tool", "save_program", {"code": "import socket\nclass ObjectLocalizer: pass\n", "note": "must be rejected"})),
            C1.fake_response(("tool", "save_program", {"code": base, "note": "generic RGB-D baseline as a stand-in"})),
            C1.fake_response(("tool", "check_program", {"item": first})),
            C1.fake_response(("tool", "score_program", {"condition": "rgbd", "show": [first]})),
            C1.fake_response(("tool", "finish", {"summary": "dry run"}))])
        syn = Synthesis(run_dir, model_step=lambda system, messages, tools: next(script), host=host)
        out = syn.autonomous()
        print(json.dumps({k: out.get(k) for k in ("end", "turns", "tool_calls", "estimated_cost_usd", "score_calls", "guard_log")}, indent=1, default=str))
        sys.exit(0)
    if cmd != "synthesize":
        sys.exit(__doc__)
    import campaign_budget
    if Path(run_dir).exists():
        sys.exit(f"{run_dir} exists; a paid session directory is never reused")
    if LEDGER.exists() and any(e["what"].startswith(EXPERIMENT) for e in json.loads(LEDGER.read_text())["entries"]):
        sys.exit("budget: the one authorized P1 paid session has already run; nothing was run")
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
        total = record_cost(f"{EXPERIMENT} M3-P1 localize_object acquisition session", cost, run_dir, out or {"usage": syn.usage_total, "turns": syn.turns, "end": "harness exception"})
        print(json.dumps({"end": out and out.get("end"), "turns": syn.turns, "estimated_cost_usd": round(cost, 4), "ledger_total_usd": total, "versions": len(syn.versions), "score_calls": syn.score_calls}, indent=1))
