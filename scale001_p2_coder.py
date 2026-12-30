#!/usr/bin/env python3
"""SCALE001-M3-P2 acquisition session: Claude writes a NEW `detect_object_rgbd` provider (ObjectDetector, interface
detect_object_rgbd/1) in its own lineage. Reuses the P1 coder (scale001_p1_coder.py, unchanged: AG001 loop, M3
sandbox, pre-call cost bound); P2 changes the task text (frozen acquisition request), the tools' semantics (detector
runner + detector scorer over the acquisition pool), the static check (class ObjectDetector), the budget / ledger and a
budget status line on every tool result (as R1).

  .venv/bin/python scale001_p2_coder.py synthesize <run_dir>       ONE paid session (P2 budget file and ledger)
  .venv/bin/python scale001_p2_coder.py dryrun <run_dir>           scripted model, no API call, every tool exercised
  .venv/bin/python scale001_p2_coder.py task                       print the frozen acquisition request

Tools: run_python (/data = acquisition provider inputs, /meta/index.json), save_program, check_program, score_program
(acquisition feedback: aggregates, subgroups, outcome categories, IoU buckets, own-region overlays), finish."""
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

BUDGET, LEDGER = ROOT / "docs/scale001/p2/budget.json", ROOT / "traces/scale001_p2/ledger.json"
EXPERIMENT = "SCALE001P2"
FROZEN = json.loads((ROOT / "docs/scale001/p2/frozen_p2.json").read_text())
DEFAULTS = {**P1.DEFAULTS, "max_cost_usd": 3.0, "max_turns": 60, "max_score_calls": 12, "max_wall_s": 4 * 3600}
CONDITIONS = ("rgbd", "rgb", "depth_noise", "depth_edges", "depth_holes")
ALLOWED = P1.ALLOWED

TASK = """\
You are writing a perception capability for a simulated bimanual robot (RoboTwin; task hanging_mug: a mug is picked up
from a table and hung on a rack). Deliverable: ONE Python file defining

    class ObjectDetector:
        CAPABILITIES = {"interface": "detect_object_rgbd/1", "objects": ["mug"], "outputs": ["bbox", "mask"] or ["bbox"],
                        "confidence": True/False, "modalities": [...]}
        def detect(self, observation, query): ...  # -> dict

INTERFACE detect_object_rgbd/1 (STATELESS). query = {"description": "mug"}. observation = {"camera": "head_camera",
"rgb": 240x320x3 uint8, "depth": 240x320 float32 METRES (optical-axis depth, 0 = no measurement; None in the rgb
condition), "K": 3x3 OpenCV intrinsics, "E": 3x4 OpenCV world->camera [R|t] (x_cam = R x_world + t; world z up, metres,
table top near z = 0.74)}. Return {"status": "detected" | "not_found" | "uncertain", "bbox": [x0, y0, x1, y1] (inclusive
pixels; required when detected), "mask": 240x320 bool (required if CAPABILITIES outputs include "mask"; strongly
preferred: downstream geometry selects the mug's depth points with it), optional "confidence" in [0, 1], optional
"note"}. not_found / uncertain are abstentions. Return exactly ONE detection: the requested mug. The runner executes your
module AFRESH FOR EVERY IMAGE (new globals, new instance): there is no history, no previous output, no proprioception, no
other camera. Do not rely on anything but the current image, depth and calibration.

WHY THIS CAPABILITY. Earlier localization providers for this mug failed for perception reasons, measured on held-out
and diagnostic scenes (high-level only; you will never see those scenes):
  - DARK MUGS: some mug instances are nearly black (similar to the robot's black gripper and wrist). A fixed brightness
    threshold made earlier providers reject every frame of a dark mug.
  - TIPPED MUGS: after a release the mug can lie on its side; an upright-only shape test never found it again.
  - WRONG OBJECTS: after losing the mug, earlier providers fitted the RACK (grey stand with arms, right of the table)
    or the ROBOT ARM / GRIPPER and reported it confidently.
  - PARTIAL VISIBILITY: the gripper and arm occlude the mug while grasping and carrying it.
  - Depth edge dropout (missing depth at discontinuities) was the main sensor weakness.
Mug instances differ in size, proportions, colour and texture (bright, coloured, dim and dark). Scenes WITHOUT a mug
contain other objects (blocks, a switch, a handle-less cup, bowls) and must not produce a mug detection.

EVALUATION (frozen before this session; on NEW scenes you never see; head camera; items are single images):
  visible-mug recall >= {g_rec} (a detection counts only if IoU >= 0.5 with the true mug region: mask IoU if you declare
  masks, else bbox IoU with the mug's box); recall on DARK mugs >= {g_dark}; recall on TIPPED mugs >= {g_tip};
  correct-instance localization (correct / detections on visible mugs) >= {g_cil}; absent rejection on mug-free
  scenes >= {g_abs}; wrong-object detections (< 50% of your region on the mug, e.g. arm, rack, table, other objects)
  <= {g_cw} of ALL your detections; median IoU on detected visible mugs >= {g_iou}; 95th percentile latency <= {g_lat} s
  per image on CPU (including loading the image); runner errors <= 2%. Partially visible mugs are reported, not gated:
  detect them if you can, but a wrong region always counts against you. Robustness (depth noise, edge dropout, holes,
  rgb only) is reported. A high aggregate recall does not compensate for failing a subgroup.

RUNTIME. Sandbox: no network, no files, no subprocesses; imports {imports}; 10 s per call; CPU only. No segmentation,
object poses, ids, meshes or model files exist at run time; no learned model weights are available or allowed to be
downloaded. You may use classical image processing, depth / point-cloud geometry, colour, shape and any combination.

YOUR ACCESS. run_python: a persistent sandbox. /meta/index.json lists every acquisition item; files are
/data/<collection>/<episode>/<step>.npz (np.load): rgb_head_camera, depth_head_camera, K_head_camera, E_head_camera
(collections from earlier experiments also hold other cameras and proprioception; your detector receives only the head
camera). Collections: acquisition_r2 (12 hanging_mug episodes), absent_* (no mug), main_* (controlled episodes: empty
grasps, drops, tipped mugs, carrying, occlusion; one stack_blocks_three scene without mug), acq_* (new: dark mugs,
tipped and carried dark mugs, a cup scene and a bowls scene without mug). show(img) returns an image (at most 4 per
call). There are no labels in /data. check_program(item) runs your latest version on one item (raw output).
score_program(condition, show) scores it on ALL {n_items} acquisition images (about 1 minute) and returns every
criterion above with numerator / denominator, subgroup recalls (dark, tipped, carried, partial, natural / challenge),
wrong-object categories, per-scene recall (lowest scenes), and per problem item: visibility class, outcome (correct,
imprecise, wrong_object[:category], abstain, malformed), IoU bucket and tags (dark / tipped / carried); plus images of up
to 4 items with YOUR region drawn (green mask outline, yellow box). It never shows the true region, a pose or an offset.

Budget: at most {max_score} score_program calls, {max_turns} turns, ${max_cost} of model usage (estimated before each
request; the session ends when the next request might not fit); a status line after every tool result shows what is
left. WORK IN SHORT CYCLES: look at a few images, write a first working detector EARLY, save, score, read the measured
failures, refine, save, score again. Use several score calls; prefer executable improvements over long analysis. Save
every meaningful version: after the session EVERY saved version is scored by the harness and the one with the smallest
worst shortfall against the criteria above is selected (so do not leave a broken last version, and never trade a
subgroup away for aggregate recall). Prefer a general method: the evaluation uses different scenes and mug instances.
Finish with a summary of the method and what you verified."""

TOOLS = [
    {"name": "run_python", "description": "Run Python in your persistent analysis sandbox (numpy, scipy, cv2, PIL). /meta/index.json lists acquisition items; /data holds the images. show(img) returns an RGB uint8 image to you. Prints are returned (last 8000 characters).",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "save_program", "description": "Save a version of the provider (one Python file defining class ObjectDetector). Statically checked, never run on the host.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "check_program", "description": "Run the latest saved version on one acquisition item (id '<src>/<collection>/<episode>/<step>'); returns its raw output (mask summarized), errors and latency. No ground truth.",
     "input_schema": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"], "additionalProperties": False}},
    {"name": "score_program", "description": "Score the latest saved version on all acquisition images under an input condition (rgbd, rgb, depth_noise, depth_edges, depth_holes). Criteria, subgroups, outcome categories, IoU buckets, and images of up to 4 items with your region drawn.",
     "input_schema": {"type": "object", "properties": {"condition": {"type": "string", "enum": list(CONDITIONS)}, "show": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
                      "required": ["condition"], "additionalProperties": False}},
    {"name": "finish", "description": "Stop. Every saved version is scored afterwards; the frozen rule selects one.", "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}},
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
    if not any(isinstance(n, ast.ClassDef) and n.name == "ObjectDetector" for n in tree.body):
        bad.append("no top-level class ObjectDetector")
    return bad


class ToolHost(M3.ToolHost):
    """scale001_p2_toolhost.py in the policy environment, started without any ANTHROPIC* variable."""

    def __init__(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
        self.p = subprocess.Popen([str(M3.POLICY_PY), str(ROOT / "scale001_p2_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def task_text(cfg, n_items):
    G = {k: v["value"] for k, v in FROZEN["gate"]["criteria"].items()}
    kw = dict(g_rec=G["visible_recall"], g_dark=G["dark_recall"], g_tip=G["tipped_recall"], g_cil=G["correct_instance_localization"], g_abs=G["absent_rejection"],
              g_cw=G["confident_wrong_rate"], g_iou=G["median_region_iou"], g_lat=G["latency_p95_s"], imports=", ".join(ALLOWED), n_items=n_items,
              max_score=cfg["max_score_calls"], max_turns=cfg["max_turns"], max_cost=f"{cfg['max_cost_usd']:.2f}")
    t = TASK
    for k, v in kw.items():
        t = t.replace("{" + k + "}", str(v))
    return t


class Synthesis(P1.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, **cfg):
        C1.Synthesis.__init__(self, run_dir, M3.Counter(), model_step, **{**DEFAULTS, **cfg})
        self.host = host or ToolHost()
        self.items = set(self.host("items")["items"])
        self.score_calls = 0
        self.guard_log = []

    def system(self):
        return task_text(self.cfg, len(self.items))

    def status(self):
        v = self.versions[-1]["version"] if self.versions else None
        return (f"[budget: turn {self.turns}/{self.cfg['max_turns']}, score calls {self.score_calls}/{self.cfg['max_score_calls']}, "
                f"estimated spend ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}; latest version {v}]")

    def tool(self, name, args):
        self.counts[name] = self.counts.get(name, 0) + 1
        if name == "run_python":
            r = self.host("run_python", code=str(args.get("code", "")))
            if r.get("host_error"):
                return f"tool host error: {r['host_error']}", True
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
            self.versions.append({"version": v, "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": str(args.get("note", ""))[:200], "at_s": round(time.time() - self.t0, 1), "turn": self.turns,
                                  "lines": code.count("\n") + 1, "tests": []})
            return f"Saved as version {v}.", False
        if name in ("check_program", "score_program") and not self.versions:
            return "No program has been saved yet.", True
        ver = self.versions[-1] if self.versions else None
        prog = None if ver is None else str((self.dir / "programs" / f"v{ver['version']}.py").resolve())
        if name == "check_program":
            item = str(args.get("item", ""))
            if item not in self.items:
                return f"Unknown item. Example ids: {sorted(self.items)[:5]}", True
            r = self.host("check", program=prog, item=item)
            if r.get("host_error"):
                return f"tool host error: {r['host_error']}", True
            r = r["result"]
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
            if r.get("host_error"):
                return f"tool host error: {r['host_error']}", True
            fb = r["result"]
            crit = fb.get("criteria") or {}
            ver["tests"].append({"score_call": self.score_calls, "condition": cond, "selection_D": fb.get("selection_D"), **{k: (v or {}).get("value") for k, v in crit.items()}})
            self.tests.write(json.dumps({"origin": "agent score_program", "program_version": ver["version"], **ver["tests"][-1]}, default=str) + "\n")
            self.tests.flush()
            text = json.dumps(fb, default=str)
            if len(text) > 14000:
                fb2 = {k: v for k, v in fb.items() if k != "per_item"}
                fb2["per_item"] = dict(list((fb.get("per_item") or {}).items())[:80])
                fb2["per_item_note"] = (fb.get("per_item_note") or "") + " (truncated to 80 for length)"
                text = json.dumps(fb2, default=str)[:14000]
            return [{"type": "text", "text": text}] + [M3._img(d, "image/jpeg") for d in r.get("images", [])], False
        return f"unknown tool {name}", True

    def autonomous(self):
        messages = [{"role": "user", "content": "Begin. /meta/index.json lists the acquisition items."}]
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
        out.update(guard_log=self.guard_log, score_calls=self.score_calls, lineage=self.versions)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


def record_cost(what, cost, run_dir, out):
    import ag005_coder as C5
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    return C5.record_cost(LEDGER, what, cost, run_dir, out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "task":
        print(task_text(DEFAULTS, "<n>"))
        sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run_dir = sys.argv[2]
    if cmd == "dryrun":                         # scripted model: every tool once, no API call, nothing booked
        base = (ROOT / "docs/scale001/p2/baselines/b1_tabletop_proposal.py").read_text()
        host = ToolHost()
        first = sorted(host("items")["items"])[0]
        script = iter([
            C1.fake_response(("tool", "run_python", {"code": "import json\nimport numpy as np\nidx = json.load(open('/meta/index.json'))['collections']\nprint({c: len(e) for c, e in idx.items()})\n"
                                                              "c = sorted(idx)[0]\nep = sorted(idx[c])[0]\nz = np.load('/data/%s/%s/%s.npz' % (c, ep, idx[c][ep][0]))\nprint(sorted(z.files))\n"
                                                              "show(z['rgb_head_camera'])\nprint(open('/proc/1/environ').read().split(chr(0)))\n"
                                                              "for p in ('/labels/x', '/home', '/data/../labels', '/meta/../labels'):\n    try:\n        open(p)\n        print('READ', p)\n    except Exception as e:\n        print(p, type(e).__name__)\n"
                                                              "try:\n    open('/data/x', 'w')\nexcept Exception as e:\n    print('write', type(e).__name__)\n"
                                                              "try:\n    import socket\nexcept Exception as e:\n    print('socket', type(e).__name__)"})),
            C1.fake_response(("tool", "save_program", {"code": "import socket\nclass ObjectDetector: pass\n", "note": "must be rejected"})),
            C1.fake_response(("tool", "save_program", {"code": base, "note": "conventional tabletop proposal as a stand-in"})),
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
        sys.exit("budget: the one authorized P2 paid session has already run; nothing was run")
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
        total = record_cost(f"{EXPERIMENT} detect_object_rgbd acquisition session", cost, run_dir, out or {"usage": syn.usage_total, "turns": syn.turns, "end": "harness exception"})
        print(json.dumps({"end": out and out.get("end"), "turns": syn.turns, "estimated_cost_usd": round(cost, 4), "ledger_total_usd": total, "versions": len(syn.versions), "score_calls": syn.score_calls}, indent=1))
