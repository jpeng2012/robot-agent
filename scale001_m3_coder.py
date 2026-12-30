#!/usr/bin/env python3
"""SCALE001-M3-B coding-agent session: Claude writes a corrective execution capability (RecoveryCapability, task
hanging_mug) around frozen pi0.5. Adapter over AG001's coding-agent loop (ag001_coder.Synthesis: streamed Messages API
calls, adaptive thinking, prompt caching, transcript, versions, cost from token usage); only the tools, the task text
and a pre-call cost guard are M3-specific.

  .venv/bin/python scale001_m3_coder.py synthesize <run_dir>       ONE paid session (M3 budget file and ledger)
  .venv/bin/python scale001_m3_coder.py dryrun <run_dir>           scripted model, no API call, every tool exercised

Tools (all generated code runs in the M3 sandbox: no network, no credentials, read-only mounts):
  run_python(code)                 persistent analysis session; /evidence holds the acquisition-side evidence,
                                   /sandbox/lib the kinematics module and URDF; show(img) returns an image
  save_program(code, note)         static check, then stored as a version (never executed on the host)
  check_program(case)              the latest version, offline: reset(history) + one step(trigger observation) in the
                                   capability sandbox, the returned chunk validated exactly as at run time (no simulator)
  test_program(cases)              the latest version in the simulator on acquisition cases (replay to the trigger,
                                   capability, pi0.5 after the handoff); success flags, invocation logs, contact sheets
  finish(summary)

Limits enforced here, not by the prompt: estimated cost (checked BEFORE every request against a pessimistic bound),
turns, simulator test episodes and wall time. The key is read by the Anthropic SDK from this process's environment;
no generated code runs in this process, and the sandbox is started with a clean environment."""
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
from robot_agent.coding_agent import PRICES, estimate_cost  # noqa: E402

EXT = Path("/home/user/workspace/robot_policy/external/scale001")
POLICY_PY = EXT / "policy-venv/bin/python"
BUDGET, LEDGER = ROOT / "docs/scale001/m3/budget.json", ROOT / "traces/scale001_m3/ledger.json"
EXPERIMENT = "SCALE001M3"
CASES = ROOT / "docs/scale001/m3/acq_cases.json"
IMG_TOKENS = 1600                                 # per-image ceiling used in the pre-call bound (a 640x480 image is about 410 tokens)
GAP_S = 270                                       # longer gaps than this are priced as if the whole prompt were written to the cache again
ALLOWED = ("numpy", "scipy", "cv2", "PIL", "math", "cmath", "json", "time", "collections", "itertools", "functools", "dataclasses", "typing", "heapq", "bisect",
           "random", "statistics", "copy", "enum", "re", "abc", "operator", "numbers", "warnings", "scale001_m3_kin")

DEFAULTS = {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 24000, "max_cost_usd": 10.0, "max_turns": 40, "max_skill_executions": 16, "max_wall_s": 4 * 3600,
            "max_test_cases_per_call": 4, "max_test_calls": 5, "request_timeout_s": 900.0, "max_cell_s": 120.0, "stop_after_capability": 150}

TASK = """\
You are writing a corrective execution capability for a simulated bimanual robot (two 6-joint arms with parallel
grippers, RoboTwin "aloha-agilex", task hanging_mug). A frozen vision-language-action policy (pi0.5) normally controls
the robot. The task: the left arm picks up the mug, reorients it and puts it down near the middle; the right arm then
picks it up and hangs it by its handle on a rack. The episode succeeds when the mug hangs on the rack (the simulator's
official success check, which you cannot see). Episodes are limited to 1200 steps.

The policy often fails at the end: after it releases the mug at the rack, the mug is NOT engaged on the rack. Your
capability is invoked at that moment: when an evaluation monitor has detected that, 20 steps after the policy's second
gripper release, the mug is not hanging on the rack (the monitor tells you nothing else: no pose, no reason). Your
capability then has control of the robot for at most {inv_steps} environment steps, and should try to get the mug
hung on the rack (for example: find the mug, grasp it again, bring it to the rack, hang it, release, retreat), or give
control back. When it returns any status other than "continue", the policy takes over again from the current scene with
its original instruction (it is not reset, and the scene is not restored). Doing nothing (status "abstain") is always
safe; a capability that disturbs episodes the policy would have completed is worse than none.

Deliverable: one Python file defining

    class RecoveryCapability:
        def reset(self, instruction, history): ...      # once per invocation, before the first step
        def step(self, observation, remaining_budget):  # whenever the previous chunk has been executed
            return {"actions": <array (k, 14) or None>, "status": "continue" | "completed" | "failed" | "abstain" | "handoff", "evidence": "<short text>"}

ACTIONS. Each action is a 14-D ABSOLUTE joint target [left joints 1-6, left gripper, right joints 1-6, right gripper];
gripper 1.0 = open, 0.0 = closed. One action is executed per environment step (one smooth move to the target); the
commanded state equals the target after the step, the measured joints lag slightly, a closing gripper reads about 0.6
after 1 step and about 0.2 after 6 (it stops earlier on an object). "continue" needs 1..{max_chunk} actions. Every chunk is
checked before execution, and a violation REJECTS the whole chunk and ends the invocation (nothing is clipped):
  arm joint bounds  lo {lo}
                    hi {hi}   (gripper entries in [0, 1])
  per step          each arm joint at most {max_step} rad from the previous target (the first action of a chunk from
                    observation["joint_cmd"])
  TCP height        the commanded TCP of BOTH arms (forward kinematics) at z >= {min_z} m (the table top is at about 0.74 m)
  chunk length      <= remaining_budget; per invocation at most {inv_steps} steps; at most {call_s} s per call and
                    {inv_s} s of your own compute per invocation; at most {max_inv} invocations per episode.

OBSERVATION (dict of numpy arrays): step; instruction (str); images/{head_camera,left_camera,right_camera}
(240x320x3 uint8 RGB, exactly what the policy sees; head camera fixed above/behind the table, the others on the wrists);
joint_cmd (14, commanded); joint_measured (12, arm joints only, measured); gripper_cmd (2); gripper_measured (2, measured
finger opening normalized 0 closed .. 1 open); finger_m (2, metres); tcp_pose/{left,right} ([x y z qw qx qy qz], world
frame, from the measured joints); cameras/<cam>/K (3x3 intrinsics), cameras/<cam>/E (3x4 world->camera, OpenCV
convention), cameras/<cam>/cam2world_gl (4x4); last_action (14). No depth, no object poses, no segmentation.
HISTORY (dict): instruction; robot/{base_pose, urdf, bounds_lo, bounds_hi, max_arm_step_rad, min_tcp_z_m};
trace/{step, action, joint_cmd} (every step since the episode start); gripper_events/{step, arm, to};
trigger/{trigger_step, release_step, release_index, invocation}; frames (list of observation dicts: the last 10 periodic
keyframes, every 10th step, and the last 8 gripper-event steps).

AVAILABLE TO THE CAPABILITY: imports {imports}. scale001_m3_kin (source at /sandbox/lib/scale001_m3_kin.py):
Kinematics(history["robot"]["urdf"], history["robot"]["base_pose"]) with fk(side, q6) -> {"link6", "tcp"} 4x4 world
frames, jacobian, ik(side, T_goal, q_init, orientation=True, ...) (damped least squares), project(K, E, p_world) and
backproject_ray(K, E, uv); validated against the simulator (fk error < 2e-6). The capability runs in a sandbox with no
network, no files other than its inputs, no simulator access and no other process. It cannot see object or rack poses,
contacts or the success check: it must work from the images, the robot state and geometry.

YOUR ACCESS (tools). Acquisition evidence in /evidence (read-only, in run_python): one directory per acquisition case
(a failed episode of the policy, replayed up to the trigger) with history.npz and trigger_obs.npz (the exact inputs of
reset() and of the first step()); load_npz(path) returns the nested dict; /evidence/index.json lists the cases. In
run_python, show(img) returns an image to you (at most 4 per call, at most 640x480 each). check_program runs your latest
version offline on one case (reset + first step, chunk validated). test_program runs it in the simulator on up to
{cases_per_call} cases per call (about 3 minutes per case plus 2-3 minutes of start-up per call): the recorded actions
are replayed to the trigger, your capability runs, then the policy continues for {stop_after} steps after your
capability ends; you get the official success flag, your statuses / evidence strings / rejections and a contact sheet of
head-camera frames. Budget: at most {max_test_calls} test_program calls and {max_eps} simulated cases in total, {max_turns}
turns, ${max_cost} of model usage (estimated before each request; the session ends when the next request might not
fit). The replay is approximate (about 1 mm), the simulator is not bitwise repeatable across runs, and success after
your handoff also depends on the policy. Your capability will later be evaluated on DIFFERENT scenes (other mug and rack
placements), so do not tune it to the cases you can see. Save early and often: the last saved version is the result.
When you are done, call finish with a summary of how the capability works and what you verified."""

TOOLS = [
    {"name": "run_python", "description": "Run Python in your persistent analysis sandbox (numpy, scipy, cv2, PIL, scale001_m3_kin). /evidence holds the cases; load_npz(path) loads an npz as a nested dict; show(img) returns an RGB uint8 image to you. Prints are returned (last 8000 characters).",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "save_program", "description": "Save a version of the capability (one Python file defining class RecoveryCapability). Statically checked, never run on the host.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "check_program", "description": "Offline check of the latest saved version on one evidence case: reset(history) and the first step(trigger observation) in the capability sandbox; the returned chunk is validated as at run time. No simulator.",
     "input_schema": {"type": "object", "properties": {"case": {"type": "string"}}, "required": ["case"], "additionalProperties": False}},
    {"name": "test_program", "description": "Run the latest saved version in the simulator on acquisition cases (replay to the trigger, your capability, then the policy). Returns success flags, invocation logs and contact sheets.",
     "input_schema": {"type": "object", "properties": {"cases": {"type": "array", "items": {"type": "string"}}}, "required": ["cases"], "additionalProperties": False}},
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
    if not any(isinstance(n, ast.ClassDef) and n.name == "RecoveryCapability" for n in tree.body):
        bad.append("no top-level class RecoveryCapability")
    return bad


class Counter:
    """What ag001_coder.Synthesis reads from its 'server': simulator usage counters."""
    skill_executions = 0
    calls = 0


def cost_bound(cfg, system, messages, tools, prev):
    """Pessimistic cost of the next request. Text at 2.5 characters per token, images at IMG_TOKENS each; the part of
    the prompt already sent in the previous request is priced as a cache read unless more than GAP_S seconds passed,
    everything else as a cache write (the highest input price); plus a full max_tokens output."""
    p = PRICES[cfg["model"]]
    n_img = [0]

    def strip(x):
        if isinstance(x, dict):
            if x.get("type") == "image":
                n_img[0] += 1
                return None
            return {k: strip(v) for k, v in x.items()}
        if isinstance(x, list):
            return [strip(v) for v in x]
        if hasattr(x, "model_dump"):
            return strip(x.model_dump())
        return x
    chars = len(system) + len(json.dumps(tools)) + len(json.dumps(strip(messages), default=str))
    toks = chars / 2.5 + n_img[0] * IMG_TOKENS
    cached = prev["tokens"] if prev and time.time() - prev["t"] <= GAP_S else 0.0
    return (cached * p["cache_read"] + max(0.0, toks - cached) * p["cache_write"] + cfg["max_tokens"] * p["output"]) / 1e6, toks


class ToolHost:
    """scale001_m3_toolhost.py in the policy environment, started without any ANTHROPIC* variable."""

    def __init__(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
        self.p = subprocess.Popen([str(POLICY_PY), str(ROOT / "scale001_m3_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))

    def __call__(self, op, **kw):
        self.p.stdin.write(json.dumps({"op": op, **kw}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the tool host exited")
        r = json.loads(line)
        if "host_error" in r:
            raise RuntimeError(r["host_error"])
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def _img(b64, media_type="image/png"):
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}


class Synthesis(C1.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, **cfg):
        super().__init__(run_dir, Counter(), model_step, **{**DEFAULTS, **cfg})
        self.host = host or ToolHost()
        self.bounds = self.host("bounds")["bounds"]
        self.test_calls = 0
        self.guard_log = []
        self.cases = {c["case"]: c for c in json.loads(CASES.read_text())["cases"]}

    def system(self):
        B, c = self.bounds, self.cfg
        kw = dict(inv_steps=B["invocation_steps"], max_chunk=B["max_chunk"], lo=[round(x, 2) for x in B["lo"]], hi=[round(x, 2) for x in B["hi"]], max_step=B["max_arm_step_rad"], min_z=B["min_tcp_z_m"],
                  call_s=f"{B['call_timeout_s']:.0f}", inv_s=f"{B['invocation_compute_s']:.0f}", max_inv=B["max_invocations"], imports=", ".join(ALLOWED), cases_per_call=c["max_test_cases_per_call"],
                  stop_after=c["stop_after_capability"], max_test_calls=c["max_test_calls"], max_eps=c["max_skill_executions"], max_turns=c["max_turns"], max_cost=f"{c['max_cost_usd']:.2f}")
        text = TASK
        for k, v in kw.items():                         # explicit placeholders (the text itself contains braces)
            text = text.replace("{" + k + "}", str(v))
        return text

    # ---- tools
    def tool(self, name, args):
        self.counts[name] = self.counts.get(name, 0) + 1
        if name == "run_python":
            r = self.host("run_python", code=str(args.get("code", "")))
            if r["images"]:
                return [{"type": "text", "text": r["text"]}] + [_img(d, "image/jpeg") for d in r["images"]], r["is_error"]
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
        if name in ("check_program", "test_program") and not self.versions:
            return "No program has been saved yet.", True
        ver = self.versions[-1] if self.versions else None
        prog = None if ver is None else (self.dir / "programs" / f"v{ver['version']}.py").resolve()
        if name == "check_program":
            case = str(args.get("case", ""))
            if case not in self.cases:
                return f"Unknown case. Cases: {sorted(self.cases)}", True
            work = (self.dir / "checks" / f"v{ver['version']}_{case}_{self.counts[name]}").resolve()
            r = self.host("check", program=str(prog), case=case, work=str(work))["result"]
            return json.dumps(r, default=str)[:8000], r.get("stage") != "done"
        if name == "test_program":
            ids = [c for c in args.get("cases") or [] if c in self.cases][: self.cfg["max_test_cases_per_call"]]
            if not ids:
                return f"Give acquisition case ids (at most {self.cfg['max_test_cases_per_call']} per call): {sorted(self.cases)}", True
            if self.test_calls >= self.cfg["max_test_calls"]:
                return "The test_program budget is used up (no more simulator calls).", True
            ids = ids[: max(0, self.cfg["max_skill_executions"] - self.server.skill_executions)]
            if not ids:
                return "The simulated-case budget is used up.", True
            self.test_calls += 1
            self.server.calls += 1
            self.server.skill_executions += len(ids)
            label = f"{self.cfg.get('label_prefix', 'b')}_test{self.test_calls}_v{ver['version']}"
            r = self.host("test", program=str(prog), cases=ids, label=label, stop_after=self.cfg["stop_after_capability"])
            res = r["result"]
            if res is None:
                return "The simulator run failed before producing results (infrastructure; reported to the operator): " + r["detail"], True
            for x in res["results"]:
                rec = {"origin": "agent test_program", "case": x["case"], "program_version": ver["version"], "success": x["success"], "admissible": x["admissible"], "label": label}
                ver["tests"].append(rec)
                self.tests.write(json.dumps(rec) + "\n")
                self.tests.flush()
            text = json.dumps({"results": [{k: v for k, v in x.items() if k != "sheet"} for x in res["results"]], "not_run": res["not_run"], "wall_s": res["wall_s"]}, default=str)[-12000:]
            blocks = [{"type": "text", "text": text}]
            for x in res["results"]:
                if x.get("sheet_steps") and Path(x["sheet"]).exists():
                    blocks += [{"type": "text", "text": f"contact sheet {x['case']}: head camera at steps {x['sheet_steps']}"}, _img(base64.b64encode(Path(x["sheet"]).read_bytes()).decode())]
            return blocks, False
        return f"unknown tool {name}", True

    # ---- the loop of ag001_coder.Synthesis.autonomous with the pre-call guard
    def autonomous(self):
        messages = [{"role": "user", "content": "Begin. The acquisition cases are listed in /evidence/index.json."}]
        end, prev = None, None
        while end is None:
            end = self.over_budget()
            if end:
                break
            bound, toks = cost_bound(self.cfg, self.system(), messages, TOOLS, prev)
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
                except Exception as e:  # a harness fault is reported to the agent as a failed tool call, never swallowed silently
                    out, is_err = f"tool failed: {type(e).__name__}: {e}"[:400], True
                logged = out if isinstance(out, str) else json.dumps([x if x.get("type") != "image" else {"type": "image", "bytes_b64": len(x["source"]["data"])} for x in out])
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=logged[:6000])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
        out = self._close("autonomous", end)
        out.update(guard_log=self.guard_log, test_calls=self.test_calls)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    def _close(self, mode, end):
        self.host.close()
        return super()._close(mode, end)


def record_cost(what, cost, run_dir, out):
    import ag005_coder as C5
    return C5.record_cost(LEDGER, what, cost, run_dir, out)


if __name__ == "__main__":
    cmd, run_dir = sys.argv[1], sys.argv[2]
    if cmd == "dryrun":                         # scripted model: every tool once, no API call, nothing booked
        case = json.loads(CASES.read_text())["cases"][0]["case"]
        hold = open(EXT / "out/m3/probes/hold.py").read()
        script = iter([
            C1.fake_response(("tool", "run_python", {"code": "import json\nidx = json.load(open('/evidence/index.json'))\nprint(len(idx['cases']), idx['cases'][0])\n"
                                                              "o = load_npz('/evidence/%s/trigger_obs.npz' % idx['cases'][0]['case'])\nshow(_np.concatenate([o['images'][c] for c in ('head_camera', 'left_camera', 'right_camera')], 1))\n"
                                                              "import os\nprint(open('/proc/1/environ').read().split(chr(0)))\ntry:\n    open('/evidence/x', 'w')\nexcept Exception as e:\n    print('write', type(e).__name__)"})),
            C1.fake_response(("tool", "save_program", {"code": "import socket\nclass RecoveryCapability: pass\n", "note": "must be rejected"})),
            C1.fake_response(("tool", "save_program", {"code": hold, "note": "hold probe"})),
            C1.fake_response(("tool", "check_program", {"case": case})),
            C1.fake_response(("tool", "test_program", {"cases": [case]})),
            C1.fake_response(("tool", "finish", {"summary": "dry run"}))])
        syn = Synthesis(run_dir, model_step=lambda system, messages, tools: next(script), label_prefix="a_dryrun")
        out = syn.autonomous()
        print(json.dumps({k: out.get(k) for k in ("end", "turns", "tool_calls", "estimated_cost_usd", "test_calls", "guard_log")}, indent=1, default=str))
        sys.exit(0)
    if cmd != "synthesize":
        sys.exit(__doc__)
    import campaign_budget
    if Path(run_dir).exists():
        sys.exit(f"{run_dir} exists; a paid session directory is never reused")
    if LEDGER.exists() and any(e["what"].startswith(EXPERIMENT) for e in json.loads(LEDGER.read_text())["entries"]):
        sys.exit("budget: the one authorized M3 paid session has already run; nothing was run")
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
        total = record_cost(f"{EXPERIMENT} M3-B capability acquisition session", cost, run_dir, out or {"usage": syn.usage_total, "turns": syn.turns, "end": "harness exception"})
        print(json.dumps({"end": out and out.get("end"), "turns": syn.turns, "estimated_cost_usd": round(cost, 4), "ledger_total_usd": total, "versions": len(syn.versions), "test_calls": syn.test_calls}, indent=1))
