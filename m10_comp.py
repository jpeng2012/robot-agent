#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_comp1, run m10c1_comp1: does component verification help an agent revise a perception component?
(user turn 33). No simulator, no robot motion, no candidate. IMPLEMENTED, NOT RUN: run() needs the user's written
authorization record. Quarantined: the task was chosen from Arm C, so nothing here may enter the primary library.

Three independent sessions (nothing shared). In each: request 1.. -> V0 (first write_component), a later request -> V1 (a
rewrite with no execution feedback), then the tools unlock and V2 = the submitted version. Protocol:
docs/scale001/m10/c1/comp1/protocol.json. Scoring (m10_comp_score) runs only after all sessions; this file never imports it.

  .venv/bin/python m10_comp.py manifest | feasibility | run"""
import base64
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import acquisition_budget_v2 as BV
import m10_comp_tools as T

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/comp1"
DATA = ROOT.parent / "external/scale001/out/m10c1_comp"
OUT = DATA / "runs"
STAGE, RUN = "c1_comp1", "m10c1_comp1"
AUTH = DOCS / "m10c1_comp1_authorization.json"
CAPS = {"sessions": 3, "session_usd_cap": 1.0, "api_usd_cap": 3.0, "session_requests_cap": 6, "model_requests_cap": 18, "simulator_runs_cap": 0, "gpu_h_cap": 0, "cpu_h_cap": 1.0,
        "storage_mb_cap": 20, "training": False, "downloads": 0}
CFG = {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 8000, "ttl": "5m", "request_timeout_s": 600, "max_requests": CAPS["model_requests_cap"]}
BATCH_CHARS, CALLS_PER_REQUEST, SANDBOX_S = 12000, 4, 400                  # text returned per request; executions per request; sandbox seconds per session
# Token reservation (docs/scale001/m10/c1/comp1/token_calibration.json): 1.5 characters per token (lowest archived value 1.76), 1,600 tokens per
# image (a 320x240 image is about 100), 300 for wrappers. From the second request on it is anchored on billed tokens, not estimated.
CPT, IMG_TOKENS, WRAP_TOKENS = 1.5, 1600, 300

HELPERS = '''
import math as _m, numpy as _n
HOLE_DEPTH_M = 0.025
CAMERAS = {"right_wrist": ((0.0, -0.25, 0.03), 40.0), "head": ((0.35, 0.22, 0.28), 45.0)}
W_FROM_B = _n.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
def tcp_rotation(eef_pose):
    a, b, c = [float(v) for v in eef_pose[3:6]]
    ca, sa, cb, sb, cc, sc = _m.cos(a), _m.sin(a), _m.cos(b), _m.sin(b), _m.cos(c), _m.sin(c)
    Rx = _n.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]); Ry = _n.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]); Rz = _n.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return W_FROM_B @ Rz @ Ry @ Rx
def camera(name, hw=(240, 320)):
    off, fovy = CAMERAS[name]
    c = _n.asarray(off, float) - _n.array([0.0, 0.0, HOLE_DEPTH_M]); u = lambda v: v / _n.linalg.norm(v)
    f = u(-c); x = u(_n.cross(f, [0.0, 0.0, 1.0])); y = _n.cross(x, f)
    return {"c": c, "R": _n.c_[x, y, -f], "F": (hw[0] / 2.0) / _m.tan(_m.radians(fovy) / 2.0), "hw": hw}
def project(P, cam):
    pc = (_n.atleast_2d(_n.asarray(P, float)) - cam["c"]) @ cam["R"]; z = -pc[:, 2]; h, w = cam["hw"]
    return _n.c_[w / 2.0 + cam["F"] * pc[:, 0] / z, h / 2.0 - cam["F"] * pc[:, 1] / z]
'''

SYSTEM = """You write and check a small software component. You have no robot and no simulator: only recorded observations, a sandbox and the tools below.

HOW THE SESSION WORKS (at most 6 replies from you; each reply is at most 8,000 tokens including your reasoning, and a cut-off write is lost, so keep components under about 150 lines)
1. Your first reply must call write_component once. That source is frozen as V0.
2. Your next reply must call write_component once: V1, your best improvement of V0 by reasoning alone. Nothing is executed before V1 is frozen, not even a syntax check. After that write, the same reply may already contain run_component and verify_component calls for w2 (recommended: replies are few).
3. Then all tools run. Test and verify your component, revise it, and finish with submit_component: that version is V2. If you never submit, the last version written is V2.
V0, V1 and V2 are kept and assessed later on observations you never see. Nothing about that assessment is reported to you, and no tool knows the correct answer. A check that agrees with itself is not proof of accuracy.
Tool calls in one reply run in order. Text returned per reply is limited to 12,000 characters and 2 images, executions to 4 per reply.

THE COMPONENT
Python source that defines component(obs) -> dict. Imports: numpy, scipy, cv2, PIL and the pure standard library (no files, no network). At most 10 s and 1 GB per call; one call per observation, no state between observations. obs = {"images": {name: uint8 RGB array 240x320x3}, other fields as listed}."""

TASK = """YOUR TASK
A robot arm holds a cylindrical peg (diameter 8 mm, about 50 mm long, 0.5 mm end chamfer) in a two-finger gripper above a vertical hole in a block. The peg can sit at some angle in the grip. Write a component that estimates the direction of the peg's axis.
Output: {"axis": [x, y, z] unit vector in the world frame pointing from the peg's free lower end up towards the gripper, or None to abstain; "sigma_deg": your own 1-sigma uncertainty of that direction in degrees}.
An application would rotate the wrist by the angle between your axis and the vertical. When you abstain it assumes the peg is aligned with the gripper axis. Accuracy of the direction in degrees is what matters; abstain where you would do worse than that assumption.

OBSERVATIONS
14 records r01 to r14, each with three observations: rNN/a, rNN/b (consecutive observations with the arm at rest at the same pose) and rNN/c (later, at a different pose of the arm, before any contact). Fields: images (head, right_wrist, left_wrist), eef_pose (x, y, z in m, then rx, ry, rz in rad, robot base frame), elapsed_s.
head and right_wrist are FIXED cameras that look at the hole; left_wrist has no calibration.

HELPERS already defined in the component's and the tests' namespace
tcp_rotation(eef_pose) -> 3x3 gripper rotation in the world frame; the gripper axis pointing up, away from the peg, is -tcp_rotation(eef_pose)[:, 2].
camera("head" | "right_wrist") -> {"c": centre, "R": 3x3 with columns right, up, backward, "F": focal length in pixels}; project(points_nx3, cam) -> nx2 pixel (column, row), where pixel j covers [j, j+1). Coordinates are metres relative to the centre of the hole's top, world axes, z up. The position of the hole in the robot's base frame is not known.

The two images below are the head and right_wrist images of r01/a."""

_S, _A = {"type": "string"}, lambda x: {"type": "array", "items": x}
TOOLS = [
    {"name": "list_permitted_data", "description": "The permitted observations with their non-image fields.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "write_component", "description": "Store a new version of the component: either the complete source in code, or base plus edits (each old text must occur exactly once in base). Versions are w1, w2, ... in order of writing and never change.",
     "input_schema": {"type": "object", "properties": {"code": _S, "base": _S, "edits": _A({"type": "object", "properties": {"old": _S, "new": _S}, "required": ["old", "new"]})}}},
    {"name": "run_component", "description": "Run your own test code in the sandbox with a stored version. Its namespace has the component's own functions, component, np, load(item) -> obs, ITEMS (the items you named, at most 8), print, and show(image, label) which returns an image to you. Up to 20 s; text is cut at 6,000 characters.",
     "input_schema": {"type": "object", "properties": {"version": _S, "items": _A(_S), "test_code": _S}, "required": ["version", "test_code"]}},
    {"name": "verify_component", "description": "Generic consistency checks of a stored version, at most 6 per call, 60 s together. Numbers only, with the assumption each rests on; none of them knows the right answer. Every check names output (a key of the component's result) and metric (angle_deg between 3-vectors, norm, or abs). "
     "repeat: pairs of items you say show the same state. uncertainty: pairs plus sigma (the key of the stated uncertainty). perturb: items, noise_sd (grey levels), trials. views: items, keep (lists of image names that remain). invariance: groups of items plus code defining quantity(out, obs), which you say is constant in a group. round_trip: code defining cases() -> list of (obs, expected).",
     "input_schema": {"type": "object", "properties": {"version": _S, "checks": _A({"type": "object", "properties": {
         "check": {"type": "string", "enum": sorted(T.ASSUMES)}, "output": _S, "metric": {"type": "string", "enum": ["angle_deg", "norm", "abs"]}, "pairs": _A(_A(_S)), "items": _A(_S), "groups": _A(_A(_S)),
         "keep": _A(_A(_S)), "sigma": _S, "noise_sd": {"type": "number"}, "trials": {"type": "integer"}, "code": _S}, "required": ["check", "output"]})}, "required": ["version", "checks"]}},
    {"name": "submit_component", "description": "Freeze a stored version as V2 and end the session.", "input_schema": {"type": "object", "properties": {"version": _S, "rationale": _S}, "required": ["version"]}}]
FROZEN0 = "Frozen as V0. Now write V1 (write_component, once): your best improvement by reasoning alone. Nothing has been executed."
FROZEN1 = "Frozen as V1. All tools now run."


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def fsha(p):
    return sha(Path(p).read_bytes())


def dev_index():
    """The development observations, public fields only."""
    return [{k: e[k] for k in ("id", "file", "elapsed_s", "eef_pose")} for e in json.loads((DOCS / "dev_manifest.json").read_text())["items"]]


def data_refusal():
    """The mounted directory must hold exactly the manifest's development files."""
    items = json.loads((DOCS / "dev_manifest.json").read_text())["items"]
    d = DATA / "dev"
    if not d.is_dir() or sorted(p.name for p in d.iterdir()) != sorted(e["file"] for e in items):
        return ["the development directory does not hold exactly the manifest's files"]
    return [f"dev file {e['file']} differs" for e in items if fsha(d / e["file"]) != e["sha256"] or (d / e["file"]).is_symlink()]


def first_message():
    img = lambda cam: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode((DATA / f"examples/r01_a_{cam}.png").read_bytes()).decode()}}
    return [{"type": "text", "text": TASK}, img("head"), img("right_wrist")]


def content_tokens(content):
    """Upper estimate of the prompt tokens of content blocks that I wrote: text at CPT, images at IMG_TOKENS."""
    n = [0]

    def strip(x):
        if isinstance(x, dict):
            if x.get("type") == "image":
                n[0] += 1
                return {"type": "image"}
            return {k: strip(v) for k, v in x.items()}
        return [strip(v) for v in x] if isinstance(x, list) else x
    chars = len(json.dumps(strip(content)))
    return math.ceil(chars / CPT) + IMG_TOKENS * n[0] + WRAP_TOKENS


def first_tokens():
    return content_tokens([{"system": SYSTEM, "tools": TOOLS}, *first_message()])


def bound(tokens):
    return BV.request_bound_usd(CFG["model"], tokens, CFG["max_tokens"], CFG["ttl"])


GROW = CFG["max_tokens"] + math.ceil((BATCH_CHARS * 1.1 + 2500) / CPT) + 2 * IMG_TOKENS + WRAP_TOKENS  # most one request can add to the next prompt: full output + a full result batch (10% JSON escapes, wrappers, status)


class Session:
    """step(system, messages, tools, plan) -> provider response (real: m10_c1.acq_step, metered; tests: a mock)."""

    def __init__(self, out_dir, tools, step):
        self.dir, self.tools, self.step = Path(out_dir), tools, step
        self.dir.mkdir(parents=True)
        self.frozen, self.requests, self.cost, self.sandbox_s = {}, [], 0.0, 0.0
        self.verified_pending, self.verified_delivered, self.billing_halt, self.submitted = False, False, None, False
        self.images = 0

    def log(self, **kw):
        with open(self.dir / "journal.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **kw}, default=str) + "\n")

    def freeze(self, name, v):
        self.frozen[name] = {"written": v["version"], "sha256": v["sha256"]}
        (self.dir / f"{name}.py").write_text(v["src"])

    # ---------------------------------------------------------------- one tool call -> (text, images, is_error)
    def call(self, name, a, ctx):
        t = self.tools
        unlocked = "v1" in self.frozen
        try:
            if name == "list_permitted_data":
                return t.list_data(), [], False
            if name == "write_component":
                if not unlocked and ctx["wrote"]:
                    return "One write per reply until V1 is frozen; nothing was stored.", [], True
                v = t.write(a.get("code"), a.get("base"), a.get("edits"))
                ctx["wrote"] = True
                if "v0" not in self.frozen:
                    self.freeze("v0", v)
                    return f"Stored as {v['version']}. " + FROZEN0, [], False
                if not unlocked:
                    self.freeze("v1", v)
                    return f"Stored as {v['version']}. " + FROZEN1, [], False
                return f"Stored as {v['version']}.", [], False
            if name not in ("run_component", "verify_component", "submit_component"):
                return "Unknown tool.", [], True
            if not unlocked:
                return "Not available until V1 is frozen.", [], True
            if name == "submit_component":
                v = a.get("version")
                t.source(v)
                self.freeze("v2", next(x for x in t.versions if x["version"] == v))
                self.submitted = True
                return "Submitted.", [], False
            if ctx["last"]:
                return "Not run: this was the last reply.", [], True
            if ctx["runs"] >= CALLS_PER_REQUEST or self.sandbox_s >= SANDBOX_S:
                return "Not run: the execution limit is used up.", [], True
            ctx["runs"] += 1
            t0 = time.time()
            try:
                if name == "run_component":
                    text, imgs = t.run(a.get("version"), a.get("test_code"), a.get("items"))
                    return text, imgs, False
                text = t.verify(a.get("version"), a.get("checks"))
                ctx["verified"] = True
                return text, [], False
            finally:
                self.sandbox_s += time.time() - t0
        except T.ToolError as e:
            return f"Refused: {e}", [], True

    def results(self, r, last):
        """The user message answering every tool call of one response, within the per-request limits."""
        calls = [b for b in r.content if b.type == "tool_use"]
        ctx, blocks, left, pics = {"wrote": False, "runs": 0, "verified": False, "last": last}, [], BATCH_CHARS, 2
        for i, b in enumerate(calls):
            if self.submitted:
                break
            if r.stop_reason == "max_tokens" and i == len(calls) - 1:
                text, imgs, err = "Your reply was cut off at the output limit during this call; it was not run and nothing was stored.", [], True
            else:
                text, imgs, err = self.call(b.name, b.input if isinstance(b.input, dict) else {}, ctx)
            text = text if len(text) <= max(left, 200) else text[:max(left, 200)] + "\n[cut: this reply's text limit]"
            left -= len(text)
            content = [{"type": "text", "text": text}]
            for label, jpg in imgs[:pics]:
                pics -= 1
                self.images += 1
                (self.dir / f"image_{len(self.requests)}_{self.images}.jpg").write_bytes(jpg)
                content += [{"type": "text", "text": f"image: {label}"}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpg).decode()}}]
            blocks.append({"type": "tool_result", "tool_use_id": b.id, "content": content, **({"is_error": True} if err else {})})
            self.log(kind="tool", request=len(self.requests), name=b.name, input=b.input, text=text, images=len(imgs), error=err)
        self.verified_pending = ctx["verified"]
        return blocks

    def run(self):
        messages, toks, end = [{"role": "user", "content": first_message()}], first_tokens(), None
        try:
            while end is None:
                n = len(self.requests) + 1
                plan = {"max_tokens": CFG["max_tokens"], "ttl": CFG["ttl"], "bound_usd": round(bound(toks), 6), "est_prompt_tokens": toks}
                if n > CAPS["session_requests_cap"] or self.cost + plan["bound_usd"] > CAPS["session_usd_cap"]:
                    end = "request ceiling" if n > CAPS["session_requests_cap"] else "budget: the next request's bound does not fit"
                    break
                # decided before dispatch, so the notice inside this request and the tool rule after it agree
                last = n == CAPS["session_requests_cap"] or self.cost + plan["bound_usd"] + bound(toks + GROW) > CAPS["session_usd_cap"]
                if n > 1:                                                  # the unsent last user message only: the earlier prefix never changes; its size is inside WRAP_TOKENS
                    messages[-1]["content"].append({"type": "text", "text": f"[reply {n} of at most 6]" + (" THIS MAY BE YOUR LAST REPLY: write your final version or submit; nothing else will run." if last else "")})
                req = {"n": n, "t_start": round(time.time(), 3), "plan": plan, "last": last}
                self.requests.append(req)
                self.verified_delivered |= self.verified_pending
                try:
                    r = self.step(SYSTEM, messages, TOOLS, plan)
                except BaseException as e:
                    import m8_meter as MT
                    refused = isinstance(e, MT.Refused)
                    self.cost += 0 if refused else plan["bound_usd"]
                    req["error"] = type(e).__name__
                    end = "the meter refused; nothing was sent" if refused else f"provider failure ({type(e).__name__}), charged at its bound"
                    if not isinstance(e, Exception):
                        raise
                    break
                u = r.usage.model_dump()
                cost, why = BV.usage_cost_v2(CFG["model"], u)
                self.cost += plan["bound_usd"] if cost is None else cost
                billed = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                req["response"] = {"stop_reason": r.stop_reason, "usage": u, "charged_usd": cost, "unpriced": why, "billed_prompt_tokens": billed, "above_token_estimate": billed > toks}
                self.log(kind="assistant", request=n, stop_reason=r.stop_reason, text=[b.text for b in r.content if b.type == "text"], tools=[b.name for b in r.content if b.type == "tool_use"])
                if cost is None or cost > plan["bound_usd"] + 1e-9:
                    self.billing_halt = end = "billing halt: unpriced usage or a charge above its bound"
                    break
                calls = [b for b in r.content if b.type == "tool_use"]
                if not calls and (r.stop_reason == "refusal" or not any(b.type == "text" for b in r.content) or "v1" in self.frozen):
                    end = f"model stopped ({r.stop_reason})"
                    break
                new = self.results(r, last) if calls else [{"type": "text", "text": "Please answer with a tool call: write_component."}]
                if self.submitted:
                    end = "submitted"
                    break
                messages += [{"role": "assistant", "content": r.content}, {"role": "user", "content": new}]
                toks = billed + u["output_tokens"] + content_tokens(new)
        except BaseException as e:
            end = f"interrupted ({type(e).__name__})"
            raise
        finally:
            if "v1" in self.frozen and "v2" not in self.frozen:
                self.freeze("v2", self.tools.versions[-1])
            rec = {"end": end, "valid": {"v0", "v1", "v2"} <= set(self.frozen) and self.verified_delivered, "verification_result_delivered": self.verified_delivered, "submitted": self.submitted,
                   "frozen": self.frozen, "versions": [{k: v[k] for k in ("version", "sha256")} for v in self.tools.versions], "requests": self.requests, "cost_usd": round(self.cost, 6),
                   "sandbox_s": round(self.sandbox_s, 1), "billing_halt": self.billing_halt, "stage": STAGE, "promotion_eligible": False}
            (self.dir / "session_record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec


# ------------------------------------------------------------------ budget, manifest, authorization, run
def feasibility(used=3500, batch=4000):
    """Requests per session: worst case (cold cache, full output, full batches) and an expected-like case (warm 5-minute cache)."""
    p, worst, spent, b, exp = first_tokens(), [], 0.0, 0, []
    while len(worst) < 6 and sum(worst) + bound(p) <= CAPS["session_usd_cap"]:
        worst.append(round(bound(p), 4))
        p += GROW if len(worst) > 1 else CFG["max_tokens"] + 1000          # the first reply only gets an acknowledgement
    p, prev, P = first_tokens(), 0, BV.PRICES_V2[CFG["model"]]
    for n in range(6):
        if spent + bound(p) > CAPS["session_usd_cap"]:
            break
        c = (prev * P["cache_read"] + (p - prev) * P["cache_write_5m"] + used * P["output"]) / 1e6
        spent, prev, p = spent + c, p, p + used + (batch if n > 1 else 400)
        exp.append(round(c, 4))
    return {"first_prompt_bound": first_tokens(), "growth_bound_tokens": GROW, "worst_case": {"requests": len(worst), "usd": worst, "total_usd": round(sum(worst), 4)},
            "expected_like": {"requests": len(exp), "usd": exp, "total_usd": round(spent, 4), "assumes": f"{used} output tokens, {batch} result tokens per request, cache hits"},
            "aggregate_worst_case_usd": round(3 * sum(worst), 4), "aggregate_cap_usd": CAPS["api_usd_cap"], "minimum_requests_for_a_valid_session": "3 if the V1 reply already calls verify_component, else 4"}


def manifest():
    mods = ["m10_comp.py", "m10_comp_tools.py", "m10_comp_worker.py", "m10_comp_data.py", "m10_comp_score.py", "m10_c1.py", "m8_meter.py", "acquisition_harness_v2.py", "acquisition_budget_v2.py",
            "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py"]
    docs = ["dev_manifest.json", "withheld_manifest.json", "scoring_freeze.json", "protocol.json"]
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: fsha(ROOT / m) for m in mods}, "documents_sha256": {d: fsha(DOCS / d) for d in docs}, "system_sha256": sha(SYSTEM),
                                  "tools_sha256": sha(json.dumps(TOOLS, sort_keys=True)), "helpers_sha256": sha(HELPERS), "first_message_sha256": sha(json.dumps(first_message(), sort_keys=True)),
                                  "cfg": CFG, "caps": CAPS, "tool_limits": T.LIMITS, "batch_chars": BATCH_CHARS, "calls_per_request": CALLS_PER_REQUEST, "sandbox_s_per_session": SANDBOX_S,
                                  "token_rule": {"cpt": CPT, "per_image": IMG_TOKENS, "wrapper": WRAP_TOKENS}, "quarantine_root": "external/scale001/out/m10c1_comp/runs"}))


def authorization_refusal(a):
    want = {**CAPS, "stage": STAGE, "run": RUN, "promotion_eligible": False, "launch_manifest": manifest()}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    return bad


def run(transport=None):
    """The paid experiment. Every check precedes the run directory. transport is for the CPU tests; the CLI passes none."""
    import acquisition_harness_v2 as H
    import m10_c1 as C
    import m8_meter as MT
    if not AUTH.exists():
        sys.exit("no c1_comp1 authorization record; nothing was run")
    a, d = json.loads(AUTH.read_text()), OUT / RUN
    bad = authorization_refusal(a) + data_refusal()
    if bad:
        sys.exit(f"no valid c1_comp1 authorization or data ({'; '.join(bad)}); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    d.mkdir(parents=True)
    (d / "QUARANTINE.json").write_text(json.dumps({"stage": STAGE, "task_selected_from_oracle_assisted_evidence": True, "promotion_eligible": False, "agent_store_eligible": False}, indent=1) + "\n")
    (d / "launch_manifest.json").write_text(json.dumps(a["launch_manifest"], indent=1) + "\n")
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": a["authorized_by"], "api_usd": CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    step = C.acq_step(meter, CFG, transport or H.claude_step_v2(CFG, d / "provider_log.jsonl"))
    recs, end = [], "complete"
    try:
        for k in range(1, CAPS["sessions"] + 1):
            recs.append(Session(d / f"session_{k}", T.Tools(DATA / "dev", dev_index(), HELPERS), step).run())
            if recs[-1]["billing_halt"]:
                end = "billing halt"
                break
    except BaseException as e:
        end = f"interrupted ({type(e).__name__})"
        raise
    finally:
        out = {"stage": STAGE, "run": RUN, "end": end, "promotion_eligible": False, "sessions": [{k: r[k] for k in ("end", "valid", "cost_usd")} for r in recs], "api_meter_total": meter.since(0), "api_meter_head": meter.head()}
        (d / "run_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    f = {"manifest": manifest, "feasibility": feasibility, "run": run}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1, default=str) if f else __doc__)
