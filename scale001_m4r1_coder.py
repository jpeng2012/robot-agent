#!/usr/bin/env python3
"""SCALE001-M4 acquisition harness for restore_block_stack/1 (PREPARED in M4-R1; the paid session is NOT authorized).
Adapter over AG001's coding-agent loop exactly as the M3 harness (scale001_m3_coder.py, unchanged, imported): the loop
with the pre-call cost guard is M3's (copied, as P1/P2 did, to pass this module's tool list); run_python and
save_program (M3 static check) are M3's; new are the task text, score_program on the constructed-scene acquisition
items (scale001_m4r1_scorer.py through scale001_m4r1_toolhost.py) and the generic automatic scoring
(acquisition_autoscore.AutoScore, M4-R0).

  .venv/bin/python scale001_m4r1_coder.py dryrun <out_dir>       scripted model, fake tool host: no API call, no simulator
  (no `synthesize` command: a paid session needs a separate authorization, a verified balance and its own budget file)

Tools: run_python (M3 analysis sandbox; /evidence = acquisition evidence), save_program (static check first; every valid
save is scored automatically while the score budget remains), score_program (acquisition pool only; any other
partition is refused), finish."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import acquisition_autoscore as AS  # noqa: E402
import ag001_coder as C1  # noqa: E402
import scale001_m3_coder as M3  # noqa: E402
from robot_agent.coding_agent import estimate_cost  # noqa: E402

COND = "acquisition"                              # the only partition this harness can score
DEFAULTS = {**M3.DEFAULTS, "max_cost_usd": 3.0, "max_turns": 60, "max_score_calls": 12, "max_saves": 16, "label_prefix": "a1"}

TASK = """\
You are writing a corrective execution capability, restore_block_stack, for a simulated bimanual robot (two 6-joint
arms with parallel grippers, RoboTwin "aloha-agilex", task stack_blocks_three). A frozen vision-language-action policy
(pi0.5) normally controls the robot. The task: move three coloured cubes (about 5 cm) to the middle of the table and
stack them in the order the instruction states (bottom, middle, top). The episode succeeds when the simulator's
official check sees the full stack with both grippers open (you cannot see that check). Episodes are limited to 1200
steps.

A frequent failure: the policy places the middle block on the bottom block, releases it, and the middle block then
slides or tips off; the policy does not restore it and the episode fails. Your capability is invoked by a RUNTIME
trigger only: {settle} steps after each of the policy's gripper openings from the second one on (at most {max_inv}
invocations per episode). Nobody tells you whether anything is wrong: most invocations happen while the stack is
fine, and then the right action is to return "abstain" at once. When a block that was stacked has come off, your
capability should restore that stack relation (for example: find the block, grasp it, put it back on its base, verify,
retreat) without disturbing the blocks that are placed correctly, and then give control back. It does not have to
finish the task: after it returns any status other than "continue", the policy continues from the current scene with
its original instruction. Doing nothing is always safe; a capability that disturbs episodes the policy would have
completed is worse than none.

Deliverable: one Python file defining

    class RecoveryCapability:
        def reset(self, instruction, history): ...      # once per invocation, before the first step
        def step(self, observation, remaining_budget):  # whenever the previous chunk has been executed
            return {"actions": <array (k, 14) or None>, "status": "continue" | "completed" | "failed" | "abstain" | "handoff", "evidence": "<short text>"}

ACTIONS. Each action is a 14-D ABSOLUTE joint target [left joints 1-6, left gripper, right joints 1-6, right gripper];
gripper 1.0 = open, 0.0 = closed. One action per environment step; the commanded state equals the target after the
step, the measured joints lag slightly, a closing gripper stops earlier on an object. "continue" needs 1..{max_chunk}
actions. Every chunk is checked before execution, and a violation REJECTS the whole chunk and ends the invocation
(nothing is clipped):
  arm joint bounds  lo {lo}
                    hi {hi}   (gripper entries in [0, 1])
  per step          each arm joint at most {max_step} rad from the previous target (the first action of a chunk from
                    observation["joint_cmd"])
  TCP height        the commanded TCP of BOTH arms (forward kinematics) at z >= {min_z} m (the table top is at about
                    0.74 m; a cube resting on the table has its centre at about 0.765 m)
  chunk length      <= remaining_budget; per invocation at most {inv_steps} steps; at most {call_s} s per call and
                    {inv_s} s of your own compute per invocation. There is no collision checking: do not sweep the arm
                    through the stack.

OBSERVATION (dict of numpy arrays): step; instruction (str); images/{head_camera,left_camera,right_camera}
(240x320x3 uint8 RGB, exactly what the policy sees; head camera fixed above/behind the table, the others on the
wrists); joint_cmd (14, commanded); joint_measured (12, measured arm joints); gripper_cmd (2); gripper_measured (2,
measured finger opening normalized 0 closed .. 1 open); finger_m (2, metres); tcp_pose/{left,right} ([x y z qw qx qy
qz], world frame); cameras/<cam>/K (3x3), cameras/<cam>/E (3x4 world->camera, OpenCV), cameras/<cam>/cam2world_gl
(4x4); last_action (14). No depth, no object poses, no segmentation.
HISTORY (dict): instruction; robot/{base_pose, urdf, bounds_lo, bounds_hi, max_arm_step_rad, min_tcp_z_m};
trace/{step, action, joint_cmd} (every step since the episode start); gripper_events/{step, arm, to};
trigger/{trigger_step, release_step, release_index, invocation}; frames (always empty: observe through step()).

AVAILABLE TO THE CAPABILITY: imports {imports}. scale001_m3_kin (source at /sandbox/lib/scale001_m3_kin.py):
Kinematics(history["robot"]["urdf"], history["robot"]["base_pose"]) with fk(side, q6) -> {"link6", "tcp"} 4x4 world
frames, jacobian, ik(side, T_goal, q_init, orientation=True, ...) (damped least squares), project(K, E, p_world) and
backproject_ray(K, E, uv); validated against the simulator (fk error < 2e-6). The capability runs in a sandbox with no
network, no files other than its inputs, no simulator access and no other process.

YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per acquisition item with history.npz and
trigger_obs.npz (the exact inputs of reset() and of the first step()); load_npz(path) returns the nested dict;
/evidence/index.json lists the items. show(img) returns an image to you (at most 4 per call). Every version you save
that passes the static check is SCORED AUTOMATICALLY on all acquisition items while the score budget lasts
({max_score} scores; score_program re-scores the latest version and is charged the same way). A score runs your
capability in the simulator on each item: the scene is set to the recorded situation at a trigger (some with a block
knocked off the stack, some with the stack intact), your capability runs under the real limits, then the robot holds
still for a moment. You get per item only a category (restored / not_restored / base_disturbed / intact_kept /
intact_broken / rejected_action), how your invocation ended, the steps you used, the number of blocks lifted and your
own last evidence string; plus totals. You never get coordinates. At most {max_saves} saves, {max_turns} turns,
${max_cost} of model usage (estimated before each request). Your capability will later be evaluated in full episodes
on DIFFERENT scenes, so do not tune it to the items you can see. When you are done, call finish with a summary of how
the capability works and what you verified."""

TOOLS = [M3.TOOLS[0], M3.TOOLS[1],
         {"name": "score_program", "description": "Score the latest saved version on the acquisition items (simulator). Charged to the score budget. Only the acquisition pool exists.",
          "input_schema": {"type": "object", "properties": {"condition": {"type": "string"}}, "additionalProperties": False}},
         M3.TOOLS[-1]]


class ToolHost(M3.ToolHost):
    """scale001_m4r1_toolhost.py in the policy environment, started without any ANTHROPIC* variable."""

    def __init__(self, items, evidence):
        import os
        import subprocess
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "M4_ACQ_ITEMS": str(items), "M4_ACQ_EVIDENCE": str(evidence)}
        self.p = subprocess.Popen([str(M3.POLICY_PY), str(ROOT / "scale001_m4r1_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


class Synthesis(M3.Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, **cfg):
        C1.Synthesis.__init__(self, run_dir, M3.Counter(), model_step, **{**DEFAULTS, **cfg})
        self.host = host
        self.bounds = self.host("bounds")["bounds"]
        self.test_calls, self.score_calls, self.guard_log, self.cases = 0, 0, [], {}

    def system(self):
        B, c = self.bounds, self.cfg
        kw = dict(settle=50, inv_steps=B["invocation_steps"], max_chunk=B["max_chunk"], lo=[round(x, 2) for x in B["lo"]], hi=[round(x, 2) for x in B["hi"]],
                  max_step=B["max_arm_step_rad"], min_z=B["min_tcp_z_m"], call_s=f"{B['call_timeout_s']:.0f}", inv_s=f"{B['invocation_compute_s']:.0f}", max_inv=B["max_invocations"],
                  imports=", ".join(M3.ALLOWED), max_score=c["max_score_calls"], max_saves=c["max_saves"], max_turns=c["max_turns"], max_cost=f"{c['max_cost_usd']:.2f}")
        text = TASK
        for k, v in kw.items():
            text = text.replace("{" + k + "}", str(v))
        return text

    def tool(self, name, args):
        if name in ("check_program", "test_program"):
            return f"unknown tool {name}", True
        if name != "score_program":
            return super().tool(name, args)
        self.counts[name] = self.counts.get(name, 0) + 1
        if str(args.get("condition", COND)) != COND:
            return "Only the acquisition items are available to you; no other partition can be scored here.", True
        if not self.versions:
            return "No program has been saved yet.", True
        if self.score_calls >= self.cfg["max_score_calls"]:
            return "The score budget is used up.", True
        self.score_calls += 1
        ver = self.versions[-1]
        prog = (self.dir / "programs" / f"v{ver['version']}.py").resolve()
        r = self.host("score", program=str(prog), label=f"{self.cfg['label_prefix']}_score{self.score_calls}_v{ver['version']}")
        if r.get("result") is None:
            return "The simulator run failed before producing a score (infrastructure; reported to the operator; charged): " + str(r.get("detail"))[:400], True
        res = r["result"]
        ver.setdefault("scores", []).append({"score_call": self.score_calls, "selection_D": res.get("selection_D"), "eligible": res.get("eligible")})
        return json.dumps({k: v for k, v in res.items() if k in ("criteria", "selection_D", "eligible", "outcomes", "harness_error")}, default=str), False

    def autonomous(self):                               # M3's loop with this module's TOOLS (as P1 / P2)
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
                logged = out if isinstance(out, str) else json.dumps([x if x.get("type") != "image" else {"type": "image", "bytes_b64": len(x["source"]["data"])} for x in out])
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=logged[:6000])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
        out = self._close("autonomous", end)
        out.update(guard_log=self.guard_log, score_calls=self.score_calls, lineage=self.versions)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


EVAL_FILES = [ROOT / f for f in ("scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_toolhost.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py",
                                 "scale001_m3_sidecar.py", "scale001_m3_toolhost.py", "src/robot_agent/code_sandbox.py")]


class M4AutoScore(AS.AutoScore, Synthesis):
    def __init__(self, run_dir, model_step=None, host=None, items=(), max_saves=None, selection_rule="scored_in_session", **cfg):
        Synthesis.__init__(self, run_dir, model_step=model_step, host=host, **cfg)
        self.autoscore_setup(AS.evaluation_hash(EVAL_FILES, list(items), {"condition": COND, "harness": "scale001_m4r1_coder"}),
                             max_saves if max_saves is not None else self.cfg["max_saves"], selection_rule, condition=COND)


# ------------------------------------------------------------------ scripted dry run (no API call, no simulator)

class FakeHost:
    """Stands in for scale001_m4r1_toolhost (acquisition pool only). Records every request it receives."""
    def __init__(self):
        self.calls = []

    def __call__(self, op, **kw):
        self.calls.append({"op": op, **{k: v for k, v in kw.items() if k != "code"}})
        if op == "bounds":                          # the frozen bounds, read in the policy environment (this process has no numpy)
            import subprocess
            p = subprocess.run([str(M3.POLICY_PY), "-c", "import json, scale001_m3_runtime as R; print(json.dumps(R.BOUNDS))"], capture_output=True, text=True, cwd=str(ROOT))
            return {"bounds": json.loads(p.stdout.strip().splitlines()[-1])}
        if op == "run_python":
            return {"text": "1", "is_error": False, "images": []}
        if op == "score":
            n = sum(c["op"] == "score" for c in self.calls)
            return {"result": {"criteria": {"restored_disrupted": {"value": 0.1 * n}, "intact_kept": {"value": 1.0}}, "selection_D": round(1 - 0.05 * n, 3), "eligible": True,
                               "outcomes": {"counts": {"not_restored": 8 - n, "restored": n}, "items": {"acq/n01": {"outcome": "not_restored"}}}}}
        return {"host_error": f"unsupported op {op}"}

    def close(self):
        pass


CAP_ABSTAIN = "class RecoveryCapability:\n    def reset(self, instruction, history):\n        pass\n\n    def step(self, observation, remaining_budget):\n        return {'actions': None, 'status': 'abstain', 'evidence': 'v'}\n"


def _variant(k):
    return CAP_ABSTAIN + f"\n# variant {k}\n"


def T(name, **a):
    return ("tool", name, a)


SCENARIOS = {
    "normal": dict(cfg=dict(max_score_calls=2, max_saves=4), seq=[
        T("run_python", code="print(1)"), T("save_program", code=CAP_ABSTAIN, note="v1"),
        T("save_program", code="import os\nclass RecoveryCapability: pass\n", note="statically invalid: neither saved nor scored"),
        T("save_program", code=CAP_ABSTAIN, note="identical to v1"), T("score_program", condition="development"),
        T("save_program", code=_variant(2), note="v2"), T("save_program", code=_variant(3), note="v3 after the budget"), T("score_program"),
        T("save_program", code=_variant(4), note="v4"), T("save_program", code=_variant(5), note="over the save cap"), T("finish", summary="dry run")]),
    "cost_guard": dict(cfg=dict(max_score_calls=3, max_cost_usd=3.0), usage=(150000, 40000), seq=[
        T("save_program", code=CAP_ABSTAIN, note="v1"), T("save_program", code=_variant(2), note="v2"), T("run_python", code="print(2)"), T("run_python", code="print(3)"),
        T("run_python", code="print(4)"), T("finish", summary="never reached")]),
    "turn_limit": dict(cfg=dict(max_score_calls=3, max_turns=3), seq=[
        T("save_program", code=CAP_ABSTAIN, note="v1"), T("run_python", code="print(2)"), T("save_program", code=_variant(3), note="v3"), T("finish", summary="never reached")]),
    "harness_exception": dict(cfg=dict(max_score_calls=3), raise_at=3, seq=[
        T("save_program", code=CAP_ABSTAIN, note="v1"), T("run_python", code="print(2)"), T("finish", summary="never reached")]),
}


def scripted(seq, raise_at=None, usage=(2000, 500)):
    it, state = iter(seq), {"n": 0}

    def step(system, messages, tools):
        state["n"] += 1
        if raise_at is not None and state["n"] == raise_at:
            raise ConnectionError("scripted transport failure")
        return C1.fake_response(next(it), usage=usage)
    return step


def run(name, out_dir, host=None):
    import shutil
    sc = SCENARIOS[name]
    d = Path(out_dir) / name
    shutil.rmtree(d, ignore_errors=True)
    host = host or FakeHost()
    syn = M4AutoScore(d, model_step=scripted(sc["seq"], sc.get("raise_at"), sc.get("usage", (2000, 500))), host=host, items=["acq/n01", "acq/i01"], **sc["cfg"])
    exc, out = None, {}
    try:
        out = syn.autonomous()
    except Exception as e:  # noqa: BLE001
        exc = f"{type(e).__name__}: {e}"
    ev = [json.loads(ln) for ln in open(d / "autoscore.jsonl")]
    rows = [json.loads(ln) for ln in open(d / "transcript.jsonl")] if (d / "transcript.jsonl").exists() else []
    calls = getattr(host, "calls", None)
    return {"scenario": name, "end": out.get("end"), "exception": exc, "turns": syn.turns, "score_calls": syn.score_calls, "max_score_calls": syn.cfg["max_score_calls"],
            "versions": [{"version": v["version"], "auto_score": v.get("auto_score")} for v in syn.versions], "events": [e["event"] for e in ev],
            "pool": AS.selection_pool(syn.versions, syn.selection_rule), "tool_results": [str(r.get("result", ""))[:200] for r in rows if r.get("kind") == "tool" and r.get("name") in ("save_program", "score_program")],
            "host_ops": None if calls is None else sorted({c["op"] for c in calls}), "host_kwargs_seen": None if calls is None else sorted({k for c in calls for k in c if k != "op"}),
            "estimated_cost_usd": round(syn.cost, 4), "system_prompt_sha256": hashlib.sha256(syn.system().encode()).hexdigest()[:16]}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "dryrun":
        print(json.dumps({n: run(n, sys.argv[2]) for n in SCENARIOS}, indent=1, default=str))
    else:
        sys.exit(__doc__)
