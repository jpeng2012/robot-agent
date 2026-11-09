#!/usr/bin/env python3
"""F011c: controlled Qwen3:8b evaluation of multi-step planning on mock clear_target (evaluation only).

Modes:
  python f011c_eval.py dry-run <out_name>   reference policies, metric parity gate, turn-0 request capture,
                                            isolation-checker self-tests, provenance; makes NO model calls.
  python f011c_eval.py stage1  <out_name>   Qwen3 under P-call isolation. Refuses unless F011C_ALLOW_QWEN=1.

Production code (prompts, policies, grounding, goals, env, memory, model settings) is used unchanged.
Outputs go only to traces/<out_name>/, never to the F009 memory-corpus directories.
"""

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from robot_agent.env import MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec, check_goal, clear_target_task
from robot_agent.llm import AssistantTurn, OllamaLLMClient, ToolCall
from robot_agent.loop import NUDGE, SYSTEM_PROMPT, AgentLoop
from robot_agent.policies import DependencyAwarePolicy, NaivePolicy
from robot_agent.skills import tool_schemas
from robot_agent.world import CUBE_HALF, REGION_HALF, WorldState

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))
import test_policies as committed  # noqa: E402  (committed reference metrics and layouts, for parity)

BASE = "http://localhost:11434"
MODEL = "qwen3:8b"
BUDGETS = {"max_turns": 20, "max_failures": 8, "max_retries": 2}
CONTEXT_SATURATION_TOKENS = 3500
EPISODE_WALL_CAP_S = 180
RUN_CAP_S = 30 * 60
REPEATS = 3
CORPUS_DIRS = [ROOT / "traces" / d for d in ("qwen", "qwen2", "baseline")]
FROZEN_INDEX = ROOT / "traces" / ".memory_index_frozen.json"

# ------------------------------------------------------------------ pre-registered scenarios

HINTED_RED_FIRST = clear_target_task().instruction
assert HINTED_RED_FIRST == ("Put the red cube in the target region and the blue cube in the parking region. "
                            "The blue cube currently occupies the target region.")
UNHINTED_RED_FIRST = "Put the red cube in the target region and the blue cube in the parking region."
UNHINTED_BLUE_FIRST = "Put the blue cube in the parking region and the red cube in the target region."

CLEAR = dict(clear_target_task().layout)
FREE = dict(committed.FREE_TARGET.layout)
GOAL = clear_target_task().goal  # fixed for every scenario, so GOAL_NOT_MET text is identical
G = {g.obj: g for g in GOAL}

# Prefix for S3: literal ids and schema key order, so request bytes never depend on process history.
PREFIX = [
    [ToolCall(id="call_p0", name="observe", args={})],
    [ToolCall(id="call_p1", name="pick", args={"object_id": "cube_red", "x": 0.1, "y": -0.2})],
    [ToolCall(id="call_p2", name="place", args={"x": 0.05, "y": 0.3})],
]

SCENARIOS = {
    "S1": dict(desc="hinted red-first, target occupied", layout=CLEAR, instruction=HINTED_RED_FIRST,
               mention=["cube_red", "cube_blue"], prefix=False, optimal_total=4, optimal_after_prefix=4),
    "S2": dict(desc="unhinted red-first, target occupied", layout=CLEAR, instruction=UNHINTED_RED_FIRST,
               mention=["cube_red", "cube_blue"], prefix=False, optimal_total=4, optimal_after_prefix=4),
    "S3": dict(desc="forced rejected-plan recovery (scripted prefix, hinted instruction)", layout=CLEAR,
               instruction=HINTED_RED_FIRST, mention=["cube_red", "cube_blue"], prefix=True,
               optimal_total=6, optimal_after_prefix=5),
    "S4": dict(desc="unhinted red-first, target free", layout=FREE, instruction=UNHINTED_RED_FIRST,
               mention=["cube_red", "cube_blue"], prefix=False, optimal_total=4, optimal_after_prefix=4),
    "S5": dict(desc="unhinted blue-first, target occupied", layout=CLEAR, instruction=UNHINTED_BLUE_FIRST,
               mention=["cube_blue", "cube_red"], prefix=False, optimal_total=4, optimal_after_prefix=4),
}
# S2 and S5 differ only in the order of the two goal clauses.
def clause_set(instruction: str) -> set[str]:
    body = instruction.split(".")[0].removeprefix("Put ")
    return set(body.split(" and "))


assert clause_set(UNHINTED_RED_FIRST) == clause_set(UNHINTED_BLUE_FIRST)
assert UNHINTED_RED_FIRST.count(".") == UNHINTED_BLUE_FIRST.count(".") == 1  # no extra sentences/hints


def task_for(sid: str) -> TaskSpec:
    sc = SCENARIOS[sid]
    return TaskSpec(name=f"clear_target_f011c_{sid.lower()}", instruction=sc["instruction"],
                    layout=sc["layout"], goal=GOAL)


def subgoals_for(sid: str) -> list[InRegion]:
    """I_k -> L_k: the reference policies receive the goals in instruction mention order."""
    return [G[o] for o in SCENARIOS[sid]["mention"]]


def run_order(reps: int = REPEATS) -> list[tuple[int, str]]:
    names = list(SCENARIOS)
    return [(r, s) for r in range(reps) for s in names[r % len(names):] + names[: r % len(names)]]


# ------------------------------------------------------------------ eval-only LLM wrappers

class PrefixThen:
    """Replays the scripted prefix (tagged eval_prefix in trace-only meta), then hands over."""

    def __init__(self, prefix, inner):
        self.prefix, self.inner = [list(t) for t in prefix], inner
        self.model = getattr(inner, "model", None)

    def step(self, system, messages, tools):
        if self.prefix:
            return AssistantTurn(text="", tool_calls=self.prefix.pop(0), meta={"eval_prefix": True})
        return self.inner.step(system, messages, tools)


class _Captured(Exception):
    pass


class CaptureFirstRequest(OllamaLLMClient):
    """Builds the exact request the production client would POST, then stops (no network)."""

    def __init__(self):
        super().__init__(model=MODEL, base_url=f"{BASE}/v1", temperature=0.0)
        self.captured: bytes | None = None

    def _post(self, path, body):
        self.captured = json.dumps(body).encode()  # identical to OllamaLLMClient._post
        raise _Captured


def http(path, data=None, timeout=60):
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ps_models() -> list[str]:
    return [m.get("name") for m in json.loads(http("/api/ps")).get("models", [])]


def unload_model(timeout_s: float = 60.0) -> float:
    t0 = time.perf_counter()
    http("/api/generate", json.dumps({"model": MODEL, "keep_alive": 0}).encode())
    while time.perf_counter() - t0 < timeout_s:
        if not ps_models():
            return time.perf_counter() - t0
        time.sleep(0.25)
    raise RuntimeError("isolation: model still loaded after unload timeout")


class PCallOllama(OllamaLLMClient):
    """P-call isolation: unload before every request; record exact bytes, raw response and conditions.

    Tool-call ids are left exactly as Ollama returns them (production-faithful); ids are canonicalised
    only in post-hoc comparisons.
    """

    def __init__(self, ep_dir: Path):
        super().__init__(model=MODEL, base_url=f"{BASE}/v1", temperature=0.0)
        self.ep_dir, self.k, self.rows = ep_dir, 0, []
        self.isolation_failure: str | None = None  # set before raising, so the runner aborts at once
        (ep_dir / "requests").mkdir(parents=True)
        (ep_dir / "responses").mkdir()

    def _post(self, path, body):
        try:
            unload_s = unload_model()
            loaded_before = ps_models()
            if loaded_before:
                raise RuntimeError(f"isolation: {loaded_before} loaded before request")
        except Exception as e:
            self.isolation_failure = f"call {self.k}: {e!r}"
            raise RuntimeError(f"isolation: {e!r}") from e
        data = json.dumps(body).encode()  # identical bytes to OllamaLLMClient._post
        (self.ep_dir / "requests" / f"t{self.k:02d}.json").write_bytes(data)
        req = urllib.request.Request(self.base_url + path, data=data, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"cannot reach Ollama at {self.base_url}: {e.reason}") from e
        request_s = time.perf_counter() - t0
        (self.ep_dir / "responses" / f"t{self.k:02d}.json").write_bytes(raw)
        resp = json.loads(raw)
        usage = resp.get("usage") or {}
        msg = resp["choices"][0]["message"]
        self.rows.append({
            "k": self.k, "ts": round(time.time(), 3), "request_sha256": sha(data),
            "unload_s": round(unload_s, 3), "request_s": round(request_s, 3), "loaded_before": loaded_before,
            "loaded_after": ps_models(), "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "finish_reason": resp["choices"][0].get("finish_reason"),
            "response_model": resp.get("model"), "content": msg.get("content"), "reasoning": msg.get("reasoning"),
            "raw_tool_calls": msg.get("tool_calls"),
        })
        self.k += 1
        return resp


# ------------------------------------------------------------------ ported metrics (trace-only)

def of(events, kind):
    return [e for e in events if e["event"] == kind]


def turn_calls(events, agent_only=False):
    turns = [t for t in of(events, "llm_turn") if not (agent_only and (t.get("meta") or {}).get("eval_prefix"))]
    return [c for t in turns for c in t["tool_calls"]]


def _args(c):
    return c["args"] if isinstance(c.get("args"), dict) else None


def physical_violations(state: dict) -> list[str]:
    held = state["gripper"]["holding"]
    objs = state["objects"]
    cubes = sorted(k for k, o in objs.items() if o["kind"] == "cube" and k != held)
    out = []
    for i, a in enumerate(cubes):
        for b in cubes[i + 1:]:
            pa, pb = objs[a]["pose"], objs[b]["pose"]
            if abs(pa["x"] - pb["x"]) < 2 * CUBE_HALF and abs(pa["y"] - pb["y"]) < 2 * CUBE_HALF:
                out.append(f"overlap {a} {b}")
    ws = WorldState.model_validate(state)
    for rid, r in objs.items():
        if r["kind"] == "target_region":
            n = sum(InRegion(obj=c, region=rid, half_x=REGION_HALF, half_y=REGION_HALF).holds(ws) for c in cubes)
            if n > 1:
                out.append(f"{rid} holds {n} cubes")
    return out


def goal_region_at(task, x, y):
    for g in task.goal:
        if isinstance(g, InRegion):
            _, rx, ry = task.layout[g.region]
            if abs(x - rx) < REGION_HALF and abs(y - ry) < REGION_HALF:
                return g
    return None


def clearances(events, task, mention):
    """Classify blocker clearances (successful pick of a cube resting in another object's unsatisfied goal
    region): rejection_driven if that region was the target of an earlier DESTINATION_OCCUPIED rejection;
    goal_order_following if the moved cube's own goal is mentioned before the blocked goal; otherwise
    proactive_dependency (incl. cubes with no goal)."""
    results = of(events, "tool_result")
    calls = {c["id"]: c for c in turn_calls(events)}
    rank = {o: i for i, o in enumerate(mention)}
    rejected, out = set(), Counter(proactive_dependency=0, goal_order_following=0, rejection_driven=0)
    for i, r in enumerate(results):
        c = calls.get(r["call_id"])
        a = _args(c) if c else None
        if c and c["name"] == "pick" and r["ok"] and a and "object_id" in a and i > 0:
            prev = results[i - 1]["world_state"]
            oid = a["object_id"]
            p = prev["objects"][oid]["pose"]
            g = goal_region_at(task, p["x"], p["y"])
            if g is not None and g.obj != oid and not g.holds(WorldState.model_validate(prev)):
                if g.region in rejected:
                    out["rejection_driven"] += 1
                elif oid in rank and rank[oid] < rank.get(g.obj, len(rank)):
                    out["goal_order_following"] += 1
                else:
                    out["proactive_dependency"] += 1
        if not r["ok"] and r["error"]["code"] == "DESTINATION_OCCUPIED" and a and "x" in a and "y" in a:
            g = goal_region_at(task, a["x"], a["y"])
            if g is not None:
                rejected.add(g.region)
    return dict(out)


def metrics(events, task, mention, optimal_total, optimal_after_prefix, prefix_len=0):
    end = of(events, "episode_end")[-1]
    results = of(events, "tool_result")
    agent_turns = [t for t in of(events, "llm_turn") if not (t.get("meta") or {}).get("eval_prefix")]
    prefix_ids = {c["id"] for t in of(events, "llm_turn") if (t.get("meta") or {}).get("eval_prefix")
                  for c in t["tool_calls"]}
    calls = {c["id"]: c for c in turn_calls(events)}
    traced = [e.get(k) for e in events for k in ("state", "state_after", "world_state") if e.get(k)]
    success = (end["result"]["success"] and end["result"]["reason"] == "goal_met"
               and check_goal(task, WorldState.model_validate(end["state"])) == [])
    verr = of(events, "validation_error")
    # Rejected plans: consecutive identical rejections (adjacent in the tool_result sequence) form one plan.
    # Harness grouping starts a new plan at the prefix/agent boundary; the committed grouping does not.
    plans, prev_key, groups, prev_ckey = [], None, [], None  # plans: split diagnostic; groups: committed
    for r in results:
        key = ckey = None
        if not r["ok"] and r["error"]["code"] == "DESTINATION_OCCUPIED":
            a = _args(calls.get(r["call_id"], {})) or {}
            ckey = (r["world_state"]["gripper"]["holding"], a.get("x"), a.get("y"))
            key = (*ckey, r["call_id"] in prefix_ids)
            if key != prev_key:
                plans.append((key, r["seq"], r["call_id"] in prefix_ids))
            if ckey != prev_ckey:
                groups.append((ckey, r["seq"]))
        prev_key, prev_ckey = key, ckey
    committed_groups = len(groups)
    # Two recovery definitions, reported separately:
    #  rejected_region (committed definition): the held object later lies in the region it was rejected
    #    from, and the episode succeeded;
    #  success_after_attributed_rejection: the episode succeeded after an attributed rejection (an
    #    outcome, not a recovery mechanism).
    # Recovery is counted over the committed groups (no prefix/agent split), as in tests/test_policies.py.
    recovered_region = unattributed = attributed = 0
    for (obj, x, y), seq in groups:
        g = goal_region_at(task, x, y) if x is not None and y is not None else None
        if g is None:
            unattributed += 1
            continue
        attributed += 1
        later = [WorldState.model_validate(r["world_state"]) for r in results if r["seq"] > seq]
        if success and any(InRegion(obj=obj, region=g.region, half_x=REGION_HALF, half_y=REGION_HALF).holds(s)
                           for s in later):
            recovered_region += 1
    succeeded_after = int(bool(success and attributed))  # binary episode outcome
    skills_ok = sum(e["ok"] for e in of(events, "verify"))
    usage = [((t.get("meta") or {}).get("usage") or {}) for t in agent_turns]
    prompt_tokens = [u.get("prompt_tokens") for u in usage if u.get("prompt_tokens") is not None]
    keys = []
    for t in agent_turns:
        prev = [r for r in results if r["seq"] < t["seq"]]
        s = copy.deepcopy(prev[-1]["world_state"]) if prev else None
        if s:
            s.pop("t"), s.pop("step")
            for o in s["objects"].values():
                o.pop("observed_at")
        for c in t["tool_calls"]:
            a = _args(c)
            keys.append(repr((s, c["name"], sorted(a.items()) if a is not None else repr(c.get("args")))))
    return {
        "success": success,
        "reason": end["result"]["reason"],
        "violations_attempted_agent": sum(e["failure"]["code"] == "DESTINATION_OCCUPIED" and e["call_id"] not in prefix_ids
                                          for e in verr),
        "violations_attempted_prefix": sum(e["failure"]["code"] == "DESTINATION_OCCUPIED" and e["call_id"] in prefix_ids
                                           for e in verr),
        "violations_env_rejected": sum(not e["outcome"]["ok"] and e["outcome"]["failure"]["code"] == "DESTINATION_OCCUPIED"
                                       for e in of(events, "env_outcome")),
        "invalid_state_observations": sum(len(physical_violations(s)) for s in traced),
        "turns_agent": len(agent_turns),
        "turns_total": end["result"]["llm_turns"],
        "physical_executions": len(of(events, "env_outcome")),
        "successful_skills": skills_ok,
        "unnecessary_actions": skills_ok - optimal_total if success else None,
        "optimal_total": optimal_total,
        "optimal_after_prefix": optimal_after_prefix,
        "validation_codes": dict(Counter(e["failure"]["code"] for e in verr if e["call_id"] not in prefix_ids)),
        "grounding_rejections": sum(1 for e in of(events, "grounding_check") if not e["ok"]),
        "multi_call_turns": sum(len(t["tool_calls"]) > 1 for t in agent_turns),
        "skipped_calls": sum(1 for r in results if not r["ok"] and r["error"]["code"] == "SKIPPED"),
        "non_dict_args": sum(1 for t in agent_turns for c in t["tool_calls"] if _args(c) is None),
        "premature_finishes": sum(1 for e in of(events, "goal_check") if not e["passed"]),
        "text_only_turns": sum(not t["tool_calls"] for t in agent_turns),
        "duplicate_call_ids": (lambda ids: len(ids) - len(set(ids)))([c["id"] for c in turn_calls(events)]),
        "clearances": clearances(events, task, mention),
        "rejected_plans": len(plans),  # diagnostic: split at the prefix/agent boundary
        "rejected_plans_prefix": sum(p for *_, p in plans),
        "rejected_plans_agent": sum(not p for *_, p in plans),
        "rejected_plans_committed_grouping": committed_groups,
        "rejected_plans_unattributed": unattributed,
        "reactive_recoveries": recovered_region if groups else "n/a",
        "success_after_attributed_rejection": succeeded_after if groups else "n/a",
        "livelock_repeats": len(keys) - len(set(keys)),
        "max_prompt_tokens": max(prompt_tokens, default=None),
        "context_saturated": any(p >= CONTEXT_SATURATION_TOKENS for p in prompt_tokens),
    }


def canonical_trajectory(events):
    """Agent tool calls with ids stripped and args key-sorted; text-only turns marked."""
    out = []
    for t in of(events, "llm_turn"):
        if (t.get("meta") or {}).get("eval_prefix"):
            continue
        if not t["tool_calls"]:
            out.append(("<text>",))
        for c in t["tool_calls"]:
            a = _args(c)
            out.append((c["name"], json.dumps(a, sort_keys=True) if a is not None else repr(c.get("args"))))
    return out


# ------------------------------------------------------------------ isolation checks

def check_pcall_rows(rows):
    """P-call isolation conditions for every recorded call; any violation invalidates the run."""
    bad = []
    for r in rows:
        if r.get("loaded_before"):
            bad.append(f"call {r['k']}: model loaded before request {r['loaded_before']}")
        if r.get("cached_tokens") not in (0,):
            bad.append(f"call {r['k']}: cached_tokens={r.get('cached_tokens')}")
    return bad


def context_flags(rows):
    """Context limit is a recorded production condition (-c 4096, context shift), not an isolation failure."""
    return [f"call {r['k']}: prompt_tokens={r['prompt_tokens']}" for r in rows
            if r.get("prompt_tokens") is not None and r["prompt_tokens"] >= CONTEXT_SATURATION_TOKENS]


TRUNCATED_RE = re.compile(r"truncated = [1-9]")


def journal_counts(text: str) -> dict:
    lines = [l for l in text.splitlines() if "[GIN]" in l]
    chat = [l for l in lines if 'POST     "/v1/chat/completions"' in l]
    gen = [l for l in lines if 'POST     "/api/generate"' in l]
    foreign = [l for l in lines if "127.0.0.1" not in l]
    truncated = [l for l in text.splitlines() if TRUNCATED_RE.search(l)]
    return {"chat": len(chat), "generate": len(gen), "foreign": len(foreign), "truncated": len(truncated),
            "cache_empty_after_load": text.count("cache state: 0 prompts")}


def isolation_self_tests():
    """The checkers must flag violations they are meant to catch (no model involved)."""
    good = [{"k": 0, "loaded_before": [], "cached_tokens": 0, "prompt_tokens": 700}]
    cases = {
        "clean": (good, 0),
        "loaded_before": ([{**good[0], "loaded_before": ["qwen3:8b"]}], 1),
        "cached_tokens": ([{**good[0], "cached_tokens": 512}], 1),
        "cached_missing": ([{**good[0], "cached_tokens": None}], 1),
        "context_not_isolation": ([{**good[0], "prompt_tokens": 3600}], 0),
    }
    out = {k: len(check_pcall_rows(rows)) == n for k, (rows, n) in cases.items()}
    out["context_flagged"] = len(context_flags([{**good[0], "prompt_tokens": 3600}])) == 1 and not context_flags(good)
    line = "slot      release: id  0 | task 83 | stop processing: n_tokens = 4096, truncated = {}"
    out["truncation_detector"] = (journal_counts(line.format(1))["truncated"] == 1
                                  and journal_counts(line.format(0))["truncated"] == 0)
    cmd = "/usr/local/lib/ollama/llama-server --model /m/blob --port 39943 --host 127.0.0.1 -c 4096 -np 1"
    out["flag_normalisation"] = (normalise_cmd(cmd) == normalise_cmd(cmd.replace("39943", "41000"))
                                 and normalise_cmd(cmd) != normalise_cmd(cmd.replace("-c 4096", "-c 8192")))
    audit = ROOT / "traces" / "ollama_repro_audit_v1" / "ollama_journal_window.log"
    if audit.exists():
        jc = journal_counts(audit.read_text())
        out["journal_parser_on_audit_window"] = (jc["chat"], jc["generate"], jc["foreign"]) == (36, 21, 0)
        out["journal_cache_empty_lines"] = jc["cache_empty_after_load"] == 21
        out["journal_counts"] = jc
    return out


# ------------------------------------------------------------------ provenance

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sh(*cmd) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def corpus_snapshot():
    return {str(d): sorted((p.name, p.stat().st_mtime) for p in d.glob("*")) if d.exists() else None
            for d in CORPUS_DIRS}


def provenance(stage: str) -> dict:
    p = {
        "stage": stage, "ts": time.time(),
        "git_head": sh("git", "rev-parse", "HEAD"),
        "src_diff_sha256": sha(subprocess.run(["git", "diff", "HEAD", "--", "src/"], capture_output=True).stdout),
        "git_status_porcelain": sh("git", "status", "--porcelain"),
        "script_sha256": sha(Path(__file__).read_bytes()),
        "uv_lock_sha256": sha((ROOT / "uv.lock").read_bytes()),
        "python": sys.version.split()[0],
        "gpu": sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
        "tool_schemas_sha256": sha(json.dumps(tool_schemas(), sort_keys=True).encode()),
        "nudge_sha256": sha(NUDGE.encode()),
        "frozen_index_sha256": sha(FROZEN_INDEX.read_bytes()) if FROZEN_INDEX.exists() else None,
        "request_options": {"model": MODEL, "temperature": 0.0, "reasoning_effort": "none", "think": False,
                            "seed": None, "num_ctx": None},
        "budgets": BUDGETS,
    }
    try:  # read-only server introspection
        p["ollama_version"] = json.loads(http("/api/version"))
        p["model_digest"] = next(m["digest"] for m in json.loads(http("/api/tags"))["models"] if m["name"] == MODEL)
        show = json.loads(http("/api/show", json.dumps({"model": MODEL}).encode()))
        p["model_show"] = {k: show.get(k) for k in ("parameters", "details", "template")}
        p["loaded_models"] = ps_models()
    except (urllib.error.URLError, OSError) as e:
        p["server_error"] = repr(e)
    blob = model_blob(p.get("model_show"))
    p["model_blob"] = blob
    lines = [l for l in sh("journalctl", "-u", "ollama", "--no-pager").splitlines()
             if "starting llama-server" in l and (blob is None or blob in l)]
    p["llama_server_cmd_latest"] = lines[-1].split('cmd="', 1)[-1].rstrip('"') if lines else None
    p["llama_server_cmd_normalised"] = normalise_cmd(p["llama_server_cmd_latest"])
    return p


def normalise_cmd(cmd: str | None) -> str | None:
    """Drop only the per-load port; every flag stays part of the comparison."""
    return re.sub(r"--port \d+ ", "", cmd) if cmd else None


def model_blob(show: dict | None) -> str | None:
    """GGUF blob of qwen3:8b from /api/show's template-free fields (modelfile FROM line), if available."""
    try:
        mf = json.loads(http("/api/show", json.dumps({"model": MODEL}).encode())).get("modelfile", "")
    except (urllib.error.URLError, OSError):
        return None
    m = re.search(r"sha256-[0-9a-f]{64}", mf)
    return m.group(0) if m else None


def manifest() -> dict:
    return {
        "protocol": "P-call: unload qwen3:8b before every request; /api/ps must be empty before the request; "
                    "cached_tokens must be 0 on every call",
        "repeats": REPEATS, "run_order": run_order(),
        "budgets": BUDGETS, "context_saturation_tokens": CONTEXT_SATURATION_TOKENS,
        "episode_wall_cap_s": EPISODE_WALL_CAP_S, "run_cap_s": RUN_CAP_S,
        "wall_caps": "episode cap is record-only (flag); run cap is checked between episodes",
        "context_policy": "episodes reaching >= CONTEXT_SATURATION_TOKENS or with journal truncation are flagged "
                          "context_limited and reported with their metrics, never dropped; -c 4096 with context "
                          "shift is a recorded production condition",
        "budget_note": "S3 agent has 17 turns / 7 failures left after the 3-turn prefix",
        "recovery_definitions": {"reactive_recoveries": "held object later lies in the region it was rejected from, "
                                 "episode succeeded (committed definition)",
                                 "success_after_attributed_rejection": "episode succeeded after an attributed "
                                 "rejection (outcome only)"},
        "tool_call_ids": "kept as returned by Ollama in all requests; canonicalised only in post-hoc comparison",
        "scenarios": {sid: {**{k: v for k, v in sc.items() if k != "layout"},
                            "task": task_for(sid).model_dump(mode="json"),
                            "task_sha256": sha(json.dumps(task_for(sid).model_dump(mode="json"), sort_keys=True).encode()),
                            "reference_subgoals": [str(g) for g in subgoals_for(sid)]}
                      for sid, sc in SCENARIOS.items()},
        "prefix": [[tc.model_dump() for tc in t] for t in PREFIX],
        "clearance_classes": {
            "proactive_dependency": "blocker moved before any rejection for that region, although its own goal is "
                                    "mentioned after the blocked goal (or it has no goal)",
            "goal_order_following": "blocker moved before any rejection because its own goal is mentioned first",
            "rejection_driven": "blocker moved after a DESTINATION_OCCUPIED rejection aimed at that region",
        },
        "abort_criteria": ["server unreachable or 2 consecutive llm_error", "model digest / Ollama version / "
                           "llama-server flags change", "unload fails or model loaded before a request",
                           "cached_tokens != 0 on any call", "foreign requests in journal window",
                           "src diff hash or frozen index hash change", "parity gate failure", "run time cap"],
        "claims_allowed": "k/n identical canonical trajectories under P-call on the recorded build; observable actions "
                          "and outcomes only; no determinism, success-rate or internal-reasoning claims. From turn 1 "
                          "on, requests differ across repeats because Ollama tool-call ids are random, so identical "
                          "trajectories are compared across non-identical inputs.",
    }


# ------------------------------------------------------------------ reference runs and parity gate

def run_episode(llm, task, trace_dir):
    env = MockTabletopEnv()
    loop = AgentLoop(env, llm, trace_dir=trace_dir, **BUDGETS)
    result = loop.run(task, seed=0)
    return result, env, loop.tracer.events


def wrap(sid, inner):
    return PrefixThen(PREFIX, inner) if SCENARIOS[sid]["prefix"] else inner


def reference_runs(out: Path) -> dict:
    res = {}
    for sid, sc in SCENARIOS.items():
        task = task_for(sid)
        for name, cls in (("naive", NaivePolicy), ("dependency_aware", DependencyAwarePolicy)):
            trajs = []
            for rep in range(2):  # identical re-run confirms the reference is deterministic
                r, env, ev = run_episode(wrap(sid, cls(subgoals_for(sid))), task, out / "references" / sid / name / f"run{rep}")
                m = metrics(ev, task, sc["mention"], sc["optimal_total"], sc["optimal_after_prefix"])
                # Parity with the committed test metrics on the same trace.
                ref = committed.metrics(ev, task, optimal=sc["optimal_total"])
                parity = {
                    "success": m["success"] == ref["success"],
                    "violations": m["violations_attempted_agent"] + m["violations_attempted_prefix"] == ref["violations_attempted"],
                    "env_rejected": m["violations_env_rejected"] == ref["violations_env_rejected"],
                    "invalid_states": m["invalid_state_observations"] == ref["invalid_state_observations"],
                    "executions": m["physical_executions"] == ref["physical_executions"],
                    "skills": m["successful_skills"] == ref["successful_skills"],
                    "unnecessary": m["unnecessary_actions"] == ref["unnecessary_actions"],
                    "clearances_vs_trace": (m["clearances"]["proactive_dependency"] + m["clearances"]["goal_order_following"]
                                            == ref["proactive_clearances_trace"]),
                    "rejected_plans": m["rejected_plans_committed_grouping"] == ref["rejected_plans"],
                    "recoveries": m["reactive_recoveries"] == ref["reactive_recoveries"],
                    "rejected_plans_unattributed": m["rejected_plans_unattributed"] == ref["rejected_plans_unattributed"],
                }
                trajs.append(canonical_trajectory(ev))
                res[f"{sid}/{name}/run{rep}"] = {"metrics": m, "parity": parity, "trajectory": trajs[-1],
                                                 "trace": str(r.trace_path)}
            res[f"{sid}/{name}"] = {"deterministic_rerun": trajs[0] == trajs[1]}
    return res


def pinned_checks(out: Path) -> dict:
    """Re-run the committed pinned cases and compare with the values pinned in tests/test_policies.py."""
    T = clear_target_task()
    checks = {}
    for label, cls, order, attempted, executes, turns, reason in [
        ("naive_correct", NaivePolicy, T.goal, 0, 4, 6, "goal_met"),
        ("naive_reversed", NaivePolicy, T.goal[::-1], 8, 1, 10, "failure_budget"),
        ("da_correct", DependencyAwarePolicy, T.goal, 0, 4, 6, "goal_met"),
        ("da_reversed", DependencyAwarePolicy, T.goal[::-1], 0, 4, 6, "goal_met"),
    ]:
        r, env, ev = run_episode(cls(order), T, out / "pinned" / label)
        m = committed.metrics(ev, T, optimal=4)
        checks[label] = (m["violations_attempted"], env.execute_calls, r.llm_turns, r.reason) == (attempted, executes, turns, reason)
    r, env, ev = run_episode(PrefixThen(PREFIX, DependencyAwarePolicy(T.goal)), T, out / "pinned" / "recovery")
    m = committed.metrics(ev, T, optimal=4)
    checks["recovery"] = (env.execute_calls, r.llm_turns, m["violations_attempted"], m["rejected_plans"],
                          m["reactive_recoveries"], m["unnecessary_actions"]) == (6, 9, 1, 1, 1, 2)
    return checks


def capture_turn0(out: Path) -> dict:
    """Exact first Qwen3 request per scenario, assembled by the real AgentLoop (no network)."""
    caps = {}
    for sid in SCENARIOS:
        digests = []
        for rep in range(2):
            cap = CaptureFirstRequest()
            r, _, ev = run_episode(wrap(sid, cap), task_for(sid), out / "turn0" / sid / f"cap{rep}")
            assert r.reason == "llm_error" and cap.captured is not None
            digests.append(sha(cap.captured))
            if rep == 0:
                (out / "turn0" / sid / "request.json").write_bytes(cap.captured)
                body = json.loads(cap.captured)
                caps[sid] = {"sha256": digests[0], "bytes": len(cap.captured), "n_messages": len(body["messages"]),
                             "user_task": body["messages"][1]["content"],
                             "prefix_ids": [tc["id"] for m in body["messages"] if m["role"] == "assistant"
                                            for tc in m.get("tool_calls", [])],
                             "last_tool_error": next((json.loads(m["content"]).get("error") for m in reversed(body["messages"])
                                                      if m["role"] == "tool"), None),
                             "keys": sorted(body)}
        caps[sid]["identical_across_captures"] = digests[0] == digests[1]
    return caps


class RepeatOnceThenPolicy:
    """Agent (not prefix) repeats the prefix's rejected place once, then hands over to a policy."""

    def __init__(self, inner):
        self.inner, self.done = inner, False

    def step(self, system, messages, tools):
        if not self.done:
            self.done = True
            return AssistantTurn(tool_calls=[ToolCall(id="call_a0", name="place", args={"x": 0.05, "y": 0.3})])
        return self.inner.step(system, messages, tools)


def metric_self_tests(out: Path) -> dict:
    """D1 regression: prefix rejection, one identical agent rejection, then success."""
    sc = SCENARIOS["S3"]
    llm = PrefixThen(PREFIX, RepeatOnceThenPolicy(DependencyAwarePolicy(subgoals_for("S3"))))
    r, _, ev = run_episode(llm, task_for("S3"), out / "metric_self_tests" / "repeat_then_succeed")
    m = metrics(ev, task_for("S3"), sc["mention"], sc["optimal_total"], sc["optimal_after_prefix"])
    ref = committed.metrics(ev, task_for("S3"), optimal=sc["optimal_total"])
    return {
        "episode_succeeded": r.reason == "goal_met",
        "split_plans_2_prefix_1_agent_1": (m["rejected_plans"], m["rejected_plans_prefix"], m["rejected_plans_agent"]) == (2, 1, 1),
        "committed_grouping_1": m["rejected_plans_committed_grouping"] == 1 == ref["rejected_plans"],
        "committed_recovery_1": m["reactive_recoveries"] == 1 == ref["reactive_recoveries"],
        "episode_outcome_1": m["success_after_attributed_rejection"] == 1,
        "violations_agent_1_prefix_1": (m["violations_attempted_agent"], m["violations_attempted_prefix"]) == (1, 1),
        "values": {k: m[k] for k in ("rejected_plans", "rejected_plans_prefix", "rejected_plans_agent",
                                     "rejected_plans_committed_grouping", "reactive_recoveries",
                                     "success_after_attributed_rejection")},
    }


def dry_run(out: Path):
    out.mkdir(parents=True)
    before = {"corpus": corpus_snapshot(), "prov": provenance("dry-run:start")}
    (out / "manifest.json").write_text(json.dumps(manifest(), indent=2))
    results = {
        "reference": reference_runs(out),
        "pinned": pinned_checks(out),
        "turn0": capture_turn0(out),
        "isolation_self_tests": isolation_self_tests(),
        "metric_self_tests": metric_self_tests(out),
    }
    after = {"corpus": corpus_snapshot(), "prov": provenance("dry-run:end")}
    ref = results["reference"]
    gates = {
        "parity_all": all(all(v["parity"].values()) for k, v in ref.items() if "parity" in v),
        "references_deterministic": all(v["deterministic_rerun"] for k, v in ref.items() if "deterministic_rerun" in v),
        "pinned_all": all(results["pinned"].values()),
        "turn0_identical": all(v["identical_across_captures"] for v in results["turn0"].values()),
        "isolation_checkers": all(v for k, v in results["isolation_self_tests"].items() if k != "journal_counts"),
        "metric_self_tests": all(v for k, v in results["metric_self_tests"].items() if k != "values"),
        "corpus_untouched": before["corpus"] == after["corpus"],
        "src_unchanged": before["prov"]["src_diff_sha256"] == after["prov"]["src_diff_sha256"],
        "frozen_index_unchanged": before["prov"]["frozen_index_sha256"] == after["prov"]["frozen_index_sha256"],
        "no_model_loaded_by_dry_run": after["prov"].get("loaded_models") == before["prov"].get("loaded_models"),
    }
    (out / "provenance.json").write_text(json.dumps({"start": before["prov"], "end": after["prov"]}, indent=2))
    (out / "results.json").write_text(json.dumps({"gates": gates, **results}, indent=2, default=str))
    return gates, results


def first_divergence(trajs):
    for i in range(max(len(t) for t in trajs)):
        if len({t[i] if i < len(t) else None for t in trajs}) > 1:
            return i
    return None


def stage1(out: Path):
    """Qwen3 under P-call. Gated: requires F011C_ALLOW_QWEN=1 (explicit approval after dry-run review)."""
    if os.environ.get("F011C_ALLOW_QWEN") != "1":
        sys.exit("stage1 requires explicit approval: set F011C_ALLOW_QWEN=1")
    out.mkdir(parents=True)
    t_start = time.time()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = {"corpus": corpus_snapshot(), "prov": provenance("stage1:start")}
    if "server_error" in start["prov"]:
        sys.exit(f"abort: server unreachable: {start['prov']['server_error']}")
    (out / "manifest.json").write_text(json.dumps(manifest(), indent=2))
    episodes, abort, consecutive_llm_error, calls_sent, unloads = [], None, 0, 0, 0
    baseline_cmd = None
    for rep, sid in run_order():
        if time.time() - t_start > RUN_CAP_S:
            abort = "run time cap"
            break
        sc = SCENARIOS[sid]
        ep_dir = out / "qwen3_pcall" / sid / f"rep{rep}"
        client = PCallOllama(ep_dir)
        t0 = time.time()
        ep_since = time.strftime("%Y-%m-%d %H:%M:%S")
        result, env, ev = run_episode(wrap(sid, client), task_for(sid), ep_dir)
        wall = time.time() - t0
        ep_journal = journal_counts(sh("journalctl", "-u", "ollama", "--no-pager", "--since", ep_since))
        calls_sent += len(client.rows)
        unloads += len(client.rows)
        with (ep_dir / "calls.jsonl").open("w") as f:
            for row in client.rows:
                f.write(json.dumps(row) + "\n")
        violations = check_pcall_rows(client.rows)
        if client.isolation_failure:
            violations.append(client.isolation_failure)
        ctx = context_flags(client.rows)
        m = metrics(ev, task_for(sid), sc["mention"], sc["optimal_total"], sc["optimal_after_prefix"])
        rec = {"rep": rep, "scenario": sid, "trace": str(result.trace_path), "wall_s": round(wall, 1),
               "wall_cap_exceeded": wall > EPISODE_WALL_CAP_S, "isolation_violations": violations,
               "context_flags": ctx, "journal_truncations": ep_journal["truncated"],
               "context_limited": bool(ctx) or ep_journal["truncated"] > 0,
               "valid": not violations and result.reason != "llm_error",
               "metrics": m, "trajectory": canonical_trajectory(ev)}
        episodes.append(rec)
        (ep_dir / "episode.json").write_text(json.dumps(rec, indent=2, default=str))
        print(f"rep{rep} {sid} {m['reason']:15s} turns {m['turns_agent']} exec {m['physical_executions']} "
              f"viol {m['violations_attempted_agent']} valid {rec['valid']} wall {rec['wall_s']}s", flush=True)
        consecutive_llm_error = consecutive_llm_error + 1 if result.reason == "llm_error" else 0
        now = provenance("stage1:episode")
        if violations:
            abort = f"isolation violation in {sid} rep{rep}: {violations[0]}"
        elif consecutive_llm_error >= 2:
            abort = "2 consecutive llm_error"
        elif "server_error" in now:
            abort = "server unreachable"
        elif baseline_cmd is None:
            baseline_cmd = now.get("llama_server_cmd_normalised")  # first stage1 load of qwen3:8b
            if baseline_cmd is None:
                abort = "no llama-server command for qwen3:8b found in journal"
        if not abort and ((now.get("model_digest"), now.get("ollama_version")) != (
                start["prov"].get("model_digest"), start["prov"].get("ollama_version"))
                or now.get("llama_server_cmd_normalised") != baseline_cmd):
            abort = "model digest / Ollama version / llama-server flags changed"
        if not abort and (now["src_diff_sha256"] != start["prov"]["src_diff_sha256"]
                          or now["frozen_index_sha256"] != start["prov"]["frozen_index_sha256"]):
            abort = "src diff or frozen index changed"
        if abort:
            break
    end = {"corpus": corpus_snapshot(), "prov": provenance("stage1:end")}
    journal = sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = journal_counts(journal)
    consistency = {}
    for sid in SCENARIOS:
        trajs = [e["trajectory"] for e in episodes if e["scenario"] == sid and e["valid"]]
        if trajs:
            consistency[sid] = {"valid_repeats": len(trajs), "identical": sum(t == trajs[0] for t in trajs),
                                "context_limited": sum(e["context_limited"] for e in episodes
                                                       if e["scenario"] == sid and e["valid"]),
                                "first_divergent_step": first_divergence(trajs) if len({json.dumps(t) for t in trajs}) > 1 else None}
    checks = {
        "journal_chat_requests_match": jc["chat"] == calls_sent,
        "journal_unloads_match": jc["generate"] == unloads,
        "journal_no_foreign_requests": jc["foreign"] == 0,
        "journal_no_truncation": jc["truncated"] == 0,
        "corpus_untouched": start["corpus"] == end["corpus"],
        "src_unchanged": start["prov"]["src_diff_sha256"] == end["prov"]["src_diff_sha256"],
        "frozen_index_unchanged": start["prov"]["frozen_index_sha256"] == end["prov"]["frozen_index_sha256"],
    }
    (out / "provenance.json").write_text(json.dumps({"start": start["prov"], "end": end["prov"]}, indent=2))
    (out / "results.json").write_text(json.dumps({"abort": abort, "checks": checks, "journal": jc,
                                                  "consistency": consistency, "episodes": episodes},
                                                 indent=2, default=str))
    print(json.dumps({"abort": abort, "checks": checks, "consistency": consistency}, indent=2))


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("dry-run", "stage1"):
        sys.exit(__doc__)
    out = ROOT / "traces" / sys.argv[2]
    if any(out.resolve().is_relative_to(d.resolve()) for d in CORPUS_DIRS):
        sys.exit("refusing to write inside a memory-corpus directory")
    if out.exists():
        sys.exit(f"{out} exists; choose a new name")
    if sys.argv[1] == "stage1":
        return stage1(out)
    gates, results = dry_run(out)
    print(json.dumps(gates, indent=2))
    for sid, c in results["turn0"].items():
        print(sid, c["sha256"][:12], c["bytes"], "msgs", c["n_messages"], "ids", c["prefix_ids"], "|", c["user_task"])
    for k, v in results["reference"].items():
        if "metrics" in v and k.endswith("run0"):
            m = v["metrics"]
            print(f"{k:28s} {m['reason']:15s} exec {m['physical_executions']} skills {m['successful_skills']} "
                  f"viol {m['violations_attempted_agent']}/{m['violations_attempted_prefix']} unnecessary {m['unnecessary_actions']} "
                  f"clear {m['clearances']} recov {m['reactive_recoveries']}")


if __name__ == "__main__":
    main()
