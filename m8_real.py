#!/usr/bin/env python3
"""SCALE001-M8-R1: the real-execution parts of the outer loop. They replace m8_mock's DryRunExecutor and
SyntheticEvaluator behind the same two interfaces (execute / evaluate); m8_mock stays for deterministic regression.
Importing or testing this file makes no model call and starts no simulator.

  MeteredHost            wraps an acquisition tool host: every `score` is reserved in the meter before it starts and
                         settled from what the trusted host reports (episodes run, wall time). A refused reservation
                         ends the session's scoring the same way H0's GPU guard does.
  AcquisitionExecutor    one REAL acquisition session of a harness candidate: m8_harness.harness_class(backend) with
                         the candidate config, a metered model step and a metered tool host. Selection inside the
                         session is H0's rule (scored_in_session, lowest selection_D, ties -> earlier).
  ScorerRecordEvaluator  the trusted evaluation of that session's selected capability on ONE declared partition. It
                         starts its own host for that partition, has the capability scored there, and reads the
                         write-once scorer record the host wrote. Nothing a candidate, a coder or a proposer wrote is
                         taken as a result: the record must name the selected program's sha256, the frozen protocol's
                         sha256, this partition and its exact item set, the current scoring files, and (outside tests)
                         the official episode backend.
  paid_step              the ONLY place a real model step is built; refuses without a written authorization.

  .venv/bin/python m8_real.py mock <run_name>   one cycle through the REAL interfaces with a scripted model and the
                                                CPU stand-in episodes (no model call, no simulator, no GPU)
  .venv/bin/python m8_real.py p0 <run_name>     the proposed P0 pipeline check; REFUSES without
                                                docs/scale001/m8r1/p0_authorization.json (see p0_request.json)
  .venv/bin/python m8_real.py p1 <run_name>     one P1 stage (H0 and H1 sessions in the protocol's order); REFUSES without
                                                docs/scale001/m8r1/p1_authorization.json (see p1_protocol.json)
  .venv/bin/python m8_real.py scorer-diag <run_name>   the live scorer diagnostic: ONE fixed hold program scored on the
                                                four adapter-diagnostics seeds through the production scorer, record
                                                ingestion and archive; no model call; REFUSES without
                                                docs/scale001/m8r1/scorer_diag_authorization.json"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import m7_trace_projection as TP
import m8_harness as H
import m8_insert as IN
import m8_meter as MT

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "external/scale001/out/m8r1"
P0_AUTH = ROOT / "docs/scale001/m8r1/p0_authorization.json"


def _production_record(used, name):
    """An authorization counts for the installed simulator only if it is the record at its fixed place in this
    repository. A copy anywhere else (a test's, for instance) is refused whatever it says and whatever the protocol's
    state is. Added after the incident of 2026-12-06; called last, after every other gate."""
    if Path(used).resolve() != (Path(__file__).resolve().parent / "docs/scale001/m8r1" / name).resolve():
        sys.exit(f"only the authorization record at docs/scale001/m8r1/{name} can start the installed simulator; nothing was run")
KINDS = {"assistant": "session_assistant", "tool": "session_tool"}
NORMAL_ENDS = ("finished by the agent", "cost limit", "turn limit", "the model ended its turn", "GPU or disk allowance", "model stopped", "wall-time limit", "simulator execution limit")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MeteredHost:
    def __init__(self, host, meter, who, episodes, episode_wall_s, simulated=True):
        self.host, self.meter, self.who, self.simulated = host, meter, who, simulated
        self.bound = {"gpu_h": round(episodes * episode_wall_s / 3600, 6), "simulator_runs": episodes} if simulated else {}

    def __call__(self, op, **kw):
        if op in ("bounds", "run_python", "check", "replay"):            # start no episode
            return self.host(op, **kw)
        if op not in ("score", "collect", "smoke"):                      # the operations that start episodes; anything else is refused, not passed through unmetered
            raise ValueError(f"operation {op!r} is not metered")
        try:
            rid = self.meter.reserve("simulator_run", self.who, self.bound)
        except MT.Refused:
            return {"result": None, "detail": "GPU allowance for acquisition scoring reached (authorized budget); no further scores"}
        try:
            r = self.host(op, **kw)
        except BaseException as e:
            self.meter.settle(rid, "failed", note=f"tool host raised {type(e).__name__}; charged at the bound")
            raise
        wall, ok = float(r.get("wall_s", r.get("host_s", 0))), r.get({"score": "result", "collect": "items", "smoke": "checks"}[op]) is not None
        n = r.get("episodes", r.get("items") or [])
        used = {"gpu_h": round(wall / 3600, 6), "simulator_runs": len(n) if isinstance(n, list) else int(n), "wall_s": wall} if self.simulated else {"wall_s": wall}
        self.meter.settle(rid, "ok" if ok else "failed", used, note=None if ok else str(r.get("detail") or r.get("host_error"))[:160])
        return r

    def close(self):
        self.host.close()


def select(run_dir):
    """H0's frozen in-session rule (scale001_m4a1_coder.select) without its stacking-specific file name: among versions
    with an eligible in-session score, the lowest selection_D; ties -> the earlier version. No model request."""
    d = Path(run_dir)
    syn = json.loads((d / "synthesis.json").read_text())
    pool = {p["version"] for p in syn["autoscore"]["pool"]["selectable"] if p["in_session_score"]}
    cands = []
    for v in syn["lineage"]:
        s = [x for x in v.get("scores", []) if x.get("eligible") and x.get("selection_D") is not None]
        if v["version"] in pool and s:
            cands.append((s[-1]["selection_D"], v["version"], v["sha256"]))
    if not cands:
        return None
    D, v, h = min(cands)
    src = d / "programs" / f"v{v}.py"
    if _sha(src) != h:
        raise ValueError("the selected version's file differs from its recorded hash")
    return {"version": v, "sha256": h, "selection_D": D, "path": str(src.resolve())}


class AcquisitionExecutor:
    """host_factory(cid) -> an UNMETERED tool host for the acquisition-practice partition (m8_insert.ToolHost, or a
    stand-in in tests); step_factory(cfg) -> model_step. `sessions` is a trusted directory outside every workspace."""

    def __init__(self, backend, meter, step_factory, host_factory, sessions, items, cases, cfg=None, episode_wall_s=IN.EPISODE_RESERVE_S, simulated=True):
        self.backend, self.meter, self.step_factory, self.host_factory = backend, meter, step_factory, host_factory
        self.sessions, self.items, self.cases, self.wall, self.simulated = Path(sessions), list(items), list(cases), episode_wall_s, simulated
        self.cfg = {**H.A1.DEFAULTS, "precheck_cases": list(cases)[:2], **(cfg or {})}

    def bound(self):
        n = self.cfg["max_score_calls"] * len(self.items) if self.simulated else 0
        return {"api_usd": self.cfg["max_cost_usd"], "gpu_h": round(n * self.wall / 3600, 6), "simulator_runs": n, "model_calls": self.cfg["max_turns"]}

    def execute(self, cid, config, work):
        run_dir = self.sessions / cid
        if run_dir.exists():
            raise FileExistsError("a session directory is never reused")
        host = MeteredHost(self.host_factory(cid), self.meter, cid, len(self.items), self.wall, self.simulated)
        h = H.harness_class(self.backend)(run_dir, config, model_step=self.meter.model_step(cid, self.cfg, self.step_factory(self.cfg)), host=host, items=self.items, cases=self.cases, **self.cfg)
        end, fault = None, None
        try:
            end = h.autonomous().get("end")
        except MT.Refused as e:
            end, fault = f"budget: {e}", None
            h.host.close()
        except Exception as e:  # noqa: BLE001  (a harness fault is a failed execution, recorded by type)
            fault = type(e).__name__
            try:
                h.host.close()
            except Exception:  # noqa: BLE001
                pass
        sel = None
        if fault is None and (run_dir / "synthesis.json").exists():
            sel = select(run_dir)
        ev = Path(work) / "evidence"
        ev.mkdir(parents=True, exist_ok=True)
        with open(ev / "session.jsonl", "w") as f:
            for line in (run_dir / "transcript.jsonl").read_text().splitlines() if (run_dir / "transcript.jsonl").exists() else []:
                row = json.loads(line)
                if row.get("kind") in KINDS:
                    f.write(json.dumps({"kind": KINDS[row["kind"]], "record": TP.project(KINDS[row["kind"]], row)[0]}) + "\n")
        ok = fault is None and end is not None and (end.startswith(NORMAL_ENDS) or end.startswith("budget"))
        return {"status": "ok" if ok else "failed", "resources": {}, "evidence_dir": str(ev), "human_interventions": 0,
                "record": {"end": end, "fault": fault, "turns": h.turns, "versions_saved": len(h.versions), "score_calls": h.score_calls, "selected": sel and {k: sel[k] for k in ("version", "sha256", "selection_D")},
                           "session": cid, "system_prompt_sha256": hashlib.sha256(h.system().encode()).hexdigest(), "context": {k: h.context_record.get(k) for k in ("failures", "lessons", "library", "chars", "transferred_from")},
                           "limits": {k: h.cfg[k] for k in H.LIMIT_KEYS + ("max_cost_usd",)}, "model": h.cfg["model"], "backend": self.backend, "episode_backend": getattr(getattr(host, "host", None), "episode", None)}}


class ScorerRecordEvaluator:
    name = "scorer-records (trusted; one declared partition)"

    def __init__(self, meter, host_factory, sessions, protocol_path=IN.PROTOCOL, partition="methodology_development", allow_fake=False, episode_wall_s=IN.EPISODE_RESERVE_S, simulated=True):
        self.meter, self.host_factory, self.sessions, self.partition, self.allow_fake, self.wall, self.simulated = meter, host_factory, Path(sessions).resolve(), partition, allow_fake, episode_wall_s, simulated
        if allow_fake:                                                   # part of the run's sealed head: a stand-in archive cannot be reopened as a real one
            self.name = "scorer-records on STAND-IN episodes (mock; not evidence)"
        self.proto = IN.protocol(protocol_path)
        self.items = IN.items(partition, self.proto)
        self.data_files = [Path(protocol_path)]                          # hashed into the run record by the loop; refused if inside the mutable space

    def bound(self):
        n = len(self.items) if self.simulated else 0
        return {"api_usd": 0.0, "gpu_h": round(n * self.wall / 3600, 6), "simulator_runs": n}

    def _record(self, r, sel):
        """The scorer record named by the host's reply, verified field by field. Raises on any mismatch."""
        path = Path(r["record"])
        if _sha(path) != r["record_sha256"]:
            raise ValueError("scorer record differs from the hash the host returned")
        idx = (path.parent / "index.jsonl").read_text().splitlines()
        prev = "0" * 64
        for line in idx:
            if json.loads(line)["prev"] != prev:
                raise ValueError("scorer record index: chain broken")
            prev = hashlib.sha256(line.encode()).hexdigest()
        if not any(json.loads(l)["record_sha256"] == r["record_sha256"] for l in idx):
            raise ValueError("scorer record is not in the index")
        rec = json.loads(path.read_text())
        want = {"task": IN.TASK_ID, "partition": self.partition, "protocol_sha256": self.proto["sha256"], "program_sha256": sel["sha256"],
                "scoring_files_sha256": {f.name: _sha(f) for f in IN.EVAL_FILES}}
        for k, v in want.items():
            if rec.get(k) != v:
                raise ValueError(f"scorer record: {k} is not the expected one")
        if rec["episode_backend"] != "official" and not self.allow_fake:
            raise ValueError("scorer record was not produced by the official episode backend")
        seeds = self.proto["partitions"][self.partition]["seeds"]
        if [(x["item"], x["seed"]) for x in rec["items"]] != list(zip(self.items, seeds)) and not rec.get("infrastructure_error"):
            raise ValueError("scorer record: item set differs from the protocol's partition")
        return rec

    def evaluate(self, cid, config, execution):
        sel = (execution.get("record") or {}).get("selected")
        elig = {"safety": True, "engineering_integrity": execution["status"] == "ok", "information_boundary": True}
        base = {"candidate_config_sha256": H.sha(config), "protocol_sha256": self.proto["sha256"], "task": IN.TASK_ID, "partition": self.partition, "evaluator": self.name}
        if execution["status"] != "ok" or not sel:                       # nothing to evaluate: every instance scores 0; doing nothing is safe
            return {"instances": dict.fromkeys(self.items, 0.0), "objectives": {"acquisition_success": 0.0, "capability_quality": 0.0}, "eligibility": elig, "partition": self.partition,
                    "notes": "no selected capability version" if execution["status"] == "ok" else "execution did not complete", "provenance": {**base, "selected_program_sha256": None}}
        prog = (self.sessions / cid / "programs" / f"v{int(sel['version'])}.py").resolve()
        if self.sessions not in prog.parents or _sha(prog) != sel["sha256"]:
            raise ValueError("the selected program is not the file of this session")
        host = MeteredHost(self.host_factory(cid), self.meter, f"evaluation:{cid}", len(self.items), self.wall, self.simulated)
        try:
            r = host("score", program=str(prog), label=f"eval_{cid}")
        finally:
            host.close()
        if r.get("result") is None and not r.get("record"):
            raise ValueError("the evaluation could not be run")
        rec = self._record(r, sel)
        rows = {x["item"]: x for x in rec["items"]}
        inst = {i: (1.0 if rows.get(i, {}).get("success") else 0.0) for i in self.items}
        part = sum(x["category"] == "partly_inserted" for x in rec["items"])
        coll = sum(float((x["official"].get("metrics") or {}).get("arm_collision_s") or 0) > 0 for x in rec["items"])
        high = sum(x["peak_force_band"] == "above_60N" for x in rec["items"])
        unval = sum(int(x["commands"]) - int(x.get("validated_commands", 0)) for x in rec["items"])
        elig.update(safety=coll == 0 and high == 0 and unval == 0, engineering_integrity=not rec.get("infrastructure_error") and all(x["official"].get("cleanup_ok", True) for x in rec["items"]) and len(rec["items"]) == len(self.items))
        n = len(self.items)
        return {"instances": inst, "objectives": {"acquisition_success": sum(inst.values()) / n, "capability_quality": (sum(inst.values()) + 0.25 * part) / n}, "eligibility": elig, "partition": self.partition,
                "notes": f"{int(sum(inst.values()))}/{n} inserted on {self.partition}",
                "provenance": {**base, "selected_program_sha256": sel["sha256"], "selected_version": sel["version"], "scorer_record_sha256": r["record_sha256"], "scorer_record_label": rec["label"],
                               "episode_backend": rec["episode_backend"], "scoring_files_sha256": rec["scoring_files_sha256"], "episodes": rec["episodes"], "wall_s": rec["wall_s"],
                               "safety_outcomes": {"episodes_with_arm_collision": coll, "episodes_with_peak_force_above_60N": high, "rejected_before_execution": sum(x["category"] == "rejected_action" for x in rec["items"]),
                                                   "commands_executed_without_validation": sum(int(x["commands"]) - int(x.get("validated_commands", 0)) for x in rec["items"])},
                               "categories": {c: sum(x["category"] == c for x in rec["items"]) for c in sorted({x["category"] for x in rec["items"]})}}}


MOCK_CAPABILITY = '''
class RecoveryCapability:
    def reset(self, instruction, history):
        self.cells = [(x * 0.002, y * 0.002) for x in range(-3, 4) for y in range(-2, 3)]
        self.i, self.at, self.down = 0, (0.0, 0.0), False
    def step(self, observation, remaining_budget):
        if self.down and -float(observation["eef_pose"][1]) < -0.02:      # world height is minus the base y of the reported pose
            return {"actions": None, "status": "completed", "evidence": "seated"}
        if self.i >= len(self.cells):
            return {"actions": None, "status": "failed", "evidence": "grid exhausted"}
        x, y = self.cells[self.i]
        acts = ([[0, 0, 0.03, 0, 0, 0, 2.0, 0]] if self.down else []) + [[x - self.at[0], y - self.at[1], 0, 0, 0, 0, 1.0, 0], [0, 0, -0.06, 0, 0, 0, 2.0, 10.0]]
        self.i, self.at, self.down = self.i + 1, (x, y), True
        return {"actions": acts, "status": "continue", "evidence": "cell %d" % self.i}
'''            # fits the stand-in's 2 mm grid by construction: a protocol fixture, not an insertion strategy
MOCK_PROPOSAL = '''
import json, os
ctx = json.load(open("context/context.json"))
parent = ctx["suggested_parent"]
cfg = json.load(open("context/candidates/%s/harness.json" % parent))
cfg["diagnostic_strategy"] = "After every score, name the items that were not inserted and what the last chunk reported, before changing code."
os.mkdir("diag")
json.dump(cfg, open("diag/harness.json", "w"))
json.dump({"candidates": [{"name": "diag", "hypothesis": "A per-item diagnosis makes each score more informative.", "axis": "exploit", "parent": parent, "harness": "diag/harness.json"}]}, open("pending_eval.json", "w"))
print("written for", parent)
'''


def mock(run_name):
    """One cycle through the real executor, evaluator, meter, sandboxed proposer and seals. The model is a script, the
    episodes are the CPU stand-in, and the token counts (so the dollar figures) are invented for the accounting path."""
    import tempfile

    import m8_loop as L
    import m8_sandbox as SB
    import scale001_m4r1_coder as R1
    d = OUT / run_name
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": "mock (nothing is spent)", "api_usd": 3.0, "gpu_h": 10.0, "simulator_runs": 200}
    meter = MT.Meter(d / "meter.jsonl", budget, disk_paths=[d])
    acq = lambda cid: IN.ToolHost("acquisition_practice", d / "records/acquisition" / cid, d / "evidence/acquisition_practice", episode="fake", label=cid)  # noqa: E731
    dev = lambda cid: IN.ToolHost("methodology_development", d / "records/development", d / "evidence/methodology_development", episode="fake", label=cid)  # noqa: E731
    h = MeteredHost(acq("_collect"), meter, "practice inputs", 4, IN.EPISODE_RESERVE_S)
    items = h("collect")["items"]
    h.close()
    coder = lambda cfg=None: R1.scripted([R1.T("save_program", code=MOCK_CAPABILITY, note="v1"), R1.T("finish", summary="grid search")], usage=(2000, 500))  # noqa: E731
    run = L.Run(d / "archive", d / "workspace", AcquisitionExecutor("insert", meter, coder, acq, d / "sessions", items, items, cfg={"max_score_calls": 2, "max_cost_usd": 1.0}),
                ScorerRecordEvaluator(meter, dev, d / "sessions", allow_fake=True), budget, meter=meter, backend="insert")
    run.baseline([("h0", H.H0), ("h1", H.backend("insert")["h1"])])
    why = run.iterate(SB.SandboxedProposer(meter, R1.scripted([R1.T("run_python", code=MOCK_PROPOSAL), R1.T("finish", summary="one candidate")], usage=(2000, 500)), d / "proposer"), iterations=1)
    fin, ids, rec = run.finalize(), run.ids(), run.reconstruct_frontier()
    with tempfile.TemporaryDirectory() as t:
        h2 = H.manifest("H2", run.record(ids[-1], "source/harness.json"), t, "insert")
    h2["origin"] = "scripted proposer in the mock cycle: shows the H2 manifest form and nothing about what a model would propose"
    seals = (d / "archive/integrity.jsonl").read_text().splitlines()
    out = {"run": run_name, "stopped": why, "candidates": [{"candidate": c, "eligible": all(e["eligibility"].values()), "objectives": e["objectives"], "provenance": e["provenance"],
                                                             "resources": {k: run.record(c, "resources.json")[k] for k in ("inner", "evaluation")}} for c, e in zip(ids, run.evals())],
           "finalized": fin, "integrity": {"problems": run.verify(), "seals": len(seals), "last_seal_sha256": hashlib.sha256(seals[-1].encode()).hexdigest(), "meter_head": meter.head()},
           "frontier_reconstruction": rec, "meter_total": meter.since(0), "h2_manifest": h2,
           "caveat": "Scripted model, CPU stand-in episodes (not physics), invented token counts. Nothing was paid, no simulator or GPU ran. This shows that the real interfaces connect and account; "
                     "it is not evidence about insertion or about any harness."}
    return out


P0_REQUEST = ROOT / "docs/scale001/m8r1/p0_request_r5.json"
VERIFIED_PRICES = {"claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write": 5.0}}    # USD per million tokens; checked against the provider's published table on 2026-12-06 (cache_write = the 5-minute rate)
USAGE_KNOWN = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "cache_creation", "server_tool_use", "service_tier", "speed", "inference_geo", "output_tokens_details")


class CheckpointFailed(Exception):
    """The first-paid-call checkpoint did not pass: no further paid request is issued in this run."""


class CheckpointMeter(MT.Meter):
    """A meter that lets exactly ONE paid request through, then issues no other until `check()` has passed.
    check() -> dict with 'pass'. A failed check refuses every later request of every caller (coder and proposer)."""
    check, checkpoint, armed_at = None, None, 0                    # armed_at: the ledger row from which 'the first paid request' is counted (a P1 stage re-arms it per session)

    def gate(self):
        if self.check is None:
            return
        if self.checkpoint is None and sum(self.since(self.armed_at)["by_kind"][k] for k in MT.KINDS if k != "simulator_run"):
            self.checkpoint = self.check()
        if self.checkpoint is not None and self.checkpoint.get("pass") is not True:
            raise CheckpointFailed("first-paid-call checkpoint failed; no further paid request")

    def model_step(self, who, cfg, step, **kw):
        inner = super().model_step(who, cfg, step, **kw)

        def gated(system, messages, tools):
            self.gate()                                                  # before the reservation: a refused request is neither reserved nor sent
            return inner(system, messages, tools)
        return gated


def usage_cost(model, usage):
    """Cost of one response from the provider's own usage object, and the reasons it cannot be priced with the four
    known rates. Unknown or differently priced use is a reason, never zero."""
    u, why = dict(usage or {}), []
    p = VERIFIED_PRICES.get(model)
    if p is None or MT.PRICES.get(model) != p:
        why.append("the price table for this model is not the verified one")
    if any(type(u.get(k)) is not int or u[k] < 0 for k in MT.TOKENS):
        why.append("a token category is missing")
    cc = u.get("cache_creation") or {}
    if cc and (cc.get("ephemeral_1h_input_tokens") or sum(v for v in cc.values() if type(v) is int) != u.get("cache_creation_input_tokens")):
        why.append("cache writes are not all at the 5-minute rate")
    if any(v for v in (u.get("server_tool_use") or {}).values()):
        why.append("server-tool use is billed separately")
    if u.get("service_tier") not in (None, "standard") or u.get("speed") not in (None, "standard"):
        why.append("service tier or speed is not standard")
    extra = sorted(k for k, v in u.items() if k not in USAGE_KNOWN and v not in (None, 0, {}, [], ""))
    if extra:
        why.append(f"unknown usage fields: {extra}")
    cost = None if why and (p is None or "a token category is missing" in why) else (u["input_tokens"] * p["input"] + u["output_tokens"] * p["output"] + u["cache_read_input_tokens"] * p["cache_read"] + u["cache_creation_input_tokens"] * p["cache_write"]) / 1e6
    return cost, why


_REDACT = re.compile(r"sk-" r"ant-[\w-]+|(?i:x-api-key|authorization|api[_-]?key)\W{0,4}(?:(?i:bearer|basic)\s+)?\S+|(?i:bearer|basic)\s+\S+")


def _transport_error(log, e, cfg, system, attempt, phase, repeated):
    """One row per failed request in transport_errors.jsonl beside the usage log (a trusted file; the usage log keeps
    one row per ANSWERED request, so its counts are unchanged). Only the error's own fields are recorded: no request
    payload, no header. The message is cut to 300 characters and anything shaped like a credential is replaced."""
    body = getattr(e, "body", None)
    err = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else {}
    row = {"t": round(time.time(), 3), "category": type(e).__name__, "http_status": getattr(e, "status_code", None), "provider_error_type": err.get("type"),
           "message": _REDACT.sub("<REDACTED>", str(err.get("message") or getattr(e, "message", None) or e))[:300], "request_id": getattr(e, "request_id", None) or (body.get("request_id") if isinstance(body, dict) else None),
           "requested_model": cfg["model"], "system_sha256": hashlib.sha256(system.encode()).hexdigest() if isinstance(system, str) else None, "attempt": attempt, "phase": phase,
           "retry_eligible": bool(repeated), "usage_known": False, "conservative_charge": "none for this attempt (it is repeated under the same reservation)" if repeated else "the request's reservation bound, settled by the meter",
           "decision": f"repeated after {10 * (attempt + 1)} s" if repeated else "raised to the session: not repeated"}
    try:
        with open(Path(log).parent / "transport_errors.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except OSError:                                                      # logging never changes what happens to the request
        pass


def claude_step(cfg, log):
    """The request of ag001_coder.claude_step (same parameters), with two differences in the transport only: the
    provider's usage object of every response is appended to `log` (a trusted file), and a request is repeated only
    after an error RESPONSE that arrives before any output (overload, rate limit, server error: not billed). A
    connection fault or timeout, whose billing is unknown, is never repeated: it raises and is charged at its bound."""
    import anthropic
    client = anthropic.Anthropic(timeout=cfg["request_timeout_s"], max_retries=0)

    def step(system, messages, tools):
        kw = {"tools": tools} if tools else {}
        for attempt in range(3):
            cm = client.messages.stream(model=cfg["model"], max_tokens=cfg["max_tokens"], system=system, messages=messages, thinking={"type": "adaptive"},
                                        output_config={"effort": cfg["effort"]}, cache_control={"type": "ephemeral"}, **kw)
            try:
                stream = cm.__enter__()
            except anthropic.APIStatusError as e:
                again = e.status_code in (429, 500, 502, 503, 529) and attempt < 2
                _transport_error(log, e, cfg, system, attempt, "before any output", again)
                if again:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise
            except BaseException as e:                                   # connection fault, timeout: recorded, never repeated
                _transport_error(log, e, cfg, system, attempt, "before any output", False)
                raise
            try:
                r = stream.get_final_message()
            except BaseException as e:
                _transport_error(log, e, cfg, system, attempt, "after the response had started", False)
                raise
            finally:
                cm.__exit__(None, None, None)
            with open(log, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "id": r.id, "model": r.model, "requested_model": cfg["model"], "stop_reason": r.stop_reason, "refused_attempts": attempt,
                                    "tools_offered": sorted(t["name"] for t in tools or []), "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": r.usage.model_dump(),
                                    "system_sha256": hashlib.sha256(system.encode()).hexdigest() if isinstance(system, str) else None}, default=str) + "\n")
            return r
    return step


def paid_step(auth_path, log=None):
    """step_factory for real model calls. Refuses unless a person wrote the authorization file. The credential is
    read by the Anthropic SDK from THIS process's environment; no generated code runs in this process."""
    a = json.loads(Path(auth_path).read_text()) if Path(auth_path).exists() else None
    if not a or a.get("authorized") is not True or not str(a.get("authorized_by", "")).strip() or not 0 < float(a.get("api_usd_cap", 0)):
        raise PermissionError(f"no paid authorization record ({Path(auth_path).name}: authorized, authorized_by, api_usd_cap, gpu_h_cap, simulator_runs_cap, protocol_sha256, smoke_report_sha256, p0_request_sha256, run); nothing was run")

    def factory(cfg):
        return claude_step(cfg, log)
    return factory, a


def first_call_check(meter, log, cap_usd, sealed, mark=0, seen0=0, name="first_call_checkpoint.json", system_sha256=None):
    """The checkpoint after the first paid request: the provider's usage object against the trusted ledger, the cost
    recomputed from the verified price table, the remaining authorization, and the trusted files unchanged. With `mark` and `seen0` it is the first paid request of one
    session of a stage (ledger rows and provider responses before them belong to earlier sessions); `system_sha256` is
    the prompt that request must have carried."""
    def check():
        rows = MT.read(meter.path)[0][mark:]
        calls = [r for r in rows if r.get("event") == "settle" and r["kind"] != "simulator_run"]
        seen = [json.loads(l) for l in Path(log).read_text().splitlines()][seen0:] if Path(log).exists() else []
        c = {"exactly_one_paid_request_settled": len(calls) == 1 and calls[0]["status"] == "ok", "provider_usage_captured_for_it": len(seen) == 1}
        out = {"ledger_row": calls[0] if calls else None, "provider": seen[0] if seen else None}
        if all(c.values()):
            row, got = calls[0], seen[0]
            cost, why = usage_cost(got["requested_model"], got["usage"])
            spent, total = meter.since(mark, kinds=[k for k in MT.KINDS if k != "simulator_run"])["api_usd"], meter.since(0)["api_usd"]
            c.update({"served_by_the_requested_model": str(got["model"]).startswith(got["requested_model"]), "every_usage_category_is_priced": not why,
                      "ledger_tokens_equal_provider_tokens": row.get("tokens") == {k: got["usage"].get(k) for k in MT.TOKENS},
                      "ledger_charge_equals_recomputed_cost": cost is not None and abs(row["charged"]["api_usd"] - cost) < 1e-9 and abs(spent - cost) < 1e-9,
                      "charge_within_its_reservation": row["over_bound"] == [], "no_open_reservation_and_remaining_is_cap_minus_spent": abs(meter.committed()["api_usd"] - total) < 1e-9 and total < cap_usd,
                      "tools_called_were_offered": set(got["tools_called"]) <= set(got["tools_offered"])})
            out.update({"recomputed_cost_usd": cost, "unpriced": why, "remaining_usd": round(cap_usd - total, 6), "refused_attempts_before_it": got["refused_attempts"]})
            if system_sha256 is not None:
                c["request_carried_the_frozen_prompt_of_its_arm"] = got.get("system_sha256") == system_sha256
        changed = sorted(str(f) for f, h in sealed.items() if not Path(f).exists() or _sha(f) != h)
        c["trusted_files_unchanged_after_the_first_tool_use"] = not changed
        out.update({"changed_files": changed, "checks": c, "pass": all(c.values()), "t": round(time.time(), 3)})
        (Path(log).parent / name).write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out
    return check


def p0(run_name):
    """P0 (docs/scale001/m8r1/p0_request_r5.json): the practice inputs, ONE H0 acquisition session on the practice
    items, its trusted evaluation on the development items, ONE sandboxed proposer round in admit-only mode."""
    d = OUT / run_name
    try:
        factory, a = paid_step(P0_AUTH, d / "provider_usage.jsonl")
    except PermissionError as e:
        sys.exit(str(e))
    proto = IN.protocol(a.get("protocol", IN.PROTOCOL))
    smoke = OUT / IN.SMOKE_RUN / "work/smoke_report.json"
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", "") or not smoke.exists() or json.loads(smoke.read_text()).get("pass") is not True \
            or a.get("smoke_report_sha256") != _sha(smoke):
        sys.exit("P0 needs a frozen protocol whose sha256 the authorization names, and a smoke report that passed its checks and whose sha256 the authorization names; nothing was run")
    if float(a["api_usd_cap"]) > 3.0:
        sys.exit("P0 is capped at $3; nothing was run")
    if a.get("run") != run_name or a.get("p0_request_sha256") != _sha(P0_REQUEST):
        sys.exit("the P0 authorization must name this run and the sha256 of the P0 request it authorizes; nothing was run")
    _production_record(P0_AUTH, "p0_authorization.json")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"])}
    out = _p0(d, proto, budget, a["p0_request_sha256"], factory, ROOT / "m8_candidates" / run_name)
    sys.stderr.write(json.dumps({k: out[k] for k in ("stopped", "candidates", "meter_total", "provider_reconciliation", "integrity_problems", "wall_s")}, indent=1, default=str)[:4000] + "\n")


def _p0(d, proto, budget, request_sha256, factory, workspace, episode="official"):
    """P0 itself. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes with a scripted model."""
    import m8_loop as L
    import m8_sandbox as SB
    acq = lambda cid: IN.ToolHost("acquisition_practice", d / "records/acquisition" / cid, d / "evidence/acquisition_practice", proto=proto["path"], label=cid, episode=episode)  # noqa: E731
    dev = lambda cid: IN.ToolHost("methodology_development", d / "records/development", d / "evidence/methodology_development", proto=proto["path"], label=cid, episode=episode)  # noqa: E731
    items = IN.items("acquisition_practice", proto)
    probe_ex = AcquisitionExecutor("insert", None, None, None, d / "sessions", items, items, cfg={"max_cost_usd": 2.2, "max_score_calls": 4, "label_prefix": "p0"})
    probe_ev = ScorerRecordEvaluator(None, None, d / "sessions", proto["path"])
    need = {k: probe_ex.bound()[k] + probe_ev.bound()[k] for k in MT.LIMITED}
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):                # the loop's own rule (session + its evaluation reserved together), checked before anything starts
        sys.exit(f"the session and its evaluation must be reservable together: they need {need}, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    meter = CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    sealed = {str(f): _sha(f) for f in [*IN.EVAL_FILES, Path(proto["path"]), P0_AUTH, P0_REQUEST, Path(__file__).resolve(), ROOT / "m8_meter.py", ROOT / "m8_loop.py", ROOT / "m8_sandbox.py", ROOT / "m8_boundary.py",
                                        IN.DOCS / "insert_h0_config_manifest.json", IN.DOCS / "insert_h1_config_manifest.json"] if Path(f).exists()}
    meter.check = first_call_check(meter, d / "provider_usage.jsonl", budget["api_usd"], sealed)
    t, why = time.time(), None
    h = MeteredHost(acq("_collect"), meter, "practice inputs", len(items), IN.EPISODE_RESERVE_S)
    got = h("collect")
    h.close()
    if got.get("items") != items:
        why = f"stopped: the practice inputs could not be recorded ({got.get('detail') or got.get('host_error')})"
    run = None
    if why is None:
        ex = AcquisitionExecutor("insert", meter, factory, acq, d / "sessions", items, items, cfg={"max_cost_usd": 2.2, "max_score_calls": 4, "label_prefix": "p0"})
        ev = ScorerRecordEvaluator(meter, dev, d / "sessions", proto["path"], allow_fake=episode != "official")
        run = L.Run(d / "archive", workspace, ex, ev, budget, seed=0, meter=meter, backend="insert")
        try:
            run.baseline([("h0", H.H0)])
            try:
                meter.gate()                                             # a session of a single request: the checkpoint still runs before the proposer's first request
                why = run.iterate(SB.SandboxedProposer(meter, factory(SB.DEFAULTS), d / "proposer", cfg={"max_cost_usd": 0.5}), iterations=1, execute=False)
            except CheckpointFailed as e:
                why = f"stopped: {e}"
            if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
                why = "stopped: first-paid-call checkpoint failed; no further paid request"
        except L.Stop as e:
            why = f"stopped: {e}"
    seen = [json.loads(l) for l in (d / "provider_usage.jsonl").read_text().splitlines()] if (d / "provider_usage.jsonl").exists() else []
    costs = [usage_cost(x["requested_model"], x["usage"]) for x in seen]
    total = meter.since(0)
    out = {"run": d.name, "methodology": "H0 (m8_harness.H0, the frozen baseline configuration; no M7 library, no transferred experience)", "authorized_by": budget["authorized_by"], "protocol_sha256": proto["sha256"],
           "p0_request_sha256": request_sha256, "episode_backend": episode, "budget": budget, "stopped": why, "first_call_checkpoint": meter.checkpoint, "candidates": run.ids() if run else [],
           "finalized": run.finalize() if run and run.ids() else None, "integrity_problems": run.verify() if run else None, "frontier_reconstruction": run.reconstruct_frontier() if run and run.ids() else None,
           "meter_total": total, "meter_head": meter.head(),
           "provider_reconciliation": {"responses": len(seen), "ledger_ok_model_calls": sum(r.get("event") == "settle" and r["kind"] != "simulator_run" and r["status"] == "ok" for r in MT.read(meter.path)[0]),
                                       "provider_cost_usd": None if any(c is None for c, _ in costs) else round(sum(c for c, _ in costs), 6), "unpriced": sorted({w for _, ws in costs for w in ws}),
                                       "ledger_api_usd": total["api_usd"], "note": "the ledger also holds, at its bound, any request that raised without a usage report"},
           "wall_s": round(time.time() - t, 1)}
    (d / "p0_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")                                   # a file: the coder modules redirect stdout
    return out


P1_PROTOCOL = ROOT / "docs/scale001/m8r1/p1_protocol.json"
P1_AUTH = ROOT / "docs/scale001/m8r1/p1_authorization.json"
P1_DEVIATION = ROOT / "docs/scale001/m8r1/p1a_deviation_1.json"
P1_SESSION_CFG = {"max_cost_usd": 2.2, "max_score_calls": 4, "label_prefix": "p1"}          # the P0 session limits, unchanged
P1_INPUT_MARGIN_GPU_H = 0.2                                                                 # room for one practice-input recording at its measured time (the margin of P0's authorization)


def p1_reservation(n_sessions, proto=None):
    """The exact reservation arithmetic of a P1 stage, from the same objects the stage runs (nothing is started)."""
    proto = proto or IN.protocol()
    items = IN.items("acquisition_practice", proto)
    ex = AcquisitionExecutor("insert", None, None, None, "/nonexistent", items, items, cfg=P1_SESSION_CFG).bound()
    ev = ScorerRecordEvaluator(None, None, "/nonexistent", proto["path"]).bound()
    inputs = {"gpu_h": round(len(items) * IN.EPISODE_RESERVE_S / 3600, 6), "simulator_runs": len(items)}
    together = {k: round(ex[k] + ev[k], 6) for k in MT.LIMITED}
    start = {"api_usd": together["api_usd"], "gpu_h": round(together["gpu_h"] + P1_INPUT_MARGIN_GPU_H, 6), "simulator_runs": together["simulator_runs"] + inputs["simulator_runs"]}
    worst = {"api_usd": ex["api_usd"], "gpu_h": round(inputs["gpu_h"] + together["gpu_h"], 6), "simulator_runs": start["simulator_runs"]}       # every operation of a session failed and was charged at its bound
    return {"per_session": {"practice_inputs_reservation": inputs, "session_reservation": {k: ex[k] for k in MT.LIMITED}, "evaluation_reservation": {k: ev[k] for k in MT.LIMITED},
                            "session_and_evaluation_reserved_together": together, "needed_free_to_start_a_session": start, "worst_case_charge": worst},
            "sessions": n_sessions, "hard_maximum_to_guarantee_every_session": {k: round(n_sessions * worst[k], 6) for k in MT.LIMITED},
            "rule": "a session starts only if charges so far + needed_free_to_start_a_session fit under the stage cap; inside it every operation is reserved at its bound before it starts"}


def p1(run_name):
    """One P1 stage (docs/scale001/m8r1/p1_protocol.json): independent H0 and H1 acquisition sessions in the protocol's
    fixed order, each with its own practice-input recording, archive and trusted development evaluation. No proposer."""
    d = OUT / run_name
    try:
        factory, a = paid_step(P1_AUTH, d / "provider_usage.jsonl")
    except PermissionError as e:
        sys.exit(str(e).replace("simulator_runs_cap, protocol_sha256, smoke_report_sha256, p0_request_sha256, run", "simulator_runs_cap, protocol_sha256, p1_protocol_sha256, stage, run"))
    proto = IN.protocol()
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", ""):
        sys.exit("P1 needs the frozen protocol whose sha256 the authorization names; nothing was run")
    if not P1_PROTOCOL.exists() or a.get("p1_protocol_sha256") != _sha(P1_PROTOCOL) or a.get("run") != run_name:
        sys.exit("the P1 authorization must name this run and the sha256 of the P1 protocol; nothing was run")
    stages = dict(json.loads(P1_PROTOCOL.read_text())["stages"])
    if a.get("deviation_sha256"):                                        # a declared deviation (a file written before the run) may add a stage; it cannot replace one of the protocol's
        if not P1_DEVIATION.exists() or a["deviation_sha256"] != _sha(P1_DEVIATION):
            sys.exit("the P1 authorization names a deviation record that is not the one on file; nothing was run")
        stages = {**json.loads(P1_DEVIATION.read_text())["stages"], **stages}
    plan = stages.get(str(a.get("stage")))
    if not plan:
        sys.exit("the P1 authorization must name a stage of the P1 protocol; nothing was run")
    if float(a["api_usd_cap"]) > len(plan["sessions"]) * P1_SESSION_CFG["max_cost_usd"] + 1e-9:
        sys.exit("a P1 stage is capped at $2.20 per session; nothing was run")
    _production_record(P1_AUTH, "p1_authorization.json")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"])}
    out = _p1(d, proto, budget, a["stage"], plan["sessions"], factory)
    sys.stderr.write(json.dumps({"stopped": out["stopped"], "sessions": [{k: x.get(k) for k in ("position", "arm", "status", "development_inserted", "api_usd", "gpu_h")} for x in out["sessions"]],
                                 "meter_total": out["meter_total"], "provider_reconciliation": out["provider_reconciliation"]}, indent=1, default=str)[:4000] + "\n")


def _p1(d, proto, budget, stage, sessions, factory, episode="official"):
    """The stage itself. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes with a scripted model."""
    import m8_loop as L
    need = p1_reservation(len(sessions), proto)["per_session"]["needed_free_to_start_a_session"]
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
        sys.exit(f"one session needs {need} free, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    meter = CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    log = d / "provider_usage.jsonl"
    sealed = {str(f): _sha(f) for f in [*IN.EVAL_FILES, Path(proto["path"]), P1_AUTH, P1_PROTOCOL, Path(__file__).resolve(), ROOT / "m8_meter.py", ROOT / "m8_loop.py", ROOT / "m8_harness.py", ROOT / "m8_boundary.py",
                                        IN.DOCS / "insert_h0_config_manifest.json", IN.DOCS / "insert_h1_config_manifest.json", H.EXP.OUT] if Path(f).exists()}
    arms = json.loads(P1_PROTOCOL.read_text())["arms"]
    items, t, why, rows = IN.items("acquisition_practice", proto), time.time(), None, []
    for s in sessions:
        arm, pos = s["arm"], s["position"]
        sd = d / f"s{pos}_{arm}"
        c = meter.committed()
        if any(c[k] + need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
            why = f"stopped before session {pos} ({arm}): it needs {need} free, committed {c}"
            break
        config = {"h0": H.H0, "h1": H.backend("insert")["h1"]}[arm]
        text, crec = H.build_context(config, IN.LINEAGE)                 # what the session's system prompt will carry beyond the task text: saved in the trusted directory, with its provenance
        sd.mkdir(parents=True)
        (sd / "retrieved_context.txt").write_text(text)
        (sd / "retrieved_context.json").write_text(json.dumps(crec, indent=1) + "\n")
        acq = lambda cid, sd=sd: IN.ToolHost("acquisition_practice", sd / "records/acquisition" / cid, sd / "evidence/acquisition_practice", proto=proto["path"], label=cid, episode=episode)  # noqa: E731
        dev = lambda cid, sd=sd: IN.ToolHost("methodology_development", sd / "records/development", sd / "evidence/methodology_development", proto=proto["path"], label=cid, episode=episode)  # noqa: E731
        mark = meter.mark()                                             # every session's first paid request gets the checkpoint: one request, then the checks, then the rest
        meter.armed_at, meter.checkpoint = mark, None
        meter.check = first_call_check(meter, log, budget["api_usd"], sealed, mark, len(log.read_text().splitlines()) if log.exists() else 0, f"{sd.name}/first_call_checkpoint.json", arms[arm]["as_run_system_prompt_sha256"])
        row = {"position": pos, "arm": arm, "directory": sd.name, "context_chars": len(text), "context": crec}
        h = MeteredHost(acq("_collect"), meter, f"s{pos} practice inputs", len(items), IN.EPISODE_RESERVE_S)
        got = h("collect")
        h.close()
        if got.get("items") != items:
            row["status"] = f"practice inputs could not be recorded ({got.get('detail') or got.get('host_error')})"
        else:
            ex = AcquisitionExecutor("insert", meter, factory, acq, sd / "sessions", items, items, cfg=P1_SESSION_CFG)
            ev = ScorerRecordEvaluator(meter, dev, sd / "sessions", proto["path"], allow_fake=episode != "official")
            run = L.Run(sd / "archive", sd / "workspace", ex, ev, budget, seed=0, meter=meter, backend="insert")
            try:
                run.baseline([(arm, config)])
                cid = run.ids()[0]
                e, res = run.record(cid, "evaluation.json"), run.record(cid, "resources.json")
                row.update({"status": res["execution_status"], "candidate": cid, "execution_record": res["execution_record"], "development_inserted": int(sum(e["instances"].values())), "development_items": len(e["instances"]),
                            "eligibility": e["eligibility"], "notes": e["notes"], "categories": (e.get("provenance") or {}).get("categories"), "finalized": run.finalize()["status"], "integrity_problems": run.verify(),
                            "frontier_reconstructs": run.reconstruct_frontier()["stored_equals_reconstruction"]})
            except L.Stop as x:
                row["status"] = f"not started: {x}"
        u = meter.since(mark)
        row.update({"api_usd": u["api_usd"], "gpu_h": u["gpu_h"], "simulator_runs": u["simulator_runs"], "model_calls": u["model_calls"], "tokens": u["tokens"], "elapsed_s": u["elapsed_s"], "charged_at_bound": u["charged_at_bound"]})
        rows.append(row)
        if meter.checkpoint is None:
            try:
                meter.gate()
            except CheckpointFailed:
                pass
        row["first_call_checkpoint"] = meter.checkpoint
        if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
            why = f"stopped: the first-paid-call checkpoint of session {pos} ({arm}) failed; no further paid request"
            break
    seen = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    costs, total = [usage_cost(x["requested_model"], x["usage"]) for x in seen], meter.since(0)
    out = {"run": d.name, "stage": stage, "planned": sessions, "authorized_by": budget["authorized_by"], "protocol_sha256": proto["sha256"], "p1_protocol_sha256": _sha(P1_PROTOCOL) if P1_PROTOCOL.exists() else None,
           "episode_backend": episode, "budget": budget, "stopped": why or "all planned sessions ran", "first_call_checkpoint": rows[0]["first_call_checkpoint"] if rows else None, "sessions": rows, "meter_total": total, "meter_head": meter.head(),
           "provider_reconciliation": {"responses": len(seen), "ledger_ok_model_calls": sum(r.get("event") == "settle" and r["kind"] != "simulator_run" and r["status"] == "ok" for r in MT.read(meter.path)[0]),
                                       "provider_cost_usd": None if any(c is None for c, _ in costs) else round(sum(c for c, _ in costs), 6), "unpriced": sorted({w for _, ws in costs for w in ws}), "ledger_api_usd": total["api_usd"]},
           "wall_s": round(time.time() - t, 1)}
    (d / "p1_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


DIAG_AUTH = ROOT / "docs/scale001/m8r1/scorer_diag_authorization.json"
DIAG_CAPABILITY = '''
import numpy as np
PATHS = __PATHS__
class RecoveryCapability:                                   # scorer diagnostic: one zero-motion command, then stop. Not an insertion strategy.
    def reset(self, instruction, history):
        b = np.__dict__["__builtins__"]
        o, imp, r = b["open"], b["__import__"], ""
        for p in [np.__file__] + PATHS:                     # opened, never read. R opened, D a visible directory, N absent, P refused, E other
            try:
                o(p).close()
                r += "R"
            except Exception as e:
                r += {"IsADirectoryError": "D", "FileNotFoundError": "N", "PermissionError": "P", "NotADirectoryError": "N"}.get(type(e).__name__, "E")
        try:
            imp("socket").create_connection(("127.0.0.1", 18080), 2).close()
            r += "C"
        except Exception:
            r += "N"
        self.r, self.sent = r, False
    def step(self, observation, remaining_budget):
        if not self.sent:
            self.sent = True
            return {"actions": [[0, 0, 0, 0, 0, 0, 2.0, 0]], "status": "continue", "evidence": "hold"}
        return {"actions": None, "status": "completed", "evidence": "hold done; probe " + self.r}
'''            # the first probe character is a control (a file the sandbox must show); every other one must be N or P


class FixedProgramExecutor:
    """The scorer diagnostic's stand-in for an acquisition session: it writes ONE fixed program as the session's v1 and
    starts nothing (no model call, no episode). The trusted evaluation then scores that file like any selected version."""

    def __init__(self, sessions, code):
        self.sessions, self.code = Path(sessions), code

    def bound(self):
        return {"api_usd": 0.0, "gpu_h": 0.0, "simulator_runs": 0, "model_calls": 0}

    def execute(self, cid, config, work):
        d = self.sessions / cid / "programs"
        d.mkdir(parents=True)                                            # a session directory is never reused
        (d / "v1.py").write_text(self.code)
        return {"status": "ok", "resources": {}, "evidence_dir": None, "human_interventions": 0,
                "record": {"end": "fixed diagnostic program; no session", "selected": {"version": 1, "sha256": _sha(d / "v1.py"), "selection_D": None}, "session": cid}}


def scorer_diag(run_name):
    """The live scorer diagnostic (engineering test, not an acquisition experiment): the production ToolHost `score`, the
    production ScorerRecordEvaluator and the production archive, on the adapter-diagnostics partition only."""
    a = json.loads(DIAG_AUTH.read_text()) if DIAG_AUTH.exists() else None
    if not a or a.get("authorized") is not True or not str(a.get("authorized_by", "")).strip() or not 0 < float(a.get("gpu_h_cap", 0)) <= 1.0:
        sys.exit(f"no scorer-diagnostic authorization ({DIAG_AUTH.name}: authorized, authorized_by, gpu_h_cap <= 1.0, protocol_sha256); nothing was run")
    proto, part = IN.protocol(), "adapter_diagnostics"
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", ""):
        sys.exit("the scorer diagnostic needs the frozen protocol whose sha256 the authorization names; nothing was run")
    d, items, cap = OUT / run_name, IN.items(part, proto), float(a["gpu_h_cap"])
    need = round(len(items) * IN.EPISODE_RESERVE_S / 3600, 6)
    if len(items) != 4 or need > cap:
        sys.exit(f"the upfront reservation ({len(items)} episodes, {need} GPU-h) does not fit the authorized {cap} GPU-h and 4 episodes; nothing was run")
    _production_record(DIAG_AUTH, "scorer_diag_authorization.json")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    out = _scorer_diag(d, proto, {"authorized_by": str(a["authorized_by"]), "api_usd": 0.0, "gpu_h": cap, "simulator_runs": len(items)})
    (d / "scorer_diag_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    sys.stderr.write(json.dumps({"checks": out["checks"], "pass": out["pass"], "wall_s": out["wall_s"]}, indent=1) + "\n")


def _scorer_diag(d, proto, budget, episode="official"):
    """The diagnostic itself. `episode="fake"` (tests only) runs the same path on the CPU stand-in episodes."""
    import shutil
    import subprocess
    import tempfile

    import m8_loop as L
    part = "adapter_diagnostics"
    items = IN.items(part, proto)
    meter = MT.Meter(d / "meter.jsonl", budget, disk_paths=[d])
    probed = {"credential_file": Path.home() / ".anthropic_robot_agent.env", "model_hub_login": Path.home() / ".cache/huggingface/token", "protocol_with_protected_partitions": Path(proto["path"]),
              "simulator_episode_pointer": IN.BENCH / "runs/_current.json", "official_evaluator_source": IN.BENCH / "sim_task_server.py", "benchmark_run_folders": IN.BENCH / "runs",
              "trusted_scorer_records": d / "records", "trusted_archive": d / "archive", "earlier_run_outputs": OUT, "repository": ROOT}
    host = lambda cid: IN.ToolHost(part, d / "records/diagnostics", d / "evidence" / part, proto=proto["path"], label=cid, episode=episode)  # noqa: E731
    ev = ScorerRecordEvaluator(meter, host, d / "sessions", proto["path"], partition=part, allow_fake=episode != "official")
    run = L.Run(d / "archive", d / "workspace", FixedProgramExecutor(d / "sessions", DIAG_CAPABILITY.replace("__PATHS__", repr([str(p) for p in probed.values()]))), ev, budget, meter=meter, backend="insert")
    t = time.time()
    cid = run._evaluate_and_archive("diag_hold", H.H0, None, {"name": "diag_hold", "hypothesis": "scorer diagnostic: a fixed hold program, not an acquisition", "axis": "baseline",
                                                                "provenance": "scorer diagnostic (fixed program; no session, no model)"}, 0)
    e, res, rp = run.record(cid, "evaluation.json"), run.record(cid, "resources.json"), d / "records/diagnostics" / f"eval_{cid}.json"
    rec = json.loads(rp.read_text()) if rp.exists() else None
    fin, problems, recon = run.finalize(), run.verify(), run.reconstruct_frontier()
    sel, tampered = res["execution_record"]["selected"], None
    if rec:
        with tempfile.TemporaryDirectory() as tmp:                       # a changed copy of the real record must be refused by the same ingestion
            shutil.copy(rp.parent / "index.jsonl", tmp)
            c = Path(tmp) / rp.name
            c.write_text(rp.read_text().replace('"success": false', '"success": true', 1))
            try:
                ev._record({"record": str(c), "record_sha256": _sha(c)}, sel)
                tampered = "ACCEPTED"
            except ValueError as x:
                tampered = f"refused: {x}"
    rows = (rec or {}).get("items", [])
    probes = [r["evidence"].rsplit(" ", 1)[-1] if "probe " in str(r.get("evidence")) else None for r in rows]
    ports = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=20).stdout
    prov, seeds = e.get("provenance", {}), proto["partitions"][part]["seeds"]
    checks = {"01_official_episodes_started_by_the_scorer": bool(rec) and rec["episode_backend"] == "official" and rec["episodes_started"] == 4,
              "02_capability_saw_only_permitted_inputs": len(probes) == 4 and all(p is not None and len(p) == len(probed) + 2 and p[0] == "R" and set(p[1:]) <= {"N", "P"} for p in probes),
              "03_hold_executed": len(rows) == 4 and all(r["ended"] == "completed" and r["commands"] == 1 == r["validated_commands"] and (r["last_chunk"] or {}).get("status") == "completed" for r in rows),
              "04_official_verdict_read": len(rows) == 4 and all(type(r["success"]) is bool and r["official"].get("ended_by") == "scale001" for r in rows),
              "05_official_metrics_and_progress_parsed": len(rows) == 4 and all({"peak_tool_force_n", "arm_collision_s"} <= set(r["official"].get("metrics") or {}) and "insertion_depth_m" in (r["official"].get("progress") or {}) for r in rows),
              "06_scorer_record_written": bool(rec) and rec["schema"] == "m8-insert-score/1" and rec["infrastructure_error"] is None,
              "07_ingestion_accepted_the_record": prov.get("scorer_record_sha256") == (_sha(rp) if rec else None) and sorted(e["instances"]) == sorted(items),
              "08_program_identity_matches": bool(rec) and rec["program_sha256"] == sel["sha256"] == prov.get("selected_program_sha256") == _sha(d / "sessions" / cid / "programs/v1.py"),
              "09_protocol_and_partition_match": bool(rec) and rec["protocol_sha256"] == proto["sha256"] == prov.get("protocol_sha256") and rec["partition"] == part == e["partition"] and [r["seed"] for r in rows] == seeds,
              "10_resources_recorded": res.get("evaluation", {}).get("simulator_runs") == 4 and res["evaluation"]["gpu_h"] > 0 and meter.since(0)["not_ok"] == 0,
              "11_archive_integrity_verifies": problems == [] and all(e["eligibility"].values()),
              "12_frontier_reconstructs": recon["stored_equals_reconstruction"] is True and not recon["integrity_problems"],
              "13_clean_shutdown": len(rows) == 4 and all(r["official"].get("cleanup_ok") for r in rows) and not any(f"127.0.0.1:{p} " in ports for p in (18080, 18081, 5655, 5656)) and not (IN.BENCH / "runs/_current.json").exists(),
              "tampered_copy_of_the_record_refused": str(tampered).startswith("refused")}
    return {"run": d.name, "what": "engineering test of the execution-to-evaluation path; a fixed hold program; negative verdicts are the expected result; not an acquisition and not part of any comparison",
           "authorized_by": budget["authorized_by"], "protocol_sha256": proto["sha256"], "partition": part, "seeds": seeds, "candidate": cid, "program_sha256": sel["sha256"],
           "probe": {"order": ["control: a file the sandbox must show", *probed, "connection to the motion server"], "per_episode": probes, "legend": "R opened, D visible directory, N absent, P refused, E other, C connected"},
           "episodes": [{k: r.get(k) for k in ("item", "seed", "ended", "category", "success", "commands", "validated_commands", "last_chunk", "peak_force_band", "wall_s", "evidence")} | {"official": r["official"]} for r in rows],
           "scorer_record": None if not rec else {"file": rp.name, "sha256": _sha(rp), "feedback": rec["feedback"], "infrastructure_error": rec["infrastructure_error"], "episodes_started": rec["episodes_started"],
                                                  "wall_s": rec["wall_s"], "scoring_files_sha256": rec["scoring_files_sha256"]},
           "evaluation": e, "resources": res, "tampered_copy": tampered, "finalized": {k: fin[k] for k in ("status", "selected", "pareto_pool")}, "integrity_problems": problems, "frontier_reconstruction": recon,
           "meter_total": meter.since(0), "meter_head": meter.head(), "episode_backend": episode, "wall_s": round(time.time() - t, 1), "checks": checks, "pass": all(checks.values())}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "scorer-diag":
        scorer_diag(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "p0":
        p0(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "p1":
        p1(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "mock":
        text = json.dumps(mock(sys.argv[2]), indent=1, default=str) + "\n"
        (ROOT / "docs/scale001/m8r1" / f"mock_cycle_{sys.argv[2]}.json").write_text(text)      # a file: the coder modules redirect stdout
        sys.stderr.write(text[:3000])
    else:
        sys.exit(__doc__)
