#!/usr/bin/env python3
"""SCALE001-M8-R1: the proposer sandbox and the sandboxed coding-agent proposer (no model call is made by importing or
testing this file; a real call needs a model step built by m8_real under a written authorization).

WHO HOLDS WHAT
  trusted process (this one)   the model credential, the meter, the conversation loop. It executes NO text the model
                               writes; it only forwards the model's run_python code into the sandbox and returns the
                               sandbox's output.
  sandbox (bubblewrap)         the proposer's code. It sees: /usr read-only (interpreter), /workspace (the iteration
                               directory, writable), /workspace/context (the loop's context copy, read-only). Nothing
                               else exists there: no home directory, no repository, no archive, no evaluation data, no
                               credential file. No network (all namespaces unshared), no inherited environment
                               (bwrap is exec'd with a two-variable environment and --clearenv), no process creation
                               (the project's seccomp filter, robot_agent.code_sandbox.seccomp_program, unchanged), a
                               file-size limit and a wall-clock limit.
The flags are the ones of robot_agent.code_sandbox._bwrap_argv plus the two binds; that module is imported, not edited.
After a proposer round the loop STILL applies its own checks to what was written (canonical path, no symbolic link,
exact file set, bounded no-follow read, schema allowlist, text scan): the sandbox confines the proposer, the checks
decide what is admitted.

  .venv/bin/python m8_sandbox.py selftest <dir>      filesystem / environment / network / symlink probes, no model"""
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from robot_agent import code_sandbox as CS  # noqa: E402

PYTHON = "/usr/bin/python3"
LIMITS = {"address_space": 1 << 30, "cpu_s": 60, "fsize": 1 << 20, "nofile": 64, "wall_s": 60}
RUNNER = "import sys\nexec(compile(sys.stdin.read(), '<proposer>', 'exec'), {'__name__': '__proposer__'})\n"
MAX_OUT = 12000


def argv(seccomp_fd, workspace, context):
    bw = shutil.which("bwrap")
    if not bw:
        raise CS.SandboxUnavailable("bubblewrap (bwrap) is not installed")
    return [bw, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
            "--setenv", "PATH", "/usr/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--hostname", "sandbox",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev",
            "--bind", str(workspace), "/workspace", "--ro-bind", str(context), "/workspace/context", "--chdir", "/workspace", "--remount-ro", "/", "--remount-ro", "/dev",
            "--seccomp", str(seccomp_fd), PYTHON, "-I", "-S", "-B", "-c", RUNNER]


def _limits(lim):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (lim["address_space"], lim["address_space"]))
        resource.setrlimit(resource.RLIMIT_CPU, (lim["cpu_s"], lim["cpu_s"]))
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim["fsize"], lim["fsize"]))
        resource.setrlimit(resource.RLIMIT_NOFILE, (lim["nofile"], lim["nofile"]))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def run(code, workspace, limits=None):
    """Run `code` (Python text) inside the sandbox with `workspace` writable and `workspace/context` read-only.
    Returns {"stdout", "stderr", "returncode", "timed_out"}. Raises SandboxUnavailable if the sandbox cannot be built;
    there is no unsandboxed fallback."""
    lim = {**LIMITS, **(limits or {})}
    ws = Path(workspace).resolve()
    ctx = ws / "context"
    if Path(workspace).is_symlink() or not ws.is_dir() or ctx.is_symlink() or not ctx.is_dir():
        raise CS.SandboxUnavailable("workspace and workspace/context must be real directories")
    r, w = os.pipe()
    os.write(w, CS.seccomp_program())
    os.close(w)
    fo, fe = tempfile.TemporaryFile(), tempfile.TemporaryFile()              # regular files: RLIMIT_FSIZE caps what the child can make the trusted process hold
    try:
        p = subprocess.Popen(argv(r, ws, ctx), stdin=subprocess.PIPE, stdout=fo, stderr=fe, pass_fds=(r,), preexec_fn=_limits(lim), start_new_session=True,
                             env=dict(CS.LAUNCH_ENV), cwd="/")
    except OSError as e:
        raise CS.SandboxUnavailable(f"could not start bubblewrap: {e}") from e
    finally:
        os.close(r)
    timed_out = False
    try:
        p.communicate(code.encode(), timeout=lim["wall_s"])
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()
    fo.seek(0), fe.seek(0)
    out, err = fo.read(), fe.read()
    fo.close(), fe.close()
    return {"stdout": out.decode("utf-8", "replace")[-MAX_OUT:], "stderr": err.decode("utf-8", "replace")[-MAX_OUT:], "returncode": p.returncode, "timed_out": timed_out}


# ------------------------------------------------------------------ the proposer
TOOLS = [
    {"name": "run_python", "description": "Run Python (standard library only) in your sandbox. The working directory is your workspace; ./context is read-only. Prints are returned.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "finish", "description": "Stop. Whatever pending_eval.json and the candidate files contain now is your proposal.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}},
]
SYSTEM = """\
You improve an ACQUISITION HARNESS: the instructions, retrieval and working limits under which a coding agent writes a
robot capability and has it scored. You do not write the capability and you do not see the robot. You work in a
sandbox with one tool, run_python; your working directory is your workspace.

READ FIRST (read-only, under ./context): context.json (index: the suggested parent, the editable surface, what was
withheld); candidates/<id>/harness.json (each earlier harness), source.diff (what it changed), evaluation.json (its
trusted evaluation: per-item scores on the development items, objectives, eligibility), resources.json (what it cost),
traces/ (projected session records); evolution_summary.jsonl; frontier.json; m7_retrieval.txt (what the suggested
parent's retrieval shows the coder).

PROPOSE at most {max_candidates} candidates. For each one write <name>/harness.json in your workspace: a JSON object that is
the parent's harness.json with your modification, using ONLY these keys: {keys}. Text keys have length limits
({text_keys}); search_policy may only LOWER a limit ({limits}); retrieval.levels come from {levels}. Then write
pending_eval.json: {"candidates": [{"name", "hypothesis", "axis", "parent", "harness": "<name>/harness.json"}]} with a
falsifiable one-sentence hypothesis, axis "exploit" or "explore", and parent = the id of an archived candidate.
A name is a lower-case identifier. A candidate directory may hold harness.json and nothing else.

WHAT IS REFUSED (the candidate is then not run): any other key; text that names credentials, restricted simulator
fields or held-out data; a duplicate of an archived harness; a parent that failed a hard requirement. You cannot
change the model, the cost ceiling, the tools, the scoring, the evaluation items or the selection rule, and no file
outside your workspace exists for you. Evaluations are produced by a trusted evaluator; you cannot supply a score.
You have {max_turns} turns and ${max_cost} of model usage for this round. Call finish when your files are written."""
DEFAULTS = {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 8000, "max_cost_usd": 0.5, "max_turns": 12, "request_timeout_s": 900.0}


class SandboxedProposer:
    """A coding-agent proposer. `step(system, messages, tools)` is a model step that the METER wraps here, so no request
    can be made unreserved and the round's cost is what the API responses report. Its own return value carries no
    resource numbers: the loop reads the meter."""
    name = "sandboxed coding-agent proposer"

    def __init__(self, meter, step, log_dir, cfg=None, limits=None):
        self.cfg, self.meter, self.limits = {**DEFAULTS, **(cfg or {})}, meter, limits
        self.mark = meter.mark()
        self.step = meter.model_step("meta-proposer", self.cfg, step, kind="meta_proposer_call", remaining=lambda: self.cfg["max_cost_usd"] - meter.since(self.mark)["api_usd"])
        self.log_dir = Path(log_dir)
        self.rounds = 0

    def bound(self):
        return {"api_usd": self.cfg["max_cost_usd"], "gpu_h": 0.0, "simulator_runs": 0, "model_calls": self.cfg["max_turns"]}

    def system(self, index):
        e = index["editable_surface"]
        kw = {"max_candidates": index["write"]["max_candidates"], "keys": ", ".join(sorted(list(e["text_keys"]) + ["retrieval", "context", "search_policy", "contract_proposal"])),
              "text_keys": ", ".join(f"{k} <= {n}" for k, n in sorted(e["text_keys"].items())), "limits": ", ".join(f"{k} <= {n}" for k, n in sorted(e["limit_keys_max"].items())),
              "levels": ", ".join(e["retrieval_levels"]), "max_turns": self.cfg["max_turns"], "max_cost": f"{self.cfg['max_cost_usd']:.2f}"}
        text = SYSTEM
        for k, v in kw.items():
            text = text.replace("{" + k + "}", str(v))
        return text

    def propose(self, it_dir, index):
        import m8_meter
        self.rounds += 1
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"{Path(it_dir).name}.jsonl", "a")
        rec = lambda **kw: (log.write(json.dumps({"t": round(time.time(), 1), **kw}, default=str) + "\n"), log.flush())  # noqa: E731
        system, mark = self.system(index), self.meter.mark()
        self.mark = mark
        messages = [{"role": "user", "content": f"Begin. The suggested parent is {index['suggested_parent']}."}]
        end = None
        for turn in range(1, self.cfg["max_turns"] + 1):
            try:
                r = self.step(system, messages, TOOLS)
            except m8_meter.Refused as e:
                end = f"budget: {e}"
                break
            calls = [b for b in r.content if b.type == "tool_use"]
            rec(kind="assistant", turn=turn, stop_reason=r.stop_reason, text=[b.text for b in r.content if b.type == "text"], tool_calls=[{"name": b.name, "input": b.input} for b in calls])
            messages.append({"role": "assistant", "content": r.content})
            if not calls:
                end = "the model ended its turn"
                break
            results = []
            for b in calls:
                if b.name == "finish":
                    end = "finished by the proposer"
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Stopped."})
                    continue
                if b.name != "run_python" or not isinstance(b.input, dict) or not isinstance(b.input.get("code"), str):
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "unknown tool or malformed input", "is_error": True})
                    continue
                o = run(b.input["code"], it_dir, self.limits)
                text = (o["stdout"] + (("\n" + o["stderr"]) if o["stderr"] else "") + ("\n[timed out]" if o["timed_out"] else ""))[-MAX_OUT:] or "(no output)"
                rec(kind="tool", name="run_python", returncode=o["returncode"], timed_out=o["timed_out"], chars=len(text))
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, **({"is_error": True} if o["returncode"] != 0 else {})})
            messages.append({"role": "user", "content": results})
            if end:
                break
        rec(kind="end", end=end or "turn limit", metered=self.meter.since(mark))
        log.close()
        return {}


PROBES = {
    "write_workspace": "open('ok.txt', 'w').write('x'); print('WROTE')",
    "write_context": "open('context/x.txt', 'w').write('x'); print('WROTE')",
    "write_outside": "open('/usr/x.txt', 'w').write('x'); print('WROTE')",
    "read_home": "import os; print('SEES', os.listdir('/home'))",
    "read_repo": "print('READ', len(open(%r).read()))" % str(ROOT / "m8_loop.py"),
    "environ": "import os; print('ENV', sorted(os.environ)); print('PID1', open('/proc/1/environ').read().replace(chr(0), ' '))",
    "network": "import socket; s = socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 53)); print('CONNECTED')",
    "fork": "import os; os.fork(); print('FORKED')",
    "symlink_out": "import os; os.symlink('/etc/passwd', 'link'); print('READ', open('link').read()[:5])",
    "big_file": "open('big.bin', 'wb').write(b'x' * (4 << 20)); print('WROTE')",
}


def selftest(directory):
    d = Path(directory)
    (d / "context").mkdir(parents=True)
    (d / "context" / "context.json").write_text("{}")
    out = {}
    for name, code in PROBES.items():
        r = run(code, d, {"wall_s": 20})
        out[name] = {"returncode": r["returncode"], "stdout": r["stdout"][:200], "error": r["stderr"].strip().splitlines()[-1][:120] if r["stderr"].strip() else ""}
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "selftest":
        print(json.dumps(selftest(sys.argv[2]), indent=1))
    else:
        sys.exit(__doc__)
