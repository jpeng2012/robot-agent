#!/usr/bin/env python3
"""PER004 development feasibility: the frozen acquired level-1 programs, UNCHANGED, under the observation conditions of
per004_adapter.py, on the four development layouts (per004_layouts.DEVELOPMENT). Zero API. Not an evaluation.

  uv run python per004_run.py dev <A|B> <G0|G0v|G1|G2|G1k|G2k> [first=5000 last=5003]

Only the development indices are served; there is no mode for the proposed protected pool. Limits, sandbox, shape
check and episode runner are VABAR-002's (as used by vabar003_eval.py). An episode is never run twice: completed
(program, condition, layout) rows are skipped. Output under traces/per004/dev/<program>/<condition>/:
  rows.jsonl    one record per episode (outcome, category, counts, times)
  steps.jsonl   harness-side trace: what was shown, the sensor record, truth and feature errors per observation"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import per004_adapter as AD  # noqa: E402

OUT = ROOT / "traces/per004/dev"
POLICIES = {"A": "traces/vabar002/acq_a/programs/v1.py", "B": "traces/vabar002/acq_b/programs/v2.py"}
POLICY_SHA256 = {"A": "9ce8fd3db4d285e8949e4493a51ccc62d5bf18aeb9f45b6edd3f856c12520de8", "B": "032c49df6701b3cbd7a166b7fea9a01f65ec9ecb2b0de1f9d186f1a603d9cf4e"}
DEV = (5000, 5003)


def make_server(VR, log, ranges, op_timeout_s, mode, known):
    class Server(VR.Server):
        """vabar002_runner.Server's protocol, started on per004_server.py with the perception mode in the environment."""

        def __init__(self):
            env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k != "VIRTUAL_ENV"}
            env.update(PER004_MODE=mode, PER004_KNOWN="1" if known else "0")
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            self.err = open(str(log) + ".stderr", "a")
            self.proc = subprocess.Popen([VR.UV, "run", "python", str(ROOT / "per004_server.py"), "serve", str(Path(log).resolve()), ranges, f"op_timeout_s={op_timeout_s}"], cwd=str(VR.VABAR), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=self.err, text=True, env=env)
            line = self.proc.stdout.readline()
            if not line.strip():
                raise RuntimeError(f"the server did not start: see {log}.stderr")
            self.ready, self.calls, self.skill_executions = json.loads(line), 0, 0
    return Server()


class Timed:
    """The program session with the time spent inside the provider measured (reset and every decision)."""

    def __init__(self, sess):
        self.sess, self.provider_s = sess, 0.0

    def reset(self, obs):
        t = time.monotonic()
        try:
            return self.sess.reset(obs)
        finally:
            self.provider_s += time.monotonic() - t

    def act(self, obs, last):
        t = time.monotonic()
        try:
            return self.sess.act(obs, last)
        finally:
            self.provider_s += time.monotonic() - t


def run(policy, condition, first=DEV[0], last=DEV[1]):
    import hashlib
    import ag012_runtime as RT
    import vabar002_coder as VC
    import vabar002_runner as VR
    from robot_agent.deadlines import Deadline
    first, last = int(first), int(last)
    if not (DEV[0] <= first <= last <= DEV[1]):
        sys.exit("only the development layouts 5000-5003 are served")
    code = (ROOT / POLICIES[policy]).read_text()
    if hashlib.sha256(code.encode()).hexdigest() != POLICY_SHA256[policy]:
        sys.exit("the program is not the frozen file")
    lim = VC.LIMITS
    RT.MAX_DECISIONS_FACTOR = lim["max_decisions"] // 3                    # as in VABAR-002: 150 decisions
    mode, known = AD.CONDITIONS[condition]
    d = OUT / policy / condition
    d.mkdir(parents=True, exist_ok=True)
    rows_f = d / "rows.jsonl"
    done = {r["seed"] for r in map(json.loads, rows_f.read_text().splitlines())} if rows_f.exists() else set()
    todo = [s for s in range(first, last + 1) if s not in done]
    if not todo:
        print("nothing to run: every requested layout already has a row", file=sys.stderr)
        return
    srv = make_server(VR, str(d / "server.jsonl"), f"{DEV[0]}-{DEV[1]}", lim["op_timeout_s"], mode, known)
    try:
        with open(d / "steps.jsonl", "a") as trace, open(rows_f, "a") as rows:
            view = AD.Adapter(srv, trace, condition)
            for seed in todo:
                view.tag = {"policy": policy}
                sess = VC.Loaded(code)
                timed = Timed(sess)
                try:
                    r = RT.run_episode(view, timed, VR.check, "wrench", 1, seed, Deadline(lim["episode_s"] + 60), lim["episode_s"])
                finally:
                    sess.close()
                r.update(policy=policy, condition=condition, category=AD.classify(r, view.missing, view.first_missing, view.fault), observations=view.k, first_unavailable=view.first_missing,
                         unavailable_at_end=view.missing, perception_fault=view.fault, provider_s=round(timed.provider_s, 3))
                rows.write(json.dumps(r) + "\n")
                rows.flush()
                print(policy, condition, seed, r["success"], r["category"], "| end:", r["end"], "| skills", r["skills"], "obs", view.k, f"{r['wall_s']}s", (r.get("program_error") or "")[-80:], file=sys.stderr, flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) == 3 and a[0] == "dev" and a[1] in POLICIES and a[2] in AD.CONDITIONS:
        run(a[1], a[2], **kw)
    else:
        sys.exit(__doc__)
