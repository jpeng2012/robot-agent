#!/usr/bin/env python3
"""PER004 PROTECTED evaluation runner: one cell (program, condition) of the frozen grid per invocation.

  <project python> per004_eval.py run <A|B> <condition> main=<main repository root>
  <project python> per004_eval.py smoke <A|B> <condition> main=<root> layout=<5000-5003>      pipeline check on a development layout; not a result

`run` refuses unless docs/per004/evaluation_protocol.json is FROZEN, every file it lists has the recorded hash (checked
before and after the cell) and the working tree it runs from has no modified tracked file. The programs are read from
<main>/traces/vabar002 (git-ignored) and checked against the recorded hashes; output goes to
<main>/traces/per004/eval/<program>/<condition>/.

An episode is run at most once, ever:
  started.jsonl   written before an episode; an episode found started without a row (the process died) is recorded as
                  an infrastructure fault and is NOT run again
  rows.jsonl      one record per episode; an existing row is never replaced
  steps.jsonl     harness-side trace (what was shown, sensor record, truth, errors, skill results)
  progress.jsonl  one line per finished episode;  gpu.jsonl  GPU memory of the server process after every episode
  COMPLETE.json   written when all 29 layouts of the cell have a row
Limits are VABAR-002's frozen ones (operation 60 s, episode 300 s, 150 decisions, 6000 steps); nothing here can raise them."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import per004_adapter as AD  # noqa: E402
import per004_run as RN  # noqa: E402

PROTOCOL = ROOT / "docs/per004/evaluation_protocol.json"
OFFICIAL, GENERATED, DEV = range(0, 5), range(6000, 6024), range(5000, 5004)
RANGES = "0-4,6000-6023"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stratum(seed):
    return "official" if seed in OFFICIAL else "generated" if seed in GENERATED else "development"


def verify_frozen():
    """The frozen protocol, after checking every listed file and that no tracked file of this tree is modified."""
    if not PROTOCOL.exists():
        sys.exit("no protocol: docs/per004/evaluation_protocol.json")
    p = json.loads(PROTOCOL.read_text())
    if p.get("status") != "FROZEN":
        sys.exit("the protocol is not FROZEN")
    bad = [f for f, h in p["frozen_files_sha256"].items() if not (ROOT / f).exists() or sha(ROOT / f) != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit("tracked files are modified in this tree:\n" + dirty)
    return p


def descendants(pid):
    out, kids = {pid}, {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                kids.setdefault(int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]), []).append(int(d.name))
            except (OSError, IndexError, ValueError):
                pass
    todo = [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in out:
                out.add(k)
                todo.append(k)
    return out


def gpu_of(pid):
    """MiB of GPU memory held by the server's process tree, and by every compute process, as nvidia-smi reports them."""
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": f"{type(e).__name__}"}
    tree, mine, other = descendants(pid), 0, 0
    for line in apps.strip().splitlines():
        try:
            p, m = (int(x) for x in line.split(","))
        except ValueError:
            continue
        mine, other = mine + (m if p in tree else 0), other + (0 if p in tree else m)
    return {"server_mib": mine, "other_processes_mib": other, "gpu_used_mib": int(tot.strip().splitlines()[0]) if tot.strip() else None}


def cell(mode, policy, condition, main, layout=None):
    import ag012_runtime as RT
    import vabar002_coder as VC
    import vabar002_runner as VR
    from robot_agent.deadlines import Deadline
    main = Path(main).resolve()
    if mode == "run":
        proto = verify_frozen()
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        seeds, ranges, d = list(OFFICIAL) + list(GENERATED), RANGES, main / "traces/per004/eval" / policy / condition
        want = proto["programs_sha256"][policy]
    else:
        if int(layout) not in DEV:
            sys.exit("a smoke episode uses a development layout (5000-5003)")
        head, seeds, ranges, d, want = None, [int(layout)], f"{DEV.start}-{DEV.stop - 1}", main / "traces/per004/eval_smoke" / policy / condition, RN.POLICY_SHA256[policy]
    code = (main / RN.POLICIES[policy]).read_text()
    if hashlib.sha256(code.encode()).hexdigest() != want or want != RN.POLICY_SHA256[policy]:
        sys.exit("the program is not the frozen file")
    d.mkdir(parents=True, exist_ok=True)
    if (d / "COMPLETE.json").exists():
        sys.exit(f"{d}: the cell is complete; nothing is run twice")
    rows_f, started_f = d / "rows.jsonl", d / "started.jsonl"
    done = {r["seed"] for r in map(json.loads, rows_f.read_text().splitlines())} if rows_f.exists() else set()
    begun = {r["seed"] for r in map(json.loads, started_f.read_text().splitlines())} if started_f.exists() else set()
    lim = VC.LIMITS
    RT.MAX_DECISIONS_FACTOR = lim["max_decisions"] // 3
    with open(rows_f, "a") as rows:
        for s in sorted(begun - done):                                    # the process died inside this episode: recorded, never repeated
            rows.write(json.dumps({"policy": policy, "condition": condition, "seed": s, "stratum": stratum(s), "success": False, "end": "infrastructure error: the run was interrupted inside this episode; not repeated",
                                   "category": "infrastructure or perception fault", "skills": None, "decisions": None, "wall_s": None, "observations": None, "first_unavailable": None, "unavailable_at_end": None,
                                   "perception_fault": None, "provider_s": None, "program_error": None}) + "\n")
            done.add(s)
    todo = [s for s in seeds if s not in done]
    m, known = AD.CONDITIONS[condition]
    t_cell = time.time()
    if todo:
        srv = RN.make_server(VR, str(d / "server.jsonl"), ranges, lim["op_timeout_s"], m, known)
        try:
            with open(d / "steps.jsonl", "a") as trace, open(rows_f, "a") as rows, open(started_f, "a") as started, open(d / "progress.jsonl", "a") as prog, open(d / "gpu.jsonl", "a") as gpu:
                view = AD.Adapter(srv, trace, condition)
                for seed in todo:
                    started.write(json.dumps({"seed": seed, "t": round(time.time(), 1)}) + "\n")
                    started.flush()
                    view.tag = {"policy": policy}
                    sess = VC.Loaded(code)
                    timed = RN.Timed(sess)
                    try:
                        r = RT.run_episode(view, timed, VR.check, "wrench", 1, seed, Deadline(lim["episode_s"] + 60), lim["episode_s"])
                    finally:
                        sess.close()
                    r.update(policy=policy, condition=condition, stratum=stratum(seed), category=AD.classify(r, view.missing, view.first_missing, view.fault), observations=view.k, first_unavailable=view.first_missing,
                             unavailable_at_end=view.missing, perception_fault=view.fault, provider_s=round(timed.provider_s, 3))
                    rows.write(json.dumps(r) + "\n")
                    rows.flush()
                    g = gpu_of(srv.proc.pid)
                    gpu.write(json.dumps({"seed": seed, **g}) + "\n")
                    gpu.flush()
                    prog.write(json.dumps({"seed": seed, "t": round(time.time(), 1), "success": r["success"], "category": r["category"], "wall_s": r["wall_s"]}) + "\n")
                    prog.flush()
                    print(policy, condition, seed, r["success"], r["category"], "| end:", r["end"], "| skills", r["skills"], "obs", view.k, f"{r['wall_s']}s", "gpu", g.get("server_mib"), file=sys.stderr, flush=True)
        finally:
            srv.close()
    if mode == "run":
        verify_frozen()                                                   # unchanged after the cell as well
        all_rows = [json.loads(x) for x in rows_f.read_text().splitlines()]
        if sorted(r["seed"] for r in all_rows) == sorted(seeds):
            (d / "COMPLETE.json").write_text(json.dumps({"policy": policy, "condition": condition, "episodes": len(all_rows), "success": sum(r["success"] for r in all_rows), "git_head": head,
                                                         "protocol_sha256": sha(PROTOCOL), "rows_sha256": sha(rows_f), "steps_sha256": sha(d / "steps.jsonl") if (d / "steps.jsonl").exists() else None,
                                                         "finished": round(time.time(), 1), "this_invocation_s": round(time.time() - t_cell, 1)}, indent=1) + "\n")
            print("CELL COMPLETE", policy, condition, sum(r["success"] for r in all_rows), "of", len(all_rows), file=sys.stderr, flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) == 3 and a[0] in ("run", "smoke") and a[1] in RN.POLICIES and a[2] in AD.CONDITIONS and "main" in kw and (a[0] == "run") == ("layout" not in kw):
        cell(a[0], a[1], a[2], **kw)
    else:
        sys.exit(__doc__)
