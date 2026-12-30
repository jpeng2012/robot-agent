"""SCALE001-M10 amendment 3: CPU checks of the D0 host's repaired failure paths, run under the policy interpreter (the
host imports numpy). No simulator, no episode, no network: the functions are called directly, and the oracle client
subprocess is replaced by a recorder of its arguments. Prints one JSON object per case for tests/test_scale001_m10_d0.py.

  <policy-venv>/bin/python tests/m10_host_check.py <case>"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_d0_host as H  # noqa: E402

STDOUT = H.HOST.TH.OUT                                                    # the tool host moves fd 1 to stderr on import and replies on this handle

LIM = dict(H.INTEGRITY)
OFFICIAL = {"metrics": {"peak_tool_force_n": 20.0}}


def rows_at(pairs, before=None):
    """pairs: (eef-derived tcp, simulator tcp after); before: simulator tcp before (default: = after, i.e. at rest)."""
    out = []
    for i, (t, s) in enumerate(pairs):
        b = s if before is None else before[i]
        out.append({"i": i, "tcp": t, "sim_tcp_world": s, "sim_tcp_before": b, "delivered_to_controller": True, "oracle_s": 0.1})
    return out


def integrity_cases():
    base = [[0.5, 0.0, 0.2], [0.5, 0.0, 0.19], [0.5, 0.0, 0.18]]
    rest = rows_at([(t, t) for t in base])
    moving_skew = rows_at([(t, t) for t in base] + [([0.5, 0.0, 0.17], [0.5, 0.0, 0.165])], before=base + [[0.5, 0.0, 0.17]])
    rest_disagree = rows_at([(base[0], base[0]), (base[1], [0.5, 0.0, 0.187])])
    one_rest = rows_at([(base[0], base[0]), (base[1], [0.5, 0.0, 0.187])], before=[base[0], [0.5, 0.0, 0.195]])
    f = lambda rows, official=OFFICIAL, ep=100.0, sync=True: H.integrity(rows, "T1", official, {"status": "completed"}, ep, LIM, require_sync=sync)  # noqa: E731
    nan_os = [dict(r) for r in rest]
    nan_os[1]["oracle_s"] = float("nan")
    no_os = [dict(r) for r in rest]
    no_os[2].pop("oracle_s")
    return {
        "clean": f(rest),
        "moving_skew_5mm_ignored": f(moving_skew),
        "rest_disagree_3mm": f(rest_disagree),
        "one_rest_row_official": f(one_rest),
        "one_rest_row_fake": f(one_rest, sync=False),
        "peak_missing": f(rest, {"metrics": {}}),
        "peak_nan": f(rest, {"metrics": {"peak_tool_force_n": float("nan")}}),
        "peak_inf": f(rest, {"metrics": {"peak_tool_force_n": float("inf")}}),
        "peak_string": f(rest, {"metrics": {"peak_tool_force_n": "n/a"}}),
        "peak_30": f(rest, {"metrics": {"peak_tool_force_n": 30.0}}),
        "oracle_s_nan": f(nan_os),
        "oracle_s_missing": f(no_os),
        "episode_s_nan": f(rest, ep=float("nan")),
        "episode_s_none": f(rest, ep=None),
        "classes": H.classify(["peak tool force 31.0 N >= 30.0 N", "motion server stopped a chunk: x", "oracle client fault: y", "storage: z"]),
    }


def storage_cases():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        root, runs = t / "stage", t / "bench" / "runs"
        root.mkdir()
        (root / "a.bin").write_bytes(b"x" * 1000)
        prior = runs / "r1"
        (runs / "_aborted" / "r1").mkdir(parents=True)                 # the frozen host's abort moved the folder
        (runs / "_aborted" / "r1" / "big.bin").write_bytes(b"x" * 5000)
        s = {"root": str(root), "prior_run_dirs": [str(prior)], "prior_episodes": 1, "cap_bytes": 9_000, "episode_worst_bytes": 3000, "record_reserve_bytes": 100, "after_bytes": 500}
        out = {"stage_bytes": H.stage_bytes(s), "refusal_counts_aborted": H.storage_refusal(s, 1),     # 6000 + 3000 + 200 + 500 > 9000; without the aborted folder 4700 would fit
               "admits_with_room": H.storage_refusal({**s, "cap_bytes": 10_000_000}, 1)}
        pr = {"footprint_bytes_at_start": 44_000_000_000, "stage_bytes_at_start": 0, "ceiling_bytes": 45_000_000_000, "peak_bytes": 500_000_000,
              "free_margin_bytes": 0, "disk_path": str(t)}
        out["project_admits"] = H.project_refusal(pr, s)
        out["project_ceiling"] = H.project_refusal({**pr, "footprint_bytes_at_start": 44_600_000_000}, s)
        out["project_disk_margin"] = H.project_refusal({**pr, "free_margin_bytes": 10**18}, s)
        out["project_absent"] = H.project_refusal(None, s)
        return out


class FakeEp:
    backend, run, env = "official", None, {}

    def __init__(self, run):
        self.run, self.started = run, 0

    def start(self, seed, work):
        self.started += 1
        return {}


def proxy_cases():
    out = {}
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "run").mkdir()
        (t / "run" / ".sim_rpc_token").write_text("not-a-secret-test-value\n")
        s = {"root": str(t / "stage"), "cap_bytes": 10**9, "episode_worst_bytes": 1000, "record_reserve_bytes": 10, "after_bytes": 10}
        (t / "stage").mkdir()
        cfg = {"tier": "T1", "storage": s, "halt_file": str(t / "stage" / "HALT.json"), "oracle_dir": str(t / "oracle")}
        ep = FakeEp(str(t / "run"))
        p = H.OracleProxy(ep, cfg)
        # deadline: past -> Infra before any client process; near -> the subprocess timeout is the time left
        p._deadline = time.time() - 1
        try:
            p._client("tcp")
            out["deadline_past"] = "no raise"
        except H.HOST.Infra as e:
            out["deadline_past"] = str(e)
        seen = {}

        def fake_run(*a, **k):
            seen.update(timeout=k.get("timeout"), argv=a[0][-1])
            raise H.subprocess.TimeoutExpired(a[0], k.get("timeout"))
        real = H.subprocess.run
        H.subprocess.run = fake_run
        try:
            p._deadline = time.time() + 7.0
            try:
                p._client("full")
            except H.subprocess.TimeoutExpired:
                pass
            out["deadline_near_timeout_s"] = seen.get("timeout")
            out["client_mode_argv"] = seen.get("argv")
            p._deadline = time.time() + 7.0
            out["before_infra_propagates"] = None
            p._deadline = time.time() - 1
            try:
                p._before()
            except H.HOST.Infra as e:
                out["before_infra_propagates"] = str(e)
        finally:
            H.subprocess.run = real
        # stage halt: a halt file written by an earlier host process stops this one before its first simulator start
        (t / "stage" / "HALT.json").write_text(json.dumps({"failures": ["peak tool force 31.0 N >= 30.0 N"]}) + "\n")
        try:
            p.start(60010, str(t / "w" / "lbl" / "acq01"))
            out["halt_file_start"] = "started"
        except H.HOST.Infra as e:
            out["halt_file_start"] = str(e)
        out["episode_starts_after_halt_file"] = ep.started
        (t / "stage" / "HALT.json").unlink()
        H.HALT.append("oracle client fault: x")
        try:
            p.start(60010, str(t / "w" / "lbl" / "acq01"))
            out["halt_memory_start"] = "started"
        except H.HOST.Infra as e:
            out["halt_memory_start"] = str(e)
        H.HALT.clear()
        out["episode_starts_after_halt_memory"] = ep.started
        # the save of a failing episode writes the halt file for every later host of the stage
        p._label, p._item, p._rows, p._t0 = "lbl", "acq01", [], time.time()
        p._ep.last = {"status": "completed"}
        p._save("stop", {"metrics": {"peak_tool_force_n": float("nan")}})
        hf = t / "stage" / "HALT.json"
        out["save_writes_halt_file"] = hf.exists() and "non-finite" in hf.read_text()
        log = json.loads((t / "oracle" / "lbl" / "acq01.json").read_text())
        out["save_log_classes"] = log["integrity"]["classes"]
        H.HALT.clear()
    return out


if __name__ == "__main__":
    case = sys.argv[1]
    res = {"integrity": integrity_cases, "storage": storage_cases, "proxy": proxy_cases}[case]()
    print(json.dumps(res, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else str(x)), file=STDOUT)
