"""SCALE001-M6-R1: storage guard, single-simulator guard and the trusted driver. CPU only: no simulator is started,
no GPU is used, nothing is downloaded. Every path that could start a real simulator is checked to refuse."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import m6_guard as G  # noqa: E402
import m6_r1 as R  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402


@pytest.fixture
def box(tmp_path, monkeypatch):
    """The M6 directory, registration and insertion registration moved into a temporary directory; quiet machine."""
    m6 = tmp_path / "scale001_m6"
    m6.mkdir()
    monkeypatch.setattr(G, "M6", m6)
    monkeypatch.setattr(G, "REG", m6 / "run/_current.json")
    monkeypatch.setattr(G, "STALE", m6 / "run/stale")
    monkeypatch.setattr(G, "INSERT_REG", tmp_path / "insert_current.json")
    monkeypatch.setattr(G, "_ports_busy", lambda: [])
    monkeypatch.setattr(SG, "_containers", lambda: [])
    return tmp_path


def _sleeper(tag, seconds=30):
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})  # {tag}"])


def test_storage_guard_adds_a_term_and_fails_closed(box, monkeypatch):
    import scale001_m4r1_driver as DRV
    monkeypatch.setattr(DRV, "footprint_gb", lambda: 41.9)                      # the existing measure, image term included
    monkeypatch.setattr(G, "_du_gb", lambda p: 1.2)
    monkeypatch.setattr(G.shutil, "disk_usage", lambda p: type("U", (), {"free": int(40e9)})())
    s = G.storage(0.5)
    assert s["problems"] == [] and s["existing_gb"] == 41.9 and s["m6_gb"] == 1.2 and s["project_gb"] == 43.1
    assert (G.PROJECT_CEILING_GB, G.M6_ALLOWANCE_GB, G.DISK_MARGIN_GB) == (52.0, 7.0, 20.0)
    assert any("M6 allowance" in p for p in G.storage(5.9)["problems"])          # 1.2 + 5.9 > 7.0 although the project stays below 52
    monkeypatch.setattr(DRV, "footprint_gb", lambda: 46.0)
    assert any("project ceiling" in p for p in G.storage(5.0)["problems"])       # 46.0 + 1.2 + 5.0 > 52
    monkeypatch.setattr(DRV, "footprint_gb", lambda: 41.9)
    monkeypatch.setattr(G.shutil, "disk_usage", lambda p: type("U", (), {"free": int(20.3e9)})())
    assert any("physical margin" in p for p in G.storage(0.5)["problems"])
    assert G.storage(-1)["problems"]

    def broken(p):
        raise RuntimeError("du failed")
    monkeypatch.setattr(G, "_du_gb", broken)
    assert "fail closed" in G.storage(0.0)["problems"][0]
    # the older rules are untouched: the frozen insertion host keeps 45 GB on its own measure, and the image term stays
    assert all(G.existing_rules().values()), G.existing_rules()
    assert G.M6.name == "scale001_m6" and G.EXT.name == "scale001" and G.EXT not in G.M6.parents   # outside the frozen measure


def test_existing_guard_is_unchanged_and_recognises_the_cloth_process(box):
    import m7_h0_manifest as H0M
    assert H0M.verify() == []                                                    # scale001_m4_simguard.py is byte-identical to the frozen baseline
    assert SG.CLIENT_MARKERS[0] in G.MARKER and (ROOT / f"{G.MARKER}.py").exists()
    assert G.existing_rules()["insertion_host_asks_the_simulator_guard"]         # the frozen insertion host asks the same guard at episode start
    assert SG.busy() is None and G.busy() is None
    child = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(30)  # {G.MARKER}.py"])
    try:
        time.sleep(0.2)
        assert child.pid in SG._clients() and "one simulator at a time" in SG.busy()     # existing simulators refuse while it lives
        assert child.pid in G.cloth_processes() and "one simulator at a time" in G.busy()
        with pytest.raises(RuntimeError):
            G.release()                                                          # a registration is never dropped under a live process
    finally:
        child.kill()
        child.wait()
    assert child.pid not in G.cloth_processes()
    shell = subprocess.Popen(["bash", "-c", f"sleep 30  # {G.MARKER}.py"])          # a shell that only mentions the file name is no simulator
    try:
        time.sleep(0.2)
        assert shell.pid not in G.cloth_processes() and shell.pid not in SG._clients() and G.busy() is None
    finally:
        shell.kill()
        shell.wait()


def test_cloth_refuses_while_another_simulator_is_active_or_state_is_unknown(box, monkeypatch):
    other = _sleeper("scale001_eval_recorder_m4.py")
    try:
        time.sleep(0.2)
        assert "another simulator is running" in G.busy()
    finally:
        other.kill()
        other.wait()
    monkeypatch.setattr(SG, "_containers", lambda: ["scale001-m4-sim"])
    assert "another simulator is running" in G.busy()
    monkeypatch.setattr(SG, "_containers", lambda: [])
    monkeypatch.setattr(G, "_ports_busy", lambda: [18080])
    assert "insertion simulator's ports" in G.busy()
    monkeypatch.setattr(G, "_ports_busy", lambda: [])
    G.INSERT_REG.write_text("{}")
    assert "insertion episode is registered" in G.busy()
    G.INSERT_REG.unlink()

    def broken():
        raise RuntimeError("ss failed")
    monkeypatch.setattr(G, "_ports_busy", broken)
    assert "fail closed" in G.busy()

    def no_docker(*a, **k):
        raise FileNotFoundError("docker")
    monkeypatch.undo()
    monkeypatch.setattr(SG.subprocess, "run", no_docker)
    assert "fail closed" in G.busy()


def test_registration_live_stale_and_invalid(box):
    assert G.registration() is None and G.clear_stale() == {"cleared": False, "why": "no registration"}
    G.claim("r1")
    assert G.registration()["state"] == "live" and "registered" in G.busy() and G.busy(own_registration=True) is None
    with pytest.raises(FileExistsError):
        G.claim("r2")                                                            # the claim is exclusive
    assert G.clear_stale()["cleared"] is False                                   # a live registration is never cleared
    proc = _sleeper("bound")
    G.bind(proc.pid)
    assert G.registration()["state"] == "live" and G.registration()["pid"] == proc.pid
    proc.kill()
    proc.wait()
    assert G.registration()["state"] == "stale" and "stale cloth registration" in G.busy()
    assert "stale" in G.busy(own_registration=True)                              # stale refuses for every caller
    done = G.clear_stale()
    assert done["cleared"] and Path(done["archived"]).exists() and G.registration() is None and G.busy() is None
    # a pid that exists but is another process (reuse) is stale, not live
    G.claim("r3")
    r = json.loads(G.REG.read_text())
    r.update(pid=os.getpid(), start_ticks=1)
    G.REG.write_text(json.dumps(r))
    assert G.registration()["state"] == "stale"
    G.REG.unlink()
    for bad in ("not json", json.dumps({"run": "x"}), json.dumps([1, 2]), json.dumps({"run": "x", "claimed_by": 1, "claimed_at": 0, "pid": "abc", "start_ticks": 3})):
        G.REG.write_text(bad)
        assert G.registration()["state"] == "invalid" and "fail closed" in G.busy() and "fail closed" in G.busy(own_registration=True)
        assert G.clear_stale()["cleared"] is False and G.REG.exists()            # an unreadable record is never removed automatically
        G.REG.unlink()


def _auth(box, gpu_h=1.0):
    a = box / "auth.json"
    a.write_text(json.dumps({"stage": R.STAGE, "run": "t_run", "gpu_h": gpu_h, "api_usd": 0, "model_calls": 0}))
    return a


def test_nothing_can_start_a_real_simulator_from_a_test(box, monkeypatch):
    monkeypatch.setattr(G, "storage", lambda extra=0.0: {"problems": []})
    assert "PYTEST_CURRENT_TEST" in os.environ
    with pytest.raises(R.Refused, match="a test may not start"):
        R.start("envcheck", {}, auth=_auth(box))                                 # even with a valid authorization
    with pytest.raises(R.Refused, match="no authorization record"):
        R.start("envcheck", {}, spawn=lambda *a: None, auth=box / "missing.json")
    for bad in ({"stage": "SCALE001-M6-R2"}, {"api_usd": 1}, {"model_calls": 3}, {"gpu_h": 2.0}, {"gpu_h": 0}, {"run": None}):
        a = box / "bad.json"
        a.write_text(json.dumps({"stage": R.STAGE, "run": "t_run", "gpu_h": 1.0, "api_usd": 0, "model_calls": 0, **bad}))
        with pytest.raises(R.Refused, match="not a valid"):
            R.start("envcheck", {}, spawn=lambda *a: None, auth=a)
    assert not AUTH_EXISTS(), "a live authorization exists: tests must not run"
    # the simulator entry point itself refuses without the driver's registration (real paths, nothing registered)
    monkeypatch.undo()
    p = subprocess.run([sys.executable, str(ROOT / f"{G.MARKER}.py"), "t_run", "envcheck", "/dev/null", "{}"], capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert p.returncode != 0 and "refused: no live cloth registration" in p.stderr
    assert G.cloth_processes() == []


def AUTH_EXISTS():
    return R.AUTH.exists()


def test_driver_accounting_cleanup_and_refusals_with_a_stand_in_process(box, monkeypatch):
    monkeypatch.setattr(G, "storage", lambda extra=0.0: {"problems": [], "extra_gb": extra})
    seen = {}

    def spawn(argv, env, log):
        seen.update(argv=argv, env=env, reg=G.registration())
        return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(1.2)  # {G.MARKER}.py"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    a = _auth(box, gpu_h=0.001)                                                  # 3.6 s of GPU time
    rec = R.start("envcheck", {"label": "x"}, limit_s=3, spawn=spawn, auth=a)
    assert seen["reg"]["state"] == "live" and seen["reg"]["pid"] is None         # claimed before the process existed
    assert set(seen["env"]) == {"PATH", "HOME", "LANG", "WARP_CACHE_PATH", "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES", "PYTHONPATH"}   # no display, no credential
    assert seen["argv"][1].endswith(f"{G.MARKER}.py") and seen["argv"][2:4] == ["t_run", "envcheck"]      # the marker is where the unchanged guard looks (argv[1:3])
    assert rec["returncode"] == 0 and not rec["timed_out"] and rec["cleanup"] == {**rec["cleanup"], "cloth_processes_left": [], "registration_released": True}
    assert G.registration() is None and G.busy() is None
    rows = R.ledger("t_run")
    assert [r["event"] for r in rows] == ["reserve", "settle"] and 1.0 < R.charged_s(rows) < 3.0
    with pytest.raises(R.Refused, match="GPU ceiling"):
        R.start("envcheck", {}, limit_s=3, spawn=spawn, auth=a)                  # charged + limit would pass the ceiling
    assert len(R.ledger("t_run")) == 2 and G.registration() is None             # a refusal reserves and registers nothing
    # a score start hides the GPU and is charged nothing
    R.start("score", {}, limit_s=3, spawn=spawn, auth=a)
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "" and R.ledger("t_run")[-1]["gpu_s"] == 0.0
    # a start that reserved and never settled is charged at its limit
    assert R.charged_s([{"event": "reserve", "id": "9", "gpu": True, "limit_s": 600}]) == 600
    # a process that overruns its limit is killed, charged, and leaves no registration
    b = _auth(box, gpu_h=1.0)

    def slow(argv, env, log):
        return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(60)  # {G.MARKER}.py"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rec = R.start("fold", {}, limit_s=1, spawn=slow, auth=b)
    assert rec["timed_out"] and rec["returncode"] != 0 and rec["cleanup"]["registration_released"] and G.cloth_processes() == []
    # refusals before anything is spawned
    monkeypatch.setattr(G, "storage", lambda extra=0.0: {"problems": ["project ceiling: x"]})
    with pytest.raises(R.Refused, match="storage guard"):
        R.start("fold", {}, spawn=slow, auth=b)
    monkeypatch.setattr(G, "storage", lambda extra=0.0: {"problems": []})
    monkeypatch.setattr(G, "_ports_busy", lambda: [5655])
    with pytest.raises(R.Refused, match="insertion simulator"):
        R.start("fold", {}, spawn=slow, auth=b)
    monkeypatch.setattr(G, "_ports_busy", lambda: [])
    G.claim("left_over")
    with pytest.raises(R.Refused, match="registered"):
        R.start("fold", {}, spawn=slow, auth=b)
    # closing archives the authorization: nothing can be started afterwards
    G.REG.unlink()
    s = R.close(auth=b)
    assert not b.exists() and (R.out_dir("t_run") / "m6r1_authorization.archived.json").exists() and s["busy_after"] is None
    with pytest.raises(R.Refused, match="no authorization record"):
        R.start("fold", {}, spawn=slow, auth=b)
