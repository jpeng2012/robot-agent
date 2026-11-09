"""F023: bubblewrap sandbox for robot programs. Isolation probes run with the in-process defences OFF, so they test
the boundary (bwrap + seccomp + rlimits), not the AST gate or restricted builtins."""

import shutil
import struct
import time

import pytest

from robot_agent import code_sandbox as cs
from robot_agent.code_sandbox import Sandbox, SandboxError, SandboxUnavailable, check_program
from robot_agent.motion_program import validate_rpc

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


def echo(op, args):
    return {"op": op, "args": args}


def outcome(sb, expr):
    out = sb.run_cell(f"try:\n    r = repr({expr})[:60]\n    print('ALLOWED', r)\n"
                      f"except BaseException as e:\n    print('BLOCKED', type(e).__name__)\n")
    return " ".join(out["stdout"].split()[:2])


@pytest.fixture
def raw():
    with Sandbox(echo, defence=False) as s:
        s.run_cell("import os, socket, subprocess, threading")
        yield s


@bwrap
@pytest.mark.parametrize("expr, how", [
    # seccomp: EPERM (PermissionError) proves the filter is loaded, not just that a binary is missing
    ("os.fork()", "PermissionError"), ("subprocess.run(['/usr/bin/true'])", "PermissionError"),
    ("socket.socket()", "PermissionError"), ("os.unshare(0x10000000)", "PermissionError"),
    ("threading.Thread(target=print).start()", "RuntimeError"),  # clone denied -> "can't start new thread"
    ("os.pidfd_open(1)", "PermissionError"),
    # read-only mounts / missing paths / rlimits
    ("open('/x', 'w')", "OSError"), ("open('/sandbox/x', 'w')", "OSError"), ("open('/dev/shm/x', 'w')", "OSError"),
    ("open('/usr/x', 'w')", "OSError"), ("os.listdir('/home')", "FileNotFoundError"),
    ("open('/etc/passwd').read()", "FileNotFoundError"), ("os.listdir('/tmp')", "FileNotFoundError"),
    ("bytearray(1 << 30)", "MemoryError"),
])
def test_boundary_blocks_without_in_process_defences(raw, expr, how):
    assert outcome(raw, expr) == f"BLOCKED {how}"


@bwrap
def test_visible_filesystem_and_processes_are_minimal(raw):
    r = raw.run_cell("print(sorted(os.listdir('/')), sorted(p for p in os.listdir('/proc') if p.isdigit()))")
    assert r["stdout"].strip() == "['bin', 'dev', 'lib', 'lib64', 'proc', 'sandbox', 'usr'] ['1', '2']"
    r = raw.run_cell("print(sorted(os.environ))")
    assert "HOME" not in r["stdout"] and "OLLAMA" not in r["stdout"]


@bwrap
def test_forged_protocol_messages_fail_closed():
    with Sandbox(echo, defence=False) as s:
        with pytest.raises(SandboxError, match="malformed|unexpected"):
            s.run_cell("import os\nfor fd in range(3, 12):\n    try:\n        os.write(fd, b'{bad json\\n')\n"
                       "    except OSError:\n        pass\nimport time\ntime.sleep(5)")
        assert s.proc.poll() is not None


@bwrap
def test_persistent_state_within_an_episode_and_fresh_between_episodes():
    with Sandbox(echo) as s:
        s.run_cell("x = [1, 2]\ndef f(v):\n    return v * 2")
        assert s.run_cell("x.append(f(3))\nprint(x)")["stdout"] == "[1, 2, 6]\n"
    with Sandbox(echo) as s:
        assert "NameError" in s.run_cell("print(x)")["error"]


@bwrap
def test_cell_timeout_kills_the_sandbox():
    with Sandbox(echo, limits={"cell_timeout_s": 1.5}) as s:
        t0 = time.monotonic()
        with pytest.raises(SandboxError, match="wall time"):
            s.run_cell("while True:\n    pass")
        assert time.monotonic() - t0 < 5 and s.proc.poll() is not None
        with pytest.raises(SandboxError):
            s.run_cell("print(1)")


@bwrap
def test_rpc_path_errors_and_budget():
    calls = []

    def handler(op, args):
        calls.append(op)
        return validate_rpc(op, args)

    with Sandbox(handler, limits={"max_rpcs": 3}) as s:
        r = s.run_cell("print(move_ee([0.0, 0.1, 0.1], seq=0))")
        assert "'position': [0.0, 0.1, 0.1]" in r["stdout"]
        r = s.run_cell("move_ee('here')")
        assert "RobotAPIError" in r["error"] and "3 finite numbers" in r["error"]
        with pytest.raises(SandboxError, match="budget exhausted"):  # exceeding the RPC budget kills the sandbox
            s.run_cell("get_robot_state()\nget_robot_state()")
        assert s.proc.poll() is not None
    assert calls == ["move_ee", "move_ee", "get_robot_state"]


@bwrap
def test_restricted_builtins_and_output_capture():
    with Sandbox(echo) as s:
        assert "not allowed" in s.run_cell("import os")["error"]
        assert "NameError" in s.run_cell("open('/x')")["error"]
        r = s.run_cell("print('a' * 30000)")
        assert len(r["stdout"]) < 20100 and "truncated" in r["stdout"]
        assert s.run_cell("import math\nprint(math.hypot(3, 4))")["stdout"] == "5.0\n"


@bwrap
def test_child_that_stops_reading_cannot_hang_the_host():
    """A raw child floods RPC requests without reading replies; the host's writes are deadline-bounded."""
    with Sandbox(echo, defence=False, limits={"cell_timeout_s": 3.0, "max_rpcs": 100000}) as s:
        code = ("import os, json\nfor fd in range(3, 12):\n    try:\n        os.fstat(fd)\n    except OSError:\n"
                "        continue\n    msg = (json.dumps({'type': 'rpc', 'op': 'x', 'args': {'pad': 'y' * 3000}}) + '\\n').encode()\n"
                "    try:\n        for i in range(100000):\n            os.write(fd, msg)\n    except OSError:\n        pass\n"
                "import time\ntime.sleep(60)")
        t0 = time.monotonic()
        with pytest.raises(SandboxError):
            s.run_cell(code)
        assert time.monotonic() - t0 < 10 and s.proc.poll() is not None


@bwrap
def test_oversized_and_overflowing_arguments_are_rejected_not_fatal():
    def handler(op, args):
        return validate_rpc(op, args)

    with Sandbox(handler) as s:
        r = s.run_cell("try:\n    move_ee([10 ** 400, 0, 0], seq=0)\nexcept RobotAPIError as e:\n    print('rejected', e)")
        assert r["stdout"].startswith("rejected") and r["error"] is None
        with pytest.raises(SandboxError, match="too long"):  # a 1 MB argument breaks MAX_LINE: fail closed
            s.run_cell("move_ee('x' * 1000000)")


@pytest.mark.parametrize("code, bad", [
    ("def g():\n    yield 1\nit = g()\nf = it.gi_frame.f_back", "attribute gi_frame"),
    ("'{0.gi_frame}'.format(x)", "attribute format"), ("s = '__class__'", "string containing"),
    ("import os", "import os"), ("from math import pi", "from math"), ("x.__class__", "attribute __class__"),
    ("__builtins__", "name __builtins__"), ("open('/etc/passwd')", "name open"), ("getattr(x, 'y')", "name getattr"),
    ("eval('1')", "name eval"), ("class A: pass", "ClassDef"), ("def f(:", "SyntaxError"), ("x._private", "_private"),
])
def test_ast_gate_rejects(code, bad):
    assert any(bad in v for v in check_program(code))


def test_ast_gate_accepts_plain_programs():
    assert check_program("import math\ns = observe_scene()\np = s['objects']['cube_red']['position']\n"
                         "for z in (0.1, 0.01):\n    r = move_ee([p[0], p[1], z], seq=s['seq'])\n") == []


def test_unavailable_without_bwrap(monkeypatch):
    monkeypatch.setattr(cs.shutil, "which", lambda name: None)
    with pytest.raises(SandboxUnavailable, match="not installed"):
        Sandbox(echo)


def test_unavailable_on_other_architectures(monkeypatch):
    monkeypatch.setattr(cs.platform, "machine", lambda: "aarch64")
    with pytest.raises(SandboxUnavailable, match="x86_64"):
        Sandbox(echo)


@bwrap
def test_unavailable_when_the_child_cannot_start(monkeypatch):
    monkeypatch.setattr(cs, "PYTHON", "/usr/bin/does-not-exist")
    with pytest.raises(SandboxUnavailable):
        Sandbox(echo)


def test_seccomp_program_shape():
    prog = cs.seccomp_program()
    ins = [struct.unpack("<HBBI", prog[i:i + 8]) for i in range(0, len(prog), 8)]
    assert ins[0] == (0x20, 0, 0, 4) and ins[1] == (0x15, 1, 0, cs.AUDIT_ARCH_X86_64) and ins[2][3] == 0x80000000
    denied = {k for c, _, _, k in ins if c == 0x15} - {cs.AUDIT_ARCH_X86_64}
    assert denied == set(cs.DENIED_SYSCALLS.values()) and {56, 57, 58, 435, 41}.issubset(denied)
    rets = [k for c, _, _, k in ins if c == 0x06]
    assert rets[-3:] == [0x7FFF0000, 0x00050001, 0x80000000]
    for i, (c, jt, jf, k) in enumerate(ins):  # every denial jumps to the EPERM return
        if c == 0x15 and k in denied:
            assert ins[i + 1 + jt][3] == 0x00050001 and jf == 0


@pytest.mark.parametrize("op, args, msg", [
    ("teleport", {}, "unknown"), ("move_ee", {"position": [0, 0]}, "3 finite"),
    ("move_ee", {"position": [0, 0, 0], "speed": 1}, "unexpected"), ("move_ee", {"position": [0, 0, 0], "seq": "1"}, "int"),
    ("set_gripper", {"command": "half"}, "open"), ("done", {"note": 3}, "string"), ("observe_scene", [], "unexpected"),
])
def test_host_rpc_validation(op, args, msg):
    with pytest.raises(ValueError, match=msg):
        validate_rpc(op, args)


class _FakeEnv:
    """observe() from the mock backend with the red cube already in the target; observe_scene() as given."""

    def __init__(self, scene):
        from robot_agent.env import MockTabletopEnv
        from robot_agent.goals import InRegion, TaskSpec
        from robot_agent.world import REGION_HALF
        self.task = TaskSpec(name="t", instruction="x", layout={"cube_red": ("cube", 0.0, 0.0), "target": ("target_region", 0.0, 0.0)},
                             goal=[InRegion(obj="cube_red", region="target", half_x=REGION_HALF, half_y=REGION_HALF)])
        self.mock, self.scene = MockTabletopEnv(), scene
        self.mock.reset(self.task)

    def observe(self):
        return self.mock.observe()

    def motion(self, name):
        return self.scene


def _scene(speed=0.0, tilt=0.0, holding=None):
    return {"objects": {"cube_red": {"position": [0.0, 0.0, 0.0], "speed": speed, "tilt": tilt}},
            "robot": {"holding": holding, "ee_position": [0, 0, 0.1]}}


@pytest.mark.parametrize("scene, aborts, errors, physical, success", [
    (_scene(), (), (), True, True),
    (_scene(), ("SAFETY_ABORT_CONTACT",), (), True, False),       # goal met, but not safely
    (_scene(), (), ("cell exceeded 120 s wall time",), True, False),
    (_scene(speed=0.1), (), (), False, False),                    # still moving
    (_scene(tilt=0.5), (), (), False, False),                     # tipped over
    (_scene(holding="cube_red"), (), (), False, False),           # never released
])
def test_verify_requires_safe_settled_success(scene, aborts, errors, physical, success):
    from robot_agent.motion_program import verify
    env = _FakeEnv(scene)
    v = verify(env.task, env, scene, moving="cube_red", safety_aborts=aborts, sandbox_errors=errors)
    assert (v["physical_success"], v["success"]) == (physical, success)
