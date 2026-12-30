"""Bubblewrap sandbox for per-episode robot programs (F023).

Security boundary, in order of strength:
1. bubblewrap: new user/pid/net/ipc/uts/cgroup namespaces (no network), no nested user namespaces, all
   capabilities dropped, new session, read-only /usr only (no /home, /etc, /tmp, repo or simulator), root remounted
   and /dev (bwrap's minimal device set) read-only;
2. a seccomp filter (installed by bwrap before exec) that makes process creation (clone/fork/vfork/clone3),
   sockets, ptrace, io_uring, bpf, mount/namespace syscalls and similar fail with EPERM; non-x86_64 syscalls kill;
3. rlimits (address space, CPU, file size 0, open files) and a host-side wall-clock timeout per cell that kills the
   whole sandbox (state is lost; the episode fails closed);
4. the host treats the child as untrusted: every RPC is validated here and again in the robosuite worker.
The AST gate (`check_program`) and the child's restricted builtins are defence in depth, not the boundary.
Environment: bwrap's `--clearenv` clears only the child's environment, while bwrap's own process is pid 1 of the
sandbox's pid namespace and its /proc/1/environ is readable from inside. bwrap is therefore exec'd with the
allowlisted LAUNCH_ENV, so no variable of the launching process (API keys, tokens) is present in any process visible
to the sandbox (SCALE001-M3-R0).
If bubblewrap or seccomp cannot be set up, `SandboxUnavailable` is raised; there is no unsandboxed fallback.
"""

import ast
import json
import os
import platform
import resource
import select
import selectors
import shutil
import signal
import struct
import subprocess
import threading
import time
from pathlib import Path

CHILD = Path(__file__).with_name("sandbox_child.py")
PYTHON = "/usr/bin/python3"
MAX_LINE = 64 << 10  # a legitimate RPC is a few hundred bytes
LAUNCH_ENV = {"PATH": "/usr/bin"}  # the complete environment of the bwrap process (allowlist, nothing inherited)

# x86_64 syscall numbers denied with EPERM (execve stays allowed: bwrap needs it to start the child, and without
# fork/clone an exec can only replace the sandboxed process itself).
DENIED_SYSCALLS = {
    "socket": 41, "connect": 42, "accept": 43, "bind": 49, "listen": 50, "socketpair": 53, "clone": 56, "fork": 57,
    "vfork": 58, "ptrace": 101, "personality": 135, "pivot_root": 155, "chroot": 161, "mount": 165, "umount2": 166,
    "kexec_load": 246, "add_key": 248, "request_key": 249, "keyctl": 250, "unshare": 272, "accept4": 288,
    "perf_event_open": 298, "open_by_handle_at": 304, "setns": 308, "process_vm_readv": 310,
    "process_vm_writev": 311, "finit_module": 313, "init_module": 175, "bpf": 321, "execveat": 322,
    "userfaultfd": 323, "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427, "clone3": 435,
    # added after review: most need capabilities (all dropped) but are denied regardless
    "modify_ldt": 154, "adjtimex": 159, "acct": 163, "settimeofday": 164, "swapon": 167, "swapoff": 168,
    "reboot": 169, "sethostname": 170, "setdomainname": 171, "iopl": 172, "ioperm": 173, "delete_module": 176,
    "quotactl": 179, "io_setup": 206, "io_submit": 209, "lookup_dcookie": 212, "clock_settime": 227,
    "name_to_handle_at": 303, "kcmp": 312, "kexec_file_load": 320, "pidfd_send_signal": 424, "open_tree": 428,
    "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433, "pidfd_open": 434,
    "pidfd_getfd": 438, "process_madvise": 440, "mount_setattr": 442,
}
AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000

DEFAULT_LIMITS = {"address_space": 512 << 20, "cpu_s": 300, "nofile": 64, "cell_timeout_s": 120.0,
                  "max_rpcs": 400, "max_cells": 20}

ALLOWED_IMPORTS = {"math"}
# Attribute access is allowlisted (container/str methods and public math names); everything else, including frame,
# code and generator attributes (gi_frame, f_back, ...) and str.format, is rejected.
ALLOWED_ATTRIBUTES = {"append", "extend", "pop", "insert", "remove", "index", "count", "sort", "reverse", "copy",
                      "clear", "items", "keys", "values", "get", "update", "setdefault", "join", "split", "strip",
                      "lower", "upper", "startswith", "endswith", "replace"} | \
    {n for n in dir(__import__("math")) if not n.startswith("_")}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "help", "memoryview", "exit", "quit", "type", "object", "super",
                "classmethod", "staticmethod", "property", "dir", "id", "hasattr", "bytearray", "bytes"}


class SandboxUnavailable(RuntimeError):
    """bubblewrap/seccomp could not be set up; programs must not run."""


class SandboxError(RuntimeError):
    """The sandbox died, timed out, or broke the protocol; the episode is over."""


# ------------------------------------------------------------------ static gate (defence in depth)

def check_program(code: str) -> list[str]:
    """Reject syntax errors, imports other than `math`, attributes outside ALLOWED_ATTRIBUTES, dunder names and
    strings, and introspection builtins. Defence in depth only: the boundary is bwrap + seccomp + host validation."""
    try:
        tree = ast.parse(code, "<program>")
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [f"line {n.lineno}: import {a.name}" for a in n.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(n, ast.ImportFrom):
            bad.append(f"line {n.lineno}: from {n.module} import ...")
        elif isinstance(n, ast.Attribute) and n.attr not in ALLOWED_ATTRIBUTES:
            bad.append(f"line {n.lineno}: attribute {n.attr}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and "__" in n.value:
            bad.append(f"line {n.lineno}: string containing '__'")
        elif isinstance(n, ast.Name) and (n.id.startswith("__") or n.id in BANNED_NAMES):
            bad.append(f"line {n.lineno}: name {n.id}")
        elif isinstance(n, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.ClassDef)):
            bad.append(f"line {n.lineno}: {type(n).__name__} not allowed")
    return bad


# ------------------------------------------------------------------ seccomp

def seccomp_program() -> bytes:
    """Classic BPF: kill on a foreign arch or the x32 ABI, EPERM for DENIED_SYSCALLS, allow the rest."""
    ld_abs, jeq, jge, ret = 0x20, 0x15, 0x35, 0x06
    allow, kill, eperm = 0x7FFF0000, 0x80000000, 0x00050000 | 1
    nrs = sorted(DENIED_SYSCALLS.values())
    prog = [(ld_abs, 0, 0, 4), (jeq, 1, 0, AUDIT_ARCH_X86_64), (ret, 0, 0, kill), (ld_abs, 0, 0, 0),
            (jge, 0, 0, X32_SYSCALL_BIT)]  # jt patched below
    body_start = len(prog)
    prog += [(jeq, 0, 0, nr) for nr in nrs]
    allow_i = len(prog)
    prog += [(ret, 0, 0, allow), (ret, 0, 0, eperm), (ret, 0, 0, kill)]
    eperm_i, kill_i = allow_i + 1, allow_i + 2
    prog[body_start - 1] = (jge, kill_i - body_start, 0, X32_SYSCALL_BIT)
    for i in range(body_start, allow_i):
        c, _, _, k = prog[i]
        prog[i] = (c, eperm_i - (i + 1), 0, k)
    assert all(0 <= jt < 256 for _, jt, _, _ in prog)
    return b"".join(struct.pack("<HBBI", *ins) for ins in prog)


# ------------------------------------------------------------------ process

def _bwrap_argv(seccomp_fd: int, defence: bool, child: Path = CHILD) -> list[str]:
    bw = shutil.which("bwrap")
    if not bw:
        raise SandboxUnavailable("bubblewrap (bwrap) is not installed")
    argv = [bw, "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "SANDBOX_DEFENCE", "1" if defence else "0", "--hostname", "sandbox",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev",
            "--ro-bind", str(child), "/sandbox/child.py", "--chdir", "/sandbox", "--remount-ro", "/", "--remount-ro", "/dev", "--seccomp", str(seccomp_fd),
            PYTHON, "-I", "-S", "-B", "/sandbox/child.py"]
    return argv


def _limits(lim):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (lim["address_space"], lim["address_space"]))
        resource.setrlimit(resource.RLIMIT_CPU, (lim["cpu_s"], lim["cpu_s"]))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (lim["nofile"], lim["nofile"]))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


class Sandbox:
    """One persistent interpreter for one episode. `handler(op, args) -> result` serves the child's RPCs."""

    def __init__(self, handler, limits: dict | None = None, defence: bool = True, child: Path = CHILD):  # child: AG001
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise SandboxUnavailable(f"seccomp filter is x86_64 Linux only, not {platform.system()}/{platform.machine()}")
        self.handler, self.lim = handler, {**DEFAULT_LIMITS, **(limits or {})}
        self.rpcs = self.cells = 0
        self.stderr_tail = ""
        r, w = os.pipe()
        prog = seccomp_program()
        os.write(w, prog)  # < pipe buffer; bwrap reads it at start
        os.close(w)
        try:
            self.proc = subprocess.Popen(_bwrap_argv(r, defence, child), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, pass_fds=(r,), preexec_fn=_limits(self.lim),
                                         start_new_session=True, env=dict(LAUNCH_ENV))
        except OSError as e:
            raise SandboxUnavailable(f"could not start bubblewrap: {e}") from e
        finally:
            os.close(r)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        self._buf = b""
        self._sel = selectors.DefaultSelector()
        self._sel.register(self.proc.stdout, selectors.EVENT_READ)
        os.set_blocking(self.proc.stdout.fileno(), False)
        os.set_blocking(self.proc.stdin.fileno(), False)
        try:  # startup probe: the child must answer an empty cell, or the sandbox is unusable
            reply = self.run_cell("pass", _probe=True)
        except SandboxError as e:
            self.close()
            raise SandboxUnavailable(f"sandbox did not start: {e}; stderr: {self.stderr_tail[-2000:]}") from e
        if reply["error"]:
            self.close()
            raise SandboxUnavailable(f"sandbox probe failed: {reply['error']}")

    def _drain_stderr(self):
        for chunk in iter(lambda: self.proc.stderr.read1(4096), b""):
            self.stderr_tail = (self.stderr_tail + chunk.decode("utf-8", "replace"))[-20000:]

    def _send(self, msg, deadline):
        """Non-blocking write bounded by the cell deadline (a child that stops reading cannot hang the host)."""
        data, fd = (json.dumps(msg) + "\n").encode(), self.proc.stdin.fileno()
        while data:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            if not select.select([], [fd], [], left)[1]:
                continue
            try:
                data = data[os.write(fd, data):]
            except BlockingIOError:
                continue
            except OSError as e:
                raise SandboxError(f"sandbox exited ({e})") from e

    def _recv(self, deadline):
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            if not self._sel.select(timeout=left):
                continue
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                raise SandboxError(f"sandbox exited (code {self.proc.poll()}); stderr: {self.stderr_tail[-1000:]}")
            self._buf += chunk
            if len(self._buf) > MAX_LINE:
                raise SandboxError("protocol line too long")
        line, self._buf = self._buf.split(b"\n", 1)
        try:
            msg = json.loads(line)
        except ValueError as e:
            raise SandboxError("malformed protocol message") from e
        if not isinstance(msg, dict):
            raise SandboxError("malformed protocol message")
        return msg

    def run_cell(self, code: str, _probe: bool = False) -> dict:
        """Execute one cell in the persistent namespace. Returns {"stdout", "error", "rpcs"}; raises SandboxError on
        timeout or protocol failure (the sandbox is then killed)."""
        if self.proc.poll() is not None:
            raise SandboxError("sandbox is not running")
        if not _probe:
            self.cells += 1
            if self.cells > self.lim["max_cells"]:
                raise SandboxError(f"cell budget exhausted ({self.lim['max_cells']})")
        deadline = time.monotonic() + self.lim["cell_timeout_s"]
        calls = []
        self._send({"type": "exec", "code": code}, deadline)
        try:
            while True:
                msg = self._recv(deadline)
                if msg.get("type") == "cell_done":
                    out, err = msg.get("stdout"), msg.get("error")
                    if not isinstance(out, str) or not (err is None or isinstance(err, str)):
                        raise SandboxError("malformed cell result")
                    return {"stdout": out, "error": err, "rpcs": calls}
                if msg.get("type") != "rpc":
                    raise SandboxError(f"unexpected message type {msg.get('type')!r}")
                self.rpcs += 1
                if self.rpcs > self.lim["max_rpcs"]:
                    raise SandboxError(f"API call budget exhausted ({self.lim['max_rpcs']}); sandbox killed")
                op, args = msg.get("op"), msg.get("args")
                try:
                    result, error = self.handler(op, args), None
                except (ValueError, TypeError, OverflowError) as e:  # rejected by host validation
                    result, error = None, f"{type(e).__name__}: {e}"[:500]
                calls.append({"op": op if isinstance(op, str) else repr(op)[:40], "error": error})  # bounded record
                self._send({"type": "rpc_result", "result": result, "error": error}, deadline)
        except TimeoutError:
            self.close()
            raise SandboxError(f"cell exceeded {self.lim['cell_timeout_s']} s wall time; sandbox killed") from None
        except BaseException:  # protocol failure, or the handler (worker) failed: fail closed
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.proc.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
