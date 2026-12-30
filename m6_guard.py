#!/usr/bin/env python3
"""SCALE001-M6-R1: storage guard and single-simulator guard for the ClothDojo (cloth) simulator.

Standard library only: this file is imported both by the trusted driver (m6_r1.py, project environment) and by the
simulator process itself (scale001_eval_recorder_m6.py, the isolated M6 environment). It starts nothing.

STORAGE (resource-policy change of 2026-12-07, by the user: project ceiling 45 -> 52 GB)
  The frozen insertion host (m8_insert_host.py, not edited) keeps its own rule: external/scale001 plus the fixed 17.1 GB
  image term must stay within 45 GB. The M6 installation therefore lives in a SIBLING directory, external/scale001_m6,
  so that it cannot push that frozen measure over its limit and take the storage the prepared M9-R1 needs.
  The M6 rule adds a term and removes none:
      existing measure (external/scale001 + 17.1)  +  external/scale001_m6  <=  52.0 GB
      external/scale001_m6                                                  <=   7.0 GB   (= 52 - 45: the older part keeps all of its 45)
      physical free space after the operation                              >=  20.0 GB
  A measure that cannot be taken counts as a violation (fail closed).

SINGLE SIMULATOR
  scale001_m4_simguard.py is hash-pinned in the immutable H0 baseline manifest and is NOT edited. It is extended in two
  ways that leave it byte-identical:
    1. the cloth simulator's entry point is named scale001_eval_recorder_m6.py, which the guard's unchanged rule (a
       python process whose first arguments contain "scale001_eval_recorder") already recognises. Every existing start
       path that asks SG.busy() (the M4 tool hosts and drivers, and the frozen insertion host at episode start)
       therefore refuses while a cloth simulator process is alive.
    2. busy() below is the layered check a cloth start must pass: SG.busy() (containers, harness clients), the
       insertion track's own signals (its four ports, its episode registration) and the cloth registration file.
  The registration is claimed with an exclusive create BEFORE the process is spawned. A registration whose process is
  gone is STALE: it still refuses, until clear_stale() has verified that the process is gone and has archived the record.
  A registration that cannot be read or does not have the expected fields refuses (fail closed)."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001"
M6 = ROOT.parent / "external/scale001_m6"
REG = M6 / "run/_current.json"
STALE = M6 / "run/stale"
INSERT_REG = EXT / "m5/Contact-Harness/contact4/runs/_current.json"
INSERT_PORTS = (18080, 18081, 5655, 5656)                 # m8_insert_host.PORTS (frozen file; read, not imported: it belongs to the policy environment)
MARKER = "scale001_eval_recorder_m6"                      # contains scale001_m4_simguard.CLIENT_MARKERS[0]
PROJECT_CEILING_GB, EXISTING_CEILING_GB, DISK_MARGIN_GB = 52.0, 45.0, 20.0
M6_ALLOWANCE_GB = PROJECT_CEILING_GB - EXISTING_CEILING_GB
REG_KEYS = {"run", "claimed_by", "claimed_at", "pid", "start_ticks"}


def existing_rules():
    """What the frozen files this guard builds on say, read as text (they belong to other environments; not imported)."""
    host, drv = (ROOT / "m8_insert_host.py").read_text(), (ROOT / "scale001_m4r1_driver.py").read_text()
    return {"insertion_host_keeps_45_gb_and_20_gb": "PROJECT_CEILING_GB, DISK_MARGIN_GB, PEAK_GB = 45.0, 20.0, 0.5" in host,
            "insertion_host_asks_the_simulator_guard": "SG.busy()" in host,
            "existing_measure_keeps_the_image_term": "DISK_CEILING_GB, IMAGE_GB = 45.0, 17.1" in drv}


# ------------------------------------------------------------------ storage
def _du_gb(path):
    p = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"du failed for {path}: {p.stderr[-200:]}")
    return int(p.stdout.split()[0]) / 1e9


def storage(extra_gb=0.0):
    """The measures and every violated rule, for an operation expected to add extra_gb. Empty `problems` = allowed."""
    out = {"extra_gb": round(float(extra_gb), 3), "ceiling_gb": PROJECT_CEILING_GB, "m6_allowance_gb": M6_ALLOWANCE_GB, "margin_gb": DISK_MARGIN_GB, "problems": []}
    try:
        import scale001_m4r1_driver as DRV
        out["existing_gb"] = round(DRV.footprint_gb(), 3)
        out["m6_gb"] = round(_du_gb(M6), 3) if M6.exists() else 0.0
        out["free_gb"] = round(shutil.disk_usage(str(M6 if M6.exists() else EXT)).free / 1e9, 2)
    except Exception as e:  # noqa: BLE001
        out["problems"].append(f"storage state unknown ({type(e).__name__}: {e}); refusing (fail closed)")
        return out
    out["project_gb"] = round(out["existing_gb"] + out["m6_gb"], 3)
    if not extra_gb >= 0:
        out["problems"].append("the expected growth must be a number >= 0")
    elif out["project_gb"] + extra_gb > PROJECT_CEILING_GB:
        out["problems"].append(f"project ceiling: {out['project_gb']:.2f} + {extra_gb:.2f} GB of {PROJECT_CEILING_GB}")
    if out["m6_gb"] + (extra_gb if extra_gb >= 0 else 0) > M6_ALLOWANCE_GB:
        out["problems"].append(f"M6 allowance: {out['m6_gb']:.2f} + {extra_gb:.2f} GB of {M6_ALLOWANCE_GB}")
    if out["free_gb"] - (extra_gb if extra_gb >= 0 else 0) < DISK_MARGIN_GB:
        out["problems"].append(f"physical margin: {out['free_gb']:.1f} - {extra_gb:.2f} GB free, margin {DISK_MARGIN_GB}")
    return out


# ------------------------------------------------------------------ single simulator
def _argv(pid):
    return [a.decode(errors="replace") for a in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if a]


def _ticks(pid):
    """Start time of a process in clock ticks since boot (field 22 of /proc/<pid>/stat); identifies a pid across reuse."""
    return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[19])


def cloth_processes():
    """Every other python process started on the cloth simulator entry point: the unchanged rule of
    scale001_m4_simguard._clients (interpreter name, first two arguments), narrowed to this marker. A shell whose
    command text merely mentions the file name is not a simulator and is not counted."""
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            argv = _argv(d)
        except OSError:
            continue
        if argv and os.path.basename(argv[0]).startswith("python") and any(MARKER in a for a in argv[1:3]):
            out.append(int(d))
    return out


def registration():
    """None when no cloth simulator is registered, else {"state": "live" | "stale" | "invalid", ...}."""
    if not REG.exists():
        return None
    try:
        r = json.loads(REG.read_text())
        if not isinstance(r, dict) or set(r) != REG_KEYS:
            raise ValueError("unexpected fields")
        if r["pid"] is None:                                   # claimed, process not yet started (or the driver died in between)
            alive = isinstance(r["claimed_by"], int) and os.path.exists(f"/proc/{r['claimed_by']}")
        else:
            alive = os.path.exists(f"/proc/{int(r['pid'])}") and _ticks(int(r["pid"])) == int(r["start_ticks"])
    except Exception as e:  # noqa: BLE001
        return {"state": "invalid", "why": f"{type(e).__name__}: {e}"}
    return {"state": "live" if alive else "stale", **r}


def _ports_busy():
    p = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=20)
    if p.returncode != 0:
        raise RuntimeError(f"ss failed: {p.stderr[-200:]}")
    return [q for q in INSERT_PORTS if f"127.0.0.1:{q} " in p.stdout]


def busy(own_registration=False):
    """None when a cloth simulator may start; otherwise the reason. Every unknown state is a reason (fail closed).
    own_registration: the caller holds the registration (the simulator process checking once more as it starts)."""
    try:
        import scale001_m4_simguard as SG
        why = SG.busy()
        if why:
            return why
        ports = _ports_busy()
        if ports:
            return f"the insertion simulator's ports are in use ({ports}); one simulator at a time"
        if INSERT_REG.exists():
            return "an insertion episode is registered; one simulator at a time"
        others = cloth_processes()
        if others:
            return f"a cloth simulator process is running ({others}); one simulator at a time"
        reg = registration()
    except Exception as e:  # noqa: BLE001
        return f"simulator state unknown ({type(e).__name__}: {e}); refusing (fail closed)"
    if reg is None or (own_registration and reg["state"] == "live"):
        return None
    if reg["state"] == "live":
        return f"a cloth simulator is registered (run {reg['run']}); one simulator at a time"
    if reg["state"] == "stale":
        return f"stale cloth registration (run {reg['run']}): its process is gone; clear_stale() must verify and archive it first"
    return f"cloth registration unreadable ({reg['why']}); refusing (fail closed)"


def claim(run):
    """Exclusive claim of the registration, before anything is spawned. Raises FileExistsError when one exists."""
    REG.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(REG), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"run": run, "claimed_by": os.getpid(), "claimed_at": time.time(), "pid": None, "start_ticks": None}, f)


def bind(pid):
    """Name the spawned simulator process in the claimed registration."""
    r = json.loads(REG.read_text())
    r.update(pid=int(pid), start_ticks=_ticks(pid))
    tmp = REG.with_suffix(".tmp")
    tmp.write_text(json.dumps(r))
    os.replace(tmp, REG)


def release():
    """Remove the registration. Refused while a cloth simulator process is still alive."""
    alive = cloth_processes()
    if alive:
        raise RuntimeError(f"cloth simulator processes still alive: {alive}")
    REG.unlink(missing_ok=True)


def clear_stale():
    """Archive a stale registration after verifying that nothing of it is left. Returns what was done, or the refusal."""
    reg = registration()
    if reg is None:
        return {"cleared": False, "why": "no registration"}
    if reg["state"] != "stale":
        return {"cleared": False, "why": f"registration is {reg['state']}, not stale" + ("; inspect it by hand" if reg["state"] == "invalid" else "")}
    alive = cloth_processes()
    if alive:
        return {"cleared": False, "why": f"cloth simulator processes are alive ({alive})"}
    STALE.mkdir(parents=True, exist_ok=True)
    dst = STALE / f"{int(time.time())}_{reg['run']}.json"
    os.replace(REG, dst)
    return {"cleared": True, "archived": str(dst)}


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["storage"]:
        s = storage(float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
        print(json.dumps(s))
        sys.exit(1 if s["problems"] else 0)
    elif sys.argv[1:] == ["busy"]:
        b = busy()
        print(json.dumps({"busy": b}))
        sys.exit(1 if b else 0)
    elif sys.argv[1:] == ["clear-stale"]:
        print(json.dumps(clear_stale()))
    else:
        sys.exit("usage: m6_guard.py storage [extra_gb] | busy | clear-stale")
