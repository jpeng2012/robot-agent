"""ATT3-P1b core attempt 2: launcher of the final phase (documented infrastructure deviation, 2026-12-21).

Why: `p1b_pilot.preflight` runs the 323 frozen P1b host tests in the live tree. `test_round_job_plans` plans the
deferred early round from the live stage and expects no pinned artifact ("before the pin"), so it cannot pass once the
develop phase has pinned them, which `final` requires. The test cannot be edited: round 0's 15 references seal its hash.

What changes: ONLY the directory the host tests run in: a byte-identical copy of the tree without `out/`. All else is
the frozen `p1b_pilot.final()` on the real state. This file is not part of the frozen set and holds no experiment logic.

  check   verify everything and write the record (no phase is started)
  launch  needs the committed record; verifies again, then calls p1b_pilot.final() once
"""
import glob
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1b_pilot as PI  # noqa: E402

ISO = PI.ROOT / "out/p1b_final_iso"
EV = HERE / "core_evidence/run2_final_launch"
RECORD = EV / "FINAL_LAUNCH_RECORD.json"
N_TESTS = 323
_frozen_p1b_tests = PI.p1b_tests


def cmd(*a):
    return subprocess.run(a, capture_output=True, text=True, cwd=PI.ROOT).stdout.strip()


def iso_identity():
    """The copy: no outputs, every tracked file and every frozen file byte-identical to the real tree's."""
    tracked = [f for f in cmd("git", "ls-files").splitlines() if (PI.ROOT / f).is_file()]
    skip = {str(p.relative_to(PI.ROOT)) for p in (Path(__file__).resolve(), *EV.glob("*"))}   # written after the copy; no test reads them
    bad = [f for f in tracked if f not in skip and (not (ISO / f).is_file() or PI.sha(ISO / f) != PI.sha(PI.ROOT / f))]
    frozen = [x.split(None, 1) for x in PI.FROZEN.read_text().splitlines() if x.strip()]
    bad += [f for h, f in frozen if PI.sha(ISO / f.strip()) != h or PI.sha(PI.ROOT / f.strip()) != h]
    return {"ok": not bad and not (ISO / "out").exists(), "bad": bad, "tracked_files_compared": len(tracked) - len(skip & set(tracked)),
            "frozen_files_compared": len(frozen), "outputs_absent": not (ISO / "out").exists()}


def isolated_tests():
    """The frozen p1b_tests(), unchanged, run with the copy as its working tree."""
    ident = iso_identity()
    held, PI.ROOT = PI.ROOT, ISO
    try:
        res = _frozen_p1b_tests()
    finally:
        PI.ROOT = held
    exact = bool(re.fullmatch(rf"{N_TESTS} passed in .*", res["summary"]))
    return {**res, "ok": bool(res["ok"] and exact and ident["ok"]), "isolated_copy": str(ISO), "identity": ident}


def state():
    """The real experiment state, beyond the frozen preflight and go_check (which run unchanged as well)."""
    import p1b_branch as GB
    import p1b_controls as CT
    import p1b_rounds as RD
    out, why = {}, []

    def need(name, ok, val):
        out[name] = {"ok": bool(ok), "value": val}
        if not ok:
            why.append(name)
    g = PI.go_check(phase="final", starting=True)
    need("go_and_unused_final_authorization", g["ok"] and not [r for r in PI.consumption() if r["phase"] == "final"], {k: g[k] for k in ("why", "go_sha256", "cap_h")})
    dev = PI.panels()["panels"]["development"]
    refs = {}
    for e in dev:
        r = PI.reference_of("final", "refusal_final", e)                # exits on a missing, altered or unbound reference
        refs[e["key"]] = {"seal_verified": r["mode"] == "replay",
                          "implementation_matches": r["ref"]["components"]["provenance"]["implementation_sha256"] == PI.impl_hashes()}
    need("sealed_references", len(refs) == 15 and all(all(v.values()) for v in refs.values()), refs)
    pin, aud = PI.develop_pin(), PI.develop_audit()
    arts = RD.verify_pin(PI.OUT, pin)                                   # includes the predecessors' lineage
    a = RD.verify_audit(PI.OUT, pin, aud)
    need("pin_and_lineage", len(arts) == 7, {"pin_sha256": pin, "artifacts": [(x["label"], x.get("role"), x.get("predecessor_of"), x["sha256"]) for x in arts]})
    need("membership_audit", a["completed"] and not a["invalidated"], {"audit_sha256": aud, "invalidated": a["invalidated"]})
    jobs, pan = PI.plan_jobs("final"), PI.panels()["panels"]
    need("panel_of_36", len(jobs) == 36 and [j[1] for j in jobs] == [e["list_index"] for e in pan["unexposed"] + pan["regression"] + dev], len(jobs))
    need("library_arms_and_controls", tuple(GB.LIBRARY) == tuple(RD.LIBRARY_ARMS) == ("C1", "C2", "B1", "B3", "B13")
         and [c["label"] for c in CT.artifacts()] == ["K_HS", "K_HX"], [*GB.LIBRARY, *(c["label"] for c in CT.artifacts())])
    left = 11.77 - PI.gpu_used_h()
    need("gpu_budget_h", g["cap_h"] == 11.77 and left > 8.85, round(left, 3))
    usd = {}
    for s, _ in PI.SESSIONS:
        rows = [json.loads(x) for x in (PI.OUT / f"sessions/{s}/api_meter.jsonl").read_text().splitlines()]
        usd[s] = round(sum(r["charged"]["api_usd"] for r in rows if r["event"] == "settle"), 6)
    summ = json.loads((PI.OUT / "sessions.json").read_text())["sessions"]
    need("api_accounting", all(abs(usd[s] - summ[s]["charged_usd"]) < 1e-5 and usd[s] <= PI.CAP_SESSION_USD for s in usd) and sum(usd.values()) <= PI.CAP_STAGE_USD,
         {**usd, "total": round(sum(usd.values()), 4)})
    apps, mem = cmd("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"), cmd("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
    need("gpu_idle", not apps and int(mem) < 500, {"compute_apps": apps, "used_mb": mem})
    ac = [Path(f).read_text().strip() for f in glob.glob("/sys/class/power_supply/A*/online")]
    need("ac_power", "1" in ac, ac)
    need("suspend_inhibited", "p1b_core" in cmd("systemd-inhibit", "--list"), "p1b_core")
    return {"ok": not why, "why": why, "checks": out}


def verify():
    st = state()
    PI.p1b_tests = isolated_tests                                       # the only substitution
    pf = PI.preflight()
    return {"ok": bool(st["ok"] and pf["ok"]), "state": st, "preflight": pf}


def main(argv):
    me = PI.sha(__file__)
    if argv == ["check"]:
        v = verify()
        RECORD.write_text(json.dumps({"schema": "att3.p1b.final_launch_record.v1", "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "authorized_by": "the user, 2026-12-21: 'I approve the isolated-copy host-test workaround and authorize launching the final evaluation once under the existing unused GO.'",
                                      "deviation": __doc__, "launcher_sha256": me, "go_sha256": PI.sha(PI.GO), "frozen_list_sha256": PI.sha(PI.FROZEN),
                                      "first_try_preflight_sha256": PI.sha(EV / "preflight_final_FAILED_first_try.json"), "tested_files_sha256": {f: PI.sha(ISO / f) for f in PI.P1B_CODE},
                                      **v}, indent=1, default=str) + "\n")
        print("CHECK ok:", v["ok"], v["state"]["why"], v["preflight"]["p1b_tests"]["summary"])
        sys.exit(0 if v["ok"] else 1)
    if argv == ["launch"]:
        rec = json.loads(RECORD.read_text())
        if not rec["ok"] or rec["launcher_sha256"] != me or cmd("git", "status", "--porcelain", "--", str(HERE), "tests"):
            sys.exit("refused: no passing record of this launcher, or it is not committed")
        st = state()
        if not st["ok"]:
            sys.exit(f"refused: {st['why']}")
        PI.p1b_tests = isolated_tests                                   # final() runs the whole frozen preflight again
        return PI.final()
    sys.exit("usage: check | launch")


if __name__ == "__main__":
    main(sys.argv[1:])
