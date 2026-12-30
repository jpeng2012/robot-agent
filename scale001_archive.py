#!/usr/bin/env python3
"""SCALE001 lossless archival of CLOSED raw records (user authorization SCALE001-M4-RC-V1, item 3).

Units (docs/scale001/m4rc/r1/disk_compression_proposal.json, tiers 1 + 2), paths relative to external/scale001/out:
  m0r m1a m1b m1b2 m1b2b m2 m3 s0 m4r1_scorer
Excluded (read by current code): m1b2b/b2b_stack_blocks_three, m3/evidence, m3/probes. Nothing under m4r1 except
m4r1/scorer; no protected partition is recorded anywhere under out/. Later units: m4v1, rcv1 (M8-R0), e2e_s4, m4r1_scorer_m10 (M10, 2026-12-11), m10ho_closed (M10 handover, 2026-12-12), m10ho_parked (M10 handover parked, turn 79), m10ts2_closed (M10 turn_switch S2 closed, turn 87), m10ts3_closed (turn 101), m4r1_closed_t103 (seven closed M4-R1 / M4-RC run folders, turn 103), rc_diag01_t104 (turn 104), m10mw2_e2_closed (E2 score folders and exports, turn 110).

  python3 scale001_archive.py inventory <unit>   manifest (relpath, size, sha256 of every original file) -> archive/<unit>.manifest.tsv
  python3 scale001_archive.py archive <unit>     tar + zstd -9 of exactly the manifest files -> archive/<unit>.tar.zst
  python3 scale001_archive.py verify <unit>      restore into a scratch root OUTSIDE the footprint, compare every file against the
                                                 original sha256 (and the file set), delete the scratch copy
  python3 scale001_archive.py remove <unit>      only after a passing verify: unlink each original whose sha256 still matches the
                                                 manifest; files in non-writable (container-root-owned) directories are kept
  python3 scale001_archive.py restore <unit> [root]   extract to <root> (default: out/) and verify every file against the manifest
  python3 scale001_archive.py status
Every step appends to archive/archive_log.jsonl and updates docs/scale001/archive/archive_index.json. A failed verify
stops: the originals are kept and remove refuses."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

R = os.path.dirname(os.path.abspath(__file__))
S = "/home/user/workspace/robot_policy/external/scale001"
OUT = f"{S}/out"
ARC = f"{S}/archive"
DOCS = f"{R}/docs/scale001/archive"
INDEX = f"{DOCS}/archive_index.json"
SCRATCH = "/tmp/scale001_archive_verify"
UNITS = {"m0r": ["m0r"], "m1a": ["m1a"], "m1b": ["m1b"], "m1b2": ["m1b2"], "m1b2b": ["m1b2b"], "m2": ["m2"], "m3": ["m3"], "s0": ["s0"], "m4r1_scorer": ["m4r1/scorer"],
         # user authorization SCALE001-M8-R0, item 3: closed M4-V1 batches, then the closed RC-V1 processes
         "m4v1": [f"m4r1/v1_b{k:02d}" for k in range(6)], "rcv1": [f"m4r1/rcv1_p{k:02d}" for k in range(12)],
         # user approval of 2026-12-11 (M10 handover Stage 0, item A): the closed Stage 4 episodes, then the scorer runs since m4r1_scorer
         "e2e_s4": [f"m4r1/e2e_s4_p{k}" for k in range(5)], "m4r1_scorer_m10": ["m4r1/scorer"],
         # user approval of 2026-12-12 (M10 handover turn 76, item A): closed Resume1 continuation scores, set-B baseline, Stage 1C arms
         "m10ho_closed": ["m4r1/ho_res_bA"] + [f"m4r1/ho_res_score{k}_v{k}" for k in range(1, 5)] + ["m4r1/ho_s1c_A", "m4r1/ho_s1c_F"],
         # user approval of 2026-12-12 (M10 turn 79, item A): the parked handover and E2 records. Every run-once folder is its own
         # top entry, so it survives removal (with ARCHIVED.txt) and the "already run" / "labels are never reused" checks keep refusing.
         # Loose files directly under m10ho, m10ho/resume, m10ho/runs and m10ho_r (GPU ledgers) are not listed and stay in place.
         "m10ho_parked": [f"m4r1/scorer/{x}" for x in ("ho_acq_score1_v1", "ho_acq_score2_v2", "ho_acq_score3_v3", "ho_s1_nothing", "ho_s1_replay", "ho_s1r_prefix")]
                         + [f"m4r1/{x}" for x in ("ho_v3c_F", "ho_v3c_sF", "ho_v3c_sA", "e2_ho", "e2_stack")]
                         + [f"m10ho/{x}" for x in ("agent", "trusted", "stage1", "stage2", "v3cont", "v3cont_prep", "runs/m10ho_acquire1", "runs/m10ho_acquire2",
                                                   "resume/agent", "resume/panel", "resume/runs/m10ho_resume1")]
                         + [f"m10ho_r/{x}" for x in ("stage1r", "stage1c", "stage1c_prep", "trusted")] + ["m10e2"],
         # user approval of 2026-12-13 (M10 turn 87, item A): the five closed turn_switch S2 launch folders (their trusted records, programs
         # and evaluation are committed under docs/scale001/m10/turn_switch/s2/). Each is its own top entry and keeps ARCHIVED.txt.
         "m10ts2_closed": [f"m4r1/{x}" for x in ("ts2_prep", "ts2_prep2", "ts2_score1_v1", "ts2_score2_v2", "ts2_score3_v3")],
         # user approval of 2026-12-13 (M10 turn 101, item B): the eight completed turn_switch S3 attempt-3 launch folders (result, run record,
         # ledger and consumed authorization are committed under docs/scale001/m10/turn_switch/s3/). Each is its own top entry and keeps
         # ARCHIVED.txt, so the run-once checks keep refusing. ts3_A1 and ts3r2_A1 (attempts 1 and 2, 0.5 MB) stay: a test reads them.
         "m10ts3_closed": [f"m4r1/ts3r3_{a}{k}" for a in "AB" for k in range(1, 5)],
         # user approval of 2026-12-13 (M10 turn 103, item A): seven closed M4-R1 / M4-RC run folders that no test and no E2 code path
         # reads (feasibility probe, RC-V1 preflight self-test, the four baseline batches, the RC-R1 readiness run). Each is its own top
         # entry and keeps ARCHIVED.txt. scale001_m4rc_driver.BASE, scale001_m4r1_driver.baseline and scale001_m4rc_r1_analyze need a restore first.
         "m4r1_closed_t103": [f"m4r1/{x}" for x in ("feas_02", "rcv1_preflight_selftest", "base_00", "base_01", "base_02", "base_03", "rc_r1_ready01")],
         # user approval of 2026-12-13 (M10 turn 104): the closed M4-RC diagnostic run. Read only by closed-stage M4-RC scripts
         # (scale001_m4rc_driver, scale001_m4rc_r1_analyze, scale001_m4rc_r1_driver, scale001_m4rc_v3s_differential); restore first.
         "rc_diag01_t104": ["m4r1/rc_diag01"],
         # user approval of 2026-12-14 (M10 turn 110, item D): the six completed E2 score launch folders and the two arms' score exports
         # (results, run records, programs, ledgers, access logs, consumed authorizations and the sha256 of every raw file are committed
         # under docs/scale001/m10/external_skills/e1/e2_run/). Each is its own top entry and keeps ARCHIVED.txt, so the run-once checks
         # keep refusing. m10_mw2_provenance.progress / execution on E2 launches and m10_mw2.export_refusals need a restore first.
         "m10mw2_e2_closed": [f"m4r1/mw2{a}_score{k}_v{k}" for a in "AB" for k in (1, 2, 3)] + [f"m10mw2/agent_{a}/continuation" for a in "AB"],
         # prepared 2026-12-14 (M10 turn 110, item E), NOT run: E3 arm B's score launch folders and score exports, to be archived between
         # the arms only under a future execution authorization. Labels are mw3B_score<k>_v<n> with k <= n <= 3; folders that do not
         # exist are skipped. Arm B's submitted programs, session records, accounts, access log and GPU ledger are not in the unit.
         "m10mw3_B_closed": [f"m4r1/mw3B_score{k}_v{n}" for k in (1, 2, 3) for n in (1, 2, 3) if k <= n] + ["m10mw3/agent_B/continuation"],
         # user approval of 2026-12-14 (M10 turn 113, item E): E3 arm A's three completed score launch folders and its score exports
         # (results, run records, programs, ledger, access log, consumed authorization, the M4/M5 measurements and the sha256 of the
         # raw files are committed under docs/scale001/m10/external_skills/e3/e3_run/). Each is its own top entry and keeps ARCHIVED.txt,
         # so the run-once checks keep refusing. m10_mw2_provenance.progress / execution on these launches need a restore first.
         "m10mw3_A_closed": [f"m4r1/mw3A_score{k}_v{n}" for k in (1, 2, 3) for n in (1, 2, 3) if k <= n] + ["m10mw3/agent_A/continuation"],
         # user approval of 2026-12-14 (M10 turn 117, item C): E4's three completed score launch folders and its score exports (results,
         # run records, programs, ledger, access log, consumed authorization, the analysis and the sha256 of the raw files are committed
         # under docs/scale001/m10/external_skills/e4/e4_run/). Each keeps ARCHIVED.txt, so the labels stay taken.
         # m10_mw4_provenance.score_evidence on these launches reports 'archived: restore it first'.
         "m10mw4_B_closed": [f"m4r1/mw4B_score{k}_v{n}" for k in (1, 2, 3) for n in (1, 2, 3) if k <= n] + ["m10mw4/agent_B/continuation"],
         # user approval of 2026-12-15 (M10 turn 124, item B): three closed units ahead of K1. A: the consumed T1 (open_laptop) and C1
         # (put_object_cabinet) baseline launch folders and their instruction-generator folders (results, run records, claims, ledgers and
         # consumed authorizations are committed under docs/scale001/m10/transfer/; out/m10tr and out/m10trc are not in the unit).
         # B: the consumed E0 baseline and E1 panel-preparation launch folders (the panel, prefix files, matched baseline and go/no-go are
         # in out/m10mw2/panel and docs, not in the unit). C: the closed turn_switch S1 launch folders. Each top entry keeps ARCHIVED.txt,
         # so every run-once check keeps refusing. m10_tr_t1 / m10_tr_cab / m10_mw_e0 / m10_ts_s1 finish and m10_mw2_panel finish or
         # build need a restore first.
         "m10tr_closed": [f"m4r1/{x}" for x in ("tr_t1", "rcv1_instructions_tr_t1", "tr_c1", "rcv1_instructions_tr_c1")],
         "m10mw_e0e1_closed": ["m4r1/mw_e0", "m4r1/mw2_prep"],
         "m10ts_s1_closed": ["m4r1/ts_s1", "m4r1/ts_s1b"],
         # user authorization of 2026-12-16 (M10 turn 135, item A): exactly the three closed K1 score launch folders, to admit OS3. The K1
         # export folder out/m10k1/agent_A/continuation, the run folder, claims, access log, ledger and every committed record stay.
         # os1_common, os2_dryrun, os3/inventory, probe_kin, probe_mw and m10_k1_analysis need a restore first; so does review R127
         # for the raw score records (18 of the 68 hashed in docs/scale001/m10/cumulative/k1_run/evidence_hashes.json are in the unit).
         "m10k1_A_scores": [f"m4r1/k1A_score{k}_v{k}" for k in (1, 2, 3)]}
EXCLUDE = ["m1b2b/b2b_stack_blocks_three", "m3/evidence", "m3/probes", "m4r1/scorer/ARCHIVED.txt"]      # the last: m4r1_scorer's note, kept
ZSTD = "zstd -9 -T8"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def excluded(rel):
    return any(rel == e or rel.startswith(e + "/") for e in EXCLUDE)


def manifest_path(u):
    return f"{ARC}/{u}.manifest.tsv"


def read_manifest(u):
    rows = []
    for line in open(manifest_path(u)):
        rel, size, h = line.rstrip("\n").split("\t")
        rows.append((rel, int(size), h))
    return rows


def log(u, step, **kw):
    os.makedirs(ARC, exist_ok=True)
    rec = {"unit": u, "step": step, "t": time.time(), **kw}
    with open(f"{ARC}/archive_log.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    os.makedirs(DOCS, exist_ok=True)
    idx = json.load(open(INDEX)) if os.path.exists(INDEX) else {"id": "SCALE001 archive index (closed raw records; lossless)", "archive_dir": ARC, "out_dir": OUT,
                                                                "excluded_paths": EXCLUDE, "units": {}}
    idx["units"].setdefault(u, {})[step] = {k: v for k, v in rec.items() if k not in ("unit", "step")}
    json.dump(idx, open(INDEX, "w"), indent=1)
    print(json.dumps(rec), flush=True)
    return rec


def inventory(u):
    if os.path.exists(manifest_path(u)):
        sys.exit(f"{manifest_path(u)} exists")
    rows = []
    for top in UNITS[u]:
        for dp, dns, fns in os.walk(f"{OUT}/{top}"):
            dns.sort()
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                rel = os.path.relpath(p, OUT)
                if excluded(rel):
                    continue
                if os.path.islink(p) or not os.path.isfile(p):
                    sys.exit(f"STOP: not a regular file: {rel}")
                rows.append((rel, os.path.getsize(p), sha_file(p)))
    os.makedirs(ARC, exist_ok=True)
    with open(manifest_path(u), "w") as f:
        for rel, size, h in rows:
            f.write(f"{rel}\t{size}\t{h}\n")
    log(u, "inventory", files=len(rows), bytes=sum(r[1] for r in rows), manifest_sha256=sha_file(manifest_path(u)))


def archive(u):
    rows = read_manifest(u)
    dst = f"{ARC}/{u}.tar.zst"
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    lst = f"{ARC}/{u}.filelist"
    with open(lst, "wb") as f:
        f.write(b"".join(r[0].encode() + b"\0" for r in rows))
    t = time.time()
    p = subprocess.run(["tar", "-C", OUT, "--null", "--no-recursion", "-T", lst, "-I", ZSTD, "-cf", dst], capture_output=True, text=True)
    os.remove(lst)
    if p.returncode != 0:
        os.path.exists(dst) and os.remove(dst)
        sys.exit(f"STOP: tar failed {p.stderr[-500:]}")
    log(u, "archive", archive_bytes=os.path.getsize(dst), original_bytes=sum(r[1] for r in rows), ratio=round(os.path.getsize(dst) / max(1, sum(r[1] for r in rows)), 4),
        archive_sha256=sha_file(dst), wall_s=round(time.time() - t, 1))


def _extract_and_check(u, root):
    os.makedirs(root, exist_ok=True)
    p = subprocess.run(["tar", "-C", root, "-I", "zstd -d -T8", "-xf", f"{ARC}/{u}.tar.zst"], capture_output=True, text=True)
    if p.returncode != 0:
        return {"ok": False, "error": p.stderr[-500:]}
    rows = read_manifest(u)
    bad = [rel for rel, size, h in rows if not os.path.isfile(f"{root}/{rel}") or os.path.getsize(f"{root}/{rel}") != size or sha_file(f"{root}/{rel}") != h]
    listed = {"./" + r[0] for r in rows}
    p2 = subprocess.run(["tar", "-I", "zstd -d -T8", "-tf", f"{ARC}/{u}.tar.zst"], capture_output=True, text=True)
    members = {m if m.startswith("./") else "./" + m for m in p2.stdout.split("\n") if m and not m.endswith("/")}
    return {"ok": not bad and members == listed, "files_checked": len(rows), "mismatched": bad[:20], "n_mismatched": len(bad), "archive_member_set_equals_manifest": members == listed}


def verify(u):
    rec = json.load(open(INDEX))["units"][u]
    if sha_file(f"{ARC}/{u}.tar.zst") != rec["archive"]["archive_sha256"]:
        log(u, "verify", ok=False, error="archive sha changed")
        sys.exit("STOP: archive hash")
    root = f"{SCRATCH}/{u}"
    shutil.rmtree(root, ignore_errors=True)
    t = time.time()
    res = _extract_and_check(u, root)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    log(u, "verify", **res, scratch=root, scratch_removed=not os.path.exists(root), wall_s=round(time.time() - t, 1), method="restore into scratch root, sha256 of every file vs original manifest")
    if not res["ok"]:
        sys.exit(f"STOP: verification failed for {u}; originals kept")


def remove(u):
    rec = json.load(open(INDEX))["units"][u]
    if not rec.get("verify", {}).get("ok"):
        sys.exit(f"STOP: {u} not verified")
    removed = kept_nonwritable = kept_changed = freed = 0
    for rel, size, h in read_manifest(u):
        p = f"{OUT}/{rel}"
        if not os.path.exists(p):
            continue
        if sha_file(p) != h:
            kept_changed += 1
            continue
        if not os.access(os.path.dirname(p), os.W_OK):
            kept_nonwritable += 1
            continue
        os.remove(p)
        removed += 1
        freed += size
    for top in UNITS[u]:
        for dp, dns, fns in sorted(os.walk(f"{OUT}/{top}", topdown=False), key=lambda x: -len(x[0])):
            if dp != f"{OUT}/{top}" and not os.listdir(dp) and os.access(os.path.dirname(dp), os.W_OK):
                os.rmdir(dp)
        if os.path.isdir(f"{OUT}/{top}") and not os.listdir(f"{OUT}/{top}"):
            open(f"{OUT}/{top}/ARCHIVED.txt", "w").write(f"Archived losslessly: {ARC}/{u}.tar.zst (manifest {u}.manifest.tsv). Restore: python3 {R}/scale001_archive.py restore {u}\n")
    note = f"{OUT}/{UNITS[u][0]}/ARCHIVED.txt"
    if os.path.exists(note) and f"/{u}.manifest.tsv" not in open(note).read():          # a second unit in the same directory
        open(note, "a").write(f"Also archived: files listed in {ARC}/{u}.manifest.tsv. Restore: python3 {R}/scale001_archive.py restore {u}\n")
    if os.path.isdir(f"{OUT}/{UNITS[u][0]}") and not os.path.exists(note):
        open(note, "w").write(f"Partly archived: files listed in {ARC}/{u}.manifest.tsv were removed after verification unless kept here (non-writable directory or excluded path). Restore: python3 {R}/scale001_archive.py restore {u}\n")
    log(u, "remove", removed=removed, freed_bytes=freed, kept_nonwritable_dir=kept_nonwritable, kept_changed=kept_changed)


def restore(u, root=OUT):
    t = time.time()
    res = _extract_and_check(u, root)
    log(u, "restore", root=root, **res, wall_s=round(time.time() - t, 1))
    if not res["ok"]:
        sys.exit("STOP: restore verification failed")


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    fn = {"inventory": inventory, "archive": archive, "verify": verify, "remove": remove, "restore": restore}.get(cmd)
    if cmd == "status":
        print(json.dumps(json.load(open(INDEX)) if os.path.exists(INDEX) else {}, indent=1))
    elif fn and args and args[0] in UNITS:
        fn(*args)
    else:
        sys.exit(__doc__)
