# DDCE: reusable components

2026-12-24. For developers of a later project. What each part does, where it is, and how to call it. Research code, used and tested within DDCE only; nothing here is deployed. Paths are relative to this folder unless they begin with "root".

| Part | File | Main interface | Tied to the simulator |
|---|---|---|---|
| Exact capture and restoration of a state | `att2/p2/att2p2_state.py` | `Snapshot(backend, sim, roots)`, `.restore()`, `.digest_now()` | yes |
| Matched branches from one stuck moment | `att2/p2b/d2_branch.py` | `capture_loop`, `resume`, `epilogue`, `Guard` | yes |
| Comparison of matched repeats | `att3/p1b/p1b_adjudicate.py` | `adjudicate(runs, c0_runs, arm)`, `unsafe_run(run)` | no, needs its run records |
| Path recorder | `att4/p1/p1_record.py` | `Recorder(out, tag, marks)`, `.install(...)`, `.close()`; `completeness(out)` | yes |
| Check of a start posture | `att4/start_check/start_check.py` | `of_sim(sim)`, `refused(record)` | yes |
| Verdict on one trial's evidence | `att4/p2b/p2b_evidence.py` | `examine(record, path, start, scene)`, `recorded(...)`, `incidents(...)` | P2B's records |
| Proof that no open hand fits | `att4/p2b/p2b_exclude.py` | `excluded(real, scene)`, `prove(scene)` | declared symmetric grasps only |
| Gap records | `att4/gap/gap_record.py` | `evidence(...)`, `verdict(e)`, `may_acquire(items)` | no |
| Restricted interface for agent-written planning code | `att3/p1b/p1b_interface.py` | `seal(view)`, `validate_output(view, out)` | no, block scenes |
| Running agent code in isolation | root `src/robot_agent/code_sandbox.py`, `att3/p1b/p1b_runner.py` | `run(src, view, limits)` in the runner | no; Linux with bubblewrap |
| Artifact records: check, register, retain, roll back | `att3/p1b/p1b_artifact.py` | `validate`, `transition`, `register`, `retain`, `rollback` | no |
| Request ledger with hard spending limits | root `m8_meter.py` | `Meter(path, budget)`, `.spent()`, `.committed()`; `read(path)` | no |
| Text-only agent conversations | `att4/p3/p3_run.py` | `converse(arm, entry, ask, note)`, `preflight(...)` | no |
| Scoring with missing outcomes | `att4/p3/p3_score.py` | `score(answers, table)`, `sensitivity(answers, tables)` | no |
| Ordered objective without weights | `att4/p1/p1_objective.py` | `key(cells)`, `better(a, b)` | no; illustrated on archived data only |
| Evidence archive | `archive/evidence_archive.py` | `build`, `verify`, `source`, `copy` | no |

- **Do not edit files that are in a freeze list.** Import them or copy them; the lists are described in the [evidence index](DDCE_EVIDENCE_INDEX.md) §2.
- **The launch programs are for one run each.** Their authorizations are used up and they refuse to start again.
- **Known traps:** [engineering lessons](CLOSURE_ENGINEERING_LESSONS.md).
