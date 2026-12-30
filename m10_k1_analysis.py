"""K1 analysis, trusted side, after the session (M10 turn 126). Nothing new is measured here: every figure comes from an
existing reader over the session's own records, put side by side per saved version under the frozen evidence classes of
docs/scale001/m10/cumulative/K_CRITERIA.json.

  investigation        m10_mw3_provenance.opened (access log matched to requests) and the first save note
  stored execution     the composed-file record (*.uses.json) of the scored file and the runtime counts "[lib ... | acts n]"
                       in front of each decision's evidence (m7_library_execution), per call that moved the robot
  copied / changed     m10_ho.reuse_trace: stored functions whose body is in the version unchanged, the closest function of
                       the version per stored function (reported, not judged), functions that are neither
  outcome, door        m10_mw4_provenance.score_evidence: the trusted score record, m10_mw2_provenance.progress and m5

  python m10_k1_analysis.py        prints the analysis (to stderr, as the coder modules redirect stdout)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import m10_ho as HO
import m10_k1 as K
import m10_mw3_provenance as PV3
import m10_mw4_provenance as PV4

PREFIX = re.compile(r"^\[lib reset(\d+) step(\d+) \| acts (\d+)\]")
MICROWAVE = tuple(K.EVIDENCE)


def stored_execution(session, folder):
    """One scored launch folder: the stored programs its composed file names, and per situation the calls into stored code
    and the calls that moved the robot with a stored chunk passed on unchanged (the acts count rose in that call)."""
    t = json.loads((folder / "continuation_trusted.json").read_text())
    prog = Path(next(iter(t["records"].values()))["program"])
    uses = session / "composed" / f"{prog.parent.name}.uses.json"
    named = [p["id"] for p in json.loads(uses.read_text())["programs"]] if prog.parent.parent.name == "composed" and uses.exists() else []
    out = {"scored_file": str(prog.relative_to(session)) if session in prog.parents else str(prog), "composed_record": uses.name if named else None, "stored_programs_named": named, "situations": {}}
    for s in [json.loads(x) for x in (folder / "record/episodes.jsonl").read_text().splitlines()]:
        acts, step_calls, moving, acted = 0, 0, 0, 0
        for c in s["capability"]["invocations"]:
            m = [PREFIX.match(str(d.get("evidence") or "")) for d in c.get("decisions") or []]
            m = [x for x in m if x]
            step_calls += len(m)
            now = max([int(x.group(3)) for x in m], default=acts)
            if c.get("steps"):
                moving += 1
                acted += now > acts
            acts = max(acts, now)
        out["situations"][s["plan"]["situation"]] = {"step_calls_of_stored_code": step_calls, "calls_that_moved_the_robot": moving, "moving_calls_with_a_stored_chunk_passed_on": acted, "stored_chunks_passed_on": acts}
    sit = out["situations"]
    out["stored_execution"] = bool(named) and any(r["step_calls_of_stored_code"] for r in sit.values())
    out["acted_in"] = sorted(k for k, r in sit.items() if named and r["moving_calls_with_a_stored_chunk_passed_on"])
    out["moved_the_robot_in"] = sorted(k for k, r in sit.items() if r["calls_that_moved_the_robot"])
    return out


def analysis():
    p = K.paths(K.ARM)
    d = p["run"] / f"acquire_{K.ARM}"
    transcript, log = PV3.jl(d / "transcript.jsonl"), PV3.jl(p["access_log"])
    acc, saves = PV3.opened(log, transcript), [s for s in PV3.saves(transcript) if s["accepted"]]
    src = {q.parent.name: q.read_text() for q in sorted((p["evidence"] / "library").glob("*/source.py"))}
    named = [r for r in transcript if r.get("kind") == "agent_named_version"]
    se = PV4.score_evidence(d, p["label_prefix"])
    first = saves[0]["turn"]
    lib = {k: f for k, f in acc["files"].items() if k.startswith("library/")}
    out = {"candidate_version": named[-1]["version"] if named else saves[-1]["version"],
           "investigation": {"first_save_request": first, "library_files_opened_before_the_first_version": sorted(k for k, f in lib.items() if PV3._before(f, first)),
                             "library_files_opened_later": sorted(k for k, f in lib.items() if not PV3._before(f, first)),
                             "first_note_names": sorted(i for i in src if i in saves[0]["note"]), "calls_without_access_record": acc["calls_without_access_record"],
                             "named_in_code_but_not_logged": acc["named_in_code_but_not_logged"]},
           "versions": {}, "unavailable": se["unavailable"]}
    for s in saves:
        v = s["version"]
        code = (d / "programs" / f"v{v}.py").read_text()
        tr = HO.reuse_trace(code, src)
        ex = stored_execution(d, PV4.PV.MP.RUNS / se["labels"][v])
        prog = se["progress"].get(v, {})
        calls = [(k, c) for k, r in prog.items() for c in r["calls"]]
        trusted = se["execution"][v]
        pairs = trusted["pairs"]
        lost = sorted(k for k, x in pairs.items() if x == "lost")
        out["versions"][v] = {
            "sha256": hashlib.sha256(code.encode()).hexdigest(), "request": s["turn"], "label": se["labels"][v],
            "library_calls_written": tr["asked_for"], "stored_execution": ex,
            "copied_unchanged": [c["stored"] for c in tr["copied"]],
            "closest_to_a_microwave_function": {k: x for k, x in tr["similar"].items() if k.split(".")[0] in MICROWAVE and 0.5 < x["ratio"] < 1.0 and k not in [c["stored"] for c in tr["copied"]]},
            "functions_neither_copied_nor_similar": tr["new"],
            "completed": len(trusted["official_success"]), "completed_in": trusted["official_success"],
            "pairs": {x: sorted(k for k, y in pairs.items() if y == x) for x in sorted(set(pairs.values()))},
            "lost_with_every_call_declined": [k for k in lost if k not in ex["moved_the_robot_in"]],
            "door": {"moving_calls": len(calls), "moving_calls_with_progress": sum(c["progress"] for _, c in calls),
                     "gain_rad": {k: [None if c["gain_rad"] is None else round(c["gain_rad"], 3) for c in r["calls"]] for k, r in prog.items() if r["calls"]},
                     "m5": {k: se["m5"][v][k] for k in ("met", "situations", "not_measurable")} if v in se["m5"] else None}}
    return out


if __name__ == "__main__":
    print(json.dumps(analysis(), indent=1, default=str), file=sys.stderr)
