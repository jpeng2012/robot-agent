"""Gap records after ATT4-P2A (CPU). `gap_records.json` stays as it was before that run, because a frozen test pins it; this adds P2A's evidence to the
same items and derives the verdicts again with the same rules. Writes gap_records_p2a.json."""
import json
from pathlib import Path

import gap_record as G

HERE = Path(__file__).resolve().parent


def after_p2a():
    r = json.loads((HERE.parent / "p2/p2_results.json").read_text())["cases"]
    old, out = G.archived()["cases"], {}
    for c in ("D04", "D08"):
        n, hf = 3, r[c]["goals_end"]["HF"]
        e = G.evidence(c, "internal_model", "the planner's hand shape blocks the move", "only the hand shape in the planner; hand fully open (control: C1)", "ATT4-P2A (p2_results.json)", sum(g == 3 for g in hf), n,
                       coverage="one start state per case, three repeats", capability={"physical": "confirmed", "policy": "confirmed"}, limits="from the tested start state only")
        items = old[c]["evidence"] + [e]
        out[c] = {"evidence": items, "verdicts": G.verdicts(items), "may_acquire": G.may_acquire(items)}
    return {"schema": G.SCHEMA, "supplement_to": "gap_records.json", "cases": out}


if __name__ == "__main__":
    d = after_p2a()
    (HERE / "gap_records_p2a.json").write_text(json.dumps(d, indent=1) + "\n")
    for c, x in d["cases"].items():
        print(c, {g: v["verdict"] for g, v in x["verdicts"].items() if v["verdict"] != "untested"}, "acquire:", x["may_acquire"]["ok"])
