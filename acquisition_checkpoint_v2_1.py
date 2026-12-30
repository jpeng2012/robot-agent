"""First-paid-call checkpoint 2.1: acquisition_harness_v2.first_call_check_v2 (frozen, unchanged) with one comparison
corrected. The frozen check requires abs(meter.since(mark)["api_usd"] - cost) < 1e-9, but m8_meter.Meter.since
quantizes every total to six decimals (round(x, 6)), so a first request whose exact cost has a seventh decimal failed
although ledger, provider and recomputed cost agreed (M9-R2 run m9r2_run1, F1: $0.0056816 against $0.005682;
docs/scale001/m9r2/m9r2_run1/checkpoint_rounding_repro.py).

Here the recorded meter value and the recomputed cost are compared after the SAME canonical quantization, the meter's
own round(x, 6), as whole micro-dollars. The ledger row's own charge, which the meter stores unrounded, is still
compared exactly with the recomputed cost. Every other check, the decision to stop and the record are the frozen
check's; the record keeps the frozen result next to the corrected one."""
import json
from pathlib import Path

import acquisition_harness_v2 as AH
import m8_meter as MT

VERSION = "first-call-checkpoint/2.1"
CHECK = "ledger_charge_equals_recomputed_cost"


def micro_usd(x):
    """The meter's canonical quantization (Meter.since: round(x, 6)) as an integer number of micro-dollars."""
    return int(round(round(float(x), 6) * 1_000_000))


def charge_matches(row_charge, meter_total, cost):
    """The corrected comparison: the row's unrounded charge equals the recomputed cost exactly (as frozen), and the
    meter's six-decimal total equals the recomputed cost quantized the same way."""
    return cost is not None and abs(float(row_charge) - cost) < 1e-9 and micro_usd(meter_total) == micro_usd(cost)


def first_call_check_v2_1(meter, log, cap_usd, sealed, mark=0, seen0=0, name="first_call_checkpoint.json", **kw):
    inner = AH.first_call_check_v2(meter, log, cap_usd, sealed, mark, seen0, name, **kw)

    def check():
        out = inner()
        c = out["checks"]
        if CHECK in c:
            spent = meter.since(mark, kinds=[k for k in MT.KINDS if k != "simulator_run"])["api_usd"]
            cost, row = out.get("recomputed_cost_usd"), out["ledger_row"]
            frozen = c[CHECK]
            c[CHECK] = charge_matches(row["charged"]["api_usd"], spent, cost)
            out["quantized_comparison"] = {"checkpoint_version": VERSION, "frozen_v2_result": frozen, "row_charge_usd": row["charged"]["api_usd"], "meter_total_usd": spent,
                                           "recomputed_cost_usd": cost, "meter_total_micro_usd": micro_usd(spent), "recomputed_cost_micro_usd": None if cost is None else micro_usd(cost)}
            out["pass"] = all(c.values())
            (Path(log).parent / name).write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out
    return check
