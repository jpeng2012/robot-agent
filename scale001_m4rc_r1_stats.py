#!/usr/bin/env python3
"""SCALE001-M4-RC-R1 statistical verification (pure Python; seeded; no data from any fresh pool).
  python3 scale001_m4rc_r1_stats.py <out.json>
1. EXACT re-computation of the primary-gate power reported in power.json (seeded Monte Carlo there): with one seed per
   scene, (gains, losses) of D vs B is multinomial(n; g, l, 1-g-l); power = sum of P(g, l) over the gate region.
2. Probability of passing the COMPLETE promotion gate (development G5 + G9 + G10 AND confirmation G5 + G9 + G10), seeded
   Monte Carlo over a per-scene (A, B, D) outcome model. Engineering / safety / continuation gates (G1-G4, G6-G8) are
   deterministic properties of the implementation and are assumed to pass here (stated, not estimated).
3. Sensitivity grid over the D-vs-B gain and loss rates, the A/B discordance and the intact-trigger action rate q.
Planning inputs (V1, consumed; planning only): A success 38/60; v3 acted at 0 of 45 intact VLA-release triggers;
intact VLA-release triggers per group 45/60."""
import json
import math
import random
import sys

DEV, CONF = {"n": 60, "alpha": 0.10, "min_net": 3}, {"n": 80, "alpha": 0.05, "min_net": 3}
P_A, INTACT_PER_GROUP = 38 / 60, 45 / 60


def p_sign(g, l):
    n = g + l
    return 1.0 if n == 0 else sum(math.comb(n, i) for i in range(g, n + 1)) / 2 ** n


def g9(g, l, st):
    return g - l >= st["min_net"] and p_sign(g, l) <= st["alpha"]


def exact_power(n, gain, loss, st):
    tot = 0.0
    for g in range(n + 1):
        for l in range(n - g + 1):
            if g9(g, l, st):
                tot += math.comb(n, g) * math.comb(n - g, l) * gain ** g * loss ** l * (1 - gain - loss) ** (n - g - l)
    return round(tot, 4)


def cp_upper(k, n, conf=0.95):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * m ** i * (1 - m) ** (n - i) for i in range(k + 1))
        lo, hi = (m, hi) if cdf > 1 - conf else (lo, m)
    return round(hi, 4)


def stage(rng, st, gain, loss, r, q, non_reg_net):
    gDB = lDB = gDA = lDA = n_int = n_act = 0
    p_b = P_A * (1 - r) + (1 - P_A) * r
    for _ in range(st["n"]):
        a = rng.random() < P_A
        b = (not a) if rng.random() < r else a
        if b:
            d = not (rng.random() < loss / p_b)
        else:
            d = rng.random() < gain / (1 - p_b)
        gDB += d and not b
        lDB += b and not d
        gDA += d and not a
        lDA += a and not d
        k = 1 if rng.random() < INTACT_PER_GROUP else 0                    # at most one intact external trigger per group (planning)
        n_int += k
        n_act += k and rng.random() < q
    g5 = n_int == 0 or n_act <= 0.10 * n_int
    return {"G5": g5, "G9": g9(gDB, lDB, st), "G10": (gDA - lDA) >= non_reg_net}


def complete(gain, loss, r, q, reps=20000, seed=0):
    rng = random.Random(seed)
    c = {"dev_G9": 0, "dev_all": 0, "conf_G9_given_dev": 0, "complete": 0}
    for _ in range(reps):
        d = stage(rng, DEV, gain, loss, r, q, 0)          # G10 dev: losses <= gains
        dev = d["G5"] and d["G9"] and d["G10"]
        c["dev_G9"] += d["G9"]
        c["dev_all"] += dev
        k = stage(rng, CONF, gain, loss, r, q, 0)         # G10 conf: net >= 0 (same as losses <= gains)
        conf = k["G5"] and k["G9"] and k["G10"]
        c["conf_G9_given_dev"] += dev and k["G9"]
        c["complete"] += dev and conf
    return {"P_dev_G9": round(c["dev_G9"] / reps, 3), "P_dev_all_modelled": round(c["dev_all"] / reps, 3), "P_complete_gate": round(c["complete"] / reps, 3)}


def main(dst):
    reported = json.load(open("docs/scale001/m4rc/power.json"))
    ver = []
    for row in reported["grid"]:
        if row["seeds_per_scene"] != 1:
            continue
        st = {"alpha": row["alpha"], "min_net": 3}
        ex = exact_power(row["scenes"], row["gain"], row["loss"], st)
        ver.append({**{k: row[k] for k in ("gain", "loss", "scenes", "alpha")}, "reported_mc": row["power"], "exact": ex, "abs_diff": round(abs(ex - row["power"]), 4)})
    grid = []
    for gain in (0.06, 0.08, 0.10, 0.12, 0.15):
        for loss in (0.0, 0.025, 0.05):
            for r in (0.0, 0.05):
                for q in (0.0, 0.03, 0.06):
                    grid.append({"gain_DvB": gain, "loss_DvB": loss, "AB_discordance": r, "q_intact_action": q, **complete(gain, loss, r, q)})
    out = {"id": "SCALE001-M4-RC-R1 statistical verification", "frozen_sizes": {"development": DEV, "confirmation": CONF},
           "primary_power_verification": {"method": "exact multinomial vs seeded Monte Carlo (power.json, 20000 reps)", "max_abs_diff": max(v["abs_diff"] for v in ver), "rows": ver},
           "primary_power_frozen_design": {f"gain {g} loss {l}": {"dev_60_a0.10": exact_power(60, g, l, DEV), "conf_80_a0.05": exact_power(80, g, l, CONF)}
                                           for g in (0.06, 0.08, 0.10, 0.12, 0.15) for l in (0.0, 0.025, 0.05)},
           "intact_action_rate_planning": {"v1_vla_release_intact_triggers": 45, "v1_acted": 0, "cp95_upper": cp_upper(0, 45),
                                           "note": "V1 is consumed and v3 saw only VLA-release triggers there through the frozen trigger; planning only"},
           "complete_gate_model": {"stages": "development (G5, G9 alpha 0.10 net>=3 on 60, G10 losses<=gains) AND confirmation (G5, G9 alpha 0.05 net>=3 on 80, G10 net>=0)",
                                   "per_scene": "A ~ Bernoulli(38/60); B = A flipped with probability r; D gains over B with overall rate g (only where B fails) and loses with overall rate l (only where B succeeds); one intact external trigger per group with probability 0.75, acted on with probability q",
                                   "not_modelled": "G1-G4, G6-G8 (engineering, isolation, safety, legitimacy, continuation, termination, timeout handling) assumed to pass; a failure there ends promotion regardless of power",
                                   "reps": 20000, "seed": 0, "grid": grid}}
    json.dump(out, open(dst, "w"), indent=1)
    print("max |exact - reported|", out["primary_power_verification"]["max_abs_diff"])
    for k, v in out["primary_power_frozen_design"].items():
        print(k, v)
    for g in grid:
        if g["AB_discordance"] == 0.0 and g["q_intact_action"] in (0.0, 0.06):
            print(g)


if __name__ == "__main__":
    main(sys.argv[1])
