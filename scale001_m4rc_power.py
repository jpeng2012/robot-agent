#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 power planning for the fresh restore_and_complete_stack/1 comparison (pure Python, seeded).
Planning inputs only (V1 is consumed development evidence and does not count toward any new gate).
  python3 scale001_m4rc_power.py <out.json>"""
import json
import math
import random
import sys

V1_PER_SCENE_GAIN = [2, 1, 1, 2, 1, 2] + [0] * 24          # V1 C-vs-B gains per scene (2 policy seeds per scene)


def icc_binary_k2(sums, k=2):
    n = len(sums)
    p = sum(sums) / (n * k)
    msb = k * sum((s / k - p) ** 2 for s in sums) / (n - 1)
    msw = sum(s * (1 - s / k) for s in sums) / (n * (k - 1))   # within-scene variance of the 0/1 outcomes
    return (msb - msw) / (msb + (k - 1) * msw) if msb + msw > 0 else 0.0


def p_sign(g, l):
    n = g + l
    return 1.0 if n == 0 else sum(math.comb(n, i) for i in range(g, n + 1)) / 2 ** n


def gate(g, l, alpha, min_net=3):
    return g - l >= min_net and p_sign(g, l) <= alpha


def beta_draw(rng, m, rho):
    if rho <= 0:
        return m
    a = m * (1 - rho) / rho
    b = (1 - m) * (1 - rho) / rho
    return rng.betavariate(a, b)


def power(n_scenes, seeds, gain, loss, alpha, rho=0.0, reps=20000, seed=0):
    rng = random.Random(seed)
    hit = 0
    for _ in range(reps):
        g = l = 0
        for _ in range(n_scenes):
            sg = beta_draw(rng, gain, rho) if seeds > 1 else gain        # scene-level propensity shared by its seeds
            for _ in range(seeds):
                u = rng.random()
                if u < sg:
                    g += 1
                elif u < sg + loss:
                    l += 1
        hit += gate(g, l, alpha)
    return round(hit / reps, 3)


if __name__ == "__main__":
    rho = icc_binary_k2(V1_PER_SCENE_GAIN)
    out = {"inputs": {"v1_gain_rate_C_vs_B": 0.15, "v1_loss_rate_C_vs_B": 0.0, "v1_seed_icc_of_gain": round(rho, 3),
                      "v1_actionable_first_trigger": "15/60", "v1_first_invocation_restore": "10/15", "v1_completion_after_restore_by_capability": "9/10",
                      "note": "V1 is consumed; used for planning only"},
           "gate": "net >= 3 and exact one-sided sign test p <= alpha", "grid": []}
    for gain in (0.08, 0.10, 0.15):
        for loss in (0.0, 0.025):
            for n, seeds in ((40, 1), (60, 1), (80, 1), (30, 2), (40, 2)):
                for alpha in (0.10, 0.05):
                    out["grid"].append({"gain": gain, "loss": loss, "scenes": n, "seeds_per_scene": seeds, "groups": n * seeds, "alpha": alpha,
                                        "power": power(n, seeds, gain, loss, alpha, rho if seeds > 1 else 0.0)})
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("ICC", round(rho, 3))
    for r in out["grid"]:
        print(r["gain"], r["loss"], r["scenes"], "x", r["seeds_per_scene"], "a", r["alpha"], "->", r["power"])
