#!/usr/bin/env python3
"""SCALE001-M8-R0: parent selection for the outer loop. The selection functions are GEPA's, copied unmodified.

UPSTREAM  gepa-ai/gepa v0.1.4 @ ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309, src/gepa/gepa_utils.py
          (sha256 of the upstream file: 6b9d546d9b8c7e6dd3fb17807f50ba2dcd2108f6232beb456f8951820ba3fa16)
          functions idxmax, remove_dominated_programs, select_program_candidate_from_pareto_front, between the
          BEGIN / END markers below, byte for byte (tests/test_scale001_m8.py checks their hash).
LICENCE   MIT. Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors. The full notice is kept in
          docs/scale001/m8/licences/GEPA-LICENSE as the licence requires.
NOT USED  the gepa package is not installed and nothing else of it is imported: GEPAState, the reflective proposer,
          the engine and its 3-example minibatch acceptance are not part of this file.

ADAPTATION (ours, below the END marker)
  frontier(evals)     the mapping GEPA's state keeps as program_at_pareto_front_valset (per evaluation instance, the
                      set of candidates holding the best score; ties share the front, as in
                      GEPAState._update_pareto_front_for_val_id) plus, as in GEPA's "hybrid" frontier type, one front
                      per named objective (program_at_pareto_front_objectives). It is recomputed from the archive on
                      every call instead of being updated incrementally.
  eligible(evals)     HARD REQUIREMENTS, not objectives: a candidate whose trusted evaluation does not state safety,
                      engineering integrity and information boundary as passed never enters a front, so it can never
                      be selected as a parent and no score can buy it back.
  select_parent       GEPA's sampler over that mapping with a seeded random.Random.
  best                GEPA's CurrentBestCandidateSelector (idxmax of the aggregate), for comparison only.
Candidates are addressed by integer index in archive order, as in GEPA (sets of small integers iterate in a fixed
order, which keeps the seeded choice reproducible)."""
import random
from typing import Any, Mapping

HARD = ("safety", "engineering_integrity", "information_boundary")
OBJECTIVES = {"acquisition_success": "max", "capability_quality": "max", "reliability": "max", "api_usd": "min", "gpu_h": "min", "human_interventions": "min"}

# ---- BEGIN gepa-ai/gepa @ ce5b0d6e src/gepa/gepa_utils.py (unmodified) ----
def idxmax(lst: list[float]) -> int:
    """Return the index of the maximum value in a list."""
    max_val = max(lst)
    return lst.index(max_val)


def remove_dominated_programs(program_at_pareto_front_valset, scores=None):
    program_fronts = {}
    remaining_counts = {}
    for key, front in program_at_pareto_front_valset.items():
        remaining_counts[key] = len(front)
        for p in front:
            program_fronts.setdefault(p, []).append(key)

    dominated = set()
    programs = list(program_fronts)

    if scores is None:
        scores = dict.fromkeys(programs, 1)

    programs = sorted(programs, key=lambda x: scores[x], reverse=False)

    # A program is removable while every front it covers has another survivor.
    # Once it is the sole survivor of a front, later removals cannot make it
    # removable again, so a single pass preserves the repeated-scan policy.
    for y in programs:
        fronts = program_fronts[y]
        if all(remaining_counts[key] > 1 for key in fronts):
            dominated.add(y)
            for key in fronts:
                remaining_counts[key] -= 1

    dominators = {p for p in programs if p not in dominated}
    for front in program_at_pareto_front_valset.values():
        if not front:
            continue
        assert any(p in front for p in dominators)

    new_program_at_pareto_front_valset = {
        val_id: {prog_idx for prog_idx in front if prog_idx in dominators}
        for val_id, front in program_at_pareto_front_valset.items()
    }
    for val_id, front_new in new_program_at_pareto_front_valset.items():
        assert front_new.issubset(program_at_pareto_front_valset[val_id])

    return new_program_at_pareto_front_valset


def select_program_candidate_from_pareto_front(
    pareto_front_programs: Mapping[Any, set[int]],
    train_val_weighted_agg_scores_for_all_programs: list[float],
    rng: random.Random,
) -> int:
    train_val_pareto_front_programs = pareto_front_programs
    new_program_at_pareto_front_valset = remove_dominated_programs(
        train_val_pareto_front_programs, scores=train_val_weighted_agg_scores_for_all_programs
    )
    program_frequency_in_validation_pareto_front = {}
    for testcase_pareto_front in new_program_at_pareto_front_valset.values():
        for prog_idx in testcase_pareto_front:
            if prog_idx not in program_frequency_in_validation_pareto_front:
                program_frequency_in_validation_pareto_front[prog_idx] = 0
            program_frequency_in_validation_pareto_front[prog_idx] += 1

    sampling_list = [
        prog_idx for prog_idx, freq in program_frequency_in_validation_pareto_front.items() for _ in range(freq)
    ]

    # TODO: Determine if we need this fallback
    # if not sampling_list:
    #     # No Pareto programs survived; fall back to the globally highest-scoring program.
    #     return idxmax(train_val_weighted_agg_scores_for_all_programs)
    assert len(sampling_list) > 0

    curr_prog_id = rng.choice(sampling_list)
    return curr_prog_id


# ---- END gepa-ai/gepa ----


def eligible(evals):
    """Indices of candidates whose trusted evaluation passes every hard requirement. Missing means not passed."""
    return [i for i, e in enumerate(evals) if e is not None and all(e.get("eligibility", {}).get(k) is True for k in HARD)]


def aggregate(e):
    s = e["instances"]
    return sum(s.values()) / len(s) if s else 0.0


def frontier(evals, objectives=None):
    """{key: set of candidate indices}. Keys: ("instance", id) and ("objective", name). Ineligible candidates are absent."""
    objectives = {} if objectives is None else objectives
    if any(k not in OBJECTIVES or objectives[k] != OBJECTIVES[k] for k in objectives):
        raise ValueError(f"objectives must come from {OBJECTIVES}")
    best, front = {}, {}
    for i in eligible(evals):
        scores = {("instance", k): v for k, v in evals[i]["instances"].items()}
        scores.update({("objective", k): (v if objectives[k] == "max" else -v) for k, v in evals[i].get("objectives", {}).items() if k in objectives and isinstance(v, (int, float))})
        for key, v in scores.items():
            if key not in best or v > best[key]:
                best[key], front[key] = v, {i}
            elif v == best[key]:
                front[key].add(i)
    return front


def select_parent(evals, seed, objectives=None):
    """Index of the next parent, or None when no candidate is eligible. Deterministic for a given archive and seed."""
    front = frontier(evals, objectives)
    if not front:
        return None
    agg = [aggregate(e) if e is not None else float("-inf") for e in evals]
    return select_program_candidate_from_pareto_front(front, agg, random.Random(seed))


def pool(evals, objectives=None):
    """The candidates GEPA's sampler can return, with their sampling weight (number of fronts kept after pruning)."""
    front = frontier(evals, objectives)
    if not front:
        return {}
    agg = [aggregate(e) if e is not None else float("-inf") for e in evals]
    kept = remove_dominated_programs(front, scores={i: agg[i] for s in front.values() for i in s})
    out = {}
    for s in kept.values():
        for i in s:
            out[i] = out.get(i, 0) + 1
    return dict(sorted(out.items()))


def best(evals):
    ok = eligible(evals)
    return None if not ok else ok[idxmax([aggregate(evals[i]) for i in ok])]
