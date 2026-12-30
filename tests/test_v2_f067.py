"""V2-F067: the replication's runs, its statistics over scenes and training seeds, the classification and the selection."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

import v2_f066_study as S  # noqa: E402
import v2_f067_study as F  # noqa: E402


# ------------------------------------------------------------------------------------------------------------------ runs
def test_f066_runs_are_seed_1_and_the_new_runs_use_two_other_seeds_and_their_own_directories():
    assert F.SEEDS == {1: 1000, 2: 2000, 3: 3000} and S.TRAINING["seed"] == F.SEEDS[1]
    assert F.RUN["B1"] == S.RUN["B"] and F.RUN["C1"] == S.RUN["C"]
    assert len(set(F.RUN.values())) == 6 and all("f067" in F.RUN[r] and str(F.SEEDS[int(r[1:])]) in F.RUN[r] for r in F.NEW)
    assert sorted(F.NEW) == ["B2", "B3", "C2", "C3"] and F.OF == {"B": ["B1", "B2", "B3"], "C": ["C1", "C2", "C3"]}
    assert F.SOURCE["A"] == (S.TRACES, "A") and F.SOURCE["B1"] == (S.TRACES, "B") and F.SOURCE["C3"] == (F.TRACES, "C3")


def test_the_groups_separate_mustard_bottles_and_never_collected_geometries():
    g = F.GROUPS
    assert g["mustard bottles"]("mustard_10", False) and not g["all except mustard bottles"]("mustard_6", True) and g["all except mustard bottles"]("cinnamon", True)
    assert g["never-collected geometries"]("turmeric_6", False) and not g["never-collected geometries"]("cinnamon", True) and not g["never-collected geometries"]("cheese_5", False)
    assert not g["never-collected geometries except mustard bottles"]("mustard", False) and g["never-collected geometries except mustard bottles"]("honey_1", False)
    assert set(F.MUSTARD) <= set(S.ALL_OBJECTS) and set(F.TALL) <= set(S.ALL_OBJECTS) and not set(F.TALL) & set(S.FAMILIAR_LOW)


# ------------------------------------------------------------------------------------------------------------ statistics
def test_the_clustered_difference_is_the_seed_mean_per_scene_resampled_over_scenes():
    x = np.zeros((3, 40))
    x[:, :20] = 1.0
    y = np.zeros((3, 40))
    d = F.clustered(x, y)
    assert d["scenes"] == 40 and d["difference_points"] == pytest.approx(50.0) and 30 < d["low"] < 50 < d["high"] < 70
    assert F.clustered(x, x)["low"] == F.clustered(x, x)["high"] == 0.0
    a = F.clustered(x, y[:1])                                           # one frozen policy against three seeds
    assert a["difference_points"] == pytest.approx(50.0)


def test_seed_variation_widens_the_combined_interval_but_not_the_scene_clustered_one():
    r = np.random.default_rng(0)
    base = (r.random(200) < 0.9).astype(float)
    same = np.stack([base, base, base])
    spread = np.stack([base, base * (r.random(200) < 0.85), np.ones(200)])   # seeds of one method that differ a lot
    c_same, c_spread = F.combined(same, same), F.combined(spread, same)
    assert c_same["low"] == c_same["high"] == 0.0
    assert c_spread["high"] - c_spread["low"] > F.clustered(spread, same)["high"] - F.clustered(spread, same)["low"]


def test_the_seed_level_comparison_keeps_the_seeds_apart():
    x = np.array([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0]], float)
    y = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0]], float)
    s = F.seed_level(x, y)
    assert s["x_seed_percent"] == [75.0, 100.0, 50.0] and s["y_seed_percent"] == [25.0, 0.0, 50.0]
    assert s["pairs"] == 9 and s["pairs_x_above_y"] == 8 and not s["every_x_above_every_y"]
    assert s["difference_points"] == pytest.approx(50.0) and s["welch_low"] < 50 < s["welch_high"] and s["welch_df"] == pytest.approx(4.0)
    assert F.seed_level(x[:2], y[:2])["every_x_above_every_y"]


# -------------------------------------------------------------------------------------------------------- classification
def groups(d, low, high, clow, chigh, every_x=False, every_y=False, other=None):
    g = {"clustered": {"difference_points": d, "low": low, "high": high}, "combined": {"low": clow, "high": chigh}, "seeds": {"every_x_above_every_y": every_x, "every_y_above_every_x": every_y}}
    o = other or g
    return {"all held-out scenes": g, "never-collected geometries": o, "all except mustard bottles": o}


def test_a_c_advantage_needs_size_both_intervals_every_seed_and_the_groups_beyond_mustard():
    ok = {"B": True, "C": True}
    assert F.classify(groups(3.0, 1.0, 5.0, 0.5, 5.5, every_x=True), ok) == "A"
    assert F.classify(groups(3.0, 1.0, 5.0, 0.5, 5.5, every_x=False), ok) == "B"           # a seed of B reaches a seed of C
    assert F.classify(groups(3.0, 1.0, 5.0, -0.5, 5.5, every_x=True), ok) == "B"           # the combined interval covers zero
    assert F.classify(groups(1.5, 0.5, 2.5, 0.2, 2.8, every_x=True), ok) == "B"            # below the size threshold
    mustard_only = {"clustered": {"difference_points": 0.4, "low": -1.0, "high": 1.8}}
    assert F.classify(groups(3.0, 1.0, 5.0, 0.5, 5.5, every_x=True, other=mustard_only), ok) == "B"


def test_a_b_advantage_is_the_mirror_and_everything_else_is_comparable_or_inconclusive():
    ok = {"B": True, "C": True}
    assert F.classify(groups(-3.0, -5.0, -1.0, -5.5, -0.5, every_y=True), ok) == "C"
    assert F.classify(groups(0.4, -1.5, 2.2, -2.0, 2.9), ok) == "B"
    assert F.classify(groups(4.0, 1.0, 7.0, -1.0, 9.0), ok) == "D"                          # a large difference that the seeds do not support
    assert F.classify(groups(0.4, -1.5, 2.2, -2.0, 2.9), {"B": True, "C": False}) == "D"   # one method does not improve over F038


def test_the_selection_prefers_the_simpler_method_unless_corrections_have_a_reproducible_advantage():
    both = {"B": True, "C": True}
    assert [F.select(c, both) for c in "ABCD"] == ["C", "B", "B", "B"]
    assert F.select("A", {"B": True, "C": False}) == "B" and F.select("B", {"B": False, "C": True}) == "C"
    assert F.select("B", {"B": False, "C": False}) is None


def test_the_method_checkpoint_is_chosen_on_development_scenes_with_ties_to_the_lowest_seed():
    run = lambda c: {"chosen_step": 5000, "development": {"5000": {"complete": c, "valid": 92}}, "checkpoint": f"ck{c}", "model_sha256": "x"}      # noqa: E731
    assert F.method_checkpoint({"B1": run(90), "B2": run(90), "B3": run(89)})["run"] == "B1"
    m = F.method_checkpoint({"C1": run(88), "C2": run(90), "C3": run(90)})
    assert m["run"] == "C2" and m["training_seed"] == 2000 and m["development_rate"]["C1"] == pytest.approx(88 / 92)


def test_the_gate_thresholds_are_the_frozen_numbers():
    G = F.GATES
    assert G["B held-out improvement"]["each_seed_minus_A_min_points"] == S.GATES["B"]["C_minus_A_min_points"] == 5.0 and G["B held-out improvement"]["seed_mean_minus_A_min_points"] == 10.0
    assert G["C generalization"]["each_seed_minus_A_on_never_collected_geometries_min_points"] == S.GATES["C"]["C_minus_A_min_points"]
    d = G["D safety and retention"]
    assert (d["familiar_low_objects_minus_A_min_points"], d["retention_sets_max_loss_episodes"], d["monitor_stop_rate_minus_A_max_points"]) == tuple(S.GATES["D"].values())
    assert d["kitchen_contact_plus_joint_margin_stops_max_percent_of_episodes"] == 2.0 and d["object_drop_rate_minus_A_max_points"] == 2.0
    assert G["E end-to-end compatibility"]["each_seed_minus_A_min_points_each_level"] == S.GATES["E"]["C_minus_A_min_points_each_level"]
    assert G["A training reproducibility"]["steps"] == S.TRAINING["steps"] and F.CLASSIFY["advantage"]["seed_mean_difference_min_points"] == 2.0
