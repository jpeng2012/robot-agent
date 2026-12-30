"""V2-F066: scenario splits, the takeover controller (expert labels from the state actually reached) and the analysis."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f028_skill as K  # noqa: E402
import v2_f066_study as S  # noqa: E402
import v2_f066_worker as W66  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------- splits
def test_training_development_and_heldout_scenes_do_not_overlap_and_fall_in_their_seed_ranges():
    lists = {(sp, o): S.seeds(sp, o) for sp, objs in (("train", S.TRAIN_OBJECTS), ("development", S.TRAIN_OBJECTS), ("heldout", S.ALL_OBJECTS)) for o in objs}
    flat = [s for v in lists.values() for s in v]
    assert len(flat) == len(set(flat)) == (S.N_TRAIN + S.N_DEV) * len(S.TRAIN_OBJECTS) + S.N_HELDOUT * len(S.ALL_OBJECTS)
    for (sp, _), v in lists.items():
        assert {W66.split_of(s) for s in v} == {sp}
    pilot = set(range(665000, 665012)) | set(range(665100, 665116))
    assert not pilot & set(flat)


def test_heldout_objects_are_never_collected_and_training_scenes_never_use_the_heldout_destination_zone():
    assert not set(S.TRAIN_OBJECTS) & set(S.HELDOUT_OBJECTS) and set(S.FAMILIAR_LOW) <= set(S.TRAIN_OBJECTS)
    with pytest.raises(AssertionError):
        S.seeds("train", "mustard")
    assert not any(W66.zone_of(s) for o in S.TRAIN_OBJECTS for s in S.seeds("train", o))
    z = [W66.zone_of(s) for s in S.seeds("heldout", "mustard")]
    assert sum(z) == len(z) // 2                                         # held-out scenes: half inside the zone no training destination uses
    assert S.N_TRAIN * len(S.TRAIN_OBJECTS) <= 400 and S.BUDGET_FRAMES <= 10000


def test_generalization_categories_separate_training_objects_from_unseen_geometries():
    assert S.category("cinnamon", False).startswith("1") and S.category("cinnamon", True).startswith("2")
    assert S.category("mustard", True).startswith("3") and S.category("turmeric_6", False).startswith("4") and S.category("cheese_5", False).startswith("5")


# --------------------------------------------------------------------------------------------------------------- takeover
def test_the_switch_point_depends_on_the_seed_only_and_falls_on_an_observation_refresh_step():
    pts = [W66.switch_point(s) for s in range(660000, 660400)]
    assert pts == [W66.switch_point(s) for s in range(660000, 660400)]
    assert {p[0] for p in pts} == {"reach_to_grasp", "place"} and all(p[1] % K.EXEC_CHUNK == 0 for p in pts)
    assert all(p[1] in (W66.SWITCH_A if p[0] == "reach_to_grasp" else W66.SWITCH_B) for p in pts)


class Sim:
    def cube(self):
        return np.zeros(3), np.eye(3)

    def grasping(self):
        return False


class Policy:
    """Stands in for the policy client: a chunk of EXEC_CHUNK actions per inference, marked by the inference index."""

    def __init__(self):
        self.queue, self.calls = [], 0

    def interrupt(self):
        self.queue = []

    def __call__(self, obs, t):
        if not self.queue:
            self.calls += 1
            self.queue = [np.full(12, -float(self.calls)) for _ in range(K.EXEC_CHUNK)]
        return self.queue.pop(0), "policy"


def law(obs, t):
    return np.full(12, float(obs["state"][0])), "align"                 # the expert answers the observation it is given


def obs(t, images=True):
    o = {"state": np.full(26, float(t), np.float32), "goal": np.zeros(24, np.float32), "sim_time": 0.05 * t}
    if images:
        o["images"] = {c: np.zeros((2, 2, 3), np.uint8) for c in K.CAMERAS}
    return o


def test_the_policy_acts_before_the_switch_and_the_expert_after_it_on_the_state_reached():
    pol = Policy()
    tk = W66.Takeover(Sim(), law, pol, at=20)
    acts = [tk(obs(t), t) for t in range(20 + W66.SEGMENT + 5)]
    assert all(lab == "policy" for _, lab in acts[:20]) and all(lab == "align" for _, lab in acts[20:])
    assert [float(a[0]) for a, _ in acts[:20]] == [-1.0] * 10 + [-2.0] * 10       # two inferences before the switch
    assert [float(a[0]) for a, _ in acts[20:]] == [float(t) for t in range(20, 20 + W66.SEGMENT + 5)]   # the expert's answer to each observation
    assert tk.reached and len(tk.rows) == W66.SEGMENT and [r["t"] for r in tk.rows] == list(range(20, 20 + W66.SEGMENT))
    assert all(float(r["action"][0]) == r["t"] == float(r["state"][0]) for r in tk.rows)      # row t: the observation before the expert's action t
    assert pol.calls == 3 and len(tk.policy_at_switch) == K.EXEC_CHUNK and tk.policy_at_switch[0][0] == -3.0 and pol.queue == []   # the policy's own answer at the switch: recorded, not executed
    assert [p["t"] for p in tk.prefix_expert] == [0, 10] and tk.prefix_expert[1]["expert"][0] == 10.0 and tk.prefix_expert[1]["policy"][0] == -2.0


def test_a_skill_that_is_not_the_switch_skill_runs_on_its_controller_and_records_nothing():
    pol = Policy()
    tk = W66.Takeover(Sim(), law, pol, at=None)
    assert [tk(obs(t), t)[1] for t in range(30)] == ["policy"] * 30 and tk.rows == [] and not tk.reached and tk.needs_images
    ex = W66.Takeover(Sim(), law, None, at=None)
    assert [ex(obs(t, images=False), t)[1] for t in range(30)] == ["align"] * 30 and ex.rows == [] and not ex.needs_images


def test_the_expert_prefix_switches_at_the_same_step_and_asks_for_images_only_while_recording():
    ex = W66.Takeover(Sim(), law, None, at=10)
    need = []
    for t in range(10 + W66.SEGMENT + 3):
        need.append(ex.needs_images)
        ex(obs(t, images=ex.needs_images), t)
    assert ex.reached and ex.policy_at_switch is None and [r["t"] for r in ex.rows] == list(range(10, 10 + W66.SEGMENT))
    assert all(need[:10 + W66.SEGMENT]) and not any(need[10 + W66.SEGMENT:])


# --------------------------------------------------------------------------------------------------------------- analysis
def test_the_paired_difference_resamples_scenes_and_keeps_the_trials_of_a_scene_together():
    a = {("o", s): [0, 0] for s in range(40)}
    c = {("o", s): [1, 1] if s < 20 else [0, 0] for s in range(40)}
    d = S.paired(c, a)
    assert d["scenes"] == 40 and d["difference_points"] == pytest.approx(50.0) and d["low"] > 30 and d["high"] < 70
    assert S.paired(a, a)["difference_points"] == 0.0 and S.paired(a, a)["low"] == S.paired(a, a)["high"] == 0.0
    assert S.paired({k: v for k, v in c.items() if k[1] < 10}, a)["scenes"] == 10       # only scenes present in both arms


def test_the_gate_thresholds_are_the_frozen_numbers():
    assert S.GATES["A"]["takeover_completion_from_policy_states_min"] == 0.90
    assert S.GATES["B"]["C_minus_A_min_points"] == S.GATES["C"]["C_minus_A_min_points"] == 5.0
    assert S.GATES["D"] == {"familiar_low_objects_C_minus_A_min_points": -3.0, "retention_sets_max_loss_episodes": 2, "monitor_stop_rate_C_minus_A_max_points": 2.0}
    assert S.GATES["E"]["C_minus_A_min_points_each_level"] == -5.0 and S.TRAINING["steps"] == 5000 and S.CHECKPOINTS == [1250, 2500, 3750, 5000]
