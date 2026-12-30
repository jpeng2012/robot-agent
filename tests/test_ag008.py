"""AG008: wiring of the third task family (no model call, no simulator)."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ACTIONS = [{"skill": "grasp_hook", "object_types": ["kin_robot", "hook"], "params": {"low": [0.0], "high": [1.0]}},
           {"skill": "prehook", "object_types": ["kin_robot", "hook", "target_block"], "params": {"low": [1.0472, -0.05, -0.05], "high": [2.0944, 0.0, 0.0]}},
           {"skill": "hookdown", "object_types": ["kin_robot"], "params": {"low": [0.0], "high": [1.0]}}]


def obs(held, on_goal=False):
    return {"family": "hook", "objects": {"robot": {"type": "kin_robot"}, "hook": {"type": "hook", "held": held}, "target_block": {"type": "target_block", "on_goal": on_goal}}}


def test_retry_baseline_emits_only_well_formed_actions():
    import ag006_agent as G6
    ns = {}
    exec(compile((ROOT / "ag008_retry_program.py").read_text(), "retry", "exec"), ns)
    p = ns["SkillApproach"]()
    p.reset(obs(0.0))
    held = 0.0
    for k in range(40):                                  # the hook is taken at the third decision and kept
        a = p.act(obs(held), None)
        assert G6.check_skill_action(a, obs(held), ACTIONS) is None, a
        held = 1.0 if k >= 2 else 0.0
    assert p.act(obs(1.0, True), None).get("stop")


def test_declared_bound_as_rounded_is_what_the_check_uses():
    import ag006_agent as G6
    a = {"skill": "prehook", "objects": ["robot", "hook", "target_block"], "params": [math.pi / 3, 0.0, 0.0]}
    assert G6.check_skill_action(a, obs(1.0), ACTIONS) is not None          # pi/3 lies just below the rounded bound 1.0472
    a["params"][0] = 1.05
    assert G6.check_skill_action(a, obs(1.0), ACTIONS) is None


def test_hook_family_is_set_and_cost_is_booked_to_ag008(tmp_path):
    import ag006_budget
    import ag008_stream as S8
    assert S8.C6.FAMILY == "hook" and "hook" in S8.G6.FAMILY and S8.G6.FAMILY["hook"]["done"]({"on_goal": True})
    assert len(S8.C6.VALIDATION) == 50 and all(9070 <= s <= 9099 for _, s in S8.C6.VALIDATION)
    ledger = tmp_path / "ledger.json"
    S8.record_cost(ledger, "AG006 on-demand autonomous synthesis (memory)", 1.5, "run", {"usage": {}, "turns": 1, "end": "x"})
    assert ag006_budget.status(ledger)["by_experiment"] == {"AG008": 1.5}
