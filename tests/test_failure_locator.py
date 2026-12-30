"""The failure locator (SCALE001-M10 turn 56): where is not why, one message is not proof, several causes stay open."""
import failure_locator as F

MSG = [(r"no plan", ("moving",)), (r"cannot see", ("seeing",)), (r"intact|done", ())]


def call(says, step=100, moved=0, end="abstain"):
    return {"step": step, "end": end, "says": says, "moved": moved}


def test_success_needs_no_diagnosis():
    assert F.locate({"success": True, "calls": [call("no plan")]}, MSG) is None


def test_one_message_is_only_a_hypothesis():
    d = F.locate({"calls": [call("no plan")]}, MSG)
    assert (d["status"], d["part"]) == ("hypothesis", "moving") and "check" in d["next"]


def test_several_parts_stay_open_whichever_failed_first():
    d = F.locate({"calls": [call("cannot see", 100), call("no plan", 300)]}, MSG)
    assert d["part"] is None and d["others"] == ["moving", "seeing"] and "cannot see" in d["where"]


def test_only_a_comparison_of_one_part_establishes():
    e = {"calls": [call("intact")], "refused": [400]}
    assert F.locate({**e, "compare": [{"changed": ["calling"], "success": True}]}, MSG)["status"] == "established"
    d = F.locate({"calls": [call("cannot see")], "compare": [{"changed": ["moving", "seeing"], "success": True}]}, MSG)
    assert d["status"] == "hypothesis"


def test_calls_spent_where_nothing_was_wrong():
    d = F.locate({"calls": [call("intact"), call("intact", 300)], "refused": [500]}, MSG)
    assert d["part"] == "calling"


def test_nothing_known_is_said_so_and_what_did_not_help_is_dropped():
    d = F.locate({"calls": [], "compare": [{"changed": ["calling"], "success": False}]}, MSG)
    assert d["status"] == "undetermined" and "calling" not in d["others"] and len(d["others"]) == 4 and d["target"] is None


def test_work_done_but_task_unfinished_is_shared():
    d = F.locate({"calls": [call("done", 100, 50, "completed")]}, MSG)
    assert d["part"] is None and d["others"] == ["policy", "together"]
