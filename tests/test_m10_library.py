"""The library after M7: version 4 as one stored file, its record, and who may run it (m10_library). CPU; no simulator, no model."""
import ast
import json

import pytest

import m7_capability_record as CR
import m7_library as LIB
import m7_library_access as ACC
import m7_library_execution as LX
import m10_library as ML
import scale001_m3_coder as M3

PID = "cap_90284a70d9c9"
CODE = f'_s = library("{PID}")\nclass RecoveryCapability(_s.RecoveryCapability):\n    pass\n'


@pytest.fixture(scope="module")
def lib():
    return ACC.Library(ML.load())


def grant(**kw):
    return {"authorized": True, "authorized_by": "user (test)", "scope": LX.SCOPE, "experiment": "x", "programs": {PID: ML.load()["records"][PID]["fields"]["implementation_sha256"]["value"]}, **kw}


def test_the_stored_file_is_the_two_sources_joined_and_changed_in_one_line(lib):
    text = (ML.ROOT / CR.value(lib.records[PID], "source_location")).read_text()
    assert text == ML.flat() and LX.asked_for(text) == [] and M3.static_check(text) == []
    assert text.startswith(ML.OLD.read_text().rstrip("\n"))
    tail = text[len(ML.OLD.read_text().rstrip("\n")) + 2:].splitlines()
    changed = [(a, b) for a, b in zip(ML.V4.read_text().splitlines(), tail) if a != b]
    assert len(changed) == 1 and changed[0][0] + "\n" == ML.ASK
    used = {n.args[0].value for n in ast.walk(ast.parse(ML.V4.read_text())) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_g"}
    assert used == set(ML.TAKEN)


def test_the_library_is_a_fresh_build_and_holds_all_m7_records_unchanged(lib):
    assert ML.products() == {n: (ML.OUT / n).read_text() for n in ("library.json", "index.json")}
    old = LIB.load()["records"]
    assert {k: lib.records[k] for k in old} == old and set(lib.records) - set(old) == {PID}


def test_it_is_experimental_everywhere_and_never_a_validated_or_runtime_program(lib):
    r = lib.records[PID]
    assert CR.validate(r) == [] and CR.states(r) == {} and CR.value(r, "promotion_status") == "none" and not CR.validated_anywhere(r)
    for p in ("candidate_composition", "runtime_execution"):
        assert PID not in lib.list(p, registry="docs/scale001/m3")["allowed"]
        with pytest.raises(ACC.Refused):
            lib.get(PID, p, registry="docs/scale001/m3")


@pytest.mark.parametrize("g", [None, {"authorized": False}, {"scope": "physical_robot"}, {"experiment": "y"}, {"programs": {}}, {"programs": {PID: "0" * 64}}])
def test_without_the_users_grant_for_this_file_and_experiment_nothing_runs(lib, g):
    with pytest.raises(LX.Refused):
        LX.compose(CODE, g if g is None else grant(**g), "x", M3.static_check, library=lib)


def test_with_a_grant_a_candidate_for_another_task_can_take_it_or_parts_of_it(lib):
    text, rec = LX.compose(CODE, grant(), "x", M3.static_check, library=lib)
    assert rec["programs"][0]["id"] == PID and "experimental" in rec["programs"][0]["status"] and rec["scope"] == LX.SCOPE and M3.static_check(text) == []
    parts = CR.value(lib.records[PID], "functional_interface")["callable_parts"]
    src = ast.parse(ML.flat())
    names = {n.name for n in ast.walk(src) if isinstance(n, ast.FunctionDef)}
    import re
    listed = set(re.findall(r"(\w+)\(", " ".join([*parts["functions"], *parts["methods (after reset)"]])))
    assert listed and listed <= names


def test_the_packaged_file_gave_the_same_chunks_as_the_file_scored_in_simulation():
    s = json.loads((ML.OUT / "same.json").read_text())
    assert s["files_sha256"]["packaged"] == ML.sha(ML.flat().encode()) and s["same"] == s["situations"] == 22
