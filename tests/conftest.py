"""Shared fixtures. c1_certified: the SCALE001-M10 C1 tests that run the CURRENT host and supervisor on CPU stand-ins need
them to be an approved deployable host; since turn 20 E that takes an accepted compatibility certificate, which only the
user can issue. The fixture writes a test-only certificate to a temporary path; the real path is never touched."""
import json
import os
import pathlib

import pytest

# Public copy: tests listed in not_runnable_here.txt are skipped (the file says why). RUN_ALL_TESTS=1 tries them.
_LISTED = set() if os.environ.get("RUN_ALL_TESTS") else {
    ln for ln in (pathlib.Path(__file__).parent / "not_runnable_here.txt").read_text().splitlines() if ln.startswith("tests/")}
collect_ignore = [ln.removeprefix("tests/") for ln in _LISTED if "::" not in ln]


def pytest_collection_modifyitems(items):
    for item in items:
        if item.nodeid in _LISTED:
            item.add_marker(pytest.mark.skip(reason="cannot run in the public copy, see tests/not_runnable_here.txt"))


@pytest.fixture
def c1_certified(monkeypatch, tmp_path):
    import m10_c1 as C
    f = tmp_path / "_c1_test_certificate.json"
    f.write_text(json.dumps({**C.certificate_fields(), "accepted": True, "accepted_by": "user (cpu test stand-in)"}))
    monkeypatch.setattr(C, "CERT", f)
    return f
