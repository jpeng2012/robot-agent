"""artifact_store.py on a temporary tree with two fake external volumes: dry-run defaults, verified copies, explicit
approval before any local removal, restore, and reporting of offline and corrupted copies."""
import importlib
import json
import os

import pytest

PHRASE = "I approve removing verified local sources"
CK = "traces/v2/train/f999_run/checkpoints"


@pytest.fixture()
def A(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    files = {f"{CK}/000100/pretrained_model/model.safetensors": b"m" * 5000, f"{CK}/000100/training_state/optimizer_state.safetensors": b"o" * 7000,
             f"{CK}/000200/pretrained_model/model.safetensors": b"adopted" * 500, "traces/v2/f999/demos/a.npz": b"d" * 3000, "traces/per999/x.json": b"{}"}
    for p, b in files.items():
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(b)
    os.symlink("000200", root / CK / "last")
    (root / "docs/artifact_store").mkdir(parents=True)
    (root / "docs/artifact_store/policy.json").write_text(json.dumps({"migration_root": "traces/v2", "broad_references": [], "runtime_files": [], "checkpoint_roles": {},
                                                                     "explicit": {"T0": {f"{CK}/000200/pretrained_model": "adopted", f"{CK}/last": "link"}, "T1": {}, "T3": {}, "T2": {}}}))
    (root / "docs/v2_baseline_policy.json").write_text(json.dumps({"policy_baseline": {"path": f"{CK}/000200/pretrained_model", "files_sha256": {"model.safetensors": "0" * 64}}}))
    monkeypatch.setenv("ARTIFACT_STORE_ROOT", str(root))
    import artifact_store
    mod = importlib.reload(artifact_store)
    mounts = {"uuid-a": tmp_path / "vol_a", "uuid-b": tmp_path / "vol_b"}
    for m in mounts.values():
        m.mkdir()
    monkeypatch.setattr(mod, "mount_of_uuid", lambda u: str(mounts[u]) if u in mounts and mounts[u].exists() else None)
    mod.mounts, mod.files, mod.root = mounts, files, root
    mod.main(["volume-add", "--id", "vol-a", "--uuid", "uuid-a", "--role", "archive", "--execute"])
    mod.main(["volume-add", "--id", "vol-b", "--uuid", "uuid-b", "--role", "backup", "--execute"])
    mod.main(["register", "--jobs", "1"])
    return mod


def reg(A):
    return A.load_registry()


def test_tiers_follow_the_policy(A):
    r = reg(A)
    assert r[f"{CK}/000200/pretrained_model/model.safetensors"]["retention"] == "T0" and r[f"{CK}/last"]["artifact_type"] == "symlink"
    assert r[f"{CK}/000100/training_state/optimizer_state.safetensors"]["retention"] == "T3"
    assert r[f"{CK}/000100/pretrained_model/model.safetensors"]["retention"] == "T3"          # an intermediate checkpoint nothing names
    assert r["traces/v2/f999/demos/a.npz"]["retention"] == "T2" and r["traces/per999/x.json"]["retention"] == "T1"
    assert r["traces/v2/f999/demos/a.npz"]["experiment_id"] == "v2/f999" and r[f"{CK}/last"]["experiment_id"] == "v2/f999"


def test_a_recorded_hash_is_never_replaced_by_a_computed_one(A):
    rec = reg(A)[f"{CK}/000200/pretrained_model/model.safetensors"]
    assert rec["sha256"] == "0" * 64 and rec["local"]["status"] == "DIFFERS_FROM_RECORDED_HASH" and rec["hash_source"].startswith("recorded in docs/v2_baseline_policy.json")


def test_copy_is_a_dry_run_by_default_and_never_removes_the_source(A):
    A.main(["copy", "--volume", "vol-a", "--tiers", "T2,T3"])
    assert not (A.mounts["uuid-a"] / "robot-agent-artifacts/tree/traces").exists()
    A.main(["copy", "--volume", "vol-a", "--tiers", "T2,T3", "--execute"])
    dst = A.mounts["uuid-a"] / "robot-agent-artifacts/tree"
    assert (dst / "traces/v2/f999/demos/a.npz").read_bytes() == b"d" * 3000 and (A.root / "traces/v2/f999/demos/a.npz").exists()
    r = reg(A)["traces/v2/f999/demos/a.npz"]
    assert r["copies"] == [{"volume_id": "vol-a", "relative_path": "tree/traces/v2/f999/demos/a.npz", "status": "verified", "verified_utc": r["copies"][0]["verified_utc"]}] and r["storage_status"] == "local_and_external"
    assert not (dst / f"{CK}/000200").exists()                                                # T0 was not selected
    assert (A.mounts["uuid-a"] / "robot-agent-artifacts/registry.snapshot.jsonl").exists()


def test_release_needs_the_phrase_two_copies_for_t2_and_never_touches_t0(A, capsys):
    A.main(["copy", "--volume", "vol-a", "--execute"])
    for extra in ([], ["--execute"], ["--execute", "--approve", "yes"]):
        A.main(["release-local", "--prefix", "traces/v2", *extra])
        assert all((A.root / p).exists() for p in A.files)
    A.main(["release-local", "--prefix", "traces/v2", "--execute", "--approve", PHRASE])
    assert not (A.root / f"{CK}/000100/training_state/optimizer_state.safetensors").exists()   # T3 with one verified copy
    assert (A.root / "traces/v2/f999/demos/a.npz").exists()                                     # T2 with one copy: kept
    assert (A.root / f"{CK}/000200/pretrained_model/model.safetensors").exists()                # T0: kept
    A.main(["copy", "--volume", "vol-b", "--tiers", "T2", "--execute"])
    A.main(["release-local", "--prefix", "traces/v2", "--execute", "--approve", PHRASE])
    assert not (A.root / "traces/v2/f999/demos/a.npz").exists()
    assert reg(A)["traces/v2/f999/demos/a.npz"]["storage_status"] == "external_replicated"
    assert reg(A)[f"{CK}/000100/training_state/optimizer_state.safetensors"]["storage_status"] == "external_single_copy"
    out = A.resolve("traces/v2/f999/demos/a.npz")
    assert out["local"] is False and out["readable_at"].endswith("robot-agent-artifacts/tree/traces/v2/f999/demos/a.npz")


def test_restore_brings_back_identical_bytes_and_does_not_overwrite(A):
    A.main(["copy", "--volume", "vol-a", "--execute"])
    A.main(["copy", "--volume", "vol-b", "--execute"])
    A.main(["release-local", "--prefix", "traces/v2", "--execute", "--approve", PHRASE])
    p = "traces/v2/f999/demos/a.npz"
    A.main(["restore", "--volume", "vol-a", "--prefix", p])
    assert not (A.root / p).exists()                                                            # dry run
    A.main(["restore", "--volume", "vol-a", "--prefix", p, "--execute"])
    assert (A.root / p).read_bytes() == b"d" * 3000 and reg(A)[p]["storage_status"] == "local_and_external"
    q = f"{CK}/000100/pretrained_model/model.safetensors"
    A.main(["restore", "--volume", "vol-b", "--prefix", q, "--symlink", "--execute"])
    assert os.path.islink(A.root / q) and (A.root / q).read_bytes() == b"m" * 5000


def test_a_refused_release_when_the_external_copy_changed(A):
    A.main(["copy", "--volume", "vol-a", "--tiers", "T3", "--execute"])
    q = f"{CK}/000100/training_state/optimizer_state.safetensors"
    (A.mounts["uuid-a"] / "robot-agent-artifacts/tree" / q).write_bytes(b"x" * 7000)
    with pytest.raises(SystemExit):
        A.main(["release-local", "--prefix", "traces/v2", "--execute", "--approve", PHRASE])
    assert (A.root / q).exists() and reg(A)[q]["copies"][0]["status"] == "CORRUPTED"


def test_verify_and_status_report_corrupted_missing_and_offline(A, capsys):
    A.main(["copy", "--volume", "vol-a", "--execute"])
    A.main(["copy", "--volume", "vol-b", "--tiers", "T2", "--execute"])
    A.main(["release-local", "--prefix", "traces/v2", "--execute", "--approve", PHRASE])
    q, p = f"{CK}/000100/training_state/optimizer_state.safetensors", "traces/v2/f999/demos/a.npz"
    (A.mounts["uuid-a"] / "robot-agent-artifacts/tree" / p).write_bytes(b"z" * 3000)
    A.main(["verify", "--volume", "vol-a"])
    assert next(c for c in reg(A)[p]["copies"] if c["volume_id"] == "vol-a")["status"] == "CORRUPTED"
    capsys.readouterr()
    A.main(["status"])
    st = json.loads(capsys.readouterr().out)
    assert p in st["problems"]["corrupted_or_missing_copy"]["first"] and st["problems"]["single_copy_no_backup"]["count"] >= 2
    os.rename(A.mounts["uuid-a"], str(A.mounts["uuid-a"]) + "_unplugged")
    A.main(["status"])
    st = json.loads(capsys.readouterr().out)
    assert st["volumes"]["vol-a"]["online"] is False and q in st["problems"]["offline"]["first"]
    with pytest.raises(SystemExit):
        A.main(["copy", "--volume", "vol-a", "--execute"])


def test_links_are_copied_as_links(A):
    A.main(["copy", "--volume", "vol-a", "--prefix", f"{CK}/last", "--execute"])
    assert os.readlink(A.mounts["uuid-a"] / "robot-agent-artifacts/tree" / CK / "last") == "000200"


def test_repository_bundle_is_written_only_on_execute_and_verifies(A):
    import subprocess
    run = lambda *a: subprocess.run(["git", *a], cwd=A.root, check=True, capture_output=True)   # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@example.invalid", "-c", "user.name=t", "add", "docs")
    run("-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "records")
    A.main(["backup-repo", "--volume", "vol-b"])
    assert not (A.mounts["uuid-b"] / "robot-agent-artifacts/git").exists()
    A.main(["backup-repo", "--volume", "vol-b", "--execute"])
    b = list((A.mounts["uuid-b"] / "robot-agent-artifacts/git").glob("*.bundle"))
    assert len(b) == 1 and subprocess.run(["git", "bundle", "verify", str(b[0])], cwd=A.root, capture_output=True).returncode == 0


def test_a_volume_without_its_marker_is_refused(A):
    os.remove(A.mounts["uuid-a"] / "robot-agent-artifacts/VOLUME.json")
    with pytest.raises(SystemExit):
        A.main(["copy", "--volume", "vol-a", "--execute"])


def test_a_store_can_live_under_an_existing_subfolder_of_a_volume(A, tmp_path, monkeypatch):
    vol = tmp_path / "vol_c"
    (vol / "mine" / "other files").mkdir(parents=True)
    A.mounts["uuid-c"] = vol
    with pytest.raises(SystemExit):
        A.main(["volume-add", "--id", "vol-c", "--uuid", "uuid-c", "--role", "backup", "--subpath", "absent", "--execute"])      # the folder is not created for the user
    with pytest.raises(SystemExit):
        A.main(["volume-add", "--id", "vol-c", "--uuid", "uuid-c", "--role", "backup", "--subpath", "../outside", "--execute"])
    A.main(["volume-add", "--id", "vol-c", "--uuid", "uuid-c", "--role", "backup", "--subpath", "mine", "--execute"])
    A.main(["copy", "--volume", "vol-c", "--tiers", "T2", "--execute"])
    assert (vol / "mine/robot-agent-artifacts/tree/traces/v2/f999/demos/a.npz").read_bytes() == b"d" * 3000
    assert sorted(p.name for p in (vol / "mine").iterdir()) == ["other files", "robot-agent-artifacts"] and not (vol / "robot-agent-artifacts").exists()


def test_retiring_a_volume_removes_only_copies_that_exist_elsewhere(A):
    P2 = "I approve removing this store from the volume"
    A.main(["copy", "--volume", "vol-a", "--tiers", "T1,T2,T3", "--execute"])                 # not the fixture's file with a deliberately wrong recorded hash
    store = A.mounts["uuid-a"] / "robot-agent-artifacts"
    (store / "tree" / "not_mine.txt").write_text("someone else's file")
    A.main(["retire-volume", "--volume", "vol-a"])
    A.main(["retire-volume", "--volume", "vol-a", "--execute", "--approve", "yes"])
    assert (store / "tree/traces/v2/f999/demos/a.npz").exists()                                  # dry runs
    A.main(["retire-volume", "--volume", "vol-a", "--execute", "--approve", P2])                  # every artifact is still present locally
    assert not (store / "tree/traces").exists() and (store / "tree/not_mine.txt").read_text() == "someone else's file"
    assert all(not r["copies"] for r in reg(A).values()) and all((A.root / p).exists() for p in A.files)
    assert A.load_volumes()["vol-a"]["role"] == "retired"
    with pytest.raises(SystemExit):
        A.main(["copy", "--volume", "vol-a", "--execute"])                                       # a retired volume reads as offline


def test_retiring_refuses_when_it_would_destroy_the_last_copy(A):
    P2 = "I approve removing this store from the volume"
    A.main(["copy", "--volume", "vol-a", "--tiers", "T3", "--execute"])
    A.main(["release-local", "--prefix", "traces/v2", "--tiers", "T3", "--execute", "--approve", PHRASE])
    q = f"{CK}/000100/training_state/optimizer_state.safetensors"
    assert not (A.root / q).exists()
    with pytest.raises(SystemExit):
        A.main(["retire-volume", "--volume", "vol-a", "--execute", "--approve", P2])
    assert (A.mounts["uuid-a"] / "robot-agent-artifacts/tree" / q).exists()
