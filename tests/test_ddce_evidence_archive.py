"""The DDCE evidence archive tool (docs/scale001/m10/ddce/archive): integrity and the refusal of a copy that is not on a second physical disk."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/scale001/m10/ddce/archive"))
import evidence_archive as E  # noqa: E402

NVME = {"source": "/dev/nvme0n1p2[/@home]", "fstype": "btrfs", "target": "/home", "label": None, "disks": ["nvme0n1"], "transport": ["nvme"], "model": ["x"]}
SSD = {"source": "/dev/sda1", "fstype": "ext4", "target": "/run/media/u/Backup", "label": "Backup", "disks": ["sda"], "transport": ["usb"], "model": ["y"], "mark": True}


@pytest.fixture
def made(tmp_path):
    src = tmp_path / "out"
    (src / "run/sub").mkdir(parents=True)
    (src / "run/a.jsonl").write_text("1\n")
    (src / "run/sub/b.npz").write_bytes(bytes(range(256)) * 50)
    (src / "run/link").symlink_to("a.jsonl")
    (src / "x.log").write_text("log")
    assert E.build(src, tmp_path / "arc")
    return src, tmp_path / "arc"


def test_build_verifies_and_the_source_is_untouched(made):
    src, arc = made
    assert E.source(src, arc) and (src / "run/link").is_symlink()
    with pytest.raises(SystemExit):
        E.build(src, arc)                                               # never overwritten


def test_any_change_is_found(made):
    src, arc = made
    f = arc / "run.tar.zst"
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 1
    f.write_bytes(bytes(b))
    assert not E.verify(arc)
    (src / "run/a.jsonl").write_text("2\n")
    assert not E.source(src, arc)


def test_a_missing_or_added_file_is_found(made):
    _, arc = made
    (arc / "extra").write_text("")
    assert not E.verify(arc)
    (arc / "extra").unlink()
    (arc / "x.log.tar.zst").unlink()
    assert not E.verify(arc)


def test_the_destination_must_be_the_migration_ssd_on_another_disk():
    assert E.why_not(NVME, SSD) == []
    bind = {**NVME, "source": "/dev/nvme0n1p2[/@home/jonathan/Backup_mirror]", "target": "/media/jonathan/Backup", "mark": True}
    assert any("same physical disk" in w for w in E.why_not(NVME, bind))
    for k, v in (("transport", ["nvme"]), ("fstype", "btrfs"), ("label", "Other"), ("mark", False), ("disks", [])):
        assert E.why_not(NVME, {**SSD, k: v})


def test_copy_refuses_before_writing_and_verifies_after(made, tmp_path):
    _, arc = made
    dst = tmp_path / "ssd/ddce"
    with pytest.raises(SystemExit):
        E.copy(arc, dst, probe=lambda p: dict(NVME))
    assert not dst.exists()
    (tmp_path / E.SSD_MARK).mkdir()
    assert E.copy(arc, dst, probe=lambda p: dict(NVME) if Path(p) == arc.resolve() else {**SSD, "target": str(tmp_path)})
    assert E.verify(dst)


def test_the_present_backup_folder_is_a_bind_mount_and_is_refused():
    p = Path("/media/jonathan/Backup")
    if not p.is_dir():
        pytest.skip("not on this machine")
    a, b = E.device(Path(__file__).resolve()), E.device(p)
    if set(a["disks"]) == set(b["disks"]):
        assert E.why_not(a, {**b, "mark": True})
