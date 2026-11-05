import json
import zipfile

from sar.recover import restore_detector, restore_dir, save_dir


def _final(drive, tag):
    f = drive / "checkpoints" / "detector" / tag / "final"
    f.mkdir(parents=True)
    (f / "metrics.json").write_text("{}")
    (f / "oof.npz").write_bytes(b"x")


def test_restore_detector_from_drive_copies(tmp_path):
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    _final(drive, "r18_centre")
    _final(drive, "r18_soft")
    (drive / "checkpoints" / "detector" / "choice.json").write_text(json.dumps({"tag": "r18_soft"}))
    assert restore_detector(repo, drive, log=lambda *a: None) == "r18_soft"
    assert (repo / "results/detector/r18_centre/oof.npz").exists()
    assert restore_detector(repo, None) == "r18_soft"  # already local now


def test_restore_detector_from_zip_and_missing(tmp_path):
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    assert restore_detector(repo, drive) is None
    (drive / "results_sync").mkdir(parents=True)
    with zipfile.ZipFile(drive / "results_sync" / "results_03_20261104_1200.zip", "w") as z:
        z.writestr("results/detector/choice.json", json.dumps({"tag": "t"}))
        z.writestr("results/detector/t/oof.npz", "x")
        z.writestr("results/overview/other.json", "{}")
    assert restore_detector(repo, drive, log=lambda *a: None) == "t"
    assert not (repo / "results/overview").exists()


def test_restore_detector_when_only_choice_is_committed(tmp_path):
    # choice.json is in git but oof.npz is not: Drive copies must still be pulled in
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    (repo / "results/detector").mkdir(parents=True)
    (repo / "results/detector/choice.json").write_text(json.dumps({"tag": "r18_centre"}))
    _final(drive, "r18_centre")
    (drive / "checkpoints" / "detector" / "choice.json").write_text(json.dumps({"tag": "r18_centre"}))
    assert restore_detector(repo, drive, log=lambda *a: None) == "r18_centre"
    assert (repo / "results/detector/r18_centre/oof.npz").exists()


def test_save_and_restore_dir_roundtrip(tmp_path):
    local, cache = tmp_path / "local", tmp_path / "cache"
    (local / "a").mkdir(parents=True)
    (local / "a" / "x.json").write_text("1")
    save_dir(local, cache, log=lambda *a: None)
    (local / "a" / "x.json").unlink()
    (local / "a" / "y.json").write_text("keep")
    assert restore_dir(local, cache, log=lambda *a: None)
    assert (local / "a" / "x.json").read_text() == "1" and (local / "a" / "y.json").read_text() == "keep"
    assert not restore_dir(local, cache, log=lambda *a: None)  # nothing missing any more
    assert not restore_dir(local, tmp_path / "nope")
