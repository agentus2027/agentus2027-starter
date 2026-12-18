"""download_data.py / check_data.py on a tiny fake release."""
import json
import zipfile

import pytest

import check_data
import download_data as dd
import fakepkg


def _archives(tmp_path, dirty=False):
    """train + val_inputs archives as the organisers would publish them (dirty: with held-out extras)."""
    src = tmp_path / "src"
    fakepkg.make_train(src / "tr")
    fakepkg.make_val_inputs(src / "vi", dirty=dirty)
    if dirty:
        fakepkg.make_heldout(src / "vi")
    adir = tmp_path / "archives"
    shas = {"train": fakepkg.zip_dir(src / "tr", adir / "agentus2027_train.zip"),
            "val_inputs": fakepkg.zip_dir(src / "vi", adir / "agentus2027_val_inputs.zip")}
    return adir, shas


def _run(tmp_path, adir, shas, *extra):
    cfg = fakepkg.make_config(tmp_path / "packages.json", shas)
    return dd.main(["--config", str(cfg), "--data", str(tmp_path / "data"),
                    "--downloads", str(tmp_path / "dl"), "--archive-dir", str(adir), *extra])


def _files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_clean_release_installs_train_and_val_inputs(tmp_path):
    adir, shas = _archives(tmp_path)
    assert _run(tmp_path, adir, shas) == 0
    data = tmp_path / "data"
    assert sorted(p.name for p in data.iterdir()) == ["DOWNLOAD_LOG.json", "official_splits.json", "train",
                                                      "val_inputs"]
    assert "annotations/seg_toy/case_000001.png" in _files(data / "train")
    assert "gt_reports/seg_toy.jsonl" in _files(data / "train")
    rec = json.loads((data / "train" / "instructions.jsonl").read_text().splitlines()[0])
    assert rec["gold_task_id"] == "seg_toy" and rec["input"]["pixel_spacing_mm"] == 0.1  # routing labels kept
    splits = json.loads((data / "official_splits.json").read_text())
    assert splits["train"]["case_ids"] == ["case_000001"]
    assert splits["val"]["request_ids"] == ["val_000000", "val_000001"]
    log = json.loads((data / "DOWNLOAD_LOG.json").read_text())
    assert log["train"]["clean"] and log["val_inputs"]["clean"]
    assert check_data.check(data, checksums=True) == []
    assert (adir / "agentus2027_train.zip").exists()  # user's own archives are not deleted
    assert not list((tmp_path / "dl").glob("_staging_*"))


def test_heldout_and_label_files_are_deleted(tmp_path):
    adir, shas = _archives(tmp_path, dirty=True)
    assert _run(tmp_path, adir, shas) == 0
    data = tmp_path / "data"
    files = _files(data)
    for bad in ("test", "reference", "hidden", "gold", "annotations", "gt_reports", "manifests", "mask_",
                ".DS_Store", "__MACOSX", "img_000020"):
        assert not [f for f in files if f.startswith("val_inputs/") and bad in f], bad
    assert sorted(p.name for p in data.iterdir()) == ["DOWNLOAD_LOG.json", "official_splits.json", "train",
                                                      "val_inputs"]
    assert _files(data / "val_inputs") == ["CHECKSUMS.sha256", "README.md", "images/img_000010.png",
                                           "inputs_meta.csv", "requests.jsonl", "tasks.json",
                                           "videos/vid_000011.npz"]
    for line in (data / "val_inputs" / "requests.jsonl").read_text().splitlines():
        rec = json.loads(line)
        assert set(rec) <= {"request_id", "instruction", "input"}
        assert set(rec["input"]) <= {"path", "modality", "pixel_spacing_mm", "frame_ids"}
    assert (data / "val_inputs" / "inputs_meta.csv").read_text().splitlines()[0] == \
        "input_path,input_kind,pixel_spacing_mm"
    log = json.loads((data / "DOWNLOAD_LOG.json").read_text())["val_inputs"]
    assert not log["clean"]
    assert {"test/images", "val/images", "hidden/reference_val", "reference_test/gold_routes.jsonl"} <= \
        set(log["discarded_packages"])
    # CHECKSUMS rewritten for what was kept (requests.jsonl re-hashed)
    assert check_data.check(data, checksums=True) == []


def test_downloaded_archive_is_verified_and_removed(tmp_path):
    adir, shas = _archives(tmp_path)
    urls = {k: (adir / f"agentus2027_{k}.zip").resolve().as_uri() for k in ("train", "val_inputs")}
    cfg = fakepkg.make_config(tmp_path / "packages.json", shas, urls)
    rc = dd.main(["--config", str(cfg), "--data", str(tmp_path / "data"), "--downloads", str(tmp_path / "dl")])
    assert rc == 0
    assert not list((tmp_path / "dl").glob("*.zip"))  # downloaded archives deleted by default
    assert check_data.check(tmp_path / "data") == []


def test_sha_mismatch_refused(tmp_path, capsys):
    adir, shas = _archives(tmp_path)
    shas["train"] = "0" * 64
    assert _run(tmp_path, adir, shas) == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (tmp_path / "data" / "train").exists()


def test_unpinned_sha_needs_explicit_flag(tmp_path, capsys):
    adir, _ = _archives(tmp_path)
    assert _run(tmp_path, adir, {}) == 2
    assert "no SHA-256 configured" in capsys.readouterr().err
    assert _run(tmp_path, adir, {}, "--allow-unpinned") == 0


def test_placeholder_url_explains_manual_route(tmp_path, capsys):
    cfg = fakepkg.make_config(tmp_path / "packages.json", {})
    assert dd.main(["--config", str(cfg), "--data", str(tmp_path / "data"), "--downloads", str(tmp_path / "dl")]) == 2
    assert "--archive-dir" in capsys.readouterr().err


def test_only_participant_packages_can_be_requested(tmp_path, capsys):
    adir, shas = _archives(tmp_path)
    assert _run(tmp_path, adir, shas, "--packages", "test") == 2
    assert _run(tmp_path, adir, shas, "--packages", "reference_val") == 2


def test_corrupt_package_member_refused(tmp_path, capsys):
    src = tmp_path / "src"
    t = fakepkg.make_train(src)
    (t / "images" / "img_000001.png").write_bytes(b"tampered")  # CHECKSUMS no longer match
    adir = tmp_path / "archives"
    sha = fakepkg.zip_dir(src, adir / "agentus2027_train.zip")
    assert _run(tmp_path, adir, {"train": sha}, "--packages", "train") == 2
    assert "CHECKSUMS.sha256 failed" in capsys.readouterr().err


def test_zip_slip_refused(tmp_path):
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(dd.DataError):
        dd.safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_extract_and_checksum_checks_report_progress(tmp_path, capsys, monkeypatch):
    src = fakepkg.make_train(tmp_path / "src")
    archive = tmp_path / "train.zip"
    fakepkg.zip_dir(src, archive)
    monkeypatch.setattr(dd, "PROGRESS_FILES", 1)
    monkeypatch.setattr(dd, "PROGRESS_SECONDS", 0.0)
    extracted = tmp_path / "extracted"
    dd.safe_extract(archive, extracted)
    assert dd.verify_package_checksums(extracted, "train") > 0
    out = capsys.readouterr().out
    assert "extracted 1 /" in out and "verified 1 /" in out and "ETA" in out

    monkeypatch.setattr(check_data, "PROGRESS_FILES", 1)
    monkeypatch.setattr(check_data, "PROGRESS_SECONDS", 0.0)
    assert check_data._check_sums(extracted, "train") == []
    assert "verified 1 /" in capsys.readouterr().out


def test_rerun_is_idempotent(tmp_path):
    adir, shas = _archives(tmp_path, dirty=True)
    assert _run(tmp_path, adir, shas) == 0
    first = _files(tmp_path / "data")
    assert _run(tmp_path, adir, shas) == 0
    assert _files(tmp_path / "data") == first


@pytest.mark.parametrize("plant", [
    "reference_val/gold_routes.jsonl", "test/images/img_000099.png", "hidden/x.json", "val/tasks.json",
    "val_inputs/annotations/cls_toy/case_000010.png", "val_inputs/gt_reports/cls_toy.jsonl",
    "val_inputs/instructions.jsonl", "val_inputs/gold_routes.jsonl", "val_inputs/images/mask_1.png",
    "train/.hidden", "train/test/img.png", "train/reference_test/a.json", "val_inputs/private/id_map.csv"])
def test_check_data_flags_planted_files(tmp_path, plant):
    adir, shas = _archives(tmp_path)
    assert _run(tmp_path, adir, shas) == 0
    data = tmp_path / "data"
    p = data / plant
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    assert check_data.check(data)
    assert check_data.main(["--data", str(data)]) == 1


def test_check_data_flags_routing_labels_in_val_requests(tmp_path):
    adir, shas = _archives(tmp_path)
    assert _run(tmp_path, adir, shas) == 0
    req = tmp_path / "data" / "val_inputs" / "requests.jsonl"
    lines = [json.loads(x) for x in req.read_text().splitlines()]
    lines[0]["gold_task_id"] = "cls_toy"
    req.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert any("label / routing fields" in p for p in check_data.check(tmp_path / "data"))


def test_check_data_flags_empty_heldout_folder_and_overlap(tmp_path):
    adir, shas = _archives(tmp_path)
    assert _run(tmp_path, adir, shas) == 0
    data = tmp_path / "data"
    (data / "train" / "reference_val").mkdir()
    (data / "train" / "images" / "img_000010.png").write_bytes(b"png-10")  # val input also in train
    probs = check_data.check(data)
    assert any("held-out folder" in p for p in probs)
    assert any("both train and val_inputs" in p for p in probs)


def test_train_only_release_installs_and_checks(tmp_path, capsys):
    """Training phase: only the train archive exists; the default run installs it and exits 0."""
    adir, shas = _archives(tmp_path)
    (adir / "agentus2027_val_inputs.zip").unlink()
    assert _run(tmp_path, adir, shas) == 0
    out = capsys.readouterr().out
    assert "packages: train" in out and "val_inputs not installed yet" in out
    assert "5 January 2027" in out
    data = tmp_path / "data"
    assert sorted(p.name for p in data.iterdir()) == ["DOWNLOAD_LOG.json", "official_splits.json", "train"]
    splits = json.loads((data / "official_splits.json").read_text())
    assert splits["train"]["case_ids"] == ["case_000001"] and "val" not in splits
    assert check_data.check(data, checksums=True) == []
    assert check_data.main(["--data", str(data)]) == 0
    assert check_data.main(["--data", str(data), "--packages", "train"]) == 0
    out = capsys.readouterr().out
    assert "Note: val_inputs not installed yet" in out and "5 January 2027" in out and "FAIL" not in out
    assert check_data.main(["--data", str(data), "--packages", "train,val_inputs"]) == 1
    assert "val_inputs: package missing (it is shared on 5 January 2027)" in capsys.readouterr().out


def test_train_only_link_downloads_only_train(tmp_path):
    adir, shas = _archives(tmp_path)
    urls = {"train": (adir / "agentus2027_train.zip").resolve().as_uri()}  # val_inputs: TODO placeholder
    cfg = fakepkg.make_config(tmp_path / "packages.json", shas, urls)
    assert dd.main(["--config", str(cfg), "--data", str(tmp_path / "data"), "--downloads", str(tmp_path / "dl")]) == 0
    assert (tmp_path / "data" / "train").is_dir() and not (tmp_path / "data" / "val_inputs").exists()


def test_check_data_needs_at_least_one_package(tmp_path):
    (tmp_path / "data").mkdir()
    assert any("no participant package" in p for p in check_data.check(tmp_path / "data"))
