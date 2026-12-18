"""Smoke tests of the task-tool training code on a tiny synthetic train split (CPU, random init)."""
import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("yaml")
from PIL import Image  # noqa: E402

TASKS = {
    "seg_x": {"modality": "image", "output_type": "segmentation", "label_map": {"0": "bg", "1": "lesion"},
              "background_label_id": 0},
    "cls_x": {"modality": "image", "output_type": "classification", "class_map": {"0": "a", "1": "b", "2": "c"}},
    "det_x": {"modality": "image", "output_type": "detection", "class_map": {"0": "nodule"}, "detection_class_id": 0},
    "reg_x": {"modality": "image", "output_type": "regression", "point_names": ["p1", "p2"]},
}


def test_video_ef_uses_area_length_volume_from_lv_masks():
    from tools.predict import video_ed_es_ef
    masks = np.zeros((2, 30, 30), np.uint8)
    masks[0, 2:22, 5:15] = 1  # area 200, long axis 20
    masks[1, 2:22, 5:10] = 1  # area 100, long axis 20 -> volume ratio 4:1
    ed, es, ef = video_ed_es_ef(masks)
    assert (ed, es) == (0, 1)
    assert ef == pytest.approx(75.0)


def test_video_ef_is_omitted_when_lv_masks_have_no_volume():
    from tools.predict import video_ed_es_ef
    assert video_ed_es_ef(np.zeros((3, 8, 8), np.uint8)) == (0, 0, None)


def test_holdout_split_uses_a_global_hash_threshold():
    from tools.common import holdout_split
    samples = [{"key": f"images/img_{i:06d}.png"} for i in range(8)]
    train_samples, holdout_samples = holdout_split(samples, 0.25, seed=1)
    assert [s["key"] for s in holdout_samples] == [
        "images/img_000001.png", "images/img_000005.png", "images/img_000006.png", "images/img_000007.png"]
    assert {s["key"] for s in train_samples}.isdisjoint(s["key"] for s in holdout_samples)


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture()
def train_dir(tmp_path):
    root = tmp_path / "train"
    for d in ("images", "manifests", "annotations/seg_x"):
        (root / d).mkdir(parents=True)
    (root / "tasks.json").write_text(json.dumps(TASKS))
    rng = np.random.default_rng(0)
    rows = {t: [] for t in TASKS}
    for i in range(8):
        h, w = 50 + i, 70
        img = rng.integers(0, 255, (h, w), dtype=np.uint8)
        name = f"images/img_{i:06d}.png"
        Image.fromarray(img).save(root / name)
        mask = np.zeros((h, w), np.uint8)
        mask[10:30, 20:40] = 255  # 0/255 binary mask, as in some packages
        Image.fromarray(mask).save(root / f"annotations/seg_x/case_{i}.png")
        base = {"case_id": f"case_{i}", "image_path": name, "height": h, "width": w}
        rows["seg_x"].append({**base, "mask_path": f"annotations/seg_x/case_{i}.png"})
        rows["cls_x"].append({**base, "mask": i % 3})
        for k in range(1 + i % 2):  # one or two boxes per image
            rows["det_x"].append({**base, "x_min": 5 + 30 * k, "y_min": 5, "x_max": 25 + 30 * k, "y_max": 20})
        rows["reg_x"].append({**base, "point_1_xy": "[10.0, 12.5]", "point_2_xy": "[60.0, 40.0]"})
    for t, r in rows.items():
        _write_csv(root / "manifests" / f"{t}.csv", r)
    return root


def test_image_dataset_reuses_preprocessed_disk_cache(train_dir, tmp_path, monkeypatch):
    from tools import common as C
    from tools.train import ImageDataset
    samples = C.group_cases(C.read_manifest(train_dir, "cls_x"), TASKS["cls_x"])
    calls = 0
    real_load = C.load_image_rgb

    def counted_load(path):
        nonlocal calls
        calls += 1
        return real_load(path)

    monkeypatch.setattr(C, "load_image_rgb", counted_load)
    cache = tmp_path / "cache"
    first = ImageDataset(samples, TASKS["cls_x"], train_dir, 32, augment=False, cache_dir=cache)
    x1, y1 = first[0]
    second = ImageDataset(samples, TASKS["cls_x"], train_dir, 32, augment=False, cache_dir=cache)
    x2, y2 = second[0]
    assert calls == 1
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert len(list(cache.glob("*.npy"))) == 1


@pytest.mark.parametrize("task", sorted(TASKS))
def test_train_then_predict_holdout(tmp_path, train_dir, task):
    from tools import predict, train
    cfg = tmp_path / f"{task}.yaml"
    cfg.write_text(f"task_id: {task}\ninput_size: 64\nmodel:\n  encoder: resnet18\n"
                   "train:\n  epochs: 1\n  batch_size: 4\n  lr: 1.0e-3\n  holdout: 0.25\n  seed: 1\n")
    runs = tmp_path / "runs"
    cache = tmp_path / "cache"
    holdout_file = tmp_path / "holdout.txt"
    holdout_file.write_text("images/img_000000.png\n")
    assert train.main(["--config", str(cfg), "--data", str(train_dir), "--out", str(runs),
                       "--holdout-file", str(holdout_file), "--no-pretrained", "--workers", "0",
                       "--cache", str(cache), "--device", "cpu"]) == 0
    assert (runs / task / "best.pt").is_file()
    assert list((cache / task / "64").glob("*.npy"))
    hold = json.loads((runs / task / "holdout.json").read_text())
    assert hold["holdout_keys"] == ["images/img_000000.png"]
    assert hold["holdout_file"] == str(holdout_file)
    assert not set(hold["holdout_keys"]) & set(hold["train_keys"])
    out = tmp_path / "pred"
    assert predict.main(["--models", str(runs), "--input", str(train_dir), "--holdout", task,
                         "--output", str(out), "--device", "cpu"]) == 0
    recs = [json.loads(line) for line in (out / "reports.jsonl").read_text().splitlines()]
    assert len(recs) == len(hold["holdout_keys"])
    for rec, key in zip(recs, hold["holdout_keys"]):
        assert rec["status"] == "completed" and rec["warnings"] == [] and rec["task_id"] == task
        p = rec["prediction"]
        h, w = np.asarray(Image.open(train_dir / key)).shape[:2]
        otype = TASKS[task]["output_type"]
        if otype == "segmentation":
            assert np.asarray(Image.open(out / p["mask_path"])).shape == (h, w)
        elif otype == "classification":
            assert len(p["probabilities"]) == 3 and abs(sum(p["probabilities"]) - 1) < 1e-5
        elif otype == "detection":
            assert all(0 <= b["xyxy"][0] <= b["xyxy"][2] <= w and 0 <= b["xyxy"][1] <= b["xyxy"][3] <= h
                       for b in p["boxes"])
        else:
            assert len(p["points_xy"]) == 2 and all(0 <= x <= w and 0 <= y <= h for x, y in p["points_xy"])
