"""A tiny synthetic participant release (same layout as the real packages, fake content)."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

TASKS = {
    "seg_toy": {"modality": "image", "output_type": "segmentation",
                "label_map": {"0": "background", "1": "toy organ"}, "background_label_id": 0},
    "cls_toy": {"modality": "image", "output_type": "classification",
                "class_map": {"0": "benign", "1": "malignant"}},
}


def _write(root: Path, rel: str, data) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        data = json.dumps(data)
    p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


def _jsonl(records) -> str:
    return "".join(json.dumps(r) + "\n" for r in records)


def _checksums(root: Path) -> None:
    lines = []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "CHECKSUMS.sha256"):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root).as_posix()}")
    (root / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_train(root: Path) -> Path:
    t = root / "train"
    _write(t, "images/img_000001.png", b"png-1")
    _write(t, "images/img_000002.png", b"png-2")
    _write(t, "videos/vid_000003.npz", b"npz-3")
    _write(t, "annotations/seg_toy/case_000001.png", b"mask-1")
    _write(t, "manifests/seg_toy.csv", "case_id,image_path,mask_path,pixel_spacing_mm\n"
                                       "case_000001,images/img_000001.png,annotations/seg_toy/case_000001.png,0.1\n")
    _write(t, "manifests/cls_toy.csv", "case_id,image_path,mask,class_name\ncase_000002,images/img_000002.png,1,malignant\n")
    _write(t, "gt_reports/seg_toy.jsonl", _jsonl([{"case_id": "case_000001", "task_id": "seg_toy",
                                                   "report_variants": [{"text": "toy"}]}]))
    _write(t, "instructions.jsonl", _jsonl([
        {"request_id": "train_000000", "case_id": "case_000001", "instruction": "Outline the toy organ.",
         "input": {"path": "images/img_000001.png", "modality": "image", "pixel_spacing_mm": 0.1},
         "gold_task_id": "seg_toy", "category": "direct"},
        {"request_id": "train_000001", "case_id": None, "instruction": "Book me a taxi.",
         "input": {"path": "images/img_000002.png", "modality": "image"},
         "gold_task_id": "out_of_scope", "category": "out_of_scope"}]))
    _write(t, "inputs_meta.csv", "input_path,input_kind,pixel_spacing_mm\nimages/img_000001.png,image,0.1\n"
                                 "images/img_000002.png,image,\nvideos/vid_000003.npz,video,\n")
    _write(t, "tasks.json", TASKS)
    _write(t, "README.md", "train package")
    _checksums(t)
    return t


def make_val_inputs(root: Path, dirty: bool = False) -> Path:
    v = root / "val_inputs"
    _write(v, "images/img_000010.png", b"png-10")
    _write(v, "videos/vid_000011.npz", b"npz-11")
    req = {"request_id": "val_000000", "instruction": "Is this lesion benign?",
           "input": {"path": "images/img_000010.png", "modality": "image"}}
    if dirty:  # routing / label fields that must be removed
        req = dict(req, gold_task_id="cls_toy", case_id="case_000010", category="direct")
        req["input"] = dict(req["input"], gt={"class_id": 1})
    _write(v, "requests.jsonl", _jsonl([req, {"request_id": "val_000001", "instruction": "Segment it.",
                                              "input": {"path": "videos/vid_000011.npz", "modality": "video"}}]))
    meta = "input_path,input_kind,pixel_spacing_mm" + (",task_id" if dirty else "") + "\n"
    meta += "images/img_000010.png,image," + (",cls_toy" if dirty else "") + "\n"
    _write(v, "inputs_meta.csv", meta)
    _write(v, "tasks.json", TASKS)
    _write(v, "README.md", "val_inputs package")
    if dirty:
        _write(v, "annotations/cls_toy/case_000010.png", b"label")
        _write(v, "gt_reports/cls_toy.jsonl", "{}\n")
        _write(v, "manifests/cls_toy.csv", "case_id\n")
        _write(v, "gold_routes.jsonl", "{}\n")
        _write(v, "images/mask_000010.png", b"label")
        _write(v, ".DS_Store", b"x")
    _checksums(v)
    return v


def make_heldout(root: Path) -> None:
    """Folders that must never reach a participant."""
    _write(root, "test/images/img_000020.png", b"png-20")
    _write(root, "test/requests.jsonl", _jsonl([{"request_id": "test_000000", "instruction": "x",
                                                 "input": {"path": "images/img_000020.png"}}]))
    _write(root, "test/tasks.json", TASKS)
    _write(root, "val/images/img_000010.png", b"png-10")
    _write(root, "val/annotations/cls_toy/case_000010.png", b"label")
    _write(root, "val/tasks.json", TASKS)
    _write(root, "hidden/reference_val/gold_routes.jsonl", "{}\n")
    _write(root, "reference_test/gold_routes.jsonl", "{}\n")
    _write(root, "__MACOSX/._junk", b"x")


def zip_dir(src: Path, out: Path) -> str:
    """Zip ``src``'s contents (paths relative to src) and return the archive SHA-256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p for p in src.rglob("*") if p.is_file()):
            z.write(f, f.relative_to(src).as_posix())
    return hashlib.sha256(out.read_bytes()).hexdigest()


def make_config(path: Path, shas: dict, urls: dict | None = None) -> Path:
    cfg = {"release": "test", "packages": {
        "train": {"file": "agentus2027_train.zip", "url": (urls or {}).get("train", "TODO_ORGANISER_LINK"),
                  "sha256": shas.get("train", "TODO_SHA256")},
        "val_inputs": {"file": "agentus2027_val_inputs.zip",
                       "url": (urls or {}).get("val_inputs", "TODO_ORGANISER_LINK"),
                       "sha256": shas.get("val_inputs", "TODO_SHA256")}}}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path
