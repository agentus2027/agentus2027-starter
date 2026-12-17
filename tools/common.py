"""Data helpers shared by ``tools/train.py`` and ``tools/predict.py``.

Everything reads the participant layout written by ``scripts/download_data.py``:
``data/train/manifests/<task>.csv`` (labels, paths relative to ``data/train``), ``tasks.json`` and the
input files. Geometry conventions follow the submission contract (see ``baseline/tools.py``):
2D masks in the input pixel grid, volumes as DHW (z, y, x), videos as THW.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ----------------------------------------------------------------------------- catalogue / manifests
def load_tasks(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / "tasks.json").read_text(encoding="utf-8"))


def num_outputs(spec: dict) -> int:
    """Classes (seg / cls), landmark count (regression) or detection classes."""
    if spec["output_type"] == "regression":
        return len(spec["point_names"])
    if spec["output_type"] == "detection":
        return 1
    labels = spec.get("label_map") or spec.get("class_map")
    return max(int(k) for k in labels) + 1


def kind_of(spec: dict) -> str:
    """'image', 'volume' or 'video' (the training pipeline used for the task)."""
    m = spec.get("modality", "image")
    return {"volume": "volume", "volume_3d": "volume", "video": "video"}.get(m, "image")


def read_manifest(train_dir: Path, task_id: str) -> list[dict]:
    path = Path(train_dir) / "manifests" / f"{task_id}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_cases(rows: list[dict], spec: dict) -> list[dict]:
    """One sample per input file. Detection manifests have one row per box: boxes are merged here."""
    key = {"image": "image_path", "volume": "volume_path", "video": "video_path"}[kind_of(spec)]
    out: dict[str, dict] = {}
    for r in rows:
        s = out.setdefault(r[key], {"key": r[key], "case_id": r["case_id"], "rows": []})
        s["rows"].append(r)
    return list(out.values())


def holdout_split(samples: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic train-internal holdout (grouped by input file) for model selection.

    The validation package has no labels, so model selection uses a slice of the official train split.
    """
    def u(s):
        h = hashlib.sha1(f"{seed}:{s['key']}".encode()).hexdigest()
        return int(h[:12], 16) / 16 ** 12
    ranked = sorted(samples, key=u)
    n_hold = max(1, int(round(len(samples) * frac))) if len(samples) > 1 else 0
    return ranked[n_hold:], ranked[:n_hold]


# ----------------------------------------------------------------------------- 2D images
def load_image_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def image_to_tensor(img: np.ndarray, size: int) -> torch.Tensor:
    """HxWx3 uint8 -> 3 x size x size float, ImageNet-normalised (as in the original training code)."""
    x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float()[None] / 255.0
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)[0]
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def load_label_mask(path: Path, n_classes: int) -> np.ndarray:
    """Single-channel label image. Binary masks stored as 0/255 become 0/1; unknown IDs become background."""
    from PIL import Image
    with Image.open(path) as im:
        m = np.asarray(im.convert("L") if im.mode not in ("L", "P", "I", "I;16") else im).astype(np.int64)
    if m.max() >= n_classes:
        if n_classes == 2 or set(np.unique(m).tolist()) <= {0, 255}:
            m = (m > 0).astype(np.int64)
        else:
            m[m >= n_classes] = 0
    return m.astype(np.uint8)


def resize_mask(m: np.ndarray, size: int) -> torch.Tensor:
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return torch.nn.functional.interpolate(t, size=(size, size), mode="nearest")[0, 0].long()


def save_png(mask: np.ndarray, path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(path)


# ----------------------------------------------------------------------------- 3D volumes (NIfTI -> DHW)
def load_volume_dhw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (DHW float32 array, 4x4 affine of DHW indices in LPS).

    nibabel indexes (x, y, z); DHW is the reverse (SimpleITK array order), the convention of the scorer.
    """
    import nibabel as nib
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj)
    if arr.ndim == 4 and arr.shape[3] == 1:
        arr = arr[..., 0]
    vol = np.ascontiguousarray(arr.transpose(2, 1, 0)).astype(np.float32)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(img.affine, dtype=np.float64)[:, [2, 1, 0, 3]]
    return vol, affine


def zscore_nonzero(vol: np.ndarray) -> np.ndarray:
    """Intensity normalisation of the original 3D pipeline (z-score over non-zero voxels)."""
    nz = vol != 0
    if nz.sum() < 2:
        return vol - vol.mean()
    out = vol.copy()
    out[nz] = (vol[nz] - vol[nz].mean()) / (vol[nz].std() + 1e-8)
    return out


# ----------------------------------------------------------------------------- videos (THW NPZ)
def load_video(path: Path) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as z:
        frames = z["frames"]
        ids = [str(i) for i in z["frame_ids"].tolist()] if "frame_ids" in z.files else \
            [f"frame_{i:03d}" for i in range(frames.shape[0])]
    return frames, ids
