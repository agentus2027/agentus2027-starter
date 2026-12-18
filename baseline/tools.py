"""Task tools of the public baseline: STUBS that write valid, uninformative predictions.

They exist so that the whole pipeline (route -> execute -> report -> files) runs end to end and the
output format is right. Replace ``run_tool`` (or the per-type functions) with your models; keep the
prediction fields. Geometry is always in the original input grid:

| output type     | prediction fields                                                              |
|-----------------|--------------------------------------------------------------------------------|
| segmentation 2D | ``mask_path``: PNG, uint8, pixel = label ID, same H x W as the input            |
| segmentation 3D | ``mask_path``: NPZ with ``mask`` (uint8, DHW = z, y, x), ``axes`` = "DHW", ``affine``; ``shape`` |
| video           | ``frames``: [{frame_id, mask_path}] one PNG per frame; ``label_map``; optional    |
|                 | ``ed_frame``, ``es_frame`` (0-based frame indices)                               |
| classification  | ``class_id``, ``class_name``, ``probabilities`` (index = class ID, sums to 1)     |
| detection       | ``boxes``: [{xyxy: [x1, y1, x2, y2], score, class_id}]                           |
| landmarks       | ``points_xy``: [[x, y], ...] in the order of ``point_names``                     |

The stub predictions are: first class with uniform probabilities, no box, all landmarks at the
image centre, empty (background) masks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .anatomy import normalize_modality

STUB_WARNING = "baseline_stub_prediction"


class ToolError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.height, im.width


def _save_png(mask: np.ndarray, path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(path)


def check_modality(task_id: str, spec: dict, request: dict) -> None:
    expected = normalize_modality(spec.get("modality"))
    actual = normalize_modality((request.get("input") or {}).get("modality"))
    if actual != expected:
        raise ToolError("modality_mismatch", f"task {task_id} expects {expected}, input is {actual}")


def run_tool(task_id: str, spec: dict, request: dict, input_root: Path, output_root: Path,
             artifacts_dir: str = "artifacts") -> tuple[dict, list[int] | None]:
    """Return (prediction, present_labels). ``request`` never contains the instruction here."""
    check_modality(task_id, spec, request)
    inp = request["input"]
    src = input_root / inp["path"]
    if not src.is_file():
        raise ToolError("input_missing", f"input file not found: {inp['path']}")
    rid = request["request_id"]
    otype, modality = spec.get("output_type"), normalize_modality(spec.get("modality"))
    if otype == "classification":
        classes = {int(k): v for k, v in spec["class_map"].items()}
        n = max(classes) + 1
        return {"class_id": 0, "class_name": classes[0], "probabilities": [1.0 / n] * n}, None
    if otype == "detection":
        return {"boxes": []}, None
    if otype == "regression":
        h, w = _image_size(src)
        return {"points_xy": [[w / 2.0, h / 2.0] for _ in spec.get("point_names") or []]}, None
    if otype != "segmentation":
        raise ToolError("unsupported_task", f"unknown output type {otype!r}")
    bg = int(spec.get("background_label_id", 0))
    label_map = spec.get("label_map")
    if modality == "image":
        h, w = _image_size(src)
        rel = f"{artifacts_dir}/{rid}.png"
        _save_png(np.full((h, w), bg, np.uint8), output_root / rel)
        return {"mask_path": rel, "label_map": label_map}, [bg]
    if modality == "video":
        with np.load(src, allow_pickle=False) as z:
            t, h, w = z["frames"].shape[:3]
            ids = inp.get("frame_ids") or (z["frame_ids"].tolist() if "frame_ids" in z.files
                                           else [f"frame_{i:03d}" for i in range(t)])
        frames = []
        for fid in map(str, ids):  # frame IDs are strings such as "frame_007"
            rel = f"{artifacts_dir}/{rid}/{fid}.png"
            _save_png(np.full((h, w), bg, np.uint8), output_root / rel)
            frames.append({"frame_id": fid, "mask_path": rel})
        return {"frames": frames, "label_map": label_map}, [bg]
    if modality == "volume_3d":
        try:
            import nibabel as nib
        except ImportError as e:
            raise ToolError("dependency_missing", "nibabel is needed for 3D volumes") from e
        img = nib.load(str(src))
        shape = tuple(int(s) for s in img.shape[:3])[::-1]  # nibabel order is (x, y, z); DHW is (z, y, x)
        affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(img.affine, dtype=np.float64)[:, [2, 1, 0, 3]]  # LPS, DHW
        rel = f"{artifacts_dir}/{rid}.npz"
        (output_root / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_root / rel, mask=np.full(shape, bg, np.uint8), axes="DHW", affine=affine)
        return {"mask_path": rel, "axes": "DHW", "shape": list(shape), "label_map": label_map}, [bg]
    raise ToolError("unsupported_task", f"unknown modality {modality!r}")
