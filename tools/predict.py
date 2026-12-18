"""Run trained task tools and write predictions in the submission format.

Two ways to use it:

1. Inside the agent: ``python -m baseline.agent run --input data/val_inputs --output runs/val --models runs/tools``
   (``execute`` takes ``--models`` too). Tasks with a ``runs/tools/<task_id>/best.pt`` use the trained
   model; the others fall back to the stubs of ``baseline/tools.py``.
2. Stand-alone, with routes you already have (``routing.jsonl``) or one forced task:

    python -m tools.predict --models runs/tools --input data/val_inputs --routing runs/val/routing.jsonl --output runs/val
    python -m tools.predict --models runs/tools --holdout seg_breast_tumor --input data/train --output runs/holdout

   ``--holdout TASK`` predicts the train-internal holdout cases of that run (oracle route), handy to check
   a model on labelled data without touching the validation split. Output: ``reports.jsonl`` +
   ``artifacts/`` (and ``routing.jsonl`` when the routes are generated here).

Prediction fields per type: see ``baseline/tools.py``. All geometry is in the original input grid.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tools"

from tools import common as C  # noqa: E402
from tools import models as M  # noqa: E402


def _area_length_volume(mask: np.ndarray) -> float:
    """Single-plane area-length volume in pixel units; physical spacing cancels from EF."""
    points = np.argwhere(mask)
    if len(points) < 2:
        return 0.0
    centred = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    axis = vectors[:, -1]
    long_axis = float(np.ptp(points @ axis) + 1.0)
    area = float(len(points))
    return 0.85 * area * area / long_axis if long_axis > 0 else 0.0


def video_ed_es_ef(masks: np.ndarray) -> tuple[int, int, float | None]:
    """Return ED/ES frame indices and area-length EF from label-1 LV cavity masks."""
    lv = masks == 1
    area = lv.reshape(len(lv), -1).sum(1)
    ed, es = int(area.argmax()), int(area.argmin())
    edv, esv = _area_length_volume(lv[ed]), _area_length_volume(lv[es])
    if edv <= 0:
        return ed, es, None
    return ed, es, float(np.clip(100.0 * (edv - esv) / edv, 0.0, 100.0))


class TaskPredictor:
    def __init__(self, ckpt_path: Path, device: str | None = None):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.task, self.spec, self.kind, self.cfg = ck["task_id"], ck["spec"], ck["kind"], ck["config"]
        self.otype, self.n = self.spec["output_type"], C.num_outputs(self.spec)
        self.size = int(self.cfg.get("input_size", 256))
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = M.build_model(self.kind, self.otype, self.n, self.cfg, pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, spec: dict, request: dict, input_root: Path, output_root: Path, artifacts_dir: str):
        inp, rid = request["input"], request["request_id"]
        src = Path(input_root) / inp["path"]
        if self.kind == "image":
            return self._image(spec, src, rid, output_root, artifacts_dir)
        if self.kind == "video":
            return self._video(spec, src, inp, rid, output_root, artifacts_dir)
        return self._volume(spec, src, rid, output_root, artifacts_dir)

    def _image(self, spec, src, rid, output_root, artifacts_dir):
        img = C.load_image_rgb(src)
        h, w = img.shape[:2]
        out = self.model(C.image_to_tensor(img, self.size)[None].to(self.dev)).float()
        if self.otype == "segmentation":
            logits = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            rel = f"{artifacts_dir}/{rid}.png"
            C.save_png(mask, Path(output_root) / rel)
            return {"mask_path": rel, "label_map": spec.get("label_map")}, sorted(np.unique(mask).tolist())
        if self.otype == "classification":
            p = out.softmax(1)[0].cpu().tolist()
            cid = int(np.argmax(p))
            return {"class_id": cid, "class_name": spec["class_map"].get(str(cid)), "probabilities": p}, None
        if self.otype == "regression":
            xy = out.view(-1, 2).clamp(0, 1).cpu().numpy() * np.array([w, h])
            return {"points_xy": [[float(x), float(y)] for x, y in xy]}, None
        cid = int(spec.get("detection_class_id", 0))
        boxes = [{"xyxy": [b[0] * w, b[1] * h, b[2] * w, b[3] * h], "score": float(s), "class_id": cid}
                 for s, b in M.centernet_decode(out.cpu(), k=10, min_score=0.05)[0]]
        return {"boxes": boxes}, None

    def _video(self, spec, src, inp, rid, output_root, artifacts_dir):
        frames, ids = C.load_video(src)
        t, h, w = frames.shape
        masks = np.empty((t, h, w), np.uint8)
        for i in range(0, t, 16):
            x = torch.from_numpy(frames[i:i + 16].astype(np.float32) / 255.0)[:, None].to(self.dev)
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
            logits = F.interpolate(self.model(x).float(), size=(h, w), mode="bilinear", align_corners=False)
            masks[i:i + 16] = logits.argmax(1).cpu().numpy()
        wanted = [str(f) for f in (inp.get("frame_ids") or ids)]
        index = {f: k for k, f in enumerate(ids)}
        out = []
        for fid in wanted:
            rel = f"{artifacts_dir}/{rid}/{fid}.png"
            C.save_png(masks[index[fid]], Path(output_root) / rel)
            out.append({"frame_id": fid, "mask_path": rel})
        ed, es, ef = video_ed_es_ef(masks)
        pred = {"frames": out, "label_map": spec.get("label_map"), "ed_frame": ed, "es_frame": es}
        if ef is not None:
            pred["ef_percent"] = ef
        return pred, sorted(np.unique(masks).tolist())

    def _volume(self, spec, src, rid, output_root, artifacts_dir):
        vol, affine = C.load_volume_dhw(src)
        x = torch.from_numpy(C.zscore_nonzero(vol))[None, None].to(self.dev)
        x = F.interpolate(x, size=(self.size,) * 3, mode="trilinear", align_corners=False)
        logits = F.interpolate(self.model(x).float(), size=vol.shape, mode="trilinear", align_corners=False)
        mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        rel = f"{artifacts_dir}/{rid}.npz"
        (Path(output_root) / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(output_root) / rel, mask=mask, axes="DHW", affine=affine)
        return ({"mask_path": rel, "axes": "DHW", "shape": list(mask.shape), "label_map": spec.get("label_map")},
                sorted(np.unique(mask).tolist()))


class ModelZoo:
    """``run_tool``-compatible dispatcher: ``<models>/<task_id>/best.pt`` if present, else the stub."""

    def __init__(self, models_dir: Path, device: str | None = None):
        self.dir, self.device, self._cache = Path(models_dir), device, {}

    def _ckpt(self, task_id: str) -> Path | None:
        """``<models>/<task_id>/best.pt``, or the folder of an old ID of the task (runs made before a rename)."""
        from baseline.taskids import old_task_ids
        for t in [task_id, *old_task_ids(task_id)]:
            if (self.dir / t / "best.pt").is_file():
                return self.dir / t / "best.pt"
        return None

    def has(self, task_id: str) -> bool:
        return self._ckpt(task_id) is not None

    def __call__(self, task_id, spec, request, input_root, output_root, artifacts_dir="artifacts"):
        from baseline.tools import check_modality
        check_modality(task_id, spec, request)
        if not self.has(task_id):
            from baseline.tools import STUB_WARNING, run_tool
            pred, present = run_tool(task_id, spec, request, input_root, output_root, artifacts_dir)
            return pred, present, [STUB_WARNING]
        if task_id not in self._cache:
            self._cache[task_id] = TaskPredictor(self._ckpt(task_id), self.device)
        src = Path(input_root) / request["input"]["path"]
        if not src.is_file():
            from baseline.tools import ToolError
            raise ToolError("input_missing", f"input file not found: {request['input']['path']}")
        pred, present = self._cache[task_id](spec, request, input_root, output_root, artifacts_dir)
        return pred, present, []


def _holdout_requests(models_dir: Path, task: str, train_dir: Path) -> list[dict]:
    from baseline.taskids import old_task_ids
    run = next((models_dir / t for t in [task, *old_task_ids(task)] if (models_dir / t / "holdout.json").is_file()),
               models_dir / task)
    keys = json.loads((run / "holdout.json").read_text(encoding="utf-8"))["holdout_keys"]
    spec = C.load_tasks(train_dir)[task]
    modality = {"image": "image", "video": "video", "volume": "volume_3d"}[C.kind_of(spec)]
    return [{"request_id": f"holdout_{i:05d}", "input": {"path": k, "modality": modality}} for i, k in enumerate(keys)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="directory with <task_id>/best.pt (output of tools.train)")
    ap.add_argument("--input", required=True, help="data/val_inputs, or data/train with --holdout")
    ap.add_argument("--output", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--routing", help="routing.jsonl from your router (agent `route`)")
    g.add_argument("--task", help="route every request of <input>/requests.jsonl to this task")
    g.add_argument("--holdout", metavar="TASK", help="predict the train-internal holdout of this task's run")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    from baseline.agent import execute_all, load_requests
    input_root, output_root, models = Path(a.input), Path(a.output), Path(a.models)
    output_root.mkdir(parents=True, exist_ok=True)
    catalogue = C.load_tasks(input_root)
    from baseline.taskids import canonical_task_id
    a.task, a.holdout = canonical_task_id(a.task, catalogue), canonical_task_id(a.holdout, catalogue)
    if a.holdout:
        requests = _holdout_requests(models, a.holdout, input_root)
    else:
        requests = load_requests(input_root / "requests.jsonl")
    routing = Path(a.routing) if a.routing else output_root / "routing.jsonl"
    if not a.routing:
        task = a.holdout or a.task
        with open(routing, "w", encoding="utf-8") as f:
            for r in requests:
                f.write(json.dumps({"request_id": r["request_id"], "resolved_task_id": task, "declined": False,
                                    "router": "fixed", "reason": "oracle" if a.holdout else "forced", "score": None}) + "\n")
    counts = execute_all(requests, catalogue, input_root, output_root, routing, tool=ModelZoo(models, a.device))
    print(json.dumps({"requests": len(requests), "status": counts, "reports": str(output_root / "reports.jsonl")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
