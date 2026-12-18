"""Train one task tool from the official train split.

    python -m tools.train --config tools/configs/seg_breast_tumor.yaml --data data/train --out runs/tools

One generic script for every task: the task type (segmentation, classification, detection, landmark
regression) and the input kind (2D image, 3D volume, cine loop) come from ``tasks.json``; the YAML config
only holds the model and optimisation settings. The validation package has no labels, so the best
checkpoint is selected on a deterministic train-internal holdout (``train.holdout`` of the train cases,
grouped by input file). Output: ``<out>/<task_id>/best.pt``, ``holdout.json``, ``train_log.jsonl``.

Training code adapted from a co-organiser's task-tool baseline (see tools/README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tools"

from tools import common as C  # noqa: E402
from tools import models as M  # noqa: E402


# ----------------------------------------------------------------------------- datasets
class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, samples, spec, train_dir: Path, size: int, augment: bool, cache_dir: Path | None = None):
        self.samples, self.spec, self.root, self.size, self.augment = samples, spec, Path(train_dir), size, augment
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.otype, self.n = spec["output_type"], C.num_outputs(spec)

    def __len__(self):
        return len(self.samples)

    def _aug(self, x):
        # intensity-only augmentation (as in the original code): geometry is left untouched because
        # several tasks encode left / right or landmark order in their labels
        if random.random() < 0.5:
            x = x * (1 + random.uniform(-0.2, 0.2)) + random.uniform(-0.2, 0.2)
        if random.random() < 0.2:
            x = x + torch.randn_like(x) * random.uniform(0.0, 0.1)
        return x

    def _input_tensor(self, image_path: str) -> torch.Tensor:
        if not self.cache_dir:
            return C.image_to_tensor(C.load_image_rgb(self.root / image_path), self.size)
        key = hashlib.sha1(image_path.encode()).hexdigest()
        path = self.cache_dir / f"{key}.npy"
        if path.is_file():
            return torch.from_numpy(np.array(np.load(path, allow_pickle=False), copy=True))
        x = C.image_to_tensor(C.load_image_rgb(self.root / image_path), self.size)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")  # atomic: data-loader workers share the cache
        np.save(tmp, x.numpy(), allow_pickle=False)
        os.replace(tmp, path)
        return x

    def __getitem__(self, i):
        s = self.samples[i]
        r0 = s["rows"][0]
        x = self._input_tensor(r0["image_path"])
        h = w = None
        if self.otype in {"regression", "detection"}:
            if r0.get("height") and r0.get("width"):
                h, w = int(r0["height"]), int(r0["width"])
            else:
                h, w = C.load_image_rgb(self.root / r0["image_path"]).shape[:2]
        if self.augment:
            x = self._aug(x)
        if self.otype == "segmentation":
            y = C.resize_mask(C.load_label_mask(self.root / r0["mask_path"], self.n), self.size)
        elif self.otype == "classification":
            y = torch.tensor(int(r0["mask"]))
        elif self.otype == "regression":
            pts = [json.loads(r0[f"point_{k + 1}_xy"]) for k in range(self.n)]
            y = torch.tensor([[px / w, py / h] for px, py in pts], dtype=torch.float32).flatten()
        else:  # detection: all boxes of this image, normalised xyxy
            b = [[float(r["x_min"]) / w, float(r["y_min"]) / h, float(r["x_max"]) / w, float(r["y_max"]) / h]
                 for r in s["rows"] if r.get("x_min") not in (None, "")]
            y = torch.tensor(b, dtype=torch.float32).reshape(-1, 4).clamp(0, 1)
        return x, y


def collate(batch):
    xs, ys = zip(*batch)
    x = torch.stack(xs)
    try:
        return x, torch.stack(ys)
    except RuntimeError:  # detection: variable number of boxes
        return x, list(ys)


class VideoFrameDataset(torch.utils.data.Dataset):
    """Per-frame 2D segmentation of cine loops (every frame has a mask). One random frame per item."""

    def __init__(self, samples, train_dir: Path, size: int, repeats: int = 4, augment: bool = True):
        self.samples, self.root, self.size, self.repeats, self.augment = samples, Path(train_dir), size, repeats, augment

    def __len__(self):
        return len(self.samples) * self.repeats

    def __getitem__(self, i):
        r = self.samples[i % len(self.samples)]["rows"][0]
        frames, _ = C.load_video(self.root / r["video_path"])
        with np.load(self.root / r["mask_path"], allow_pickle=False) as z:
            masks = z["masks"]
        n_t = frames.shape[0]
        t = random.randrange(n_t) if self.augment else (i // len(self.samples)) * n_t // self.repeats
        x = torch.from_numpy(frames[t].astype(np.float32) / 255.0)[None, None]
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)[0]
        if self.augment:
            x = (x * (1 + random.uniform(-0.2, 0.2)) + random.uniform(-0.1, 0.1)).clamp(0, 1)
        return x, C.resize_mask(masks[t], self.size)


class VolumeDataset(torch.utils.data.Dataset):
    def __init__(self, samples, train_dir: Path, size: int):
        self.samples, self.root, self.size = samples, Path(train_dir), size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        r = self.samples[i]["rows"][0]
        vol, _ = C.load_volume_dhw(self.root / r["volume_path"])
        lab, _ = C.load_volume_dhw(self.root / r["mask_path"])
        x = torch.from_numpy(C.zscore_nonzero(vol))[None, None]
        x = F.interpolate(x, size=(self.size,) * 3, mode="trilinear", align_corners=False)[0]
        y = F.interpolate(torch.from_numpy(lab)[None, None], size=(self.size,) * 3, mode="nearest")[0, 0].long()
        return x, y


# ----------------------------------------------------------------------------- holdout metrics
def _dice_per_class(pred, y, n):
    out = []
    for c in range(1, n):
        a, b = pred == c, y == c
        den = a.sum().item() + b.sum().item()
        if den:
            out.append(2 * (a & b).sum().item() / den)
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ap50(dets_per_img, gts_per_img):
    """Average precision at IoU 0.5 (all-point interpolation)."""
    recs, n_gt = [], sum(len(g) for g in gts_per_img)
    for dets, gts in zip(dets_per_img, gts_per_img):
        used = set()
        for s, box in sorted(dets, key=lambda d: -d[0]):
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j not in used and _iou(box, g) > best:
                    best, bj = _iou(box, g), j
            tp = best >= 0.5
            if tp:
                used.add(bj)
            recs.append((s, tp))
    if not n_gt:
        return 0.0
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs]) if recs else np.zeros(0)
    fp = np.cumsum([not r[1] for r in recs]) if recs else np.zeros(0)
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1)
    ap, prev_r = 0.0, 0.0
    for k in range(len(rec)):
        ap += (rec[k] - prev_r) * prec[k:].max()
        prev_r = rec[k]
    return float(ap)


def macro_f1(y, p, n):
    f1 = []
    for c in range(n):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        if tp + fp + fn:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else 0.0


@torch.no_grad()
def evaluate(model, loader, otype, n, dev):
    """Holdout score (higher is better) and metrics, on the training grid."""
    model.eval()
    dices, ys, ps, dist, dets, gts = [], [], [], [], [], []
    for x, y in loader:
        out = model(x.to(dev))
        if otype == "segmentation":
            pred = out.argmax(1).cpu()
            for k in range(len(pred)):
                d = _dice_per_class(pred[k], y[k], n)
                if d:
                    dices.append(float(np.mean(d)))
        elif otype == "classification":
            ys += y.tolist()
            ps += out.argmax(1).cpu().tolist()
        elif otype == "regression":
            e = (out.cpu().view(len(out), -1, 2) - y.view(len(y), -1, 2)).norm(dim=-1)
            dist += e.mean(1).tolist()
        else:
            dets += M.centernet_decode(out.cpu(), k=20, min_score=0.01)
            gts += [g.tolist() for g in y]
    model.train()
    if otype == "segmentation":
        m = {"mean_dice": float(np.mean(dices)) if dices else 0.0}
        return m["mean_dice"], m
    if otype == "classification":
        m = {"macro_f1": macro_f1(ys, ps, n), "accuracy": float(np.mean(np.array(ys) == np.array(ps)))}
        return m["macro_f1"], m
    if otype == "regression":
        m = {"mean_point_error_rel": float(np.mean(dist))}  # fraction of the image size
        return -m["mean_point_error_rel"], m
    m = {"ap50": ap50(dets, gts)}
    return m["ap50"], m


# ----------------------------------------------------------------------------- main
def build_loaders(kind, spec, samples_tr, samples_ho, train_dir, cfg, workers, cache_dir=None):
    size = int(cfg.get("input_size", 256))
    bs = int(cfg["train"]["batch_size"])
    kw = dict(num_workers=workers, collate_fn=collate, persistent_workers=workers > 0)
    if kind == "image":
        tr = ImageDataset(samples_tr, spec, train_dir, size, augment=True, cache_dir=cache_dir)
        ho = ImageDataset(samples_ho, spec, train_dir, size, augment=False, cache_dir=cache_dir)
    elif kind == "video":
        tr = VideoFrameDataset(samples_tr, train_dir, size, int(cfg["train"].get("frames_per_case", 4)))
        ho = VideoFrameDataset(samples_ho, train_dir, size, 2, augment=False)
    else:
        tr, ho = VolumeDataset(samples_tr, train_dir, size), VolumeDataset(samples_ho, train_dir, size)
    return (torch.utils.data.DataLoader(tr, batch_size=bs, shuffle=True, drop_last=len(tr) > bs, **kw),
            torch.utils.data.DataLoader(ho, batch_size=bs, shuffle=False, **kw))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="tools/configs/<task_id>.yaml")
    ap.add_argument("--data", default="data/train", help="the official train split (data/train)")
    ap.add_argument("--out", default="runs/tools", help="runs are written to <out>/<task_id>/")
    ap.add_argument("--epochs", type=int, help="override train.epochs")
    ap.add_argument("--max-steps", type=int, help="stop after this many optimiser steps (smoke tests)")
    ap.add_argument("--limit", type=int, help="use at most N train and N//4 holdout cases (smoke tests)")
    ap.add_argument("--input-size", type=int, help="override input_size")
    ap.add_argument("--cache", type=Path, help="cache preprocessed 2D inputs under DIR (off by default)")
    ap.add_argument("--holdout-file", type=Path,
                    help="input paths to hold out, one per line; overrides the configured holdout fraction")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (no ImageNet download)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads of the main process (default: OMP_NUM_THREADS, else min(8, cores))")
    a = ap.parse_args(argv)
    # Containers often report the host's cores (e.g. 128) while the CPU quota is much lower; PyTorch then
    # starts one spinning OpenMP thread per host core and starves the data-loader workers (30x slower).
    if a.threads or not os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(a.threads or max(1, min(8, torch.get_num_threads())))

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.input_size:
        cfg["input_size"] = a.input_size
    tc = cfg["train"]
    seed = int(tc.get("seed", 2026))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train_dir = Path(a.data)
    from baseline.taskids import canonical_task_id
    tasks = C.load_tasks(train_dir)
    task = cfg["task_id"] = canonical_task_id(cfg["task_id"], tasks)  # old IDs still work
    spec = tasks[task]
    kind, otype, n = C.kind_of(spec), spec["output_type"], C.num_outputs(spec)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    samples = C.group_cases(C.read_manifest(train_dir, task), spec)
    if a.holdout_file:
        if not a.holdout_file.is_file():
            ap.error(f"--holdout-file not found: {a.holdout_file}")
        holdout_keys = {line.strip().replace("\\", "/").removeprefix("./")
                        for line in a.holdout_file.read_text(encoding="utf-8").split("\n") if line.strip()}
        s_tr = [s for s in samples if s["key"] not in holdout_keys]
        s_ho = [s for s in samples if s["key"] in holdout_keys]
        if not s_ho:
            ap.error(f"--holdout-file contains no input paths for task {task}")
        if not s_tr:
            ap.error(f"--holdout-file leaves no training inputs for task {task}")
    else:
        s_tr, s_ho = C.holdout_split(samples, float(tc.get("holdout", 0.15)), seed)
        if not s_ho:
            ap.error(f"global holdout threshold selected no inputs for task {task}; use --holdout-file")
    if a.limit:
        s_tr, s_ho = s_tr[:a.limit], s_ho[:max(2, a.limit // 4)]
    out = Path(a.out) / task
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout.json").write_text(json.dumps({"task_id": task, "seed": seed,
                                                  "holdout_file": str(a.holdout_file) if a.holdout_file else None,
                                                  "train_keys": [s["key"] for s in s_tr],
                                                  "holdout_keys": [s["key"] for s in s_ho],
                                                  "holdout_case_ids": [s["case_id"] for s in s_ho]}, indent=1))
    print(f"[{task}] {kind}/{otype} classes/points={n} train={len(s_tr)} holdout={len(s_ho)} device={dev}", flush=True)

    cache_dir = a.cache / task / str(int(cfg.get("input_size", 256))) if a.cache and kind == "image" else None
    tr_dl, ho_dl = build_loaders(kind, spec, s_tr, s_ho, train_dir, cfg, a.workers, cache_dir)
    model = M.build_model(kind, otype, n, cfg, pretrained=not a.no_pretrained).to(dev)
    lr, wd = float(tc["lr"]), float(tc.get("weight_decay", 1e-4))
    if kind == "image":  # encoder at the base LR, decoder + head at head_lr_mult x LR (as in the original code)
        enc = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc}
        rest = [p for p in model.parameters() if id(p) not in enc_ids]
        groups = [{"params": enc, "lr": lr}, {"params": rest, "lr": lr * float(tc.get("head_lr_mult", 10))}]
    else:
        groups = [{"params": model.parameters(), "lr": lr}]
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    epochs = int(tc["epochs"])
    total = epochs * max(1, len(tr_dl))
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    def loss_fn(o, y):
        if otype == "segmentation":
            return M.seg_loss(o, y.to(dev), n)
        if otype == "classification":
            return F.cross_entropy(o.float(), y.to(dev))
        if otype == "regression":
            return F.mse_loss(o.float(), y.to(dev)) * 20.0
        return M.centernet_loss(o, y)

    best, step, t0 = -float("inf"), 0, time.time()
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, y in tr_dl:
            loss = loss_fn(model(x.to(dev)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot, nb, step = tot + loss.item(), nb + 1, step + 1
            if a.max_steps and step >= a.max_steps:
                break
        score, metrics = evaluate(model, ho_dl, otype, n, dev)
        rec = {"epoch": ep, "step": step, "train_loss": round(tot / max(nb, 1), 5), "holdout": metrics,
               "time_s": round(time.time() - t0, 1)}
        if score > best:
            best = score
            torch.save({"task_id": task, "spec": spec, "kind": kind, "config": cfg, "state_dict": model.state_dict(),
                        "epoch": ep, "holdout": metrics}, out / "best.pt")
            rec["saved"] = True
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    log.close()
    print(f"[{task}] best holdout score {best:.4f} -> {out / 'best.pt'} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
