"""Models and losses of the task-tool baseline.

``TaskModel2D`` is a single-task version of the multi-task model factory of a co-organiser's
task-tool baseline: a pip-installable encoder from
segmentation-models-pytorch, a shared FPN decoder for dense tasks (segmentation, detection) and a light
head per task type (FPN segmentation head; avg-pool classification head; avg-pool + linear landmark
regression head). Detection uses a CenterNet-style heatmap head on the FPN features (the original code
also contains a CenterNet head and loss), so several boxes per image are supported.

``UNet2D`` (per-frame video segmentation) is the plain U-Net of the organisers' cine-loop baseline.
``UNet3D`` is a small 3D U-Net that replaces the transformer of the original 3D pipeline; the rest of
that pipeline (128^3 resampling, non-zero z-score, Dice loss, AdamW) is kept.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


# ----------------------------------------------------------------------------- 2D image tasks
class CenterNetHead(nn.Module):
    """Heatmap (1 channel per class) + box size (w, h, normalised to the input) at FPN stride 4."""

    def __init__(self, in_ch: int, n_classes: int = 1, mid: int = 128):
        super().__init__()
        self.hm = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(mid, n_classes, 1))
        self.wh = nn.Sequential(nn.Conv2d(in_ch, mid, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(mid, 2, 1))
        nn.init.constant_(self.hm[-1].bias, -2.19)  # prior 0.1, standard CenterNet init

    def forward(self, x):
        return torch.cat([self.hm(x), torch.sigmoid(self.wh(x))], 1)


class RegressionHead(nn.Module):
    """Landmarks as (x, y) pairs normalised to [0, 1] of the image (as in the original code)."""

    def __init__(self, in_ch: int, n_points: int):
        super().__init__()
        self.pool, self.fc = nn.AdaptiveAvgPool2d(1), nn.Linear(in_ch, n_points * 2)

    def forward(self, x):
        return self.fc(self.pool(x).flatten(1))


class TaskModel2D(nn.Module):
    def __init__(self, output_type: str, n_out: int, encoder: str = "resnet34", encoder_weights: str | None = "imagenet"):
        super().__init__()
        import segmentation_models_pytorch as smp
        from segmentation_models_pytorch.base import ClassificationHead, SegmentationHead
        fpn = smp.FPN(encoder_name=encoder, encoder_weights=encoder_weights, in_channels=3, classes=1)
        self.output_type = output_type
        self.encoder = fpn.encoder
        self.decoder = fpn.decoder if output_type in ("segmentation", "detection") else None
        if output_type == "segmentation":
            self.head = SegmentationHead(self.decoder.out_channels, n_out, kernel_size=3, upsampling=4)
        elif output_type == "detection":
            self.head = CenterNetHead(self.decoder.out_channels, n_out)
        elif output_type == "classification":
            self.head = ClassificationHead(self.encoder.out_channels[-1], n_out, pooling="avg", dropout=0.2)
        elif output_type == "regression":
            self.head = RegressionHead(self.encoder.out_channels[-1], n_out)
        else:
            raise ValueError(f"unknown output type {output_type!r}")

    def forward(self, x):
        feats = self.encoder(x)
        if self.decoder is not None:
            return self.head(self.decoder(feats))
        return self.head(feats[-1])


# ----------------------------------------------------------------------------- U-Nets (video frames, volumes)
def _block(cin, cout, conv, norm):
    return nn.Sequential(conv(cin, cout, 3, padding=1, bias=False), norm(cout), nn.ReLU(inplace=True),
                         conv(cout, cout, 3, padding=1, bias=False), norm(cout), nn.ReLU(inplace=True))


class _UNet(nn.Module):
    def __init__(self, dims, in_channels, num_classes, base, depth):
        super().__init__()
        conv, norm, up, pool = ((nn.Conv2d, nn.BatchNorm2d, nn.ConvTranspose2d, nn.MaxPool2d) if dims == 2 else
                                (nn.Conv3d, nn.InstanceNorm3d, nn.ConvTranspose3d, nn.MaxPool3d))
        if dims == 3:
            norm = lambda c: nn.InstanceNorm3d(c, affine=True)  # noqa: E731  (batch size 1 in 3D)
        ch = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList([_block(in_channels, ch[0], conv, norm)] +
                                  [_block(ch[i - 1], ch[i], conv, norm) for i in range(1, depth)])
        self.up = nn.ModuleList([up(ch[i], ch[i - 1], 2, stride=2) for i in range(depth - 1, 0, -1)])
        self.dec = nn.ModuleList([_block(ch[i - 1] * 2, ch[i - 1], conv, norm) for i in range(depth - 1, 0, -1)])
        self.head = conv(ch[0], num_classes, 1)
        self.pool = pool(2)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else self.pool(x))
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


class UNet2D(_UNet):
    def __init__(self, in_channels=1, num_classes=4, base=32, depth=5):
        super().__init__(2, in_channels, num_classes, base, depth)


class UNet3D(_UNet):
    def __init__(self, in_channels=1, num_classes=3, base=16, depth=4):
        super().__init__(3, in_channels, num_classes, base, depth)


def build_model(kind: str, output_type: str, n_out: int, cfg: dict, pretrained: bool = True) -> nn.Module:
    m = cfg.get("model", {})
    if kind == "image":
        w = m.get("encoder_weights", "imagenet") if pretrained else None
        return TaskModel2D(output_type, n_out, m.get("encoder", "resnet34"), None if w in (None, "none") else w)
    if kind == "video":
        return UNet2D(1, n_out, m.get("base_channels", 32), m.get("depth", 5))
    if kind == "volume":
        return UNet3D(1, n_out, m.get("base_channels", 16), m.get("depth", 4))
    raise ValueError(kind)


# ----------------------------------------------------------------------------- losses
def dice_loss(logits, y, n):
    """Soft Dice over the foreground classes (dims after the class axis are spatial, 2D or 3D)."""
    p = logits.float().softmax(1)
    oh = F.one_hot(y, n).movedim(-1, 1).float()
    dims = (0,) + tuple(range(2, p.ndim))
    inter = (p * oh).sum(dims)
    den = p.sum(dims) + oh.sum(dims)
    return 1 - ((2 * inter + 1) / (den + 1))[1:].mean()


def seg_loss(logits, y, n):
    return F.cross_entropy(logits.float(), y) + dice_loss(logits, y, n)


def centernet_targets(boxes_list, grid: int, sigma_scale: float = 6.0):
    """boxes in [0, 1] xyxy -> heatmap (B,1,G,G), size target (B,2,G,G), size mask (B,1,G,G)."""
    b = len(boxes_list)
    hm = torch.zeros(b, 1, grid, grid)
    wh = torch.zeros(b, 2, grid, grid)
    mask = torch.zeros(b, 1, grid, grid)
    yy, xx = torch.meshgrid(torch.arange(grid).float(), torch.arange(grid).float(), indexing="ij")
    for i, boxes in enumerate(boxes_list):
        for x1, y1, x2, y2 in boxes.tolist():
            cx, cy = (x1 + x2) / 2 * grid, (y1 + y2) / 2 * grid
            ix, iy = min(int(cx), grid - 1), min(int(cy), grid - 1)
            sx = max((x2 - x1) * grid / sigma_scale, 0.8)
            sy = max((y2 - y1) * grid / sigma_scale, 0.8)
            g = torch.exp(-((xx - ix) ** 2 / (2 * sx ** 2) + (yy - iy) ** 2 / (2 * sy ** 2)))
            hm[i, 0] = torch.maximum(hm[i, 0], g)
            hm[i, 0, iy, ix] = 1.0
            wh[i, :, iy, ix] = torch.tensor([x2 - x1, y2 - y1])
            mask[i, 0, iy, ix] = 1.0
    return hm, wh, mask


def centernet_loss(out, boxes_list, wh_weight: float = 5.0):
    """Penalty-reduced focal loss on the heatmap + L1 on the box size at object centres."""
    grid = out.shape[-1]
    hm_t, wh_t, m = (t.to(out.device) for t in centernet_targets(boxes_list, grid))
    p = torch.sigmoid(out[:, :1].float()).clamp(1e-4, 1 - 1e-4)
    pos = hm_t.eq(1).float()
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p ** 2 * (1 - hm_t) ** 4 * (1 - pos)
    n_pos = pos.sum().clamp(min=1)
    focal = -(pos_l.sum() + neg_l.sum()) / n_pos
    size = (F.l1_loss(out[:, 1:3].float(), wh_t, reduction="none") * m).sum() / m.sum().clamp(min=1)
    return focal + wh_weight * size


@torch.no_grad()
def centernet_decode(out, k: int = 10, min_score: float = 0.05):
    """(B, 3, G, G) -> per image a list of (score, [x1, y1, x2, y2] in [0, 1])."""
    hm = torch.sigmoid(out[:, :1].float())
    keep = (F.max_pool2d(hm, 3, stride=1, padding=1) == hm).float()
    hm = hm * keep
    b, _, g, _ = hm.shape
    res = []
    for i in range(b):
        scores, idx = hm[i, 0].flatten().topk(min(k, g * g))
        dets = []
        for s, j in zip(scores.tolist(), idx.tolist()):
            if s < min_score:
                break
            cy, cx = divmod(j, g)
            w, h = out[i, 1, cy, cx].item(), out[i, 2, cy, cx].item()
            x, y = (cx + 0.5) / g, (cy + 0.5) / g
            dets.append((s, [max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)]))
        res.append(dets)
    return res
