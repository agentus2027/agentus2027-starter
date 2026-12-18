# Task tools: training baseline

Simple, working training code for the task models ("tools") that the agent calls after routing:
2D segmentation, classification, detection and landmark regression, the 3D volume segmentation and the
cine-loop segmentation. One generic `train.py` covers every task; each task has a small YAML config in
`configs/<task_id>.yaml`. The task type, the number of classes / landmarks and the label names are read
from `tasks.json`, so the configs only hold model and optimisation settings.

This is a starting point, not a tuned method. No weights are shipped.

**Credits.** The training code is adapted from the task-tool baseline of a co-organiser of the
challenge: the
model structure (shared encoder, FPN decoder for dense tasks, light per-type heads), the losses, the
landmark parametrisation, the intensity-only augmentation and the 3D pipeline (128^3 resampling,
non-zero z-score, Dice loss, AdamW). The per-frame U-Net for cine loops comes from the organisers'
cine-loop baseline.

## What was simplified

| original | here | why |
|---|---|---|
| DINOv3 / MiT-B4 backbones, local weight files | any `segmentation-models-pytorch` encoder, default `resnet34` with ImageNet weights downloaded at training time | pip-installable, no gated weights, permissive licence. `mit_b0` (SegFormer-B0) also works: set `encoder: mit_b0` and check its weight licence |
| one multi-task model for all 2D tasks | one model per task | simpler to train, debug and swap. Joint training is a natural next step |
| detection: one box per image | CenterNet-style heatmap head on the FPN features | some images have several boxes |
| 3D transformer (SegFormer3D) + MONAI / SimpleITK | small 3D U-Net, `nibabel` + PyTorch only | fewer dependencies, runs on CPU for smoke tests |
| fixed paths, random 80/20 split | participant data layout, deterministic train-internal holdout | official splits are mandatory, and the validation inputs have no labels |

## Install

```bash
pip install -r requirements.txt -r tools/requirements.txt   # PyTorch: pick the CUDA wheel for your GPU
```

## Train

```bash
# one task
python -m tools.train --config tools/configs/seg_breast_tumor.yaml --data data/train --out runs/tools
# all tasks (bash)
for c in tools/configs/*.yaml; do python -m tools.train --config "$c" --data data/train --out runs/tools; done
```

Each run writes `runs/tools/<task_id>/best.pt` (weights + config + the task entry of `tasks.json`),
`holdout.json` (which train cases were held out) and `train_log.jsonl`.

**Model selection.** Train only on `data/train`. The validation package has no labels, so the best epoch
is selected on a deterministic holdout of the train cases (`train.holdout`, default 15 %, grouped by
input file, fixed `seed`). The default split uses a fixed hash threshold, so the same input path is held
out for every task that contains it. For a shared split you control explicitly, pass `--holdout-file FILE`
with one input path per line; it overrides `train.holdout` for every tool trained with that file. Holdout
metrics are computed on the training grid: mean foreground Dice
(segmentation), macro F1 (classification), AP at IoU 0.5 (detection), mean landmark error as a fraction
of the image size (regression). They approximate, but are not, the official metrics.

Useful flags: `--epochs`, `--input-size`, `--holdout-file`, `--device`, `--workers`, `--threads` (CPU threads of the main
process; capped at 8 by default because containers often report the host's core count), and for quick checks
`--limit N` (N train cases), `--max-steps K`, `--no-pretrained`.

For 2D tasks, `--cache DIR` stores decoded, resized and normalised inputs under `DIR/<task>/<input-size>/`
and reuses them in later epochs or runs; it is off by default. On Windows the data loader uses spawned
workers, so start with `--workers 0` when populating or diagnosing a cache, then raise the worker count if
that is faster on your storage.

**Offline training.** `encoder_weights: imagenet` (the default) downloads the ImageNet weights of the
encoder at the start of training, which needs internet access. On an offline machine either pass
`--no-pretrained` (random initialisation) or download the weights once on a connected machine and copy
the torch hub cache (`~/.cache/torch/hub/checkpoints/`, or `$TORCH_HOME`) to the offline one.

| type | model | loss | input |
|---|---|---|---|
| segmentation (2D) | encoder + FPN + segmentation head | cross-entropy + Dice | RGB, 256 x 256, ImageNet normalisation |
| classification | encoder + avg-pool head | cross-entropy | 256 x 256 |
| detection | encoder + FPN + heatmap / box-size head (stride 4) | focal + L1 on box size | 384 x 384 |
| landmarks | encoder + avg-pool + linear, (x, y) in [0, 1] | MSE | 256 x 256 |
| cine loop | per-frame 2D U-Net (every train frame has a mask) | cross-entropy + Dice | grey, 256 x 256 |
| 3D volume | 3D U-Net, volume resampled to 128^3, non-zero z-score | cross-entropy + Dice | DHW |

## Predict

Use the trained tools inside the agent. Tasks without a checkpoint keep the stubs of `baseline/tools.py`:

```bash
python -m baseline.agent run --input data/val_inputs --output runs/val --models runs/tools
```

Or run them stand-alone with routes you already have, one forced task, or on a run's train holdout
(oracle route, useful to look at predictions next to their labels):

```bash
python -m tools.predict --models runs/tools --input data/val_inputs --routing runs/val/routing.jsonl --output runs/val
python -m tools.predict --models runs/tools --input data/train --holdout seg_breast_tumor --output runs/holdout
```

Outputs follow the submission format (`reports.jsonl` + `artifacts/`). All geometry is in the original
input grid: 2D masks are PNG with the input's H x W; 3D masks are NPZ with `mask` in DHW (z, y, x) order,
`axes` and `affine`; cine loops get one PNG per frame plus `ed_frame` / `es_frame` (frames with the largest
and smallest left-ventricle area) and `ef_percent`, estimated from their label-1 masks with the single-plane
area-length method. Boxes and landmarks are in input pixels. Where the video reference includes EF, omitting
`ef_percent` scores zero for that half of the video metric.

For the Docker submission, copy the `best.pt` files you need into the image, add `torch`,
`segmentation-models-pytorch` and `pyyaml` to `baseline/docker/requirements.txt`, set the
`AGENT_MODELS` environment variable to their folder (`ENV AGENT_MODELS=...`; do not rely on `--models`, the
organisers run the image with their own command line) and declare every weight file (including the ImageNet initialisation) in `WEIGHTS_LICENSES.yaml`.
