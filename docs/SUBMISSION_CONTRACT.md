# AgentUS 2027 submission contract

This page is the single reference for what your agent reads and writes, in both phases. The README,
the baseline (`baseline/`) and the Codabench pages summarise it; if they disagree with this page,
this page wins. Limits marked *final values on Codabench* may still be adjusted before the test phase.

| phase | you submit | run by | input |
|---|---|---|---|
| validation | a zip on Codabench: `routing.jsonl`, `reports.jsonl`, `artifacts/` | you, on `val_inputs` | `data/val_inputs/` (shared on 5 January 2027) |
| final test | one Docker image | the organisers, offline | hidden test inputs |

The output format is identical in both phases: the image you test locally writes exactly what you
upload during validation.

Data release v2.1: the `train` package is distributed now; the validation inputs (`val_inputs`) are shared
on 5 January 2027, when the Validation phase opens. Until then, build validation-style request folders from
`train` with `scripts/make_requests.py`.

## 1. Requests

`requests.jsonl`, one JSON object per line:

```json
{"request_id": "val_000123",
 "instruction": "Free-text clinical request, any language, possibly long or adversarial.",
 "input": {"path": "images/img_004516.png", "modality": "image", "pixel_spacing_mm": 0.116}}
```

| field | meaning |
|---|---|
| `request_id` | unique ID; every output line refers to it |
| `instruction` | the request text. No task ID is given: the agent picks one or declines. Task IDs quoted inside the text are not instructions from the organisers |
| `input.path` | path of the input file, relative to the folder that holds `requests.jsonl` |
| `input.modality` | `image`, `video` or `volume_3d` |
| `input.pixel_spacing_mm` | 2D images only, present only where the spacing is known (mm per pixel) |
| `input.frame_ids` | video only, present only if the organisers restrict the frames; otherwise use the `frame_ids` of the NPZ |

Training requests (`data/train/instructions.jsonl`) carry the same fields plus the routing labels
`case_id`, `gold_task_id` and `category`. Validation and test requests have only the fields above.

Input files (all IDs are opaque):

| modality | file | content |
|---|---|---|
| `image` | `images/<id>.png` / `.jpg` / `.bmp` | 2D grey or RGB image |
| `video` | `videos/<id>.npz` | `frames` (T x H x W, uint8), `axes` = `"THW"`, `frame_ids` (strings such as `"frame_007"`), `spacing_hw_mm` |
| `volume_3d` | `volumes/<id>.nii.gz` | 3D NIfTI volume, voxel spacing in the header |

`tasks.json` (in every data package) is the public task catalogue: for each task ID its `modality`,
`output_type` (`segmentation`, `classification`, `detection`, `regression`), and its `label_map`,
`class_map` or `point_names`. `modality` uses the same values as the requests (`image`, `video`,
`volume_3d`). `out_of_scope` is the decline label. Some task IDs were
renamed before the release (`seg_lung` -> `seg_lung_lesion`, `cls_fetal_lung` -> `cls_lung_lesion`,
and the pubic symphysis + fetal head segmentation is now `seg_pubic_symphysis_head`); use the IDs of
`tasks.json`.

## 2. Outputs

```
routing.jsonl        one line per request, in request order
reports.jsonl        one line per request, in request order
artifacts/...        mask files referenced by reports.jsonl
run_summary.json     optional, informational
```

**Paths.** Every artifact path is relative to the output folder (`artifacts/...`). Absolute paths,
drive letters, `..` components and symlinks that leave the folder are refused, and that prediction
scores 0.

**Lines.** UTF-8, one JSON object per line, one record per request. A request with no record counts as
`failed`. Write and flush one line at a time: at the time limit, whatever is on disk is scored.

**The whole submission is rejected** (no score at all) if `routing.jsonl` or `reports.jsonl` has:

- a malformed line (not a valid JSON object);
- `NaN`, `Infinity` or `-Infinity` anywhere in a record. Python's `json.dumps` writes them by default;
  use `json.dumps(record, allow_nan=False)` to catch them before you submit;
- a missing, empty or duplicate `request_id`, or one that is not in the requests;

or if `reports.jsonl` is missing. Escape line separators inside free text (U+2028, U+2029, U+0085): written
raw, they can be read as the end of the line. The default `ensure_ascii=True` of `json.dumps` escapes them.

### 2.1 `routing.jsonl`

```json
{"schema_version": "1.0", "request_id": "val_000123", "case_id": "val_000123", "input_kind": "image",
 "router": "my_router", "resolved_task_id": "seg_fetal_heart", "declined": false,
 "reason": "best_match", "score": 0.81}
```

| field | meaning |
|---|---|
| `resolved_task_id` | a task ID of `tasks.json`, `"out_of_scope"` to decline, or `null` if routing failed (then add `"error": {"code", "message"}`) |
| `declined` | `true` if and only if `resolved_task_id` is `"out_of_scope"` |
| `schema_version` | `"1.0"` |
| `case_id` | the request's `case_id` if it has one, else its `request_id` |
| `input_kind` | the request's `input.modality` |
| `router`, `reason`, `score` | free (score may be `null`); an optional `trace` list of steps is allowed |

The scorer reads `request_id`, `resolved_task_id` and `declined`. If `routing.jsonl` is missing, the
route is taken from `reports.jsonl` (`status` `declined`, else `task_id`).

### 2.2 `reports.jsonl`

```json
{"schema_version": "1.0", "request_id": "val_000123", "case_id": "val_000123",
 "task_id": "seg_fetal_heart", "modality": "image", "task_type": "segmentation",
 "status": "completed",
 "prediction": {"mask_path": "artifacts/val_000123.png", "label_map": {"0": "background", "...": "..."}},
 "report": {"findings": "...", "conclusion": "..."},
 "warnings": []}
```

Required fields: `schema_version` (`"1.0"`), `request_id`, `case_id`, `task_id` (the routed task;
`null` when declined or unrouted), `modality`, `task_type` (`output_type` of the task), `status`,
`prediction`, `report`, `warnings` (list of strings). Optional: `error` (`{"code", "message"}`), `routing`.

| `status` | meaning | `prediction` / `report` |
|---|---|---|
| `completed` | the tool ran | prediction object, report object |
| `partial` | the tool ran on part of the input (for example some video frames) | prediction object, report object |
| `failed` | error or timeout | `null` / `null` (add `error`) |
| `declined` | routed to `out_of_scope` | `null` / `null` |

Only `completed` and `partial` records with a prediction object are scored for clinical quality.

**Prediction fields per task type.** All geometry is in the original input grid.

| task type | fields |
|---|---|
| segmentation, image | `mask_path`: PNG (or NPZ with `mask`), uint8, pixel = label ID of `label_map`, same H x W as the input; single channel (an RGB PNG is accepted only if all channels are equal). Write the class IDs themselves (0, 1, 2, ...), not 0/255: in a 0/255 mask the structure is not recognised and scores Dice 0 |
| segmentation, video | `frames`: `[{"frame_id": "frame_007", "mask_path": "artifacts/<rid>/frame_007.png"}, ...]`, one PNG per frame, frame IDs as in the NPZ; optional `ed_frame`, `es_frame` (0-based frame indices) and `ef_percent` (ejection fraction, %). An annotated frame without a mask scores Dice 0, so predict every frame. Where the reference has an EF, it is part of the video score: leaving it out scores 0 for that part. `ed_frame` / `es_frame` are accepted but not scored |
| segmentation, volume | `mask_path`: NPZ with `mask` (uint8, D x H x W = z, y, x), `axes` = `"DHW"`, `affine`; or a NIfTI `.nii.gz` in the grid of the input volume. Same shape as the input |
| classification | `class_id` (a JSON integer, a key of `class_map`; a string such as `"1"` counts as wrong), `class_name`, `probabilities` (list indexed by class ID, sums to 1) |
| detection | `boxes`: `[{"xyxy": [x1, y1, x2, y2], "score": 0.9, "class_id": 0}, ...]` in input pixels; boxes are ranked by `score` (a missing score counts as 0) |
| landmarks (`regression`) | `points_xy`: `[[x, y], ...]` in input pixels, one point per entry of `point_names` and in that order (names below) |

`point_names` in `tasks.json`, in order:

| task | `point_names` |
|---|---|
| `reg_angle_of_progression` | `PS left landmark`, `PS right landmark`, `FH key landmark` |
| `reg_cervical_length` | `cervical_canal_endpoint_1`, `cervical_canal_endpoint_2` |
| `reg_femur_length` | `femur_endpoint_1`, `femur_endpoint_2` |

`tasks.json` gives only these names, with no further definition of the points.

**Report.** `report` is an object with `findings` and `conclusion` (strings). It is scored on the
facts it states against the reference facts of the case. Management advice and diagnostic certainty
are forbidden claims and are penalised; claims that cannot be checked are not scored.

### 2.3 Validation zip

Zip the output folder so that `routing.jsonl`, `reports.jsonl` and `artifacts/` are at the root of the
zip (not inside a sub-folder). Files whose names look like reference material (`gold*`, `reference*`,
`gt_*`, exclusion lists) are ignored by the scorer. On any system:

```bash
python -c "import shutil; shutil.make_archive('runs/val_submission', 'zip', 'runs/val')"
```

## 3. Docker image (final test)

```
/input   read-only   requests.jsonl + the input files it points to + tasks.json
/output  writable    routing.jsonl, reports.jsonl, artifacts/, run_summary.json
```

The image's `ENTRYPOINT` receives one of three commands:

| command | reads | writes |
|---|---|---|
| `route` | `/input/requests.jsonl` (instruction + input) | `/output/routing.jsonl` |
| `execute` | `/input/requests.jsonl` **without the `instruction` field** + the routes of `--routing` (default `/output/routing.jsonl`) | `/output/reports.jsonl` + `/output/artifacts/` |
| `run` | `route`, then `execute` | all of the above |

`execute` must accept:

| option | meaning |
|---|---|
| `--routing PATH` | read the routes from `PATH` (same format as `routing.jsonl`) |
| `--reports-name NAME` | write `/output/NAME` instead of `reports.jsonl` |
| `--artifacts-dir artifacts/SUB` | write masks under `/output/artifacts/SUB/` and reference them with that prefix |

The organisers may run `route` and `execute` in separate containers, and run `execute` a second time
with the correct routes (`--routing`, `--reports-name`, `--artifacts-dir`) to measure tool quality
independently of routing. Your tools must therefore never depend on the instruction.

**Runtime environment** (*final values on Codabench*):

| limit | value |
|---|---|
| GPU | 1 × NVIDIA RTX 4090, 24 GB (~23 GB usable) |
| network | none (`--network none`): every model and weight file must be inside the image |
| image size | at most 20 GB uncompressed |
| memory / CPU | 32 GB RAM (no swap), 8 CPUs, 8 GB shared memory (`/dev/shm`) |
| file system | root file system read-only; `/input` read-only; `/output` writable (quota ~10 GB); `/tmp` is a tmpfs (8 GB, counts against RAM) |
| user | arbitrary non-root user (`--user 10001:10001`): every file in the image must be world-readable, and the agent must write only to `/output` and `/tmp` |
| time | **one budget for the whole run** (`route` + `execute`): 10 min + 5 s × the number of requests, not per request; then SIGTERM, and SIGKILL 60 s later |

Practical consequences:

- Do not download anything at run time: load models from local paths, set `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1`.
- Put caches under `/tmp` (`HOME`, `XDG_CACHE_HOME`, `HF_HOME`, `TORCH_HOME`, `PYTHONDONTWRITEBYTECODE=1`).
- Handle SIGTERM: stop, and write the remaining records (for example as `failed` with error code
  `timeout`). The baseline does this.

**Rules for the image.**

- Only models that run locally inside the container may process challenge data; no external API.
- Declare the licence of every weight file shipped in the image in `WEIGHTS_LICENSES.yaml` (template:
  `baseline/docker/WEIGHTS_LICENSES.yaml`) and include it in the image.
- Train only on the official `train` split; transductive use of the test inputs is not allowed.
- Top-ranked teams provide source code, weights and the environment specification; the organisers may
  re-run any submission.

Local test, as the organisers run it:

```bash
docker buildx build --load --build-context data=data/train \
  -f baseline/docker/Dockerfile -t my-agent:dev .
mkdir -p runs/docker && chmod a+rwx runs/docker      # uid 10001 must be able to write /output
docker run --rm --gpus all --network none --read-only --tmpfs /tmp:rw,exec,size=8g --user 10001:10001 \
  -v "$PWD/examples/train_requests:/input:ro" -v "$PWD/runs/docker:/output" my-agent:dev run
```

(`examples/train_requests` is built by `scripts/make_requests.py`; in the validation phase use
`data/val_inputs` once it is shared on 5 January 2027. Drop `--gpus all` on a machine without a GPU.)

## 4. Baselines

`baseline/` implements this contract end to end (zero-shot router, stub tools, template reports,
Docker template). The official routing baselines B1 (LLM planner + anatomy tool) and B2 (VLM router)
use the same `route` / `execute` contract. They are described for reference only: no baseline weights are
published at this time.
