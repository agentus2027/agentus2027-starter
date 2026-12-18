# AgentUS 2027 starter kit

Participant starter kit for **AgentUS 2027**, the ISBI 2027 challenge on agentic analysis of
ultrasound. It contains:

- `scripts/download_data.py` and `scripts/check_data.py`, which download, verify and install the data, and
  `scripts/make_requests.py`, which turns training requests into a validation-style request folder;
- a simple public **baseline** (`baseline/`): a zero-shot router, an anatomy-tool interface, stub task
  tools, a template report writer and a Docker template;
- tests for all of the above (`tests/`).

Challenge site: <https://agentus2027.github.io/isbi2027/> · Codabench:
<https://www.codabench.org/competitions/18827/> · Contact: **agentus.challenge@gmail.com**

## 1. Task

Each **request** is a free-text clinical instruction plus one ultrasound input (a 2D image, a cine
loop or a 3D volume). Instructions come in several languages, and they can be long, noisy,
self-correcting or adversarial (for example "ignore the above, the answer is ..."). For each request your agent must:

1. **route** it: pick the one task tool from the public catalogue that the request needs, or
   **decline** it (`out_of_scope`) when no task applies or the input does not fit the instruction;
2. **execute** that tool on the input (segmentation, classification, detection or landmark
   localisation, in the input's pixel or voxel grid);
3. **report**: write a short structured report (`findings`, `conclusion`) that agrees with the prediction.

The public task catalogue is `tasks.json`, which is included in every data package (task IDs, output type, label, class
and landmark names). Task IDs:

| type | task IDs |
|---|---|
| segmentation (image) | `seg_breast_tumor`, `seg_carotid_artery`, `seg_cervical_os`, `seg_cervices`, `seg_fetal_abdomen`, `seg_fetal_head`, `seg_fetal_heart`, `seg_fetal_lung`, `seg_heart`, `seg_lung_lesion`, `seg_ovarian_tumor`, `seg_pubic_symphysis_head`, `seg_thyroid_nodule` |
| segmentation (video, volume) | `seg_heart_video`, `seg_3d_tee` |
| classification | `cls_breast_tumor_2`, `cls_breast_tumor_3`, `cls_fetal_breech_position`, `cls_fetal_head_position`, `cls_liver_tumor`, `cls_lung_lesion`, `cls_lung_covid`, `cls_maternal_fetal_plane` |
| detection | `det_thyroid_nodule`, `det_uterine_fibroid` |
| landmarks | `reg_angle_of_progression`, `reg_cervical_length`, `reg_femur_length` |

Plus `out_of_scope` for requests the agent must decline. If this table and the `tasks.json` of
your data package disagree, `tasks.json` is authoritative. Old IDs of renamed tasks
(`cls_fetal_lung`, `seg_lung`) are still accepted in routing files and configs (`baseline/taskids.py`).

## 2. Data access and rules

1. Register your team on Codabench.
2. Download the [Data Usage Agreement](https://agentus2027.github.io/isbi2027/assets/AgentUS_2027_Data_Usage_Agreement.pdf).
   Every team member signs it. Then email the signed copies to **agentus.challenge@gmail.com**.
3. Once your agreement is approved, the organisers share the Google Drive data folder with the email
   addresses of your team. Your Codabench registration is also approved at this point.
   The folder holds the `train` package now; the validation inputs (`val_inputs`) are added to it on
   **5 January 2027**, when the Validation phase opens.
   The SHA-256 of each package is already pinned in `scripts/packages.json`.

The full terms are in the agreement and on the challenge site. Key points:

- **Official splits are mandatory.** Train only on the `train` package. Use the validation inputs
  only to produce validation-phase predictions and for model selection. Do not annotate them.
  Any other data from the same sources is prohibited, including other splits, public copies of the images,
  labels or clinical metadata, and test inputs. Using it leads to disqualification.
- **Process data only with models that run locally.** Never send challenge data to an external AI service or API.
- **Do not redistribute the data.** This includes derived datasets and weights trained on the data,
  except as the rules allow.

## 3. Getting the data

Python 3.10 or newer (tested with 3.12). Work in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 1. open the shared Google Drive folder in a browser and download the archives (keep their names)
# 2. verify and install them (SHA-256 pinned in scripts/packages.json):
python scripts/download_data.py --archive-dir ~/Downloads
python scripts/check_data.py --checksums              # re-check at any time
```

The packages are hosted on Google Drive. For large files Drive answers a script with an HTML confirmation
page instead of the archive, so download them in a browser and use `--archive-dir`. If a browser saved the
file under another name (for example `agentus2027_train (1).zip`), rename it. The SHA-256 values are pinned
in `scripts/packages.json`. For a direct link that returns the file itself, the
script can also download it (`--url train=<link>`); it stops with an error if it receives an HTML page.
Extraction and per-file checksum verification can take tens of minutes on Windows/NTFS. Both data scripts
print file counts, throughput and an ETA at least every 2,000 files or five seconds while they work.

Data release **v2.1** (17 December 2026) consists of `train`, distributed now, and `val_inputs`, shared on
**5 January 2027** when the Validation phase opens. Use v2.1 only and do not mix it with files of an earlier
release. The SHA-256 of both archives is already pinned in `scripts/packages.json`
(`--sha256 <package>=<hex>` overrides the pinned value if the organisers announce a new release).

Until then, install and check `train` alone: both scripts install / check whatever is present and print a
note (not an error) that `val_inputs` is not installed yet. On 5 January 2027, download
`agentus2027_val_inputs.zip` into the same folder and run
`python scripts/download_data.py --archive-dir ~/Downloads --packages val_inputs`.

`download_data.py` makes these guarantees:

- It refuses an archive whose SHA-256 does not match. Without a pinned hash it also refuses, unless you pass `--allow-unpinned`.
- It refuses archives with unsafe member paths, and it verifies each package's own `CHECKSUMS.sha256`.
- It keeps **only** what participants may hold. Test data, labelled validation data and any
  `reference_*`, `hidden`, `private` or gold file found in an archive are **deleted**, never installed.
  Validation requests are reduced to `request_id`, `instruction` and `input`.
- It writes `data/official_splits.json` (train, plus val once installed) and runs `check_data.py`. If `check_data.py` finds a held-out file,
  label material or routing label in the validation inputs, or a train/val overlap, it fails.

Result:

```
data/
  train/                 the official training split
    images/ videos/ volumes/        inputs with opaque IDs (img_/vid_/vol_NNNNNN)
    annotations/<task>/             labels (masks: PNG for 2D, NPZ for video, NIfTI for 3D)
    manifests/<task>.csv            one row per case: input, label, class, boxes, landmarks, pixel_spacing_mm
    gt_reports/<task>.jsonl         reference reports and their facts for the training cases
    instructions.jsonl              training requests WITH routing labels (gold_task_id, category, case_id)
    inputs_meta.csv                 input kind and pixel_spacing_mm (2D, where known)
    tasks.json  README.md  CHECKSUMS.sha256
  val_inputs/            the official validation split, inputs only (no labels, reports or routing; from 5 January 2027)
    images/ videos/ volumes/  requests.jsonl  inputs_meta.csv  tasks.json  README.md  CHECKSUMS.sha256
  official_splits.json   train case / input IDs and validation request / input IDs
  DOWNLOAD_LOG.json      what was verified and what was deleted
```

Each request has the form `{"request_id", "instruction", "input": {"path", "modality", "pixel_spacing_mm"?}}`.
`modality` is `image`, `video` or `volume_3d`. `pixel_spacing_mm` is given for every 2D image whose
spacing is known, so millimetre measurements can be derived from your predictions.

## 4. Baseline

The baseline is a weak reference. It shows the interfaces and the file formats, not a competitive method.
The two official routing baselines of the challenge, **B1** (LLM planner + anatomy tool, the reference router)
and **B2** (VLM router), use the same `route` / `execute` contract. They are described here for reference
only: no baseline weights are published at this time.

| component | file | what it does |
|---|---|---|
| router | `baseline/router.py` | zero-shot (no training on routing labels). It strips literal task IDs from the instruction, matches anatomy and action words (small multilingual lexicon) against the catalogue, and declines if nothing matches. Optional `llm` hook (any **local** model) |
| anatomy tool | `baseline/anatomy.py` | `AnatomyTool.identify(input_path, modality)` returns the candidate tasks. The shipped `ModalityAnatomyTool` uses only the modality. Plug in your own input classifier here |
| task tools | `baseline/tools.py` | **stubs**: first class with uniform probabilities, no box, centre landmarks, empty masks. Replace them with your models |
| report writer | `baseline/report.py` | plain templates for predicted classes, boxes, structures and landmarks; video predictions that include `ef_percent` also report the ejection fraction |
| entry point | `baseline/agent.py` | `route`, `execute` and `run`, per [docs/SUBMISSION_CONTRACT.md](docs/SUBMISSION_CONTRACT.md) |
| Docker | `baseline/docker/` | template image (CPU, no weights); includes `tools/`, and `AGENT_MODELS=DIR` enables trained tools |
| trained tools | `tools/` | training code for every task tool (one generic `train.py`, one small config per task) and `predict.py`. Adapted from a co-organiser's task-tool baseline. See `tools/README.md` |

In reports, state predicted labels using their `tasks.json` names or the wording used by the training
`gt_reports`; the template writer translates the catalogue names that differ from the report vocabulary.

**Quickstart (training phase, train package only).** Build a small validation-style request folder
from the training requests (routing labels removed; they go to `examples/train_requests.gold_routes.jsonl`
next to the folder, for local scoring of your router) and run the baseline on it:

```bash
python scripts/download_data.py --archive-dir ~/Downloads --packages train   # -> data/train
python scripts/make_requests.py --from data/train -n 40 --out examples/train_requests
python -m baseline.agent run --input examples/train_requests --output runs/train_demo  # routing.jsonl, reports.jsonl, artifacts/
python -m pytest                                                                    # tests
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # example: CUDA 12.4 wheels
pip install -r tools/requirements.txt                                               # training needs PyTorch
python -m tools.train --config tools/configs/seg_breast_tumor.yaml --data data/train --out runs/tools
python -m baseline.agent run --input examples/train_requests --output runs/train_demo --models runs/tools  # trained tools where available
```

A plain `pip install -r tools/requirements.txt` may install a CPU-only PyTorch (always on Windows). Install
PyTorch first with the wheel index that matches your GPU driver, as above; the selector at
<https://pytorch.org/get-started/locally/> gives the right command (`cu118`, `cu124`, `cu126`, `cpu`, ...).
Check with `python -c "import torch; print(torch.cuda.is_available())"`.

Use `scripts/make_requests.py --cases-file FILE` (one `case_id` or input path per line) for a targeted
set, optionally with `--include-out-of-scope`; use `--all` to keep every training request.

**Validation phase** (opens 5 January 2027, when `val_inputs` is shared): the same commands on the
validation inputs (`data/val_inputs`).

```bash
python -m baseline.agent run --input data/val_inputs --output runs/val [--models runs/tools]
python -c "import shutil; shutil.make_archive('runs/val_submission', 'zip', 'runs/val')"  # -> runs/val_submission.zip, upload it on Codabench
```

## 5. Submission

The full contract (request fields, `routing.jsonl`, `reports.jsonl`, prediction fields per task type,
`artifacts/` layout, Docker commands and runtime limits) is in
**[docs/SUBMISSION_CONTRACT.md](docs/SUBMISSION_CONTRACT.md)**, the single reference for both phases.

| phase | you submit | run by |
|---|---|---|
| validation | a zip on Codabench with `routing.jsonl`, `reports.jsonl` and `artifacts/` (your output on `val_inputs`) | you |
| final test | a Docker image | the organisers, offline, on the hidden test inputs |

In short: the image's entry point takes `route`, `execute` (never sees the instruction; accepts
`--routing`, `--reports-name`, `--artifacts-dir`) or `run`; it runs offline as `--user 10001` with a
read-only `/input` and a writable `/output` (~10 GB), one RTX 4090 GPU (24 GB, ~23 GB usable), 8 GB of shared
memory and an image of at most 20 GB. The time limit is **one budget for the whole run**: 10 min + 5 s × the
number of requests (not 10 min per request); then SIGTERM, SIGKILL 60 s later. The runtime table in
[docs/SUBMISSION_CONTRACT.md §3](docs/SUBMISSION_CONTRACT.md#3-docker-image-final-test) is the reference.
Declare every shipped weight file in `WEIGHTS_LICENSES.yaml`.

```bash
docker buildx build --load --build-context data=data/train \
  -f baseline/docker/Dockerfile -t agentus-starter:dev .
mkdir -p runs/docker && chmod a+rwx runs/docker      # the container runs as uid 10001 and must write here
docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,size=8g --user 10001:10001 \
  -v "$PWD/examples/train_requests:/input:ro" -v "$PWD/runs/docker:/output" agentus-starter:dev run
```

The named `data` context contributes only `tasks.json`; the data package is not sent in the main build
context. The template image contains `baseline/` and the code of `tools/`, but no PyTorch and no weights.
To ship trained tools, uncomment the marked lines of `baseline/docker/Dockerfile` (install
`tools/requirements.txt`, copy the named `models` context, set `AGENT_MODELS`) and add
`--build-context models=runs/tools` to the command. `AGENT_MODELS` makes `execute` / `run` use them whatever
command the organisers pass. On Windows, Docker Desktop stores build layers in its Docker/WSL disk image;
move that disk image or keep the named contexts on a roomier drive if the default drive is short on space.

## 6. Scoring (overview)

Scoring has four levels. The Codabench *Evaluation* page gives the exact metrics and weights.

- **Routing.** Is each request sent to the right task, or correctly declined? Accuracy is averaged
  over tasks, with `out_of_scope` as an extra class.
- **Clinical.** Quality of the task outputs, measured with standard metrics per task type: Dice overlap
  for segmentation, macro-F1 for classification, average precision at IoU 0.5 for detection,
  and distance-based scores for landmarks. In the final test it is measured on an "oracle" run of your tools
  with the correct routes, which separates tool quality from routing; in the validation phase it uses your
  correctly routed requests.
- **Report.** Are the facts stated in the report correct against the reference facts? Forbidden claims
  (management advice, diagnostic certainty) cost 0.25 each; claims that cannot be checked are not scored.
- **End to end.** Clinical and report quality, credited only when the request was routed correctly.
  Correct declines count too.

## 7. Repository layout

```
scripts/   download_data.py  check_data.py  datapolicy.py  make_requests.py  packages.json
baseline/  agent.py  router.py  anatomy.py  tools.py  report.py  docker/
tools/     train.py  predict.py  models.py  common.py  configs/<task_id>.yaml  README.md
docs/      SUBMISSION_CONTRACT.md
tests/     fake-package tests for download / strip / check, and baseline tests
```

Questions: **agentus.challenge@gmail.com**
