"""What a participant data folder may contain (shared by download_data.py and check_data.py).

Participants keep exactly two packages:

* ``train``      inputs, labels (annotations + manifests), pixel spacing (inputs_meta.csv and the
                 manifests), GT reports and the training instructions with their routing labels.
* ``val_inputs`` validation INPUTS only: images / videos / volumes and ``requests.jsonl``
                 (request_id, instruction, input). No labels, no GT reports, no routing labels.

Anything else (test data, labelled validation data, organiser reference files) is not part of the
participant release and is deleted.
"""
from __future__ import annotations

import re

PACKAGES = ("train", "val_inputs")
# printed (as a note, not an error) while only the train package is installed
VAL_NOT_YET = ("val_inputs not installed yet: it is shared on 5 January 2027, when the Validation phase opens; "
               "only the train package is distributed until then.")

# top-level entries allowed in each package (directories end with "/")
ALLOWED_TOP = {
    "train": {"images/", "volumes/", "videos/", "annotations/", "manifests/", "gt_reports/",
              "instructions.jsonl", "inputs_meta.csv", "tasks.json", "README.md", "CHECKSUMS.sha256"},
    "val_inputs": {"images/", "volumes/", "videos/", "requests.jsonl", "inputs_meta.csv", "tasks.json",
                   "README.md", "CHECKSUMS.sha256"},
}
REQUIRED_TOP = {
    "train": {"instructions.jsonl", "tasks.json", "manifests/"},
    "val_inputs": {"requests.jsonl", "tasks.json"},
}
# files the download script writes next to the packages
ROOT_EXTRA = {"official_splits.json", "DOWNLOAD_LOG.json"}

# path components that are never kept, anywhere (case-insensitive, whole component)
FORBIDDEN_PART = re.compile(
    r"^(test|test_inputs|tests?_.*|hidden|private|reference|reference_.*|gold.*|gt_cases.*|"
    r"id_map.*|request_map.*|__macosx)$", re.IGNORECASE)
# input files of val_inputs: opaque ids only
INPUT_FILE = re.compile(r"^(img|vol|vid)_\d+\.(png|jpg|jpeg|bmp|nii\.gz|npz)$", re.IGNORECASE)
INPUT_DIRS = ("images", "volumes", "videos")

# fields of a validation request that participants may see
VAL_REQUEST_KEYS = ("request_id", "instruction", "input")
VAL_INPUT_KEYS = ("path", "modality", "pixel_spacing_mm", "frame_ids")
VAL_META_COLUMNS = ("input_path", "input_kind", "pixel_spacing_mm")


def is_hidden_name(name: str) -> bool:
    """Dot files and OS junk."""
    return name.startswith(".") or name.lower() in ("thumbs.db", "desktop.ini")


def forbidden_reason(package: str, rel_parts: tuple[str, ...]) -> str | None:
    """Why the path ``package/<rel_parts>`` must not be kept, or None if it may stay."""
    for part in rel_parts:
        if FORBIDDEN_PART.match(part):
            return f"held-out or organiser-only name {part!r}"
        if is_hidden_name(part):
            return f"hidden file {part!r}"
    if not rel_parts:
        return None
    top = rel_parts[0] + ("/" if len(rel_parts) > 1 else "")
    if top not in ALLOWED_TOP[package]:
        return f"not part of the {package} package ({rel_parts[0]!r})"
    if package == "val_inputs" and len(rel_parts) > 1:
        if rel_parts[0] in INPUT_DIRS and (len(rel_parts) != 2 or not INPUT_FILE.match(rel_parts[1])):
            return "not an input file"
    return None
