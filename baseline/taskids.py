"""Backwards-compatible public task IDs.

Some public task IDs were renamed before the data release. Old IDs found in routing files, training
configs, model folders or LLM answers are mapped to the current ones, so code and runs written for
the old names keep working. ``tasks.json`` of the data package is authoritative.
"""
from __future__ import annotations

# old public task ID -> current public task ID
TASK_ID_ALIASES = {
    "cls_fetal_lung": "cls_lung_lesion",
    "seg_lung": "seg_lung_lesion",
}


def canonical_task_id(task_id, catalogue: dict | None = None):
    """Current ID for ``task_id`` (unchanged if it is current, unknown or not a string)."""
    if not isinstance(task_id, str) or (catalogue is not None and task_id in catalogue):
        return task_id
    return TASK_ID_ALIASES.get(task_id, task_id)


def old_task_ids(task_id: str) -> list[str]:
    """Old IDs that map to ``task_id``."""
    return [old for old, new in TASK_ID_ALIASES.items() if new == task_id]
