"""Anatomy-identification tool: the interface a router can call on the input itself.

The router reads the instruction; the anatomy tool looks at the input and narrows the candidate
tasks (an instruction can ask for a heart segmentation while the image shows a thyroid: then the
request is out of scope). The public baseline ships only ``ModalityAnatomyTool``, which uses the
input modality (image / video / volume_3d) and nothing else. Replace it with your own model
(for example a classifier trained on the train package, where every case has a public task ID),
keeping the same ``identify`` signature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

# Requests say ``volume_3d``; ``tasks.json`` says ``volume`` for the 3D task. Both are the same modality.
MODALITY_ALIASES = {"volume": "volume_3d", "volume3d": "volume_3d", "3d": "volume_3d"}


def normalize_modality(modality: str | None) -> str:
    """Canonical modality: ``image``, ``video`` or ``volume_3d`` (``volume`` is accepted)."""
    m = str(modality or "image").strip().lower()
    return MODALITY_ALIASES.get(m, m)


@dataclass
class AnatomyResult:
    candidates: list[str]                 # public task IDs compatible with the input
    anatomy: str | None = None            # free-text anatomy guess (None: unknown)
    confidence: float | None = None       # in [0, 1], None if the tool has no calibrated score
    scores: dict[str, float] = field(default_factory=dict)  # optional per-task scores


class AnatomyTool(Protocol):
    def identify(self, input_path: str, modality: str) -> AnatomyResult:
        """``input_path`` is an absolute path to the image / video / volume of the request."""
        ...


class ModalityAnatomyTool:
    """Zero-knowledge tool: every task of the request's modality is a candidate."""

    name = "modality_only"

    def __init__(self, catalogue: dict):
        self.catalogue = catalogue

    def identify(self, input_path: str, modality: str) -> AnatomyResult:
        m = normalize_modality(modality)
        cands = [t for t, spec in self.catalogue.items() if normalize_modality(spec.get("modality")) == m]
        return AnatomyResult(candidates=cands or list(self.catalogue))
