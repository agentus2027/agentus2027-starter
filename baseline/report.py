"""Plain template report writer.

Image-level facts only: the type of analysis, the modality, and what the prediction shows (class,
number of boxes, segmented structures, landmarks placed). It never states measurements in mm,
gestational age, ejection fraction or any other clinical quantity: a strong submission derives
those from its predictions (``input.pixel_spacing_mm`` is given for 2D images whose spacing is
known), this baseline does not.
"""
from __future__ import annotations

from .anatomy import normalize_modality

MODALITY_WORDS = {"image": "ultrasound image", "video": "ultrasound cine loop", "volume_3d": "3D ultrasound volume"}


def _names(spec: dict, key: str) -> dict[int, str]:
    return {int(k): str(v) for k, v in (spec.get(key) or {}).items()}


def write_report(task_id: str, spec: dict, modality: str, status: str, prediction: dict | None,
                 present_labels: list[int] | None = None) -> dict | None:
    """``task_id`` is never printed: an ID such as ``cls_lung_covid`` would read as a stated class.
    ``present_labels``: label IDs that appear in the predicted mask (segmentation; None if unknown)."""
    if status in ("declined", "failed") or prediction is None:
        return None
    what = MODALITY_WORDS.get(normalize_modality(modality), "ultrasound input")
    otype = spec.get("output_type")
    findings = [f"Automated analysis of one {what} ({otype})."]
    if otype == "classification":
        name = prediction.get("class_name")
        findings.append(f"Predicted category: {name}.")
        conclusion = f"Image classified as: {name}."
    elif otype == "detection":
        n = len(prediction.get("boxes") or [])
        target = next(iter(_names(spec, "class_map").values()), "target")
        findings.append(f"{n} {target} region(s) detected." if n else f"No {target} detected.")
        conclusion = f"{target.capitalize()} {'present' if n else 'not detected'}."
    elif otype == "regression":
        pts = prediction.get("points_xy") or []
        findings.append(f"{len(pts)} anatomical landmark(s) placed: {', '.join(map(str, spec.get('point_names') or []))}.")
        conclusion = "Landmarks placed; no measurement reported."
    else:  # segmentation (image, video, volume)
        labels = _names(spec, "label_map")
        bg = spec.get("background_label_id", 0)
        present = present_labels
        shown = [labels[i] for i in sorted(present or []) if i != bg and i in labels]
        if present is None:
            findings.append("Segmentation mask produced.")
        elif shown:
            findings.append(f"Segmented structures: {', '.join(shown)}.")
        else:
            findings.append("No target structure segmented.")
        conclusion = "Segmentation available for review." if shown or present is None else \
            "Target structure not identified."
    return {"findings": " ".join(findings), "conclusion": conclusion}
