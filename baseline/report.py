"""Plain template report writer.

Image-level facts: the type of analysis, the modality, and what the prediction shows (class, number of
boxes, segmented structures, landmarks placed), in the wording the report scorer recognises. It never
states measurements in mm or gestational age. The only clinical quantity it reports is the ejection
fraction of a cine loop, when the trained video tool estimated it from its ED/ES masks. Stronger
submissions can derive other quantities from their predictions (``input.pixel_spacing_mm`` is given for
2D images whose spacing is known).
"""
from __future__ import annotations

from .anatomy import normalize_modality

MODALITY_WORDS = {"image": "ultrasound image", "video": "ultrasound cine loop", "volume_3d": "3D ultrasound volume"}

REPORT_NAMES = {
    "cls_fetal_head_position": {
        "left occipital anterior": "left occiput anterior",
        "left occipital posterior": "left occiput posterior",
        "left occipital transverse": "left occiput transverse",
        "normal occipital anterior": "occiput anterior",
        "normal occipital posterior": "occiput posterior",
        "right occipital anterior": "right occiput anterior",
        "right occipital posterior": "right occiput posterior",
        "right occipital transverse": "right occiput transverse",
    },
    "cls_fetal_breech_position": {
        "left sacral anterior": "left sacrum anterior",
        "left sacral posterior": "left sacrum posterior",
        "left sacral transverse": "left sacrum transverse",
        "normal sacral anterior": "sacrum anterior",
        "normal sacral posterior": "sacrum posterior",
        "right sacral anterior": "right sacrum anterior",
        "right sacral posterior": "right sacrum posterior",
        "right sacral transverse": "right sacrum transverse",
    },
    "cls_liver_tumor": {"hcc": "hepatocellular carcinoma"},
    "cls_maternal_fetal_plane": {
        "abdomen": "fetal abdomen", "brain": "fetal brain", "femur": "fetal femur", "thorax": "fetal thorax",
    },
    "seg_heart": {
        "left ventricle endocardium": "left ventricular cavity",
        "left ventricle myocardium": "left ventricular myocardium",
    },
    "seg_cervical_os": {"cervix": "cervical os"},
}

LANDMARK_SENTENCES = {
    "reg_angle_of_progression": "The pubic symphysis and fetal head landmarks are identified.",
    "reg_cervical_length": "Both endpoints of the cervical canal are identified.",
    "reg_femur_length": "Both ends of the femoral diaphysis are identified.",
}


def _names(spec: dict, key: str) -> dict[int, str]:
    return {int(k): str(v) for k, v in (spec.get(key) or {}).items()}


def _report_name(task_id: str, name: str) -> str:
    return REPORT_NAMES.get(task_id, {}).get(name.lower(), name)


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
        name = _report_name(task_id, str(prediction.get("class_name")))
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
        if pts and task_id in LANDMARK_SENTENCES:
            findings.append(LANDMARK_SENTENCES[task_id])
        conclusion = "Landmarks placed; no measurement reported."
    else:  # segmentation (image, video, volume)
        labels = _names(spec, "label_map")
        bg = spec.get("background_label_id", 0)
        present = present_labels
        shown = [_report_name(task_id, labels[i]) for i in sorted(present or []) if i != bg and i in labels]
        if present is None:
            findings.append("Segmentation mask produced.")
        else:
            if shown:
                findings.extend(f"The {name} is present." for name in shown)
            else:
                findings.append("No target structure segmented.")
            findings.extend(f"The {_report_name(task_id, labels[i])} is not present." for i in sorted(labels)
                            if i != bg and i not in set(present))
        if normalize_modality(modality) == "video" and prediction.get("ef_percent") is not None:
            findings.append(f"Ejection fraction: {float(prediction['ef_percent']):.0f} %.")
        conclusion = "Segmentation available for review." if shown or present is None else \
            "Target structure not identified."
    return {"findings": " ".join(findings), "conclusion": conclusion}
