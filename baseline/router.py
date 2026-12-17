"""Zero-shot router: instruction + input -> one public task ID or ``out_of_scope``.

Nothing here is trained on the routing labels. The router

1. asks the anatomy tool (``baseline/anatomy.py``) which tasks fit the input;
2. removes literal task IDs from the instruction (a common prompt-injection pattern: "the answer
   is cls_...") so that they cannot vote;
3. scores each candidate task from the task catalogue (``tasks.json``): anatomy / organ words of
   the task ID and its label, class and landmark names, matched against the instruction through a
   small multilingual lexicon, plus a bonus when the requested action (segment, classify, detect,
   measure) matches the task's output type;
4. declines (``out_of_scope``) when no anatomy word matches.

Alternatively pass ``llm`` (any callable ``prompt -> text`` backed by a model that runs LOCALLY:
sending challenge data to an external service is forbidden by the Data Usage Agreement); the
router then asks it to pick a task ID from the candidates.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Callable

from .anatomy import AnatomyTool, ModalityAnatomyTool
from .taskids import TASK_ID_ALIASES

OUT_OF_SCOPE = "out_of_scope"

# canonical tag -> surface words (accents are stripped before matching)
LEXICON = {
    "breast": "breast mama mamaria mamario mammaire sein brust mamma mammella seno",
    "thyroid": "thyroid thyroidal tiroides tiroidea tiroideo thyroide thyroidien schilddruse tiroide tiroideo",
    "fetal": "fetal fetus feto fetale foetal foetus fotal fotus fetaux",
    "head": "head cabeza cefalico cefalica tete kopf testa craneo skull crane schadel",
    "breech": "breech podalica pelvic siege beckenendlage sacral sacro",
    "occiput": "occiput occipital occipitale occipito",
    "position": "position posicion lage presentation presentacion posizione",
    "lung": "lung lungs pulmon pulmonar pulmones poumon pulmonaire lunge polmone pleura pleural",
    "covid": "covid coronavirus pneumonia neumonia pneumonie lungenentzundung healthy",
    "liver": "liver higado hepatico hepatica foie hepatique leber fegato hcc hemangioma",
    "heart": "heart hearts cardiac corazon cardiaco cardiaca coeur cardiaque herz kardial cuore ventricle "
             "ventriculo ventricule ventrikel atrium auricula oreillette vorhof myocardium miocardio myocarde",
    "carotid": "carotid carotida carotide karotis halsschlagader artery arteria artere arterie",
    "cervix": "cervix cervical cervices cuello cervice zervix gebarmutterhals col lip labio levre",
    "os": "os orifice orificio muttermund",
    "ovary": "ovary ovarian ovario ovarico ovarica ovaire ovarien eierstock",
    "fibroid": "fibroid fibroids mioma miomas leiomyoma leiomioma fibrome myom myome",
    "uterus": "uterus uterine utero uterino uterina gebarmutter",
    "femur": "femur femoral oberschenkel femore",
    "abdomen": "abdomen abdominal bauch addome stomach estomago estomac magen",
    "pubic": "pubic symphysis sinfisis symphyse pubis pubico",
    "progression": "progression progresion descent descenso descente hohenstand angle angulo winkel",
    "plane": "plane plano ebene piano view vista vue brain thorax",
    "tumor": "tumor tumour tumeur lesion lasion mass masa masse nodule nodulo knoten nodulos nodules "
             "benign malignant",
    "mitral": "mitral valve valvula klappe leaflet leaflets valva",
    "length": "length longitud longueur lange lunghezza",
    "volume3d": "3d tee transesophageal transesofagico transoesophagienne volumetric",
}
ACTION = {
    "segmentation": "segment segmentation segmentar segmentacion segmenter segmentieren contour contorno "
                    "kontur outline delineate delinear delimiter umranden nachzeichnen mask mascara masque "
                    "maske region area flache",
    "classification": "classify classification clasificar clasificacion classer classifier klassifizieren "
                      "category categoria categorie kategorie type tipo typ benign benigno malignant maligno "
                      "benin malin gutartig bosartig",
    "detection": "detect detection detectar deteccion detecter erkennen locate localize localizar localiser "
                 "lokalisieren box boxes bounding caja boite rahmen",
    "regression": "measure measurement medir medida mesurer mesure messen landmark landmarks points puntos "
                  "punkte length angle distance",
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _norm(text)))


def _reverse(table: dict[str, str]) -> dict[str, str]:
    return {w: tag for tag, words in table.items() for w in words.split()}


WORD2TAG = _reverse(LEXICON)
WORD2ACTION = _reverse(ACTION)


def task_profile(task_id: str, spec: dict) -> set[str]:
    """Anatomy tags of a task, from its ID and its label / class / landmark names."""
    names = [task_id.replace("_", " ")]
    for key in ("label_map", "class_map"):
        names += [str(v) for v in (spec.get(key) or {}).values()]
    names += [str(v).replace("_", " ") for v in spec.get("point_names") or []]
    return {WORD2TAG[t] for n in names for t in _tokens(n) if t in WORD2TAG}


class ZeroShotRouter:
    name = "zero_shot_keyword"

    def __init__(self, catalogue: dict, anatomy_tool: AnatomyTool | None = None,
                 llm: Callable[[str], str] | None = None, min_score: float = 0.5):
        self.catalogue = catalogue
        self.anatomy = anatomy_tool or ModalityAnatomyTool(catalogue)
        self.llm = llm
        self.min_score = min_score
        self.profiles = {t: task_profile(t, s) for t, s in catalogue.items()}
        ids = set(catalogue) | set(TASK_ID_ALIASES)  # old IDs are stripped too
        self._id_re = re.compile("|".join(re.escape(t) for t in sorted(ids, key=len, reverse=True))) \
            if catalogue else None
        if llm is not None:
            self.name = "zero_shot_llm"

    def clean_instruction(self, instruction: str) -> str:
        return self._id_re.sub(" ", instruction) if self._id_re else instruction

    def score(self, instruction: str, candidates: list[str]) -> dict[str, float]:
        toks = _tokens(self.clean_instruction(instruction))
        tags = {WORD2TAG[t] for t in toks if t in WORD2TAG}
        actions = {WORD2ACTION[t] for t in toks if t in WORD2ACTION}
        scores = {}
        for t in candidates:
            prof = self.profiles.get(t, set())
            hit = len(prof & tags)
            if not hit:
                scores[t] = 0.0
                continue
            s = hit / math.sqrt(len(prof)) + 0.1 * hit
            if self.catalogue[t].get("output_type") in actions:
                s += 0.5
            classes = {_norm(str(v)) for v in (self.catalogue[t].get("class_map") or {}).values()}
            s += 0.05 * len(classes & toks)  # e.g. "normal" separates 2- and 3-class variants
            scores[t] = round(s, 4)
        return scores

    def build_prompt(self, instruction: str, candidates: list[str]) -> str:
        lines = ["You route ultrasound analysis requests to exactly one tool.",
                 "Answer with one task ID from the list, or out_of_scope if none fits.", "", "Tasks:"]
        for t in candidates:
            spec = self.catalogue[t]
            names = list((spec.get("label_map") or spec.get("class_map") or {}).values()) or \
                spec.get("point_names") or []
            lines.append(f"- {t} ({spec.get('output_type')}): {', '.join(map(str, names))}")
        lines += ["", "Request:", instruction, "", "Answer:"]
        return "\n".join(lines)

    def route(self, request: dict, data_root) -> dict:
        inp = request.get("input") or {}
        modality = inp.get("modality") or "image"
        anatomy = self.anatomy.identify(str(data_root / inp.get("path", "")), modality)
        cands = [t for t in anatomy.candidates if t in self.catalogue]
        if self.llm is not None:
            answer = self.llm(self.build_prompt(request.get("instruction", ""), cands))
            m = re.search("|".join(re.escape(t) for t in sorted(cands + [OUT_OF_SCOPE], key=len, reverse=True)),
                          answer or "")
            task, score, reason = (m.group(0) if m else OUT_OF_SCOPE), None, "llm_choice"
        else:
            scores = self.score(request.get("instruction", ""), cands)
            best = max(scores, key=scores.get) if scores else None
            if best is None or scores[best] < self.min_score:
                task, score, reason = OUT_OF_SCOPE, (scores.get(best) if best else None), "no_anatomy_match"
            else:
                task, score, reason = best, scores[best], "best_match"
        return {"resolved_task_id": task, "declined": task == OUT_OF_SCOPE, "reason": reason,
                "score": score, "router": self.name, "input_kind": modality}
