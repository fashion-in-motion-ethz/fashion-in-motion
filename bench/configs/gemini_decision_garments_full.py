"""DGF: DG (Decisions API, video type + 36 garment yes/no questions, same text) on the FULL-length video."""
from bench.configs import _decision_common as d
from bench.configs import _full

ALIAS = "DGF"
RUNS = 1
TASK = "combined"
APPROACH = "Gemini Decision 1 (Decisions API) on the full-length video; video type + garments (same questions as DG)"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = {**d.frozen(TASK), "input": _full.INPUT_NOTE}


def predict(clip):
    return d.predict(_full.full_clip(clip), TASK)


def estimate_usage(clip):
    return d.estimate_usage(_full.full_clip(clip), TASK)
