"""DF: D (Decisions API, one choice question, same text) on the FULL-length video instead of the first 20 s."""
from bench.configs import _decision_common as d
from bench.configs import _full

ALIAS = "DF"
RUNS = 1
TASK = "classify"
APPROACH = "Gemini Decision 1 (Decisions API) on the full-length video; video type only (same question as D)"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = {**d.frozen(TASK), "input": _full.INPUT_NOTE}


def predict(clip):
    return d.predict(_full.full_clip(clip), TASK)


def estimate_usage(clip):
    return d.estimate_usage(_full.full_clip(clip), TASK)
