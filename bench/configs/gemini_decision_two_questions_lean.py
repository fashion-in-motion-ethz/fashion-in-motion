"""D2-lean: as D2, but the FASHION option of the first question has no type descriptions (fewer tokens)."""
from bench.configs import _decision_common as d

ALIAS = "D2-lean"
RUNS = 3
TASK = "two_questions_lean"
APPROACH = "Gemini Decision 1 (Decisions API); as D2 with a short 'about fashion?' question (no type descriptions)"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = d.frozen(TASK)


def predict(clip):
    return d.predict(clip, TASK)


def estimate_usage(clip):
    return d.estimate_usage(clip, TASK)
