"""DG: Gemini Decisions API (gemini-decision-1), calibrated probabilities; video type + garments (36 yes/no questions)."""
from bench.configs import _decision_common as d

ALIAS = "DG"
RUNS = 3
TASK = "combined"
APPROACH = "Gemini Decision 1 (Decisions API), calibrated probabilities; video type + garments (36 yes/no questions)"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = d.frozen(TASK)


def predict(clip):
    return d.predict(clip, TASK)


def estimate_usage(clip):
    return d.estimate_usage(clip, TASK)
