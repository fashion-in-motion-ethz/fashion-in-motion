"""D2: Gemini Decisions API (gemini-decision-1); video type from two questions in one call:
is it about fashion? + which of the 4 fashion types? (FASHION option lists the 4 type questions + examples)."""
from bench.configs import _decision_common as d

ALIAS = "D2"
RUNS = 3
TASK = "two_questions"
APPROACH = "Gemini Decision 1 (Decisions API); video type from 2 questions in 1 call (fashion? + 4 fashion types)"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = d.frozen(TASK)


def predict(clip):
    return d.predict(clip, TASK)


def estimate_usage(clip):
    return d.estimate_usage(clip, TASK)
