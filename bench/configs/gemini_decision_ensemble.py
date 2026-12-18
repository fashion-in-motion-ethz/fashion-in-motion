"""DE: Gemini Decisions API (gemini-decision-1), 14 questions about the same video in ONE call.
Its own answer is config D's question (asked inside the same call); bench/ensemble.py combines all the answers
offline into the ensemble strategies (E1..E16), one paid request per clip for all of them."""
from bench.configs import _decision_common as d

ALIAS = "DE"
RUNS = 1
TASK = "ensemble"
APPROACH = "Gemini Decision 1 (Decisions API), 14 questions in 1 call; answer of D's question"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = d.frozen(TASK)


def predict(clip):
    return d.predict(clip, TASK)


def estimate_usage(clip):
    return d.estimate_usage(clip, TASK)
