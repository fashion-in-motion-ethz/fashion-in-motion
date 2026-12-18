"""A: Gemini 3.8 Flash, agentic video processing, classification only."""
from bench.configs import _gemini_common as g

ALIAS = "A"
RUNS = 3
TASK = "classify"
APPROACH = "Gemini 3.8 Flash, agentic processing; video type only"
FROZEN = g.frozen(TASK, media_processing="AGENTIC")


def predict(clip):
    return g.predict(clip, TASK, "AGENTIC")


def estimate_usage(clip):
    return g.estimate_usage(clip, TASK)
