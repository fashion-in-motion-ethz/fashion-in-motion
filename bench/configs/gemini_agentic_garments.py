"""AG: Gemini 3.8 Flash, agentic video processing, video type + garments in one call."""
from bench.configs import _gemini_common as g

ALIAS = "AG"
RUNS = 3
TASK = "combined"
APPROACH = "Gemini 3.8 Flash, agentic processing; video type + garments"
FROZEN = g.frozen(TASK, media_processing="AGENTIC")


def predict(clip):
    return g.predict(clip, TASK, "AGENTIC")


def estimate_usage(clip):
    return g.estimate_usage(clip, TASK)
