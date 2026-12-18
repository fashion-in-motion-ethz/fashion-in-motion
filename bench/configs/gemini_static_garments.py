"""BG: Gemini 3.8 Flash, static video processing at 1 fps, video type + garments in one call."""
from bench.configs import _gemini_common as g

ALIAS = "BG"
RUNS = 3
TASK = "combined"
FPS = 1
APPROACH = "Gemini 3.8 Flash, static processing at 1 fps; video type + garments"
FROZEN = g.frozen(TASK, media_processing="STATIC", fps=FPS)


def predict(clip):
    return g.predict(clip, TASK, "STATIC", fps=FPS)


def estimate_usage(clip):
    return g.estimate_usage(clip, TASK)
