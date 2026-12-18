"""BF: B (Gemini 3.8 Flash, static 1 fps, same prompt) on the FULL-length video instead of the first 20 s."""
from bench.configs import _full
from bench.configs import _gemini_common as g

ALIAS = "BF"
RUNS = 1
TASK = "classify"
FPS = 1
APPROACH = "Gemini 3.8 Flash, static processing at 1 fps, on the full-length video; video type only (same prompt as B)"
FROZEN = {**g.frozen(TASK, media_processing="STATIC", fps=FPS), "input": _full.INPUT_NOTE}


def predict(clip):
    return g.predict(_full.full_clip(clip), TASK, "STATIC", fps=FPS)


def estimate_usage(clip):
    return g.estimate_usage(_full.full_clip(clip), TASK)
