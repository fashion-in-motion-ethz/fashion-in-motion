"""MG: modular pipeline (local stages pick keyframes) + one Gemini 3.8 Flash call on those frames; B's prompt."""
from bench import prices
from bench.configs import _gemini_common as g
from bench.configs import _modular_common as m

ALIAS = "MG"
RUNS = 1
TASK = "classify"
APPROACH = ("Modular pipeline: local YOLO pose / tracking / keyframes, then Gemini 3.8 Flash on up to "
            f"{m.MAX_FRAMES} keyframes (no audio); video type only; local compute not priced")
FROZEN = {**g.frozen(TASK), "local": m.local_frozen()}


def predict(clip):
    return m.predict_gemini(clip)


def estimate_usage(clip):
    return {"input_tokens": prices.EST_PROMPT_TOKENS[TASK] + 1100 * m.MAX_FRAMES,
            "output_tokens": prices.EST_OUTPUT_TOKENS[TASK], "location": g.location()}
