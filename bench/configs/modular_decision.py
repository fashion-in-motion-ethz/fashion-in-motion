"""MD: modular pipeline (local stages pick keyframes) + one Decisions API call on those frames; D's question."""
from bench.configs import _decision_common as d
from bench.configs import _modular_common as m

ALIAS = "MD"
RUNS = 1
TASK = "classify"
APPROACH = ("Modular pipeline: local YOLO pose / tracking / keyframes, then Gemini Decision 1 on up to "
            f"{m.MAX_FRAMES} keyframes (no audio); video type only; local compute not priced")
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = {**d.frozen(TASK), "local": m.local_frozen()}


def predict(clip):
    return m.predict_decision(clip)


def estimate_usage(clip):
    return {"input_tokens": d.question_tokens(d.QUESTIONS[TASK]) + 300 * m.MAX_FRAMES, "output_tokens": 0,
            "model": d.MODEL}
