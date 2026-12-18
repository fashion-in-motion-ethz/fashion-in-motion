"""DF2: Gemini Decisions API (gemini-decision-1), round 2 of the prompt fixes, 6 questions in ONE call.
Its own answer is config D's question (the control, asked inside the same call); bench/prompt_fixes.py scores
the other questions offline (G0 = F4 of round 1 as control; G1-G3: revised subject and type questions)."""
from bench.configs import _decision_common as d

ALIAS = "DF2"
RUNS = 1
TASK = "fixes2"
APPROACH = "Gemini Decision 1 (Decisions API), 6 questions in 1 call (prompt fixes, round 2); answer of D's question"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = d.frozen(TASK)


def predict(clip):
    return d.predict(clip, TASK)


def estimate_usage(clip):
    return d.estimate_usage(clip, TASK)
