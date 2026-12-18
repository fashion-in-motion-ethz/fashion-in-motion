"""DF: Gemini Decisions API (gemini-decision-1), prompt fixes written from the dev errors, 6 questions in ONE call.
Its own answer is config D's question (the control, asked inside the same call); bench/prompt_fixes.py scores
the other questions offline (F1, F2: official text + fixes; F3, F4: two-step by subject)."""
from bench.configs import _decision_common as d

ALIAS = "DF"
RUNS = 1
TASK = "fixes"
APPROACH = "Gemini Decision 1 (Decisions API), 6 questions in 1 call (prompt fixes); answer of D's question"
REQUIRES_ENV = d.REQUIRES_ENV
FROZEN = d.frozen(TASK)


def predict(clip):
    return d.predict(clip, TASK)


def estimate_usage(clip):
    return d.estimate_usage(clip, TASK)
