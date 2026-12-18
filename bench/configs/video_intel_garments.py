"""CG: Video Intelligence, LABEL_DETECTION + PERSON_DETECTION; video type + garments (fixed mapping table)."""
from bench.configs import _video_intel_common as v

ALIAS = "CG"
RUNS = 1
TASK = "combined"
APPROACH = "Video Intelligence label + person detection; fixed rules and mapping -> video type + garments"
FROZEN = v.frozen(TASK)


def predict(clip):
    return v.predict(clip, TASK)


def estimate_usage(clip):
    return v.estimate_usage(clip, TASK)
