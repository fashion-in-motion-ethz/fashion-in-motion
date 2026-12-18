"""C: Video Intelligence, LABEL_DETECTION only, labels -> video type through fixed rules."""
from bench.configs import _video_intel_common as v

ALIAS = "C"
RUNS = 1
TASK = "classify"
APPROACH = "Video Intelligence label detection; fixed rules label -> video type"
FROZEN = v.frozen(TASK)


def predict(clip):
    return v.predict(clip, TASK)


def estimate_usage(clip):
    return v.estimate_usage(clip, TASK)
