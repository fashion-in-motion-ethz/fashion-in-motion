"""L1-L12, T0-T9, R0-R9: Gemini Decisions API (gemini-decision-1) with fewer input tokens, for the cost / accuracy
Pareto front. Each variant cuts one or more of: frames (cut the clip, or speed it up so fewer frames cover the
same 20 s), audio, question text.
  L*  the official question (same model and answer as D; D itself is the reference point, L0 = D)
  T*  the improved prompt: two-step by subject with the fixed type question (F4 of the prompt-fixes experiments,
      2 questions in one call); T0 is that prompt on the full clip, T<n> has the media of L<n>
  R*  the revised two-step prompt (G1 of round 2 of the prompt fixes: revised subject question, same type
      question); R<n> has the media of T<n>
One configuration per variant (bench.run registers every alias in VARIANTS)."""
from types import SimpleNamespace

from bench.configs import _decision_common as d

# alias: (question task, media). Fixed before any run.
VARIANTS = {
    "L1": ("classify", {"audio": False}),                    # no audio
    "L2": ("short", {}),                                     # short question
    "L3": ("short", {"audio": False}),                       # short question, no audio
    "L4": ("classify", {"seconds": 10}),                     # first 10 s
    "L5": ("classify", {"seconds": 5}),                      # first 5 s
    "L6": ("classify", {"speed": 2, "audio": False}),        # 20 s at 0.5 frame/s, no audio
    "L7": ("classify", {"speed": 4, "audio": False}),        # 20 s at 0.25 frame/s, no audio
    "L8": ("classify", {"speed": 10, "audio": False}),       # 20 s at 0.1 frame/s (2 frames), no audio
    "L9": ("classify", {"speed": 2}),                        # 20 s at 0.5 frame/s, audio sped up 2x
    "L10": ("short", {"seconds": 10, "audio": False}),       # first 10 s, no audio, short question
    "L11": ("short", {"speed": 4, "audio": False}),          # 0.25 frame/s, no audio, short question
    "L12": ("short", {"speed": 10, "audio": False}),         # 0.1 frame/s, no audio, short question
    "T0": ("two_step", {}),
}
# the improved prompt with the media of every L variant that keeps the full question
VARIANTS.update({f"T{a[1:]}": ("two_step", m) for a, (t, m) in list(VARIANTS.items()) if t == "classify"})
VARIANTS.update({f"R{a[1:]}": ("two_step_v2", m) for a, (t, m) in list(VARIANTS.items()) if t == "two_step"})
# RS*: the two steps with one line per option (short two-step), on the media of R0, R1, R7, R8
VARIANTS.update({f"RS{n}": ("two_step_short", VARIANTS[f"R{n}"][1]) for n in (0, 1, 7, 8)})
# Not run: downscaling or cropping the pixels. The API bills the same tokens per frame whatever the pixel size
# (3-clip probe, probe_3clips.csv in the pareto experiment), so they cannot move a point to the left.


def describe(task, media):
    m = d.media_spec(media)
    frames = (f"first {m['seconds']} s" if m["seconds"] else "20 s") + \
        (f" at {1 / m['speed']:g} frame/s" if m["speed"] != 1 else " at 1 frame/s")
    pixels = (f", {m['height']} px high" if m["height"] else "") + (f", centre crop {m['crop']:g}" if m["crop"] else "")
    question = {"short": "short question", "two_step": "two-step prompt (subject, then type)",
                "two_step_v2": "two-step prompt, revised step 1",
                "two_step_short": "short two-step prompt"}.get(task, "full question")
    return f"Decisions API, {frames}{pixels}, {'audio' if m['audio'] else 'no audio'}, {question}"


def variant(alias):
    task, media = VARIANTS[alias]
    return SimpleNamespace(
        ALIAS=alias, RUNS=1, TASK=task, APPROACH=f"{describe(task, media)}; video type only",
        REQUIRES_ENV=d.REQUIRES_ENV, FROZEN=d.frozen(task, media),
        predict=lambda clip: d.predict(clip, task, media),
        estimate_usage=lambda clip: d.estimate_usage(clip, task, media))
