"""SO*, SF*, AO*, AF*: Gemini 3.8 Flash with cheaper settings, for the cost / accuracy Pareto front.
First letter: S = static processing (reference: B), A = agentic processing (reference: A).
Second letter: O = official prompt (same text as A / B), F = improved prompt (two-step by subject, F4 of the
prompt-fixes experiments). SF0 / AF0 are the improved prompt with default settings.
Each variant changes one setting; the combinations at the end stack several. Settings:
  thinking    LOW / HIGH (thinking tokens are billed as output; MINIMAL is refused by gemini-3.8-flash)
  fps         frames per second the API samples (default 1)
  resolution  media_resolution HIGH (4x the tokens per frame; LOW bills the same tokens as the default)
  media       a copy of the clip made with ffmpeg: no audio, first N seconds
  task        short = one line per class instead of the full definitions (official prompt only)
One configuration per variant (bench.run registers every alias in VARIANTS). Fixed before the full run; the
3-clip probe (probe_3clips.csv in the pareto experiment) removed thinking MINIMAL (variants 1, 20-23: HTTP 400,
not billed), resolution LOW (variant 10: no token change) and downscaling / cropping the pixels with ffmpeg
(variants 12, 13: no token change either, so they cannot lower the cost)."""
from types import SimpleNamespace

from bench.configs import _decision_common as d
from bench.configs import _gemini_common as g

ONE_FACTOR = {   # number: settings
    2: {"thinking": "LOW"},
    3: {"thinking": "HIGH"},
    4: {"media": {"audio": False}},
    5: {"fps": 0.5},
    6: {"fps": 0.25},
    7: {"fps": 0.1},
    8: {"media": {"seconds": 10}},
    9: {"media": {"seconds": 5}},
    11: {"resolution": "HIGH"},
}
COMBINED = {   # stacked settings, same for both prompts
    24: {"thinking": "LOW", "media": {"audio": False}},
    25: {"thinking": "LOW", "media": {"audio": False}, "fps": 0.5},
    26: {"thinking": "LOW", "media": {"audio": False}, "fps": 0.25},
}
AGENTIC = (2, 4)   # agentic navigates the video itself: frame rate and cuts are left to it

VARIANTS = {}
for _n, _s in {**ONE_FACTOR, **COMBINED}.items():
    VARIANTS[f"SO{_n}"] = {"processing": "STATIC", "task": "classify", **_s}
    VARIANTS[f"SF{_n}"] = {"processing": "STATIC", "task": "two_step", **_s}
VARIANTS["SF0"] = {"processing": "STATIC", "task": "two_step"}
VARIANTS["SO14"] = {"processing": "STATIC", "task": "short"}
VARIANTS["SO27"] = {"processing": "STATIC", "task": "short", **COMBINED[25]}
VARIANTS["AO16"] = {"processing": "AGENTIC", "task": "short", "thinking": "LOW"}
VARIANTS["AF0"] = {"processing": "AGENTIC", "task": "two_step"}
VARIANTS["AO14"] = {"processing": "AGENTIC", "task": "short"}
for _n in AGENTIC:
    VARIANTS[f"AO{_n}"] = {"processing": "AGENTIC", "task": "classify", **ONE_FACTOR[_n]}
    VARIANTS[f"AF{_n}"] = {"processing": "AGENTIC", "task": "two_step", **ONE_FACTOR[_n]}


def describe(v):
    m = d.media_spec(v.get("media"))
    parts = ["Gemini 3.8 Flash", f"{v['processing'].lower()} processing",
             {"classify": "official prompt", "short": "short prompt", "two_step": "two-step prompt"}[v["task"]]]
    parts += [f"thinking {v['thinking'].lower()}"] if v.get("thinking") else []
    parts += [f"{v['fps']:g} frame/s"] if v.get("fps") else []
    parts += [f"resolution {v['resolution'].lower()}"] if v.get("resolution") else []
    parts += [] if m["audio"] else ["no audio"]
    parts += [f"first {m['seconds']} s"] if m["seconds"] else []
    parts += [f"{m['height']} px high"] if m["height"] else []
    parts += [f"centre crop {m['crop']:g}"] if m["crop"] else []
    return ", ".join(parts)


def variant(alias):
    v = VARIANTS[alias]
    options = {k: v.get(k) for k in ("fps", "thinking", "resolution", "media")}
    frozen = g.frozen(v["task"], media_processing=v["processing"],
                      **{k: (d.media_spec(x) if k == "media" else x) for k, x in options.items() if x})
    return SimpleNamespace(
        ALIAS=alias, RUNS=1, TASK=v["task"], APPROACH=f"{describe(v)}; video type only", FROZEN=frozen,
        predict=lambda clip: g.predict(clip, v["task"], v["processing"], **options),
        estimate_usage=lambda clip: g.estimate_usage(clip, v["task"]))
