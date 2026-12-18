"""What the Gemini Decisions API configurations share (model gemini-decision-1, launched 2026-11-11).
The model answers closed questions with calibrated probabilities and generates no text (0 output tokens).
  classify  one choice question: video_type, options = the 6 official definitions
  combined  + one yes/no question per garment family ("is the main person wearing ...?"), worn if p >= 0.5
  two_questions       one call, two choice questions: is_fashion (FASHION / NOT_FASHION) + fashion_type (4 types);
                      video_type = NOT_FASHION if is_fashion says so, else fashion_type
  two_questions_lean  same, but the FASHION option of is_fashion has no type descriptions (fewer tokens)
Gemini Developer API only (v1beta, API key GEMINI_API_KEY), not Vertex AI. Video is sent inline (no gs:// support).
Docs: https://aistudio.google.com/docs/decisions-api"""
import base64
import hashlib
import math
import os
import re
import subprocess
import threading
import time

from bench import SECRETS, prices
from bench.result import REPO, Result
from bench.taxonomy import BORDERLINE, DEFINITIONS, GARMENTS, RULES, SCOPE_RULE, VIDEO_TYPES

MODEL = "gemini-decision-1"
API_VERSION = "v1beta"
WORN_THRESHOLD = 0.5
REQUIRES_ENV = ["GEMINI_API_KEY"]

# Same classification text as the Gemini prompt, split into instructions + option descriptions.
VIDEO_TYPE_QUESTION = {
    "type": "choice",
    "instructions": " ".join([
        "Classify this short Instagram video for a fashion retailer by its MAIN INTENT, not only what is visible.",
        f"Rules: {RULES}"]),
    "criteria": {t: f"{q} {d} Examples: {e}" for t, (q, d, e) in DEFINITIONS.items()},
}
GARMENT_KEYS = {f"garment_{re.sub(r'[^a-z0-9]+', '_', g.lower()).strip('_')}": g for g in GARMENTS}
GARMENT_QUESTIONS = {
    key: {"type": "noul",
          "instructions": (f"Is the main person or people in the video WEARING a garment of the family {family}? "
                           "Ignore garments that are only held, on hangers or worn by people in the background.")}
    for key, family in GARMENT_KEYS.items()
}
# ---- ensemble (config DE): many questions about the same video in ONE call --------------------------------
# The video (~2,000 tokens) is paid once; each extra question adds only its text (~100-600 tokens).
# Every question is written from the official definitions above, never from results. bench/ensemble.py
# combines the answers offline (prompt ensembles, confidence weighting, soft two-step, one-vs-rest, stacking).
FASHION_TYPES = [t for t in VIDEO_TYPES if t != "NOT_FASHION"]
_RULES = f"Rules: {RULES}"
INTENT_QUESTION = {   # the same classes, worded as the creator's goal
    "type": "choice",
    "instructions": "What is the creator of this short Instagram video mainly trying to do? Judge the MAIN "
                    f"INTENT of the whole video, not single frames. {_RULES}",
    "criteria": {
        "HAUL": "Show what they picked up: try on several garments one after another (at home or in a store "
                "fitting room), or unpack and show items they bought or received.",
        "SHOPPING_DISCOVERY": "Show what a store has for sale: racks, shelves, mannequins, new arrivals, a "
                              "walkthrough of a physical or online store, or staff presenting pieces on the floor.",
        "OUTFIT_STYLING": "Show or inspire a look: wear, pose in or combine garments (outfit of the day, fit "
                          "check, ways to style a piece, a brand campaign that displays an outfit).",
        "RUNWAYS_EVENTS": "Show a fashion show or a high-profile event as it happens: models on a runway, "
                          "backstage, a red carpet, a photo call or a gala, with nobody analyzing it.",
        "FASHION_COMMENTARY": "Talk about fashion: give an opinion, a review, an analysis, a reaction, news, a "
                              "trend forecast or history, including comments on runway shows and celebrity looks.",
        "NOT_FASHION": "Something else (entertainment, dance, comedy, travel, lifestyle, a story, an interview "
                       "on another topic), or a video about bridalwear or costumes.",
    },
}
RETAILER_QUESTION = {   # the same classes, worded as what a fashion retailer gets from the video
    "type": "choice",
    "instructions": "A fashion retailer collects short Instagram videos. What is this video mainly useful for? "
                    f"Judge the MAIN INTENT of the whole video. {_RULES}",
    "criteria": {
        "HAUL": "Evidence of what people try on, buy or receive, piece after piece.",
        "SHOPPING_DISCOVERY": "What stores have on display: products on racks, shelves and mannequins, new "
                              "collections, store walkthroughs.",
        "OUTFIT_STYLING": "Styling inspiration: how people and brands wear, pose in and combine garments into looks.",
        "RUNWAYS_EVENTS": "What designers and celebrities show: runway looks, red carpets, galas and other "
                          "high-profile events, without commentary.",
        "FASHION_COMMENTARY": "Opinions and knowledge about fashion: trend forecasts, reviews, critiques, "
                              "ratings of looks, history, news.",
        "NOT_FASHION": "Nothing for everyday fashion trends: clothes are incidental, or the video is about "
                       "bridalwear or costumes.",
    },
}
_NOT_IF = {   # boundaries between neighbouring classes, read from the official borderline cases
    "HAUL": "Not HAUL if the video shows the products on the shop floor rather than a try-on "
            "(SHOPPING_DISCOVERY), or if it shows one look and how to wear it (OUTFIT_STYLING).",
    "SHOPPING_DISCOVERY": "Not SHOPPING_DISCOVERY if the person tries garments on in the fitting room (HAUL).",
    "OUTFIT_STYLING": "Not OUTFIT_STYLING if several newly bought or selected pieces are tried on one after "
                      "another (HAUL), or if the footage is a runway show or a high-profile event (RUNWAYS_EVENTS).",
    "RUNWAYS_EVENTS": "Not RUNWAYS_EVENTS if a person gives an opinion, a critique or a trend breakdown of the "
                      "show or the event (FASHION_COMMENTARY).",
    "FASHION_COMMENTARY": "Not FASHION_COMMENTARY if the video is raw runway or event footage with nobody "
                          "analyzing it (RUNWAYS_EVENTS), or mainly shows a look (OUTFIT_STYLING).",
    "NOT_FASHION": "Not NOT_FASHION if everyday or commercial fashion is what the video is about.",
}
CONTRASTIVE_QUESTION = {   # official description + when it is NOT that class
    "type": "choice",
    "instructions": "Classify this short Instagram video for a fashion retailer by its MAIN INTENT. Each option "
                    f"says what it is and what it is not. {_RULES}",
    "criteria": {t: f"{d} {_NOT_IF[t]}" for t, (q, d, e) in DEFINITIONS.items()},
}
EXAMPLES_QUESTION = {   # only the official question and examples of each class
    "type": "choice",
    "instructions": "Classify this short Instagram video for a fashion retailer by its MAIN INTENT. Pick the "
                    f"option whose typical videos it resembles most. {_RULES}",
    "criteria": {t: f"{q} Typical videos: {e}" for t, (q, d, e) in DEFINITIONS.items()},
}
# Two-step questions: same text as jcm's D2-lean (branch jcm-decision-two-questions), so results compare.
IS_FASHION_QUESTION = {
    "type": "choice",
    "instructions": " ".join([
        "Decide whether this short Instagram video is ABOUT fashion for a fashion retailer, by its MAIN INTENT, "
        "not only what is visible.", f"Scope: {SCOPE_RULE}"]),
    "criteria": {"FASHION": "Everyday or commercial fashion is the subject of the video.",
                 "NOT_FASHION": " ".join(DEFINITIONS["NOT_FASHION"][1:])},
}
IS_FASHION_QUESTION_FULL = {   # jcm's D2: FASHION lists the four type questions + examples (D2-lean = IS_FASHION_QUESTION)
    "type": "choice",
    "instructions": IS_FASHION_QUESTION["instructions"],
    "criteria": {
        "FASHION": "Fashion is the subject. The video answers one of: " + " ".join(
            f"{q} ({e})" for t, (q, d, e) in DEFINITIONS.items() if t != "NOT_FASHION"),
        "NOT_FASHION": " ".join(DEFINITIONS["NOT_FASHION"][1:]),
    },
}
FASHION_TYPE_QUESTION = {
    "type": "choice",
    "instructions": ("This short Instagram video is about fashion. Classify it by its MAIN INTENT into one of "
                     f"the five fashion types. Rules: {' '.join(BORDERLINE.values())}"),
    "criteria": {t: f"{q} {d} Examples: {e}" for t, (q, d, e) in DEFINITIONS.items() if t != "NOT_FASHION"},
}
ONE_VS_REST = {   # one independent yes/no question per class
    f"is_{t.lower()}": {"type": "noul",
                        "instructions": f"Is the MAIN INTENT of this short Instagram video {t}: {q} {d} {_RULES}"}
    for t, (q, d, e) in DEFINITIONS.items()
}
# The pair asked on its own (only breaks a tie between the two). Chosen before any 6-category run, from the
# taxonomy: both show people posing in looks and differ only by the setting (runway / event or not).
PAIR_TYPES = ("OUTFIT_STYLING", "RUNWAYS_EVENTS")
PAIR_NAME = "pair_" + "_vs_".join(t.split("_")[0].lower() for t in PAIR_TYPES)
PAIR_QUESTION = {
    "type": "choice",
    "instructions": "This short Instagram video is about fashion. Considering only these two options, which "
                    "describes its MAIN INTENT better?",
    "criteria": {t: f"{DEFINITIONS[t][0]} {DEFINITIONS[t][1]}" for t in PAIR_TYPES},
}
# Member name -> question. "video_type" is exactly config D's question (the baseline inside the same call).
ENSEMBLE_QUESTIONS = {"video_type": VIDEO_TYPE_QUESTION, "intent": INTENT_QUESTION, "retailer": RETAILER_QUESTION,
                      "contrastive": CONTRASTIVE_QUESTION, "examples": EXAMPLES_QUESTION,
                      "is_fashion": IS_FASHION_QUESTION, "fashion_type": FASHION_TYPE_QUESTION, **ONE_VS_REST,
                      PAIR_NAME: PAIR_QUESTION}
for _q in (INTENT_QUESTION, RETAILER_QUESTION, CONTRASTIVE_QUESTION, EXAMPLES_QUESTION):
    assert set(_q["criteria"]) == set(VIDEO_TYPES)

# ---- lean (configs L*): fewer tokens per request, for the cost / accuracy Pareto front ----------------------
SHORT_QUESTION = {   # only the official one-line question of each class (~4x fewer tokens than D's question)
    "type": "choice",
    "instructions": "Main intent of this short Instagram video, for a fashion retailer. NOT_FASHION if clothes "
                    "are only incidental, or if it is about bridalwear or costumes.",
    "criteria": {t: q for t, (q, d, e) in DEFINITIONS.items()},
}
# ---- prompt fixes (config DF): the official text plus rules written from the dev errors -------------------
# Unlike everything above, these rules come from RESULTS: the 31 dev clips config D got wrong in
# experiment 2026-12-04_dev_v5-baseline (review in bench/experiments/2026-12-04_dev_prompt-fixes/README.md).
# Dev scores of these questions are therefore optimistic; only the test split is a fair check.
FIXES = {
    1: {   # events that are not about showing looks; photoshoots taken for events
        "RUNWAYS_EVENTS": "Only when the action is showing looks: models walking a runway, backstage of a show, "
                          "arrivals, or guests posing for photographers on a red carpet or at a photo call, with "
                          "visible signs of it (a runway, an audience, a press line, several photographers).",
        "NOT_FASHION": "Concerts, DJ sets, festivals, sports, product launches, ceremonies, pop-ups, press "
                       "conferences, autographs and seated guests are NOT_FASHION, even with famous people or a "
                       "sponsor wall.",
        "OUTFIT_STYLING": "A model posing in a studio, or a person with one photographer in a private place, is "
                          "a photoshoot: OUTFIT_STYLING, not RUNWAYS_EVENTS.",
    },
    2: {   # the product shown is not clothing
        "rule": "HAUL, SHOPPING_DISCOVERY and OUTFIT_STYLING apply only when the items are clothing, shoes, bags, "
                "jewellery or accessories.",
        "NOT_FASHION": "Makeup, skincare, hair, perfume, food, gifts and merchandise are NOT_FASHION, even from a "
                       "fashion brand and even when a well-dressed person presents them. A \"get ready with me\" "
                       "about skincare or makeup is NOT_FASHION.",
    },
    3: {   # a dressed person, clothes not the subject
        "OUTFIT_STYLING": "Only when the look is deliberately presented: full-body or mirror framing, turning, "
                          "close-ups on garments, styling text, or the outfit named.",
        "NOT_FASHION": "A selfie, a dance, a trip, a family moment or a day at an event where the clothes are "
                       "simply worn is NOT_FASHION. A brand film where garments are not shown as a look (history, "
                       "landscape, values) is NOT_FASHION.",
    },
    4: {   # someone talks: the topic decides
        "rule": "When someone talks, read the on-screen text and listen to the speech before looking at the "
                "setting.",
        "FASHION_COMMENTARY": "Includes people commenting on their own or each other's look, also at an event. "
                              "The talk must be about garments, outfits, trends or shows.",
        "NOT_FASHION": "Talk about something else (business, marketing, a film, a product that is not clothing), "
                       "or whose topic cannot be told, is NOT_FASHION.",
    },
    5: {   # a brand showing its own line
        "HAUL": "Only items presented as bought, received or picked in a store. A brand or creator modelling its "
                "own line is a campaign: OUTFIT_STYLING.",
    },
}


def fixed_question(numbers, base=None):
    """The official question (or `base`) with the rules of the given fixes appended."""
    base = base or VIDEO_TYPE_QUESTION
    rules = [FIXES[n]["rule"] for n in numbers if "rule" in FIXES[n]]
    criteria = {t: " ".join([text] + [FIXES[n][t] for n in numbers if t in FIXES[n]])
                for t, text in base["criteria"].items()}
    return {"type": "choice", "instructions": " ".join([base["instructions"]] + rules), "criteria": criteria}


# Fix 6, two-step by SUBJECT: what the video shows (which the model can see) instead of "is it fashion?".
SUBJECT_QUESTION = {
    "type": "choice",
    "instructions": "What does this short Instagram video mainly show off, try on, sell or discuss? Judge the "
                    "whole video, not the account that posted it.",
    "criteria": {
        "CLOTHING": "Everyday or designer clothing, shoes, bags, jewellery or accessories: worn and presented as "
                    "a look, tried on, displayed in a store, shown on a runway or red carpet, or talked about.",
        "BRIDAL_COSTUME": "Wedding dresses or bridalwear, or costumes, cosplay or fancy dress.",
        "BEAUTY_OTHER_PRODUCT": "Makeup, skincare, hair, perfume, food, drinks, gifts, merchandise or any other "
                                "product that is not clothing.",
        "PERFORMANCE_EVENT": "A concert, DJ set, festival, sports event, ceremony, product launch, press "
                             "conference or party, where nobody is showing a look to photographers or on a runway.",
        "PERSON_PLACE_STORY": "A person, a place or a story: a selfie, a dance, a trip, daily life, comedy, an "
                              "interview or talk about a topic other than clothes. Clothes are simply worn.",
    },
}
SUBJECT_FASHION = "CLOTHING"
TYPE_FIXED_QUESTION = fixed_question([1, 4, 5], base=FASHION_TYPE_QUESTION)
FIX_QUESTIONS = {"video_type": VIDEO_TYPE_QUESTION,           # control: exactly config D's question
                 "fix_1_2": fixed_question([1, 2]),
                 "fix_1_5": fixed_question([1, 2, 3, 4, 5]),
                 "subject": SUBJECT_QUESTION,
                 "fashion_type": FASHION_TYPE_QUESTION,       # official type question (same text as in DE)
                 "fashion_type_fixed": TYPE_FIXED_QUESTION}
# ---- prompt fixes, round 2 (config DF2): from the dev errors that F4 (two-step by subject) still makes ------
# Review of those errors: step 1 rejects people posing in a styled look and lets through front rows and
# merchandise; step 2 sends collections shown on mannequins to RUNWAYS_EVENTS, carpet small talk to
# FASHION_COMMENTARY, and (fix 5) a shopper's try-on to OUTFIT_STYLING. Written from dev: optimistic there.
SUBJECT_QUESTION_V2 = {
    "type": "choice",
    "instructions": SUBJECT_QUESTION["instructions"],
    "criteria": {
        "CLOTHING": SUBJECT_QUESTION["criteria"]["CLOTHING"] + " Includes a person who turns the camera on "
                    "their own outfit or poses to show a styled look, even in a short or close shot, and a "
                    "collection displayed on mannequins.",
        "BRIDAL_COSTUME": SUBJECT_QUESTION["criteria"]["BRIDAL_COSTUME"],
        "BEAUTY_OTHER_PRODUCT": "Makeup, skincare, hair, perfume, food, drinks, gifts, charms, keyrings, toys, "
                                "homeware, merchandise or any other product that is not clothing.",
        "PERFORMANCE_EVENT": SUBJECT_QUESTION["criteria"]["PERFORMANCE_EVENT"] + " Also guests seated in the "
                             "audience or front row of a show, when no look is being shown.",
        "PERSON_PLACE_STORY": "A person, a place or a story: someone seen while doing something else (dancing, "
                              "playing, laughing, travelling, daily life, comedy), or an interview or talk about a "
                              "topic other than clothes. Clothes are simply worn and nothing draws attention to them.",
    },
}
FIXES_V2 = {
    4: {"FASHION_COMMENTARY": "Includes interviews where people are asked about, and describe, their own or each "
                              "other's look. The talk must be about garments, outfits, trends or shows.",
        "RUNWAYS_EVENTS": "Guests greeting or complimenting each other while they arrive or pose on a carpet are "
                          "still RUNWAYS_EVENTS."},
    5: {"HAUL": "A shopper trying on several pieces from a store or a brand, at home or in a fitting room, is "
                "HAUL even when the brand's logo appears.",
        "OUTFIT_STYLING": "A brand or designer presenting its own line, with its own sale or shop message, is a "
                          "campaign: OUTFIT_STYLING."},
    6: {"SHOPPING_DISCOVERY": "A collection displayed on mannequins, racks or tables with no models wearing it "
                              "(showroom, presentation, pop-up) is SHOPPING_DISCOVERY, also during a fashion week."},
}


def _type_v2():
    q = fixed_question([1], base=FASHION_TYPE_QUESTION)
    criteria = {t: " ".join([text] + [FIXES_V2[n][t] for n in FIXES_V2 if t in FIXES_V2[n]])
                for t, text in q["criteria"].items()}
    return {"type": "choice", "instructions": q["instructions"] + " " + FIXES[4]["rule"], "criteria": criteria}


TYPE_QUESTION_V2 = _type_v2()
TALK_QUESTION = {   # diagnostic: does the model hear what is said?
    "type": "choice",
    "instructions": "Listen to the speech and read the on-screen text of this short Instagram video. What are "
                    "the people talking about?",
    "criteria": {"LOOKS": "The clothes, shoes, bags or accessories that they or others wear or show.",
                 "FASHION_TOPIC": "Another fashion topic: trends, a show, a collection, a designer, fashion news.",
                 "OTHER_TOPIC": "Something that is not fashion.",
                 "NO_TALK": "Nobody talks (music or ambient sound only), or the topic cannot be told."},
}
FIX2_QUESTIONS = {"video_type": VIDEO_TYPE_QUESTION,            # official question (needed for the run's own answer)
                  "subject": SUBJECT_QUESTION, "fashion_type_fixed": TYPE_FIXED_QUESTION,   # F4 again: the control
                  "subject_v2": SUBJECT_QUESTION_V2, "fashion_type_v2": TYPE_QUESTION_V2, "talk": TALK_QUESTION}
# Short two-step: the two steps of R with one line per option (the question text is most of R's cost on few frames)
SUBJECT_QUESTION_SHORT = {
    "type": "choice",
    "instructions": "What does this short Instagram video mainly show off, try on, sell or discuss?",
    "criteria": {
        "CLOTHING": "Clothing, shoes, bags, jewellery or accessories: worn or posed in as a look, tried on, displayed "
                    "in a store or on mannequins, shown on a runway or red carpet, or talked about.",
        "BRIDAL_COSTUME": "Bridalwear, costumes or cosplay.",
        "BEAUTY_OTHER_PRODUCT": "Makeup, hair, perfume, food, merchandise or any other product that is not clothing.",
        "PERFORMANCE_EVENT": "A concert, sports event, ceremony, party or seated audience, with no look being shown.",
        "PERSON_PLACE_STORY": "A person, place or story; clothes are simply worn.",
    },
}
TYPE_QUESTION_SHORT = {
    "type": "choice",
    "instructions": "This short Instagram video is about fashion. What is its main intent?",
    "criteria": {t: SHORT_QUESTION["criteria"][t] for t in VIDEO_TYPES if t != "NOT_FASHION"},
}
QUESTIONS = {"classify": {"video_type": VIDEO_TYPE_QUESTION},
             "combined": {"video_type": VIDEO_TYPE_QUESTION, **GARMENT_QUESTIONS},
             "ensemble": ENSEMBLE_QUESTIONS,
             "short": {"video_type": SHORT_QUESTION},
             "fixes": FIX_QUESTIONS,
             "fixes2": FIX2_QUESTIONS,
             # F4 on its own (validated on test in 2026-12-04_test_prompt-fixes-test): only its two questions
             "two_step": {"subject": SUBJECT_QUESTION, "fashion_type_fixed": TYPE_FIXED_QUESTION},
             # G1 of round 2 on its own (0.90 on dev, not run on test): revised subject question, same type question
             "two_step_v2": {"subject_v2": SUBJECT_QUESTION_V2, "fashion_type_fixed": TYPE_FIXED_QUESTION},
             "two_step_short": {"subject_short": SUBJECT_QUESTION_SHORT, "fashion_type_short": TYPE_QUESTION_SHORT}}


def two_step_distribution(answers, type_key="fashion_type_fixed", subject_key="subject"):
    """P(NOT_FASHION) = 1 - P(subject is clothing); P(type) = P(clothing) x P(type | fashion). Same as F4."""
    fashion = answers[subject_key]["probabilities"].get(SUBJECT_FASHION, 0.0)
    types = answers[type_key]["probabilities"]
    p = [1 - fashion if t == "NOT_FASHION" else fashion * types.get(t, 0.0) for t in VIDEO_TYPES]
    total = sum(p)
    return [x / total for x in p] if total > 0 else [1 / len(p)] * len(p)

# Media sent: the cached 20 s clip, or a copy that is cut (seconds), sped up (speed: the API reads ~1 frame per
# second of video, so 2x = half the frames over the same 20 s), without audio, downscaled (height in pixels,
# aspect kept) and/or cropped to the centre (crop = fraction of the width and of the height that is kept).
# Copies are cached in secrets/clips_media/ (Inditex data, gitignored) and identified by sha256 in the request log.
MEDIA_DEFAULT = {"seconds": None, "speed": 1, "audio": True, "height": None, "crop": None}
MEDIA_CACHE = SECRETS / "clips_media"
MIN_OUTPUT_S = 1.0   # never speed a clip up below 1 s of video (at least one frame)


def media_spec(media=None):
    return {**MEDIA_DEFAULT, **(media or {})}


def media_key(media):
    m = media_spec(media)
    return f"t{m['seconds'] or 'all'}_x{m['speed']}_{'audio' if m['audio'] else 'noaudio'}" + \
        (f"_h{m['height']}" if m["height"] else "") + (f"_crop{m['crop']:g}" if m["crop"] else "")


def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return bool(out.strip())


def atempo(speed):
    """ffmpeg's atempo takes 0.5-2.0: chain it for larger factors."""
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    return ",".join(parts + [f"atempo={speed:g}"])


def media_clip(clip, media=None):
    """(path, applied media) of the video actually sent for this clip."""
    m = media_spec(media)
    src = REPO / clip.path
    if m == MEDIA_DEFAULT:
        return src, m
    duration = min(clip.duration_s, m["seconds"] or clip.duration_s)
    speed = max(1.0, min(m["speed"], duration / MIN_OUTPUT_S))   # short clips: keep >= 1 s of video
    applied = {**m, "speed_applied": round(speed, 3), "input_seconds": round(duration, 3)}
    out = MEDIA_CACHE / media_key(m) / f"{clip.clip_id}.mp4"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp.mp4")   # per process: parallel lanes share the media folder
        cmd = ["ffmpeg", "-y", "-loglevel", "error"] + (["-t", str(m["seconds"])] if m["seconds"] else []) + \
            ["-i", str(src)]
        vf = ([f"crop=trunc(iw*{m['crop']}/2)*2:trunc(ih*{m['crop']}/2)*2"] if m["crop"] else []) + \
            ([f"scale=-2:{m['height']}"] if m["height"] else []) + ([f"setpts=PTS/{speed}"] if speed != 1 else [])
        if vf:
            cmd += ["-filter:v", ",".join(vf)]
        if m["audio"] and has_audio(src):
            cmd += (["-filter:a", atempo(speed)] if speed != 1 else []) + ["-c:a", "aac"]
        else:
            cmd += ["-an"]
        if not vf and not m["seconds"]:   # only the audio is dropped: video stream copied unchanged
            cmd += ["-c:v", "copy", str(tmp)]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", str(tmp)]
        subprocess.run(cmd, check=True)
        tmp.rename(out)
    return out, applied

# jcm's D2 / D2-lean: two questions in one call; video_type = NOT_FASHION if is_fashion says so, else fashion_type
TWO_QUESTION_TASKS = {"two_questions", "two_questions_lean"}
QUESTIONS["two_questions"] = {"is_fashion": IS_FASHION_QUESTION_FULL, "fashion_type": FASHION_TYPE_QUESTION}
QUESTIONS["two_questions_lean"] = {"is_fashion": IS_FASHION_QUESTION, "fashion_type": FASHION_TYPE_QUESTION}
assert set(VIDEO_TYPE_QUESTION["criteria"]) == set(VIDEO_TYPES)
assert set(FASHION_TYPE_QUESTION["criteria"]) == set(FASHION_TYPES)


def question_tokens(questions):
    """Rough text tokens of some questions (~4 characters per token; measured on configs D and DG)."""
    import json
    return round(len(json.dumps(questions)) / 4)


def frozen(task, media=None):
    out = {"model": MODEL, "api_version": API_VERSION, "task": task, "questions": QUESTIONS[task],
           "worn_threshold": WORN_THRESHOLD}
    if media:   # only lean configs: D, DG, DE keep their frozen hash
        out["media"] = media_spec(media)
    return out


_client, _lock = None, threading.Lock()


def client():
    global _client
    with _lock:
        if _client is None:
            from google import genai
            _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"api_version": API_VERSION})
    return _client


def key_fingerprint():
    return hashlib.sha256(os.environ.get("GEMINI_API_KEY", "").encode()).hexdigest()[:8]


def dump(obj):
    return obj.model_dump(mode="json", exclude_none=True) if hasattr(obj, "model_dump") else obj


def predict(clip, task, media=None):
    if clip.gs_uri:
        raise ValueError("the Decisions API does not accept gs:// URIs: run prepare without BENCH_BUCKET")
    if media:
        path, applied = media_clip(clip, media)
        data = path.read_bytes()
        ref = {"clip_id": clip.clip_id, "sent_as": "inline", "bytes": len(data),
               "sha256": hashlib.sha256(data).hexdigest(), "file": str(path.relative_to(REPO)), "media": applied}
    else:
        data, ref = clip.video_bytes(), clip.video_ref()
    video = {"type": "video", "data": base64.b64encode(data).decode(), "mime_type": "video/mp4"}
    request = {"api": "decisions.create", "api_version": API_VERSION, "model": MODEL,
               "api_key_sha256": key_fingerprint(),   # which key paid (not reversible to the key)
               "input": [{"type": "video", "mime_type": "video/mp4", "video": ref}],
               "questions": QUESTIONS[task]}
    t0 = time.perf_counter()
    try:
        resp = client().decisions.create(model=MODEL, input=[video], questions=QUESTIONS[task])
    except Exception as e:
        e.request = request   # logged with the error by the backbone
        raise
    latency = time.perf_counter() - t0

    raw = dump(resp)
    usage = dump(resp.usage) if resp.usage else {}
    usage.update(input_tokens=usage.get("total_input_tokens", 0), output_tokens=usage.get("total_output_tokens", 0),
                 model=MODEL)
    answers = resp.answers or {}
    if task in TWO_QUESTION_TASKS:   # jcm's D2 / D2-lean
        is_fashion = getattr(answers.get("is_fashion"), "choice", None)
        fashion_type = getattr(answers.get("fashion_type"), "choice", None)
        video_type = "NOT_FASHION" if is_fashion == "NOT_FASHION" else \
            fashion_type if is_fashion == "FASHION" and fashion_type in FASHION_TYPES else None
        choice = {"is_fashion": dump(answers.get("is_fashion")), "fashion_type": dump(answers.get("fashion_type"))}
    elif "video_type" in QUESTIONS[task]:
        choice = answers.get("video_type")
        video_type = getattr(choice, "choice", None)
    else:   # two-step: the answer is derived from the two questions (kept in raw, so it can be recomputed)
        try:
            subject_key = next(k for k in QUESTIONS[task] if k.startswith("subject"))
            type_key = next(k for k in QUESTIONS[task] if k.startswith("fashion_type"))
            p = two_step_distribution(raw["answers"], type_key=type_key, subject_key=subject_key)
            video_type, choice = VIDEO_TYPES[max(range(len(p)), key=p.__getitem__)], None
            raw["derived"] = {"video_type": video_type, "probabilities": dict(zip(VIDEO_TYPES, p))}
        except Exception as e:  # noqa: BLE001
            video_type, choice = None, f"{type(e).__name__}: {e}"
    invalid = None if video_type in VIDEO_TYPES else f"no usable video_type answer: {dump(choice)!r}"
    garments = []
    if task == "combined" and video_type != "NOT_FASHION":
        garments = sorted(family for key, family in GARMENT_KEYS.items()
                          if getattr(answers.get(key), "noul", 0) >= WORN_THRESHOLD)
    return Result(video_type=None if invalid else video_type, garments=garments, latency_s=latency,
                  usage=usage, raw=raw, invalid=invalid, request=request)


def estimate_usage(clip, task, media=None):
    m = media_spec(media)
    if media:   # ~66 tokens per frame (1 per second of video sent), ~35 audio tokens per second, ~3 text per frame
        duration = min(clip.duration_s, m["seconds"] or clip.duration_s)
        seconds_sent = duration / max(1.0, min(m["speed"], duration / MIN_OUTPUT_S))
        frames = max(1, math.ceil(seconds_sent))
        tokens = frames * 69 + (35 * seconds_sent if m["audio"] else 0) + question_tokens(QUESTIONS[task])
        return {"input_tokens": round(tokens), "output_tokens": 0, "model": MODEL}
    text = 70 + question_tokens(QUESTIONS[task])   # + ~70 tokens of frame timestamps
    return {"input_tokens": text + prices.EST_VIDEO_TOKENS_PER_S * clip.duration_s, "output_tokens": 0,
            "model": MODEL}
