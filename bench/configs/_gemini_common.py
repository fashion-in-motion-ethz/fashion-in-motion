"""What the Gemini configurations share: model, endpoint, prompts and JSON schemas.
Two tasks: "classify" (video type only) and "combined" (video type + garments). The classification text is
identical in both, so the difference in cost and quality comes only from the garment task.
Processing mode (agentic / static) is set by each configuration file."""
import hashlib
import json
import os
import threading
import time

from bench import prices
from bench.result import Result
from bench.configs import _decision_common as d
from bench.taxonomy import DEFINITIONS, GARMENTS, RULES, VIDEO_TYPES

MODEL = "gemini-3.8-flash"
API_VERSION = "v1beta1"   # agentic mode exists only here; static configs use it too so the endpoint is identical

CLASSIFY = [
    "You classify a short Instagram video for a fashion retailer. Fill every field of the JSON schema.",
    "",
    "video_type: the MAIN INTENT of the video, not only what is visible. One of:",
    *(f"- {t}: {q} {d} Examples: {e}" for t, (q, d, e) in DEFINITIONS.items()),
    f"Rules: {RULES}",
]
GARMENTS_TASK = [
    "",
    "garments: every garment family WORN by the main person or people in the video, from the allowed values.",
    "Ignore garments that are only held, on hangers or worn by people in the background. Each family at most",
    "once. If video_type is NOT_FASHION, return an empty list.",
]
# Short prompt: only the official one-line question of each class (same text as the Decisions API short question).
SHORT = [
    "Classify this short Instagram video for a fashion retailer by its main intent. video_type is one of:",
    *(f"- {t}: {q}" for t, q in d.SHORT_QUESTION["criteria"].items()),
    "NOT_FASHION if clothes are only incidental, or if the video is about bridalwear or costumes.",
]
# Improved prompt: the two-step by subject of the prompt-fixes experiments (F4), same question texts as the
# Decisions API. The model answers both steps in one response; video_type = NOT_FASHION unless subject is CLOTHING.
FASHION_TYPES = [t for t in VIDEO_TYPES if t != "NOT_FASHION"]
TWO_STEP = [
    "You classify a short Instagram video for a fashion retailer. Fill every field of the JSON schema.",
    "",
    f"subject: {d.SUBJECT_QUESTION['instructions']} One of:",
    *(f"- {k}: {v}" for k, v in d.SUBJECT_QUESTION["criteria"].items()),
    "",
    "fashion_type: assume the video is about fashion and classify it by its MAIN INTENT into one of the five "
    "fashion types (answer this even when subject is not CLOTHING). "
    + d.TYPE_FIXED_QUESTION["instructions"].split("fashion types. ", 1)[1],
    *(f"- {t}: {v}" for t, v in d.TYPE_FIXED_QUESTION["criteria"].items()),
]
VIDEO_TYPE_FIELD = {"video_type": {"type": "string", "enum": VIDEO_TYPES}}
TWO_STEP_FIELDS = {"subject": {"type": "string", "enum": list(d.SUBJECT_QUESTION["criteria"])},
                   "fashion_type": {"type": "string", "enum": FASHION_TYPES}}
GARMENTS_FIELD = {"garments": {"type": "array", "items": {"type": "string", "enum": GARMENTS}}}

TASKS = {
    "classify": {"prompt": "\n".join(CLASSIFY),
                 "schema": {"type": "object", "properties": VIDEO_TYPE_FIELD, "required": ["video_type"]}},
    "short": {"prompt": "\n".join(SHORT),
              "schema": {"type": "object", "properties": VIDEO_TYPE_FIELD, "required": ["video_type"]}},
    "two_step": {"prompt": "\n".join(TWO_STEP),
                 "schema": {"type": "object", "properties": TWO_STEP_FIELDS, "required": ["subject", "fashion_type"]}},
    "combined": {"prompt": "\n".join(CLASSIFY + GARMENTS_TASK),
                 "schema": {"type": "object", "properties": {**VIDEO_TYPE_FIELD, **GARMENTS_FIELD},
                            "required": ["video_type", "garments"]}},
}


def frozen(task, **mode):
    return {"model": MODEL, "api_version": API_VERSION, "task": task, **TASKS[task], **mode}


_client, _lock = None, threading.Lock()


def location():
    return os.environ.get("GOOGLE_CLOUD_LOCATION", "global")   # global and regional endpoints are priced differently


def client():
    global _client
    with _lock:
        if _client is None:
            from google import genai
            from google.genai import types
            _client = genai.Client(enterprise=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location=location(),
                                   http_options=types.HttpOptions(api_version=API_VERSION))
    return _client


def predict(clip, task, processing, fps=None, thinking=None, resolution=None, media=None):
    """thinking: MINIMAL / LOW / MEDIUM / HIGH; resolution: LOW / MEDIUM / HIGH (media_resolution);
    media: a cut / silent / downscaled / cropped copy of the clip (_decision_common.media_clip), sent inline."""
    from google.genai import types

    ref = clip.video_ref()
    if media:
        if clip.gs_uri:
            raise ValueError("media variants are sent inline: run prepare without BENCH_BUCKET")
        path, applied = d.media_clip(clip, media)
        data = path.read_bytes()
        ref = {"clip_id": clip.clip_id, "sent_as": "inline", "bytes": len(data),
               "sha256": hashlib.sha256(data).hexdigest(), "file": str(path.relative_to(d.REPO)), "media": applied}
        source = {"inline_data": types.Blob(data=data, mime_type="video/mp4")}
    else:
        source = ({"file_data": types.FileData(file_uri=clip.gs_uri, mime_type="video/mp4")} if clip.gs_uri else
                  {"inline_data": types.Blob(data=clip.video_bytes(), mime_type="video/mp4")})
    video = types.Part(**source, media_processing=getattr(types.MediaProcessing, processing),
                       video_metadata=types.VideoMetadata(fps=fps) if fps else None)
    extra = {}
    if thinking:
        extra["thinking_config"] = types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, thinking))
    if resolution:
        extra["media_resolution"] = getattr(types.MediaResolution, f"MEDIA_RESOLUTION_{resolution}")
    config = types.GenerateContentConfig(response_mime_type="application/json",
                                         response_json_schema=TASKS[task]["schema"], **extra)
    request = {  # exactly what generate_content receives, serialised by the SDK (video bytes -> size + sha256)
        "api": "generate_content", "project": os.environ.get("GOOGLE_CLOUD_PROJECT"), "location": location(),
        "api_version": API_VERSION, "model": MODEL,
        "contents": [{**video.model_dump(mode="json", exclude_none=True, exclude={"inline_data"}),
                      "video": ref},
                     {"text": TASKS[task]["prompt"]}],
        "config": config.model_dump(mode="json", exclude_none=True)}
    t0 = time.perf_counter()
    try:
        resp = client().models.generate_content(model=MODEL, contents=[video, TASKS[task]["prompt"]], config=config)
    except Exception as e:
        e.request = request   # logged with the error by the backbone
        raise
    latency = time.perf_counter() - t0

    raw = slim(resp.model_dump(mode="json", exclude_none=True))
    usage = resp.usage_metadata.model_dump(mode="json", exclude_none=True) if resp.usage_metadata else {}
    usage["input_tokens"] = usage.get("prompt_token_count", 0) + usage.get("tool_use_prompt_token_count", 0)
    usage["output_tokens"] = usage.get("candidates_token_count", 0) + usage.get("thoughts_token_count", 0)  # thinking = output
    usage["location"] = location()
    try:  # the response is billed: keep it even if the answer is unusable
        out = resp.parsed if isinstance(resp.parsed, dict) else json.loads(resp.text)
        if task == "two_step":   # both steps are in raw; the answer is derived
            out["video_type"] = (out.get("fashion_type") if out.get("subject") == d.SUBJECT_FASHION
                                 else "NOT_FASHION" if out.get("subject") in TWO_STEP_FIELDS["subject"]["enum"] else None)
        invalid = None if out.get("video_type") in VIDEO_TYPES else f"video_type outside taxonomy: {out.get('video_type')!r}"
    except Exception as e:  # noqa: BLE001
        out, invalid = {}, f"unparsable answer: {type(e).__name__}: {e}"
    return Result(video_type=None if invalid else out["video_type"],
                  garments=sorted({g for g in out.get("garments") or [] if g in GARMENTS}),
                  latency_s=latency, usage=usage, raw=raw, invalid=invalid, request=request)


def slim(raw):
    """Agentic responses carry ~2 MB encrypted thought signatures per navigation step (only useful to continue a
    conversation, which we never do): store their sha256 and length instead, so rows stay small but verifiable."""
    for candidate in raw.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            sig = part.get("thought_signature")
            if isinstance(sig, str) and len(sig) > 10_000:
                part["thought_signature"] = {"sha256": hashlib.sha256(sig.encode()).hexdigest(), "chars": len(sig)}
    return raw


def estimate_usage(clip, task):
    prompt = prices.EST_PROMPT_TOKENS.get(task) or round(len(TASKS[task]["prompt"]) / 4) + 100
    return {"input_tokens": prompt + prices.EST_VIDEO_TOKENS_PER_S * clip.duration_s,
            "output_tokens": prices.EST_OUTPUT_TOKENS.get(task, 1000), "location": location()}
