"""What the modular-pipeline configurations share: the project's own local stages (run.py up to `export`: decode,
quality, YOLO pose, tracking, protagonist, visibility, keyframes, crops) pick a few full frames, and ONE model call
classifies those frames instead of the video. Question text, options and prompt are the ones of D and B, so the only
difference is what the model sees (keyframes without audio instead of the whole video).
  - No protagonist keyframe found -> NOT_FASHION without any model call (0 tokens).
  - latency_s = local stages + model call. usage["local_seconds"] holds the local part.
  - Cost counts the API only: the local compute is NOT priced (see local_seconds).
  - The local stages run for every request (no cache), so latency and throughput are real.
MODULAR_PYTHON (secrets/.env) = interpreter that has the pipeline's requirements, if not the one running the bench."""
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.configs import _decision_common as d
from bench.configs import _gemini_common as g
from bench.result import REPO, Result
from bench.taxonomy import VIDEO_TYPES

MAX_FRAMES = 4
FRAMES_NOTE = ("The video is given as a few keyframes of one short Instagram video, in time order, without audio.")
LOCAL = {"stages": "run.py --to export", "max_frames": MAX_FRAMES, "frames": "evenly spaced over the keyframes",
         "frames_note": FRAMES_NOTE}


def local_frozen():
    return {**LOCAL, "config_yaml_sha256": hashlib.sha256((REPO / "config.yaml").read_bytes()).hexdigest()}


def spread(items, n):
    """At most n items, evenly spaced, first and last included."""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def keyframes(clip):
    """(JPEG bytes of the chosen full frames, seconds the local stages took)."""
    with tempfile.TemporaryDirectory() as out:
        t0 = time.perf_counter()
        r = subprocess.run([os.environ.get("MODULAR_PYTHON") or sys.executable, "-W", "ignore", str(REPO / "run.py"),
                            str(REPO / clip.path), "--out", out, "--to", "export"],
                           cwd=REPO, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"local stages failed: {r.stderr[-400:]}")
        seconds = time.perf_counter() - t0
        items = json.loads((Path(out) / "manifest.json").read_text())["items"]
        # two protagonists can share a frame: keep each frame once, in time order
        frames = {it["frame_idx"]: it["images"]["frame"] for it in items if "frame" in it["images"]}
        chosen = spread([frames[i] for i in sorted(frames)], MAX_FRAMES)
        return [(Path(out) / f).read_bytes() for f in chosen], seconds


def images_ref(clip, images):
    return {"clip_id": clip.clip_id, "frames": [{"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                                                for b in images]}


def no_person(usage, seconds, request):
    return Result(video_type="NOT_FASHION", garments=[], latency_s=seconds,
                  usage={**usage, "input_tokens": 0, "output_tokens": 0, "local_seconds": seconds},
                  raw={"skipped": "no protagonist keyframe: no model call"}, request=request)


def predict_decision(clip):
    images, local_s = keyframes(clip)
    request = {"api": "decisions.create", "api_version": d.API_VERSION, "model": d.MODEL,
               "api_key_sha256": d.key_fingerprint(), "input": images_ref(clip, images),
               "questions": d.QUESTIONS["classify"], "text": FRAMES_NOTE}
    if not images:
        return no_person({"model": d.MODEL}, local_s, request)
    blocks = [{"type": "text", "text": FRAMES_NOTE},
              *({"type": "image", "data": base64.b64encode(b).decode(), "mime_type": "image/jpeg"} for b in images)]
    t0 = time.perf_counter()
    try:
        resp = d.client().decisions.create(model=d.MODEL, input=blocks, questions=d.QUESTIONS["classify"])
    except Exception as e:
        e.request = request   # logged with the error by the backbone
        raise
    latency = local_s + time.perf_counter() - t0

    usage = d.dump(resp.usage) if resp.usage else {}
    usage.update(input_tokens=usage.get("total_input_tokens", 0), output_tokens=usage.get("total_output_tokens", 0),
                 model=d.MODEL, local_seconds=local_s)
    choice = (resp.answers or {}).get("video_type")
    video_type = getattr(choice, "choice", None)
    invalid = None if video_type in VIDEO_TYPES else f"no usable video_type answer: {d.dump(choice)!r}"
    return Result(video_type=None if invalid else video_type, garments=[], latency_s=latency, usage=usage,
                  raw=d.dump(resp), invalid=invalid, request=request)


def predict_gemini(clip):
    from google.genai import types

    images, local_s = keyframes(clip)
    prompt, schema = g.TASKS["classify"]["prompt"], g.TASKS["classify"]["schema"]
    request = {"api": "generate_content", "project": os.environ.get("GOOGLE_CLOUD_PROJECT"), "location": g.location(),
               "api_version": g.API_VERSION, "model": g.MODEL, "input": images_ref(clip, images),
               "text": [FRAMES_NOTE, prompt], "schema": schema}
    if not images:
        return no_person({"location": g.location()}, local_s, request)
    contents = [FRAMES_NOTE, *(types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images), prompt]
    config = types.GenerateContentConfig(response_mime_type="application/json", response_json_schema=schema)
    t0 = time.perf_counter()
    try:
        resp = g.client().models.generate_content(model=g.MODEL, contents=contents, config=config)
    except Exception as e:
        e.request = request
        raise
    latency = local_s + time.perf_counter() - t0

    usage = resp.usage_metadata.model_dump(mode="json", exclude_none=True) if resp.usage_metadata else {}
    usage["input_tokens"] = usage.get("prompt_token_count", 0) + usage.get("tool_use_prompt_token_count", 0)
    usage["output_tokens"] = usage.get("candidates_token_count", 0) + usage.get("thoughts_token_count", 0)
    usage.update(location=g.location(), local_seconds=local_s)
    try:  # the response is billed: keep it even if the answer is unusable
        out = resp.parsed if isinstance(resp.parsed, dict) else json.loads(resp.text)
        invalid = None if out.get("video_type") in VIDEO_TYPES else f"video_type outside taxonomy: {out.get('video_type')!r}"
    except Exception as e:  # noqa: BLE001
        out, invalid = {}, f"unparsable answer: {type(e).__name__}: {e}"
    return Result(video_type=None if invalid else out["video_type"], garments=[], latency_s=latency, usage=usage,
                  raw=g.slim(resp.model_dump(mode="json", exclude_none=True)), invalid=invalid, request=request)
