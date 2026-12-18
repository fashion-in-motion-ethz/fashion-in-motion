"""Garment taggers. A tagger looks at one image and returns attribute -> (value, confidence).

    {"garment_type": ("t-shirt", 0.93), "colour": ("navy", 0.81), ...}
    value None = "not observed". Stage 11 (`tag`) loops over manifest.json and writes tags.json.

`NullTagger` returns nothing, `GeminiTagger` asks Gemini on Vertex AI. Another tagger (e.g. the Inditex one)
only needs a `tag(image_path, region)` method; select it in config.yaml under `tag.backend`.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path


class Tagger:
    def tag(self, image_path: str | Path, region: str = "person") -> dict[str, tuple[str | None, float]]:
        raise NotImplementedError


class NullTagger(Tagger):
    """Placeholder that returns nothing, so downstream code can be developed today."""

    def tag(self, image_path, region="person"):
        return {}


REGION_HINT = {
    "person": "the full outfit of the person",
    "top": "the garment worn on the upper body (top, shirt, jacket, dress top...)",
    "bottom": "the garment worn on the lower body (trousers, skirt, shorts...)",
}


def build_prompt(attributes: list[str], region: str) -> str:
    keys = ", ".join(attributes)
    return (
        f"You tag clothing for a fashion retailer. The image shows {REGION_HINT.get(region, REGION_HINT['person'])}.\n"
        f"Return one JSON object with exactly these keys: {keys}.\n"
        'Each value is {"value": <short lowercase string, or null if not visible or not applicable>, '
        '"confidence": <number from 0 to 1>}.\n'
        "Describe only what is visible. Do not guess hidden parts. Answer with JSON only."
    )


def parse_tags(text: str, attributes: list[str]) -> dict[str, tuple[str | None, float]]:
    """Turn the model's reply into attribute -> (value, confidence). Missing or malformed -> (None, 0.0)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        raw = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        raw = {}
    out = {}
    for a in attributes:
        v = raw.get(a)
        if isinstance(v, dict):
            val, conf = v.get("value"), v.get("confidence", 0.0)
        else:
            val, conf = v, 0.0
        if not isinstance(val, str) or not val.strip():
            val = None
        try:
            conf = min(1.0, max(0.0, float(conf)))
        except (TypeError, ValueError):
            conf = 0.0
        out[a] = (val.strip().lower() if val else None, conf if val else 0.0)
    return out


class GeminiTagger(Tagger):
    """Gemini on Vertex AI. Needs Application Default Credentials (gcloud auth application-default login)."""

    def __init__(self, model, project, location, attributes, retries=3):
        from google import genai
        from google.genai import types
        self._types = types
        self._client = genai.Client(vertexai=True, project=project, location=location)
        self.model, self.attributes, self.retries = model, list(attributes), retries

    def tag(self, image_path, region="person"):
        part = self._types.Part.from_bytes(data=Path(image_path).read_bytes(), mime_type="image/jpeg")
        cfg = self._types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        for attempt in range(self.retries):
            try:
                r = self._client.models.generate_content(
                    model=self.model, contents=[part, build_prompt(self.attributes, region)], config=cfg)
                return parse_tags(r.text, self.attributes)
            except Exception as e:  # retry only rate limits / transient server errors
                code = getattr(e, "code", None)
                if code not in (429, 500, 503) or attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)


def make_tagger(cfg: dict) -> Tagger:
    c = cfg["tag"]
    if c["backend"] == "null":
        return NullTagger()
    if c["backend"] == "gemini":
        return GeminiTagger(c["model"], c["project"], c["location"], c["attributes"])
    raise ValueError(f"unknown tag.backend {c['backend']!r}; choose gemini or null")
