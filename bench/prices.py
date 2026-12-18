"""Every price in one place. List prices, USD, Standard on-demand. Free tiers are ignored (we price production use).
Source: bench/google_cloud_ai_pricing_2026-11-23.csv (official pricing pages, retrieved 2026-11-23):
  https://cloud.google.com/model-garden/pricing and https://cloud.google.com/products/video-intelligence/pricing"""
import datetime
import math

# Gemini 3.8 Flash, per 1M tokens, any input modality (text, image, video, audio). Output includes reasoning
# (thinking) tokens. Only requests returning HTTP 200 are charged. Rows: (valid from, input, cached input, output).
# Until 2026-12-31 the introductory price is applied as 50 % credits back on net spend.
GEMINI_PRICES = {
    "global": [("2000-01-01", 0.75, 0.075, 3.75),
               ("2027-01-01", 1.50, 0.15, 7.50)],
    "non-global": [("2000-01-01", 0.825, 0.0825, 4.125),
                   ("2027-01-01", 1.65, 0.165, 8.25)],
}

# Gemini Decision 1 (Gemini Developer API, paid tier), per 1M input tokens, any modality; it generates 0 output
# tokens. Source: https://aistudio.google.com/docs/models/gemini-decision-1 (read 2026-11-23); not in the CSV.
# The free tier is free but Google may use the data to improve its products: use a paid-tier key for Inditex data.
DECISION_PRICES = [("2000-01-01", 0.10)]

# Video Intelligence, stored video annotation, USD per minute per feature (above the free 1,000 min/month).
# "Per minute of video; partial minutes rounded up": read per video, so a 20 s clip bills 1 minute per feature.
VI_USD_PER_MIN = {"LABEL_DETECTION": 0.10, "PERSON_DETECTION": 0.10}
VI_ROUND_UP_TO_MINUTE = True

# Only for --dry-run estimates (real cost comes from usage metadata).
EST_PROMPT_TOKENS = {"classify": 800, "combined": 1100}    # prompt text + schema (36 garment enums)
EST_VIDEO_TOKENS_PER_S = 102                               # 70 tokens/frame at 1 fps + ~32 audio tokens/s
EST_OUTPUT_TOKENS = {"classify": 1000, "combined": 1400}   # answer + thinking (default level)


def gemini_price(location="global", timestamp=None):
    """(input, cached input, output) USD per 1M tokens for this location at `timestamp` (unix s; default now)."""
    rows = GEMINI_PRICES["global" if location == "global" else "non-global"]
    day = datetime.date.fromtimestamp(timestamp if timestamp is not None else datetime.datetime.now().timestamp())
    return [r for r in rows if r[0] <= day.isoformat()][-1][1:]


def cost_usd(usage, timestamp=None):
    """Cost of one request from the usage dict that a configuration returns, at the request time."""
    if usage.get("model") == "gemini-decision-1":
        day = datetime.date.fromtimestamp(timestamp if timestamp is not None else datetime.datetime.now().timestamp())
        price_in = [p for p in DECISION_PRICES if p[0] <= day.isoformat()][-1][1]
        return usage["input_tokens"] * price_in / 1e6
    if "input_tokens" in usage:
        price_in, price_cached, price_out = gemini_price(usage.get("location", "global"), timestamp)
        cached = usage.get("cached_content_token_count") or 0   # part of the prompt tokens, billed at cache rate
        return ((usage["input_tokens"] - cached) * price_in + cached * price_cached
                + usage["output_tokens"] * price_out) / 1e6
    minutes = usage["video_minutes"]
    if VI_ROUND_UP_TO_MINUTE:
        minutes = math.ceil(minutes)
    return minutes * sum(VI_USD_PER_MIN[f] for f in usage["features"])
