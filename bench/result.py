"""The shared contract: every configuration takes a Clip and returns a Result."""
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@dataclass
class Clip:
    clip_id: str
    category: str          # ground-truth video type
    positive: bool
    duration_s: float      # of the clip the API receives (first 20 s)
    url: str               # source video
    gs_uri: str = ""       # trimmed clip in GCS (if BENCH_BUCKET is set), else "" and the bytes go inline
    path: str = ""         # trimmed clip on disk, relative to the repo (secrets/clips/<id>.mp4)

    @property
    def input_mode(self):
        return "gcs" if self.gs_uri else "inline"

    def video_bytes(self):
        return (REPO / self.path).read_bytes()

    def video_ref(self):
        """How the video is identified in the request log (the bytes themselves are not logged)."""
        data = self.video_bytes() if self.path else b""
        return {"clip_id": self.clip_id, "sent_as": self.gs_uri or "inline", "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest() if data else None}


@dataclass
class Result:
    video_type: str | None
    garments: list[str]
    latency_s: float
    usage: dict            # A/B: input_tokens, output_tokens (+ raw counts); C: video_minutes, features
    raw: dict = field(repr=False, default_factory=dict)   # full API response
    invalid: str | None = None   # billed answer that cannot be used (unparsable, outside taxonomy): kept, not retried
    request: dict = field(repr=False, default_factory=dict)   # what was sent (video by size + sha256, not bytes)
