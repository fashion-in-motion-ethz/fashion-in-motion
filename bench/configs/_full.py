"""Full-length input (step 6): the same clips as the dev sample, but the original video instead of its first 20 s.
The full videos live in secrets/clips_full/<id>.mp4 (downloaded from the Inditex links, gitignored); their
lengths in secrets/clips_full_durations.json."""
import dataclasses
import json

from bench import SECRETS

_DURATIONS = None


def full_clip(clip):
    """The same clip, pointing at the full-length file."""
    global _DURATIONS
    if _DURATIONS is None:
        _DURATIONS = json.loads((SECRETS / "clips_full_durations.json").read_text())
    return dataclasses.replace(clip, path=f"secrets/clips_full/{clip.clip_id}.mp4", gs_uri="",
                               duration_s=_DURATIONS[clip.clip_id]["full"])


INPUT_NOTE = "full-length original video (not cut to the first 20 s)"
