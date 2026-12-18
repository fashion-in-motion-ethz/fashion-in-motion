"""Shared helpers: the run directory (how stages talk to each other), config, small utilities.

Stages never import each other. They only read and write JSON files in the run directory,
so any stage can be rerun, replaced or debugged on its own.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml


class Run:
    """A run directory: one folder per video, one JSON file per stage output."""

    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / name

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def read(self, name: str):
        with open(self.path(name)) as f:
            return json.load(f)

    def write(self, name: str, obj) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(obj, f, indent=1, default=_json_default)
        return p

    @property
    def meta(self) -> dict:
        return self.read("run.json")


def _json_default(o):
    # numpy scalars / arrays
    if hasattr(o, "item") and getattr(o, "ndim", 1) == 0:
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


# ---------------------------------------------------------------- config

def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    default = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(path or default) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return copy.deepcopy(cfg)


# ---------------------------------------------------------------- scenes

def scene_of(t: float, scenes: list[dict]) -> int:
    """Scene id that contains timestamp t (seconds)."""
    for s in scenes:
        if s["start_t"] <= t < s["end_t"]:
            return s["id"]
    return scenes[-1]["id"] if t >= scenes[-1]["start_t"] else scenes[0]["id"]


def frames_by_scene(frames: list[dict], scenes: list[dict]) -> dict[int, list[dict]]:
    out = {s["id"]: [] for s in scenes}
    for fr in frames:
        out[scene_of(fr["t"], scenes)].append(fr)
    return out


# ---------------------------------------------------------------- geometry
# All boxes / keypoints are stored NORMALISED to [0, 1] (x by width, y by height),
# so analysis resolution and export resolution can differ.

def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_intersection(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# COCO-17 keypoint indices (YOLO-pose order)
KP = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_shoulder=5, r_shoulder=6,
          l_elbow=7, r_elbow=8, l_wrist=9, r_wrist=10, l_hip=11, r_hip=12,
          l_knee=13, r_knee=14, l_ankle=15, r_ankle=16)

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
