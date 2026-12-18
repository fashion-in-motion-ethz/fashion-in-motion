"""Ground truth, the frozen clip sample, and the one-time upload of the clips to GCS."""
import csv
import json
import os
import random
import subprocess
from dataclasses import asdict
from pathlib import Path

from bench import SECRETS
from bench.result import Clip
from bench.taxonomy import POSITIVE

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SPLIT = SECRETS / "splits_v3_full.csv"              # rebuilt by labelling/make_split_v3.py
LABELS = REPO / "labelling" / "labels_v2"               # only for the clip durations (frames seen)
SPLITS = ("test", "dev")


def manifest(split="test"):
    """The frozen sample of a split: ids, Inditex URLs, local paths, gs:// URIs."""
    return SECRETS / f"clips_v3_{split}.json"       # v2 split: clips.json (10 test clips), clips_dev.json
CACHE = SECRETS / "clips"                          # trimmed local copies of Inditex videos
CLIP_SECONDS = 20                                  # the labellers saw only the first 20 s
DURATION_BINS = [(0, 8), (8, 15), (15, 1e9)]       # short / mid / long, for a mix of durations


def load_split():
    """All labelled clips with ground truth: {clip_id: row}. Duration from the 2-fps label frames."""
    frames = {}
    for p in LABELS.glob("*/*.json"):
        lab = json.loads(p.read_text())
        frames[lab["clip_id"]] = lab["n_frames_available"] / lab["sampling_fps"]
    rows = {}
    for r in csv.DictReader(SPLIT.open()):
        r["positive"] = r["category"] in POSITIVE
        r["duration_s"] = frames.get(r["clip_id"], float(CLIP_SECONDS))
        rows[r["clip_id"]] = r
    return rows


def sample(rows, n=10, seed=42, min_negatives=3, split="test"):
    """Stratified draw from the frozen test split: every video type at least once,
    at least `min_negatives` negatives, the rest chosen to mix short / mid / long clips."""
    pool = sorted((r for r in rows.values() if r["split"] == split), key=lambda r: r["clip_id"])
    n = min(n, len(pool))   # n >= split size -> the whole split (order stays stratified-first)
    types = sorted({r["category"] for r in pool if r["positive"]})
    assert n >= len(types) + min_negatives, f"n must be >= {len(types) + min_negatives}"
    rng = random.Random(seed)
    chosen = [rng.choice([r for r in pool if r["category"] == t]) for t in types]
    chosen += rng.sample([r for r in pool if not r["positive"]], min_negatives)

    def dbin(r):
        return next(k for k, (lo, hi) in enumerate(DURATION_BINS) if lo <= r["duration_s"] < hi)

    while len(chosen) < n:
        left = [r for r in pool if r not in chosen]
        counts = [sum(dbin(r) == k for r in chosen) for k in range(len(DURATION_BINS))]
        for k in sorted(range(len(DURATION_BINS)), key=lambda k: counts[k]):
            if any(dbin(r) == k for r in left):
                chosen.append(rng.choice([r for r in left if dbin(r) == k]))
                break
    return [Clip(r["clip_id"], r["category"], r["positive"], r["duration_s"], r["url"]) for r in chosen]


def prepare(clips, split="test"):
    """Trim each clip to its first 20 s (as labelled) into secrets/clips/, write the manifest.
    With BENCH_BUCKET set, also upload each clip once (requests then send gs:// URIs);
    without it, requests send the clip bytes inline. Needs ffmpeg/ffprobe on PATH."""
    path = manifest(split)
    if path.exists():
        old = [c["clip_id"] for c in json.loads(path.read_text())]
        if old != [c.clip_id for c in clips]:
            raise SystemExit(f"{path.name} holds a different sample: delete it on purpose to change it")
    bucket = None
    if os.environ.get("BENCH_BUCKET"):
        from google.cloud import storage
        bucket = storage.Client(project=os.environ.get("GOOGLE_CLOUD_PROJECT")).bucket(os.environ["BENCH_BUCKET"])
    prefix = os.environ.get("BENCH_PREFIX", "fashion_bench/clips/")
    CACHE.mkdir(parents=True, exist_ok=True)
    for c in clips:
        local = CACHE / f"{c.clip_id}.mp4"
        if not local.exists():  # same cut as the labelling notebook: first 20 s, stream copy
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-user_agent", "Mozilla/5.0", "-i", c.url,
                            "-t", str(CLIP_SECONDS), "-c", "copy", "-movflags", "+faststart", str(local)],
                           check=True)
        c.duration_s = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(local)],
            check=True, capture_output=True, text=True).stdout)
        c.path = str(local.relative_to(REPO))
        c.gs_uri = ""
        if bucket:
            blob = bucket.blob(f"{prefix}{c.clip_id}.mp4")
            if not blob.exists():
                blob.upload_from_filename(str(local), content_type="video/mp4")
            c.gs_uri = f"gs://{bucket.name}/{blob.name}"
        print(f"{c.clip_id} {c.duration_s:5.1f}s {local.stat().st_size / 1e6:5.1f} MB -> {c.gs_uri or 'inline'}")
    path.write_text(json.dumps([asdict(c) for c in clips], indent=1))
    return clips


def load_clips(split="test"):
    path = manifest(split)
    if not path.exists():
        raise SystemExit(f"no {path.name} yet: run `python -m bench.run prepare --split {split}` first")
    return [Clip(**d) for d in json.loads(path.read_text())]
