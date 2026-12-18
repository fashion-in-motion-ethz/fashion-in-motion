import argparse
import ast
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2

from common import CONFIG, HERE, clip_path, duration, eval_clips, gt_labels, p

MAX_EDGE = CONFIG["image_max_edge_px"]
QUALITY = CONFIG["jpeg_quality"]


def save_jpeg(img, out):
    h, w = img.shape[:2]
    if max(h, w) > MAX_EDGE:
        s = MAX_EDGE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])


def grab(video, t, out):
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", str(png)],
                       check=True)
        save_jpeg(cv2.imread(str(png)), out)


def write_manifest(folder, cid, source, images):
    folder.joinpath("manifest.json").write_text(json.dumps({
        "clip_id": cid, "source": source,
        "images": [{"filename": q.name, "sha256": hashlib.sha256(q.read_bytes()).hexdigest()} for q in images]},
        indent=1))


def uniform(cid, video, secs, n):
    folder = HERE / "inputs" / f"U{n}" / cid
    if (folder / "manifest.json").exists() and len(list(folder.glob("frame_*.jpg"))) == n:
        return "kept"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        t = (i + 0.5) * secs / n
        grab(video, t, folder / f"frame_{i + 1:02d}_t{t:06.3f}s.jpg")
    write_manifest(folder, cid, f"uniform n={n}", sorted(folder.glob("frame_*.jpg")))
    return "made"


def human_keyframes():
    by = {}
    for f in p(CONFIG["labels_v2_dir"]).glob("*/*.json"):
        d = json.loads(f.read_text())
        k = d.get("keyframes") or []
        k = ast.literal_eval(k) if isinstance(k, str) else k
        for x in k or []:
            by.setdefault(d["clip_id"], {})[float(x["timestamp_s"])] = int(x["source_frame_index"])
    return {c: sorted(v.items()) for c, v in by.items()}


def human(cid, video, keys):
    folder = HERE / "inputs" / "H_all" / cid
    if not keys:
        return "missing"
    if (folder / "manifest.json").exists() and len(list(folder.glob("frame_*.jpg"))) == len(keys):
        return "kept"
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    for i, (t, idx) in enumerate(keys, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            cap.release()
            return f"failed at frame {idx}"
        save_jpeg(img, folder / f"frame_{i:02d}_t{t:06.3f}s.jpg")
    cap.release()
    write_manifest(folder, cid, "union of every labeller's keyframes (labels_v2), exact source frames",
                   sorted(folder.glob("frame_*.jpg")))
    return "made"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    labels = gt_labels()
    keys = human_keyframes()
    rows, missing = [], []
    for cid in eval_clips(args.split):
        video = clip_path(cid)
        if video is None:
            missing.append(cid)
            continue
        secs = duration(video)
        status = {f"U{n}": uniform(cid, video, secs, n) for n in (4, 8)}
        status["H"] = human(cid, video, keys.get(cid))
        rows.append({"clip_id": cid, "seconds": round(secs, 3), "path": str(video.relative_to(HERE.parent)),
                     "video_type": labels[cid]["video_type"], **status})
        print(cid[:8], f"{secs:5.1f}s", status)
    out = HERE / "inputs" / f"{args.split}_clips.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} clips ready -> {out.name}; missing video file: {len(missing)}")
    if missing:
        (HERE / "inputs" / f"{args.split}_missing.txt").write_text("\n".join(missing) + "\n")
        print("missing ids written to", f"inputs/{args.split}_missing.txt")


if __name__ == "__main__":
    main()
