import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time

import cv2

from common import CONFIG, HERE, p

MAX_FRAMES = 4
MAX_EDGE = CONFIG["image_max_edge_px"]


def spread(items, n):
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    modular = p(CONFIG["modular_dir"])
    with (HERE / "inputs" / f"{args.split}_clips.csv").open() as f:
        clips = list(csv.DictReader(f))[: args.limit]
    log = []
    for r in clips:
        cid = r["clip_id"]
        run_dir = HERE / "runs" / cid
        folder = HERE / "inputs" / "P4" / cid
        if (folder / "manifest.json").exists():
            print(cid[:8], "kept")
            continue
        shutil.rmtree(run_dir, ignore_errors=True)
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, "-W", "ignore", str(modular / "run.py"), str(HERE.parent / r["path"]),
                              "--out", str(run_dir), "--to", "export"], cwd=modular, capture_output=True, text=True)
        secs = round(time.perf_counter() - t0, 2)
        if res.returncode:
            print(cid[:8], "FAILED:", res.stderr[-600:])
            log.append({"clip_id": cid, "status": "failed", "local_s": secs, "frames": 0})
            continue
        items = json.loads((run_dir / "manifest.json").read_text())["items"]
        by_idx = {}
        for it in items:
            if "frame" in it["images"]:
                by_idx[it["frame_idx"]] = (it["t"], it["images"]["frame"])
        chosen = spread([by_idx[i] for i in sorted(by_idx)], MAX_FRAMES)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for k, (t, rel) in enumerate(chosen, 1):
            img = cv2.imread(str(run_dir / rel))
            h, w = img.shape[:2]
            if max(h, w) > MAX_EDGE:
                s = MAX_EDGE / max(h, w)
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder / f"frame_{k:02d}_t{t:06.3f}s.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, CONFIG["jpeg_quality"]])
        imgs = sorted(folder.glob("frame_*.jpg"))
        folder.joinpath("manifest.json").write_text(json.dumps({
            "clip_id": cid, "source": "modular pipeline (chris-modular-bench 3fbdc8f), run.py --to export, "
                                      "frames spread to 4 as in _modular_common.py",
            "local_seconds": secs, "protagonist_frames_found": len(by_idx),
            "images": [{"filename": q.name, "sha256": hashlib.sha256(q.read_bytes()).hexdigest()} for q in imgs]},
            indent=1))
        log.append({"clip_id": cid, "status": "ok", "local_s": secs, "frames": len(imgs)})
        print(cid[:8], f"{secs:5.1f}s local, {len(by_idx)} protagonist frames -> {len(imgs)} kept")
    if log:
        out = HERE / "inputs" / f"P4_{args.split}_log.csv"
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log[0]))
            if new:
                w.writeheader()
            w.writerows(log)
    done = sum(1 for r in clips if (HERE / "inputs" / "P4" / r["clip_id"] / "manifest.json").exists())
    print(f"\nP4 ready for {done}/{len(clips)} clips. (0 frames = no protagonist found: no model call for P4/VP4"
          f" on that clip, as in MD)")


if __name__ == "__main__":
    main()
