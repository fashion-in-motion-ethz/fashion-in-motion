"""Stage 1 - decode the video and keep a few frames per second.

In:  run.json (video path)
Out: frames.json + frames/*.jpg (analysis resolution)
"""
import cv2

NAME = "sample"
REQUIRES = ["run.json"]
PRODUCES = ["frames.json"]


def run(run, cfg):
    c = cfg["sample"]
    video = run.meta["video"]
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / c["fps"]))
    scale = min(1.0, c["max_side"] / max(w, h))

    out_dir = run.path("frames")
    out_dir.mkdir(exist_ok=True)
    frames, idx = [], 0
    while True:
        if not cap.grab():          # grab() skips colour conversion for frames we drop
            break
        if idx % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            if scale < 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            i = len(frames)
            p = out_dir / f"{i:06d}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frames.append({"i": i, "frame_idx": idx, "t": round(idx / fps, 3),
                           "path": f"frames/{p.name}"})
        idx += 1
    cap.release()

    run.write("frames.json", {
        "video": {"path": video, "fps": fps, "n_frames": n or idx, "width": w, "height": h,
                  "duration": round((n or idx) / fps, 3)},
        "step": step, "effective_fps": round(fps / step, 3),
        "analysis_size": [round(w * scale), round(h * scale)],
        "frames": frames,
    })
    return {"decoded": idx, "kept": len(frames)}
