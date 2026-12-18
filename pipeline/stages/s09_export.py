"""Stage 9 - cut full-resolution crops of the selected keyframes: the tagger's input.

Frames are re-read from the ORIGINAL video at full resolution (analysis frames are downscaled).
For each pick: the full frame, the protagonist crop, and region crops (top / bottom) from keypoints.

In:  run.json, frames.json, detections.json, keyframes.json
Out: crops/*.jpg + manifest.json  (one item per image the tagger should see)
"""
import cv2

from ..common import KP

NAME = "export"
REQUIRES = ["run.json", "frames.json", "detections.json", "keyframes.json"]
PRODUCES = ["manifest.json"]


def _crop(img, box, pad):
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1 = int(max(0, (box[0] - pad * bw)) * w)
    y1 = int(max(0, (box[1] - pad * bh)) * h)
    x2 = int(min(1, (box[2] + pad * bw)) * w)
    y2 = int(min(1, (box[3] + pad * bh)) * h)
    return img[y1:y2, x1:x2]


def _region_box(kps, box, top_names, bottom_names, kc=0.5):
    """Box spanning the person's width, from the highest top keypoint to the lowest bottom one."""
    ys_top = [kps[KP[n]][1] for n in top_names if kps[KP[n]][2] >= kc]
    ys_bot = [kps[KP[n]][1] for n in bottom_names if kps[KP[n]][2] >= kc]
    if not ys_top or not ys_bot:
        return None
    y1, y2 = min(ys_top), max(ys_bot)
    if y2 - y1 < 0.02:
        return None
    m = 0.08 * (y2 - y1)
    return [box[0], max(box[1], y1 - m), box[2], min(box[3], y2 + m)]


def _read_frame(cap, frame_idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, img = cap.read()
    return img if ok else None


def run(run, cfg):
    c = cfg["export"]
    video = run.meta["video"]
    frames = {fr["i"]: fr for fr in run.read("frames.json")["frames"]}
    dets = run.read("detections.json")["frames"]
    kf = run.read("keyframes.json")
    out_dir = run.path("crops")
    out_dir.mkdir(exist_ok=True)
    q = [cv2.IMWRITE_JPEG_QUALITY, c["jpeg_quality"]]

    cap = cv2.VideoCapture(video)
    manifest, written = [], 0
    for it in kf["items"]:
        for pk in it["picks"]:
            fr = frames[pk["i"]]
            img = _read_frame(cap, fr["frame_idx"])
            if img is None:
                continue
            stem = f"s{it['scene']:03d}_p{it['track']}_f{fr['frame_idx']:06d}"
            entry = {"scene": it["scene"], "track": it["track"], "frame_idx": fr["frame_idx"],
                     "t": fr["t"], "why": pk["why"], "images": {}}
            cv2.imwrite(str(out_dir / f"{stem}_frame.jpg"), img, q)
            entry["images"]["frame"] = f"crops/{stem}_frame.jpg"
            if pk.get("det") is not None:
                d = dets[str(pk["i"])][pk["det"]]
                entry["box"] = d["box"]
                cv2.imwrite(str(out_dir / f"{stem}_person.jpg"), _crop(img, d["box"], c["person_pad"]), q)
                entry["images"]["person"] = f"crops/{stem}_person.jpg"
                if c["region_crops"] and d["kps"]:
                    regions = {
                        "top": _region_box(d["kps"], d["box"], ["l_shoulder", "r_shoulder"], ["l_hip", "r_hip"]),
                        "bottom": _region_box(d["kps"], d["box"], ["l_hip", "r_hip"],
                                              ["l_ankle", "r_ankle", "l_knee", "r_knee"]),
                    }
                    for name, rb in regions.items():
                        if rb:
                            cv2.imwrite(str(out_dir / f"{stem}_{name}.jpg"), _crop(img, rb, 0.05), q)
                            entry["images"][name] = f"crops/{stem}_{name}.jpg"
            written += len(entry["images"])
            manifest.append(entry)
    cap.release()
    run.write("manifest.json", {"video": video, "strategy": kf["strategy"], "items": manifest})
    return {"items": len(manifest), "images": written}
