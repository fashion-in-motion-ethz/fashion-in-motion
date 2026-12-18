"""Stage 5 - link detections of the same person across frames, within each scene.

Simple greedy tracker: match by box IoU, fall back to centre distance (people move a lot
between frames sampled at 1-2 fps). Tracks never cross scene cuts.
Replace with ByteTrack / BoT-SORT / re-ID here without touching other stages.

In:  frames.json, scenes.json, detections.json
Out: tracks.json  {assign: {i: [track_id per detection]}, tracks: {id: {scene, frames:[[i, det_idx]]}}}
"""
import math

from ..common import box_iou, frames_by_scene

NAME = "track"
REQUIRES = ["frames.json", "scenes.json", "detections.json"]
PRODUCES = ["tracks.json"]


def _center_dist(a, b):
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    h = max(1e-6, (a[3] - a[1] + b[3] - b[1]) / 2)
    return math.dist(ca, cb) / h


def run(run, cfg):
    c = cfg["track"]
    frames = run.read("frames.json")["frames"]
    scenes = run.read("scenes.json")["scenes"]
    dets = run.read("detections.json")["frames"]

    assign, tracks, next_id = {}, {}, 0
    for sid, sframes in frames_by_scene(frames, scenes).items():
        active = {}  # track_id -> (last box, last seen position in scene)
        for pos, fr in enumerate(sframes):
            people = dets.get(str(fr["i"]))
            if people is None:          # frame was skipped upstream
                continue
            # candidate pairs, best first
            pairs = []
            for tid, (tbox, last) in active.items():
                if pos - last > c["max_gap_frames"] + 1:
                    continue
                for j, p in enumerate(people):
                    iou = box_iou(tbox, p["box"])
                    if iou >= c["iou_match"]:
                        pairs.append((1.0 + iou, tid, j))
                    else:
                        d = _center_dist(tbox, p["box"])
                        if d <= c["max_center_dist"]:
                            pairs.append((1.0 - d / c["max_center_dist"], tid, j))
            pairs.sort(reverse=True)
            used_t, ids = set(), [None] * len(people)
            for _, tid, j in pairs:
                if tid in used_t or ids[j] is not None:
                    continue
                used_t.add(tid)
                ids[j] = tid
            for j, p in enumerate(people):
                if ids[j] is None:
                    ids[j] = next_id
                    tracks[next_id] = {"scene": sid, "frames": []}
                    next_id += 1
                active[ids[j]] = (p["box"], pos)
                tracks[ids[j]]["frames"].append([fr["i"], j])
            assign[str(fr["i"])] = ids
    run.write("tracks.json", {"assign": assign, "tracks": {str(k): v for k, v in tracks.items()}})
    return {"tracks": len(tracks)}
