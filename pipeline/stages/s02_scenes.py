"""Stage 2 - split the video into shots (scenes).

Runs on the original video, independently of stage 1, so you can swap the detector
(e.g. TransNetV2) without touching anything else.

In:  run.json
Out: scenes.json  [{id, start_t, end_t, start_frame, end_frame}]
If 'scenes' is removed from the config steps, `default` writes the whole video as one scene.
"""
from scenedetect import AdaptiveDetector, ContentDetector, detect, open_video

NAME = "scenes"
REQUIRES = ["run.json"]
PRODUCES = ["scenes.json"]


def run(run, cfg):
    c = cfg["scenes"]
    video = run.meta["video"]
    v = open_video(video)
    fps = v.frame_rate
    min_len = max(1, int(round(c["min_scene_len_s"] * fps)))
    if c["detector"] == "content":
        det = ContentDetector(threshold=c["threshold"], min_scene_len=min_len)
    else:
        det = AdaptiveDetector(adaptive_threshold=c["threshold"], min_scene_len=min_len)

    cuts = detect(video, det)
    if not cuts:  # no cut found -> the whole video is one scene
        scenes = [_whole_video(v)]
    else:
        scenes = [{"id": k,
                   "start_t": round(a.get_seconds(), 3), "end_t": round(b.get_seconds(), 3),
                   "start_frame": a.get_frames(), "end_frame": b.get_frames()}
                  for k, (a, b) in enumerate(cuts)]
    run.write("scenes.json", {"detector": c["detector"], "scenes": scenes})
    return {"scenes": len(scenes)}


def _whole_video(v):
    return {"id": 0, "start_t": 0.0, "end_t": round(v.duration.get_seconds(), 3),
            "start_frame": 0, "end_frame": v.duration.get_frames()}


def default(run, cfg):
    """Stage removed from steps: no shot detection, the whole video is one scene."""
    run.write("scenes.json", {"detector": "none", "scenes": [_whole_video(open_video(run.meta["video"]))]})
