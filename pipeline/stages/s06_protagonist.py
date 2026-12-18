"""Stage 6 - decide who the protagonist(s) of each scene are.

Baseline rule: prominence = average over the scene of (box height x centrality),
only counting tracks present in enough of the scene. Flags scenes that are
ambiguous (two similar candidates), crowded, or have nobody.

In:  frames.json, scenes.json, detections.json, tracks.json
Out: protagonists.json  {scenes: [{scene, status, protagonists:[...], candidates:[...]}]}
"""
from collections import Counter

from ..common import clamp, frames_by_scene

NAME = "protagonist"
REQUIRES = ["frames.json", "scenes.json", "detections.json", "tracks.json"]
PRODUCES = ["protagonists.json"]


def _prominence(box):
    h = box[3] - box[1]
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    centrality = 1.0 - clamp(((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 / 0.7071)
    return h * (0.5 + 0.5 * centrality)


def run(run, cfg):
    c = cfg["protagonist"]
    frames = run.read("frames.json")["frames"]
    scenes = run.read("scenes.json")["scenes"]
    dets = run.read("detections.json")["frames"]
    tr = run.read("tracks.json")
    tracks = tr["tracks"]

    out = []
    for sid, sframes in frames_by_scene(frames, scenes).items():
        analysed = [fr for fr in sframes if dets.get(str(fr["i"])) is not None]
        n = max(1, len(analysed))
        crowd = max([len(dets[str(fr["i"])]) for fr in analysed] or [0])
        cands = []
        for tid, t in tracks.items():
            if t["scene"] != sid:
                continue
            prom = sum(_prominence(dets[str(i)][j]["box"]) for i, j in t["frames"]) / n
            presence = len(t["frames"]) / n
            cands.append({"track": int(tid), "score": round(prom, 4),
                          "presence": round(presence, 3), "n_frames": len(t["frames"])})
        cands.sort(key=lambda x: -x["score"])
        eligible = [x for x in cands if x["presence"] >= c["min_presence"]]

        if not eligible:
            status, prot = ("no_person" if not cands else "no_stable_person"), []
        else:
            top = eligible[0]["score"]
            prot = [x for x in eligible if x["score"] >= c["relative_score"] * top][:c["max_protagonists"]]
            status = "ok"
            if len(eligible) > 1 and eligible[1]["score"] >= c["ambiguous_ratio"] * top:
                status = "ambiguous"
            if crowd >= c["crowd_size"]:
                status = "crowd"
        out.append({"scene": sid, "status": status, "max_people": crowd,
                    "protagonists": prot, "candidates": cands[:6]})
    run.write("protagonists.json", {"scenes": out})
    return dict(Counter(s["status"] for s in out))
