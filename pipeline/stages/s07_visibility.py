"""Stage 7 - for each protagonist in each frame: which body regions are visible, from which view,
and how good the view is (size, truncation, occlusion, sharpness of the person crop).

This is the evidence frame selection works on. It says nothing about which frames to pick.

In:  frames.json, detections.json, tracks.json, protagonists.json  (+ quality.json, optional)
Out: visibility.json  {records: [{scene, track, i, det, regions:{...}, view, size, ...}]}
"""
import cv2

from ..common import KP, box_area, box_intersection, clamp

NAME = "visibility"
REQUIRES = ["frames.json", "detections.json", "tracks.json", "protagonists.json"]
OPTIONAL = ["quality.json"]
PRODUCES = ["visibility.json"]

# Body regions that tell you about a garment. Each = keypoints that must be visible.
REGIONS = {
    "upper": ["l_shoulder", "r_shoulder"],                         # top: shoulders alone, so close-ups count (hips often out of frame)
    "arms":  ["l_elbow", "r_elbow", "l_wrist", "r_wrist"],         # sleeves
    "lower": ["l_hip", "r_hip", "l_knee", "r_knee"],               # bottom: hips to knees
    "legs":  ["l_knee", "r_knee", "l_ankle", "r_ankle"],           # bottom length
    "feet":  ["l_ankle", "r_ankle"],                               # shoes
}


def region_score(kps, names, kc):
    confs = [kps[KP[n]][2] for n in names]
    vis = [x for x in confs if x >= kc] #visibility
    if not vis:
        return 0.0
    return round( (sum(vis) / len(confs)), 3)


def view_of(kps, box, kc, margin):
    """front / back / side / unknown from shoulder order + face visibility."""
    ls, rs = kps[KP["l_shoulder"]], kps[KP["r_shoulder"]]
    face = max(kps[KP["nose"]][2], kps[KP["l_eye"]][2], kps[KP["r_eye"]][2])
    if ls[2] < kc or rs[2] < kc:
        return ("front" if face >= kc else "unknown"), round(face, 2)
    w = max(1e-6, box[2] - box[0])
    dx = (ls[0] - rs[0]) / w    # facing the camera: person's left shoulder is on image right
    if abs(dx) < margin:
        return "side", round(abs(dx), 2)
    if face >= kc:
        return "front", round(face, 2)
    if face < 0.2:              # shoulders visible, no face -> seen from behind
        return "back", round(1 - face, 2)
    return ("front" if dx > 0 else "back"), round(abs(dx), 2)


def crop_sharpness(img, box):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    crop = img[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0 or crop.shape[0] < 8:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (max(8, int(g.shape[1] * 256 / g.shape[0])), 256))  # same scale for all sizes
    return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)


def run(run, cfg):
    c = cfg["visibility"]
    kc, em = c["kp_conf"], c["edge_margin"]
    frames = {fr["i"]: fr for fr in run.read("frames.json")["frames"]}
    dets = run.read("detections.json")["frames"]
    tracks = run.read("tracks.json")["tracks"]
    prot = run.read("protagonists.json")["scenes"]
    quality = run.read("quality.json")["frames"] if run.exists("quality.json") else {}

    records = []
    img_cache = {}
    for sc in prot:
        for p in sc["protagonists"]:
            for i, j in tracks[str(p["track"])]["frames"]:
                people = dets[str(i)]
                d = people[j]
                box, kps = d["box"], d["kps"]
                regions = {r: region_score(kps, names, kc) for r, names in REGIONS.items()}
                trunc = {"top": box[1] <= em, "bottom": box[3] >= 1 - em,
                         "left": box[0] <= em, "right": box[2] >= 1 - em}
                if trunc["bottom"]:
                    regions["feet"] = 0.0
                    regions["legs"] = round(regions["legs"] * 0.5, 3)
                if trunc["top"]:
                    regions["upper"] = round(regions["upper"] * 0.5, 3)
                # occlusion: share of our box covered by people standing closer (lower feet line)
                occ = 0.0
                a = box_area(box)
                for k, o in enumerate(people):
                    if k != j and o["box"][3] > box[3]:
                        occ += box_intersection(box, o["box"]) / max(a, 1e-9)
                view, view_conf = view_of(kps, box, kc, c["view_margin"])
                if i not in img_cache:
                    img_cache.clear()
                    img_cache[i] = cv2.imread(str(run.path(frames[i]["path"])))
                q = quality.get(str(i), {})
                records.append({
                    "scene": sc["scene"], "track": p["track"], "i": i, "det": j,
                    "t": frames[i]["t"],
                    "size": round(box[3] - box[1], 3),
                    "truncated": [k for k, v in trunc.items() if v],
                    "occlusion": round(min(1.0, occ), 3),
                    "crop_sharpness": crop_sharpness(img_cache[i], box),
                    "frame_usable": q.get("usable", True),
                    "view": view, "view_conf": view_conf,
                    "regions": regions,
                    "full_body": round(min(regions["upper"], regions["lower"], regions["legs"]), 3),
                })
    run.write("visibility.json", {"regions": list(REGIONS), "records": records})
    return {"records": len(records)}
