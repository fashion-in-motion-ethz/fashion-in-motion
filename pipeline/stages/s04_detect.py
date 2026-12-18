"""Stage 4 - detect people and their pose keypoints in every analysis frame.

One model (YOLO-pose) gives boxes + 17 COCO keypoints. Coordinates are normalised to [0,1].

In:  frames.json  (+ quality.json, optional: skip unusable frames)
Out: detections.json  {i: [{box, conf, kps:[[x,y,c]x17]}]}
"""
from pathlib import Path

NAME = "detect"
REQUIRES = ["frames.json"]
OPTIONAL = ["quality.json"]
PRODUCES = ["detections.json"]


def _load_model(name):
    from ultralytics import YOLO
    p = Path(name)
    if not p.exists():  # look next to the project too
        alt = Path(__file__).resolve().parents[2] / "models" / name
        p = alt if alt.exists() else p
    return YOLO(str(p))


def run(run, cfg):
    c = cfg["detect"]
    frames = run.read("frames.json")["frames"]
    skip = set()
    if c.get("skip_unusable_frames") and run.exists("quality.json"):
        q = run.read("quality.json")["frames"]
        skip = {int(k) for k, v in q.items() if not v["usable"]}
    todo = [fr for fr in frames if fr["i"] not in skip]

    model = _load_model(c["model"])
    out = {str(i): None for i in skip}  # None = not analysed (different from "no people")
    for b in range(0, len(todo), c["batch"]):
        chunk = todo[b:b + c["batch"]]
        results = model.predict([str(run.path(fr["path"])) for fr in chunk], imgsz=c["imgsz"],
                                conf=c["conf"], classes=[0], verbose=False)
        for fr, r in zip(chunk, results):
            people = []
            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxyn.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                kxy = r.keypoints.xyn.cpu().numpy() if r.keypoints is not None else None
                kc = r.keypoints.conf.cpu().numpy() if r.keypoints is not None and r.keypoints.conf is not None else None
                for j in range(len(boxes)):
                    kps = []
                    if kxy is not None:
                        for k in range(kxy.shape[1]):
                            kps.append([round(float(kxy[j, k, 0]), 4), round(float(kxy[j, k, 1]), 4),
                                        round(float(kc[j, k]) if kc is not None else 1.0, 3)])
                    people.append({"box": [round(float(v), 4) for v in boxes[j]],
                                   "conf": round(float(confs[j]), 3), "kps": kps})
            out[str(fr["i"])] = people
    run.write("detections.json", {"model": c["model"], "frames": out})
    n_people = sum(len(v) for v in out.values() if v)
    return {"analysed": len(todo), "skipped": len(skip), "detections": n_people}
