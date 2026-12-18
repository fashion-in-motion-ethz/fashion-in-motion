"""Stage 3 - cheap frame-level quality checks (blur, too dark/bright, flat).

Deliberately frame-level and cheap: it only throws away frames nobody could tag.
Person-level quality (is the protagonist sharp, big, visible) is stage 7.

In:  frames.json
Out: quality.json  {i: {sharpness, brightness, contrast, usable, reasons}}
"""
import cv2

NAME = "quality"
REQUIRES = ["frames.json"]
PRODUCES = ["quality.json"]


def run(run, cfg):
    c = cfg["quality"]
    frames = run.read("frames.json")["frames"]
    out = {}
    for fr in frames:
        img = cv2.imread(str(run.path(fr["path"])), cv2.IMREAD_GRAYSCALE)
        s = c["analysis_width"] / img.shape[1]
        g = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        bright = float(g.mean())
        contrast = float(g.std())
        reasons = []
        if sharp < c["min_sharpness"]:
            reasons.append("blurry")
        if bright < c["min_brightness"]:
            reasons.append("dark")
        if bright > c["max_brightness"]:
            reasons.append("bright")
        if contrast < c["min_contrast"]:
            reasons.append("flat")
        out[str(fr["i"])] = {"sharpness": round(sharp, 1), "brightness": round(bright, 1),
                             "contrast": round(contrast, 1), "usable": not reasons,
                             "reasons": reasons}
    run.write("quality.json", {"frames": out})
    n_ok = sum(v["usable"] for v in out.values())
    return {"usable": n_ok, "rejected": len(out) - n_ok}
