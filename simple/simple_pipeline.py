"""Simple version: video -> a few crops of the main person for the tagger.

  python simple/simple_pipeline.py examples/edited_test.mp4   # -> runs/edited_test_simple/

Steps (remove one from STEPS to switch it off):
  sample       take 2 frames per second
  detect       find the biggest person in each frame (YOLO) = the main person
  blur_filter  drop frames where that person is blurry               (optional: without it, all frames pass)
  select       pick the frames where the person is biggest, at least 2 s apart
  save         save the crops + one overview image                   (optional)
  report       report.html: every frame and what happened to it      (optional)

Each step is a function that reads and updates one shared dict `s`. If a step needs a
step that was removed, the run stops with a clear message. run_log.json records every
step: ran / removed / stopped, how long it took, and what it produced.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

FPS = 2.0            # frames per second to analyse
N_PICKS = 5          # how many crops to send to the tagger
MIN_GAP_S = 2.0      # picked frames must be at least this far apart (avoid near-duplicates)
MIN_CONF = 0.35      # YOLO confidence needed to count as a person
BLUR_RATIO = 0.5     # drop crops less sharp than this x the median sharpness

STEPS = ["sample", "detect", "blur_filter", "select", "save", "report"]

MODEL = Path(__file__).resolve().parent.parent / "models" / "yolo11n-pose.pt"

# report colours: what happened to each frame
COLORS = {"picked": "#2f9e62", "not picked": "#999999", "blurry": "#d08a1c", "no person": "#c2552f"}


# ---------------------------------------------------------------- helpers

def biggest_person(model, img):
    """Box (x1, y1, x2, y2) of the tallest person in the image, or None."""
    boxes = model.predict(img, conf=MIN_CONF, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
    if not boxes:
        return None
    return max(boxes, key=lambda b: b[3] - b[1])


def sharpness(crop):
    """Laplacian variance (higher = sharper), on a fixed crop height so sizes are comparable."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (max(8, int(gray.shape[1] * 256 / gray.shape[0])), 256))
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def thumbnail(img, box, width=240):
    """Small copy of the frame with the main person's box drawn on it (for the report)."""
    img = img.copy()
    if box:
        cv2.rectangle(img, box[:2], box[2:], (90, 200, 60), max(2, img.shape[1] // 200))
    return cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)


def candidates(s):
    """Frames still in the running: a person was found and no filter has dropped them."""
    return [f for f in s["frames"] if f["status"] == "not picked"]


# ---------------------------------------------------------------- steps

def step_sample(s):
    """Take about FPS frames per second."""
    cap = cv2.VideoCapture(str(s["video"]))
    s["fps"] = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(s["fps"] / FPS))
    s["frames"], idx = [], 0
    while cap.grab():
        if idx % step == 0:
            ok, img = cap.retrieve()
            if ok:
                s["frames"].append({"t": idx / s["fps"], "img": img, "status": "sampled"})
        idx += 1
    cap.release()
    s["n_total"] = idx
    s["frame_px"] = s["frames"][0]["img"].shape[0] * s["frames"][0]["img"].shape[1] if s["frames"] else 0
    return {"video_frames": idx, "sampled": len(s["frames"])}


def step_detect(s):
    """Find the biggest person in each frame and cut out their crop."""
    model = YOLO(str(MODEL))
    for f in s["frames"]:
        img = f.pop("img")           # the full frame is not needed after this step
        f["status"] = "no person"
        box = biggest_person(model, img)
        if box is not None:
            x1, y1, x2, y2 = map(int, box)
            crop = img[y1:y2, x1:x2]
            f.update(box=(x1, y1, x2, y2), crop=crop, height=(y2 - y1) / img.shape[0],
                     crop_share=crop.shape[0] * crop.shape[1] / s["frame_px"], status="not picked")
        f["thumb"] = thumbnail(img, f.get("box"))
    return {"with_person": len(candidates(s))}


def step_blur_filter(s):
    """Drop crops less sharp than BLUR_RATIO x this video's median sharpness (no fixed threshold)."""
    cands = candidates(s)
    for c in cands:
        c["sharp"] = sharpness(c["crop"])
    if cands:
        median = sorted(c["sharp"] for c in cands)[len(cands) // 2]
        for c in cands:
            if c["sharp"] < BLUR_RATIO * median:
                c["status"] = "blurry"
    kept = len(candidates(s))
    return {"kept": kept, "blurry": len(cands) - kept}


def step_select(s):
    """Biggest person first; skip frames too close in time to one already picked."""
    picks = []
    for c in sorted(candidates(s), key=lambda c: -c["height"]):
        if all(abs(c["t"] - p["t"]) >= MIN_GAP_S for p in picks):
            picks.append(c)
            c["status"] = "picked"
        if len(picks) == N_PICKS:
            break
    s["picks"] = sorted(picks, key=lambda c: c["t"])
    return {"picked": len(picks)}


def step_save(s):
    """Save each crop, and one overview image with the crops side by side."""
    for c in s["picks"]:
        cv2.imwrite(str(s["out"] / f"crop_{c['t']:06.1f}s.jpg"), c["crop"])
        print(f"  {c['t']:5.1f}s  height {c['height']:.2f}  crop = {c['crop_share']:.0%} of the frame's pixels")
    if s["picks"]:
        row = [cv2.resize(c["crop"], (int(c["crop"].shape[1] * 400 / c["crop"].shape[0]), 400)) for c in s["picks"]]
        cv2.imwrite(str(s["out"] / "overview.jpg"), cv2.hconcat(row))
    return {"crops": len(s["picks"])}


def step_report(s):
    """report.html: run summary, the steps, the output, then every sampled frame and what happened to it."""
    out, frames, picks = s["out"], s["frames"], s.get("picks", [])
    (out / "frames").mkdir(exist_ok=True)

    # pixels: whole video -> the picked frames -> only the crops of the picked frames
    video_px = s["n_total"] * s["frame_px"]
    picked_px = len(picks) * s["frame_px"]
    crop_px = sum(c["crop"].shape[0] * c["crop"].shape[1] for c in picks)
    stats = {"Video length": f"{s['n_total'] / s['fps']:.1f} s",
             "Total frames": f"{s['n_total']} ({s['fps']:.1f} fps)",
             "Sampled frames": f"{len(frames)} ({FPS:g} per second)",
             "Pixels in the whole video": f"{video_px / 1e6:,.0f} M",
             "Pixels in the picked frames (uncropped)": f"{picked_px / 1e6:.1f} M ({picked_px / video_px:.2%} of the video)",
             "Pixels in the picked crops (sent to tagger)":
                 f"{crop_px / 1e6:.1f} M ({crop_px / max(1, picked_px):.0%} of the picked frames, "
                 f"{crop_px / video_px:.2%} of the video)",
             "Run time (steps before the report)": f"{sum(e.get('seconds', 0) for e in s['log']):.1f} s"}
    summary = "".join(f"<tr><td>{k}</td><td><b>{v}</b></td></tr>" for k, v in stats.items())
    steps = "".join(f"<tr><td>{e['step']}</td><td>{e['status']}</td><td>{e.get('seconds', '')}</td>"
                    f"<td>{json.dumps(e.get('summary', ''))}</td></tr>" for e in s["log"])

    counts = {st: sum(f["status"] == st for f in frames) for st in COLORS}
    legend = " · ".join(f"<b style='color:{c}'>{st}</b> {counts[st]}" for st, c in COLORS.items())
    cells = []
    for k, f in enumerate(frames):
        name = f"frames/{k:04d}.jpg"
        cv2.imwrite(str(out / name), f["thumb"])
        info = ""
        if "box" in f:
            info = f"height {f['height']:.2f} · crop {f['crop_share']:.0%} of pixels"
            if "sharp" in f:
                info += f" · sharp {f['sharp']:.0f}"
        cells.append(f"<figure style='border-color:{COLORS.get(f['status'], '#999')}'><img src='{name}'>"
                     f"<figcaption><b>{f['t']:.1f}s · {f['status']}</b><br>{info}</figcaption></figure>")
    overview = ("<img src='overview.jpg' style='max-width:100%;height:220px'>"
                if (out / "overview.jpg").exists() else "<p>(no overview: nothing picked or 'save' removed)</p>")
    page = f"""<!doctype html><meta charset=utf-8><title>Simple pipeline report</title>
<style>body{{font:14px system-ui;margin:20px;background:#fff;color:#222}}
.grid{{display:flex;flex-wrap:wrap;gap:10px}}figure{{margin:0;width:240px;border:4px solid;border-radius:4px}}
figure img{{width:100%;display:block}}figcaption{{padding:4px 6px;font-size:12px}}
td,th{{padding:2px 16px 2px 0;text-align:left}}</style>
<h2>Run summary</h2><table>{summary}</table>
<h2>Steps</h2><table><tr><th>step</th><th>status</th><th>seconds</th><th>result</th></tr>{steps}</table>
<h2>Output: {len(picks)} crops for the tagger</h2>{overview}
<h2>Every sampled frame ({len(frames)})</h2><p>{legend}</p><div class=grid>{''.join(cells)}</div>"""
    (out / "report.html").write_text(page)
    return {"report": "report.html"}


# name -> (function, steps it needs), in pipeline order
ALL_STEPS = {
    "sample": (step_sample, []),
    "detect": (step_detect, ["sample"]),
    "blur_filter": (step_blur_filter, ["detect"]),
    "select": (step_select, ["detect"]),
    "save": (step_save, ["select"]),
    "report": (step_report, ["detect"]),
}


# ---------------------------------------------------------------- run

def write_log(s):
    settings = {"FPS": FPS, "N_PICKS": N_PICKS, "MIN_GAP_S": MIN_GAP_S, "MIN_CONF": MIN_CONF, "BLUR_RATIO": BLUR_RATIO}
    log = {"video": str(s["video"]), "steps": STEPS, "settings": settings, "log": s["log"],
           "total_seconds": round(sum(e.get("seconds", 0) for e in s["log"]), 2)}
    (s["out"] / "run_log.json").write_text(json.dumps(log, indent=1))


def main(video):
    video = Path(video)
    out = Path("runs") / f"{video.stem}_simple"
    shutil.rmtree(out, ignore_errors=True)      # start clean: no file from an earlier run is mistaken for this one
    out.mkdir(parents=True)
    s = {"video": video, "out": out, "log": []}

    ran = set()
    for name, (func, needs) in ALL_STEPS.items():
        entry = {"step": name}
        missing = [n for n in needs if n not in ran]
        if name not in STEPS:
            entry["status"] = "removed"
        elif missing:
            entry.update(status="stopped", reason=f"needs {', '.join(missing)}")
            s["log"].append(entry)
            write_log(s)
            sys.exit(f"[{name}] stopped: needs {missing}, which did not run. Add it to STEPS.")
        else:
            t0 = time.time()
            entry["summary"] = func(s)
            entry.update(status="ran", seconds=round(time.time() - t0, 2))
            ran.add(name)
        s["log"].append(entry)
        write_log(s)
        print(f"[{name}] {entry['status']}" + (f" {entry['seconds']}s {entry['summary']}" if name in ran else ""))
    print(f"done -> {out}/")


if __name__ == "__main__":
    main(sys.argv[1])
