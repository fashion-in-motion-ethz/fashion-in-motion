"""Test 3: does cropping to the person change image size and token cost?

  python simple/test_crop_tokens.py examples/video2_crop.mp4                      # offline: pixels + estimated tokens
  python simple/test_crop_tokens.py examples/video2_crop.mp4 --project MY_GCP_ID  # + real token counts (Gemini on Vertex AI)

Takes N_FRAMES frames spread over the video and saves two versions of each:
  full      the whole frame
  crop      only the main person's box
Results: runs/<video>_tokens/report.html (images + numbers side by side).

Estimated tokens use the Gemini 2.x rule (https://ai.google.dev/gemini-api/docs/tokens):
an image <= 384 px on both sides costs 258 tokens; larger images are cut into 768x768 tiles,
258 tokens each. Gemini 3+ charge a fixed amount per image instead
(https://ai.google.dev/gemini-api/docs/media-resolution), so there cropping saves no tokens.
"""
import argparse
import math
from pathlib import Path

import cv2
from ultralytics import YOLO

from simple_pipeline import MIN_CONF, MODEL

N_FRAMES = 5
VERSIONS = ["full", "crop"]


def gemini2_tokens(w, h):
    """Estimated tokens for one image under the Gemini 2.x rule (see module docstring)."""
    if w <= 384 and h <= 384:
        return 258
    return math.ceil(w / 768) * math.ceil(h / 768) * 258


def spread_frames(video, n):
    """n frames evenly spread over the video."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
        ok, img = cap.read()
        if ok:
            frames.append(img)
    cap.release()
    return frames


def two_versions(model, img):
    """full / crop of one frame, using the tallest person; None if nobody is found."""
    boxes = model.predict(img, conf=MIN_CONF, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
    if not boxes:
        return None
    x1, y1, x2, y2 = map(int, max(boxes, key=lambda b: b[3] - b[1]))
    return {"full": img, "crop": img[y1:y2, x1:x2]}


def gemini_counter(project, location, model):
    """Function path -> tokens, using Gemini's count_tokens on Vertex AI (free, nothing is generated)."""
    from google import genai
    from google.genai import types
    client = genai.Client(vertexai=True, project=project, location=location)

    def count(path):
        part = types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg")
        return client.models.count_tokens(model=model, contents=[part]).total_tokens
    return count


def save_report(out, frames, totals):
    """report.html: one row per frame (full | crop) with the numbers under each image."""
    rows = []
    for k, fr in enumerate(frames):
        cells = []
        for v in VERSIONS:
            r = fr[v]
            real = f" · real {r['tokens']}" if r["tokens"] is not None else ""
            cells.append(f"<figure><img src='{r['file']}'><figcaption><b>{v}</b><br>{r['w']}×{r['h']} px = "
                         f"{r['px'] / 1e6:.2f} M ({r['px'] / fr['full']['px']:.0%} of full)<br>"
                         f"est. tokens {r['est']}{real}</figcaption></figure>")
        rows.append(f"<h3>Frame {k}</h3><div class=row>{''.join(cells)}</div>")
    summary = "".join(f"<tr><td>{v}</td><td>{t['px'] / 1e6:.2f} M px</td><td>{t['px'] / totals['full']['px']:.0%}</td>"
                      f"<td>{t['est']}</td><td>{t['tokens'] if t['tokens'] is not None else '-'}</td></tr>"
                      for v, t in totals.items())
    page = f"""<!doctype html><meta charset=utf-8><title>Crop tokens</title>
<style>body{{font:14px system-ui;margin:20px;background:#fff;color:#222}}td,th{{padding:3px 16px 3px 0;text-align:left}}
.row{{display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap}}figure{{margin:0}}figure img{{height:260px;display:block;border:1px solid #ccc}}
figcaption{{font-size:12px;margin-top:4px}}</style>
<h2>Totals over {len(frames)} frames</h2>
<table><tr><th>version</th><th>pixels</th><th>vs full</th><th>est. tokens (Gemini 2.x)</th><th>real tokens</th></tr>{summary}</table>
<p>Estimate: images &le; 384 px on both sides = 258 tokens; larger = 258 per 768&times;768 tile.
Gemini 3+ charge a fixed amount per image, so the estimate does not apply there.</p>
{''.join(rows)}"""
    (out / "report.html").write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--project", help="GCP project id; without it, only estimated tokens")
    ap.add_argument("--location", default="us-central1")
    ap.add_argument("--model", default="gemini-2.5-flash")
    a = ap.parse_args()

    out = Path("runs") / f"{Path(a.video).stem}_tokens"
    out.mkdir(parents=True, exist_ok=True)
    count = gemini_counter(a.project, a.location, a.model) if a.project else None
    model = YOLO(str(MODEL))

    frames = []                              # per frame: version -> {file, w, h, px, est, tokens}
    for k, img in enumerate(spread_frames(a.video, N_FRAMES)):
        vs = two_versions(model, img)
        if vs is None:
            print(f"frame {k}: no person, skipped")
            continue
        fr = {}
        for v in VERSIONS:
            p = out / f"{k:02d}_{v}.jpg"
            cv2.imwrite(str(p), vs[v], [cv2.IMWRITE_JPEG_QUALITY, 90])
            h, w = vs[v].shape[:2]
            fr[v] = {"file": p.name, "w": w, "h": h, "px": w * h, "est": gemini2_tokens(w, h),
                     "tokens": count(p) if count else None}
        frames.append(fr)
    if not frames:
        return

    totals = {v: {"px": sum(f[v]["px"] for f in frames), "est": sum(f[v]["est"] for f in frames),
                  "tokens": sum(f[v]["tokens"] for f in frames) if count else None} for v in VERSIONS}
    print(f"\n{'version':10s}{'pixels':>12s}{'vs full':>9s}{'est. tokens':>13s}{'real tokens':>13s}")
    for v, t in totals.items():
        real = t["tokens"] if t["tokens"] is not None else "-"
        print(f"{v:10s}{t['px'] / 1e6:>10.2f} M{t['px'] / totals['full']['px']:>9.0%}{t['est']:>13d}{real:>13}")
    save_report(out, frames, totals)
    print(f"\ndone -> {out}/report.html")


if __name__ == "__main__":
    main()
