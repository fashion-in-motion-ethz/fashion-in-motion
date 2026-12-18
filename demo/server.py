#!/usr/bin/env python3
"""Step-by-step live demo of the pipeline in the browser.

  python demo/server.py                 # opens http://localhost:8000
  python demo/server.py --port 8010 --set protagonist.max_protagonists=3

Each click on "Next" runs the REAL stage code on the chosen video (including the Gemini call in the last step) and
shows the result. Runs are saved in runs/demo/<video>/. Python standard library only; the pipeline code is not changed.
"""
import argparse
import json
import mimetypes
import shutil
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.common import SKELETON, Run, load_config  # noqa: E402
from pipeline.stages import BY_NAME  # noqa: E402

DEMO_RUNS = ROOT / "runs" / "demo"
CLIPS = ROOT / "labelling" / "labelling_data" / "clips"
LABELS = ROOT / "labelling" / "labelling_data" / "labels"
INDEX = Path(__file__).with_name("index.html")

STEPS = [
    ("watch", "Watch", []),
    ("sample", "Sample frames", ["sample", "scenes", "quality"]),
    ("detect", "Find people", ["detect"]),
    ("people", "Main person", ["track", "protagonist", "visibility"]),
    ("select", "Choose frames", ["select"]),
    ("crop", "Crop", ["export"]),
    ("tag", "Tag with Gemini", ["tag"]),
    ("summary", "Summary", []),
]
STATE = {}                      # stem -> {"video": path, "cfg": dict}
LOCK = threading.Lock()         # one pipeline run at a time
OVERRIDES = []


# ------------------------------------------------------------------ helpers

def usernames():
    out = {}
    for f in LABELS.glob("*/*.json"):
        try:
            d = json.loads(f.read_text())
            out[d["video_id"]] = d.get("username", "")
        except (ValueError, KeyError):
            pass
    return out


def list_videos():
    names = usernames()
    vids = [{"path": str(p), "label": f"@{names.get(p.stem, '?')} · {p.stem[:8]}"} for p in sorted(CLIPS.glob("*.mp4"))]
    return sorted(vids, key=lambda v: v["label"])


def url(stem, rel):
    return f"/run/{stem}/{rel}"


def run_stage(run, cfg, name):
    m = BY_NAME[name]
    if name not in cfg.get("steps", []):                      # removed in config.yaml -> stand-in output
        for f in m.PRODUCES:
            run.path(f).unlink(missing_ok=True)
        if hasattr(m, "default"):
            m.default(run, cfg)
        return 0.0, {}
    missing = [f for f in m.REQUIRES if not run.exists(f)]
    if missing:
        raise RuntimeError(f"stage '{name}' needs {', '.join(missing)}: go back and run the earlier steps")
    t0 = time.time()
    summary = m.run(run, cfg) or {}
    return time.time() - t0, summary


def person_labels(run):
    """'scene:track' -> 'Person k', in the order the protagonists were found."""
    out = {}
    for s in run.read("protagonists.json")["scenes"]:
        for p in s["protagonists"]:
            out[f"{s['scene']}:{p['track']}"] = f"Person {len(out) + 1}"
    return out


def draw(run, frame, dets, ids, main, labels, out_rel):
    """Boxes and skeletons on an analysis frame. main = set of track ids to highlight (None = all equal)."""
    img = cv2.imread(str(run.path(frame["path"])))
    h, w = img.shape[:2]
    for k, p in enumerate(dets):
        tid = ids[k] if ids and k < len(ids) else None
        is_main = main is None or tid in main
        col = (60, 200, 90) if (main is not None and is_main) else ((40, 160, 255) if main is None else (150, 150, 150))
        x1, y1, x2, y2 = int(p["box"][0] * w), int(p["box"][1] * h), int(p["box"][2] * w), int(p["box"][3] * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if is_main else 1)
        if is_main and p["kps"]:
            pts = [(int(q[0] * w), int(q[1] * h), q[2]) for q in p["kps"]]
            for a, b in SKELETON:
                if pts[a][2] > 0.5 and pts[b][2] > 0.5:
                    cv2.line(img, pts[a][:2], pts[b][:2], (40, 220, 255), 2)
            for x, y, c in pts:
                if c > 0.5:
                    cv2.circle(img, (x, y), 3, (0, 140, 255), -1)
        if main is not None and is_main and labels.get(tid):
            cv2.putText(img, labels[tid], (x1 + 4, max(18, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    p = run.path(out_rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out_rel


# ------------------------------------------------------------------ steps

def do_step(stem, step):
    st = STATE[stem]
    run, cfg = Run(DEMO_RUNS / stem), st["cfg"]
    sid, title, stages = STEPS[step]
    seconds, summaries = 0.0, {}
    for name in stages:
        dt, summaries[name] = run_stage(run, cfg, name)
        seconds += dt
        if dt:
            st["log"][name] = round(dt, 2)
    res = {"id": sid, "title": title, "seconds": round(seconds, 1)}

    if sid == "watch":
        res.update(video=f"/video/{stem}", say="This is the input: a normal fashion video. The pipeline has to find who the video "
                   "is about and which few frames show their clothes best.")
    elif sid == "sample":
        fj = run.read("frames.json")
        frames = fj["frames"]
        pick = [frames[round(i * (len(frames) - 1) / 9)] for i in range(10)] if len(frames) > 10 else frames
        total, usable = fj["video"]["n_frames"], summaries["quality"].get("usable", len(frames))
        res.update(strip=[{"url": url(stem, f["path"]), "t": f["t"]} for f in pick],
                   numbers=[["frames in video", total], ["sampled", len(frames)], ["sharp and bright enough", usable]],
                   say=f"A {fj['video']['duration']:.0f}-second video has {total} frames. Looking at all of them would be slow, so "
                       f"we take {len(frames)} (2 per second) and drop the blurry or dark ones.")
    elif sid == "detect":
        dets = run.read("detections.json")["frames"]
        fr_by = {str(f["i"]): f for f in run.read("frames.json")["frames"]}
        best = max(dets, key=lambda k: len(dets[k]))
        img = draw(run, fr_by[best], dets[best], None, None, {}, "demo/detect.jpg")
        n = sum(len(v) for v in dets.values())
        res.update(image=url(stem, img), numbers=[["people found in the frame shown", len(dets[best])],
                                                    ["detections over the whole video", n]],
                   say=f"A pose model finds every person and 17 body points (shoulders, hips, knees...). This frame has "
                       f"{len(dets[best])} people. The body points are how the pipeline later knows which parts of the "
                       "outfit are visible.")
    elif sid == "people":
        dets = run.read("detections.json")["frames"]
        fr_by = {str(f["i"]): f for f in run.read("frames.json")["frames"]}
        assign = run.read("tracks.json")["assign"]
        labels = person_labels(run)
        scenes = run.read("protagonists.json")["scenes"]
        main = {p["track"] for s in scenes for p in s["protagonists"]}
        if main:
            best = max(dets, key=lambda k: sum(1 for t in (assign.get(k) or []) if t in main))
            img = draw(run, fr_by[best], dets[best], assign.get(best), main, labels, "demo/people.jpg")
        else:
            img = None
        cands = [{"person": labels.get(f"{s['scene']}:{c['track']}", "-"), "track": c["track"], "score": c["score"],
                  "presence": c["presence"]} for s in scenes for c in s["candidates"]]
        status = scenes[0]["status"] if scenes else "no_person"
        say = {"ok": "One clear main person was found.", "ambiguous": "The top candidates score almost the same, so the pipeline "
               "flags this as ambiguous: it is not sure who the video is about.", "crowd": "Many people are on screen. The "
               "pipeline keeps the most prominent ones and flags the scene as a crowd."}.get(status, "No stable person was found.")
        res.update(image=url(stem, img) if img else None, candidates=cands, status=status,
                   say=f"First the detections are linked across frames into tracks, one per person. Then each is scored by size, "
                       f"position and how long they are on screen. Highlighted in green: the main people. {say}")
    elif sid == "select":
        kf = run.read("keyframes.json")
        fr_by = {f["i"]: f for f in run.read("frames.json")["frames"]}
        labels = person_labels(run)
        picks = [{"person": labels.get(f"{it['scene']}:{it['track']}", "?"), "t": round(pk["t"], 1), "why": pk["why"],
                  "url": url(stem, fr_by[pk["i"]]["path"])} for it in kf["items"] for pk in it["picks"]]
        comp = [{"name": k, "frames": v["frames"], "coverage": v["mean_coverage"]} for k, v in kf.get("comparison", {}).items()]
        res.update(picks=picks, comparison=comp, say=f"We do not tag every frame, only a few. The 'coverage' strategy keeps adding "
                   f"the frame that shows the most of the outfit not yet seen (front, back, arms, legs, feet), and stops when "
                   f"nothing new is added. Here that is {len(picks)} frames.")
    elif sid in ("crop", "tag"):
        man = run.read("manifest.json")["items"]
        labels = person_labels(run)
        tags = {}
        if sid == "tag":
            tags = {(t["scene"], t["track"], t["frame_idx"]): t["tags"] for t in run.read("tags.json")["items"]}
        items = []
        for it in sorted(man, key=lambda x: (x["track"], x["t"])):
            regions = {}
            for r in ("person", "top", "bottom"):
                if r in it["images"]:
                    regions[r] = {"url": url(stem, it["images"][r]),
                                  "tags": tags.get((it["scene"], it["track"], it["frame_idx"]), {}).get(r) if sid == "tag" else None}
            items.append({"person": labels.get(f"{it['scene']}:{it['track']}", "?"), "t": round(it["t"], 1), "why": it["why"],
                          "regions": regions})
        if sid == "crop":
            res.update(items=items, say="From the original full-resolution video we cut three images per chosen frame: the whole "
                       "person, the top half and the bottom half. These are what the tagger gets to see.")
        else:
            n = summaries["tag"].get("images_tagged", 0)
            res.update(items=items, show_tags=True, say=f"Each crop is sent to Gemini, live, which answers with garment tags and "
                       f"a confidence from 0 to 1. {n} images were tagged in {res['seconds']} s. The confidence is the model's "
                       "own score, not a measured accuracy.")
    elif sid == "summary":
        log = st["log"]
        fj = run.read("frames.json")
        kf = run.read("keyframes.json")
        res.update(numbers=[["frames in video", fj["video"]["n_frames"]], ["sampled", len(fj["frames"])],
                            ["sent to the tagger", sum(len(i["picks"]) for i in kf["items"])]],
                   stages=[[k, v] for k, v in log.items()], total=round(sum(log.values()), 1),
                   say="That is the whole pipeline: from a full video to a handful of frames, each with garment tags.")
    return res


def reset(video):
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(video)
    stem = video.stem
    shutil.rmtree(DEMO_RUNS / stem, ignore_errors=True)
    run = Run(DEMO_RUNS / stem)
    cfg = load_config(None, OVERRIDES)
    run.write("run.json", {"video": str(video.resolve())})
    run.write("config.used.json", cfg)
    STATE[stem] = {"video": video.resolve(), "cfg": cfg, "log": {}}
    return stem


# ------------------------------------------------------------------ http

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _file(self, path, ctype=None):
        if not path.is_file():
            self.send_error(404)
            return
        size, start, end, code = path.stat().st_size, 0, path.stat().st_size - 1, 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):                 # the <video> tag needs ranges to play and seek
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else 0
            end = int(b) if b else size - 1
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype or mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            self.wfile.write(f.read(end - start + 1))

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/":
            self._file(INDEX, "text/html; charset=utf-8")
        elif path == "/api/videos":
            self._json({"videos": list_videos(), "steps": [[s[0], s[1]] for s in STEPS]})
        elif path.startswith("/video/"):
            self._file(STATE[path[7:]]["video"]) if path[7:] in STATE else self.send_error(404)
        elif path.startswith("/run/"):
            f = (DEMO_RUNS / path[5:]).resolve()
            self._file(f) if DEMO_RUNS.resolve() in f.parents else self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        path = urlparse(self.path).path
        try:
            with LOCK:
                if path == "/api/reset":
                    self._json({"stem": reset(body["video"])})
                elif path == "/api/step":
                    self._json(do_step(body["stem"], int(body["step"])))
                else:
                    self.send_error(404)
        except Exception as e:                                # shown on the page with a "try again" button
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override, as in run.py")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    OVERRIDES.extend(a.set)
    DEMO_RUNS.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    link = f"http://localhost:{a.port}"
    print(f"demo at {link}   (Ctrl+C to stop)")
    if not a.no_open:
        threading.Timer(0.8, webbrowser.open, args=(link,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
