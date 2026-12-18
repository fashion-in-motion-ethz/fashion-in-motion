"""Compare the pipeline (up to `visibility`) with the human labels from labelling/.

  python eval/evaluate.py chatoum jumeyer          # labelers to score
  python eval/evaluate.py chatoum --thr 0.5        # region score needed to count a body part as visible

For every labelled video it runs run.py up to `visibility` (no Gemini, no network for the model),
reads protagonists.json + visibility.json and compares, per video:
  useful          pipeline: >= 2 s (visible frames x sampling step, capped at the clip length) of a protagonist with upper or lower body visible   (label: useful)
  n_protagonists  pipeline: protagonists found, capped at 3                            (label: n_protagonists)
  body parts      pipeline: region score >= thr at some moment for ANY protagonist     (label: visible, any protagonist)
  front/back      pipeline: upper/lower visible while view is front/back at some moment (label: views, any protagonist)
Video-level on purpose: pipeline tracks are not matched to the labelled people one by one.
Videos labelled by two people also give a human-vs-human agreement, as a ceiling for the pipeline.
"""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "labelling" / "labelling_data"
CLIPS = LAB / "clips"
RUNS = ROOT / "runs" / "eval"
CLIP_SECONDS = 20
PART_MAP = {"upper_body": "upper", "arms": "arms", "lower_body": "lower", "feet": "feet"}   # head: no pipeline region


def make_clip(url, out):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-user_agent", "Mozilla/5.0", "-i", url,
           "-t", str(CLIP_SECONDS), "-c", "copy", "-movflags", "+faststart", str(out)]
    try:
        ok = subprocess.run(cmd, capture_output=True, timeout=180).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        out.unlink(missing_ok=True)
    return ok and out.exists()


def load_labels(names):
    out = defaultdict(dict)                      # video_id -> labeler -> label
    for n in names:
        for f in sorted((LAB / "labels" / n).glob("*.json")):
            d = json.loads(f.read_text())
            if d["status"] == "labeled":
                out[d["video_id"]][n] = d
    return out


def label_facts(lab):
    """Video-level facts from one label: useful, n protagonists, parts visible, views seen (any protagonist)."""
    ps = lab["protagonists"]
    parts = {p: any(q["visible"].get(p) for q in ps) for p in PART_MAP}
    views = {f"{part}_{v}": any(q["views"].get(part, {}).get(v) for q in ps)
             for part in ("upper_body", "lower_body") for v in ("front", "back")}
    return {"useful": bool(lab["useful"]), "n": min(lab["n_protagonists"] or 0, 3), "parts": parts, "views": views}


def pipeline_facts(run_dir, thr, fps_step):
    frames = json.loads((run_dir / "frames.json").read_text())
    duration = frames["video"]["duration"]
    t_of = {fr["i"]: fr["t"] for fr in frames["frames"]}
    prot = json.loads((run_dir / "protagonists.json").read_text())["scenes"]
    tracks = {(s["scene"], p["track"]) for s in prot for p in s["protagonists"]}
    vis = [r for r in json.loads((run_dir / "visibility.json").read_text())["records"]
           if (r["scene"], r["track"]) in tracks]
    parts = {p: any(r["regions"][PART_MAP[p]] >= thr for r in vis) for p in PART_MAP}
    views = {}
    for part, reg in (("upper_body", "upper"), ("lower_body", "lower")):
        for v in ("front", "back"):
            views[f"{part}_{v}"] = any(r["regions"][reg] >= thr and r["view"] == v for r in vis)
    shown = sorted(t_of[r["i"]] for r in vis
                   if r["frame_usable"] and (r["regions"]["upper"] >= thr or r["regions"]["lower"] >= thr))
    # each visible frame counts one sampling step; the total can never exceed the clip itself
    visible_s = min(len(shown) * fps_step, duration)
    return {"useful": visible_s >= 2.0, "n": min(len(tracks), 3), "parts": parts, "views": views}


def agree(pairs):
    return (sum(a == b for a, b in pairs), len(pairs)) if pairs else (0, 0)


def score(a_facts, b_facts):
    """Agreement counts between two sets of facts {video: facts}, over videos present in both."""
    s = defaultdict(list)
    for v in a_facts.keys() & b_facts.keys():
        a, b = a_facts[v], b_facts[v]
        s["useful"].append((a["useful"], b["useful"]))
        if a["useful"] and b["useful"]:                           # details only where both say useful
            s["n_protagonists"].append((a["n"], b["n"]))
            for p in PART_MAP:
                s[f"visible:{p}"].append((a["parts"][p], b["parts"][p]))
            for k in a["views"]:
                s[f"seen:{k}"].append((a["views"][k], b["views"][k]))
    return {k: agree(v) for k, v in s.items()}


def fmt(res):
    return {k: f"{ok}/{n} = {100 * ok / n:.0f}%" if n else "-" for k, (ok, n) in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labelers", nargs="+")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--rerun", action="store_true", help="rerun the pipeline even if a run exists")
    a = ap.parse_args()

    labels = load_labels(a.labelers)
    CLIPS.mkdir(parents=True, exist_ok=True)
    pipe, skipped = {}, []
    for k, (vid, labs) in enumerate(sorted(labels.items()), 1):
        clip = CLIPS / f"{vid}.mp4"
        if not clip.exists() and not make_clip(next(iter(labs.values()))["source"], clip):
            skipped.append(vid)
            continue
        rd = RUNS / vid
        if a.rerun or not (rd / "visibility.json").exists():
            r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "run.py"), str(clip), "--out", str(rd),
                                "--to", "visibility"], capture_output=True, text=True, cwd=ROOT)
            if r.returncode:
                skipped.append(vid)
                continue
        fps = json.loads((rd / "config.used.json").read_text())["sample"]["fps"]
        pipe[vid] = pipeline_facts(rd, a.thr, 1 / fps)
        print(f"\r{k}/{len(labels)} videos", end="", flush=True)
    print(f"\n{len(pipe)} videos scored, skipped (clip or run failed): {len(skipped)}")

    results = {}
    for name in a.labelers:
        human = {v: label_facts(l[name]) for v, l in labels.items() if name in l}
        results[f"pipeline vs {name}"] = fmt(score(pipe, human))
    both = {n: {v: label_facts(l[n]) for v, l in labels.items() if n in l} for n in a.labelers}
    for i, x in enumerate(a.labelers):
        for y in a.labelers[i + 1:]:
            results[f"human {x} vs {y}"] = fmt(score(both[x], both[y]))
    for title, res in results.items():
        print(f"\n== {title}")
        for k, v in res.items():
            print(f"  {k:24s} {v}")
    (ROOT / "eval" / "results.json").write_text(json.dumps({"thr": a.thr, "skipped": skipped, "results": results}, indent=1))


if __name__ == "__main__":
    main()
