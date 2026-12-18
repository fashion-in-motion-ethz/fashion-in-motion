"""Run the pipeline on the labelled clips (no Gemini calls) and make the numbers for the progress slides.

  python eval/run_stats.py                    # all labellers found in labelling/labelling_data/labels/
  python eval/run_stats.py --count-tokens     # + ask Vertex AI how many tokens the images cost (free, needs gcloud login)
  python eval/run_stats.py --all-videos       # test on every labelled video, not only the clearly useful ones
  python eval/run_stats.py --rerun            # rerun the pipeline even where a run exists

Dataset description (all labelled videos): duration, and how many are useful / not useful / uncertain.
Test set (default): videos every labeller marked useful and nobody marked uncertain, i.e. we assume we know
beforehand that the video is worth analysing. Per test video it runs run.py up to `export` (tag is skipped: no Gemini
spend) into runs/stats/<video>/ and collects:
  time per stage        from run_log.json
  frames                all frames in the clip -> sampled (2 fps) -> clean (quality filter) -> keyframes
  images for the tagger person / top / bottom crops in manifest.json (what stage 11 would send to Gemini)
  tokens and cost       input tokens if Gemini saw every frame / every sampled frame / only our crops
  agreement with labels same rules as eval/evaluate.py, all labellers pooled, plus human vs human
Out: eval/stats/  per_video.csv, summary.json, and 5 plots (*.png).
Runs are kept, so a rerun after new labels only processes the new videos.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import CLIPS, LAB, ROOT, label_facts, load_labels, make_clip, pipeline_facts, score  # noqa: E402

RUNS = ROOT / "runs" / "stats"
OUT = ROOT / "eval" / "stats"
STAGES = ["sample", "scenes", "quality", "detect", "track", "protagonist", "visibility", "select", "export"]
TAG_REGIONS = ["person", "top", "bottom"]
# Vertex AI, gemini-3.8-flash, USD per 1M input tokens: introductory price until 2026-12-31, then standard
PRICE_PER_M = {"now": 0.75, "from 2027": 1.50}
DATASET_VIDEOS = 86_036     # unique videos with a link in itx_instagram_videos.csv
COLOR = "#3b6e8f"


def category(labs):
    """One answer per video from its label(s): uncertain if anyone was unsure, else useful / not useful / disagree."""
    if any(l.get("uncertain") for l in labs.values()):
        return "uncertain"
    useful = {bool(l["useful"]) for l in labs.values()}
    return "disagree" if len(useful) > 1 else ("useful" if useful.pop() else "not useful")


def run_pipeline(clip, rd, rerun):
    if not rerun and (rd / "manifest.json").exists():
        return True
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "run.py"), str(clip), "--out", str(rd),
                        "--to", "export", "--set", "tag.backend=null"], capture_output=True, text=True, cwd=ROOT)
    return r.returncode == 0


def video_row(vid, rd):
    frames = json.loads((rd / "frames.json").read_text())
    quality = json.loads((rd / "quality.json").read_text())["frames"] if (rd / "quality.json").exists() else {}
    manifest = json.loads((rd / "manifest.json").read_text())["items"]
    log = json.loads((rd / "run_log.json").read_text())["stages"]
    row = {"video_id": vid, "duration_s": round(frames["video"]["duration"], 2),
           "all_frames": frames["video"]["n_frames"], "sampled": len(frames["frames"]),
           "clean": sum(q["usable"] for q in quality.values()) if quality else len(frames["frames"]),
           "keyframes": len(manifest),
           "tag_images": sum(r in it["images"] for it in manifest for r in TAG_REGIONS)}
    for r in TAG_REGIONS:
        row[f"img_{r}"] = sum(r in it["images"] for it in manifest)
    for s in STAGES:
        row[f"s_{s}"] = log.get(s, {}).get("seconds", 0.0)
    row["s_total"] = round(sum(row[f"s_{s}"] for s in STAGES), 2)
    return row


def count_tokens(rows, n_sample=5):
    """Tokens per image (by region, and for a full frame) from Vertex AI count_tokens. Free: nothing is generated."""
    import yaml
    from google import genai
    from google.genai import types
    sys.path.insert(0, str(ROOT))
    from pipeline.tagger import build_prompt
    c = yaml.safe_load((ROOT / "config.yaml").read_text())["tag"]
    client = genai.Client(vertexai=True, project=c["project"], location=c["location"])

    def n_tokens(contents):
        return client.models.count_tokens(model=c["model"], contents=contents).total_tokens

    prompt = n_tokens([build_prompt(c["attributes"], "person")])
    per_image = defaultdict(list)
    for row in rows[:n_sample]:
        for it in json.loads((RUNS / row["video_id"] / "manifest.json").read_text())["items"][:1]:
            for region, path in it["images"].items():
                part = types.Part.from_bytes(data=(RUNS / row["video_id"] / path).read_bytes(), mime_type="image/jpeg")
                per_image[region].append(n_tokens([part, build_prompt(c["attributes"], region)]) - prompt)
    return {"model": c["model"], "prompt": prompt,
            "image": {k: round(sum(v) / len(v)) for k, v in per_image.items()}}


def token_options(rows, tokens):
    """Mean input tokens per clip and cost per 1,000 clips for: every frame, every sampled frame, our crops."""
    n = len(rows)
    frame_call = tokens["prompt"] + tokens["image"].get("frame", 0)
    crop_tokens = sum(r[f"img_{reg}"] * (tokens["prompt"] + tokens["image"].get(reg, 0))
                      for r in rows for reg in TAG_REGIONS) / n
    opts = {"every frame": sum(r["all_frames"] for r in rows) / n * frame_call,
            "every sampled frame": sum(r["sampled"] for r in rows) / n * frame_call,
            "our crops": crop_tokens}
    return {k: {"tokens_per_clip": round(v),
                **{f"usd_per_1000_clips ({p})": round(v * 1000 * price / 1e6, 2) for p, price in PRICE_PER_M.items()},
                f"usd_whole_dataset_{DATASET_VIDEOS}_videos (now)": round(v * DATASET_VIDEOS * PRICE_PER_M["now"] / 1e6)}
            for k, v in opts.items()}


def pooled(results):
    tot = defaultdict(lambda: [0, 0])
    for res in results:
        for k, (ok, n) in res.items():
            tot[k][0] += ok
            tot[k][1] += n
    return {k: tuple(v) for k, v in tot.items()}


def plots(rows, dataset, agreement, tok):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    n = len(rows)

    def mean(k):
        return sum(r[k] for r in rows) / n

    def barh(labels, values, fmt, title, xlabel, fname):
        fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(labels) + 1.2))
        ax.barh(labels[::-1], values[::-1], color=COLOR, height=0.6)
        for y, v in enumerate(values[::-1]):
            ax.text(v, y, " " + fmt(v), va="center")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, max(values) * 1.45)
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=150)
        plt.close(fig)

    cats = list(dataset["share"])
    barh(cats, [dataset["count"][c] for c in cats], lambda v: f"{v:.0f} ({100 * v / dataset['videos']:.0f}%)",
         f"Labelled videos ({dataset['videos']}, mean {dataset['mean_duration_s']:.1f} s)", "videos", "0_dataset.png")

    ran = [s for s in STAGES if mean(f"s_{s}") > 0]
    barh(ran, [mean(f"s_{s}") for s in ran], lambda v: f"{v:.2f} s",
         f"Time per step (mean over {n} clips, total {mean('s_total'):.1f} s)", "seconds per clip", "1_time_per_step.png")

    funnel = ["all frames", "sampled (2 fps)", "clean (quality)", "keyframes"]
    vals = [mean(k) for k in ("all_frames", "sampled", "clean", "keyframes")]
    barh(funnel, vals, lambda v: f"{v:.0f}", f"Frames per clip (mean over {n} clips)", "frames", "2_frames.png")

    keys = [k for k in agreement["pipeline"] if agreement["pipeline"][k][1]]
    pv = [100 * agreement["pipeline"][k][0] / agreement["pipeline"][k][1] for k in keys]
    barh(keys, pv, lambda v: f"{v:.0f}%", f"Pipeline vs human labels ({n} useful clips)", "% agreement",
         "3_agreement.png")

    if tok:
        labels = list(tok)
        cost = "usd_per_1000_clips (now)"
        barh(labels, [tok[k]["tokens_per_clip"] for k in labels],
             lambda v: f"{v:,.0f}  ·  ${next(t[cost] for t in tok.values() if t['tokens_per_clip'] == round(v)):,.2f}",
             "Gemini input tokens per clip  ·  cost per 1,000 clips", "tokens per clip", "4_tokens_cost.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labelers", nargs="+", help="default: every folder in labels/")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--count-tokens", action="store_true")
    ap.add_argument("--all-videos", action="store_true", help="test on every labelled video, not only useful ones")
    ap.add_argument("--limit", type=int, help="only the first N videos (quick test)")
    a = ap.parse_args()

    names = a.labelers or sorted(p.name for p in (LAB / "labels").iterdir() if p.is_dir())
    labels = load_labels(names)
    if a.limit:
        labels = dict(sorted(labels.items())[:a.limit])
    cat = {v: category(l) for v, l in labels.items()}
    test = labels if a.all_videos else {v: l for v, l in labels.items() if cat[v] == "useful"}
    CLIPS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    rows, pipe, skipped, t0 = [], {}, [], time.time()
    for k, (vid, labs) in enumerate(sorted(test.items()), 1):
        print(f"\r{k}/{len(test)} videos", end="", flush=True)
        clip, rd = CLIPS / f"{vid}.mp4", RUNS / vid
        if not clip.exists() and not make_clip(next(iter(labs.values()))["source"], clip):
            skipped.append(vid)
            continue
        if not run_pipeline(clip, rd, a.rerun):
            skipped.append(vid)
            continue
        rows.append(video_row(vid, rd))
        fps = json.loads((rd / "config.used.json").read_text())["sample"]["fps"]
        pipe[vid] = pipeline_facts(rd, a.thr, 1 / fps)
    print(f"\n{len(rows)} test videos in {time.time() - t0:.0f} s, skipped (clip or run failed): {len(skipped)}")

    with (OUT / "per_video.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    counts = Counter(cat.values())
    durations = [next(iter(l.values()))["duration_s"] for l in labels.values()
                 if next(iter(l.values())).get("duration_s")]
    dataset = {"videos": len(labels), "labels": sum(len(l) for l in labels.values()),
               "mean_duration_s": round(sum(durations) / len(durations), 1),
               "count": {c: counts[c] for c in ("useful", "not useful", "uncertain", "disagree") if counts[c]},
               "share": {c: f"{100 * counts[c] / len(labels):.0f}%"
                         for c in ("useful", "not useful", "uncertain", "disagree") if counts[c]}}

    human = {n: {v: label_facts(l[n]) for v, l in test.items() if n in l} for n in names}
    agreement = {
        "pipeline": pooled(score(pipe, human[n]) for n in names),
        "human vs human": pooled(score(human[x], human[y]) for i, x in enumerate(names) for y in names[i + 1:]),
    }
    tokens = count_tokens(rows) if a.count_tokens else None
    tok = token_options(rows, tokens) if tokens else None
    plots(rows, dataset, agreement, tok)

    n = len(rows)
    summary = {"dataset": dataset, "test_set": "all labelled videos" if a.all_videos else
               "useful for every labeller, none uncertain", "test_videos": n, "labelers": names, "skipped": skipped,
               "mean_per_test_clip": {k: round(sum(r[k] for r in rows) / n, 2) for k in rows[0] if k != "video_id"},
               "agreement": {g: {k: f"{ok}/{t} = {100 * ok / t:.0f}%" for k, (ok, t) in res.items() if t}
                             for g, res in agreement.items()},
               "tokens": tokens, "price_usd_per_1M_input_tokens": PRICE_PER_M, "tokens_and_cost": tok}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n== dataset: {dataset['videos']} videos, mean {dataset['mean_duration_s']} s, {dataset['share']}")
    for g, res in summary["agreement"].items():
        print(f"\n== {g}")
        for k, v in res.items():
            print(f"  {k:24s} {v}")
    if tok:
        print("\n== tokens and cost (input only)")
        for k, v in tok.items():
            print(f"  {k:20s} {v}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
