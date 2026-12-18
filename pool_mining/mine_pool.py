"""Mine the Inditex pool with the Gemini Decisions API to find more useful videos and edge cases to label.

Step 1, `run`: random sample of not-yet-labelled videos. Each video is streamed, nothing is kept:
    ffmpeg cuts the first 20 s straight from the URL (the full video is never downloaded)
    -> the clip bytes go to gemini-decision-1 (one choice question, same text as vdepalma's config D)
    -> one JSON line with the category + the 5 probabilities -> the clip is deleted.
    Resumable: rerunning skips every video already answered. Only API errors are retried.
Step 2, `select`: picks the videos to label from the answers and writes a CSV the labelling notebook reads
    (AMANDA_ASSET_ID, AMANDA_DELIVERY_URL, USERNAME + why it was picked).

The predictions are candidates, not labels: every picked video still needs a human label. They were chosen by
the model, so do NOT use them to score the model (use the frozen test split for that).

    python pool_mining/mine_pool.py run --n 5000 --dry-run          # count + estimated cost, no API call
    python pool_mining/mine_pool.py run --n 20                      # small first try
    python pool_mining/mine_pool.py run --n 5000 --workers 16
    python pool_mining/mine_pool.py select                          # -> pool_mining/out/to_label.csv

Needs GEMINI_API_KEY (Inditex's paid Developer API key) in the environment or in secrets/.env.
Question text copied from bench/taxonomy.py + bench/configs/_decision_common.py (vdepalma, f4c1e69),
so the answers are comparable with his dev results for config D.
"""
import argparse
import base64
import collections
import concurrent.futures as cf
import csv
import datetime
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "pool_mining" / "out"
MODEL = "gemini-decision-1"
USD_PER_M_INPUT = 0.10          # gemini-decision-1, any modality, 0 output tokens (bench/prices.py, 2026-11-23)
EST_TOKENS_PER_CLIP = 2700      # measured on the dev split: ~700 question + ~2000 video/audio for 20 s
CATS = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "FASHION_COMMENTARY", "NOT_FASHION"]

# ---- question: same text as vdepalma's config D (bench/taxonomy.py) ----
DEFINITIONS = {
    "HAUL": (
        "What have I bought / received?",
        "Videos whose main focus is showing clothing, accessories, or other fashion products that the person "
        "has recently bought or received. They may show them, try them on, or comment on them. The key point "
        "is that the narrative revolves around products they have already acquired.",
        '"Zara haul", "everything I bought", clothing unboxing, PR haul, try-on haul.'),
    "SHOPPING_DISCOVERY": (
        "What can I find / buy?",
        "Videos whose main focus is discovering or exploring fashion products that are available to buy. "
        "They usually take place during the shopping process, whether in a physical store, on a website, "
        "or in an app.",
        '"Come shopping with me", "New in Zara", store walkthrough, new collection arrivals, products '
        "discovered while shopping."),
    "OUTFIT_STYLING": (
        "What should I wear / how should I style it?",
        "Videos whose main focus is showing, building, or inspiring looks and ways of wearing garments. "
        'This includes OOTDs, fit checks, clothing-focused GRWMs, outfit inspiration, transitions, and '
        '"how to style" videos.',
        '"Outfit of the day", "3 ways to style...", "GRWM for dinner", "5 looks with these trousers", fit check.'),
    "FASHION_COMMENTARY": (
        "What do I think / know / observe about fashion?",
        "Videos whose main value comes from talking about fashion: giving opinions, analyzing, reacting, "
        "recommending, evaluating, explaining, or informing. This includes commentary on looks and runway "
        "shows, reviews, trends, fashion news, and educational content.",
        'Reaction to a runway show, analysis of celebrity looks, "ballet flats are coming back", a jeans '
        "review, seasonal trends, news about a brand."),
    "NOT_FASHION": (
        "Fashion is not really the subject.",
        "Videos where clothing or dressed people may appear, but fashion does not play a relevant role in "
        "the content. This category is used to remove noise and avoid treating any video featuring "
        "clothing as a trend signal.",
        "Storytime while getting dressed, dance videos, comedy, travel, podcasts, celebrity or lifestyle "
        "content where clothing is incidental."),
}
NOISE_TEST = ("If the clothing or fashion element were removed, would the video still make essentially the "
              "same sense? If yes, it is NOT_FASHION. If no, it is one of the four fashion types.")
RUNWAY_RULE = "Runway videos, even with no one commenting (only models walking or posing), are FASHION_COMMENTARY."
QUESTIONS = {"video_type": {
    "type": "choice",
    "instructions": " ".join([
        "Classify this short Instagram video for a fashion retailer by its MAIN INTENT, not only what is visible.",
        f"Test for NOT_FASHION: {NOISE_TEST}", f"Runway rule: {RUNWAY_RULE}"]),
    "criteria": {t: f"{q} {d} Examples: {e}" for t, (q, d, e) in DEFINITIONS.items()},
}}


# ---------------------------------------------------------------- data
def load_env():
    """GEMINI_API_KEY from the environment, else from secrets/.env (gitignored)."""
    env = ROOT / "secrets" / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            m = re.match(r"\s*([A-Z_]+)\s*=\s*([^#\s]*)", line)
            if m and m.group(2) and m.group(1) not in os.environ:
                os.environ[m.group(1)] = m.group(2)


def load_jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


EXPERIMENTS = ROOT / "pool_mining" / "experiments"   # in git: prompts + summaries only (no Inditex data)


def git_state():
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    status = git("status", "--porcelain", "--", "pool_mining", ":(exclude)pool_mining/out",
                 ":(exclude)pool_mining/experiments")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status),
            "dirty_files": [line[3:] for line in status.splitlines()]}


def freeze(name, frozen, frozen_at=None):
    """Same idea as bench/run.py check_frozen (vdepalma): the first run writes experiments/<name>/frozen.json
    (what is sent: model, questions, settings + sha256, git state, SDK version); later runs stop if it changed."""
    from importlib import metadata
    path = EXPERIMENTS / name / "frozen.json"
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    if path.exists():
        if json.loads(path.read_text())["sha256"] != digest:
            raise SystemExit(f"{path}: the questions/settings changed. Use a new --out (= a new experiment name).")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "sha256": digest,
        "frozen_at_utc": frozen_at or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(), "versions": {"google-genai": metadata.version("google-genai")},
        "frozen": frozen}, indent=1, ensure_ascii=False))


def is_blocked(r):
    """Refused by Google's content filter (older runs saved these as api_error)."""
    return r["status"] == "blocked" or (r["status"] == "api_error" and "Input blocked" in r.get("error", ""))


def labelled_ids(folders):
    ids = set()
    for folder in folders:
        ids |= {p.stem for p in Path(folder).glob("*/*.json")}
    return ids


def candidates(csv_path, exclude_folders, seed):
    """Unique videos, minus the labelled ones AND every creator that owns a labelled video
    (so nothing mined shares a creator with the dev/test splits). Shuffled once with the seed:
    a bigger --n extends the same sample."""
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    done = labelled_ids(exclude_folders)
    labelled_creators = {r["USERNAME"] for r in rows if r["AMANDA_ASSET_ID"].strip() in done}
    unique, seen = [], set()
    for r in rows:
        vid, url = r["AMANDA_ASSET_ID"].strip(), r["AMANDA_DELIVERY_URL"].strip()
        if vid and url and vid not in seen and vid not in done and r["USERNAME"] not in labelled_creators:
            seen.add(vid)
            unique.append(r)
    unique.sort(key=lambda r: r["AMANDA_ASSET_ID"].strip())
    random.Random(seed).shuffle(unique)
    return unique, len(rows), len(done), len(labelled_creators)


# ---------------------------------------------------------------- one video
def cut_clip(url, seconds, ffmpeg, tmp_dir):
    """First `seconds` of the video straight from the URL (stream copy, no re-encode). Returns bytes or None."""
    fd, path = tempfile.mkstemp(suffix=".mp4", dir=tmp_dir)
    os.close(fd)
    try:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-user_agent", "Mozilla/5.0", "-i", url, "-t", str(seconds),
               "-c", "copy", "-movflags", "+faststart", path]
        ok = subprocess.run(cmd, capture_output=True, timeout=180).returncode == 0
        data = Path(path).read_bytes() if ok else b""
        return data or None
    except subprocess.TimeoutExpired:
        return None
    finally:
        Path(path).unlink(missing_ok=True)       # nothing is kept on disk


_client, _lock = None, threading.Lock()


def client():
    global _client
    with _lock:
        if _client is None:
            from google import genai
            _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"api_version": "v1beta"})
    return _client


def dump(obj):
    return obj.model_dump(mode="json", exclude_none=True) if hasattr(obj, "model_dump") else obj


def process(row, args, ffmpeg):
    vid, url = row["AMANDA_ASSET_ID"].strip(), row["AMANDA_DELIVERY_URL"].strip()
    rec = {"clip_id": vid, "username": row.get("USERNAME", ""), "url": url, "seconds": args.seconds,
           "model": MODEL, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    t0 = time.perf_counter()
    data = cut_clip(url, args.seconds, ffmpeg, args.tmp_dir)
    rec["download_s"] = round(time.perf_counter() - t0, 2)
    if data is None:
        return {**rec, "status": "download_failed"}
    rec["clip_mb"] = round(len(data) / 1e6, 2)
    video = {"type": "video", "data": base64.b64encode(data).decode(), "mime_type": "video/mp4"}
    del data
    for attempt in range(4):                                       # only API errors are retried
        t1 = time.perf_counter()
        try:
            resp = client().decisions.create(model=MODEL, input=[video], questions=QUESTIONS)
            break
        except Exception as e:                                     # 429 / 5xx / network
            if "Input blocked" in str(e):                          # Google's content filter: final, no retry
                return {**rec, "status": "blocked", "error": f"{type(e).__name__}: {e}"[:500]}
            if attempt == 3:
                return {**rec, "status": "api_error", "error": f"{type(e).__name__}: {e}"[:500]}
            time.sleep(2 ** attempt * 5)
    rec["api_s"] = round(time.perf_counter() - t1, 2)
    ans = dump((resp.answers or {}).get("video_type")) or {}
    usage = dump(resp.usage) if resp.usage else {}
    tokens = usage.get("total_input_tokens", 0)
    return {**rec, "status": "ok" if ans.get("choice") in CATS else "unusable",
            "category": ans.get("choice"), "confidence": ans.get("confidence"),
            "probabilities": ans.get("probabilities"), "input_tokens": tokens,
            "cost_usd": round(tokens * USD_PER_M_INPUT / 1e6, 6), "usage": usage}


# ---------------------------------------------------------------- run
def cmd_run(args):
    rows, n_rows, n_done, n_creators = candidates(args.csv, args.exclude, args.seed)
    sample = rows[:args.n] if args.n else rows
    answered = {r["clip_id"] for r in load_jsonl(args.out)
                if r["status"] in ("ok", "unusable", "download_failed", "blocked") or is_blocked(r)}
    todo = [r for r in sample if r["AMANDA_ASSET_ID"].strip() not in answered]
    est = len(todo) * EST_TOKENS_PER_CLIP * USD_PER_M_INPUT / 1e6
    print(f"{n_rows:,} CSV rows · {len(rows):,} candidates (excluded {n_done} labelled videos and their "
          f"{n_creators} creators) · sample {len(sample):,} · {len(sample) - len(todo):,} already answered · "
          f"{len(todo):,} to do · estimated cost ${est:.2f}")
    if args.dry_run or not todo:
        return
    load_env()
    assert os.environ.get("GEMINI_API_KEY"), "GEMINI_API_KEY not set (environment or secrets/.env)"
    freeze(args.out.stem, {"model": MODEL, "api_version": "v1beta", "questions": QUESTIONS,
                           "clip_seconds": args.seconds, "sample_seed": args.seed,
                           "exclude": "labelled videos + all their creators"})
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.tmp_dir = tempfile.mkdtemp(prefix="clips_", dir=args.out.parent)

    counts, spent, t0 = collections.Counter(), 0.0, time.time()
    with args.out.open("a") as f, cf.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process, r, args, ffmpeg) for r in todo]
        try:
            for i, fut in enumerate(cf.as_completed(futures), 1):
                rec = fut.result()
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                counts[rec["status"]] += 1
                counts[rec.get("category")] += rec["status"] == "ok"
                spent += rec.get("cost_usd", 0)
                el = time.time() - t0
                print(f"\r{i}/{len(todo)} · {el / 60:.1f} min · ~{(len(todo) - i) * el / i / 60:.0f} min left · "
                      f"${spent:.2f} · ok {counts['ok']} · failed {i - counts['ok']}", end="")
        except KeyboardInterrupt:
            print("\nstopping: answers so far are saved, rerun to continue")
            for fut in futures:
                fut.cancel()
            raise
    Path(args.tmp_dir).rmdir()
    print(f"\ndone -> {args.out}")
    print({c: counts[c] for c in CATS}, {s: counts[s] for s in ("download_failed", "api_error", "unusable")})


# ---------------------------------------------------------------- select
def cmd_select(args):
    all_recs = load_jsonl(args.out)
    blocked = {r["clip_id"]: r for r in all_recs if is_blocked(r)}
    recs = [r for r in all_recs if r["status"] == "ok"]
    by_id = {r["clip_id"]: r for r in recs}                        # last answer wins
    recs = list(by_id.values())
    print(f"{len(recs):,} answered videos")
    print("predicted:", dict(collections.Counter(r["category"] for r in recs)))

    def top2(r):
        p = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])
        return p[0][0], p[1][0], p[0][1] - p[1][1]

    picked, per_creator = {}, collections.Counter()

    def take(pool, n, reason):
        k = 0
        for r in pool:
            if k >= n:
                break
            if r["clip_id"] in picked or per_creator[r["username"]] >= args.max_per_creator:
                continue
            first, second, margin = top2(r)
            picked[r["clip_id"]] = {**r, "reason": reason, "second": second, "margin": round(margin, 3)}
            per_creator[r["username"]] += 1
            k += 1
        print(f"  {reason:28s} {k:4d} picked (of {len(pool):,} matching)")

    rng = random.Random(args.seed)
    # 1. rare categories: most confident first (D over-predicts them, so expect ~half to be right)
    for cat, n in (("HAUL", args.n_haul), ("SHOPPING_DISCOVERY", args.n_shopping), ("OUTFIT_STYLING", args.n_outfit)):
        take(sorted((r for r in recs if r["category"] == cat), key=lambda r: -r["probabilities"][cat]), n,
             f"rare:{cat}")
    # 2. edge cases between two fashion categories: smallest margin first
    fash = [r for r in recs if top2(r)[0] != "NOT_FASHION" and top2(r)[1] != "NOT_FASHION"]
    take(sorted(fash, key=lambda r: top2(r)[2])[: args.n_edge * 5], args.n_edge, "edge:between_categories")
    # 3. fashion vs not borderline
    border = [r for r in recs if args.border_lo <= r["probabilities"]["NOT_FASHION"] <= args.border_hi]
    rng.shuffle(border)
    take(border, args.n_border, "edge:fashion_or_not")
    # 4. random control slice: the real category mix
    rest = list(recs)
    rng.shuffle(rest)
    take(rest, args.n_random, "random")
    # 5. every video Google's content filter refused (no prediction), to look at by hand
    if args.include_blocked:
        for cid, r in blocked.items():
            picked[cid] = {**r, "reason": "blocked_by_google", "category": "", "confidence": None, "second": "",
                           "margin": "", "probabilities": {"NOT_FASHION": None}}
        print(f"  {'blocked_by_google':28s} {len(blocked):4d} picked (all)")

    out = args.out.parent / "to_label.csv"
    cols = ["AMANDA_ASSET_ID", "AMANDA_DELIVERY_URL", "USERNAME", "reason", "predicted", "confidence", "second",
            "margin", "p_not_fashion"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in picked.values():
            w.writerow({"AMANDA_ASSET_ID": r["clip_id"], "AMANDA_DELIVERY_URL": r["url"], "USERNAME": r["username"],
                        "reason": r["reason"], "predicted": r["category"],
                        "confidence": "" if r["confidence"] is None else round(r["confidence"], 3),
                        "second": r["second"], "margin": r["margin"],
                        "p_not_fashion": "" if r["probabilities"]["NOT_FASHION"] is None
                        else round(r["probabilities"]["NOT_FASHION"], 3)})
    print(f"{len(picked)} videos -> {out}  (labelling notebook: VIDEOS_CSV = this file, N_VIDEOS = 0)")


def cmd_add(args):
    """Add N more videos of one predicted category to an existing to_label.csv (rows already there are kept).
    Same rule as `select` for rare categories: most confident first, at most --max-per-creator per creator
    (counting the videos already in the file)."""
    path = args.to_label
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    have = {r["AMANDA_ASSET_ID"] for r in rows}
    per_creator = collections.Counter(r["USERNAME"] for r in rows)
    recs = {r["clip_id"]: r for r in load_jsonl(args.out) if r["status"] == "ok"}.values()
    pool = sorted((r for r in recs if r["category"] == args.category and r["clip_id"] not in have),
                  key=lambda r: -r["probabilities"][args.category])
    if args.random:                                   # a fair sample of the category, not only the easy ones
        random.Random(args.seed).shuffle(pool)
    reason = f"{'random' if args.random else 'rare'}:{args.category}"
    new = []
    for r in pool:
        if len(new) >= args.n:
            break
        if per_creator[r["username"]] >= args.max_per_creator:
            continue
        p = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])
        new.append({"AMANDA_ASSET_ID": r["clip_id"], "AMANDA_DELIVERY_URL": r["url"], "USERNAME": r["username"],
                    "reason": reason, "predicted": r["category"],
                    "confidence": round(r["confidence"], 3), "second": p[1][0],
                    "margin": round(p[0][1] - p[1][1], 3),
                    "p_not_fashion": round(r["probabilities"]["NOT_FASHION"], 3)})
        per_creator[r["username"]] += 1
    shutil.copy(path, path.with_suffix(".csv.bak"))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows + new)
    conf = sorted(r["confidence"] for r in new)
    print(f"{len(pool):,} unpicked videos predicted {args.category}; added {len(new)} as {reason} "
          f"(confidence {conf[0]}-{conf[-1]}) -> {path}  "
          f"({len(rows)} + {len(new)} = {len(rows) + len(new)} rows, backup {path.with_suffix('.csv.bak').name})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=OUT_DIR / "pool_decisions.jsonl")
    common.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("run", parents=[common], help="ask the Decisions API about a random sample of the pool")
    r.add_argument("--n", type=int, default=5000, help="sample size (0 = every candidate)")
    r.add_argument("--workers", type=int, default=16, help="videos in parallel")
    r.add_argument("--seconds", type=float, default=20)
    r.add_argument("--csv", type=Path, default=ROOT / "labelling" / "itx_instagram_videos.csv")
    r.add_argument("--exclude", nargs="+", type=Path,
                   default=[ROOT / "labelling" / "labels_v2", ROOT / "labelling_checker" / "labels_checked"],
                   help="label folders (<labeler>/<clip_id>.json): these videos and their creators are skipped")
    r.add_argument("--dry-run", action="store_true", help="count and estimated cost only")

    s = sub.add_parser("select", parents=[common], help="pick the videos to label")
    s.add_argument("--n-haul", type=int, default=40)
    s.add_argument("--n-shopping", type=int, default=50)
    s.add_argument("--n-outfit", type=int, default=30)
    s.add_argument("--n-edge", type=int, default=40, help="smallest gap between the two top fashion categories")
    s.add_argument("--n-border", type=int, default=30, help="P(NOT_FASHION) between --border-lo and --border-hi")
    s.add_argument("--border-lo", type=float, default=0.3)
    s.add_argument("--border-hi", type=float, default=0.7)
    s.add_argument("--n-random", type=int, default=30)
    s.add_argument("--max-per-creator", type=int, default=2)
    s.add_argument("--no-blocked", dest="include_blocked", action="store_false",
                   help="leave out the videos Google's content filter refused (included by default)")

    a = sub.add_parser("add", parents=[common], help="add N videos of one category to an existing to_label.csv")
    a.add_argument("--category", required=True, choices=[c for c in CATS if c != "NOT_FASHION"])
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--to-label", type=Path, default=OUT_DIR / "to_label.csv")
    a.add_argument("--max-per-creator", type=int, default=2)
    a.add_argument("--random", action="store_true", help="random videos of the category (default: most confident)")

    args = ap.parse_args()
    {"run": cmd_run, "select": cmd_select, "add": cmd_add}[args.cmd](args)


if __name__ == "__main__":
    main()
