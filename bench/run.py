"""Benchmark backbone. Configurations live in bench/configs/ (one file each).
Every run belongs to an experiment: bench/experiments/<date>_<split>_<name>/ (see bench/experiments.py).

    python -m bench.run prepare --split dev                                  # trim the split's clips once
    python -m bench.run score --exp prompt-v2 --split dev --note "..." --config B,D   # new experiment
    python -m bench.run score --exp prompt-v2 --config A                     # add to (or resume) an experiment
    python -m bench.run throughput --exp prompt-v2 --config B --max-concurrency 64
    python -m bench.run score --exp prompt-v2 --split dev --config all --dry-run   # estimated spend, no API call
    python -m bench.metrics --exp prompt-v2                                  # tables, PDF, INDEX.md
"""
import argparse
import hashlib
import importlib
import json
import os
import pkgutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from bench import configs, data, experiments, prices
from bench.provenance import git_short, git_state, row_stamp, utc

RESULTS = None   # folder of the current experiment (set by use_experiment)


def use_experiment(path):
    global RESULTS
    RESULTS = Path(path)
    return RESULTS


def all_configs():
    """{name: config}. A module with VARIANTS registers one config per alias (name <module>_<alias>)."""
    out = {}
    for m in pkgutil.iter_modules(configs.__path__):
        if m.name.startswith("_"):
            continue
        mod = importlib.import_module(f"bench.configs.{m.name}")
        if hasattr(mod, "VARIANTS"):
            for alias in mod.VARIANTS:
                cfg = mod.variant(alias)
                cfg.NAME = f"{m.name}_{alias.lower()}"
                out[cfg.NAME] = cfg
        else:
            mod.NAME = m.name
            out[m.name] = mod
    return out


def config_names():
    return list(all_configs())


def load_config(name):
    for cfg_name, cfg in all_configs().items():
        if name.lower() in (cfg_name, getattr(cfg, "ALIAS", "").lower()):
            return cfg
    raise SystemExit(f"unknown config {name!r}; have {config_names()}")


def frozen_sha256(cfg):
    return hashlib.sha256(json.dumps(cfg.FROZEN, sort_keys=True).encode()).hexdigest()


def check_frozen(cfg, split):
    """Prompt / schema / mapping are frozen at the first real run of a configuration in an experiment.
    On test, only a prompt / schema / mapping already run on dev is allowed (tune on dev, never on test)."""
    path = RESULTS / cfg.NAME / "frozen.json"
    digest = frozen_sha256(cfg)
    if path.exists():
        if json.loads(path.read_text())["sha256"] != digest:
            raise SystemExit(f"{cfg.NAME}: prompt/schema/mapping changed since {path} was written. "
                             "Start a new experiment for the new version: --exp <new name> --split dev --note '...'")
    else:
        if split == "test" and digest not in experiments.frozen_hashes("dev"):
            raise SystemExit(f"{cfg.NAME}: this prompt/schema/mapping (sha256 {digest[:12]}) was never run on dev. "
                             "Run it in a dev experiment first: test is only for settled configurations.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"sha256": digest, "frozen_at_utc": utc(), "git": git_state(),
                                    "versions": versions(), "frozen": cfg.FROZEN}, indent=1))


def versions():
    from importlib import metadata
    found = {}
    for package in ("google-genai", "google-cloud-videointelligence", "google-cloud-storage"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return found


def http_status(exc):
    code = getattr(exc, "code", None)
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


def call(cfg, clip, **meta):
    """One request. Never raises: errors are recorded in the row.
    The row is the log: what was sent (request), what came back (raw), when (UTC) and from which code (git)."""
    row = {"config": cfg.NAME, "clip_id": clip.clip_id, "category": clip.category, "positive": clip.positive,
           "duration_s": clip.duration_s, "input": clip.input_mode, **meta, "git": row_stamp(),
           "started": time.time()}
    row["started_utc"] = utc(row["started"])
    try:
        row.update(asdict(cfg.predict(clip)), error=None, http_status=None)
    except Exception as e:  # noqa: BLE001 - any API failure is a data point
        row.update(video_type=None, garments=[], latency_s=None, usage={}, raw={}, invalid=None,
                   request=getattr(e, "request", {}), error=f"{type(e).__name__}: {e}", http_status=http_status(e))
    row["ended"] = time.time()
    row["ended_utc"] = utc(row["ended"])
    return row


def log(cfg, message):
    """Print and append to results/<config>/run.log."""
    print(message)
    path = RESULTS / cfg.NAME / "run.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(message + "\n")


def log_header(cfg, mode):
    s = git_state()
    log(cfg, f"\n=== {utc()} | {mode} | {cfg.NAME} ({cfg.ALIAS}) | git {git_short()} | {' '.join(sys.argv)}")
    if s.get("dirty"):
        log(cfg, f"    dirty files: {', '.join(s['dirty_files'])}")
    log(cfg, f"    versions: {versions()} | frozen sha256 {json.loads((RESULTS / cfg.NAME / 'frozen.json').read_text())['sha256'][:12]}")


def append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def score(cfg, clips, runs):
    path = RESULTS / cfg.NAME / "score.jsonl"
    # resume: every answered request (valid or not) is kept and never sent again; only API errors are retried
    done = {(r["run"], r["clip_id"]) for r in read_jsonl(path) if not r["error"]}
    spent = 0.0
    log_header(cfg, f"score, {runs} run(s), {len(clips)} clips")
    for run in range(runs):
        for clip in clips:
            if (run, clip.clip_id) in done:
                continue
            row = call(cfg, clip, run=run)
            append(path, [row])
            cost = prices.cost_usd(row["usage"], row["started"]) if row["usage"] else 0.0
            spent += cost
            log(cfg, f"{row['started_utc']} run {run} {clip.clip_id[:8]} gt={clip.category:18s} "
                     f"pred={str(row['video_type']):18s} {usage_text(row['usage'])} ${cost:.4f} (total ${spent:.3f}) "
                     f"{row['garments'] or ''} {row['error'] or row['invalid'] or ''}")


def usage_text(usage):
    if not usage:
        return "no usage"
    if "input_tokens" in usage:
        return (f"in {usage['input_tokens']:>6,} out {usage['output_tokens']:>5,} "
                f"(think {usage.get('thoughts_token_count', 0):,})")
    return f"{usage['video_minutes']:.2f} min x {len(usage['features'])} feat"


def concurrency_levels(start, cap):
    level = min(start, cap)
    while True:
        yield level
        if level >= cap:
            return
        level = min(level * 2, cap)


def throughput(cfg, clips, cap, repeat=False):
    """Per group: all clips in parallel, then double the concurrency (reusing clips) until a 429,
    any error, no throughput gain (<5 %) or the cap. Time = first request to last response.
    Every row is saved as soon as it returns. A config is measured once unless --repeat."""
    path = RESULTS / cfg.NAME / "throughput.jsonl"
    if path.exists() and not repeat:
        raise SystemExit(f"{cfg.NAME}: throughput already measured in {path}; metrics uses it. "
                         "Pass --repeat to pay for a new measurement.")
    session, lock = time.strftime("%Y%m%dT%H%M%S"), threading.Lock()
    log_header(cfg, f"throughput, cap {cap}, session {session}")

    def one(clip, group, level):
        row = call(cfg, clip, session=session, group=group, level=level)
        with lock:
            append(path, [row])
        return row

    for group, positive in (("positive", True), ("negative", False)):
        members = [c for c in clips if c.positive == positive]
        best = 0.0
        for level in concurrency_levels(len(members), cap):
            batch = [members[i % len(members)] for i in range(level)]
            with ThreadPoolExecutor(max_workers=level) as pool:
                rows = list(pool.map(lambda c: one(c, group, level), batch))
            elapsed = max(r["ended"] for r in rows) - min(r["started"] for r in rows)
            errors = [r for r in rows if r["error"]]
            rate = (len(rows) - len(errors)) / elapsed * 3600
            log(cfg, f"{utc()} {group:8s} concurrency {level:4d}: {rate:8.0f} videos/h, {len(errors)} errors")
            if any(r["http_status"] == 429 for r in errors):
                log(cfg, "  429 -> stop")
                break
            if errors:
                log(cfg, f"  errors -> stop ({errors[0]['error'][:120]})")
                break
            if rate < best * 1.05:
                log(cfg, "  no gain -> stop")
                break
            best = rate


def dry_run(cfgs, clips, mode, cap, runs=None):
    print(f"{len(clips)} sampled clips ({sum(c.positive for c in clips)} positive):")
    for c in clips:
        print(f"  {c.clip_id}  {'pos' if c.positive else 'neg'}  {c.category:18s} {c.duration_s:5.1f}s")
    total = 0.0
    for cfg in cfgs:
        per_clip = {c.clip_id: prices.cost_usd(cfg.estimate_usage(c)) for c in clips}
        if mode == "score":
            spend = (runs or cfg.RUNS) * sum(per_clip.values())
            what = f"{runs or cfg.RUNS} run(s) x {len(clips)} clips"
        else:  # worst case: every concurrency level up to the cap
            spend, what = 0.0, "all levels up to the cap"
            for positive in (True, False):
                group = [per_clip[c.clip_id] for c in clips if c.positive == positive]
                spend += sum(level * sum(group) / len(group) for level in concurrency_levels(len(group), cap))
        total += spend
        print(f"{cfg.NAME:24s} {cfg.ALIAS:3s} {mode}: ~${spend:.2f}  [{what}]")
    print(f"estimated total: ~${total:.2f} (estimate only; real cost comes from usage metadata)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prepare", "score", "throughput"])
    ap.add_argument("--config", default="all",
                    help=f"'all', or names/aliases separated by commas (e.g. A,AG,D); have {config_names()}")
    ap.add_argument("--exp", help="experiment id or short name; a new name creates bench/experiments/"
                                  "<date>_<split>_<name>/ (needs --split and --note)")
    ap.add_argument("--note", help="new experiment: what changed and what you test (one line)")
    ap.add_argument("--split", choices=data.SPLITS, help="prepare / new experiment: which clips")
    ap.add_argument("--n", type=int, help="sampled clips (prepare); default: the whole split")
    ap.add_argument("--limit", type=int, help="score/throughput: only the first N clips of the frozen sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, help="override the configuration's RUNS (score mode)")
    ap.add_argument("--max-concurrency", type=int, default=64, help="cap for throughput mode")
    ap.add_argument("--dry-run", action="store_true", help="print the sample and estimated spend, call nothing")
    ap.add_argument("--repeat", action="store_true", help="throughput: measure again although results exist")
    args = ap.parse_args()

    if args.mode == "prepare":
        if not args.split:
            raise SystemExit("prepare: give --split")
        n = args.n or 10**6   # 10**6 = whole split
        clips = data.sample(data.load_split(), n=n, seed=args.seed, split=args.split)
        if args.dry_run:
            return dry_run([], clips, "score", args.max_concurrency)
        data.prepare(clips, args.split)
        return
    if not args.exp:
        raise SystemExit("give --exp <name>: every run belongs to an experiment (see bench/experiments/INDEX.md)")
    existing = experiments.find(args.exp, args.split)
    if args.dry_run and existing is None:
        if not args.split:
            raise SystemExit("dry run of a new experiment: give --split")
        split, where = args.split, f"new experiment {experiments.planned_id(args.exp, args.split)}"
    else:
        exp_path, info = experiments.resolve(args.exp, args.split, args.note, create=not args.dry_run)
        split, where = info["split"], f"experiment {exp_path.name}"
        use_experiment(exp_path)
    n = args.n or 10**6
    names = config_names() if args.config == "all" else [n.strip() for n in args.config.split(",") if n.strip()]
    cfgs = [load_config(n) for n in names]
    if data.manifest(split).exists():
        clips = data.load_clips(split)
    elif args.dry_run:
        clips = data.sample(data.load_split(), n, args.seed, split=split)
    else:
        clips = data.load_clips(split)   # stops with "run prepare first"
    clips = clips[:args.limit] if args.limit else clips
    if args.dry_run:
        print(f"split {split}, {where}")
        return dry_run(cfgs, clips, args.mode, args.max_concurrency, args.runs)
    experiments.record(RESULTS, [c.NAME for c in cfgs], clips)
    for cfg in cfgs:
        missing = [v for v in getattr(cfg, "REQUIRES_ENV", ["GOOGLE_CLOUD_PROJECT"]) if not os.environ.get(v)]
        if missing:
            print(f"skip {cfg.NAME} ({cfg.ALIAS}): {', '.join(missing)} not set in secrets/.env (nothing was sent)")
            continue
        check_frozen(cfg, split)
        if args.mode == "score":
            score(cfg, clips, args.runs or cfg.RUNS)
        else:
            throughput(cfg, clips, args.max_concurrency, args.repeat)


if __name__ == "__main__":
    main()
