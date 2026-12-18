"""Does asking "fashion or not?" first, then "which of the 4 fashion types?", beat one 5-way question?

Runs on our labelled clips (gold = reviewed labels in labelling_checker/labels_checked), never on the frozen
test split. Same model (gemini-decision-1), same definitions as config D / mine_pool.py. Per clip:
  single    one call, one question: 5 categories                                  (= vdepalma's config D)
  binary    one call: FASHION vs NOT_FASHION
  fashion4  one call: the 4 fashion types   -> only if binary said FASHION (the 2-step route pays both calls)
  onecall   one call, two questions: binary + 4 fashion types together (2-step logic, 1 call)   (= bench D2)
  onecall_lean  same, the FASHION option without the 4 type descriptions                      (= bench D2-lean)
Plus a free variant from `single`'s probabilities: NOT_FASHION only if P(NOT_FASHION) >= t, else best of the 4.

    python pool_mining/two_stage.py run --dry-run           # clips + estimated cost, no API call
    python pool_mining/two_stage.py run                     # dev + pool (~294 clips), resumable
    python pool_mining/two_stage.py run --variants onecall_lean --out pool_mining/out/two_stage_lean.jsonl
    python pool_mining/two_stage.py report                  # also reads two_stage_lean.jsonl if it exists;
                                                            # writes experiments/<name>/summary.json (for MLflow)
A new variant goes to a new --out: each output file is one frozen experiment (experiments/<name>/frozen.json).
"""
import argparse
import base64
import collections
import concurrent.futures as cf
import csv
import datetime
import hashlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_pool import (CATS, DEFINITIONS, EXPERIMENTS, MODEL, NOISE_TEST, QUESTIONS, ROOT,  # noqa: E402
                       RUNWAY_RULE, USD_PER_M_INPUT, client, dump, freeze, load_env, load_jsonl)

FASHION = CATS[:4]
EST_TOKENS = 2700

BINARY = {"is_fashion": {
    "type": "choice",
    "instructions": " ".join([
        "Decide whether this short Instagram video is ABOUT fashion for a fashion retailer, by its MAIN INTENT, "
        "not only what is visible.", f"Test: {NOISE_TEST}", f"Runway rule: {RUNWAY_RULE}"]),
    "criteria": {
        "FASHION": "Fashion is the subject. The video answers one of: " + " ".join(
            f"{q} ({e})" for t, (q, d, e) in DEFINITIONS.items() if t != "NOT_FASHION"),
        "NOT_FASHION": " ".join(DEFINITIONS["NOT_FASHION"][1:]),
    },
}}
FASHION4_Q = {"fashion_type": {
    "type": "choice",
    "instructions": ("This short Instagram video is about fashion. Classify it by its MAIN INTENT into one of "
                     f"the four fashion types. Runway rule: {RUNWAY_RULE}"),
    "criteria": {t: f"{q} {d} Examples: {e}" for t, (q, d, e) in DEFINITIONS.items() if t != "NOT_FASHION"},
}}
BINARY_LEAN = {"is_fashion": {**BINARY["is_fashion"], "criteria": {
    "FASHION": "Fashion is the subject of the video.",
    "NOT_FASHION": BINARY["is_fashion"]["criteria"]["NOT_FASHION"]}}}
VARIANTS = {"single": QUESTIONS, "binary": BINARY, "fashion4": FASHION4_Q, "onecall": {**BINARY, **FASHION4_Q},
            "onecall_lean": {**BINARY_LEAN, **FASHION4_Q}}
DEFAULT_VARIANTS = ["single", "onecall", "binary", "fashion4"]     # the first run (experiments/two_stage)


def gold_labels():
    out = {}
    for p in (ROOT / "labelling_checker" / "labels_checked").glob("*/*.json"):
        lab = json.loads(p.read_text())
        if lab.get("role") == "main" and lab.get("status") == "done":
            out[lab["clip_id"]] = lab["category"]
    return out


def splits(args):
    """clip_id -> split, from vdepalma's frozen splits_v2.csv (file, or his branch via git)."""
    if args.splits and Path(args.splits).exists():
        text = Path(args.splits).read_text()
    else:
        text = subprocess.run(["git", "-C", str(ROOT), "show", "origin/vass/testing:labelling/splits_v2.csv"],
                              capture_output=True, text=True, check=True).stdout
    return {r["clip_id"]: r["split"] for r in csv.DictReader(io.StringIO(text))}


def ask(cid, variant, video):
    for attempt in range(4):
        t0 = time.perf_counter()
        try:
            resp = client().decisions.create(model=MODEL, input=[video], questions=VARIANTS[variant])
            break
        except Exception as e:
            if attempt == 3:
                return {"clip_id": cid, "variant": variant, "status": "api_error", "error": str(e)[:300]}
            time.sleep(2 ** attempt * 5)
    usage = dump(resp.usage) if resp.usage else {}
    tokens = usage.get("total_input_tokens", 0)
    return {"clip_id": cid, "variant": variant, "status": "ok", "latency_s": round(time.perf_counter() - t0, 2),
            "input_tokens": tokens, "cost_usd": round(tokens * USD_PER_M_INPUT / 1e6, 6),
            "answers": {k: dump(v) for k, v in (resp.answers or {}).items()}}


def clip_job(cid, todo, direct):
    """All missing calls for one clip. fashion4 runs only after binary said FASHION."""
    video = {"type": "video", "mime_type": "video/mp4",
             "data": base64.b64encode((ROOT / "labelling" / "clips" / f"{cid}.mp4").read_bytes()).decode()}
    out = [ask(cid, v, video) for v in direct if v in todo]
    binary = next((r for r in out if r["variant"] == "binary"), todo.get("binary_rec"))
    if "fashion4" in todo and binary and binary["status"] == "ok" \
            and binary["answers"]["is_fashion"]["choice"] == "FASHION":
        out.append(ask(cid, "fashion4", video))
    return out


def cmd_run(args):
    gold, split = gold_labels(), splits(args)
    clips = sorted(c for c in gold if split.get(c) in args.use_splits
                   and (ROOT / "labelling" / "clips" / f"{c}.mp4").exists())
    done = {(r["clip_id"], r["variant"]): r for r in load_jsonl(args.out) if r["status"] == "ok"}
    assert "fashion4" not in args.variants or "binary" in args.variants, "fashion4 needs binary"
    direct = [v for v in args.variants if v != "fashion4"]
    jobs = {}
    for c in clips:
        todo = {v: True for v in direct if (c, v) not in done}
        b = done.get((c, "binary"))
        if "fashion4" in args.variants and (c, "fashion4") not in done \
                and (not b or b["answers"]["is_fashion"]["choice"] == "FASHION"):
            todo["fashion4"] = True
            todo["binary_rec"] = b
        if set(todo) - {"binary_rec"}:
            jobs[c] = todo
    n_calls = sum(len(set(t) - {"binary_rec"}) for t in jobs.values())
    print(f"{len(clips)} clips in {'+'.join(args.use_splits)} · {len(jobs)} with calls to make · "
          f"<= {n_calls} calls · estimated cost <= ${n_calls * EST_TOKENS * USD_PER_M_INPUT / 1e6:.2f}")
    if args.dry_run or not jobs:
        return
    load_env()
    freeze(args.out.stem, {"model": MODEL, "api_version": "v1beta", "variants": {v: VARIANTS[v] for v in args.variants},
                           "clips": "labelled clips in " + "+".join(args.use_splits) + " (labelling/clips, first 20 s)",
                           "gold": "labelling_checker/labels_checked (main labels)"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as f, cf.ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(clip_job, c, t, direct) for c, t in jobs.items()]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            for rec in fut.result():
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"\r{i}/{len(jobs)} clips", end="")
    print(f"\ndone -> {args.out}")


# ------------------------------------------------------------------ report
def macro_f1(pairs):
    f = []
    for c in CATS:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f) / len(f)


def fashion_only(pairs):
    """Fashion-only scores from (gold, predicted) pairs: type accuracy on the real fashion videos, type accuracy
    when both gold and prediction are fashion (filter errors left out), macro-F1 over the 4 fashion types."""
    types = [c for c in CATS if c != "NOT_FASHION"]
    real = [(g, p) for g, p in pairs if g in types]
    both = [(g, p) for g, p in real if p in types]
    f1s = []
    for t in types:
        tp = sum(g == t and p == t for g, p in real)
        wrong = sum((g == t) != (p == t) for g, p in real)
        if any(g == t for g, _ in real):
            f1s.append(2 * tp / (2 * tp + wrong) if tp + wrong else 0.0)
    return {"type_accuracy_on_fashion": round(sum(g == p for g, p in real) / len(real), 4) if real else None,
            "type_accuracy_when_both_fashion": round(sum(g == p for g, p in both) / len(both), 4) if both else None,
            "n_both_fashion": len(both),
            "macro_f1_fashion_types": round(sum(f1s) / len(f1s), 4) if f1s else None}


def cmd_report(args):
    gold = gold_labels()
    recs = {(r["clip_id"], r["variant"]): r for path in [args.out, *args.extra]
            for r in load_jsonl(Path(path)) if r["status"] == "ok"}
    clips = sorted({c for c, v in recs if v == "single" and (c, "onecall") in recs and (c, "binary") in recs})
    clips = [c for c in clips if recs[(c, "binary")]["answers"]["is_fashion"]["choice"] == "NOT_FASHION"
             or (c, "fashion4") in recs]

    def ans(c, v, q):
        return recs[(c, v)]["answers"][q]

    def cost(c, *vs):
        rs = [recs[(c, v)] for v in vs if (c, v) in recs]
        return sum(r["cost_usd"] for r in rs), sum(r["latency_s"] for r in rs)

    routes = {}
    routes["1 call: 5 categories (D)"] = {c: (ans(c, "single", "video_type")["choice"], *cost(c, "single"))
                                         for c in clips}
    for t in args.thresholds:
        def thr(c, t=t):
            p = ans(c, "single", "video_type")["probabilities"]
            pick = "NOT_FASHION" if p["NOT_FASHION"] >= t else max(FASHION, key=lambda k: p[k])
            return (pick, *cost(c, "single"))
        routes[f"1 call: 5 cat, NOT_FASHION if p>={t}"] = {c: thr(c) for c in clips}

    def two(c):
        if ans(c, "binary", "is_fashion")["choice"] == "NOT_FASHION":
            return ("NOT_FASHION", *cost(c, "binary"))
        return (ans(c, "fashion4", "fashion_type")["choice"], *cost(c, "binary", "fashion4"))
    routes["2 calls: fashion? then 4 types"] = {c: two(c) for c in clips}

    def one2(c):
        if ans(c, "onecall", "is_fashion")["choice"] == "NOT_FASHION":
            return ("NOT_FASHION", *cost(c, "onecall"))
        return (ans(c, "onecall", "fashion_type")["choice"], *cost(c, "onecall"))
    routes["1 call, 2 questions (D2)"] = {c: one2(c) for c in clips}

    if all((c, "onecall_lean") in recs for c in clips):
        def lean(c):
            if ans(c, "onecall_lean", "is_fashion")["choice"] == "NOT_FASHION":
                return ("NOT_FASHION", *cost(c, "onecall_lean"))
            return (ans(c, "onecall_lean", "fashion_type")["choice"], *cost(c, "onecall_lean"))
        routes["1 call, 2 questions lean (D2-lean)"] = {c: lean(c) for c in clips}
        same = sum(routes["1 call, 2 questions lean (D2-lean)"][c][0] == routes["1 call, 2 questions (D2)"][c][0]
                   for c in clips)
        same_line = f"D2-lean gives the same answer as D2 on {same}/{len(clips)} clips"
        print(same_line)
    else:
        same_line = ""

    n = len(clips)
    if not n:
        print(f"no complete results in {args.out}: run `two_stage.py run` first")
        return
    gf =[c for c in clips if gold[c] != "NOT_FASHION"]
    header = [f"{n} clips ({len(gf)} fashion, {n - len(gf)} not) · gold = reviewed labels", "",
              f"{'route':38s} {'exact':>6s} {'macroF1':>8s} {'fash/not':>9s} {'type|fash':>10s} "
              f"{'$/video':>9s} {'s/video':>8s}  vs D: +fixed / -broke"]
    print("\n".join(header))
    rows = []
    base = routes["1 call: 5 categories (D)"]
    for name, r in routes.items():
        pairs = [(gold[c], r[c][0]) for c in clips]
        exact = sum(g == p for g, p in pairs) / n
        fash = sum((g == "NOT_FASHION") == (p == "NOT_FASHION") for g, p in pairs) / n
        type_f = sum(gold[c] == r[c][0] for c in gf) / len(gf)
        fixed = sum(r[c][0] == gold[c] != base[c][0] for c in clips)
        broke = sum(base[c][0] == gold[c] != r[c][0] for c in clips)
        line = (f"{name:38s} {exact:6.1%} {macro_f1(pairs):8.2f} {fash:9.1%} {type_f:10.1%} "
                f"{sum(r[c][1] for c in clips) / n:9.5f} {sum(r[c][2] for c in clips) / n:8.1f}  +{fixed} / -{broke}")
        print(line)
        pos, neg = [c for c in clips if gold[c] != "NOT_FASHION"], [c for c in clips if gold[c] == "NOT_FASHION"]
        rows.append((name, line, {
            "accuracy": round(exact, 4), "macro_f1": round(macro_f1(pairs), 4), "fashion_vs_not_accuracy": round(fash, 4),
            "cost_per_video_positive_usd": round(sum(r[c][1] for c in pos) / len(pos), 6),
            "cost_per_video_negative_usd": round(sum(r[c][1] for c in neg) / len(neg), 6),
            "mean_latency_s": round(sum(r[c][2] for c in clips) / n, 2), "clips": n,
            "fixed_vs_D": fixed, "broke_vs_D": broke, **fashion_only(pairs)}))
    print("\nexact = all 5 categories · type|fash = right category on the gold-fashion clips · "
          "2-call cost/time = both calls when the first says FASHION (time = calls one after the other)")
    print("+fixed / -broke: clips this route gets right and D wrong / D right and this route wrong. "
          "If both are small, the difference is noise.")
    write_summaries(args, header, rows, same_line)


def route_variants(name):
    """Which variants a report route is built from."""
    if name.startswith("1 call: 5"):
        return {"single"}
    if name.startswith("2 calls"):
        return {"binary", "fashion4"}
    return {"onecall_lean"} if "lean" in name else {"onecall"}


def write_summaries(args, header, rows, same_line):
    """experiments/<name>/summary.json for every result file that has a frozen.json: the report rows of the
    routes built from that file's variants (+ D as the baseline). This is what bench/mlflow_view.py reads.
    Keys written by hand (e.g. a test-split check) are kept."""
    utc = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec="seconds")
    for path in [Path(args.out), *map(Path, args.extra)]:
        folder = EXPERIMENTS / path.stem
        if not path.exists() or not (folder / "frozen.json").exists():
            continue
        recs = [r for r in load_jsonl(path) if r["status"] == "ok"]
        variants = {r["variant"] for r in recs}
        mine = [(name, line, m) for name, line, m in rows
                if route_variants(name) <= variants or name == "1 call: 5 categories (D)"]
        own = [line for _, line, _ in mine]
        ids = sorted({r["clip_id"] for r in recs})
        st = path.stat()
        target = folder / "summary.json"
        summary = json.loads(target.read_text()) if target.exists() else {}
        summary.setdefault("experiment", path.stem)
        summary.setdefault("what", "two_stage.py variants " + ", ".join(sorted(variants)) + " on labelled dev+pool clips")
        summary.setdefault("script", f"pool_mining/two_stage.py run --variants {' '.join(sorted(variants))} "
                                     f"--out {path.relative_to(ROOT)}")
        summary["run_utc"] = summary.get("run_utc") or [utc(getattr(st, "st_birthtime", st.st_mtime)), utc(st.st_mtime)]
        summary["data"] = {**summary.get("data", {}), "clips": len(ids),
                           "gold": "reviewed labels (labelling_checker/labels_checked)",
                           "clip_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
        summary["results_table"] = ([same_line] if same_line and "onecall_lean" in variants else []) + header + own
        summary["route_metrics"] = {name: m for name, _, m in mine}   # read by bench/matrix.py
        summary["cost_usd"] = round(sum(r.get("cost_usd", 0) for r in recs), 2)
        summary["raw_answers"] = f"{path.relative_to(ROOT)} (local only)"
        target.write_text(json.dumps(summary, indent=1))
        print(f"-> {target.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=ROOT / "pool_mining" / "out" / "two_stage.jsonl")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--use-splits", nargs="+", default=["dev", "pool"], help="never 'test' (frozen)")
    r.add_argument("--splits", help="splits_v2.csv (default: read from origin/vass/testing)")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=list(VARIANTS))
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("report", parents=[common])
    s.add_argument("--thresholds", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    s.add_argument("--extra", nargs="*", default=[ROOT / "pool_mining" / "out" / "two_stage_lean.jsonl"],
                   help="more result files with other variants (missing files are skipped)")
    args = ap.parse_args()
    if args.cmd == "run":
        assert "test" not in args.use_splits, "the test split is frozen: don't tune on it"
        cmd_run(args)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
