"""The comparison table, from the saved results and the ground truth only (no API call).

    python -m bench.metrics --exp <experiment>
      -> prints the table, writes <experiment>/summary.csv
      -> per config: <experiment>/<config>/predictions.csv (one row per request) and confusion.csv (all runs)
      -> bench.report: benchmark.csv, benchmark_per_clip.csv, benchmark.html/.pdf, bench/experiments/INDEX.md
"""
import csv
import math
from pathlib import Path

import pandas as pd

from bench import experiments, prices, report, run
from bench.provenance import git_short, utc
from bench.run import config_names, load_config, read_jsonl
from bench.taxonomy import POSITIVE, VIDEO_TYPES

RESULTS = None   # folder of the experiment (set in main)

GARMENT_GT = Path(__file__).resolve().parent / "garments_gt.csv"   # optional: clip_id,garments ("dress|bag")
GROUPS = ("positive", "negative")


def macro_f1(y, p):
    scores = []
    for label in [t for t in VIDEO_TYPES if (y == t).any() or (p == t).any()]:
        tp = ((y == label) & (p == label)).sum()
        wrong = ((y != label) & (p == label)).sum() + ((y == label) & (p != label)).sum()
        scores.append(2 * tp / (2 * tp + wrong))
    return sum(scores) / len(scores)


def fashion_scores(y, p):
    """Fashion types vs NOT_FASHION: accuracy and F1 of the fashion class."""
    yb, pb = y.isin(POSITIVE), p.isin(POSITIVE)
    tp, wrong = (yb & pb).sum(), (yb != pb).sum()
    return (yb == pb).mean(), (2 * tp / (2 * tp + wrong) if tp + wrong else float("nan"))


def set_f1(gold, pred):
    gold, pred = set(gold), set(pred)
    if not gold and not pred:
        return 1.0
    return 2 * len(gold & pred) / (len(gold) + len(pred))


def spread(values):
    """mean (min-max) over runs, or the single value."""
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return "n/a"
    mean = sum(values) / len(values)
    return f"{mean:.2f}" if len(values) == 1 else f"{mean:.2f} ({min(values):.2f}-{max(values):.2f})"


def garment_gt():
    if not GARMENT_GT.exists():
        return None
    return {r["clip_id"]: [g for g in r["garments"].split("|") if g] for r in csv.DictReader(GARMENT_GT.open())}


def cost(rows):
    """USD per request, priced at the time the request was sent."""
    return pd.Series([prices.cost_usd(u, t) if u else float("nan") for u, t in zip(rows["usage"], rows["started"])],
                     index=rows.index)


def stamp_text(stamp):
    if not isinstance(stamp, dict) or not stamp.get("commit"):
        return "unknown"
    return stamp["commit"][:7] + (f"+dirty({stamp['diff_sha256'][:8]})" if stamp.get("dirty") else "")


def provenance(frames):
    """Which code produced these rows, and when (first and last request, UTC)."""
    rows = pd.concat([d for d in frames if not d.empty])
    stamps = sorted({stamp_text(g) for g in rows["git"]}) if "git" in rows else ["unknown"]
    return ", ".join(stamps), f"{utc(rows['started'].min())} .. {utc(rows['ended'].max())}"


def max_throughput(t, group):
    """Best concurrency level without errors in the latest session: (videos/h, video-seconds/h)."""
    t = t[t["group"] == group]
    if t.empty:
        return None
    t = t[t["session"] == t["session"].max()]
    best = None
    for _, lv in t.groupby("level"):
        if lv["error"].notna().any():
            continue
        elapsed = lv["ended"].max() - lv["started"].min()
        rate = (len(lv) / elapsed * 3600, lv["duration_s"].sum() / elapsed * 3600)
        best = rate if best is None or rate[0] > best[0] else best
    return best


def column(name, gt_garments):
    cfg = load_config(name)
    s = pd.DataFrame(read_jsonl(RESULTS / name / "score.jsonl"))
    t = pd.DataFrame(read_jsonl(RESULTS / name / "throughput.jsonl"))
    col = {"Model approach": cfg.APPROACH}
    if s.empty and t.empty:
        return col
    col["Clips scored"] = f"{s['clip_id'].nunique()}" if not s.empty else "0"
    col["Results produced by (git)"], col["Results requests (UTC)"] = provenance([s, t])

    acc, mf1, bin_acc, bin_f1, tax = [], [], [], [], []
    if not s.empty:
        billed = s[s["usage"].map(bool)]                          # every answered request was paid, even if unusable
        s = s.drop_duplicates(["run", "clip_id"], keep="last")   # a retried request replaces its error
        s["cost_usd"] = cost(s)
        for key in ("input_tokens", "output_tokens", "thoughts_token_count", "cached_content_token_count",
                    "tool_use_prompt_token_count", "video_minutes"):
            s[key] = s["usage"].map(lambda u, k=key: u.get(k) if u else None)
        out = s.drop(columns=["raw", "usage", "request"], errors="ignore").dropna(axis=1, how="all")
        if "git" in out:
            out["git"] = out["git"].map(stamp_text)
        out.to_csv(RESULTS / name / "predictions.csv", index=False)   # full request/response stay in score.jsonl
        confusion = pd.crosstab(s["category"], s["video_type"].fillna("ERROR")).reindex(
            index=VIDEO_TYPES, columns=VIDEO_TYPES + ["ERROR"], fill_value=0)
        confusion.to_csv(RESULTS / name / "confusion.csv")
        for _, run in s.groupby("run"):
            y, p = run["category"], run["video_type"].fillna("ERROR")
            acc.append((y == p).mean())
            mf1.append(macro_f1(y, p))
            a, f1 = fashion_scores(y, p)
            bin_acc.append(a)
            bin_f1.append(f1)
            if gt_garments is not None:
                pos = run[run["positive"] & run["clip_id"].isin(gt_garments)]
                tax.append(sum(set_f1(gt_garments[c], g) for c, g in zip(pos["clip_id"], pos["garments"]))
                           / len(pos) if len(pos) else float("nan"))
        col["Failed requests (score)"] = f"{s['error'].notna().sum()} / {len(s)}"
        col["Unusable answers (score)"] = f"{s['invalid'].notna().sum() if 'invalid' in s else 0} / {len(s)}"

    priced = billed if not s.empty else t[t["usage"].map(bool)]
    spent = sum(cost(d[d["usage"].map(bool)]).sum() for d in (s if s.empty else billed, t) if not d.empty)
    col["Total spent so far, score + throughput (USD)"] = f"{spent:.2f}"
    for group in GROUPS:
        g = priced[priced["positive"] == (group == "positive")]
        per_video = cost(g).mean() if len(g) else float("nan")
        best = max_throughput(t, group) if not t.empty else None
        col[f"Throughput {group} (videos/h)"] = f"{best[0]:,.0f}" if best else "n/a"
        col[f"Throughput {group} (video-s/h)"] = f"{best[1]:,.0f}" if best else "n/a"
        col[f"Cost/hour at max throughput, {group} (USD)"] = (
            f"{best[0] * per_video:,.2f}" if best and not math.isnan(per_video) else "n/a")
        col[f"Cost per video, {group} (USD)"] = "n/a" if math.isnan(per_video) else f"{per_video:.4f}"
    if not s.empty:
        ok = s[s["error"].isna()]
        col["Mean latency per video (s)"] = f"{ok['latency_s'].mean():.1f}" if len(ok) else "n/a"
    col["Video type accuracy"] = spread(acc)
    col["Video type macro-F1"] = spread(mf1)
    col["Fashion vs not: accuracy"] = spread(bin_acc)
    col["Fashion vs not: F1 (fashion)"] = spread(bin_f1)
    if getattr(cfg, "TASK", "combined") == "classify":
        col["Taxonomy F1 (garments, positives)"] = "n/a (not asked)"
    else:
        col["Taxonomy F1 (garments, positives)"] = spread(tax) if gt_garments is not None else "n/a (no garment GT)"
    return col


def main():
    import argparse
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment id or short name (see bench/experiments/INDEX.md)")
    RESULTS = run.use_experiment(experiments.resolve(ap.parse_args().exp)[0])
    gt_garments = garment_gt()
    cols = {}
    for name in config_names():
        if not (RESULTS / name).is_dir():   # not run in this experiment
            continue
        cfg = load_config(name)
        cols[f"{cfg.ALIAS}: {name}"] = column(name, gt_garments)
    for c in cols.values():   # the table itself: when and from which code
        c["Table generated (UTC)"], c["Table generated by (git)"] = utc(), git_short()
    rows = ["Model approach", "Clips scored"]
    for kind in ("Throughput {} (videos/h)", "Throughput {} (video-s/h)",
                 "Cost/hour at max throughput, {} (USD)", "Cost per video, {} (USD)"):
        rows += [kind.format(g) for g in GROUPS]
    rows += ["Mean latency per video (s)", "Video type accuracy", "Video type macro-F1",
             "Fashion vs not: accuracy", "Fashion vs not: F1 (fashion)", "Taxonomy F1 (garments, positives)",
             "Failed requests (score)", "Unusable answers (score)", "Total spent so far, score + throughput (USD)",
             "Results produced by (git)", "Results requests (UTC)", "Table generated (UTC)", "Table generated by (git)"]
    table = pd.DataFrame(cols).reindex(rows).fillna("n/a")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(table.to_string())
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "summary.csv")
    print(f"-> {RESULTS / 'summary.csv'}")
    _, pdf = report.build(RESULTS)
    print(f"-> {RESULTS}/benchmark.csv, benchmark_per_clip.csv, benchmark.html"
          + (", benchmark.pdf" if pdf else " (no Chrome/Chromium found: no PDF)"))
    print(f"-> {experiments.INDEX}")


if __name__ == "__main__":
    main()
