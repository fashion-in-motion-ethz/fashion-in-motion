"""Confidence threshold as a cost / accuracy front: one-page PDF (plot + table + reproducibility footer).

A video is kept when the answer's confidence is at least the threshold; rejected videos are paid for but not used,
so the cost per kept video is the cost per processed video divided by the share kept.
Reads only saved results (no API call):

    python -m bench.threshold_front --out ~/outbox/2026-12-04-threshold-front/threshold_front.pdf
"""
import argparse
import csv
import json
import statistics
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from bench.prices import cost_usd  # noqa: E402
from bench.result import REPO  # noqa: E402

EXP = Path("bench/experiments/2026-12-04_test_prompt-fixes-test")
CONFIG = "gemini_decision_fixes"
# variant in prompt_fixes_per_clip.csv -> (name on the page, questions in the request that the variant needs)
SERIES = {
    "F4": ("Two-step prompt", ("subject", "fashion_type_fixed")),
    "F0": ("Official prompt", ("video_type",)),
}
PLOT_THRESHOLDS = [0.0] + [round(0.5 + 0.05 * i, 2) for i in range(10)]
TABLE_THRESHOLDS = [0.0, 0.6, 0.7, 0.8, 0.9]
# labelled points: threshold -> (x, y offset in points, alignment), placed so that labels do not collide
LABELS = {"F4": {0.0: (8, -2, "left"), 0.6: (8, -6, "left"), 0.7: (8, -12, "left"), 0.8: (0, 12, "center"),
                 0.9: (6, -12, "left")},
          "F0": {0.0: (8, -10, "left"), 0.7: (8, -12, "left"), 0.9: (8, -12, "left")}}

# Chart chrome (light surface) and categorical slots 1-2, checked with the dataviz palette validator.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"F4": "#257de0", "F0": "#f47230"}


def text_len(x):
    """Characters of every string in a frozen question (instructions, criteria, ...)."""
    if isinstance(x, str):
        return len(x)
    if isinstance(x, dict):
        return sum(text_len(v) for v in x.values())
    if isinstance(x, list):
        return sum(text_len(v) for v in x)
    return 0


def cost_per_video(exp):
    """Estimated USD per processed video for each series, from the measured tokens of the run.
    Media tokens are the measured means; the measured text tokens of the six-question request are split over the
    questions by character count, and a series pays only for the questions it needs."""
    questions = json.loads((exp / CONFIG / "frozen.json").read_text())["frozen"]["questions"]
    reqs = [json.loads(line) for line in (exp / CONFIG / "score.jsonl").open()]
    by_mod = {m: statistics.mean(next((x["tokens"] for x in r["usage"]["input_tokens_by_modality"]
                                       if x["modality"] == m), 0) for r in reqs) for m in ("text", "image", "audio")}
    chars = {q: text_len(v) for q, v in questions.items()}
    text_tokens = {q: by_mod["text"] * c / sum(chars.values()) for q, c in chars.items()}
    when = reqs[0]["started"]
    out = {}
    for v, (_, qs) in SERIES.items():
        tokens = by_mod["image"] + by_mod["audio"] + sum(text_tokens[q] for q in qs)
        out[v] = {"usd": cost_usd({"model": "gemini-decision-1", "input_tokens": tokens}, when),
                  "text_tokens": sum(text_tokens[q] for q in qs)}
    meta = {"image": by_mod["image"], "audio": by_mod["audio"], "clips": len(reqs),
            "first": min(r["started_utc"] for r in reqs)[:10], "model": reqs[0]["usage"]["model"]}
    return out, meta


def front(rows, v, usd, thresholds):
    """One point per threshold: share kept, accuracy on kept, wrong per 1,000 kept, USD per 1,000 kept."""
    pts = []
    for t in thresholds:
        kept = [r for r in rows if float(r[f"{v}_confidence"]) >= t]
        acc = sum(r[v] == r["label"] for r in kept) / len(kept)
        share = len(kept) / len(rows)
        pts.append({"t": t, "kept": share, "acc": acc, "wrong": 1000 * (1 - acc), "usd_kept": 1000 * usd / share})
    return pts


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def tlabel(t):
    return "none" if t == 0 else f"{t:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="PDF path")
    ap.add_argument("--preview", type=Path, help="also write a PNG of the page here")
    args = ap.parse_args()

    exp = REPO / EXP
    rows = list(csv.DictReader((exp / "prompt_fixes_per_clip.csv").open()))
    cost, meta = cost_per_video(exp)
    curves = {v: front(rows, v, cost[v]["usd"], PLOT_THRESHOLDS) for v in SERIES}
    table = front(rows, "F4", cost["F4"]["usd"], TABLE_THRESHOLDS)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.08, 0.955, "Confidence threshold: cost per kept video against accuracy", fontsize=14,
             fontweight="bold")
    fig.text(0.08, 0.935, f"Decisions API, test split ({len(rows)} clips). A video is kept when the confidence "
             "of its answer is at least the threshold.", fontsize=9, color=INK2)

    # ---- plot
    ax = fig.add_axes([0.10, 0.50, 0.84, 0.40])
    for v, (name, _) in SERIES.items():
        pts = curves[v]
        xs, ys = [p["usd_kept"] for p in pts], [p["acc"] for p in pts]
        ax.plot(xs, ys, color=COLORS[v], lw=1.5, solid_joinstyle="round", solid_capstyle="round", zorder=2,
                label=name)
        ax.plot(xs, ys, ls="none", marker="o", ms=6.5, mfc=COLORS[v], mec="white", mew=1.5, zorder=3)
        for p in pts:
            if p["t"] in LABELS[v]:
                dx, dy, ha = LABELS[v][p["t"]]
                ax.annotate(f"{tlabel(p['t'])} · {p['kept']:.0%} kept", (p["usd_kept"], p["acc"]),
                            xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK2, ha=ha,
                            va="center")
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", fontsize=9,
                    color=INK, ha="left", va="center", fontweight="bold")
    ax.set_xlabel("USD per 1,000 kept videos (estimated)")
    ax.set_ylabel("Accuracy on kept videos")
    ax.set_xlim(0.2, 0.84)
    ax.set_ylim(0.66, 1.008)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:.2f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(True, color=GRID, lw=0.75, ls="-", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.75)
    ax.tick_params(length=0, pad=6)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9, handlelength=1.8,
                    title="Point labels: threshold · share of videos kept", title_fontsize=8)
    leg.get_title().set_color(INK2)
    for h in leg.legend_handles:
        h.set_marker("o")
        h.set_markersize(6.5)
        h.set_markeredgecolor("white")

    # ---- table (two-step prompt)
    fig.text(0.08, 0.425, f"{SERIES['F4'][0]}, test split", fontsize=10, fontweight="bold")
    cols = [("Threshold", 0.08, "left"), ("Kept", 0.36, "right"), ("Accuracy on kept", 0.55, "right"),
            ("Wrong per 1,000 kept", 0.76, "right"), ("$ per 1,000 kept", 0.92, "right")]
    y0, dy = 0.395, 0.024
    for name, x, ha in cols:
        fig.text(x, y0, name, fontsize=9, color=INK2, ha=ha, parse_math=False)
    fig.add_artist(plt.Line2D([0.08, 0.92], [y0 - 0.008, y0 - 0.008], color=AXIS, lw=0.75))
    for i, p in enumerate(table):
        y = y0 - dy * (i + 1)
        vals = [tlabel(p["t"]), f"{p['kept']:.0%}", f"{p['acc']:.2f}", f"{p['wrong']:.0f}", f"{p['usd_kept']:.2f}"]
        for (_, x, ha), val in zip(cols, vals):
            fig.text(x, y, val, fontsize=9, ha=ha)
        fig.add_artist(plt.Line2D([0.08, 0.92], [y - 0.008, y - 0.008], color=GRID, lw=0.75))

    # ---- reproducibility
    data_commit = git("log", "-1", "--format=%h", "--", *(str(EXP / p) for p in
                      ("prompt_fixes_per_clip.csv", f"{CONFIG}/score.jsonl", f"{CONFIG}/frozen.json")))
    code_commit = git("log", "-1", "--format=%h", "--", "bench/threshold_front.py") or "uncommitted"
    dirty = " (with uncommitted changes)" if git("status", "--porcelain", "--", "bench/threshold_front.py") else ""
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    c4, c0 = cost["F4"], cost["F0"]
    paragraphs = [
        f"Data: {EXP}/ (prompt_fixes_per_clip.csv, {CONFIG}/score.jsonl, {CONFIG}/frozen.json), "
        f"commit {data_commit}. v3 test split, Inditex labels; requests sent {meta['first']}.",
        f"Model: {meta['model']} (Decisions API), config {CONFIG}, one run per clip. Official prompt = variant F0 "
        "(question video_type); two-step prompt = variant F4 (question subject, then fashion_type_fixed).",
        "Confidence = highest class probability; for the two-step, P(NOT_FASHION) = 1 - P(clothing) and "
        "P(type) = P(clothing) x P(type). Accuracy = correct / kept.",
        f"Cost per processed video = tokens x Decisions API input price (bench/prices.py). Tokens = measured mean "
        f"media ({meta['image']:.0f} image + {meta['audio']:.0f} audio) + question text, split from the measured "
        f"text total by character count (official {c0['text_tokens']:,.0f}, two-step {c4['text_tokens']:,.0f}): "
        f"${1000 * c0['usd']:.3f} and ${1000 * c4['usd']:.3f} per 1,000 processed. An estimate, not a separate run. "
        "$ per 1,000 kept = $ per 1,000 processed / share kept.",
        f"Made with: python -m bench.threshold_front (branch {branch}, commit {code_commit}{dirty}).",
    ]
    y = 0.215
    fig.text(0.08, y, "Reproducibility", fontsize=8, fontweight="bold")
    for para in paragraphs:
        y -= 0.006
        for line in textwrap.wrap(para, 128):
            y -= 0.0135
            fig.text(0.08, y, line, fontsize=7, color=INK2, parse_math=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    if args.preview:
        fig.savefig(args.preview, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
