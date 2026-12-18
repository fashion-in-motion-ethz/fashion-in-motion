"""Cost / accuracy chart of every configuration of a sweep experiment, with confidence-threshold points.
Offline: reads saved results only, no API call.

    python -m bench.pareto_plot --exp pareto-test --out ~/outbox/<folder>/pareto_test.pdf

One point per configuration: measured USD per 1,000 videos against video type accuracy on all clips.
Threshold points (configurations that return a probability per class, i.e. the Decisions API): a video is kept
when the confidence of its answer (highest class probability) is at least tau; rejected videos were paid for
and give no answer, so the cost is USD per 1,000 KEPT videos = cost per processed video / share kept, and the
accuracy is the accuracy on kept videos.
--also prompt-fixes-test adds the prompt-fixes experiment of the same split (variants F0-F5, one six-question
call; off by default): their cost is an estimate (measured media tokens + the text tokens of the questions the variant needs).
Writes the PDF, a PNG next to it, and pareto_points.csv (every point of the chart) in the experiment folder.
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator  # noqa: E402

from bench import experiments, report  # noqa: E402
from bench.prices import cost_usd  # noqa: E402
from bench.run import all_configs  # noqa: E402
from bench.taxonomy import VIDEO_TYPES  # noqa: E402

TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]
MIN_KEPT = 0.25   # threshold points that keep less than this share of the videos are not drawn
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# family -> (legend, colour, marker): categorical slots 1-4 of the dataviz palette, in fixed order, + a shape each
FAMILY = {
    "DO": ("Decisions API, official or short question (D, L, F0–F2, F5)", "#257de0", "o"),
    "DT": ("Decisions API, two-step prompt (T, R, F3, F4)", "#f47230", "s"),
    "GS": ("Gemini 3.8 Flash, static (B, SO, SF)", "#00b894", "^"),
    "GA": ("Gemini 3.8 Flash, agentic (A, AO, AF)", "#f2a600", "D"),
}
FIX_QUESTIONS = {"F0": ["video_type"], "F1": ["fix_1_2"], "F2": ["fix_1_5"], "F3": ["subject", "fashion_type"],
                 "F4": ["subject", "fashion_type_fixed"], "F5": ["video_type", "fix_1_5"]}


def family(alias):
    if alias[0] in "DL":
        return "DO"
    if alias[0] in "TRF":
        return "DT"
    return "GA" if alias[0] == "A" else "GS"


def probabilities(row):
    """{class: probability} of a Decisions API answer, or None when the configuration has no probabilities."""
    raw = row.get("raw")
    if not isinstance(raw, dict):
        return None
    if "derived" in raw:
        return raw["derived"]["probabilities"]
    answer = (raw.get("answers") or {}).get("video_type")
    return answer.get("probabilities") if isinstance(answer, dict) else None


def threshold_points(base, clips):
    """clips: [(correct, confidence)]. One point per tau that rejects at least one video."""
    out = []
    for tau in TAUS:
        kept = [c for c, conf in clips if conf >= tau]
        share = len(kept) / len(clips)
        if share < MIN_KEPT or len(kept) == len(clips):
            continue
        out.append({**base, "tau": tau, "kept": round(share, 3), "accuracy": round(sum(kept) / len(kept), 4),
                    "usd_per_1000": round(base["usd_per_1000"] / share, 4)})
    return out


def sweep_points(path, split):
    configs, points = all_configs(), []
    for name, rows in report.config_rows(path, split).items():
        if name not in configs:
            continue
        alias = configs[name].ALIAS
        usd = 1000 * st.mean(report.row_cost(r)
                             for r in rows if r.get("usage"))
        correct = [r.get("video_type") == r["category"] for r in rows]
        base = {"alias": alias, "family": family(alias), "source": path.name, "clips": len(rows), "tau": "",
                "kept": 1.0, "accuracy": round(sum(correct) / len(rows), 4), "usd_per_1000": round(usd, 4),
                "cost": "measured", "settings": configs[name].APPROACH.split("; video type")[0]}
        points.append(base)
        probs = [probabilities(r) for r in rows]
        if all(probs):
            points += threshold_points(base, [(c, max(p.values())) for c, p in zip(correct, probs)])
    return points


def text_len(x):
    if isinstance(x, str):
        return len(x)
    return sum(text_len(v) for v in (x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) else 0


def fixes_points(path):
    """F0-F5 of the prompt-fixes experiment: answers scored offline from one six-question call per clip."""
    cfg = path / "gemini_decision_fixes"
    per_clip = path / "prompt_fixes_per_clip.csv"
    if not per_clip.exists():
        return []
    questions = json.loads((cfg / "frozen.json").read_text())["frozen"]["questions"]
    reqs = [json.loads(line) for line in (cfg / "score.jsonl").open()]
    mod = {m: st.mean(next((x["tokens"] for x in r["usage"]["input_tokens_by_modality"] if x["modality"] == m), 0)
                      for r in reqs) for m in ("text", "image", "audio")}
    chars = {q: text_len(v) for q, v in questions.items()}
    rows, points = list(csv.DictReader(per_clip.open())), []
    for v, qs in FIX_QUESTIONS.items():
        tokens = mod["image"] + mod["audio"] + mod["text"] * sum(chars[q] for q in qs) / sum(chars.values())
        usd = 1000 * cost_usd({"model": "gemini-decision-1", "input_tokens": tokens}, reqs[0]["started"])
        correct = [r[v] == r["label"] for r in rows]
        base = {"alias": v, "family": "DT" if v in ("F3", "F4") else "DO", "source": path.name, "clips": len(rows),
                "tau": "", "kept": 1.0, "accuracy": round(sum(correct) / len(rows), 4), "usd_per_1000": round(usd, 4),
                "cost": "estimated", "settings": "prompt-fixes run, questions " + " + ".join(qs)}
        points.append(base)
        points += threshold_points(base, [(c, float(r[f"{v}_confidence"])) for c, r in zip(correct, rows)])
    return points


def mark_front(points, key):
    for p in points:
        p[key] = not any(q is not p and q["usd_per_1000"] <= p["usd_per_1000"] and q["accuracy"] >= p["accuracy"]
                         and (q["usd_per_1000"] < p["usd_per_1000"] or q["accuracy"] > p["accuracy"])
                         for q in points)


def step_line(ax, pts, xmax, **kw):
    pts = sorted(pts, key=lambda p: p["usd_per_1000"])
    xs, ys = [], []
    for i, p in enumerate(pts):
        if i:
            xs.append(p["usd_per_1000"])
            ys.append(pts[i - 1]["accuracy"])
        xs.append(p["usd_per_1000"])
        ys.append(p["accuracy"])
    ax.plot(xs + [xmax], ys + [ys[-1]], **kw)


def place_labels(ax, fig, items, obstacles=()):
    """Label placement in pixel space. items: (x, y, text, bold); bold ones first, then the most crowded points.
    Each label takes the nearest free spot around its marker, preferring one where no other marker is closer.
    No joining lines. obstacles: other (x, y) to keep clear."""
    import math
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = lambda x, y: tuple(ax.transData.transform((x, y)))
    scale = fig.dpi / 72
    marks = [px(x, y) for x, y, *_ in items] + [px(x, y) for x, y in obstacles]
    solid = [(a - 6 * scale, b - 6 * scale, a + 6 * scale, b + 6 * scale) for a, b in marks[:len(items)]]
    solid += [(a - 3 * scale, b - 3 * scale, a + 3 * scale, b + 3 * scale) for a, b in marks[len(items):]]
    boxes, lines = [], []
    frame = ax.get_window_extent(renderer)
    hit = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    def near_segment(m, a, b):   # distance from point m to the segment a-b
        length2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 or 1
        t = max(0, min(1, ((m[0] - a[0]) * (b[0] - a[0]) + (m[1] - a[1]) * (b[1] - a[1])) / length2))
        return math.hypot(m[0] - a[0] - t * (b[0] - a[0]), m[1] - a[1] - t * (b[1] - a[1]))

    def crosses(a, b, c, d):
        side = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0

    def through(a, b, box):   # the segment a-b passes over the box
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 2))
        return any(box[0] < a[0] + (b[0] - a[0]) * k / n < box[2] and box[1] < a[1] + (b[1] - a[1]) * k / n < box[3]
                   for k in range(n + 1))

    crowd = lambda m: sum(math.hypot(m[0] - o[0], m[1] - o[1]) < 45 * scale for o in marks)
    order = sorted(range(len(items)), key=lambda i: (not items[i][3], -crowd(marks[i])))
    for i in order:
        x, y, text, bold = items[i]
        own = marks[i]
        style = {"fontsize": 9.5 if bold else 8.5, "fontweight": "bold" if bold else "normal",
                 "color": INK if bold else INK2}
        probe = ax.text(0, 0, text, transform=None, **style)
        e = probe.get_window_extent(renderer)
        probe.remove()
        w, h = e.width / 2 + 2.5 * scale, e.height / 2 + 2 * scale
        best = None
        for gap in (5.5 * scale, 4 * scale, 2.5 * scale):   # room kept between a joining line and the other markers
            for r in (11, 15, 20, 26, 33, 41, 50, 60, 72, 86, 100, 118, 140):
                for k in range(36):
                    ang = 2 * math.pi * k / 36
                    # the label box touches the circle of radius r around the marker
                    cx = own[0] + math.cos(ang) * (r * scale + w * abs(math.cos(ang)))
                    cy = own[1] + math.sin(ang) * (r * scale + h * abs(math.sin(ang)))
                    box = (cx - w, cy - h, cx + w, cy + h)
                    if box[0] < frame.x0 + 2 or box[2] > frame.x1 - 2 or box[1] < frame.y0 + 2:
                        continue   # stay inside the axes, clear of the tick labels
                    if any(hit(box, t) for t in solid) or any(hit(box, t) for t in boxes):
                        continue
                    if any(through(a, b, box) for a, b in lines):
                        continue
                    end = (min(max(own[0], box[0]), box[2]), min(max(own[1], box[1]), box[3]))
                    mine = math.hypot(end[0] - own[0], end[1] - own[1])
                    other = min((math.hypot(min(max(m[0], box[0]), box[2]) - m[0], min(max(m[1], box[1]), box[3]) - m[1])
                                 for m in marks if m != own), default=1e9)
                    lead = False   # no joining lines: the name alone, as near its marker as there is room
                    if lead:
                        if any(math.hypot(m[0] - own[0], m[1] - own[1]) > gap * 1.3 and near_segment(m, own, end) < gap
                               for m in marks):
                            continue
                        if any(through(own, end, t) for t in boxes) or any(crosses(own, end, a, b) for a, b in lines):
                            continue
                    cost = r + (3 if k % 9 else 0) + (12 if other < mine * 1.1 else 0)
                    if best is None or cost < best[0]:
                        best = (cost, cx, cy, box, end, lead)
                if best:
                    break
            if best:
                break
        if best is None:
            raise SystemExit(f"no room for the label {text!r}")
        _, cx, cy, box, end, lead = best
        boxes.append(box)
        ax.annotate(text, (x, y), xytext=((cx - own[0]) / scale, (cy - own[1]) / scale), textcoords="offset points",
                    ha="center", va="center", zorder=7, **style,
                    bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85})
        if lead:
            lines.append((own, end))
            ax.annotate("", (x, y), xytext=((end[0] - own[0]) / scale, (end[1] - own[1]) / scale),
                        textcoords="offset points", zorder=4.5,
                        arrowprops={"arrowstyle": "-", "color": INK, "lw": 1.1, "shrinkA": 0, "shrinkB": 0})


def legend_column(fig, n, split):
    """Right column: how to read the chart, every marker and line, and every experiment name, one per line."""
    lg = fig.add_axes([0.672, 0.015, 0.323, 0.97])
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.axis("off")
    blue, orange, green, yellow = (FAMILY[k][1] for k in ("DO", "DT", "GS", "GA"))
    y = [0.985]
    step, size = 0.0142, 8.3
    TEXT, CODE = 0.105, 0.215

    def head(text):
        y[0] -= 0.004
        lg.plot([0, 1], [y[0] + 0.004, y[0] + 0.004], color=GRID, lw=0.9)
        y[0] -= 0.012
        lg.text(0, y[0], text, fontsize=10, fontweight="bold", va="center")
        y[0] -= step * 1.25

    def row(text, code=None, draw=None, x=None):
        if draw:
            draw(0.045, y[0])
        if code:
            lg.text(0, y[0], code, fontsize=size, fontweight="bold", va="center")
        for line in text.split("\n"):
            lg.text(x if x is not None else TEXT if draw else CODE if code else 0, y[0], line, fontsize=size,
                    color=INK2, va="center")
            y[0] -= step
        y[0] -= 0.0015

    def grid(cells, cols=2):
        """Number codes: 'n  meaning' cells laid out in columns under the text column."""
        width = (1 - CODE) / cols
        for i in range(0, len(cells), cols):
            for j, (num, text) in enumerate(cells[i:i + cols]):
                lg.text(CODE + j * width, y[0], num, fontsize=size, fontweight="bold", va="center")
                lg.text(CODE + j * width + 0.045, y[0], text, fontsize=size, color=INK2, va="center")
            y[0] -= step
        y[0] -= 0.003

    mark = lambda **kw: (lambda x, yy: lg.plot(x, yy, ls="none", **kw))
    line = lambda **kw: (lambda x, yy: lg.plot([x - 0.04, x + 0.04], [yy, yy], **kw))

    def trail(x, yy):   # one sample per Decisions API family, on two lines
        for colour, m, dy in ((blue, "o", 0), (orange, "s", step)):
            lg.plot([x - 0.04, x + 0.04], [yy - dy, yy - dy], color=colour, lw=0.9, alpha=0.6)
            lg.plot([x - 0.04], [yy - dy], ls="none", marker=m, ms=7, mfc=colour, mec="white")
            lg.plot([x + 0.005, x + 0.04], [yy - dy, yy - dy], ls="none", marker=m, ms=4, mfc="white", mec=colour,
                    mew=0.9)

    def both(ms, **kw):   # the same sample in both Decisions API families: the style matters, not the colour
        def draw(x, yy):
            lg.plot(x - 0.022, yy, ls="none", marker="o", ms=ms, mfc=blue, **kw)
            lg.plot(x + 0.022, yy, ls="none", marker="s", ms=ms, mfc=orange, **kw)
        return draw

    lg.text(0, y[0], "Model and prompt", fontsize=10, fontweight="bold", va="center")
    y[0] -= step * 1.25
    row("Decisions API, one question", draw=mark(marker="o", ms=8, mfc=blue, mec="white"))
    row("Decisions API, two-step prompt (what is shown, then which fashion type)", draw=mark(marker="s", ms=8, mfc=orange, mec="white"))
    row("Gemini 3.8 Flash, static (one generation call)", draw=mark(marker="^", ms=8, mfc=green, mec="white"))
    row("Gemini 3.8 Flash, agentic (the model inspects the video with tools)", draw=mark(marker="D", ms=7, mfc=yellow, mec="white"))
    head("Pareto front")
    row("Large marker with a black outline, whatever its colour and shape: on the front.\nNo other configuration is both cheaper and more accurate.\nBold label = name, USD per 1,000 videos, accuracy", draw=both(9.5, mec=INK, mew=1.8))
    row("Front when every video gets an answer", draw=line(color=INK, lw=2))
    row("Front when low-confidence answers may be discarded", draw=line(color=INK, lw=1.2, ls=(0, (4, 3))))
    head("Confidence threshold τ (Decisions API only)")
    row("Small hollow markers on a thin line, in the colour and shape of their\nconfiguration: the same configuration when answers with confidence under τ are\ndiscarded, for τ = 0.5, 0.6, 0.7, 0.8, 0.9. Accuracy is then on the kept videos\nand cost is per kept video: discarded videos are still paid for.\nDrawn for the configurations that reach the dashed front, and for R1.\nGemini gives no confidence, so it has no threshold points", draw=trail)
    row("Small filled marker with a black outline, whatever its colour and shape:\na threshold point on the dashed front. Label = name, τ, share of videos kept", draw=both(6.5, mec=INK, mew=1.2))
    head("Names: Decisions API")
    row("official Inditex question, full clip", "D")
    row("official question, less video", "L1, L4–L9")
    row("short question, one line per category", "L2, L3, L10–L12")
    row("two-step prompt with the long rules", "T0–T9")
    row("two-step prompt, revised first question", "R0–R9")
    row("short two-step prompt, one line per option", "RS7")
    row("The number is the video that is sent:", x=CODE)
    grid([("0", "full clip (20 s, 1 frame/s, audio)"), ("1", "no audio"), ("4", "first 10 s"), ("5", "first 5 s"),
          ("6", "0.5 frame/s, no audio"), ("7", "0.25 frame/s, no audio"), ("8", "0.1 frame/s, no audio"),
          ("9", "0.5 frame/s, audio")])
    row("Short question: L2 as 0, L3 as 1, L10 first 10 s without audio,\nL11 as 7, L12 as 8", x=CODE)
    head("Names: Gemini 3.8 Flash")
    row("static / agentic, official prompt, default settings", "B, A")
    row("static, official / two-step prompt", "SO, SF")
    row("agentic, official / two-step prompt", "AO, AF")
    row("The number is the setting that is changed:", x=CODE)
    grid([("0", "default"), ("2", "thinking LOW"), ("3", "thinking HIGH"), ("4", "no audio"), ("5", "0.5 frame/s"),
          ("6", "0.25 frame/s"), ("7", "0.1 frame/s"), ("8", "first 10 s"), ("9", "first 5 s"),
          ("11", "resolution HIGH"), ("14", "short prompt"), ("16", "short prompt, thinking LOW"),
          ("24", "thinking LOW, no audio"), ("25", "24 + 0.5 frame/s"), ("26", "24 + 0.25 frame/s"),
          ("27", "25 + short prompt")], cols=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--also", default="", help="prompt-fixes experiment on the same split ('' = none)")
    ap.add_argument("--out", type=Path, required=True, help="PDF path (a PNG is written next to it)")
    args = ap.parse_args()
    path, info = experiments.resolve(args.exp)
    split = info["split"]
    points = sweep_points(path, split)
    other = experiments.find(args.also, split) if args.also else None
    if other:
        points += fixes_points(other)
    n = max(p["clips"] for p in points)
    points = [p for p in points if p["clips"] == n]
    plain = [p for p in points if p["tau"] == ""]
    mark_front(plain, "on_front")              # every video answered
    mark_front(points, "on_front_with_tau")    # threshold points allowed
    for p in points:
        p.setdefault("on_front", "")
    points.sort(key=lambda p: (p["usd_per_1000"], p["accuracy"]))
    report.write_csv(path / "pareto_points.csv", points)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(17, 11))
    ax = fig.add_axes([0.045, 0.08, 0.60, 0.80])
    xmax = max(p["usd_per_1000"] for p in points) * 1.35
    xmin = min(p["usd_per_1000"] for p in points) / 1.7
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    lo = min(p["accuracy"] for p in points)
    ax.set_ylim(int(lo * 50) / 50 - 0.01, 1.008)

    # threshold trails: thin line from each configuration through its tau points
    best = max((p for p in plain if p["on_front"]), key=lambda p: p["accuracy"])["alias"]
    shown = {p["alias"] for p in points if p["tau"] != "" and p["on_front_with_tau"]} | {best}
    drawn = []
    for base in plain:
        if base["alias"] not in shown:   # the other trails are only in pareto_points.csv
            continue
        trail = [base] + [p for p in points if p["alias"] == base["alias"] and p["tau"] != ""]
        if len(trail) > 1:
            colour = FAMILY[base["family"]][1]
            ax.plot([p["usd_per_1000"] for p in trail], [p["accuracy"] for p in trail], color=colour, lw=0.7,
                    alpha=0.35, zorder=2)
            ax.plot([p["usd_per_1000"] for p in trail[1:]], [p["accuracy"] for p in trail[1:]], ls="none",
                    marker=FAMILY[base["family"]][2], ms=4, mfc="white", mec=colour, mew=0.9, alpha=0.9, zorder=3)
            drawn += [(p["usd_per_1000"], p["accuracy"]) for p in trail[1:]]
    step_line(ax, [p for p in points if p["on_front_with_tau"]], xmax, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=4)
    step_line(ax, [p for p in plain if p["on_front"]], xmax, color=INK, lw=2, zorder=4)
    # Gemini: crowded on this scale. Small markers here; every name is in the zoom panel (lower right)
    gemini = [p for p in plain if p["family"] in ("GS", "GA")]
    named = lambda p: True
    for p in plain:
        _, colour, marker = FAMILY[p["family"]]
        estimated = p["cost"] == "estimated"
        if not named(p):
            ax.plot(p["usd_per_1000"], p["accuracy"], ls="none", marker=marker, ms=5.5, mfc=colour, mec="white",
                    mew=0.6, zorder=4)
            continue
        ax.plot(p["usd_per_1000"], p["accuracy"], ls="none", marker=marker, ms=10 if p["on_front"] else 7,
                mfc="white" if estimated else colour, mec=INK if p["on_front"] else (colour if estimated else "white"),
                mew=1.8 if p["on_front"] else 1.2, zorder=5)
    for p in points:   # threshold points on the dashed front: filled, small
        if p["tau"] != "" and p["on_front_with_tau"]:
            ax.plot(p["usd_per_1000"], p["accuracy"], ls="none", marker=FAMILY[p["family"]][2], ms=6,
                    mfc=FAMILY[p["family"]][1], mec=INK, mew=1.2, zorder=5)

    money = lambda x: f"${x:.2f}" if x < 1 else f"${x:.1f}".replace(".0", "")
    labels = []
    drawn += [(p["usd_per_1000"], p["accuracy"]) for p in plain if not named(p)]
    for p in plain:
        if not named(p):
            continue
        bold = p["on_front"]
        labels.append((p["usd_per_1000"], p["accuracy"],
                       f"{p['alias']}  {money(p['usd_per_1000'])} · {p['accuracy']:.2f}" if bold else p["alias"], bold))
    for p in points:
        if p["tau"] != "" and p["on_front_with_tau"]:
            labels.append((p["usd_per_1000"], p["accuracy"], f"{p['alias']} τ{p['tau']:g} · {p['kept']:.0%} kept", False))
    ax.set_xlabel("USD per 1,000 videos with an answer (log scale), measured from the tokens billed for each "
                  "configuration's own requests", labelpad=10, fontsize=10.5)
    ax.set_ylabel(f"Video type accuracy, 6 categories ({n} {split} clips)", labelpad=10, fontsize=10.5)
    ax.tick_params(labelsize=10)
    ticks = [t for t in (0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if xmin <= t <= xmax]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:g}"))
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(True, color=GRID, lw=0.75, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, pad=6)
    place_labels(ax, fig, labels, drawn)

    fig.text(0.045, 0.955, f"Cost vs accuracy on the {n} {split} clips: every configuration, with confidence thresholds",
             fontsize=15, fontweight="bold")
    half = 1.96 * (0.85 * 0.15 / n) ** 0.5
    fig.text(0.045, 0.928, f"Same {n} clips, Inditex labels (6 categories), 1 run each. 1 clip = {100 / n:.1f} points; "
             f"the 95% interval around 0.85 is about ±{100 * half:.0f} points, so small gaps are noise.",
             fontsize=9.5, color=INK2)

    legend_column(fig, n, split)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=130)
    print(f"{len(plain)} configurations, {len(points) - len(plain)} threshold points -> {args.out}")
    for p in points:
        if p["on_front_with_tau"]:
            print(f"  {p['alias']:5s} tau={p['tau'] or 'none':<5} kept {p['kept']:.0%}  acc {p['accuracy']:.3f}  "
                  f"${p['usd_per_1000']:.3f}{'  (front, all answered)' if p['on_front'] is True else ''}")


if __name__ == "__main__":
    main()
