"""Cost / accuracy chart where the marker itself says what the configuration is, so points need no name.

    python -m bench.pareto_plot_encoded --exp pareto-test --out ~/outbox/<folder>/pareto_test_encoded.pdf

Same points as bench.pareto_plot (it reads the same score.jsonl files, offline, no API call), other encoding:
  panel   model: Decisions API on the left, Gemini 3.8 Flash on the right (same accuracy axis)
  colour  prompt: official question, short question, two-step, two-step revised, short two-step
  shape   video that is sent: full clip, first 10 s, first 5 s, 0.5 / 0.25 / 0.1 frame per second
  fill    audio: filled = with audio, hollow = without
  ring    Gemini only: agentic processing; small letter: L / H thinking low / high, R resolution high
Only the configurations on the Pareto front and the default-settings references carry a name.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator  # noqa: E402

from bench import experiments  # noqa: E402
from bench.configs import gemini_decision_lean, gemini_lean  # noqa: E402
from bench.pareto_plot import AXIS, GRID, INK, INK2, mark_front, place_labels, step_line, sweep_points  # noqa: E402

# prompt -> (legend, colour). Hues of the dataviz palette; yellow is left out (too close to orange on a scatter)
PROMPT = {
    "official": ("Official Inditex question", "#257de0"),
    "short": ("Short question, one line per category", "#00b894"),
    "two_step": ("Two-step: what is shown, then which fashion type", "#f47230"),
    "two_step_v2": ("Two-step, revised first question", "#6a4ce2"),
    "two_step_short": ("Short two-step, one line per option", "#ee7fac"),
}
# frames that are sent -> (legend, marker, marker size factor)
FRAMES = {
    "full": ("Full clip: 20 s, 1 frame per second", "o", 1.0),
    "10s": ("First 10 s", "^", 1.05),
    "5s": ("First 5 s", "v", 1.05),
    "0.5": ("20 s at 0.5 frame per second", "D", 0.85),
    "0.25": ("20 s at 0.25 frame per second", "p", 1.1),
    "0.1": ("20 s at 0.1 frame per second", "*", 1.45),
}
NAMED = ("D", "T0", "R0", "B", "SF0", "A", "AF0")   # default-settings references, named besides the front


def spec(alias):
    """What a configuration is: model panel, prompt, frames, audio, agentic, letter for the other Gemini settings."""
    out = {"gemini": False, "prompt": "official", "frames": "full", "audio": True, "agentic": False, "tag": ""}
    if alias in ("D", "B", "A"):
        out.update(gemini=alias != "D", agentic=alias == "A")
        return out
    if alias in gemini_decision_lean.VARIANTS:
        task, media = gemini_decision_lean.VARIANTS[alias]
        fps = 1 / media["speed"] if media.get("speed") else None
    else:
        v = gemini_lean.VARIANTS[alias]
        task, media, fps = v["task"], v.get("media") or {}, v.get("fps")
        out.update(gemini=True, agentic=v["processing"] == "AGENTIC",
                   tag={"LOW": "L", "HIGH": "H"}.get(v.get("thinking"), "") + ("R" if v.get("resolution") else ""))
    out.update(prompt={"classify": "official"}.get(task, task), audio=media.get("audio", True),
               frames=f"{media['seconds']}s" if media.get("seconds") else f"{fps:g}" if fps else "full")
    return out


def draw(ax, x, y, s, size=7.5, **kw):
    colour = PROMPT[s["prompt"]][1]
    _, marker, k = FRAMES[s["frames"]]
    ax.plot(x, y, ls="none", marker=marker, ms=size * k, mfc=colour if s["audio"] else "white", mec=colour,
            mew=1.5, zorder=5, **kw)
    if s["agentic"]:
        ax.plot(x, y, ls="none", marker="o", ms=size * 1.9, mfc="none", mec=INK, mew=0.9, zorder=5, **kw)


def style(ax, ticks):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:g}"))
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}"))
    ax.grid(True, color=GRID, lw=0.75, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, pad=6, labelsize=10)


def legend(fig, box):
    ax = fig.add_axes(box)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    y = [0.985]
    grey = {"prompt": "official", "frames": "full", "audio": True, "agentic": False}
    grey_colour = "#8a8a8a"

    def head(text):
        y[0] -= 0.012
        ax.text(0, y[0], text, fontsize=11, fontweight="bold", va="center")
        y[0] -= 0.027

    def row(text, sample=None, **kw):
        if sample:
            sample(0.045, y[0])
        ax.text(0.11, y[0], text, fontsize=8.8, color=INK2, va="center", **kw)
        y[0] -= 0.0215

    def rule():
        y[0] -= 0.004
        ax.plot([0, 1], [y[0], y[0]], color=GRID, lw=1)
        y[0] -= 0.016

    def mark(marker, k=1.0, fill=True, colour=grey_colour, ring=False):
        def f(x, yy):
            ax.plot(x, yy, ls="none", marker=marker, ms=7.5 * k, mfc=colour if fill else "white", mec=colour, mew=1.5)
            if ring:
                ax.plot(x, yy, ls="none", marker="o", ms=14, mfc="none", mec=INK, mew=0.9)
        return f

    head("Colour = prompt")
    for name, colour in PROMPT.values():
        row(name, mark("o", colour=colour))
    row("(the last two: Decisions API only)")
    rule()
    head("Shape = video that is sent")
    for name, marker, k in FRAMES.values():
        row(name, mark(marker, k))
    rule()
    head("Fill = audio")
    row("Filled: with audio", mark("o"))
    row("Hollow: without audio", mark("o", fill=False))
    rule()
    head("Gemini 3.8 Flash only")
    row("Ring: agentic (the model inspects the video itself)", mark("o", ring=True))
    row("No ring: static (one generation call)", mark("o"))
    row("Letter: L / H = thinking low / high, R = resolution",
        lambda x, yy: ax.text(x, yy, "L H R", fontsize=7.5, fontweight="bold", color=INK, ha="center", va="center"))
    row("high. No letter: default thinking and resolution")
    rule()
    head("Pareto front")
    row("Large marker with name, USD per 1,000 videos, accuracy:", mark("o", 1.55))
    row("no configuration is both cheaper and more accurate")
    row("Front when every video gets an answer",
        lambda x, yy: ax.plot([0.005, 0.085], [yy, yy], color=INK, lw=2))
    row("Front when unsure answers may be discarded",
        lambda x, yy: ax.plot([0.005, 0.085], [yy, yy], color=INK, lw=1.2, ls=(0, (4, 3))))
    rule()
    head("Confidence threshold τ (Decisions API only)")

    def trail(x, yy):
        ax.plot([0.005, 0.045, 0.085], [yy] * 3, color=grey_colour, lw=0.8, marker="o", ms=3.2, mfc=grey_colour,
                mec=grey_colour)
    row("Dots on a thin line: the same configuration when", trail)
    row("answers with confidence under τ = 0.5 … 0.9 are")
    row("discarded. Accuracy is on the kept videos; cost is per")
    row("kept video, because the discarded ones are paid too.")
    row("Gemini gives no confidence, so it has no such points.")
    rule()
    row("Small names (D, T0, R0, B, SF0, A, AF0): each prompt on the")
    row("full clip with default settings.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", type=Path, required=True, help="PDF path (a PNG is written next to it)")
    args = ap.parse_args()
    path, info = experiments.resolve(args.exp)
    split = info["split"]
    points = sweep_points(path, split)
    n = max(p["clips"] for p in points)
    points = [p for p in points if p["clips"] == n]
    plain = [p for p in points if p["tau"] == ""]
    mark_front(plain, "on_front")
    mark_front(points, "on_front_with_tau")
    for p in points:
        p.setdefault("on_front", "")
        p["spec"] = spec(p["alias"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(17, 10.5))
    left = fig.add_axes([0.045, 0.085, 0.36, 0.77])
    right = fig.add_axes([0.42, 0.085, 0.30, 0.77], sharey=left)
    side = lambda p: right if p["spec"]["gemini"] else left
    of = lambda ax: [p for p in points if side(p) is ax]
    lo = min(p["accuracy"] for p in points)
    left.set_ylim(int(lo * 50) / 50 - 0.01, 1.008)
    limits = {}
    for ax, ticks in ((left, (0.02, 0.03, 0.05, 0.1, 0.2, 0.5)), (right, (1, 2, 3, 5, 8))):
        xs = [p["usd_per_1000"] for p in of(ax)]
        limits[ax] = (min(xs) / 1.45, max(xs) * 1.3)
        style(ax, [t for t in ticks if limits[ax][0] <= t <= limits[ax][1]])
        ax.set_xlim(*limits[ax])
    right.tick_params(labelleft=False)

    # threshold trails of the configurations that reach the dashed front, and of the most accurate front one
    best = max((p for p in plain if p["on_front"]), key=lambda p: p["accuracy"])["alias"]
    shown = {p["alias"] for p in points if p["tau"] != "" and p["on_front_with_tau"]} | {best}
    obstacles = {left: [], right: []}
    for base in plain:
        trail = [base] + [p for p in points if p["alias"] == base["alias"] and p["tau"] != ""]
        if base["alias"] in shown and len(trail) > 1:
            colour = PROMPT[base["spec"]["prompt"]][1]
            left.plot([p["usd_per_1000"] for p in trail], [p["accuracy"] for p in trail], color=colour, lw=0.8,
                      alpha=0.45, zorder=2)
            left.plot([p["usd_per_1000"] for p in trail[1:]], [p["accuracy"] for p in trail[1:]], ls="none",
                      marker="o", ms=3.2, mfc=colour, mec=colour, zorder=3)
            obstacles[left] += [(p["usd_per_1000"], p["accuracy"]) for p in trail[1:]]
    # both fronts, continued across the two panels
    for ax in (left, right):
        for key, pts, kw in (("on_front_with_tau", points, {"lw": 1.2, "ls": (0, (4, 3))}),
                             ("on_front", plain, {"lw": 2})):
            front = sorted((p for p in pts if p[key]), key=lambda p: p["usd_per_1000"])
            if ax is left:
                step_line(ax, front, limits[left][1], color=INK, zorder=4, **kw)
            else:
                ax.plot(limits[right], [front[-1]["accuracy"]] * 2, color=INK, zorder=4, **kw)

    money = lambda x: f"${x:.2f}" if x < 1 else f"${x:.1f}".replace(".0", "")
    labels = {left: [], right: []}
    for p in plain:
        ax, s = side(p), p["spec"]
        draw(ax, p["usd_per_1000"], p["accuracy"], s, size=12 if p["on_front"] else 7.5)
        if s["tag"]:
            ax.annotate(s["tag"], (p["usd_per_1000"], p["accuracy"]), xytext=(6.5, 5.5), textcoords="offset points",
                        fontsize=7, fontweight="bold", color=INK, zorder=6)
        if p["on_front"]:
            labels[ax].append((p["usd_per_1000"], p["accuracy"],
                               f"{p['alias']}  {money(p['usd_per_1000'])} · {p['accuracy']:.2f}", True))
        elif p["alias"] in NAMED:
            labels[ax].append((p["usd_per_1000"], p["accuracy"], p["alias"], False))
        else:
            obstacles[ax].append((p["usd_per_1000"], p["accuracy"]))
    for p in points:
        if p["tau"] != "" and p["on_front_with_tau"]:
            colour = PROMPT[p["spec"]["prompt"]][1]
            left.plot(p["usd_per_1000"], p["accuracy"], ls="none", marker="o", ms=5.5, mfc=colour, mec=INK, mew=1.1,
                      zorder=5)
            labels[left].append((p["usd_per_1000"], p["accuracy"],
                                 f"{p['alias']} τ{p['tau']:g} · {p['kept']:.0%} kept", False))
    for ax in (left, right):
        place_labels(ax, fig, labels[ax], obstacles[ax])

    left.set_ylabel(f"Video type accuracy, 6 categories ({n} {split} clips)", labelpad=10, fontsize=10.5)
    left.set_title("Decisions API", loc="left", fontsize=12, fontweight="bold", pad=10)
    right.set_title("Gemini 3.8 Flash", loc="left", fontsize=12, fontweight="bold", pad=10)
    fig.text(0.045 + 0.675 / 2, 0.022, "USD per 1,000 videos with an answer (log scale), measured from the tokens "
             "billed for each configuration's own requests", ha="center", fontsize=10.5, color=INK2)
    fig.text(0.045, 0.955, f"Cost vs accuracy on the {n} {split} clips: the marker tells the prompt, the video sent "
             "and the audio", fontsize=15, fontweight="bold")
    half = 1.96 * (0.85 * 0.15 / n) ** 0.5
    fig.text(0.045, 0.927, f"Same {n} clips, Inditex labels (6 categories), 1 run each. 1 clip = {100 / n:.1f} points; "
             f"the 95% interval around 0.85 is about ±{100 * half:.0f} points, so small gaps are noise.",
             fontsize=9.5, color=INK2)
    legend(fig, [0.74, 0.02, 0.255, 0.96])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=130)
    print(f"{len(plain)} configurations -> {args.out}")


if __name__ == "__main__":
    main()
