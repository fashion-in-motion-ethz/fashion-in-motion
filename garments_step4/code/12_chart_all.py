import argparse
import csv
import importlib.util

from common import HERE, eval_clips, gt, inditex_labels

spec = importlib.util.spec_from_file_location("combine1", HERE / "10_combine.py")
c1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c1)
s4 = c1.s4

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#7d7d7d"
DESC = {
    "V": ("whole 20 s video", BLUE, "o", 1, True),
    "V2": ("whole video, rerun (noise check)", BLUE, "o", 1, True),
    "U4": ("4 evenly spaced frames", BLUE, "v", 1, True),
    "U8": ("8 evenly spaced frames", BLUE, "v", 1, True),
    "P4": ("up to 4 YOLO keyframes", BLUE, "^", 1, True),
    "VP4": ("video + up to 4 YOLO keyframes", BLUE, "D", 1, True),
    "H": ("human keyframes (not in production)", BLUE, "*", 1, False),
    "N1": ("video + completeness note", ORANGE, "o", 1, True),
    "N2": ("video + N1 note + looks note", ORANGE, "o", 1, True),
    "BG": ("23 Nov one-call prompt", GREY, "o", 1, True),
    "V+BG": ("V + BG answers merged", BLUE, "s", 2, True),
    "V+BG[fa]": ("V + BG's footwear/accessories only", BLUE, "s", 2, True),
    "N1+BG": ("N1 + BG answers merged", ORANGE, "s", 2, True),
    "N1+BG[fa]": ("N1 + BG's footwear/accessories only", ORANGE, "s", 2, True),
    "N1+VP4": ("N1 + VP4 answers merged", ORANGE, "s", 2, True),
    "N2+VP4": ("N2 + VP4 answers merged", ORANGE, "s", 2, True),
}
DECIDED = {"dev": {"V": "baseline", "N1": "picked, round 1", "N1+VP4": "picked, round 2",
                   "V2": "noise check", "H": "ceiling (not prod.)"},
           "test": {"V": "baseline", "N1": "better than V", "N1+VP4": "better than N1",
                    "N2": "= N1 (in noise)", "N2+VP4": "= N1+VP4 (noise)", "BG": "= V, 6x cheaper",
                    "VP4": "= V (in noise)", "P4": "worse than V", "V+BG": "= V (in noise)",
                    "N1+BG": "= V (in noise)", "N1+BG[fa]": "= V (in noise)", "V+BG[fa]": "= V (in noise)"}}

PLACE = {
    "test": {"BG": (10, -14, "left"), "V": (-14, -34, "right"), "P4": (10, 0, "left"),
             "N1": (-16, 14, "right"), "N2": (-40, 38, "right"), "VP4": (-40, -2, "right"),
             "V+BG": (70, -2, "left"), "N1+BG": (52, 12, "left"), "N1+BG[fa]": (52, -16, "left"),
             "V+BG[fa]": (70, -10, "left"), "N1+VP4": (-12, -42, "right"), "N2+VP4": (-12, 16, "right")},
    "test_pr": {"N2": (-8, 10, "right"), "N1": (10, 6, "left"), "N2+VP4": (8, 12, "left"),
                "N1+VP4": (10, -10, "left"), "V+BG": (-8, 12, "right"), "N1+BG": (10, -10, "left"),
                "BG": (10, -10, "left"), "VP4": (10, -4, "left"), "V": (10, 4, "left")},
    "dev": {"BG": (10, -14, "left"), "V2": (-14, -30, "right"), "V": (-14, 0, "right"),
            "N2": (-14, 6, "right"), "N1": (-14, 26, "right"), "P4": (10, -16, "left"),
            "VP4": (22, -4, "left"), "V+BG": (86, 11, "left"), "N1+BG": (73, -2, "left"),
            "H": (76, -8, "left"), "N1+BG[fa]": (73, -8, "left"), "U4": (87, -19, "left"),
            "V+BG[fa]": (86, -37, "left"), "U8": (56, -52, "left"),
            "N1+VP4": (-12, 14, "right"), "N2+VP4": (-12, -14, "right")},
    "dev_pr": {"U8": (-8, 8, "right"), "H": (8, -10, "left"), "P4": (-8, 0, "right"),
               "N2+VP4": (-8, -12, "right"), "N1+VP4": (8, -10, "left"), "V+BG[fa]": (-8, 10, "right"),
               "N1+BG[fa]": (8, -10, "left"), "V+BG": (-8, 10, "right"), "N1+BG": (8, -10, "left"),
               "N2": (-8, -10, "right"), "N1": (8, 6, "left"), "V2": (-8, 8, "right"), "VP4": (8, 4, "left"),
               "V": (8, -8, "left")},
}


FADED_DEV = {"V2", "H"}


def sources(split):
    src = {n: c1.tagger(HERE / "results" / split / f"{n}.jsonl") for n in ("V", "V2", "U4", "U8", "P4", "VP4", "H")}
    src["N1"] = c1.tagger(HERE / "results" / f"{split}_N1" / "V.jsonl")
    src["N2"] = c1.tagger(HERE / "results" / f"{split}_N2" / "V.jsonl")
    src["BG"] = c1.bench(HERE / "results" / split / "BG23.jsonl")
    return src


def build(split):
    truth, ind = gt(), inditex_labels()
    fashion = [c for c in eval_clips(split) if ind[c] != "NOT_FASHION"]
    src = sources(split)
    ready = [n for n, a in src.items() if sum(c in a for c in fashion) >= 0.95 * len(fashion)]
    clips = [c for c in fashion if all(c in src[n] for n in ready)]
    names = [n for n in DESC if all(p in ready for p in n.replace("[fa]", "").split("+"))]
    preds = {}
    for n in names:
        parts = n.replace("[fa]", "").split("+")
        preds[n] = {}
        for c in clips:
            s = set(src[parts[0]][c][0])
            for p in parts[1:]:
                add = src[p][c][0]
                if n.endswith("[fa]"):
                    add = [f for f in add if s4.kind(f) in ("footwear", "accessories")]
                s |= set(add)
            preds[n][c] = sorted(s)
    secs = sum(src["V"][c][3] for c in clips)

    def cost(n, i):
        return sum(src[p][c][i] for p in n.replace("[fa]", "").split("+") for c in clips) / secs * 3600
    rows = c1.metrics(truth, clips, preds, cost, ref="V")
    missing = {n: sum(c not in src[n] for c in fashion) for n in ready}
    return rows, clips, fashion, missing


def pareto(rows, faded=()):
    front, best = [], -1.0
    for r in sorted((r for r in rows if DESC[r["candidate"]][4] and r["candidate"] not in faded), key=lambda r: (r["usd_per_hour_nocache"], -r["f1"])):
        if r["f1"] > best:
            front.append(r)
            best = r["f1"]
    return front


def draw(split, rows, clips, fashion, missing, path):
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.8,
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    faded = FADED_DEV if split == "dev" else set()
    front = pareto(rows, faded)
    on_front = {r["candidate"] for r in front}
    fig = plt.figure(figsize=(16, 17.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1], height_ratios=[1.35, 1.05, 0.95], hspace=0.3, wspace=0.05,
                          top=0.925, bottom=0.03)
    ax = fig.add_subplot(gs[0, :])
    bx = fig.add_subplot(gs[1, 0])
    lx = fig.add_subplot(gs[1, 1])
    tx = fig.add_subplot(gs[2, :])

    def mark(axis, x, y, r, big):
        d = DESC[r["candidate"]]
        filled = d[3] == 1
        axis.scatter([x], [y], marker=d[2], s=(190 if big else 110) * (1.6 if d[2] == "*" else 1),
                     facecolors=d[1] if filled else "white", edgecolors=d[1] if not big else "black",
                     linewidths=2.4 if not filled else (1.5 if big else 0.6), zorder=4,
                     alpha=0.38 if r["candidate"] in faded else 1.0)

    def label(axis, x, y, text, place, bold, grey, size):
        dx, dy, ha = place
        far = abs(dx) > 16 or abs(dy) > 16
        axis.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                      fontsize=size, fontweight="bold" if bold else "normal",
                      color="#9a9a9a" if grey else "#1a1a1a", zorder=5,
                      bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9},
                      arrowprops={"arrowstyle": "-", "color": "#b5b5b5", "lw": 0.8, "shrinkA": 2, "shrinkB": 6}
                      if far else None)


    if len(front) > 1:
        ax.plot([r["usd_per_hour_nocache"] for r in front], [r["f1"] for r in front], color="#222222", lw=1.7,
                zorder=2)
    for r in rows:
        n, x, y = r["candidate"], r["usd_per_hour_nocache"], r["f1"]
        ax.errorbar([x], [y], yerr=[[y - r["lo"]], [r["hi"] - y]], fmt="none", ecolor=DESC[n][1],
                    elinewidth=1, capsize=3, alpha=0.18 if n in faded else 0.5, zorder=1)
        mark(ax, x, y, r, n in on_front)
        text = f"{n}  {y:.3f} · ${x:.2f}/h" if n in on_front else f"{n}  {y:.3f}"
        label(ax, x, y, text, PLACE.get(split, {}).get(n, (9, 0, "left")), n in on_front, n in faded,
              11 if n in on_front else 10)
    ax.set_xscale("log")
    xs = [r["usd_per_hour_nocache"] for r in rows]
    ax.set_xlim(min(xs) / 1.3, max(xs) * 1.45)
    ticks = [t for t in (1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20) if min(xs) / 1.3 <= t <= max(xs) * 1.45]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"${t:g}" for t in ticks])
    ax.minorticks_off()
    ys = [r["lo"] for r in rows] + [r["hi"] for r in rows]
    ax.set_ylim(min(ys) - 0.01, max(ys) + 0.012)
    ax.grid(alpha=0.25)
    ax.set_xlabel("cost: USD per hour of video (introductory price, no cache discount, log scale)")
    ax.set_ylabel("agreement with the expensive-model reference\n(Taxonomy F1 per video; bar = 95% range)")
    ax.set_title("A. Cost vs quality. Black line = Pareto front: no other method is both cheaper and better",
                 fontsize=11.5, loc="left", fontweight="bold")


    rr = np.linspace(0.3, 1, 300)
    for f in (0.7, 0.8, 0.9):
        with np.errstate(divide="ignore", invalid="ignore"):
            pp = f * rr / (2 * rr - f)
        ok = (pp > 0) & (pp <= 1.0)
        bx.plot(rr[ok], pp[ok], color="#cccccc", lw=0.9, zorder=0)
        bx.annotate(f"F1 {f}", (rr[ok][-1], pp[ok][-1]), fontsize=8.5, color="#999999", xytext=(-34, 3),
                    textcoords="offset points")
    for r in rows:
        n = r["candidate"]
        mark(bx, r["recall"], r["precision"], r, n in on_front)
        label(bx, r["recall"], r["precision"], n, PLACE.get(split + "_pr", {}).get(n, (8, 0, "left")),
              False, n in faded, 9.5)
    rec, pre = [r["recall"] for r in rows], [r["precision"] for r in rows]
    bx.set_xlim(min(rec) - 0.04, max(rec) + 0.06)
    bx.set_ylim(min(pre) - 0.03, max(pre) + 0.03)
    bx.grid(alpha=0.25)
    bx.set_xlabel("recall: share of the answer key's garments found")
    bx.set_ylabel("precision: share of listed\ngarments in the answer key")
    bx.set_title("B. Why: careful (top left) vs eager (bottom right)", fontsize=11.5, loc="left", fontweight="bold")


    lx.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=10, label="Inditex prompt, as given"),
               Line2D([], [], marker="o", ls="", color=ORANGE, ms=10, label="Inditex prompt + our note(s)"),
               Line2D([], [], marker="o", ls="", color=GREY, ms=10, label="23 Nov one-call prompt"),
               Line2D([], [], marker="s", ls="", mfc="white", mec="#444444", mew=2.2, ms=10,
                      label="hollow square: two answers merged (2 calls)")]
    shapes = sorted({DESC[r["candidate"]][2] for r in rows} - {"s"}, key="o^vD*".index)
    names = {"o": "video", "^": "YOLO keyframes", "v": "evenly spaced frames", "D": "video + YOLO keyframes",
             "*": "human keyframes (not in production)"}
    handles += [Line2D([], [], marker=m, ls="", color="#666666", ms=9 if m != "*" else 12,
                       label=f"shape: {names[m]}") for m in shapes]
    handles += [Line2D([], [], marker="o", ls="", mfc="#cccccc", mec="black", mew=1.5, ms=11,
                       label="black edge: on the Pareto front"),
                Line2D([], [], color="#222222", lw=1.7, label="Pareto front")]
    if faded:
        handles.append(Line2D([], [], marker="o", ls="", color="#bbbbbb", alpha=0.5, ms=10,
                              label="faded: no pre-written test (not picked on dev):\ntest value is description only"
                              if split == "test" else "faded: reference only (noise rerun V2,\nhuman keyframes H)"))
    lx.legend(handles=handles, loc="upper left", fontsize=10, frameon=False, title="How to read",
              title_fontproperties={"weight": "bold", "size": 11}, labelspacing=0.75)


    tx.axis("off")
    order = sorted(rows, key=lambda r: -r["f1"])
    head = ["code", "what the model gets", "calls", "F1 [95%]", "vs V, paired [95%]", "precision", "recall",
            "shoes", "$/hour", "verdict (paired, 95%)" if split == "test" else "role on dev"]
    body = []
    for r in order:
        d = DESC[r["candidate"]]
        body.append([r["candidate"], d[0], str(d[3]), f"{r['f1']:.3f} [{r['lo']:.2f}-{r['hi']:.2f}]",
                     "" if r["candidate"] == "V" else
                     f"{r['diff_vs_V']:+.3f} [{r['diff_lo']:+.2f}, {r['diff_hi']:+.2f}]",
                     f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['recall_footwear']:.2f}",
                     f"{r['usd_per_hour_nocache']:.2f}",
                     DECIDED.get(split, {}).get(r["candidate"], "description only" if split == "test" else "")])
    t = tx.table(cellText=body, colLabels=head, loc="upper center", cellLoc="left", colLoc="left",
                 colWidths=[0.07, 0.235, 0.04, 0.135, 0.16, 0.07, 0.055, 0.055, 0.055, 0.125], bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9.8)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#e3e3e3")
        if i == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#f3f3f3")
        elif body[i - 1][0] in on_front:
            cell.set_text_props(fontweight="bold")
        elif body[i - 1][0] in faded:
            cell.set_text_props(color="#8a8a8a")
    tx.set_title("C. All numbers, best first", fontsize=11.5, loc="left", fontweight="bold")
    n_miss = len(fashion) - len(clips)
    fig.suptitle(f"Garment tagging methods run on 8-10 Dec: {len(clips)} {split} fashion videos, every method on the "
                 "same videos", fontsize=15, fontweight="bold", x=0.125, ha="left", y=0.995)
    note = ((f"{n_miss} of the {len(fashion)} fashion videos are left out because some method has no answer for them "
             f"({', '.join(f'{k} {v}' for k, v in missing.items() if v)}). " if n_miss else "")
            + "Model: Gemini 3.8 Flash for all. Reference (answer key): Gemini 3.1 Pro on the full video + hand-picked "
            "frames, garment families checked by hand by Juan Carlos; drafted with the Inditex prompt, so it leans "
            "towards V-style answers. "
            + ("Methods were picked on dev; this test set was used for 5 pre-written comparisons."
               if split == "test" else "Dev was used to pick methods, so the winners' dev scores are optimistic."))
    fig.text(0.125, 0.978, "\n".join(textwrap.wrap(note, 190)), fontsize=10, color="#555555", ha="left", va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    args = ap.parse_args()
    rows, clips, fashion, missing = build(args.split)
    with (HERE / "out" / args.split / "all_methods.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["description", "calls"] + list(rows[0]))
        w.writeheader()
        w.writerows({"description": DESC[r["candidate"]][0], "calls": DESC[r["candidate"]][3], **r} for r in rows)
    path = HERE / "out" / f"chart_all_garments_{args.split}.png"
    draw(args.split, rows, clips, fashion, missing, path)
    for r in sorted(rows, key=lambda r: -r["f1"]):
        print(f"{r['candidate']:10s} F1 {r['f1']:.3f} [{r['lo']:.3f}-{r['hi']:.3f}]  P {r['precision']:.2f} "
              f"R {r['recall']:.2f}  ${r['usd_per_hour_nocache']:.2f}/h")
    faded = FADED_DEV if args.split == "dev" else set()
    print(f"{len(clips)} clips; front: {[r['candidate'] for r in pareto(rows, faded)]}; written {path.name}")


if __name__ == "__main__":
    main()
