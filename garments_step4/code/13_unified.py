import csv
import importlib.util
import random

from common import HERE, gt, inditex_labels, splits_v3


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m8, m12 = module("8_pipeline.py", "pipeline"), module("12_chart_all.py", "chartall")
c1, s4 = m12.c1, m12.s4
INDITEX_VIDEOS = m8.INDITEX_VIDEOS
STAGE2 = ["BG", "P4", "V", "VP4", "N1", "N1+VP4"]
SYSTEM_S1 = ["R1", "L12", "D", "perfect"]
SYSTEM_S2 = ["BG", "V", "N1", "N1+VP4"]
BLUE, ORANGE, AQUA, GREY, VIOLET = "#257de0", "#f47230", "#00b894", "#7d7d7d", "#6a4ce2"


def stage1_rows():
    rows = list(csv.DictReader(m8.git_show(f"{m8.EXP}/sweep_summary.csv").splitlines()))
    for r in rows:
        for k in ("accuracy", "accuracy_low", "accuracy_high", "usd_per_1000", "fashion_vs_not_accuracy"):
            r[k] = float(r[k])
    return rows


def stage2(split="test"):
    truth, ind = gt(), inditex_labels()
    src = m12.sources(split)
    fashion = [c for c in sorted(src["V"]) if c in truth and ind[c] != "NOT_FASHION"]
    need = {p for n in STAGE2 + SYSTEM_S2 for p in n.split("+")}
    clips = [c for c in fashion if all(c in src[p] for p in need)]
    fams, usd = {}, {}
    for n in set(STAGE2 + SYSTEM_S2):
        parts = n.split("+")
        fams[n] = {c: sorted(set().union(*[set(src[p][c][0]) for p in parts])) for c in clips}
        usd[n] = sum(src[p][c][1] for p in parts for c in clips) / len(clips)
    return truth, clips, fams, usd


def boot(values, n=2000, seed=0):
    rng, k = random.Random(seed), len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def systems(truth, clips, fams, usd):
    sp, ind = splits_v3(), inditex_labels()
    test = [c for c in sp if sp[c] == "test"]
    fashion_all = [c for c in test if ind[c] != "NOT_FASHION"]
    notf = [c for c in test if ind[c] == "NOT_FASHION"]
    c1cost = m8.stage1_cost()
    out = []
    for s1 in SYSTEM_S1:
        if s1 == "perfect":
            passes, cost1 = (lambda c: ind[c] != "NOT_FASHION"), 0.0
        else:
            a = m8.stage1_answers(s1)
            passes = (lambda a: lambda c: a.get(c, (None,))[0] not in (None, "NOT_FASHION"))(a)
            cost1 = c1cost[s1]
        share = sum(passes(c) for c in test) / len(test)
        for s2 in SYSTEM_S2:
            f1 = [s4.set_f1(truth[c], fams[s2][c] if passes(c) else []) for c in clips]
            lo, hi = boot(f1)
            per1000 = cost1 + share * usd[s2] * 1000
            out.append({"stage1": s1, "stage2": s2, "f1": round(sum(f1) / len(f1), 3), "lo": round(lo, 3),
                        "hi": round(hi, 3), "clips": len(clips),
                        "fashion_passed": round(sum(passes(c) for c in fashion_all) / len(fashion_all), 3),
                        "notfashion_passed": round(sum(passes(c) for c in notf) / len(notf), 3),
                        "usd_per_1000_videos": round(per1000, 2), "usd_stage1": cost1,
                        "usd_inditex_list": round(per1000 * INDITEX_VIDEOS / 1000)})
    return out


def draw(s1rows, s2rows, sysrows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.8,
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig = plt.figure(figsize=(21, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.3], hspace=0.24, wspace=0.24, top=0.86, bottom=0.03)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    legs = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for lg in legs:
        lg.axis("off")

    def xaxis(ax, xs, label):
        ax.set_xscale("log")
        lo, hi = min(xs) / 1.6, max(xs) * 1.8
        ax.set_xlim(lo, hi)
        ticks = [t for t in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"${t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel(label)
        ax.grid(alpha=0.25)

    def note(ax, x, y, text, dx, dy, ha="left", bold=False, grey=False, size=9.5):
        far = abs(dx) > 16 or abs(dy) > 16
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=size,
                    fontweight="bold" if bold else "normal", color="#9a9a9a" if grey else "#1a1a1a", zorder=6,
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
                    arrowprops={"arrowstyle": "-", "color": "#b5b5b5", "lw": 0.8, "shrinkA": 2, "shrinkB": 5}
                    if far else None)


    ax = axes[0]
    model_col = {"Decisions API": BLUE, "Gemini static": ORANGE, "Gemini agentic": AQUA}
    prompt_mk = {"official": "o", "short": "v", "two-step short": "^", "two-step (F4)": "s",
                 "two-step revised (G1)": "D"}
    front = [r for r in s1rows if r["on_front"] == "True"]
    front.sort(key=lambda r: r["usd_per_1000"])
    ax.plot([r["usd_per_1000"] for r in front], [r["accuracy"] for r in front], color="#222222", lw=1.6, zorder=2)
    for r in s1rows:
        on = r["on_front"] == "True"
        ax.scatter([r["usd_per_1000"]], [r["accuracy"]], marker=prompt_mk[r["prompt"]], s=120 if on else 42,
                   color=model_col[r["model"]], edgecolors="black" if on else "white",
                   linewidths=1.4 if on else 0.4, alpha=1 if on else 0.55, zorder=4 if on else 3)
    r1 = next(r for r in s1rows if r["alias"] == "R1")
    ax.errorbar([r1["usd_per_1000"]], [r1["accuracy"]], yerr=[[r1["accuracy"] - r1["accuracy_low"]],
                [r1["accuracy_high"] - r1["accuracy"]]], fmt="none", ecolor=BLUE, capsize=3, alpha=0.6, zorder=1)
    lab = {"R1": (-12, 16, "right"), "R7": (10, -12, "left"), "T7": (-12, 6, "right"), "RS7": (-12, 8, "right"),
           "L12": (10, -10, "left"), "D": (10, -2, "left"), "SF11": (14, 26, "right")}
    names = {"R1": "R1 two-step", "D": "D official question", "SF11": "best Gemini",
             "L12": "L12 short, 2 frames", "RS7": "RS7", "T7": "T7", "R7": "R7"}
    for a, (dx, dy, ha) in lab.items():
        r = next(x for x in s1rows if x["alias"] == a)
        on = r["on_front"] == "True"
        note(ax, r["usd_per_1000"], r["accuracy"],
             f"{names[a]}  {r['accuracy']:.3f}" + (f" · ${r['usd_per_1000']:.2f}" if a in ("R1", "L12", "D", "SF11") else ""),
             dx, dy, ha, bold=a in ("R1",), size=9.5)
    xaxis(ax, [r["usd_per_1000"] for r in s1rows], "cost: USD per 1,000 videos (log)")
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("video-type accuracy (6 types)")
    ax.set_title(f"A. Sorting videos: {len(s1rows)} setups, {s1rows[0]['clips']} test videos",
                 fontsize=12, loc="left", fontweight="bold")
    h = [Line2D([], [], marker="o", ls="", color=c, ms=9, label=k) for k, c in model_col.items()]
    h += [Line2D([], [], marker=m, ls="", color="#666666", ms=8, label=f"prompt: {k}") for k, m in prompt_mk.items()]
    h += [Line2D([], [], color="#222222", lw=1.6, label="Pareto front (black edge)")]
    legs[0].legend(handles=h, loc="upper left", fontsize=9, frameon=False, ncol=2, columnspacing=1.2)
    legs[0].text(0, -0.05, "Vassili, 5 Dec. Bar on R1 = 95% range. R1 is the best of 66 on test:\n"
                 "slightly flattering; the dev pick R6 scores 0.893 (honest: 0.89-0.90).\n"
                 "Gemini reaches the same accuracy at 20-30x the cost.", fontsize=8.8, color="#555555", va="top",
                 transform=legs[0].transAxes)


    bx = axes[1]
    d = {r["candidate"]: r for r in s2rows}
    fr = m12.pareto([r for r in s2rows], faded=set())
    bx.plot([r["usd_per_1000"] for r in fr], [r["f1"] for r in fr], color="#222222", lw=1.6, zorder=2)
    on_front = {r["candidate"] for r in fr}
    place = {"BG": (10, -12, "left"), "P4": (10, 0, "left"), "V": (-12, 12, "right"), "VP4": (12, -4, "left"),
             "N1": (-12, 14, "right"), "N1+VP4": (-12, 14, "right")}
    names2 = {"BG": "one-call prompt (23 Nov)", "P4": "keyframes only", "V": "whole video", "VP4": "video + keyframes",
              "N1": "video + our note (N1)", "N1+VP4": "N1 + 2nd call (VP4)"}
    for n in STAGE2:
        r = d[n]
        desc = m12.DESC[n]
        x, y = r["usd_per_1000"], r["f1"]
        bx.errorbar([x], [y], yerr=[[y - r["lo"]], [r["hi"] - y]], fmt="none", ecolor=desc[1], capsize=3,
                    alpha=0.45, zorder=1)
        bx.scatter([x], [y], marker=desc[2], s=150 if n in on_front else 90,
                   facecolors=desc[1] if desc[3] == 1 else "white",
                   edgecolors="black" if n in on_front else desc[1], linewidths=1.5 if n in on_front else 2,
                   zorder=4)
        dx, dy, ha = place[n]
        note(bx, x, y, f"{names2[n]}  {y:.3f}" + (f" · ${x:.0f}" if n in on_front else ""), dx, dy, ha,
             bold=n in ("N1", "N1+VP4"))
    xaxis(bx, [d[n]["usd_per_1000"] for n in STAGE2], "cost: USD per 1,000 fashion videos (log)")
    bx.set_ylim(0.6, 0.88)
    bx.set_ylabel("agreement with the expensive-model reference\n(Taxonomy F1; bar = 95% range)")
    bx.set_title(f"B. Tagging garments: {d['V']['clips']} test fashion videos", fontsize=12, loc="left",
                 fontweight="bold")
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="Inditex prompt, as given"),
         Line2D([], [], marker="o", ls="", color=ORANGE, ms=9, label="Inditex prompt + our note"),
         Line2D([], [], marker="o", ls="", color=GREY, ms=9, label="23 Nov one-call prompt"),
         Line2D([], [], marker="s", ls="", mfc="white", mec="#444444", mew=2, ms=9, label="hollow: 2 calls merged"),
         Line2D([], [], marker="^", ls="", color="#666666", ms=8, label="shape: keyframes"),
         Line2D([], [], marker="D", ls="", color="#666666", ms=8, label="shape: video + keyframes")]
    legs[1].legend(handles=h, loc="upper left", fontsize=9, frameon=False, ncol=2, columnspacing=1.2)
    legs[1].text(0, -0.05, "Hugo, 8-10 Dec. Gemini 3.8 Flash. Only methods with a pre-written test\n"
                 "decision. Reference: Gemini 3.1 Pro on video + hand-picked frames,\n"
                 "garment families checked by hand (Juan Carlos).", fontsize=8.8,
                 color="#555555", va="top", transform=legs[1].transAxes)


    cx = axes[2]
    col2 = {"BG": GREY, "V": BLUE, "N1": ORANGE, "N1+VP4": VIOLET}
    mk1 = {"R1": "o", "L12": "^", "D": "s", "perfect": "o"}
    for r in sysrows:
        x, y = r["usd_per_1000_videos"], r["f1"]
        size = 60 + 900 * r["notfashion_passed"]
        perfect = r["stage1"] == "perfect"
        cx.scatter([x], [y], marker=mk1[r["stage1"]], s=size if not perfect else 70,
                   facecolors="white" if perfect else col2[r["stage2"]], edgecolors=col2[r["stage2"]] if perfect
                   else ("black" if r["stage1"] == "R1" else "white"),
                   linewidths=2 if perfect else (1.5 if r["stage1"] == "R1" else 0.6),
                   alpha=0.9 if r["stage1"] in ("R1", "perfect") else 0.55, zorder=4 if r["stage1"] == "R1" else 3)
    sysname = {"BG": "R1 → one-call prompt", "V": "R1 → whole video", "N1": "R1 → N1", "N1+VP4": "R1 → N1 + 2nd call"}
    placec = {"BG": (10, -14, "left"), "V": (-14, 0, "right"), "N1": (-14, 16, "right"), "N1+VP4": (-12, 18, "right")}
    for r in sysrows:
        if r["stage1"] == "R1":
            dx, dy, ha = placec[r["stage2"]]
            note(cx, r["usd_per_1000_videos"], r["f1"],
                 f"{sysname[r['stage2']]}  {r['f1']:.3f} · ${r['usd_per_1000_videos']:.0f}", dx, dy, ha,
                 bold=r["stage2"] in ("N1", "N1+VP4"))
    xaxis(cx, [r["usd_per_1000_videos"] for r in sysrows], "cost: USD per 1,000 videos of the test mix (log)")
    cx.set_ylim(0.6, 0.88)
    cx.set_ylabel("end-to-end garment score (video dropped = all missed)")
    cx.set_title(f"C. Whole system: sorter → tagger, {sysrows[0]['clips']} test fashion videos", fontsize=12,
                 loc="left", fontweight="bold")
    tname = {"BG": "one-call prompt", "V": "whole video", "N1": "N1 (video + note)", "N1+VP4": "N1 + 2nd call"}
    sname = {"R1": "R1 two-step", "L12": "L12 cheapest", "D": "D official question"}
    h = [Line2D([], [], marker="o", ls="", color=c, ms=9, label=f"tagger: {tname[k]}") for k, c in col2.items()]
    h += [Line2D([], [], marker=mk1[k], ls="", color="#666666", ms=8, label=f"sorter: {sname[k]}")
          for k in ("R1", "L12", "D")]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec="#666666", mew=2, ms=8,
                 label="hollow: perfect sorter (labels)")]
    for share in (0.03, 0.1, 0.48):
        h.append(Line2D([], [], marker="o", ls="", color="#bbbbbb", ms=(60 + 900 * share) ** 0.5,
                        label=f"size: {share:.0%} not-fashion let in"))
    legs[2].legend(handles=h, loc="upper left", fontsize=9, frameon=False, ncol=2, columnspacing=1.2,
                   labelspacing=1.0)
    legs[2].text(0, -0.05, "Combined from saved answers (a real run of R1 → whole video\n"
                 "matched: 0.735 vs 0.730). Cost = sorter on every video + tagger\n"
                 "on the videos it passes (152 fashion + 148 not).",
                 fontsize=8.8, color="#555555", va="top", transform=legs[2].transAxes)

    fig.suptitle("Fashion in Motion: every comparable experiment on the final test split (v3, Henrique's labels)",
                 fontsize=16, fontweight="bold", x=0.02, ha="left", y=0.985)
    fig.text(0.02, 0.935, "x is always cost per 1,000 videos (introductory price, as billed; list price from 2027 is "
             "2x). Experiments on older splits or labels are not on these axes (see the story table).",
             fontsize=10.5, color="#555555", ha="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    s1rows = stage1_rows()
    truth, clips, fams, usd = stage2()
    s2rows = c1.metrics(truth, clips, {n: fams[n] for n in STAGE2}, lambda n, i: 0.0, ref="V")
    for r in s2rows:
        r["usd_per_1000"] = round(usd[r["candidate"]] * 1000, 2)
        r["usd_per_hour_nocache"] = r["usd_per_1000"]
    sysrows = systems(truth, clips, fams, usd)
    out = HERE / "out"
    with (out / "unified_systems.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sysrows[0]))
        w.writeheader()
        w.writerows(sysrows)
    with (out / "unified_stage2.csv").open("w", newline="") as f:
        keys = ["candidate", "clips", "f1", "lo", "hi", "diff_vs_V", "diff_lo", "diff_hi", "precision", "recall",
                "recall_footwear", "usd_per_1000"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(s2rows)
    draw(s1rows, s2rows, sysrows, out / "unified_overview.png")
    for r in s2rows:
        print(f"stage2 {r['candidate']:7s} F1 {r['f1']:.3f} [{r['lo']:.3f}-{r['hi']:.3f}] ${r['usd_per_1000']:.2f}/1k")
    for r in sysrows:
        print(f"system {r['stage1']:7s} -> {r['stage2']:7s} F1 {r['f1']:.3f} [{r['lo']:.3f}-{r['hi']:.3f}] "
              f"fashion kept {r['fashion_passed']:.3f} NF in {r['notfashion_passed']:.3f} "
              f"${r['usd_per_1000_videos']:.2f}/1k  list ${r['usd_inditex_list']}")


if __name__ == "__main__":
    main()
