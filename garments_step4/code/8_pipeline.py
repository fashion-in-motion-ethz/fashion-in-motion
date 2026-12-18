import csv
import json
import random
import subprocess

from common import CONFIG, HERE, gt, inditex_labels, price, splits_v3

REPO = HERE.parent / "labels_github"
BRANCH = "origin/vass/testing"
EXP = "bench/experiments/2026-12-05_test_pareto-test"
STAGE1 = {"D": "gemini_decision", "L12": "gemini_decision_lean_l12", "RS7": "gemini_decision_lean_rs7",
          "R7": "gemini_decision_lean_r7", "R1": "gemini_decision_lean_r1"}
GATES = {"L12": [0.7, 0.9], "RS7": [0.7], "R7": [0.7]}
INPUTS = ["V", "VP4"]
INDITEX_VIDEOS = 87198


def git_show(path):
    return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(REPO), "show", f"{BRANCH}:{path}"],
                          capture_output=True, text=True, check=True).stdout


def stage1_answers(cfg):
    out = {}
    for line in git_show(f"{EXP}/{STAGE1[cfg]}/score.jsonl").splitlines():
        r = json.loads(line)
        if r.get("run", 0) != 0:
            continue
        raw = r.get("raw") or {}
        probs = (raw.get("derived") or {}).get("probabilities") or \
            ((raw.get("answers") or {}).get("video_type") or {}).get("probabilities")
        out[r["clip_id"]] = (r.get("video_type"), max(probs.values()) if probs else None)
    return out


def stage1_cost():
    rows = {r["alias"]: r for r in csv.DictReader(git_show(f"{EXP}/sweep_summary.csv").splitlines())}
    return {c: float(rows[c]["usd_per_1000"]) for c in STAGE1}


def set_f1(gold, pred):
    gold, pred = set(gold), set(pred)
    return 1.0 if not gold and not pred else 2 * len(gold & pred) / (len(gold) + len(pred))


def main():
    truth, ind, sp = gt(), inditex_labels(), splits_v3()
    test = [c for c in sp if sp[c] == "test"]
    fashion = [c for c in test if ind[c] != "NOT_FASHION"]
    notfashion = [c for c in test if ind[c] == "NOT_FASHION"]
    scored = [c for c in fashion if c in truth]
    garments, cost2 = {}, {}
    for name in INPUTS:
        recs = {}
        for line in (HERE / "results" / "test" / f"{name}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["status"] in ("ok", "no_frames"):
                recs[r["clip_id"]] = r
        garments[name] = {c: r.get("families") or [] for c, r in recs.items()}
        paid = [price(CONFIG["model"], r, "intro") for c, r in recs.items() if r["status"] == "ok" and c in scored]
        cost2[name] = sum(paid) / len(paid) * 1000
    c1 = stage1_cost()
    rows = []
    for name in INPUTS:
        have = [c for c in scored if c in garments[name]]
        f1 = [set_f1(truth[c], garments[name][c]) for c in have]
        rows.append({"stage1": "perfect (Henrique's labels)", "gate": "", "stage2": name, "type_accuracy": 1.0,
                     "fashion_passed": 1.0, "notfashion_passed": 0.0, "kept_share": 1.0,
                     "end_to_end_f1": round(sum(f1) / len(f1), 3), "f1_lo": "", "f1_hi": "", "clips_f1": len(have),
                     "usd_per_1000_videos": round(len(fashion) / len(test) * cost2[name], 2),
                     "usd_stage1_per_1000": 0.0})
    for cfg in STAGE1:
        a = stage1_answers(cfg)
        for gate in [None] + GATES.get(cfg, []):
            def passes(c):
                t, conf = a.get(c, (None, None))
                if t is None or t == "NOT_FASHION":
                    return False
                return gate is None or (conf is not None and conf >= gate)
            kept = [c for c in test if gate is None or (a.get(c, (None, None))[1] or 0) >= gate]
            acc = sum(a.get(c, (None,))[0] == ind[c] for c in kept) / len(kept)
            for name in INPUTS:
                have = [c for c in scored if c in garments[name] and c in kept]
                f1 = {c: set_f1(truth[c], garments[name][c] if passes(c) else []) for c in have}
                rng = random.Random(0)
                boots = sorted(sum(f1[rng.choice(have)] for _ in have) / len(have) for _ in range(2000))
                passed_all = sum(passes(c) for c in test) / len(test)
                rows.append({
                    "stage1": cfg, "gate": f">= {gate}" if gate else "", "stage2": name,
                    "type_accuracy": round(acc, 3),
                    "fashion_passed": round(sum(passes(c) for c in fashion) / len(fashion), 3),
                    "notfashion_passed": round(sum(passes(c) for c in notfashion) / len(notfashion), 3),
                    "kept_share": round(len(kept) / len(test), 3),
                    "end_to_end_f1": round(sum(f1.values()) / len(have), 3), "f1_lo": round(boots[50], 3),
                    "f1_hi": round(boots[1949], 3), "clips_f1": len(have),
                    "usd_per_1000_videos": round(c1[cfg] + passed_all * cost2[name], 2),
                    "usd_stage1_per_1000": c1[cfg]})
    out = HERE / "out"
    with (out / "pipeline_test.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Whole pipeline on the v3 test clips (offline: existing answers, no API call)", "",
          f"{len(test)} test clips ({len(fashion)} fashion, {len(notfashion)} not fashion, Henrique's labels); garment "
          f"score on the {len(scored)} fashion clips with garment GT (a clip stage 1 blocks gets no garments). Stage 1 = "
          f"Vassili's configurations ({BRANCH}, {EXP}); stage 2 = our garment tagger. Cost = stage 1 on every video + "
          f"stage 2 on the videos stage 1 passes, USD per 1,000 videos of this test mix (billed, intro price). Gate = keep "
          f"only videos whose stage-1 confidence (highest class probability, Vassili's rule) is at least the threshold; "
          f"the others are discarded (paid for stage 1, no garments). With a gate, the garment F1 is on the kept fashion "
          f"clips only, and 'fashion passed' shows how many fashion videos lose their garments.", "",
          "| stage 1 | gate | stage 2 | video type accuracy | fashion passed | not-fashion passed | videos kept | "
          "end-to-end garment F1 [95%] | USD per 1,000 videos | of which stage 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['stage1']} | {r['gate']} | {r['stage2']} | {r['type_accuracy']} | {r['fashion_passed']:.0%} | "
                  f"{r['notfashion_passed']:.0%} | {r['kept_share']:.0%} | {r['end_to_end_f1']}"
                  + (f" [{r['f1_lo']}-{r['f1_hi']}]" if r['f1_lo'] != '' else "") + f" ({r['clips_f1']} clips) | "
                  f"{r['usd_per_1000_videos']} | {r['usd_stage1_per_1000']} |")
    best = [r for r in rows if r["stage2"] == "V" and not r["gate"]]
    md += ["", f"Scale: Inditex's video list has {INDITEX_VIDEOS:,} videos. At the cost per 1,000 videos above, the whole "
               f"list costs about " + ", ".join(f"{r['stage1']}: ${r['usd_per_1000_videos'] * INDITEX_VIDEOS / 1000:,.0f}"
                                               for r in best) + " (first 20 s of each video, intro price, test mix)."]
    (out / "pipeline_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    chart(rows, out / "chart_pipeline.png")


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    pts = [r for r in rows if r["stage2"] == "V" and not r["stage1"].startswith("perfect")]
    ref = next(r for r in rows if r["stage2"] == "V" and r["stage1"].startswith("perfect"))
    fig = plt.figure(figsize=(13, 5.8))
    ax = fig.add_axes([0.06, 0.12, 0.6, 0.78])
    side = fig.add_axes([0.69, 0.12, 0.3, 0.78])
    side.axis("off")
    size = lambda f1: 60 + (f1 - 0.6) * 2500
    for r in pts:
        gated = bool(r["gate"])
        ax.scatter(r["usd_per_1000_videos"], r["type_accuracy"], s=size(r["end_to_end_f1"]),
                   color="#f08a24" if gated else "#2a6fdb", alpha=0.85, edgecolors="black", linewidths=0.8, zorder=3)
        label = f"{r['stage1']}{' ' + r['gate'].replace('>= ', '≥') if gated else ''}\n" \
                f"F1 {r['end_to_end_f1']:.2f} · {r['fashion_passed']:.0%} of fashion kept"
        key = r["stage1"] + (" " + r["gate"] if gated else "")
        dx, dy, ha = {"R7": (0, 26, "center")}.get(key, (12, -4, "left"))
        ax.annotate(label, (r["usd_per_1000_videos"], r["type_accuracy"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, va="center", ha=ha)
    ax.axvline(ref["usd_per_1000_videos"], color="#888888", ls=":", lw=1)
    ax.annotate(f"perfect stage 1 (Henrique's labels):\n${ref['usd_per_1000_videos']} per 1,000, garment F1 "
                f"{ref['end_to_end_f1']}", (ref["usd_per_1000_videos"], 0.66), xytext=(6, 0), textcoords="offset points",
                fontsize=8, color="#666666")
    ax.set_xlabel("Whole pipeline: USD per 1,000 videos (stage 1 on every video + garment tagging on the videos it "
                  "passes; test mix, intro price, billed)")
    ax.set_ylabel("Stage 1: video type accuracy (300 test clips; on kept videos if gated)")
    ax.set_xlim(2, 15.5)
    ax.set_ylim(0.65, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title("Whole pipeline on the same test clips: cost, video-type accuracy and garment quality (dot size)",
                 fontsize=11, loc="left", fontweight="bold")
    handles = [Line2D([], [], marker="o", color="w", markerfacecolor="#2a6fdb", markeredgecolor="black",
                      markersize=11, label="every video gets an answer"),
               Line2D([], [], marker="o", color="w", markerfacecolor="#f08a24", markeredgecolor="black",
                      markersize=11, label="confidence gate: unsure videos discarded"),
               Line2D([], [], marker="o", color="w", markerfacecolor="#cccccc", markeredgecolor="black",
                      markersize=7, label="dot size = end-to-end garment F1 (139 fashion clips)")]
    side.legend(handles=handles, loc="upper left", fontsize=9, frameon=False, title="Reading the chart",
                title_fontproperties={"weight": "bold", "size": 10})
    side.text(0, 0.62, "Stage 1 (Vassili, Decisions API)\nD: official Inditex question\nL12: short question, 0.1 frame/s\n"
              "RS7: short two-step prompt, 0.25 frame/s\nR7: two-step revised prompt, 0.25 frame/s\n"
              "R1: two-step revised prompt, 1 frame/s\n\nStage 2 (garments): whole 20 s video, Inditex's\n"
              "tagging prompt, Gemini 3.8 Flash, one call.\n\nGarment tagging is ~98% of the cost, so the\n"
              "stage 1 choice changes quality, not price:\na stage 1 that blocks fashion videos loses\ntheir "
              "garments; one that lets not-fashion\nvideos through pays to tag them.", fontsize=8.5, va="top",
              linespacing=1.4)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
