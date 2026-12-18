import argparse
import csv
import importlib.util

from common import HERE, eval_clips, gt, inditex_labels

spec = importlib.util.spec_from_file_location("combine1", HERE / "10_combine.py")
c1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c1)

BASE = "N1"
CANDIDATES = ["N1", "N2", "N1+VP4", "N2+VP4"]
SHOWN = ["V", "VP4"] + CANDIDATES
PICK = HERE / "out" / "dev" / "combine2_pick.txt"
c1.PLACE.update({"VP4": (-12, -20, "right"), "N2": (-10, -18, "right"), "N2+VP4": (8, -18, "left")})


def build(split):
    src = {"V": c1.tagger(HERE / "results" / split / "V.jsonl"),
           "VP4": c1.tagger(HERE / "results" / split / "VP4.jsonl"),
           "N1": c1.tagger(HERE / "results" / f"{split}_N1" / "V.jsonl"),
           "N2": c1.tagger(HERE / "results" / f"{split}_N2" / "V.jsonl")}
    ind, truth = inditex_labels(), gt()
    fashion = [c for c in eval_clips(split) if ind[c] != "NOT_FASHION"]
    ready = [n for n in src if sum(c in src[n] for c in fashion) >= 0.95 * len(fashion)]
    clips = [c for c in fashion if all(c in src[n] for n in ready)]
    preds = {name: {c: sorted(set().union(*[set(src[p][c][0]) for p in name.split("+")])) for c in clips}
             for name in SHOWN if all(p in ready for p in name.split("+"))}
    secs = sum(src["V"][c][3] for c in clips)

    def cost(name, i):
        return sum(src[p][c][i] for p in name.split("+") for c in clips) / secs * 3600
    return truth, clips, preds, cost, fashion, {n: sum(c not in src[n] for c in fashion) for n in src}


def verdict(r):
    if r["candidate"] == BASE:
        return "baseline"
    return ("improves on N1 (paired range above 0)" if r["diff_lo"] > 0 else
            "worse than N1 (paired range below 0)" if r["diff_hi"] < 0 else
            "no measurable change vs N1 (range includes 0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()
    truth, clips, preds, cost, fashion, missing = build(args.split)
    rows = c1.metrics(truth, clips, preds, cost, ref=BASE)
    md = [f"# Round 2: can the prompt fix go higher? {args.split} (rules: PROTOCOL.md, written before any N2 call)", "",
          f"{len(clips)} of {len(fashion)} {args.split} fashion clips have every answer used here (missing per "
          f"tagger: {missing}). Baseline N1; paired range = bootstrap of the per-clip difference to N1. "
          "+ = union of the two answers (two calls).", "",
          "| candidate | F1 [95%] | vs N1 [95%] | precision | recall | clothing / shoes / accessories found | "
          "grouped F1 | listed per video (GT) | USD/h no cache (billed) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['candidate']} | {r['f1']:.3f} [{r['lo']:.3f}-{r['hi']:.3f}] | "
                  + ("" if r["candidate"] == BASE else
                     f"{r['diff_vs_V']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]")
                  + f" | {r['precision']:.2f} | {r['recall']:.2f} | {r['recall_clothing']:.2f} / "
                  f"{r['recall_footwear']:.2f} / {r['recall_accessories']:.2f} | {r['grouped_f1']:.3f} | "
                  f"{r['families_per_video']} ({r['gt_families_per_video']}) | {r['usd_per_hour_nocache']:.2f} "
                  f"({r['usd_per_hour_billed']:.2f}) |")
    md.append("")
    ready = [r for r in rows if r["candidate"] in CANDIDATES]
    if args.split == "dev":
        if len(ready) == len(CANDIDATES):
            best = max(r["f1"] for r in ready)
            close = [r for r in ready if r["f1"] >= best - 0.01]
            pick = min(close, key=lambda r: r["usd_per_hour_nocache"])
            PICK.write_text(pick["candidate"] + "\n")
            md += [f"**Dev pick (highest F1; within 0.01, the cheapest): {pick['candidate']}** (F1 {pick['f1']:.3f}; "
                   f"within 0.01 of the best: {', '.join(r['candidate'] for r in close)})."
                   + (" It is N1 itself: nothing to test." if pick["candidate"] == BASE else
                      " It goes to test against N1."), ""]
        else:
            md += ["No pick yet: some candidates have no answers.", ""]
    else:
        pick = PICK.read_text().strip() if PICK.exists() else None
        md += [f"Decision rule (PROTOCOL.md): the dev pick ({pick or 'missing'}) against N1.", ""]
        for r in rows:
            if r["candidate"] == pick and pick != BASE:
                md.append(f"- **{pick} (dev pick): {verdict(r)}**, {r['diff_vs_V']:+.3f} "
                          f"[{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}].")
        if pick == BASE:
            md.append("- The dev pick is N1: no test comparison (rule).")
        md += ["- Other rows: description only.", ""]
    md += ["Known bias: the answer key was drafted with the old prompt, so added items count as wrong wherever the key "
           "missed them; the 25-video check of disputed items is the test of that.", ""]
    out = HERE / "out" / args.split
    (out / "combine2.md").write_text("\n".join(md))
    with (out / "combine2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["verdict"])
        w.writeheader()
        w.writerows({**r, "verdict": verdict(r)} for r in rows)
    c1.chart(rows, HERE / "out" / f"chart_combine2_{args.split}.png",
             f"Round 2, {len(clips)} {args.split} fashion clips: precision vs recall")
    print("\n".join(md))


if __name__ == "__main__":
    main()
