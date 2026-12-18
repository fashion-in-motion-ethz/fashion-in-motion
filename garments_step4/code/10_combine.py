import argparse
import csv
import importlib.util
import json
from pathlib import Path

from common import CONFIG, HERE, eval_clips, gt, inditex_labels, load_draft, price

CANDIDATES = ["N1", "V+BG", "V+BG[fa]", "N1+BG", "N1+BG[fa]"]
SHOWN = ["V", "BG"] + CANDIDATES
PICK = HERE / "out" / "dev" / "combine_pick.txt"
BLIND = HERE / "blind" / "blind_hposada.csv"
PLACE = {"BG": (-10, -20, "right"), "V+BG": (-10, 12, "right"), "N1+BG": (10, -20, "left"),
         "V+BG[fa]": (-10, -20, "right"), "N1+BG[fa]": (10, 8, "left")}


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s4 = module("4_score.py", "score4")
MODEL = CONFIG["model"]


def tagger(path):
    out = {}
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            if r.get("status") == "ok":
                out[r["clip_id"]] = (r.get("families") or [], price(MODEL, r, "intro"),
                                     price(MODEL, {**r, "cached_tokens": 0}, "intro"), float(r["seconds"]))
    return out


def bench(path):
    out = {}
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            if not r.get("error") and not r.get("invalid"):
                u = r["usage"]
                out[r["clip_id"]] = (r.get("garments") or [], s4.bench_usage_cost(u, "intro"),
                                     s4.bench_usage_cost({**u, "cached_content_token_count": 0}, "intro"))
    return out


def blind_labels():
    if not BLIND.exists():
        return {}, 0
    out, unsure = {}, 0
    for r in csv.DictReader(BLIND.open()):
        if r["unsure"].lower() == "true":
            unsure += 1
            continue
        if r["garments"] or r["nothing_to_tag"].lower() == "true":
            out[r["clip_id"]] = sorted(g for g in r["garments"].split("|") if g)
    return out, unsure


def build(split):
    V, N1 = tagger(HERE / "results" / split / "V.jsonl"), tagger(HERE / "results" / f"{split}_N1" / "V.jsonl")
    BG = bench(HERE / "results" / split / "BG23.jsonl")
    truth, ind = gt(), inditex_labels()
    fashion = [c for c in eval_clips(split) if ind[c] != "NOT_FASHION"]
    have = {"V": V, "N1": N1, "BG": BG}
    ready = [n for n in ("V", "N1", "BG") if have[n]]
    clips = [c for c in fashion if all(c in have[n] for n in ready)]
    missing = {n: sum(c not in have[n] for c in fashion) for n in ready}
    fa = {c: [f for f in BG[c][0] if s4.kind(f) in ("footwear", "accessories")] for c in clips} if BG else {}

    def parts(name):
        return name.replace("[fa]", "").split("+")

    preds = {}
    for name in SHOWN:
        if not all(p in ready for p in parts(name)):
            continue
        fams = {}
        for c in clips:
            s = set()
            for p in parts(name):
                s |= set(fa[c] if (p == "BG" and name.endswith("[fa]")) else have[p][c][0])
            fams[c] = sorted(s)
        preds[name] = fams
    secs = sum(V[c][3] for c in clips)

    def cost(name, i):
        return sum(have[p][c][i] for p in parts(name) for c in clips) / secs * 3600
    return truth, clips, preds, cost, missing, fashion


def metrics(truth, clips, preds, cost, ref="V"):
    groups = {f: g for g, fs in load_draft().FAMILY_GROUPS.items() for f in fs}
    rows = []
    f1 = {n: {c: s4.set_f1(truth[c], preds[n][c]) for c in clips} for n in preds}
    for n in preds:
        lo, hi = s4.bootstrap(f1[n], clips)
        d, dlo, dhi = s4.paired(f1[n], f1[ref], clips) if n != ref else (0.0, 0.0, 0.0)
        tp = sum(len(set(truth[c]) & set(preds[n][c])) for c in clips)
        npred = sum(len(preds[n][c]) for c in clips)
        ngold = sum(len(truth[c]) for c in clips)

        def rec(k):
            g = [(c, f) for c in clips for f in truth[c] if s4.kind(f) == k]
            return sum(f in preds[n][c] for c, f in g) / len(g) if g else float("nan")
        grouped = sum(s4.set_f1({groups.get(f, f) for f in truth[c]}, {groups.get(f, f) for f in preds[n][c]})
                      for c in clips) / len(clips)
        rows.append({"candidate": n, "clips": len(clips), "f1": round(sum(f1[n].values()) / len(clips), 3),
                     "lo": round(lo, 3), "hi": round(hi, 3), "diff_vs_V": round(d, 3), "diff_lo": round(dlo, 3),
                     "diff_hi": round(dhi, 3), "precision": round(tp / max(npred, 1), 3),
                     "recall": round(tp / max(ngold, 1), 3), "recall_clothing": round(rec("clothing"), 3),
                     "recall_footwear": round(rec("footwear"), 3), "recall_accessories": round(rec("accessories"), 3),
                     "grouped_f1": round(grouped, 3), "families_per_video": round(npred / len(clips), 2),
                     "gt_families_per_video": round(ngold / len(clips), 2),
                     "usd_per_hour_nocache": round(cost(n, 2), 2), "usd_per_hour_billed": round(cost(n, 1), 2)})
    return rows


def verdict(r):
    if r["candidate"] == "V":
        return "baseline"
    return ("improves (paired range above 0)" if r["diff_lo"] > 0 else
            "worse (paired range below 0)" if r["diff_hi"] < 0 else "no measurable change (range includes 0)")


def chart(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    rr = np.linspace(0.31, 1, 200)
    for f in (0.6, 0.7, 0.8, 0.9):
        with np.errstate(divide="ignore", invalid="ignore"):
            pp = f * rr / (2 * rr - f)
        ok = (pp > 0) & (pp <= 1.0)
        ax.plot(rr[ok], pp[ok], color="#bbbbbb", lw=0.8, zorder=0)
        ax.annotate(f"F1 {f}", (rr[ok][-1], pp[ok][-1]), fontsize=8, color="#888888", xytext=(-30, 4),
                    textcoords="offset points")
    colour = {"V": "#2a6fdb", "BG": "#8a8f98", "N1": "#3bb273"}
    for r in rows:
        c = colour.get(r["candidate"], "#7b4fd6")
        ax.scatter(r["recall"], r["precision"], s=90 + 900 * max(r["f1"] - 0.6, 0), color=c, edgecolors="black",
                   linewidths=1, zorder=3)
        dx, dy, ha = PLACE.get(r["candidate"], (8, 6, "left"))
        ax.annotate(f"{r['candidate']}  {r['f1']:.3f} · ${r['usd_per_hour_nocache']:.2f}/h",
                    (r["recall"], r["precision"]), xytext=(dx, dy), textcoords="offset points", fontsize=9.5, ha=ha,
                    fontweight="bold" if r["candidate"] in ("V", "N1") else "normal",
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
    ax.set_xlabel("recall: share of the answer key's garments that are found")
    ax.set_ylabel("precision: share of listed garments that are in the answer key")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=10.5, loc="left", fontweight="bold")
    fig.text(0.01, 0.005, "Label: name, Taxonomy F1 (mean per clip) · USD per hour of video (intro price, no cache). "
             "Grey curves: equal pooled F1 (2PR / (P + R)), a guide only. Bigger dot = higher F1. + = union of both answers; [fa] = only footwear and "
             "accessories added from BG.", fontsize=7.5, color="#555555")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()
    truth, clips, preds, cost, missing, fashion = build(args.split)
    rows = metrics(truth, clips, preds, cost)
    out = HERE / "out" / args.split
    md = [f"# Combining the precise and the eager tagger, {args.split} (rules: PROTOCOL.md, written before running)", "",
          f"{len(clips)} of {len(fashion)} {args.split} fashion clips with garment GT have every answer used here "
          f"(missing answers per tagger: {missing}). Candidates fixed beforehand: {', '.join(CANDIDATES)}; V and BG "
          "shown for reference. Paired range = bootstrap of the per-clip difference to V.", "",
          "| candidate | F1 [95%] | vs V [95%] | precision | recall | clothing / shoes / accessories found | grouped F1 "
          "| listed per video (GT) | USD/h no cache (billed) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['candidate']} | {r['f1']:.3f} [{r['lo']:.3f}-{r['hi']:.3f}] | "
                  + ("" if r["candidate"] == "V" else f"{r['diff_vs_V']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]")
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
            md += [f"**Dev pick (rule: highest F1; within 0.01, the cheapest): {pick['candidate']}** "
                   f"(F1 {pick['f1']:.3f}; within 0.01 of the best: {', '.join(r['candidate'] for r in close)}). "
                   "It goes to test together with N1.", ""]
        else:
            md += [f"No pick yet: candidates without answers: "
                   f"{', '.join(c for c in CANDIDATES if c not in [r['candidate'] for r in ready])}.", ""]
    else:
        pick = PICK.read_text().strip() if PICK.exists() else None
        md += [f"Decision rule (PROTOCOL.md): the dev pick ({pick or 'missing'}) and N1 against V on these clips.", ""]
        for r in rows:
            if r["candidate"] in (pick, "N1"):
                md.append(f"- **{r['candidate']}{' (dev pick)' if r['candidate'] == pick else ''}: {verdict(r)}**, "
                          f"{r['diff_vs_V']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}].")
        md += ["- Other merges: description only (not picked on dev).", ""]
    blind, unsure = blind_labels()
    bc = [c for c in clips if c in blind]
    if bc:
        brows = metrics(blind, bc, {n: {c: preds[n][c] for c in bc} for n in preds}, cost)
        md += [f"## Against Hugo's blind labels ({len(bc)} clips; {unsure} marked unsure left out; description)", "",
               "| candidate | F1 | precision | recall |", "|---|---|---|---|"]
        md += [f"| {r['candidate']} | {r['f1']:.3f} | {r['precision']:.2f} | {r['recall']:.2f} |" for r in brows]
        md.append("")
    else:
        md += ["Blind labels: not there yet (blind/blind_hposada.csv).", ""]
    md += ["Known bias: the answer key was drafted with V's prompt, so adding items is penalised wherever the key is "
           "incomplete; the blind labels are the check.", ""]
    (out / "combine.md").write_text("\n".join(md))
    with (out / "combine.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["verdict"])
        w.writeheader()
        w.writerows({**r, "verdict": verdict(r)} for r in rows)
    chart(rows, HERE / "out" / f"chart_combine_{args.split}.png",
          f"Garment taggers and their combinations, {len(clips)} {args.split} fashion clips: precision vs recall")
    print("\n".join(md))


if __name__ == "__main__":
    main()
