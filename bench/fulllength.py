"""Step 6: first 20 s against the full-length video. No API call: reads finished experiments.

    python -m bench.fulllength --exp fulllength

Writes into the experiment folder:
  length_distribution.csv   per clip: full length, cropped length, seconds lost (full - 20)
  changed_decisions.csv     clips whose answer changed between the 20 s run and the full-length run
  fulllength.html           length histograms, accuracy before / after, changed decisions
Needs secrets/clips_full_durations.json (lengths read from the downloaded full videos) and the 20 s results of
the baseline experiment (D and B, same prompts and clips).

Only clips longer than 20 s get different input. For the others the two runs see the same video, so their
disagreements measure the run-to-run noise of the API: compare the changes on long clips with that noise.
"""
import argparse
import ast
import csv
import html
import json
import statistics
from collections import Counter

from bench import SECRETS, experiments
from bench.metrics import set_f1

PAIRS = [("D", "gemini_decision", "DF", "gemini_decision_full", "Decisions API"),
         ("B", "gemini_static", "BF", "gemini_static_full", "Gemini 3.8 Flash, 1 fps")]
BINS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 1e9)]
BIN_NAMES = ["0-10 s", "10-20 s", "20-30 s", "30-45 s", "45-60 s", "over 60 s"]


def preds(path, config):
    f = path / config / "predictions.csv"
    return {r["clip_id"]: r for r in csv.DictReader(f.open())} if f.exists() else {}


def garment_section(path, ids, long_ids, durations):
    """Garment extraction (DG on the first 20 s against DGF on the full video), scored on the clips that have
    garment ground truth (positives only, as bench.metrics does). Both runs are from the same experiment."""
    gt_file = path.parents[1] / "garments_gt.csv"
    before, after = preds(path, "gemini_decision_garments"), preds(path, "gemini_decision_garments_full")
    if not gt_file.exists() or len(before) < len(ids) or len(after) < len(ids):
        return ""
    gt = {r["clip_id"]: {g for g in r["garments"].split("|") if g} for r in csv.DictReader(gt_file.open())}
    sets = lambda rows, i: set(ast.literal_eval(rows[i]["garments"] or "[]"))
    scored = [i for i in ids if i in gt and before[i]["category"] != "NOT_FASHION"]
    groups = {"all clips with garment labels": scored,
              "over 20 s (input differs)": [i for i in scored if i in long_ids],
              "up to 20 s (same input: noise)": [i for i in scored if i not in long_ids]}
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    lines = []
    for g, members in groups.items():
        f_b = mean([set_f1(gt[i], sets(before, i)) for i in members])
        f_a = mean([set_f1(gt[i], sets(after, i)) for i in members])
        # is what the first 20 s found still found on the full video? (share of the 20 s garments kept)
        kept = mean([len(sets(before, i) & sets(after, i)) / len(sets(before, i)) for i in members if sets(before, i)])
        same = mean([set_f1(sets(before, i), sets(after, i)) for i in members])
        lines.append(f"<tr><td>{g}</td><td>{len(members)}</td><td>{f_b:.2f}</td><td>{f_a:.2f}</td>"
                     f"<td>{kept:.2f}</td><td>{same:.2f}</td></tr>")
    with (path / "garment_changes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "label", "full_s", "over_20s", "ground_truth", "found_20s", "found_full",
                    "f1_20s", "f1_full", "only_in_20s", "only_in_full"])
        for i in scored:
            b, a = sets(before, i), sets(after, i)
            w.writerow([i, before[i]["category"], round(durations[i]["full"], 1), i in long_ids, "|".join(sorted(gt[i])),
                        "|".join(sorted(b)), "|".join(sorted(a)), round(set_f1(gt[i], b), 2), round(set_f1(gt[i], a), 2),
                        "|".join(sorted(b - a)), "|".join(sorted(a - b))])
    return ("<h2>Garment extraction: DG (20 s) against DGF (full length)</h2><table><thead><tr><th>Clips</th><th>n</th>"
            "<th>Garment F1, 20 s</th><th>Garment F1, full</th><th>20 s garments still found on full</th>"
            "<th>Agreement 20 s vs full (F1)</th></tr></thead><tbody>" + "".join(lines) + "</tbody></table>"
            "<p class='sub'>F1 against jumeyer's garment ground truth (36 Inditex families), on fashion clips that have "
            "labels. The ground truth was drafted by Gemini Pro and corrected by hand, so it may favour Gemini. "
            "Clips the model calls NOT_FASHION get no garments, which counts against it. Per clip: garment_changes.csv.</p>")


def histogram(values, title, colour):
    counts = [sum(lo <= v < hi for v in values) for lo, hi in BINS]
    top = max(counts) or 1
    out = [f'<div class="hist"><b>{html.escape(title)}</b><svg viewBox="0 0 300 130" width="300">']
    for k, c in enumerate(counts):
        h = 90 * c / top
        out.append(f'<rect x="{12 + k * 47}" y="{105 - h:.1f}" width="38" height="{h:.1f}" fill="{colour}"/>'
                   f'<text x="{31 + k * 47}" y="{100 - h:.1f}" text-anchor="middle" class="n">{c}</text>'
                   f'<text x="{31 + k * 47}" y="120" text-anchor="middle" class="t">{BIN_NAMES[k]}</text>')
    out.append("</svg></div>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", default="fulllength")
    ap.add_argument("--baseline", default="baseline")
    args = ap.parse_args()
    path = experiments.find(args.exp, "dev")
    base = experiments.find(args.baseline, "dev")
    durations = json.loads((SECRETS / "clips_full_durations.json").read_text())
    ids = sorted(durations)
    full = [durations[i]["full"] for i in ids]
    cropped = [durations[i]["cropped"] for i in ids]
    lost = [max(0.0, f - 20.0) for f in full]
    with (path / "length_distribution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "label", "full_s", "cropped_s", "lost_s"])
        for i, a, b, c in zip(ids, full, cropped, lost):
            w.writerow([i, durations[i]["label"], round(a, 2), round(b, 2), round(c, 2)])
    long_ids = {i for i in ids if durations[i]["full"] > 20.5}
    stats = [("full length", full), ("first 20 s", cropped), ("seconds lost", [x for x in lost if x > 0])]
    stat_rows = "".join(f"<tr><td>{n}</td><td>{len(v)}</td><td>{min(v):.1f}</td><td>{statistics.median(v):.1f}</td>"
                        f"<td>{statistics.mean(v):.1f}</td><td>{max(v):.1f}</td><td>{sum(v):.0f}</td></tr>"
                        for n, v in stats)
    print(f"{len(long_ids)} of {len(ids)} clips are longer than 20 s; {sum(lost):.0f} s of {sum(full):.0f} s cut off")

    sections, changed_rows = [], []
    for before_alias, before_cfg, after_alias, after_cfg, name in PAIRS:
        b, a = preds(base, before_cfg), preds(path, after_cfg)
        if len(a) < len(ids):
            print(f"{after_alias}: only {len(a)} of {len(ids)} clips done, skipped")
            continue
        ok = lambda row: row["video_type"] == row["category"]
        acc = lambda rows: sum(ok(r) for r in rows) / len(rows)
        groups = {"all clips": ids, "clips over 20 s (input differs)": [i for i in ids if i in long_ids],
                  "clips up to 20 s (same input: run-to-run noise)": [i for i in ids if i not in long_ids]}
        lines = []
        for g, members in groups.items():
            changed = [i for i in members if b[i]["video_type"] != a[i]["video_type"]]
            fixed = sum(ok(a[i]) and not ok(b[i]) for i in changed)
            broke = sum(ok(b[i]) and not ok(a[i]) for i in changed)
            lines.append(f"<tr><td>{g}</td><td>{len(members)}</td><td>{sum(ok(b[i]) for i in members)}/{len(members)}</td>"
                         f"<td>{sum(ok(a[i]) for i in members)}/{len(members)}</td><td>{len(changed)}</td>"
                         f"<td>{fixed}</td><td>{broke}</td><td>{len(changed) - fixed - broke}</td></tr>")
        for i in ids:
            if b[i]["video_type"] != a[i]["video_type"]:
                changed_rows.append({"strategy": name, "clip_id": i, "label": b[i]["category"],
                                     "full_s": round(durations[i]["full"], 1), "over_20s": i in long_ids,
                                     "answer_20s": b[i]["video_type"], "answer_full": a[i]["video_type"],
                                     "20s_correct": ok(b[i]), "full_correct": ok(a[i])})
        cost_b, cost_a = (sum(float(r["cost_usd"] or 0) for r in x.values()) for x in (b, a))
        lat_b, lat_a = (statistics.mean(float(r["latency_s"] or 0) for r in x.values()) for x in (b, a))
        sections.append(f"<h2>{html.escape(name)}: {before_alias} (20 s) against {after_alias} (full length)</h2>"
                        f"<table><thead><tr><th>Clips</th><th>n</th><th>Correct, 20 s</th><th>Correct, full</th>"
                        f"<th>Answer changed</th><th>Fixed</th><th>Broke</th><th>Wrong either way</th></tr></thead>"
                        f"<tbody>{''.join(lines)}</tbody></table>"
                        f"<p class='sub'>Cost for the 50 clips: ${cost_b:.3f} (20 s) vs ${cost_a:.3f} (full). "
                        f"Mean latency: {lat_b:.1f} s vs {lat_a:.1f} s.</p>")
    if changed_rows:
        with (path / "changed_decisions.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(changed_rows[0]))
            w.writeheader()
            w.writerows(changed_rows)
        rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[k]))}</td>" for k in
                                        ("strategy", "clip_id", "label", "full_s", "answer_20s", "answer_full",
                                         "20s_correct", "full_correct")) + "</tr>"
                       for r in sorted(changed_rows, key=lambda r: (not r["over_20s"], r["strategy"])))
        changes = ("<h2>Clips whose answer changed</h2><table><thead><tr><th>Strategy</th><th>Clip</th><th>Label</th>"
                   "<th>Full length (s)</th><th>Answer, 20 s</th><th>Answer, full</th><th>20 s right</th>"
                   f"<th>Full right</th></tr></thead><tbody>{rows}</tbody></table>")
    else:
        changes = ""
    (path / "fulllength.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>20 s vs full length</title><style>
body {{ font-family: "Helvetica Neue", Arial, sans-serif; max-width: 1050px; margin: 24px auto; padding: 0 16px; color: #1d1d1f; }}
table {{ border-collapse: collapse; width: 100%; font-size: 10pt; }} th, td {{ padding: 4px 8px; border-bottom: 1px solid #e3e3e3; text-align: center; }}
th {{ border-bottom: 2px solid #1d1d1f; }} td:first-child {{ text-align: left; }} .sub {{ color: #555; }}
.hists {{ display: flex; gap: 12px; flex-wrap: wrap; }} .n {{ font-size: 10px; fill: #333; }} .t {{ font-size: 9px; fill: #666; }}
</style></head><body><h1>First 20 s against the full-length video</h1>
<p class="sub">50 dev clips. The benchmark sends only the first 20 s (what the labellers saw). {len(long_ids)} clips are longer; the rest are identical in both runs.</p>
<h2>Video lengths</h2><div class="hists">{histogram(full, "Original length", "#257de0")}{histogram(cropped, "First 20 s (what we send)", "#1baa8c")}{histogram([x for x in lost if x > 0], "Seconds lost (length - 20)", "#c8453d")}</div>
<table><thead><tr><th>Seconds</th><th>Clips</th><th>Min</th><th>Median</th><th>Mean</th><th>Max</th><th>Total</th></tr></thead><tbody>{stat_rows}</tbody></table>
{''.join(sections)}{garment_section(path, ids, long_ids, durations)}{changes}</body></html>""")
    print("->", path / "fulllength.html")


if __name__ == "__main__":
    main()
