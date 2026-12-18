"""Benchmark tables and PDF of one experiment, from the saved results only (no API call). Standard library only.

    python -m bench.report --exp baseline
      -> <experiment>/benchmark.csv            one row per configuration (quality, recall per class, cost, latency)
      -> <experiment>/benchmark_per_clip.csv   one row per clip: label and every configuration's answer
      -> <experiment>/benchmark.html, benchmark.pdf (PDF if Chrome/Chromium is installed)
      -> bench/experiments/INDEX.md
bench.metrics calls it too.
"""
import csv
import html
import json
import re
import shutil
import statistics as st
import subprocess
from collections import Counter

from bench import experiments, prices
from bench.run import load_config, read_jsonl
from bench.taxonomy import POSITIVE, VIDEO_TYPES

SHORT = {"NOT_FASHION": "NOT", "FASHION_COMMENTARY": "COMMENTARY", "OUTFIT_STYLING": "OUTFIT",
         "SHOPPING_DISCOVERY": "SHOPPING", "HAUL": "HAUL", "RUNWAYS_EVENTS": "RUNWAYS"}


def f1(y, p, label):
    tp = sum(a == label and b == label for a, b in zip(y, p))
    wrong = sum((a == label) != (b == label) for a, b in zip(y, p))
    return 2 * tp / (2 * tp + wrong) if tp + wrong else None


def stamp(git):
    return git["commit"][:7] + (f"+dirty({git['diff_sha256'][:8]})" if git.get("dirty") else "") if git else "unknown"


def confidence(row):
    """Probability of the chosen video type, for models that return one (Decisions API, ensemble strategies)."""
    if row.get("confidence") is not None:
        return row["confidence"]
    answer = (row.get("raw") or {}).get("answers", {}).get("video_type") or {}
    return answer.get("confidence")


def meta(path, name):
    """(alias, approach, task) of a configuration, or of a strategy derived offline (derived.json)."""
    derived = path / name / "derived.json"
    if derived.exists():
        m = json.loads(derived.read_text())
        return m["alias"], m["approach"], m["task"]
    cfg = load_config(name)
    approach, _, task = cfg.APPROACH.partition("; ")
    return cfg.ALIAS, approach, task


def natural(alias):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", alias)]


def row_cost(r):
    return prices.cost_usd(r["usage"], r["started"]) + r.get("extra_cost_usd", 0)


def config_rows(path, split):
    """{config name: [score rows, last answer per (run, clip)]} for every scored configuration."""
    out = {}
    for folder in sorted(p for p in path.iterdir() if (p / "score.jsonl").exists()):
        rows = {(r["run"], r["clip_id"]): r for r in read_jsonl(folder / "score.jsonl")}
        out[folder.name] = list(rows.values())
    return out


def summarize(path, name, rows, split):
    alias, approach, task = meta(path, name)
    y = [r["category"] for r in rows]
    p = [r.get("video_type") or "ERROR" for r in rows]
    billed = [r for r in rows if r.get("usage")]
    cost = {id(r): row_cost(r) for r in billed}
    production = [prices.cost_usd(r["production_usage"]) + r.get("production_extra_cost_usd", 0)
                  for r in rows if r.get("production_usage")]
    group = lambda positive: [cost[id(r)] for r in billed if r["positive"] == positive]
    yb, pb = [v in POSITIVE for v in y], [v in POSITIVE for v in p]
    tp = sum(a and b for a, b in zip(yb, pb))
    tokens = lambda k: round(st.mean(r["usage"].get(k) or 0 for r in billed)) if billed and "input_tokens" in billed[0]["usage"] else ""
    ok = [r["latency_s"] for r in rows if not r.get("error") and r.get("latency_s") is not None]
    mean = lambda v: round(st.mean(v), 5) if v else ""
    out = {"alias": alias, "config": name, "approach": approach, "task": task, "split": split,
           "clips": len({r["clip_id"] for r in rows}), "runs": len({r["run"] for r in rows}),
           "accuracy": round(sum(a == b for a, b in zip(y, p)) / len(y), 3),
           "macro_f1": round(st.mean(f1(y, p, l) for l in VIDEO_TYPES if l in y or l in p), 3),
           "fashion_vs_not_accuracy": round(sum(a == b for a, b in zip(yb, pb)) / len(y), 3),
           "fashion_vs_not_f1": round(2 * tp / (2 * tp + sum(a != b for a, b in zip(yb, pb))), 3) if tp else 0.0}
    for label in VIDEO_TYPES:
        out[f"recall_{label}"] = f"{sum(a == label and b == label for a, b in zip(y, p))}/{y.count(label)}"
    out.update({"cost_per_video_positive_usd": mean(group(True)), "cost_per_video_negative_usd": mean(group(False)),
                "cost_per_1000_videos_usd": round(st.mean(cost.values()) * 1000, 2) if cost else "",
                "cost_per_1000_videos_only_questions_used_usd": round(st.mean(production) * 1000, 2) if production else "",
                "mean_latency_s": round(st.mean(ok), 1) if ok else "",
                "mean_input_tokens": tokens("input_tokens"), "mean_output_tokens": tokens("output_tokens"),
                "total_spent_usd": round(sum(cost.values()), 2),
                "failed_requests": sum(bool(r.get("error")) for r in rows),
                "unusable_answers": sum(bool(r.get("invalid")) for r in rows),
                "git": ", ".join(sorted({stamp(r.get("git")) for r in rows})),
                "first_request_utc": min(r["started_utc"] for r in rows),
                "last_request_utc": max(r["ended_utc"] for r in rows)})
    return out


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), restval="")
        w.writeheader()
        w.writerows(rows)


def build(path, baseline=None):
    # reference points of the cost chart: the default-settings run with the same taxonomy and split
    baseline = baseline or ("v5-baseline" if path.name[:10] >= "2026-12-04" else "baseline")
    from bench import ensemble
    info = experiments.load(path)
    if (path / ensemble.SOURCE / "score.jsonl").exists():   # strategies derived offline from config DE
        ensemble.derive(path, baseline)
    by_config = config_rows(path, info["split"])
    if not by_config:
        return None
    table = [summarize(path, name, rows, info["split"]) for name, rows in by_config.items()]
    most = max(r["clips"] for r in table)
    table.sort(key=lambda r: (r["clips"] < most, natural(r["alias"])))   # fewer clips go last
    full = [r["alias"] for r in table if r["clips"] == most]
    write_csv(path / "benchmark.csv", table)

    per_clip, scored = {}, {r["config"]: r["alias"] for r in table}
    for name, rows in by_config.items():
        alias = scored[name]
        for r in rows:
            if r["run"] != 0:
                continue
            d = per_clip.setdefault(r["clip_id"], {"clip_id": r["clip_id"], "label": r["category"]})
            d[alias] = r.get("video_type") or "ERROR"
            if confidence(r) is not None:
                d[f"{alias}_confidence"] = round(confidence(r), 2)
    for d in per_clip.values():
        d["wrong_in_full_configs"] = f"{sum(d.get(a) != d['label'] for a in full)}/{len(full)}"
    extra = sorted({k for d in per_clip.values() for k in d if k.endswith("_confidence")})
    fields = ["clip_id", "label", *[r["alias"] for r in table], *extra, "wrong_in_full_configs"]
    ordered = sorted(per_clip.values(), key=lambda d: (-int(d["wrong_in_full_configs"].split("/")[0]), d["label"]))
    write_csv(path / "benchmark_per_clip.csv", ordered, fields)

    points = pareto_points(path, table, full, baseline)
    write_csv(path / "pareto.csv", points)
    html_path = path / "benchmark.html"
    html_path.write_text(page(info, table, full, ordered, points))
    pdf = to_pdf(html_path)
    experiments.write_index()
    return table, pdf


def money(v):
    if v == "":
        return "–"
    v = float(v)
    return f"${v:.4f}" if v < 0.1 else f"${v:.2f}" if v < 10 else f"${v:,.0f}"


SPEC = [  # (row label, benchmark.csv column, format, True = higher is better / False = lower / None = no highlight)
    ("Quality", None, None, None),
    ("Clips scored", "clips", str, None),
    ("Runs per clip", "runs", str, None),
    ("Video type accuracy", "accuracy", "{:.2f}", True),
    ("Video type macro-F1", "macro_f1", "{:.2f}", True),
    ("Fashion vs not: accuracy", "fashion_vs_not_accuracy", "{:.2f}", True),
    ("Fashion vs not: F1", "fashion_vs_not_f1", "{:.2f}", True),
    ("Recall per class", None, None, None),
    *[(label, f"recall_{label}", str, None) for label in VIDEO_TYPES],
    ("Cost and speed", None, None, None),
    ("Cost per video, positive", "cost_per_video_positive_usd", money, False),
    ("Cost per video, negative", "cost_per_video_negative_usd", money, False),
    ("Cost per 1,000 videos", "cost_per_1000_videos_usd", money, False),
    ("Cost per 1,000, only the questions used", "cost_per_1000_videos_only_questions_used_usd", money, False),
    ("Mean latency per video (s)", "mean_latency_s", "{:.1f}", False),
    ("Mean input tokens", "mean_input_tokens", "{:,}", None),
    ("Mean output tokens (incl. thinking)", "mean_output_tokens", "{:,}", None),
    ("Total spent", "total_spent_usd", "${:.2f}", None),
    ("Reliability and provenance", None, None, None),
    ("Failed requests", "failed_requests", str, None),
    ("Unusable answers", "unusable_answers", str, None),
    ("Code version (git)", "git", str, None),
]


def fmt(spec, value):
    if value == "":
        return "–"
    if isinstance(spec, str):
        return spec.format(float(value) if "." in spec else int(value)).replace("$-", "-$")
    return spec(value)


def production_cost(r):
    """$ per 1,000 videos as it would run in production (only the questions used), else as run."""
    v = r.get("cost_per_1000_videos_only_questions_used_usd", "")
    return float(v) if v != "" else float(r["cost_per_1000_videos_usd"]) if r["cost_per_1000_videos_usd"] != "" else None


def pareto_points(path, table, full, baseline):
    """This experiment's configurations on all clips, + the baseline's Gemini configurations as reference.
    on_front: no other point is at most as expensive and at least as accurate (and better in one of them)."""
    points = [{"alias": r["alias"], "source": "this experiment", "approach": r["approach"],
               "usd_per_1000": production_cost(r), "accuracy": float(r["accuracy"])}
              for r in table if r["alias"] in full and production_cost(r) is not None]
    base = experiments.find(baseline, experiments.load(path)["split"]) if baseline else None
    if base and base != path and (base / "benchmark.csv").exists():
        rows = list(csv.DictReader((base / "benchmark.csv").open()))
        most = max(int(r["clips"]) for r in rows)
        points += [{"alias": r["alias"], "source": base.name, "approach": r["approach"],
                    "usd_per_1000": production_cost(r), "accuracy": float(r["accuracy"])}
                   for r in rows if int(r["clips"]) == most and r["alias"] not in {p["alias"] for p in points}]
    for p in points:
        p["on_front"] = not any(q is not p and q["usd_per_1000"] <= p["usd_per_1000"] and
                                q["accuracy"] >= p["accuracy"] and
                                (q["usd_per_1000"] < p["usd_per_1000"] or q["accuracy"] > p["accuracy"])
                                for q in points)
    return sorted(points, key=lambda p: p["usd_per_1000"])


def pareto_svg(points):
    """Cost (log x) vs accuracy: dots, the Pareto front as a line, direct labels. Light print colors."""
    import math
    if len(points) < 2:
        return ""
    W, H, L, R, T, B = 1000, 520, 70, 30, 20, 50
    xs = [math.log10(p["usd_per_1000"]) for p in points]
    ys = [p["accuracy"] for p in points]
    x0, x1 = min(xs) - 0.15, max(xs) + 0.25
    y0, y1 = math.floor((min(ys) - 0.02) * 20) / 20, min(1.0, math.ceil((max(ys) + 0.02) * 20) / 20)
    sx = lambda v: L + (math.log10(v) - x0) / (x1 - x0) * (W - L - R)
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Cost per 1,000 videos against accuracy">']
    y = y0
    while y <= y1 + 1e-9:   # recessive grid + y ticks
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#e7e7e7" stroke-width="1"/>'
                   f'<text x="{L - 8}" y="{sy(y) + 4:.1f}" text-anchor="end" class="tick">{y:.2f}</text>')
        y += 0.05
    for e in range(math.floor(x0), math.ceil(x1) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** e
            if x0 <= math.log10(v) <= x1:
                out.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H - B}" stroke="#e7e7e7"/>'
                           f'<text x="{sx(v):.1f}" y="{H - B + 18}" text-anchor="middle" class="tick">${v:g}</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="#c2c2c2"/>'
               f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" class="axis">USD per 1,000 videos '
               f'(log scale; only the questions each strategy needs)</text>'
               f'<text x="16" y="{(T + H - B) / 2}" text-anchor="middle" class="axis" '
               f'transform="rotate(-90 16 {(T + H - B) / 2})">Video type accuracy</text>')
    front = [p for p in points if p["on_front"]]
    out.append('<polyline fill="none" stroke="#257de0" stroke-width="2" points="' +
               " ".join(f"{sx(p['usd_per_1000']):.1f},{sy(p['accuracy']):.1f}" for p in front) + '"/>')
    placed = []
    for p in sorted(points, key=lambda p: (p["source"] == "this experiment", p["usd_per_1000"])):
        cx, cy = sx(p["usd_per_1000"]), sy(p["accuracy"])
        mine = p["source"] == "this experiment"
        fill = "#257de0" if mine else "#9c9c9c"
        label = p["alias"] + ("" if mine else " (baseline)")
        ly = cy - 9
        while any(abs(ly - py) < 11 and abs(cx - px) < 60 for px, py in placed):   # avoid label overlap
            ly -= 11
        placed.append((cx, ly))
        out.append(f'<g><title>{html.escape(label)}: {html.escape(p["approach"])} | '
                   f'${p["usd_per_1000"]:.2f} per 1,000 | accuracy {p["accuracy"]:.2f}</title>'
                   f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{5 if p["on_front"] else 4}" fill="{fill}" '
                   f'stroke="#ffffff" stroke-width="2"/>'
                   f'<text x="{cx + 7:.1f}" y="{ly:.1f}" class="lab{" front" if p["on_front"] else ""}">'
                   f'{html.escape(label)}</text></g>')
    out.append("</svg>")
    return "\n".join(out)


def page(info, table, full, per_clip, points=()):
    esc = html.escape
    labels = Counter(d["label"] for d in per_clip)
    best = {}
    for _, key, _, hi in SPEC:
        if hi is None:
            continue
        values = [float(r[key]) for r in table if r["alias"] in full and r[key] != ""]
        if values:
            best[key] = max(values) if hi else min(values)
    short = lambda text: re.sub(r"\s*\([^)]*\)", "", text)   # header without the parentheses
    head = "".join(f"<th><b>{esc(r['alias'])}</b><span>{esc(short(r['approach']))}<br><i>{esc(short(r['task']))}</i>"
                   "</span></th>" for r in table)
    body = []
    for label, key, spec, hi in SPEC:
        if key is None:
            body.append(f'<tr class="sec"><td colspan="{len(table) + 1}">{label}</td></tr>')
            continue
        cells = []
        for r in table:
            cls = "" if r["alias"] in full else "part"
            if key in best and r["alias"] in full and r[key] != "" and float(r[key]) == best[key]:
                cls += " best"
            cells.append(f'<td class="{cls}">{esc(fmt(spec, r[key]))}</td>')
        body.append(f"<tr><th>{esc(label)}</th>{''.join(cells)}</tr>")
    t0 = min(r["first_request_utc"] for r in table)
    t1 = max(r["last_request_utc"] for r in table)
    gemini_in, _, gemini_out = prices.gemini_price("global")
    unanimous = sum(d["wrong_in_full_configs"] == f"{len(full)}/{len(full)}" for d in per_clip)
    part = [r["alias"] for r in table if r["alias"] not in full]
    notes = [f"<b>Experiment</b>: {esc(info['note'])}",
             f"<b>Green</b> = best of the configurations scored on all {len(per_clip)} clips. "
             f"With {len(per_clip)} clips, one clip changes accuracy by {1 / len(per_clip):.2f}: treat smaller "
             f"differences as noise.",
             "<b>Positive</b> = the fashion types, <b>negative</b> = NOT_FASHION. "
             "Recall = clips correctly classified / clips with that label.",
             f"<b>Prices</b>: list prices in USD from bench/prices.py (Gemini 3.8 Flash global ${gemini_in:.2f} / "
             f"${gemini_out:.2f} per 1M input / output tokens; Gemini Decision 1 ${prices.DECISION_PRICES[-1][1]:.2f} "
             f"per 1M input tokens, no output tokens; Video Intelligence "
             f"${prices.VI_USD_PER_MIN['LABEL_DETECTION']:.2f} per minute per feature, rounded up per video). "
             "Free tiers ignored.",
             f"{unanimous} of the {len(per_clip)} clips are wrong in all of {', '.join(full)}."]
    if part:
        notes.insert(2, f"<b>{', '.join(part)} (grey)</b>: scored on fewer clips; not comparable with the others.")
    if any(r["task"] and "garments" in r["task"] for r in table):
        notes.append("<b>Garments</b>: configurations that also list garments are not scored on them "
                     "(no garment ground truth); their cost is included.")
    if any(r["cost_per_1000_videos_only_questions_used_usd"] != "" for r in table):
        notes.append("<b>E1-E16</b> are computed offline from DE's answers (one call with all the questions): no extra "
                     "API call. Their cost as run is DE's; <i>only the questions used</i> estimates a call with just "
                     "the questions that strategy needs (+ Gemini's cost for clips sent to it in E12, E13; + a second "
                     "call for unsure clips in E15, E16). E10, E11 are learned with 5-fold cross-validation. "
                     "Details: ensemble_summary.csv, ensemble_calibration.csv.")
    if info.get("conclusion"):
        notes.append(f"<b>Conclusion</b>: {esc(info['conclusion'])}")
    composition = ", ".join(f"{labels[t]} {t}" for t in sorted(labels, key=lambda t: -labels[t]))
    compact = "" if len(table) <= 9 else """
body { font-size: 7.6pt; } thead th b { font-size: 10pt; } thead th span { font-size: 6.2pt; }
th, td { padding: 1.6px 3px; } .notes { font-size: 6.8pt; }"""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{esc(info['id'])}</title><style>
@page {{ size: A4 landscape; margin: 10mm 12mm 8mm; }}
body {{ font-family: "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; font-size: 8.6pt; margin: 0; }}
h1 {{ font-size: 15pt; margin: 0 0 2px; }} .sub {{ color: #555; margin: 0 0 10px; font-size: 9pt; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ padding: 1.9px 6px; border-bottom: 1px solid #e3e3e3; }}
thead th {{ vertical-align: bottom; text-align: center; border-bottom: 2px solid #1d1d1f; font-weight: normal; }}
thead th b {{ display: block; font-size: 12pt; }} thead th span {{ font-size: 7pt; color: #555; line-height: 1.25; }}
tbody th {{ text-align: left; font-weight: normal; white-space: nowrap; }}
td {{ text-align: center; font-variant-numeric: tabular-nums; }}
td.best {{ font-weight: bold; background: #e6f2ea; }} td.part {{ color: #777; background: #fafafa; }}
tr.sec td {{ text-align: left; font-weight: bold; font-size: 8.5pt; text-transform: uppercase; letter-spacing: .04em;
  color: #333; padding-top: 6px; border-bottom: 1px solid #1d1d1f; background: none; }}
.notes {{ margin-top: 7px; font-size: 7.2pt; color: #444; line-height: 1.35; columns: 2; column-gap: 18px; }}
.notes p {{ margin: 0 0 3px; break-inside: avoid; }}
.pareto {{ break-before: page; }} .pareto h2 {{ font-size: 13pt; margin: 0 0 2px; }}
svg .tick {{ font-size: 11px; fill: #666666; }} svg .axis {{ font-size: 12px; fill: #666666; }}
svg .lab {{ font-size: 11px; fill: #666666; }} svg .lab.front {{ fill: #191919; font-weight: bold; }}{compact}
</style></head><body>
<h1>Video type classification benchmark — {esc(info['id'])}</h1>
<p class="sub">Split {esc(info['split'])}: {len(per_clip)} clips ({composition}), first 20 s of each clip.
Requests {t0[:16].replace('T', ' ')} – {t1[:16].replace('T', ' ')} UTC.</p>
<table><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
<div class="notes">{''.join(f'<p>{n}</p>' for n in notes)}</div>{pareto_section(points, len(per_clip))}</body></html>"""


def pareto_section(points, clips=50):
    svg = pareto_svg(points)
    if not svg:
        return ""
    front = [p["alias"] for p in points if p["on_front"]]
    return f"""<section class="pareto"><h2>Cost against accuracy</h2>
<p class="sub">Blue: this experiment; grey: the baseline's Gemini configurations. The line joins the Pareto front
({', '.join(front)}): no other point is both cheaper and more accurate. One clip changes accuracy by about
{1 / clips:.2f} on {clips} clips, so points closer than that are not different. Data: pareto.csv.</p>{svg}</section>"""


def to_pdf(html_path):
    """Print the page to PDF with a local Chrome/Chromium; None if there is none (the HTML stays)."""
    candidates = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    browser = next((shutil.which(c) for c in candidates if shutil.which(c)), None)
    if browser is None:
        return None
    pdf = html_path.with_suffix(".pdf")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)
    return pdf


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment id or short name (see bench/experiments/INDEX.md)")
    path, _ = experiments.resolve(ap.parse_args().exp)
    result = build(path)
    if result is None:
        raise SystemExit(f"{path.name}: nothing scored yet")
    table, pdf = result
    for r in table:
        print(f"{r['alias']:3s} {r['config']:26s} clips {r['clips']:3d}  acc {r['accuracy']:.2f}  "
              f"macro-F1 {r['macro_f1']:.2f}  $/1000 {r['cost_per_1000_videos_usd']}")
    print(f"-> {path}/benchmark.csv, benchmark_per_clip.csv, benchmark.html"
          + (", benchmark.pdf" if pdf else " (no Chrome/Chromium found: no PDF)"))
    print(f"-> {experiments.INDEX}")


if __name__ == "__main__":
    main()
