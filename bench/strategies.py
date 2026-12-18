"""Strategy comparison (step 3): every strategy scored on the SAME 50 dev clips, cost and time per 10 s of video.

Reads the finished experiment folders (no API call, nothing re-run) and writes, in bench/experiments/:
  STRATEGIES.csv    one row per strategy: accuracy, macro-F1, cost and time per 10 s of video, Pareto flags, shortlist
  STRATEGIES.html   the shortlist, two 2D charts (cost-accuracy, time-accuracy), metric definitions, test descriptions
Rebuilt from scratch every time.

    python -m bench.strategies
    python -m bench.strategies --garments bench/garment_scores.csv     # alias,garment_f1 -> dot size

Fair comparison: only strategies scored on all 50 dev clips (same clips, same labels); strategies on other
clips (the 60-clip sampling experiment, the 100-clip test) are left out. Cost and time are divided by the
seconds of video in those 50 clips (their cropped 20 s copies), so a strategy is not rewarded or punished for
the clip lengths: cost per 10 s = cost per video / mean clip seconds * 10.
"""
import argparse
import csv
import html
import json
import math

from bench import experiments, report
from bench.pareto import NAMES
from bench.result import REPO

OUT_CSV = experiments.ROOT / "STRATEGIES.csv"
OUT_HTML = experiments.ROOT / "STRATEGIES.html"
SPLIT, CLIPS = "dev", 50
TAXONOMY = "team labels v1 (5 categories, before Inditex's Dec 2026 review)"
HOUR = 360   # 10-second units in one hour

FAMILIES = [   # (family, colour, what the strategy family does) - order = legend order
    ("Whole video, Decisions API", "#257de0", "The Decisions API gets the whole 20 s clip (video + audio) and one question."),
    ("Fewer frames / no audio, Decisions API", "#1baa8c", "Same question, but cheaper input: fewer frames, no audio, first seconds only, or a shorter question."),
    ("Several questions, Decisions API", "#8a5cd0", "Several questions or wordings in one call, combined offline (ensembles, two-step)."),
    ("Key frames (modular pipeline)", "#d98a1f", "Local YOLO pose / tracking picks up to 4 key frames; only those are sent, no audio."),
    ("Gemini Flash", "#c8453d", "Gemini 3.8 Flash: static 1 fps, or agentic (it chooses what to look at)."),
    ("Routing to Gemini", "#6b6b6b", "Decisions API first; the clips it is unsure about are sent to Gemini Flash."),
]
STRATEGY_FAMILY = {"D": 0, "DG": 0, "DF": 0, "DGF": 0, "BF": 4, "DE": 2, "D2": 2, "D2-lean": 2, "MD": 3, "MG": 3,
                   "A": 4, "AG": 4, "B": 4, "BG": 4, "E12": 5, "E13": 5}
for _l in range(1, 13):
    STRATEGY_FAMILY[f"L{_l}"] = 1
for _e in range(1, 17):
    STRATEGY_FAMILY.setdefault(f"E{_e}", 2)

METRICS = [
    ("Accuracy", "Share of the 50 dev clips whose video type matches the team label. One clip = 0.02, so differences "
                 "of 0.02-0.04 are noise."),
    ("Macro-F1", "Accuracy that gives each of the 5 video types the same weight (rare types count as much as common "
                 "ones). Lower than accuracy when a small type is often missed."),
    ("Cost per 10 s of video", "API cost in USD divided by the seconds of video, times 10. Local compute (YOLO, key "
                               "frames) is not priced. Ensemble strategies use the cost of the questions they actually need."),
    ("USD per hour of video", "The same cost per 10 s multiplied by 360: what one hour of video would cost."),
    ("Time per 10 s of video", "Mean API response time divided by the seconds of video, times 10. One request at a "
                               "time; local processing time for key frames is not included."),
    ("Pareto front", "A strategy is on the front if no other strategy is cheaper (or faster) AND at least as accurate."),
    ("Garment accuracy (dot size)", "Not measured yet: waiting for the garment ground truth (step 2). All dots are the "
                                    "same size until then."),
]


READABLE = {   # names for routed strategies (the approach text of these is a technical description)
    "E12": "Decisions API (13 questions), unsure clips (confidence < 0.6) go to Gemini Flash 1 fps",
    "E13": "Decisions API (13 questions), unsure clips (confidence < 0.7) go to Gemini Flash agentic",
    "DF": "Decisions API, 1 question, FULL-length video",
    "BF": "Gemini Flash, 1 frame/s, FULL-length video",
    "DGF": "Decisions API, 1 question + garment questions, FULL-length video",
}


FULL_LENGTH = {"DF", "BF", "DGF"}   # these send the original video: divide by its length, not the 20 s copy's


def full_seconds():
    d = json.loads((REPO / "secrets" / "clips_full_durations.json").read_text())
    return sum(v["full"] for v in d.values()) / len(d)


def clip_seconds():
    clips = json.loads((REPO / "secrets" / "clips_dev.json").read_text())
    assert len(clips) == CLIPS, f"expected {CLIPS} dev clips, found {len(clips)}"
    return sum(c["duration_s"] for c in clips) / len(clips)


def collect():
    """One row per strategy scored on all 50 dev clips; the oldest experiment wins when an alias repeats (D)."""
    rows, seen = [], {}
    for path in sorted(experiments.all_experiments(), key=lambda p: p.name):
        table = path / "benchmark.csv"
        if not table.exists() or experiments.load(path)["split"] != SPLIT:
            continue
        for r in csv.DictReader(table.open()):
            if int(r["clips"]) != CLIPS or r["accuracy"] == "":
                continue
            alias = r["alias"]
            if alias in seen:
                seen[alias]["also_in"].append(path.name)
                continue
            cost = report.production_cost(r)
            if cost is None:
                continue
            row = {"alias": alias, "experiment": path.name, "approach": r["approach"],
                   "accuracy": float(r["accuracy"]), "macro_f1": float(r["macro_f1"] or 0),
                   "cost_per_1000_videos": cost, "latency_s": float(r["mean_latency_s"] or 0), "also_in": []}
            seen[alias] = row
            rows.append(row)
    return rows


def front(points, cost, acc):
    return [not any(q is not p and q[cost] <= p[cost] and q[acc] >= p[acc] and (q[cost] < p[cost] or q[acc] > p[acc])
                    for q in points) for p in points]


def enrich(rows, seconds):
    full = full_seconds() if any(r["alias"] in FULL_LENGTH for r in rows) else seconds
    for r in rows:
        r["name"] = READABLE.get(r["alias"]) or NAMES.get(r["alias"], r["approach"])
        r["family"] = FAMILIES[STRATEGY_FAMILY.get(r["alias"], 2)][0]
        secs = full if r["alias"] in FULL_LENGTH else seconds
        r["usd_per_10s"] = r["cost_per_1000_videos"] / 1000 / secs * 10
        r["usd_per_hour"] = r["usd_per_10s"] * HOUR
        r["s_per_10s"] = r["latency_s"] / secs * 10
    for key, cost in (("front_cost", "usd_per_10s"), ("front_time", "s_per_10s")):
        for r, f in zip(rows, front(rows, cost, "accuracy")):
            r[key] = f
    for r, f in zip(rows, front(rows, "usd_per_10s", "macro_f1")):
        r["front_f1"] = f
    return rows


def shortlist(rows, limit=10):
    """Top strategies: the Pareto fronts (cost-accuracy, cost-macro-F1, time-accuracy), best accuracy first; the
    plain baselines D and B stay in as references. At most `limit`."""
    chosen = [r for r in rows if r["front_cost"] or r["front_f1"] or r["front_time"]]
    chosen.sort(key=lambda r: (-r["accuracy"], r["usd_per_10s"]))
    keep = chosen[:limit]
    for ref in ("D", "B"):
        r = next((x for x in rows if x["alias"] == ref), None)
        if r and r not in keep:
            keep = keep[:limit - 1] + [r]
    for r in rows:
        r["shortlist"] = r in keep
    return sorted(keep, key=lambda r: (-r["accuracy"], r["usd_per_10s"]))


def chart(rows, x, xlabel, fmt, title, front_key, size_of):
    """2D scatter (log x) of accuracy against cost or time; the front as a line; shortlist labelled."""
    W, H, L, R, T, B = 980, 520, 70, 30, 16, 52
    xs, ys = [math.log10(r[x]) for r in rows], [r["accuracy"] for r in rows]
    x0, x1 = min(xs) - 0.15, max(xs) + 0.3
    y0, y1 = math.floor((min(ys) - 0.03) * 20) / 20, min(1.0, math.ceil((max(ys) + 0.03) * 20) / 20)
    sx = lambda v: L + (math.log10(v) - x0) / (x1 - x0) * (W - L - R)
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}">']
    y = y0
    while y <= y1 + 1e-9:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#e7e7e7"/>'
                   f'<text x="{L - 8}" y="{sy(y) + 4:.1f}" text-anchor="end" class="tick">{y:.2f}</text>')
        y += 0.05
    for e in range(math.floor(x0) - 1, math.ceil(x1) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** e
            if x0 <= math.log10(v) <= x1:
                out.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T}" y2="{H - B}" stroke="#e7e7e7"/>'
                           f'<text x="{sx(v):.1f}" y="{H - B + 18}" text-anchor="middle" class="tick">{fmt(v)}</text>')
    mid = (T + H - B) / 2
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="#c2c2c2"/>'
               f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" class="axis">{html.escape(xlabel)}</text>'
               f'<text x="16" y="{mid}" text-anchor="middle" class="axis" transform="rotate(-90 16 {mid})">'
               f'Video type accuracy (50 dev clips)</text>')
    line = sorted((r for r in rows if r[front_key]), key=lambda r: r[x])
    out.append('<polyline fill="none" stroke="#257de0" stroke-width="2" points="' +
               " ".join(f"{sx(r[x]):.1f},{sy(r['accuracy']):.1f}" for r in line) + '"/>')
    placed = []
    for r in sorted(rows, key=lambda r: r["shortlist"]):
        cx, cy = sx(r[x]), sy(r["accuracy"])
        colour = next(c for f, c, _ in FAMILIES if f == r["family"])
        radius = size_of(r)
        out.append(f'<g><title>{html.escape(r["alias"])}: {html.escape(r["name"])} | {html.escape(r["family"])} | '
                   f'accuracy {r["accuracy"]:.2f} | macro-F1 {r["macro_f1"]:.2f} | {html.escape(fmt(r[x]))}</title>'
                   f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{colour}" '
                   f'fill-opacity="{1 if r["shortlist"] else .45}" stroke="#fff" stroke-width="2"/>')
        if r["shortlist"]:
            ly = cy - 10
            while any(abs(ly - py) < 12 and abs(cx - px) < 56 for px, py in placed):
                ly -= 12
            placed.append((cx, ly))
            out.append(f'<text x="{cx + 8:.1f}" y="{ly:.1f}" class="lab{" front" if r[front_key] else ""}">'
                       f'{html.escape(r["alias"])}</text>')
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def page(rows, short, seconds, garments):
    esc = html.escape
    size = (lambda r: 4 + 8 * garments[r["alias"]]) if garments else (lambda r: 6 if r["shortlist"] else 5)
    c1 = chart(rows, "usd_per_hour", "USD per hour of video (log scale)", lambda v: f"${v:g}",
               "Cost against accuracy", "front_cost", size)
    c2 = chart(rows, "s_per_10s", "API time per 10 s of video, seconds (log scale)", lambda v: f"{v:g} s",
               "Time against accuracy", "front_time", size)
    legend = "".join(f'<li><i style="background:{c}"></i><b>{esc(f)}</b>: {esc(d)}</li>' for f, c, d in FAMILIES)
    head = ("Strategy", "What it does", "Accuracy", "Macro-F1", "USD per 10 s", "USD per hour", "Time per 10 s",
            "On front")
    body = "".join(
        f"<tr><td><b>{esc(r['alias'])}</b></td><td class='l'>{esc(r['name'])}<br><span>{esc(r['approach'])}</span></td>"
        f"<td>{r['accuracy']:.2f}</td><td>{r['macro_f1']:.2f}</td><td>{r['usd_per_10s']:.5f}</td>"
        f"<td>{r['usd_per_hour']:.3f}</td><td>{r['s_per_10s']:.2f} s</td>"
        f"<td>{'cost' if r['front_cost'] else ''}{' time' if r['front_time'] else ''}"
        f"{' F1' if r['front_f1'] else ''}</td></tr>" for r in short)
    metrics = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in METRICS)
    dot = ("Dot size = garment accuracy." if garments else
           "Dot size will show garment accuracy once the garment ground truth exists (not measured yet: all dots equal).")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Strategy comparison</title><style>
body {{ font-family: "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; max-width: 1100px; margin: 24px auto; padding: 0 16px; }}
h1 {{ font-size: 20pt; margin: 0 0 4px; }} h2 {{ font-size: 14pt; margin-top: 28px; }} .sub {{ color: #555; }}
table {{ border-collapse: collapse; width: 100%; font-size: 10pt; }} th, td {{ padding: 4px 8px; border-bottom: 1px solid #e3e3e3; text-align: center; }}
th {{ border-bottom: 2px solid #1d1d1f; }} td.l {{ text-align: left; }} td span {{ color: #777; font-size: 8.5pt; }}
.tick {{ font-size: 11px; fill: #666; }} .axis {{ font-size: 12px; fill: #333; }} .lab {{ font-size: 12px; fill: #333; }} .lab.front {{ font-weight: bold; }}
ul.leg {{ list-style: none; padding: 0; }} ul.leg li {{ margin: 3px 0; }} ul.leg i {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 8px; }}
dt {{ font-weight: bold; margin-top: 8px; }} dd {{ margin: 2px 0 0 0; color: #333; }}
</style></head><body>
<h1>Which strategies are worth keeping?</h1>
<p class="sub">{len(rows)} strategies, all scored on the same {CLIPS} dev clips with the same labels ({esc(TAXONOMY)}).
Cost and time are per 10 s of video (these clips average {seconds:.1f} s), so clip length does not favour any strategy.
{CLIPS} clips: one clip = 0.02 accuracy, so small gaps are noise. Results of D vary by about 0.02 between reruns.</p>
<h2>Shortlist ({len(short)})</h2>
<table><thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead><tbody>{body}</tbody></table>
<p class="sub">Selected: every strategy on a Pareto front (cost-accuracy, cost-macro-F1, time-accuracy), best accuracy first,
plus the plain baselines D and B for reference. Labelled dots in the charts are the shortlist.</p>
<h2>Cost against accuracy</h2>{c1}
<h2>Time against accuracy</h2>{c2}
<p class="sub">Line = Pareto front. {esc(dot)} Hover a dot for the details.</p>
<ul class="leg">{legend}</ul>
<h2>What the metrics mean</h2><dl>{metrics}</dl>
<p class="sub">Not included: strategies scored on other clips (the 60-clip sampling experiment, the 100-clip test
D vs D2-lean), Video Intelligence (C, CG: 10 clips only). Source: bench/experiments/*/benchmark.csv.
Local key-frame compute is not priced.</p>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--garments", help="csv alias,garment_f1 (0-1): dot size in the charts")
    ap.add_argument("--limit", type=int, default=10, help="size of the shortlist")
    args = ap.parse_args()
    garments = {r["alias"]: float(r["garment_f1"]) for r in csv.DictReader(open(args.garments))} if args.garments else None
    seconds = clip_seconds()
    rows = enrich(collect(), seconds)
    short = shortlist(rows, args.limit)
    fields = ["alias", "name", "family", "experiment", "approach", "accuracy", "macro_f1", "usd_per_10s", "usd_per_hour",
              "s_per_10s", "cost_per_1000_videos", "latency_s", "front_cost", "front_time", "front_f1", "shortlist", "also_in"]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: -r["accuracy"]):
            w.writerow({**r, "also_in": "; ".join(r["also_in"])})
    OUT_HTML.write_text(page(rows, short, seconds, garments))
    print(f"{len(rows)} strategies on the same {CLIPS} dev clips; mean clip {seconds:.1f} s; shortlist {len(short)}")
    for r in short:
        print(f"  {r['alias']:8s} acc {r['accuracy']:.2f} F1 {r['macro_f1']:.2f} ${r['usd_per_hour']:.3f}/h "
              f"{r['s_per_10s']:.2f} s/10s  {r['name'][:60]}")
    print("->", OUT_CSV, OUT_HTML)


if __name__ == "__main__":
    main()
