import argparse
import base64
import csv
import html
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from common import CONFIG, HERE, frames_dir_name, gt, gt_labels

COLOURS = {"new": "#2a6fdb", "existing": "#8a8f98", "reference": "#c0c4cc"}


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


KIND = {"V": ("video", "o", "#2a6fdb"), "V2": ("video", "o", "#2a6fdb"),
        "U4": ("evenly spaced frames", "s", "#f08a24"), "U8": ("evenly spaced frames", "s", "#f08a24"),
        "P4": ("YOLO keyframes", "^", "#3bb273"), "VP4": ("video + YOLO keyframes", "D", "#7b4fd6"),
        "H": ("human keyframes (ceiling)", "v", "#d14b6b")}
EXISTING = ("existing run, other prompt", "X", "#8a8f98")
LEGEND_NAMES = [("V", "whole 20 s video, 1 frame/s + audio"), ("U4 / U8", "4 / 8 evenly spaced full-resolution frames"),
                ("P4", "up to 4 YOLO keyframes (modular pipeline, as MD)"), ("VP4", "V + the same YOLO keyframes"),
                ("H", "human keyframes (not available in production)"),
                ("DG / DGF", "Decisions API, 36 yes/no garment questions (20 s / full)"),
                ("DG-ungated", "same DG answers, kept on every clip"),
                ("BG / AG", "Gemini Flash static / agentic, garment list + video type"),
                ("IH", "Inditex's method: one call per human keyframe")]


def num(v):
    return None if v in ("", None) else float(v)


def chart_cost(rows, title, group_new=False):
    pts = []
    for r in rows:
        x = num(r.get("usd_per_10s_nocache") or r["usd_per_10s_intro"])
        if x is None or x <= 0 or r["candidate"] == "V2":
            continue
        pts.append((x * 360, num(r["taxonomy_f1"]), num(r["f1_lo"]), num(r["f1_hi"]), r))
    front, best = [], -1
    for x, y, *_, r in sorted(pts, key=lambda p: (p[0], -p[1])):
        if y > best:
            front.append((x, y, r["candidate"]))
            best = y
    on_front = {n for *_, n in front}
    fig = plt.figure(figsize=(13, 5.6))
    ax = fig.add_axes([0.06, 0.12, 0.6, 0.78])
    side = fig.add_axes([0.69, 0.12, 0.3, 0.78])
    side.axis("off")
    if len(front) > 1:
        ax.plot([f[0] for f in front], [f[1] for f in front], color="#1d1f23", lw=1.6, zorder=1)
    import math
    xs_all = [p[0] for p in pts]
    lx0, lx1 = math.log10(min(xs_all)), math.log10(max(xs_all))
    pad = max(0.12 * (lx1 - lx0), 0.02)
    ax.set_xlim(10 ** (lx0 - pad), 10 ** (lx1 + pad))
    ys_all = [p[2] for p in pts] + [p[3] for p in pts]
    ax.set_ylim(min(ys_all) - 0.02, max(ys_all) + 0.03)

    def frac(x):
        return (math.log10(x) - (lx0 - pad)) / ((lx1 + pad) - (lx0 - pad))
    placed = []
    offsets = [(10, 10), (10, -18), (10, 26), (10, -34), (10, 42), (10, -50)]
    for x, y, lo, hi, r in sorted(pts, key=lambda p: (p[0], p[1])):
        kind, marker, colour = KIND.get(r["candidate"], EXISTING) if r["group"] != "existing" else EXISTING
        front_pt = r["candidate"] in on_front
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=colour, elinewidth=1, capsize=3, alpha=0.6,
                    zorder=2)
        ax.scatter([x], [y], marker=marker, s=150 if front_pt else 80, color=colour,
                   edgecolors="black" if front_pt else "white", linewidths=1.6 if front_pt else 0.8, zorder=3)
        if group_new and r["group"] == "new":
            continue
        near = sum(1 for px, py in placed if abs(frac(px) - frac(x)) < 0.08 and abs(py - y) < 0.04)
        label = f"{r['candidate']}  ${x:.2f}/h · {y:.3f}" if front_pt else r["candidate"]
        dx, dy = offsets[near % len(offsets)]
        right_side = frac(x) > 0.62
        if front_pt and not right_side:
            dy = -abs(dy) - 10
        if front and r["candidate"] == front[-1][2]:
            dy = abs(dy) + 4
        ax.annotate(label, (x, y), xytext=(-dx if right_side else dx, dy), textcoords="offset points", fontsize=10,
                    ha="right" if right_side else "left", fontweight="bold" if front_pt else "normal",
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
        placed.append((x, y))
    newp = [(x, y) for x, y, *_, r in pts if r["group"] == "new"]
    if group_new and newp:
        ax.annotate("new inputs (" + ", ".join(r["candidate"] for *_, r in pts if r["group"] == "new") + ")",
                    (min(x for x, _ in newp), max(y for _, y in newp)), xytext=(-170, 30), textcoords="offset points",
                    fontsize=9, fontweight="bold", color="#2a6fdb",
                    arrowprops={"arrowstyle": "-", "color": "#2a6fdb", "lw": 0.8})
    from matplotlib.lines import Line2D
    kinds_here = []
    for *_, r in pts:
        k = KIND.get(r["candidate"], EXISTING) if r["group"] != "existing" else EXISTING
        if k not in kinds_here:
            kinds_here.append(k)
    handles = [Line2D([], [], marker=m, color="w", markerfacecolor=c, markersize=10, label=k) for k, m, c in kinds_here]
    handles += [Line2D([], [], color="#1d1f23", lw=1.6, label="Pareto front: nothing else is cheaper and better"),
                Line2D([], [], marker="o", color="w", markerfacecolor="#cccccc", markeredgecolor="black",
                       markeredgewidth=1.6, markersize=11, label="on the front (bold label: name, cost, score)"),
                Line2D([], [], color="#888888", lw=1, label="bar: 95% bootstrap range over clips")]
    side.legend(handles=handles, loc="upper left", fontsize=9, frameon=False, title="What the model sees",
                title_fontproperties={"weight": "bold", "size": 10})
    names = [r["candidate"] for *_, r in pts]
    lines = [f"{a}: {b}" for a, b in LEGEND_NAMES if any(n in a.replace(" ", "").split("/") for n in names)]
    has_existing = any(r["group"] == "existing" for *_, r in pts)
    note = ("New inputs: same prompt (Inditex's tagging\nprompt + video note), Gemini 3.8 Flash, one call\nper video. "
            "Existing runs: their own prompts.\n" if has_existing else
            "Same prompt for every input (Inditex's tagging\nprompt + video note), Gemini 3.8 Flash, one call\nper video. ")
    side.text(0, 0.38, "Names\n" + "\n".join(lines) + "\n\n" + note + "Cost: introductory price, no cache\ndiscount "
              "(the discount depends on run order).", fontsize=8.5, va="top", family="sans-serif", linespacing=1.4)
    ax.set_xscale("log")
    ax.set_xlim(10 ** (lx0 - pad), 10 ** (lx1 + pad))
    dollars = FuncFormatter(lambda v, _: f"${v:g}")
    ax.xaxis.set_major_formatter(dollars)
    xs = [p[0] for p in pts]
    if xs and max(xs) / min(xs) < 10:
        ax.xaxis.set_minor_formatter(dollars)
    ax.set_xlabel("USD per hour of video (introductory price, no cache discount, log scale)")
    ax.set_ylabel("Taxonomy F1 (garment families, mean per clip)")
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    return png(fig)


def chart_kinds(rows):
    keep = [r for r in rows if r["group"] != "reference"]
    kinds = ["clothing", "footwear", "accessories"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.8 / len(kinds)
    for i, k in enumerate(kinds):
        vals = [num(r[f"recall_{k}"]) or 0 for r in keep]
        ax.bar([j + i * w for j in range(len(keep))], vals, width=w,
               label=f"{k} ({keep[0]['n_' + k]} in GT)", color=["#2a6fdb", "#f2a93b", "#3bb273"][i])
    ax.set_xticks([j + w for j in range(len(keep))], [r["candidate"] for r in keep], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("recall")
    ax.legend(fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"Which kinds of items each input finds ({keep[0]['clips']} clips)", fontsize=11)
    return png(fig)


def img_tag(path, h=150):
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" style="height:{h}px;margin:2px;border-radius:4px">'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--cases", type=int, default=4)
    args = ap.parse_args()
    out = HERE / "out" / args.split
    rows = list(csv.DictReader((out / "scores.csv").open()))
    per_clip = list(csv.DictReader((out / "per_clip.csv").open()))
    pairs = list(csv.DictReader((out / "paired_vs_V.csv").open())) if (out / "paired_vs_V.csv").exists() else []
    same = list(csv.DictReader((out / "scores_same_clips.csv").open())) if (out / "scores_same_clips.csv").exists() else []
    new_rows = [r for r in rows if r["group"] == "new"]
    n_new = new_rows[0]["clips"] if new_rows else "?"
    main_chart = chart_cost(new_rows, f"Same prompt and model, only the input changes ({n_new} clips; bars = 95% "
                                      f"bootstrap range over clips)") if new_rows else ""
    context_chart = chart_cost([r for r in same if r["group"] != "reference"],
                               f"Context: every prediction on the same {same[0]['clips']} clips (grey = existing "
                               f"runs with other prompts)", group_new=True) if same else ""
    labels = gt_labels()
    names = [r["candidate"] for r in rows]

    cols = [("candidate", "candidate"), ("clips", "clips"), ("taxonomy_f1", "Taxonomy F1"), ("f1_lo", "lo"),
            ("f1_hi", "hi"), ("precision", "precision"), ("recall", "recall"), ("grouped_f1", "grouped F1"),
            ("families_per_video", "families/video"), ("gt_families_per_video", "GT families/video"),
            ("usd_per_10s_intro", "USD/10 s billed"), ("usd_per_10s_nocache", "USD/10 s no cache"),
            ("usd_per_10s_list", "USD/10 s 2027"),
            ("api_s_per_10s", "API s/10 s"), ("what", "what")]
    table = ["<table><tr>" + "".join(f"<th>{h}</th>" for _, h in cols) + "</tr>"]
    for r in rows:
        cls = ' class="new"' if r["group"] == "new" else ' class="ref"' if r["group"] == "reference" else ""
        table.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(r[k]))}</td>" for k, _ in cols) + "</tr>")
    table.append("</table>")

    pair_html = "".join(f"<li><b>{p['candidate']}</b> vs V: {float(p['mean_f1_diff']):+.3f} "
                        f"[{float(p['lo']):+.3f}, {float(p['hi']):+.3f}], {p['clips']} clips: <b>{p['clear']}</b></li>"
                        for p in pairs)

    cases = []
    img_inputs = [n for n in ("U8", "U4", "P4", "H") if f"{n}_f1" in per_clip[0]]
    if "V_f1" in per_clip[0] and img_inputs:
        scored = []
        for r in per_clip:
            if r["V_f1"] == "":
                continue
            best = max(img_inputs, key=lambda n: float(r[f"{n}_f1"] or 0))
            scored.append((abs(float(r[f"{best}_f1"] or 0) - float(r["V_f1"])), best, r))
        for _, best, r in sorted(scored, key=lambda x: -x[0])[: args.cases]:
            frames = sorted((HERE / "inputs" / frames_dir_name(best) / r["clip_id"]).glob("frame_*.jpg"))[:8]
            note = labels[r["clip_id"]].get("notes") or ""
            lines = "".join(f"<li><b>{n}</b>: F1 {r[n + '_f1']}; missed: {r[n + '_missed'] or '-'}; extra: "
                            f"{r[n + '_extra'] or '-'}</li>" for n in ["V", *img_inputs] if r.get(n + "_f1", "") != "")
            cases.append(f"<div class='case'><h4>{r['clip_id'][:8]} · {r['video_type']} · {float(r['seconds']):.1f} s</h4>"
                         f"<p>GT: {r['gt'] or '(empty)'}{' · note: ' + html.escape(note) if note else ''}</p>"
                         f"<div>{''.join(img_tag(q) for q in frames)}</div><p class='small'>frames shown: {best}</p>"
                         f"<ul>{lines}</ul></div>")

    gt_n = len([c for c in gt()])
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Step 4: garment extraction input ({args.split})</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1150px;margin:24px auto;color:#1d1f23;line-height:1.45}}
table{{border-collapse:collapse;font-size:12px;margin:10px 0}}td,th{{border:1px solid #dde0e5;padding:4px 6px;vertical-align:top}}
th{{background:#f3f4f6}}tr.new td{{background:#eef4ff}}tr.ref td{{color:#888}}.case{{border:1px solid #e3e5e8;border-radius:8px;padding:8px 12px;margin:10px 0}}
.small{{font-size:12px;color:#666}}.tag{{display:inline-block;background:#eef4ff;border-radius:4px;padding:1px 6px;font-size:12px}}</style></head><body>
<h1>Step 4: what should the garment tagger see?</h1>
<p><span class="tag">experiment</span> {rows[0]['clips']} {args.split} clips with garment ground truth (of {gt_n} in Juan Carlos's GT).
Same tagger for every new input: Inditex's tagging prompt + Juan Carlos's video note (prompt v2, exactly as used to draft the
ground truth), Gemini 3.8 Flash, temperature 0, <b>one call per video</b>. Only the input changes. Blue rows/labels = new runs today;
grey = predictions that already existed. A diagnostic on a small set: not a validated result.</p>
<ul>{''.join(f"<li><b>{n}</b>: {html.escape(v['what'])}</li>" for n, v in CONFIG['inputs'].items() if n in names)}</ul>
<h2>Cost against quality: the controlled comparison</h2><img src="{main_chart}" style="width:100%">
{f'<h2>Context: the existing predictions, on the same clips</h2><img src="{context_chart}" style="width:100%">' if context_chart else ''}
<h2>All numbers</h2>{''.join(table)}
<p class="small">Source: out/{args.split}/scores.csv (4_score.py). Taxonomy F1 = mean per-clip F1 over the 36 worn families
(bench/metrics.py rule; empty vs empty = 1). Cost: bench/prices.py rules, cached input at the cache price, BG/AG/DG include
the video-type question of the same call, IH = sum of its per-image calls, PRO = the draft the GT was corrected from (biased,
reference only). API time excludes local YOLO time.</p>
<h2>Which kinds of items each input finds</h2><img src="{chart_kinds(new_rows or rows)}" style="width:100%">
<h2>Paired with the whole video (same clips)</h2><ul>{pair_html or '<li>(V not run yet)</li>'}</ul>
<p class="small">Mean difference in per-clip F1 with a 95% bootstrap range; "within noise" when the range includes 0.</p>
<h2>Where the inputs disagree most</h2>{''.join(cases) or '<p>(needs V and an image input)</p>'}
<h2>Limits</h2><ul>
<li>{rows[0]['clips']} clips: one clip moves Taxonomy F1 by about {1 / int(rows[0]['clips']):.3f}; ranges of ±0.1 are normal.</li>
<li>The ground truth was drafted by Gemini 3.1 Pro from video + human keyframes and mostly kept on correction (blind check
on 10 clips: F1 0.75). It favours Gemini inputs that look like that (V+keyframes, H) and disadvantages the Decisions API.</li>
<li>Family level only: colours, materials and other attributes are not scored.</li>
<li>The preface tells the model the clip's (human) video type, as when the GT was drafted; in production it would come from stage 1.</li>
<li>One run each, temperature 0; latency depends on the day.</li></ul>
</body></html>"""
    (out / "report.html").write_text(page)
    print("wrote", out / "report.html")


if __name__ == "__main__":
    main()
