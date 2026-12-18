"""Pareto fronts of cost / latency vs accuracy / macro-F1, shown in MLflow (called by bench/mlflow_view.py).

A run is ON a front if no other run is at least as good on both axes and strictly better on one
(cheaper or faster AND at least as accurate). For each MLflow experiment this:
  - sets a metric per front on every run: pareto_<x>_<y> = 1 (on the front) or 0, and pareto_all3 for
    cost + latency + accuracy together  -> filter the Runs table with  metrics.pareto_cost_accuracy = 1
  - replaces the experiment's "pareto" run: pareto.html (interactive charts with readable names, hover for
    details, and a table of every configuration) + pareto.csv  -> open the run, Artifacts tab, pareto.html.
Only numbers already in MLflow are used; nothing is re-run. Needs plotly.
"""
import collections
import csv
import html
import tempfile
from pathlib import Path

FRONTS = [("cost", "accuracy"), ("latency", "accuracy"), ("cost", "macro_f1"), ("latency", "macro_f1")]
ALL3 = ("cost", "latency", "accuracy")
AXIS = {"cost": "cost per video (USD)", "latency": "mean latency per video (s)",
        "accuracy": "category accuracy", "macro_f1": "category macro-F1"}

# readable names for the benchmark aliases (side-experiment routes already have readable names)
NAMES = {
    "A": "Gemini Flash, agentic",
    "AG": "Gemini Flash, agentic + garments",
    "B": "Gemini Flash, 1 frame/s",
    "BG": "Gemini Flash, 1 frame/s + garments",
    "C": "Video Intelligence labels",
    "CG": "Video Intelligence + person detection",
    "D": "Decisions API, 1 question",
    "DG": "Decisions API, 1 question + garment questions",
    "D2": "Decisions API, 2 questions",
    "D2-lean": "Decisions API, 2 questions (short)",
    "1 call: 5 categories (D)": "Decisions API, 1 question",
    "1 call: 5 cat, NOT_FASHION if p>=0.3": "1 question, NOT_FASHION only if p >= 0.3",
    "1 call: 5 cat, NOT_FASHION if p>=0.5": "1 question, NOT_FASHION only if p >= 0.5",
    "1 call: 5 cat, NOT_FASHION if p>=0.7": "1 question, NOT_FASHION only if p >= 0.7",
    "2 calls: fashion? then 4 types": "2 calls: fashion?, then 4 types",
    "1 call, 2 questions": "Decisions API, 2 questions",
    "1 call, 2 questions (D2)": "Decisions API, 2 questions",
    "1 call, 2 questions lean (D2-lean)": "Decisions API, 2 questions (short)",
    "D2-lean only (stage 1)": "Decisions API, 2 questions (short)",
}


def front(points, minimize, maximize):
    """Indices of the non-dominated points. points: list of dicts with the metric keys."""
    keep = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            no_worse = all(q[k] <= p[k] for k in minimize) and all(q[k] >= p[k] for k in maximize)
            better = any(q[k] < p[k] for k in minimize) or any(q[k] > p[k] for k in maximize)
            if no_worse and better:
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def collect(mlflow, experiment):
    """Latest run per configuration / route, with cost, latency, accuracy, macro_f1 when present."""
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return []
    df = mlflow.search_runs([exp.experiment_id], order_by=["start_time DESC"])
    if df.empty:
        return []
    out, seen = [], set()
    for _, r in df.iterrows():
        if r.get("tags.kind") == "pareto":
            continue
        key = r.get("tags.alias") or r.get("params.alias") or r.get("tags.route") or r.get("tags.mlflow.runName")
        if not key or key in seen:
            continue
        cost = [r.get(c) for c in ("metrics.cost_per_video_positive_usd", "metrics.cost_per_video_negative_usd",
                                   "metrics.cost_per_video_usd") if c in r and r.get(c) == r.get(c)]
        about = r.get("params.approach") or r.get("params.what") or ""
        p = {"run_id": r["run_id"], "key": key,
             "name": NAMES.get(key) or (f"{key} · {about.split(';')[0][:48]}" if about and len(key) <= 12 else key),
             "about": about,
             "cost": sum(cost) / len(cost) if cost else None,
             "latency": r.get("metrics.latency_s", r.get("metrics.mean_latency_s")),
             "accuracy": r.get("metrics.accuracy"), "macro_f1": r.get("metrics.macro_f1"),
             "clips": r.get("metrics.clips_scored", r.get("metrics.clips"))}
        p = {k: (None if isinstance(v, float) and v != v else v) for k, v in p.items()}   # NaN -> None
        if p["latency"] is None and r.get("metrics.mean_latency_s") == r.get("metrics.mean_latency_s"):
            p["latency"] = r.get("metrics.mean_latency_s")
        if p["clips"] is None and r.get("metrics.clips") == r.get("metrics.clips"):
            p["clips"] = r.get("metrics.clips")
        if p["accuracy"] is None or p["cost"] is None:
            continue        # not a classification run (e.g. pool mining)
        seen.add(key)
        out.append(p)
    return out


PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
           "#bcbd22", "#17becf"]


def figure(points, x, y, on_front, title, colors):
    """One interactive chart. Each configuration has its own colour and a legend entry with its full name;
    only points on the front carry a text label; hover shows the details. Same numbers -> one dot."""
    import math
    import plotly.graph_objects as go
    groups = collections.OrderedDict()
    for i, p in enumerate(points):
        groups.setdefault((round(p[x], 9), round(p[y], 6)), []).append(i)
    fig = go.Figure()
    fr = sorted({(points[i][x], points[i][y]) for i in on_front})
    fig.add_trace(go.Scatter(x=[a for a, _ in fr], y=[b for _, b in fr], mode="lines", name="Pareto front",
                             line={"color": "#1f2937", "dash": "dash", "width": 1.3}, hoverinfo="skip"))
    k_front = 0
    for (gx, gy), idx in sorted(groups.items()):
        on = any(i in on_front for i in idx)
        names_here = list(dict.fromkeys(points[i]["name"] for i in idx))      # same config twice -> once
        name = " / ".join(names_here)
        hover = "<br><br>".join(
            f"<b>{html.escape(points[i]['name'])}</b>"
            + (f" [{html.escape(points[i]['key'])}]" if points[i]["key"] != points[i]["name"] else "")
            + (f"<br>{html.escape(points[i]['about'][:110])}" if points[i]["about"] else "") for i in idx)
        hover += (f"<br><br>{AXIS[x]}: {gx:.5f}" if x == "cost" else f"<br><br>{AXIS[x]}: {gx:.1f}") \
            + f"<br>{AXIS[y]}: {gy:.3f}" + ("<br><b>on the Pareto front</b>" if on else "<br>not on the front")
        label = "<br>".join(names_here) if on else ""
        pos = ["top center", "bottom center"][k_front % 2] if on else "top center"
        k_front += on
        fig.add_trace(go.Scatter(
            x=[gx], y=[gy], mode="markers+text" if on else "markers", text=[label], textposition=pos,
            textfont={"size": 11, "color": "#111827"}, name=(("★ " if on else "") + name),
            marker={"size": 15 if on else 11, "color": colors[points[idx[0]]["key"]][0],
                    "symbol": colors[points[idx[0]]["key"]][1] + ("" if on else "-open"),
                    "line": {"color": "#111827" if on else colors[points[idx[0]]["key"]][0], "width": 2}},
            hovertext=[hover], hoverinfo="text"))
    xs, ys = [p[x] for p in points], [p[y] for p in points]
    log = x == "cost" and min(xs) > 0 and max(xs) / min(xs) > 20
    if log:
        lo, hi = math.log10(min(xs)), math.log10(max(xs))
        pad = max(0.4, (hi - lo) * 0.25)
        fig.update_xaxes(type="log", range=[lo - pad, hi + pad])
    else:
        lo, hi = min(xs), max(xs)
        pad = max((hi - lo) * 0.3, abs(hi) * 0.05 or 0.1)
        fig.update_xaxes(range=[lo - pad, hi + pad])
    ylo, yhi = min(ys), max(ys)
    ypad = max((yhi - ylo) * 0.35, 0.02)
    fig.update_yaxes(range=[ylo - ypad, yhi + ypad], title=AXIS[y], tickformat=".0%" if y == "accuracy" else ".2f")
    fig.update_layout(title={"text": title, "font": {"size": 14}}, height=480, template="plotly_white",
                      margin={"l": 70, "r": 20, "t": 50, "b": 50}, hovermode="closest",
                      legend={"title": {"text": "click to hide / show (★ = on the front)"}, "font": {"size": 11}})
    fig.update_xaxes(title=AXIS[x] + (" (log scale)" if log else ""))
    if x == "cost":
        fig.update_xaxes(tickprefix="$", showtickprefix="all", tickformat=".4f" if log else ".5f")
    return fig


def page(experiment, n_txt, figs, rows):
    """pareto.html: short explanation, the charts, then a table of every configuration."""
    parts = [f"<h2 style='font-family:sans-serif'>Pareto fronts: {html.escape(experiment)}</h2>",
             "<p style='font-family:sans-serif;max-width:900px'>A configuration is <b>on a front</b> (filled dot, ★ in the legend) when no "
             "other one is both cheaper (or faster) and at least as accurate. Hover a point for its details. "
             + (f"<b>{html.escape(n_txt)}</b>: small accuracy gaps are noise. " if n_txt else "")
             + "Latency depends on Google's server load when each run was made.</p>"]
    for k, fig in enumerate(figs):
        parts.append(fig.to_html(full_html=False, include_plotlyjs="inline" if k == 0 else False))
    head = ["Configuration", "Short name", "What it is", "Cost / video (USD)", "Latency (s)", "Accuracy",
            "Macro-F1", "On the cost-accuracy front", "On the cost + time + accuracy front", "Note"]
    fmt = lambda v, d: "" if v is None else f"{v:.{d}f}"
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in (
            html.escape(r["name"]), html.escape(r["key"]), html.escape(r["about"][:160]), fmt(r["cost"], 5),
            fmt(r["latency"], 1), fmt(r["accuracy"], 3), fmt(r["macro_f1"], 2),
            "yes" if r.get("pareto_cost_accuracy") else "", "yes" if r.get("pareto_all3") else "",
            html.escape(r.get("note", "")))) + "</tr>"
        for r in sorted(rows.values(), key=lambda r: (-(r["accuracy"] or 0), r["cost"] or 0)))
    parts.append("<table style='font-family:sans-serif;font-size:13px;border-collapse:collapse' border='1' "
                 "cellpadding='5'><tr>" + "".join(f"<th>{h}</th>" for h in head) + f"</tr>{body}</table>")
    return "<!doctype html><html><head><meta charset='utf-8'></head><body style='margin:20px'>" + \
        "".join(parts) + "</body></html>"


def mark(mlflow, experiment):
    points = collect(mlflow, experiment)
    if len(points) < 2:
        print(f"  pareto: {experiment}: fewer than 2 runs with cost + accuracy, skipped")
        return
    client = mlflow.MlflowClient()
    counts = collections.Counter(int(p["clips"]) for p in points if p.get("clips"))
    n_txt, left_out = "", []
    rows = {p["key"]: dict(p) for p in points}
    if counts:
        n = counts.most_common(1)[0][0]
        n_txt = f"n = {n} clips, 1 clip = {100 / n:.{0 if n <= 100 else 1}f} accuracy points"
        left_out = [p for p in points if p.get("clips") and int(p["clips"]) != n]
        for p in left_out:
            rows[p["key"]]["note"] = f"not in the charts: scored on {int(p['clips'])} clips only"
        points = [p for p in points if p not in left_out]
    symbols = ["circle", "square", "diamond", "triangle-up"]           # 10 colours x 4 shapes = 40 distinct
    colors = {p["key"]: (PALETTE[i % len(PALETTE)], symbols[(i // len(PALETTE)) % len(symbols)]) for i, p in
              enumerate(sorted(points, key=lambda p: (p["cost"], p["key"])))}

    figs = []
    for x, y in FRONTS:
        usable = [p for p in points if p[x] is not None and p[y] is not None]
        if len(usable) < 2:
            continue
        on = front(usable, [x], [y])
        name = f"pareto_{x}_{y}"
        for i, p in enumerate(usable):
            client.log_metric(p["run_id"], name, 1.0 if i in on else 0.0)
            rows[p["key"]][name] = int(i in on)
        figs.append(figure(usable, x, y, set(on), f"{AXIS[y]} vs {AXIS[x]}", colors))
        print(f"  pareto {x} vs {y}: " + ", ".join(usable[i]["name"] for i in on))
    usable = [p for p in points if all(p[k] is not None for k in ALL3)]
    if len(usable) >= 2:
        on = front(usable, ["cost", "latency"], ["accuracy"])
        for i, p in enumerate(usable):
            client.log_metric(p["run_id"], "pareto_all3", 1.0 if i in on else 0.0)
            rows[p["key"]]["pareto_all3"] = int(i in on)
        print("  pareto cost + latency + accuracy: " + ", ".join(usable[i]["name"] for i in on))

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "pareto.html").write_text(page(experiment, n_txt, figs, rows), encoding="utf-8")
        cols = ["name", "key", "cost", "latency", "accuracy", "macro_f1",
                *[f"pareto_{x}_{y}" for x, y in FRONTS], "pareto_all3"]
        with (Path(tmp) / "pareto.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows.values())

        exp = mlflow.get_experiment_by_name(experiment)
        old = mlflow.search_runs([exp.experiment_id], filter_string="tags.kind = 'pareto'")
        for run_id in old["run_id"] if not old.empty else []:
            client.delete_run(run_id)                 # one current pareto run per experiment
        with mlflow.start_run(run_name="pareto", experiment_id=exp.experiment_id):
            mlflow.set_tags({"kind": "pareto", "note": "open pareto.html; on a front = no other run is cheaper/faster "
                                                       "AND at least as accurate"})
            mlflow.log_artifact(str(Path(tmp) / "pareto.html"))
            mlflow.log_artifact(str(Path(tmp) / "pareto.csv"))
