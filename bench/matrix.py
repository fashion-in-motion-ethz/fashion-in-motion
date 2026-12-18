"""Ranking matrix (Henrique's model ranking criteria): one row per test, one column per criterion.

Reads every benchmark experiment (bench/experiments/<id>/benchmark.csv + summary.csv for throughput) and,
optionally, side experiments (folders <name>/summary.json with "route_metrics", e.g. pool_mining/experiments).
No API call. Writes:
  bench/experiments/MATRIX.csv, MATRIX.html      the matrix (sortable in the HTML)
  MLflow experiment "ranking-matrix"            one run per row, metrics named after the criteria, so the
                                                runs table IS the matrix; run "matrix" holds MATRIX.html
Rebuilt from scratch every time (the experiment folders stay the source of truth).

    python -m bench.matrix
    python -m bench.matrix --side ../garment_pipeline/pool_mining/experiments
    python -m bench.matrix --no-mlflow

Columns the benchmark has not measured yet say so ("not measured"): throughput and cost per hour need
`python -m bench.run throughput`; the taxonomy (garment) score needs garment ground truth.
Rows are comparable only within the same split and labels (columns "Split", "Clips", "Labels").
"""
import argparse
import csv
import html
import json
from pathlib import Path

from bench import experiments
from bench.result import REPO

OUT_CSV = experiments.ROOT / "MATRIX.csv"
OUT_HTML = experiments.ROOT / "MATRIX.html"
NM = "not measured"

# Henrique's criteria, in his order (column title, MLflow metric name)
CRITERIA = [
    ("Model approach", None),
    ("Videos throughput (number/h), max throughput, POSITIVE", "01 throughput positive - videos per hour"),
    ("Videos throughput (video-seconds/h), max throughput, POSITIVE", "02 throughput positive - video seconds per hour"),
    ("Cost per hour of infra (USD), POSITIVE", "03 cost per hour of infra positive - USD"),
    ("Cost per video (USD), POSITIVE", "04 cost per video positive - USD"),
    ("Videos throughput (number/h), max throughput, NEGATIVE", "05 throughput negative - videos per hour"),
    ("Videos throughput (video-seconds/h), max throughput, NEGATIVE", "06 throughput negative - video seconds per hour"),
    ("Cost per hour of infra (USD), NEGATIVE", "07 cost per hour of infra negative - USD"),
    ("Cost per video (USD), NEGATIVE", "08 cost per video negative - USD"),
    ("Type video classification score (accuracy)", "09 type video classification score - accuracy"),
    ("Taxonomy classification score (garments F1)", "10 taxonomy classification score - garments F1"),
]
CONTEXT = [
    ("Test", None), ("Experiment", None), ("Split", None), ("Clips", "clips"), ("Labels", None),
    ("Macro-F1 (type)", "macro F1 type"), ("Fashion vs not accuracy", "fashion vs not accuracy"),
    ("Type accuracy on fashion videos", "fashion only - type accuracy on real fashion videos"),
    ("Type accuracy when both say fashion", "fashion only - type accuracy when both say fashion"),
    ("Videos where both say fashion", "fashion only - videos where both say fashion"),
    ("Macro-F1 over the 4 fashion types", "fashion only - macro F1 over 4 fashion types"),
    ("Mean latency per video (s)", "mean latency - s"),
    ("Videos/h, 1 request at a time (estimate)", "estimate - videos per hour one request at a time"),
    ("Note", None),
]
SUMMARY_ROWS = {   # summary.csv (bench.metrics) row -> criterion
    "Throughput positive (videos/h)": CRITERIA[1][0], "Throughput positive (video-s/h)": CRITERIA[2][0],
    "Cost/hour at max throughput, positive (USD)": CRITERIA[3][0],
    "Throughput negative (videos/h)": CRITERIA[5][0], "Throughput negative (video-s/h)": CRITERIA[6][0],
    "Cost/hour at max throughput, negative (USD)": CRITERIA[7][0],
}


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


FASHION_TYPES = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "FASHION_COMMENTARY"]


def fashion_only(pairs):
    """(gold, predicted) pairs -> type accuracy on real fashion videos, type accuracy when both say fashion
    (fashion-filter errors left out), its number of videos, macro-F1 over the 4 fashion types."""
    real = [(g, p) for g, p in pairs if g in FASHION_TYPES]
    both = [(g, p) for g, p in real if p in FASHION_TYPES]
    f1s = []
    for t in FASHION_TYPES:
        if any(g == t for g, _ in real):
            tp = sum(g == t and p == t for g, p in real)
            wrong = sum((g == t) != (p == t) for g, p in real)
            f1s.append(2 * tp / (2 * tp + wrong) if tp + wrong else 0.0)
    return {"Type accuracy on fashion videos": sum(g == p for g, p in real) / len(real) if real else None,
            "Type accuracy when both say fashion": sum(g == p for g, p in both) / len(both) if both else None,
            "Videos where both say fashion": len(both),
            "Macro-F1 over the 4 fashion types": sum(f1s) / len(f1s) if f1s else None}


def per_clip_scores(path):
    """alias -> fashion-only scores, from benchmark_per_clip.csv (label + every configuration's answer)."""
    table = path / "benchmark_per_clip.csv"
    if not table.exists():
        return {}
    rows = list(csv.DictReader(table.open()))
    aliases = [c for c in (rows[0].keys() if rows else []) if c not in ("clip_id", "label", "label_unsure",
               "split_v2", "wrong_in_full_configs") and not c.endswith("_confidence")]
    return {a: fashion_only([(r["label"], r[a]) for r in rows if r.get(a)]) for a in aliases}


def labels_of(info):
    if info["split"] == "eval60":
        return "hposada's original labels (own 60 clips)"
    return "team labels v2 (original)"


def bench_rows():
    rows = []
    for path in experiments.all_experiments():
        info = experiments.load(path)
        table = path / "benchmark.csv"
        if not table.exists():
            continue
        thr = {}
        summary = path / "summary.csv"
        if summary.exists():   # throughput lives only in bench.metrics' summary.csv (columns "<alias>: <config>")
            with summary.open() as f:
                grid = list(csv.reader(f))
            head = grid[0]
            for line in grid[1:]:
                if line[0] in SUMMARY_ROWS:
                    for col, value in zip(head[1:], line[1:]):
                        thr.setdefault(col.split(": ", 1)[0], {})[SUMMARY_ROWS[line[0]]] = num(value)
        short = path.name.split("_", 2)[-1]
        fashion = per_clip_scores(path)
        for r in csv.DictReader(table.open()):
            garments = "garment" in (r.get("task") or "") or (r.get("config") or "").endswith("garments")
            lat = num(r.get("mean_latency_s"))
            row = {
                "Test": f"{short} · {r['alias']}", "Experiment": path.name, "Split": info["split"],
                "Clips": int(num(r["clips"]) or 0), "Labels": labels_of(info),
                CRITERIA[0][0]: r.get("approach", ""),
                CRITERIA[4][0]: num(r.get("cost_per_video_positive_usd")),
                CRITERIA[8][0]: num(r.get("cost_per_video_negative_usd")),
                CRITERIA[9][0]: num(r.get("accuracy")),
                CRITERIA[10][0]: "not measured (no garment labels yet)" if garments else "not asked (type only)",
                "Macro-F1 (type)": num(r.get("macro_f1")),
                "Fashion vs not accuracy": num(r.get("fashion_vs_not_accuracy")),
                **fashion.get(r["alias"], {}),
                "Mean latency per video (s)": lat,
                "Videos/h, 1 request at a time (estimate)": round(3600 / lat) if lat else None,
                "Note": "simulated (no own requests)" if str(r.get("simulated", "")).lower() in ("true", "1", "yes")
                        else "",
            }
            for crit in SUMMARY_ROWS.values():
                value = thr.get(r["alias"], {}).get(crit)
                row[crit] = value if value is not None else NM
            rows.append(row)
    return rows


SIDE_APPROACH = {
    "two_stage": "Decisions API routes on labelled dev+pool clips (pool_mining/two_stage.py)",
    "two_stage_lean": "Decisions API, two questions lean, dev+pool clips (pool_mining/two_stage.py)",
    "cascade": "D2-lean, then Gemini 3.8 Flash on low-confidence clips (pool_mining/cascade.py)",
}


def side_rows(folders):
    rows, seen = [], set()
    for folder in folders:
        for exp_dir in sorted(Path(folder).glob("*/")):
            summary_path = exp_dir / "summary.json"
            if not summary_path.exists():
                continue
            summary = json.loads(summary_path.read_text())
            for route, m in (summary.get("route_metrics") or {}).items():
                if route in seen:          # the same route (e.g. D) repeated as a baseline in another experiment
                    continue
                seen.add(route)
                lat = m.get("mean_latency_s")
                fixed = m.get("fixed_vs_D", m.get("fixed_vs_stage1"))
                broke = m.get("broke_vs_D", m.get("broke_vs_stage1"))
                ref = "D" if "fixed_vs_D" in m else "D2-lean"
                row = {"Test": f"{exp_dir.name} · {route}", "Experiment": f"side: {exp_dir.name}",
                       "Split": "dev+pool", "Clips": m.get("clips"), "Labels": "reviewed labels (jumeyer check)",
                       CRITERIA[0][0]: f"{route} — {SIDE_APPROACH.get(exp_dir.name, summary.get('what', ''))}",
                       CRITERIA[4][0]: m.get("cost_per_video_positive_usd"),
                       CRITERIA[8][0]: m.get("cost_per_video_negative_usd"),
                       CRITERIA[9][0]: m.get("accuracy"),
                       CRITERIA[10][0]: "not asked (type only)",
                       "Macro-F1 (type)": m.get("macro_f1"), "Fashion vs not accuracy": m.get("fashion_vs_not_accuracy"),
                       "Type accuracy on fashion videos": m.get("type_accuracy_on_fashion"),
                       "Type accuracy when both say fashion": m.get("type_accuracy_when_both_fashion"),
                       "Videos where both say fashion": m.get("n_both_fashion"),
                       "Macro-F1 over the 4 fashion types": m.get("macro_f1_fashion_types"),
                       "Mean latency per video (s)": lat,
                       "Videos/h, 1 request at a time (estimate)": round(3600 / lat) if lat else None,
                       "Note": f"+{fixed} / -{broke} clips vs {ref}" if fixed is not None else ""}
                for crit in SUMMARY_ROWS.values():
                    row[crit] = NM
                rows.append(row)
    return rows


COLUMNS = [CONTEXT[0][0], *[c for c, _ in CRITERIA], *[c for c, _ in CONTEXT[1:]]]


def fmt(col, v):
    if v is None or v == "":
        return ""
    if isinstance(v, str):
        return v
    if "Cost per video" in col:
        return f"{v:.5f}"
    if "accuracy" in col.lower() or "Macro-F1" in col:
        return f"{v:.1%}" if "accuracy" in col.lower() else f"{v:.2f}"
    if isinstance(v, float) and v.is_integer() or isinstance(v, int):
        return f"{int(v):,}"
    return f"{v:.2f}"


def write_csv(rows):
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def write_html(rows):
    head = "".join(f"<th onclick='sortBy({i})'>{html.escape(c)}</th>" for i, c in enumerate(COLUMNS))
    body = []
    for r in rows:
        cells = []
        for c in COLUMNS:
            v = r.get(c, "")
            raw = "" if v is None else (v if isinstance(v, (int, float)) else str(v))
            cls = " class='nm'" if isinstance(v, str) and (v.startswith("not ") or v == NM) else ""
            cells.append(f"<td data-v='{html.escape(str(raw))}'{cls}>{html.escape(fmt(c, v))}</td>")
        body.append(f"<tr class='split-{html.escape(str(r['Split']))}'>" + "".join(cells) + "</tr>")
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>Ranking matrix</title>
<style>
body{{font-family:-apple-system,Segoe UI,sans-serif;margin:20px;color:#111}}
p{{max-width:1000px}} table{{border-collapse:collapse;font-size:12px}}
th{{position:sticky;top:0;background:#f3f4f6;cursor:pointer;text-align:left;vertical-align:bottom;padding:6px;
border:1px solid #d1d5db;min-width:70px}}
td{{padding:5px 6px;border:1px solid #e5e7eb;vertical-align:top}}
td.nm{{color:#9ca3af;font-style:italic}}
tr.split-test td:first-child{{border-left:4px solid #1f6feb}}
tr.split-eval60 td:first-child{{border-left:4px solid #f59e0b}}
tr.split-dev+pool td:first-child{{border-left:4px solid #10b981}}
</style></head><body>
<h2>Model ranking matrix</h2>
<p>One row per test, columns = Henrique's ranking criteria, then context. Click a header to sort.
<b>Compare rows only within the same split and labels</b>: dev = 50 clips (1 clip = 2 points), test = 100 frozen
clips, dev+pool = 294 clips with the reviewed labels (left border green), eval60 = Hugo's own 60 clips (orange).
Grey italic = not measured yet: throughput and cost per hour need the throughput test; the garment score needs
garment labels. "Videos/h, 1 request at a time" is a lower-bound estimate from latency, not the max throughput.<br>
<b>Fashion-only scores</b> ignore the NOT_FASHION class: <i>type accuracy on fashion videos</i> = right type among the
videos that really are fashion (a miss to NOT_FASHION counts as wrong); <i>type accuracy when both say fashion</i> =
right type among the real fashion videos the model also called fashion (fashion-filter errors left out: how well the
4 types are told apart); <i>macro-F1 over the 4 fashion types</i> = the same per type, averaged, so rare types count
as much as common ones.</p>
<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
<script>
let dir = {{}};
function sortBy(i) {{
  const tb = document.querySelector('tbody'); const rows = [...tb.rows];
  dir[i] = !dir[i];
  rows.sort((a, b) => {{
    const x = a.cells[i].dataset.v, y = b.cells[i].dataset.v, nx = parseFloat(x), ny = parseFloat(y);
    const c = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : x.localeCompare(y);
    return dir[i] ? c : -c; }});
  rows.forEach(r => tb.appendChild(r));
}}
</script></body></html>"""
    OUT_HTML.write_text(page, encoding="utf-8")


def to_mlflow(rows):
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{REPO / 'mlflow.db'}")
    name = "ranking-matrix"
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        mlflow.create_experiment(name, artifact_location=(REPO / "mlartifacts" / name).as_uri())
        exp = mlflow.get_experiment_by_name(name)
    client = mlflow.MlflowClient()
    old = mlflow.search_runs([exp.experiment_id])
    for run_id in (old["run_id"] if not old.empty else []):
        client.delete_run(run_id)                              # rebuilt from scratch: always in sync
    keys = {c: k for c, k in CRITERIA + CONTEXT if k}
    for r in rows:
        with mlflow.start_run(run_name=r["Test"], experiment_id=exp.experiment_id):
            mlflow.log_params({"approach": str(r[CRITERIA[0][0]])[:500], "experiment": r["Experiment"],
                               "split": r["Split"], "labels": r["Labels"], "note": r.get("Note", "")[:500],
                               "not measured": ", ".join(k for c, k in CRITERIA[1:] if isinstance(r.get(c), str))[:500]})
            mlflow.set_tags({"split": r["Split"], "kind": "matrix-row"})
            mlflow.log_metrics({k: float(r[c]) for c, k in keys.items() if isinstance(r.get(c), (int, float))})
    with mlflow.start_run(run_name="matrix (open MATRIX.html)", experiment_id=exp.experiment_id):
        mlflow.set_tags({"kind": "matrix"})
        mlflow.log_artifact(str(OUT_HTML))
        mlflow.log_artifact(str(OUT_CSV))
    print(f"MLflow: experiment '{name}', {len(rows)} runs + 1 matrix run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", nargs="*", default=[], help="side experiment folders (<name>/summary.json)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    split_order = {"test": 0, "dev": 1, "dev+pool": 2, "eval60": 3}
    rows = bench_rows() + side_rows(args.side)
    rows.sort(key=lambda r: (split_order.get(r["Split"], 9), r["Experiment"], -(r[CRITERIA[9][0]] or 0)))
    write_csv(rows)
    write_html(rows)
    print(f"{len(rows)} rows -> {OUT_CSV.relative_to(REPO)}, {OUT_HTML.relative_to(REPO)}")
    if not args.no_mlflow:
        to_mlflow(rows)


if __name__ == "__main__":
    main()
