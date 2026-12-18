"""Copy experiments into a local MLflow store, to compare and plot them in the MLflow web page. No API call.

The experiment folders stay the source of truth: this only reads benchmark.csv (+ ensemble_summary.csv,
experiment.json, frozen.json / derived.json, benchmark.pdf). Same store as jcm's bench/mlflow_view.py
(sqlite:///mlflow.db + mlartifacts/ at the repo root), so his side experiments can sit next to ours.

    python -m bench.report --exp prompt-ensemble          # first: benchmark.csv
    python -m bench.mlflow_export                         # every experiment (or --exp baseline prompt-ensemble)
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # from the repo root, then http://127.0.0.1:5000

One MLflow experiment per benchmark experiment ("bench/<id>"), one run per configuration or strategy.
Rerunning skips runs already logged with the same numbers. Local only: nothing is sent anywhere.
"""
import csv
import hashlib
import json

from bench import experiments
from bench.result import REPO

TRACKING_URI = f"sqlite:///{REPO / 'mlflow.db'}"
PARAMS = ("alias", "config", "approach", "task", "split", "git", "first_request_utc", "last_request_utc")


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def rows_of(path):
    table = path / "benchmark.csv"
    rows = list(csv.DictReader(table.open())) if table.exists() else []
    extra = path / "ensemble_summary.csv"
    by_alias = {r["strategy"].split(" ")[0]: r for r in csv.DictReader(extra.open())} if extra.exists() else {}
    for r in rows:   # ensemble strategies: add fixed / broke against D, sign test, accuracy when confident
        for k, v in by_alias.get(r["alias"], {}).items():
            if k not in r and k not in ("strategy", "approach"):
                r[k] = v
    return rows


def export(mlflow, path):
    info = experiments.load(path)
    name = f"bench/{path.name}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(REPO / "mlartifacts" / path.name).as_uri())
    mlflow.set_experiment(name)
    logged = skipped = 0
    for row in rows_of(path):
        key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:16]
        if mlflow.search_runs(filter_string=f"tags.view_key = '{key}'").shape[0]:
            skipped += 1
            continue
        with mlflow.start_run(run_name=row["alias"]):
            mlflow.set_tags({"view_key": key, "experiment_id": path.name, "note": info["note"][:500],
                             "conclusion": (info.get("conclusion") or "")[:500]})
            mlflow.log_params({k: str(row.get(k, ""))[:500] for k in PARAMS})
            mlflow.log_metrics({k: v for k, v in ((k, number(row[k])) for k in row if k not in PARAMS)
                                if v is not None})
            for recall in [k for k in row if k.startswith("recall_")]:   # "2/3" -> 0.667
                hit, total = row[recall].split("/")
                if int(total):
                    mlflow.log_metric(recall, int(hit) / int(total))
            for f in (path / row["config"] / "frozen.json", path / row["config"] / "derived.json",
                      path / "experiment.json", path / "benchmark.pdf", path / "ensemble_summary.csv"):
                if f.exists():
                    mlflow.log_artifact(str(f))
        logged += 1
    print(f"{path.name}: {logged} run(s) logged, {skipped} already there")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="*", help="experiment ids or short names (default: all)")
    args = ap.parse_args()
    try:
        import mlflow
    except ImportError:
        raise SystemExit("mlflow is not installed: pip install mlflow (optional, only for this viewer)")
    mlflow.set_tracking_uri(TRACKING_URI)
    paths = [experiments.resolve(e)[0] for e in args.exp] if args.exp else experiments.all_experiments()
    for path in paths:
        export(mlflow, path)
    print(f"mlflow ui --backend-store-uri {TRACKING_URI}")


if __name__ == "__main__":
    main()
