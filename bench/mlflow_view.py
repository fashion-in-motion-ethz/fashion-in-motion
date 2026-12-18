"""MLflow as a VIEWER of results that already exist (no API call, nothing re-run, nothing changed).

The files stay the source of truth. Benchmark experiments go to MLflow with bench/mlflow_export.py; this script
adds the side experiments (<name>/frozen.json + summary.json) and the Pareto fronts of every experiment.
Rerun it any time: runs already logged are skipped, Pareto runs are replaced.

    python -m bench.mlflow_export                       # first: the benchmark experiments (vdepalma)
    python -m bench.mlflow_view --experiments ../garment_pipeline/pool_mining/experiments \
        ../garment_pipeline/audio_routing/experiments    # + side experiments and Pareto fronts everywhere
    python -m bench.matrix --side ../garment_pipeline/pool_mining/experiments   # + the ranking matrix
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # from the repo root, then open http://127.0.0.1:5000

Each experiment also gets Pareto fronts (bench/pareto.py): a "pareto" run with one chart per front
(Artifacts tab) and pareto_* flags (1 = on the front) on every run.

Local only: mlflow.db and mlartifacts/ are gitignored and nothing is sent anywhere.
MLflow experiments: "bench/<id>" (mlflow_export), "side-experiments", "ranking-matrix" (bench.matrix).
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

def use_experiment(mlflow, name):
    """Artifacts (frozen.json, confusion.csv...) go to <repo>/mlartifacts, wherever the script is run from."""
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(REPO / "mlartifacts" / name).as_uri())
    mlflow.set_experiment(name)


def view_key(*parts):
    """Short fingerprint of what identifies a logged run (safe inside an MLflow filter string)."""
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def already_logged(mlflow, experiment, key):
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return False
    runs = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.view_key = '{key}'", max_results=1)
    return runs["run_id"].iloc[0] if len(runs) else None


def flat_numbers(d, prefix=""):
    """Numeric leaves of a nested dict; 'a/b' strings like '76/111' become fractions."""
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat_numbers(v, f"{name}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[name] = float(v)
        elif isinstance(v, str) and re.fullmatch(r"\d+/\d+", v):
            a, b = map(int, v.split("/"))
            out[name] = a / b if b else 0.0
    return out


def two_stage_rows(lines):
    """Rows of the two_stage report table -> {route: metrics}."""
    out = {}
    for line in lines:
        m = re.match(r"(.+?)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)\s+\+(\d+) / -(\d+)",
                     line)
        if m:
            route = m.group(1).strip()
            out[route] = {"accuracy": float(m.group(2)) / 100, "macro_f1": float(m.group(3)),
                          "fashion_accuracy": float(m.group(4)) / 100, "type_accuracy_on_fashion": float(m.group(5)) / 100,
                          "cost_per_video_usd": float(m.group(6)), "latency_s": float(m.group(7)),
                          "fixed_vs_D": int(m.group(8)), "broke_vs_D": int(m.group(9))}
    return out


def log_side(mlflow, folders):
    use_experiment(mlflow, "side-experiments")
    for folder in folders:
        for exp_dir in sorted(Path(folder).glob("*/")):
            frozen_path, summary_path = exp_dir / "frozen.json", exp_dir / "summary.json"
            if not (frozen_path.exists() and summary_path.exists()):
                continue
            frozen, summary = json.loads(frozen_path.read_text()), json.loads(summary_path.read_text())
            routes = two_stage_rows(summary.get("results_table", [])) or {"": None}
            n = next((int(m.group(1)) for line in summary.get("results_table", [])
                      if (m := re.match(r"(\d+) clips", line))), None)
            for route, metrics in routes.items():
                run_name = exp_dir.name + (f" · {route}" if route else "")
                key = view_key("side", exp_dir.name, route, frozen["sha256"], summary.get("run_utc"))
                old = already_logged(mlflow, "side-experiments", key)
                if old:
                    if n and metrics and "metrics.clips_scored" not in mlflow.get_run(old).data.metrics:
                        mlflow.MlflowClient().log_metric(old, "clips_scored", n)   # added later: clip count
                    print(f"  already logged: {run_name}")
                    continue
                with mlflow.start_run(run_name=run_name):
                    mlflow.set_tags({"view_key": key, "source": f"{Path(folder).resolve().parent.name}/experiments/"
                                     f"{exp_dir.name}/summary.json", "experiment": exp_dir.name, "route": route})
                    mlflow.log_params({"model": frozen["frozen"].get("model"), "frozen_sha256": frozen["sha256"][:12],
                                       "what": summary.get("what", "")[:250], "script": summary.get("script", "")[:250],
                                       "git": str(frozen.get("git", {}).get("commit"))[:40]})
                    if metrics and n:
                        metrics = {**metrics, "clips_scored": n}
                    mlflow.log_metrics(metrics or flat_numbers({**summary.get("results", {}),
                                                                **{k: v for k, v in summary.items() if k == "cost_usd"}}))
                    mlflow.log_artifact(str(frozen_path))
                    mlflow.log_artifact(str(summary_path))
                print(f"  logged {run_name}")


def main():
    """Side experiments + Pareto fronts. Benchmark experiments are logged by bench/mlflow_export.py
    (vdepalma, experiment folders); this adds the side experiments and a pareto run to every experiment."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="*", default=[],
                    help="folders with <name>/frozen.json + summary.json (e.g. ../garment_pipeline/pool_mining/experiments)")
    ap.add_argument("--tracking-uri", default=f"sqlite:///{REPO / 'mlflow.db'}")
    args = ap.parse_args()

    import mlflow
    from bench import pareto
    mlflow.set_tracking_uri(args.tracking_uri)
    print(f"MLflow store: {args.tracking_uri}")
    if args.experiments:
        print("side-experiments:")
        log_side(mlflow, args.experiments)
    for exp in mlflow.search_experiments():
        if exp.name.startswith("bench/") or exp.name == "side-experiments":
            print(f"{exp.name}:")
            pareto.mark(mlflow, exp.name)
    print(f"\nview: mlflow ui --backend-store-uri {args.tracking_uri}")


if __name__ == "__main__":
    main()
