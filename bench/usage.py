"""Token / minute consumption and cost per configuration, from the saved results (no API call).

    python -m bench.usage --exp <experiment>
"""
import collections

from bench import experiments, prices
from bench import run
from bench.run import read_jsonl

KEYS = ("input_tokens", "output_tokens", "thoughts_token_count", "cached_content_token_count",
        "tool_use_prompt_token_count")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment id or short name (see bench/experiments/INDEX.md)")
    RESULTS = run.use_experiment(experiments.resolve(ap.parse_args().exp)[0])
    print(f"{'config':26s} {'file':10s} {'requests':>8s} {'input tok':>11s} {'output tok':>10s} {'think tok':>10s} "
          f"{'cached tok':>10s} {'tool tok':>9s} {'VI min':>7s} {'cost USD':>9s}")
    grand = 0.0
    for folder in sorted(p for p in RESULTS.glob("*") if p.is_dir()):
        for kind in ("score", "throughput"):
            rows = [r for r in read_jsonl(folder / f"{kind}.jsonl") if r.get("usage")]
            if not rows:
                continue
            total = collections.Counter()
            for r in rows:
                total.update({k: r["usage"].get(k) or 0 for k in KEYS})
                total["video_minutes"] += r["usage"].get("video_minutes", 0)
            cost = sum(prices.cost_usd(r["usage"], r["started"]) for r in rows)
            grand += cost
            print(f"{folder.name:26s} {kind:10s} {len(rows):8d} {total['input_tokens']:11,} "
                  f"{total['output_tokens']:10,} {total['thoughts_token_count']:10,} "
                  f"{total['cached_content_token_count']:10,} {total['tool_use_prompt_token_count']:9,} "
                  f"{total['video_minutes']:7.1f} {cost:9.3f}")
    print(f"{'total':26s} {'':10s} {'':>8s} {'':>11s} {'':>10s} {'':>10s} {'':>10s} {'':>9s} {'':>7s} {grand:9.3f}")


if __name__ == "__main__":
    main()
