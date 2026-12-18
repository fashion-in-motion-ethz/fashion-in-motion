"""Cost / accuracy sweep: one table for every variant of the Pareto experiment. Offline: no API call.

    python -m bench.sweep --exp pareto [--baseline v5-baseline]

Reads the score.jsonl of every configuration of the experiment, plus A, B and D from the --baseline experiment
(same split, same clips: the default-settings reference of each model), and writes in the experiment folder:
  sweep_summary.csv   one row per variant: model, prompt, settings, accuracy with its 95 % range, macro-F1,
                      fashion vs not, recall per class, cost per 1,000 videos, latency, mean tokens by kind
                      (text, video, audio, agentic tool use, thinking, answer), clips fixed / broken against its
                      reference with a sign test, and whether it is on the Pareto front (all models / its model)
  sweep_front.csv     only the variants on the overall front, cheapest first
Reference of a variant = the same model and prompt with default settings (D, B, A for the official prompt;
T0, SF0, AF0 for the two-step prompt, R0 for the revised two-step). Only variants scored on every clip of the split enter the front.
"""
import argparse
import csv
import math
import statistics as st

from bench import experiments, report
from bench.run import all_configs

REFERENCE = {"L": "D", "T": "T0", "R": "R0", "RS": "R0", "SO": "B", "SF": "SF0", "AO": "A", "AF": "AF0"}
MODEL = {"D": "Decisions API", "L": "Decisions API", "T": "Decisions API", "R": "Decisions API", "B": "Gemini static", "S": "Gemini static",
         "A": "Gemini agentic"}
BASE = ("gemini_decision", "gemini_static", "gemini_agentic")


def prefix(alias):
    return alias.rstrip("0123456789")


def model(alias):
    return MODEL[alias] if alias in MODEL else MODEL[alias[0]]


def prompt(alias, task):
    return {"two_step": "two-step (F4)", "two_step_v2": "two-step revised (G1)", "two_step_short": "two-step short", "short": "short"}.get(task, "official")


def wilson(k, n, z=1.959964):
    if not n:
        return "", ""
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)


def sign_test(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def tokens(rows):
    """Mean billed tokens per request, by kind."""
    billed = [r["usage"] for r in rows if r.get("usage")]
    out = dict.fromkeys(["text", "video", "audio", "tool_use", "thinking", "answer"], "")
    if not billed:
        return out
    mean = lambda f: round(st.mean(f(u) for u in billed))
    by_modality = lambda u, m: sum(d["token_count"] for d in u.get("prompt_tokens_details") or [] if d["modality"] == m)
    if any(u.get("prompt_tokens_details") for u in billed):
        out.update(text=mean(lambda u: by_modality(u, "TEXT")), video=mean(lambda u: by_modality(u, "VIDEO")),
                   audio=mean(lambda u: by_modality(u, "AUDIO")))
    out.update(tool_use=mean(lambda u: u.get("tool_use_prompt_token_count") or 0),
               thinking=mean(lambda u: u.get("thoughts_token_count") or 0),
               answer=mean(lambda u: u.get("candidates_token_count") or 0))
    return out


def front(points, key):
    for p in points:
        p[key] = not any(q is not p and q["usd_per_1000"] <= p["usd_per_1000"] and q["accuracy"] >= p["accuracy"]
                         and (q["usd_per_1000"] < p["usd_per_1000"] or q["accuracy"] > p["accuracy"])
                         for q in points)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--baseline", default="v5-baseline", help="experiment that holds A, B and D on the same split")
    args = ap.parse_args()
    path, info = experiments.resolve(args.exp)
    split = info["split"]
    sources = [(path, None)]
    base = experiments.find(args.baseline, split) if args.baseline else None
    if base and base != path:
        sources.append((base, BASE))
    configs = all_configs()
    rows_of, summary = {}, []
    for folder, only in sources:
        for name, rows in report.config_rows(folder, split).items():
            if (only and name not in only) or name not in configs:
                continue
            cfg = configs[name]
            if cfg.ALIAS in rows_of:
                continue
            rows_of[cfg.ALIAS] = {r["clip_id"]: r for r in rows}
            s = report.summarize(folder, name, rows, split)
            s.update(alias=cfg.ALIAS, source=folder.name, model=model(cfg.ALIAS),
                     prompt=prompt(cfg.ALIAS, getattr(cfg, "TASK", "")), settings=cfg.APPROACH.split("; video type")[0])
            summary.append(s)
    most = max(s["clips"] for s in summary)
    out = []
    for s in summary:
        mine = rows_of[s["alias"]]
        correct = {c for c, r in mine.items() if r.get("video_type") == r["category"]}
        low, high = wilson(len(correct), len(mine))
        ref = REFERENCE.get(prefix(s["alias"]), "")
        row = {"alias": s["alias"], "model": s["model"], "prompt": s["prompt"], "settings": s["settings"],
               "clips": s["clips"], "accuracy": s["accuracy"], "accuracy_low": low, "accuracy_high": high,
               "macro_f1": s["macro_f1"], "fashion_vs_not_accuracy": s["fashion_vs_not_accuracy"],
               **{k: v for k, v in s.items() if k.startswith("recall_")},
               "usd_per_1000": s["cost_per_1000_videos_usd"], "mean_latency_s": s["mean_latency_s"],
               "input_tokens": s["mean_input_tokens"], "output_tokens": s["mean_output_tokens"],
               **{f"tokens_{k}": v for k, v in tokens(mine.values()).items()},
               "reference": ref, "fixed_vs_reference": "", "broke_vs_reference": "", "sign_test_p": "",
               "failed_requests": s["failed_requests"], "unusable_answers": s["unusable_answers"],
               "spent_usd": s["total_spent_usd"], "source": s["source"]}
        if ref in rows_of and len(mine) == len(rows_of[ref]):
            other = {c for c, r in rows_of[ref].items() if r.get("video_type") == r["category"]}
            fixed, broke = len(correct - other), len(other - correct)
            row.update(fixed_vs_reference=fixed, broke_vs_reference=broke, sign_test_p=sign_test(fixed, broke))
        out.append(row)
    full = [r for r in out if r["clips"] == most and r["usd_per_1000"] != "" and not r["failed_requests"]]
    front(full, "on_front")
    for m in {r["model"] for r in full}:
        front([r for r in full if r["model"] == m], "on_front_of_model")
    for r in out:
        r.setdefault("on_front", "")
        r.setdefault("on_front_of_model", "")
    out.sort(key=lambda r: (r["usd_per_1000"] == "", r["usd_per_1000"] or 0))
    report.write_csv(path / "sweep_summary.csv", out)
    report.write_csv(path / "sweep_front.csv", [r for r in out if r["on_front"] is True])
    print(f"{len(out)} variants ({len(full)} on all {most} clips) -> {path / 'sweep_summary.csv'}")
    print(f"{'':6s}{'model':16s}{'prompt':15s}{'acc':>6s}{'$/1000':>8s}{'lat s':>7s}  settings")
    for r in out:
        if r["on_front"] is True:
            print(f"{r['alias']:6s}{r['model']:16s}{r['prompt']:15s}{r['accuracy']:6.2f}{r['usd_per_1000']:8.2f}"
                  f"{r['mean_latency_s']:7.1f}  {r['settings']}")


if __name__ == "__main__":
    main()
