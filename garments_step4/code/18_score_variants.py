import csv
import importlib.util
import json
import sys

from common import HERE, gt, price

spec = importlib.util.spec_from_file_location("chart_all", HERE / "12_chart_all.py")
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)

VARIANTS = {
    "N1": "3.8 Flash, model default thinking (MEDIUM): the baseline",
    "N1_low": "3.8 Flash, thinking LOW",
    "N1_low2": "3.8 Flash, thinking LOW, identical repeat of N1_low (addendum)",
    "N1_high": "3.8 Flash, thinking HIGH",
    "N1_lite": "3.5 Flash-Lite, its default thinking (MINIMAL)",
    "N1_h4low": "Gemini 4 Hydrogen, thinking LOW",
}
NO_LOSS = {"N1_low", "N1_lite", "N1_low2"}
REPORTED = {"N1_h4low", "N1_high"}
MARGIN = -0.03


def load(tag):
    path = HERE / "results" / f"test_{tag}" / "V.jsonl"
    out = {}
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            if r.get("status") == "ok":
                out[r["clip_id"]] = r
    return out


def verdict(tag, d, lo, hi):
    if tag in NO_LOSS:
        return ("no loss (range above -0.03)" if lo > MARGIN else "loss (range below 0)" if hi < 0
                else "unclear (range reaches below -0.03)")
    if tag in REPORTED:
        return "reported: difference with its range"
    return "description"


def tokens():
    for t in VARIANTS:
        path = HERE / "results" / f"test_{t}" / "V.jsonl"
        if not path.exists():
            continue
        rs = [json.loads(x) for x in path.read_text().splitlines()]
        ok = [r for r in rs if r.get("status") == "ok"]
        bad = [r.get("status") for r in rs if r.get("status") != "ok"]
        mean = lambda k: round(sum(r.get(k, 0) or 0 for r in ok) / max(len(ok), 1))
        print(f"{t:9s} answers {len(rs):3d}, ok {len(ok):3d}, not ok {bad[:3]}; mean thinking {mean('thinking_tokens'):,}, "
              f"output {mean('output_tokens'):,}, input {mean('input_tokens'):,}; families/clip "
              f"{sum(len(r.get('families') or []) for r in ok) / max(len(ok), 1):.1f}")


def main():
    if "--tokens" in sys.argv:
        return tokens()
    rows_t3, clips, _, _ = ca.build("test")
    truth = gt()
    ans = {t: load(t) for t in VARIANTS}
    ready = [t for t in VARIANTS if ans[t]]
    if "N1" not in ready:
        raise SystemExit("results/test_N1/V.jsonl not found")
    rows = []
    for t in ready:
        both = [c for c in clips if c in ans[t] and c in ans["N1"]]
        f1 = {c: ca.s4.set_f1(truth[c], ans[t][c].get("families") or []) for c in both}
        f1_n1 = {c: ca.s4.set_f1(truth[c], ans["N1"][c].get("families") or []) for c in both}
        lo, hi = ca.s4.bootstrap(f1, both)
        d, dlo, dhi = ca.s4.paired(f1, f1_n1, both) if t != "N1" else (0.0, 0.0, 0.0)
        tp = sum(len(set(truth[c]) & set(ans[t][c].get("families") or [])) for c in both)
        npred = sum(len(ans[t][c].get("families") or []) for c in both)
        ngold = sum(len(truth[c]) for c in both)
        secs = sum(float(ans[t][c]["seconds"]) for c in both)
        rs = [ans[t][c] for c in both]

        def per_hour(tier, cache=True):
            return sum(price(r["model"], r if cache else {**r, "cached_tokens": 0}, tier) for r in rs) / secs * 3600
        n = len(rs)
        rows.append({
            "tag": t, "what": VARIANTS[t], "model": rs[0]["model"], "thinking": rs[0].get("thinking_level", "default"),
            "clips": len(both), "missing": len(clips) - len(both), "f1": round(sum(f1.values()) / n, 3),
            "lo": round(lo, 3), "hi": round(hi, 3), "diff_vs_N1": round(d, 3), "diff_lo": round(dlo, 3),
            "diff_hi": round(dhi, 3), "precision": round(tp / max(npred, 1), 3), "recall": round(tp / max(ngold, 1), 3),
            "usd_h_nocache": round(per_hour("intro", cache=False), 2), "usd_h_billed": round(per_hour("intro"), 2),
            "usd_h_list2027_billed": round(per_hour("list"), 2),
            "thinking_tokens": round(sum(r.get("thinking_tokens", 0) for r in rs) / n),
            "output_tokens": round(sum(r.get("output_tokens", 0) for r in rs) / n),
            "latency_s": round(sum(r.get("latency_s", 0) for r in rs) / n, 1),
            "verdict": verdict(t, d, dlo, dhi) if t != "N1" else "baseline"})
    out = HERE / "out" / "test"
    with (out / "variants.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Round 3: thinking level and model, test (rules: PROTOCOL.md, written before any call)", "",
          f"Same {len(clips)} test clips as Table 3 (clips without an answer from a variant are dropped from its "
          "paired comparison and counted under 'missing'). Paired range = bootstrap of the per-clip F1 difference "
          "to N1. Costs: USD per hour of video at introductory prices (no cache = Table 3's unit; billed = with the "
          "cache discount), and billed at list prices from 2027.", "",
          "| tag | what changes | clips (missing) | F1 [95%] | vs N1 [95%] | P | R | $/h no cache | $/h billed | "
          "$/h billed 2027 | thinking tok | output tok | latency s | verdict |", "|" + "---|" * 14]
    for r in rows:
        md.append(f"| {r['tag']} | {r['what']} | {r['clips']} ({r['missing']}) | {r['f1']:.3f} [{r['lo']:.3f}, "
                  f"{r['hi']:.3f}] | {r['diff_vs_N1']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | "
                  f"{r['precision']:.2f} | {r['recall']:.2f} | {r['usd_h_nocache']:.2f} | {r['usd_h_billed']:.2f} | "
                  f"{r['usd_h_list2027_billed']:.2f} | {r['thinking_tokens']:,} | {r['output_tokens']:,} | "
                  f"{r['latency_s']} | {r['verdict']} |")
    md += ["", "Known bias: the answer key was drafted by Gemini 3.1 Pro; a model that finds garments the key missed "
           "is counted wrong, so a newer model's gain is a lower bound. Latency: mean seconds per call with the "
           "run's own parallel workers (not comparable across runs made at different times of day)."]
    (out / "variants.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
