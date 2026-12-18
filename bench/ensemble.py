"""Ensemble strategies on config DE (14 Decisions API questions in one call per clip). Offline: no API call.

    python -m bench.ensemble --exp prompt-ensemble [--baseline baseline]

Reads <experiment>/gemini_decision_ensemble/score.jsonl and writes one folder per strategy
(<experiment>/ensemble_E*/score.jsonl + derived.json), so bench.report / bench.metrics show each strategy as a
column next to D and DE. Also writes <experiment>/ensemble_summary.csv (accuracy, fixed / broke against D,
sign test, accuracy when only the most confident clips are kept, cost as run and with only the questions used).

Every strategy, its members and its parameters are fixed here BEFORE the paid run (they are part of the
frozen code): nothing is chosen by looking at the results. The two learned strategies (E10, E11) are scored
with 5-fold cross-validation only: each clip is predicted by a model that never saw it.

    DE   D's question, asked inside the 13-question call (check: same answers as D alone?)
    E1   mean of the 5 wordings (official, intent, retailer, contrastive, examples)
    E2   E1, each wording weighted by its own confidence
    E3   product of the 5 wordings (a class wins only if the wordings agree)
    E4   soft two-step: P(NOT) = P(not fashion), P(type) = P(fashion) x P(type | fashion)   (jcm's D2-lean, soft)
    E5   mean of the 5 wordings + E4
    E6   one yes/no question per class, normalized
    E7   mean of the 5 wordings + E6
    E8   mean of everything: 5 wordings + E4 + E6
    E9   E8, but if its top two are the pair of _decision_common.PAIR_TYPES, the pair question decides
    E10  E8 + one bias per class, learned (cross-validated)
    E11  logistic regression on all the probabilities, learned (cross-validated)
    E12  E8, clips with confidence < 0.6 go to Gemini static (B), answers from the --baseline experiment
    E13  E8, clips with confidence < 0.7 go to Gemini agentic (A), answers from the --baseline experiment
    E14  D's question, NOT_FASHION whenever P(NOT_FASHION) >= 0.3 (jcm's threshold, not tuned here)
    E15  D's question first (1-question call); if its confidence < 0.7, a second call with E8's questions -> E8
    E16  same, but the second call when D's top two answers are less than 0.2 apart
Thresholds of E12-E16 were fixed before looking at any DE result (E14-E16 added 2026-11-30 while DE was running).
Also writes ensemble_calibration.csv: accuracy per confidence band (is "0.8 confident" right 80 % of the time?).
"""
import csv
import json
import math
import random
import shutil
import statistics as st

from bench import experiments, prices
from bench.configs import _decision_common as d
from bench.run import read_jsonl
from bench.taxonomy import VIDEO_TYPES

SOURCE = "gemini_decision_ensemble"
WORDINGS = ["video_type", "intent", "retailer", "contrastive", "examples"]
TWO_STEP = ["is_fashion", "fashion_type"]
OVR = [f"is_{t.lower()}" for t in VIDEO_TYPES]
PAIR = d.PAIR_NAME
FOLDS, SEED, EPS = 5, 0, 1e-6
ESCALATE = {"E12": ("gemini_static", 0.6), "E13": ("gemini_agentic", 0.7)}   # fixed before the run
NOT_THRESHOLD = 0.3                                                          # E14 (jcm, pool_mining/two_stage)
ROUTED = {"E15": ("confidence", 0.7), "E16": ("margin", 0.2)}                 # D first, E8 only when unsure
BANDS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]


# ---- distributions over VIDEO_TYPES from the raw answers ----------------------------------------------------
def norm(p):
    s = sum(p)
    return [x / s for x in p] if s > 0 else [1 / len(p)] * len(p)


def choice(a, key):
    probs = a[key]["probabilities"]
    return norm([probs.get(t, 0.0) for t in VIDEO_TYPES])


def two_step(a):
    fashion, types = a["is_fashion"]["probabilities"], a["fashion_type"]["probabilities"]
    return norm([fashion.get("NOT_FASHION", 0.0) if t == "NOT_FASHION" else fashion.get("FASHION", 0.0) * types.get(t, 0.0)
                 for t in VIDEO_TYPES])


def one_vs_rest(a):
    return norm([a[k]["noul"] for k in OVR])


def mean(dists, weights=None):
    weights = weights or [1.0] * len(dists)
    return norm([sum(w * p[i] for w, p in zip(weights, dists)) for i in range(len(VIDEO_TYPES))])


def product(dists):
    logs = [sum(math.log(p[i] + EPS) for p in dists) for i in range(len(VIDEO_TYPES))]
    top = max(logs)
    return norm([math.exp(x - top) for x in logs])


def wordings(a):
    return [choice(a, k) for k in WORDINGS]


def everything(a):
    return mean(wordings(a) + [two_step(a), one_vs_rest(a)])


def tie_break(a):
    p = everything(a)
    top2 = {VIDEO_TYPES[i] for i in sorted(range(len(p)), key=lambda i: -p[i])[:2]}
    if top2 != set(d.PAIR_TYPES):
        return p
    pair = a[PAIR]["probabilities"]
    both = sum(p[VIDEO_TYPES.index(t)] for t in d.PAIR_TYPES)
    return norm([both * pair.get(t, 0.0) if t in top2 else x for t, x in zip(VIDEO_TYPES, p)])


def not_threshold(a):
    p = choice(a, "video_type")
    i_not = VIDEO_TYPES.index("NOT_FASHION")
    if p[i_not] >= NOT_THRESHOLD:
        p = p[:i_not] + [max(p) + 1e-9] + p[i_not + 1:]
    return norm(p)


def unsure(a, name):
    """E15 / E16: is D's question unsure enough to ask the second (ensemble) call?"""
    p = sorted(choice(a, "video_type"), reverse=True)
    kind, threshold = ROUTED[name]
    return p[0] < threshold if kind == "confidence" else p[0] - p[1] < threshold


def routed(name):
    return lambda a: everything(a) if unsure(a, name) else choice(a, "video_type")


# name: (approach, questions used, function answers -> distribution)
FIXED = {
    "E1": ("mean of 5 wordings", WORDINGS, lambda a: mean(wordings(a))),
    "E2": ("5 wordings, confidence-weighted", WORDINGS, lambda a: mean(wordings(a), [max(p) for p in wordings(a)])),
    "E3": ("product of 5 wordings", WORDINGS, lambda a: product(wordings(a))),
    "E4": ("soft two-step (fashion? x type)", TWO_STEP, two_step),
    "E5": ("5 wordings + soft two-step", WORDINGS + TWO_STEP, lambda a: mean(wordings(a) + [two_step(a)])),
    "E6": ("one yes/no question per class", OVR, one_vs_rest),
    "E7": ("5 wordings + yes/no per class", WORDINGS + OVR, lambda a: mean(wordings(a) + [one_vs_rest(a)])),
    "E8": ("mean of all (wordings, two-step, yes/no)", WORDINGS + TWO_STEP + OVR, everything),
    "E9": (f"E8 + {' vs '.join(d.PAIR_TYPES)} tie-break", WORDINGS + TWO_STEP + OVR + [PAIR], tie_break),
    "E14": (f"D's question, NOT_FASHION if P >= {NOT_THRESHOLD} (jcm)", ["video_type"], not_threshold),
    "E15": (f"D first; conf < {ROUTED['E15'][1]} -> 2nd call, E8", ["video_type"], routed("E15")),
    "E16": (f"D first; top-2 gap < {ROUTED['E16'][1]} -> 2nd call, E8", ["video_type"], routed("E16")),
}
LEARNED = {"E10": ("E8 + per-class bias, 5-fold CV", WORDINGS + TWO_STEP + OVR),
           "E11": ("logistic regression on all answers, 5-fold CV", list(d.ENSEMBLE_QUESTIONS))}


# ---- learned strategies (pure Python, cross-validated) ------------------------------------------------------
def folds(ids):
    ids = sorted(ids)
    random.Random(SEED).shuffle(ids)
    return [ids[k::FOLDS] for k in range(FOLDS)]


def fit_bias(logits, gold):
    """Per-class additive bias on log-probabilities (NOT_FASHION fixed at 0), coordinate search on a grid."""
    bias = [0.0] * len(VIDEO_TYPES)
    grid = [x / 4 for x in range(-8, 9)]

    def acc(b):
        return sum(VIDEO_TYPES[max(range(len(VIDEO_TYPES)), key=lambda i: l[i] + b[i])] == g for l, g in zip(logits, gold))
    for _ in range(3):
        for i in range(len(VIDEO_TYPES) - 1):
            bias[i] = max(grid, key=lambda v: (acc(bias[:i] + [v] + bias[i + 1:]), -abs(v)))
    return bias


def features(a):
    dists = wordings(a) + [two_step(a), one_vs_rest(a)]
    pair = a[PAIR]["probabilities"]
    return [math.log(p + EPS) for dist in dists for p in dist] + \
        [math.log(pair.get(t, 0.0) + EPS) for t in d.PAIR_TYPES]


def fit_logreg(X, y, l2=1.0, steps=300, lr=0.1):
    """Multinomial logistic regression, standardized features, L2 penalty (strong: few clips)."""
    n, k, m = len(X), len(VIDEO_TYPES), len(X[0])
    mu = [st.mean(x[j] for x in X) for j in range(m)]
    sd = [st.pstdev([x[j] for x in X]) or 1.0 for j in range(m)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(m)] for x in X]
    W, b = [[0.0] * m for _ in range(k)], [0.0] * k
    for _ in range(steps):
        gW, gb = [[l2 * w for w in row] for row in W], [0.0] * k
        for z, label in zip(Z, y):
            p = softmax([b[c] + sum(W[c][j] * z[j] for j in range(m)) for c in range(k)])
            for c in range(k):
                err = (p[c] - (VIDEO_TYPES[c] == label)) / n
                gb[c] += err
                for j in range(m):
                    gW[c][j] += err * z[j]
        W = [[w - lr * g for w, g in zip(row, grow)] for row, grow in zip(W, gW)]
        b = [x - lr * g for x, g in zip(b, gb)]
    return lambda x: softmax([b[c] + sum(W[c][j] * (x[j] - mu[j]) / sd[j] for j in range(m)) for c in range(k)])


def softmax(z):
    top = max(z)
    return norm([math.exp(v - top) for v in z])


def cross_validated(answers, gold, name):
    out = {}
    for test in folds(list(answers)):
        train = [c for c in answers if c not in test]
        if name == "E10":
            logs = {c: [math.log(p + EPS) for p in everything(answers[c])] for c in answers}
            bias = fit_bias([logs[c] for c in train], [gold[c] for c in train])
            for c in test:
                out[c] = softmax([l + b for l, b in zip(logs[c], bias)])
        else:
            model = fit_logreg([features(answers[c]) for c in train], [gold[c] for c in train])
            for c in test:
                out[c] = model(features(answers[c]))
    return out


# ---- outputs ------------------------------------------------------------------------------------------------
def sign_test(fixed, broke):
    n = fixed + broke
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixed, broke) + 1)) / 2 ** n)


def video_tokens(row):
    """Image + audio tokens of the clip (measured), to price a call with fewer questions."""
    return sum(m["tokens"] for m in row["usage"].get("input_tokens_by_modality", []) if m["modality"] != "text")


def first_rows(path):
    rows = {}
    for r in read_jsonl(path):
        if r["run"] == 0:
            rows[r["clip_id"]] = r   # last answer per clip (a retried error is replaced)
    return rows


def derive(path, baseline=None):
    """Write the strategy folders and ensemble_summary.csv of one experiment. Returns the summary rows."""
    src = first_rows(path / SOURCE / "score.jsonl")
    if not src:
        return None
    ok = {c: r for c, r in src.items() if not r.get("error") and not r.get("invalid")}
    answers = {c: r["raw"]["answers"] for c, r in ok.items()}
    gold = {c: r["category"] for c, r in src.items()}
    dists = {name: {c: fn(a) for c, a in answers.items()} for name, (_, _, fn) in FIXED.items()}
    for name in LEARNED:
        dists[name] = cross_validated(answers, gold, name)

    base_dir = experiments.find(baseline, experiments.load(path)["split"]) if baseline else None
    escalate = {}
    for name, (config, threshold) in ESCALATE.items():
        other = first_rows(base_dir / config / "score.jsonl") if base_dir else {}
        if other:
            escalate[name] = (config, threshold, other)
            dists[name] = dists["E8"]

    for old in path.glob("ensemble_E*"):
        shutil.rmtree(old)
    meta = {**{n: (a, q) for n, (a, q, _) in FIXED.items()}, **LEARNED,
            **{n: (f"E8, conf < {t} -> {c} ({base_dir.name if base_dir else ''})", FIXED["E8"][1])
               for n, (c, t, _) in escalate.items()}}
    for name in sorted(dists, key=lambda n: int(n[1:])):
        approach, used = meta[name]
        q_tokens = 70 + d.question_tokens({k: d.ENSEMBLE_QUESTIONS[k] for k in used})
        rows = []
        for c, r in src.items():
            row = {k: r[k] for k in ("clip_id", "category", "positive", "duration_s", "input", "run", "git", "started",
                                     "started_utc", "ended", "ended_utc", "latency_s", "usage", "error", "invalid")}
            row.update(config=f"ensemble_{name}", strategy=name, derived_from=SOURCE, garments=[], video_type=None)
            if c in dists[name]:
                p = dists[name][c]
                best = max(range(len(p)), key=lambda i: p[i])
                row.update(video_type=VIDEO_TYPES[best], confidence=p[best],
                           probabilities=dict(zip(VIDEO_TYPES, p)),
                           production_usage={"input_tokens": video_tokens(r) + q_tokens, "output_tokens": 0,
                                             "model": d.MODEL})
                if name in ROUTED and unsure(answers[c], name):   # production: a 2nd call with E8's questions
                    second = video_tokens(r) + 70 + d.question_tokens({k: d.ENSEMBLE_QUESTIONS[k] for k in FIXED["E8"][1]})
                    row.update(routed_to="E8", production_extra_cost_usd=prices.cost_usd(
                        {"input_tokens": second, "output_tokens": 0, "model": d.MODEL}))
                if name in escalate:
                    config, threshold, other = escalate[name]
                    if p[best] < threshold and c in other and other[c].get("video_type"):
                        o = other[c]
                        extra = prices.cost_usd(o["usage"], o["started"])
                        row.update(video_type=o["video_type"], escalated_to=config, extra_cost_usd=extra,
                                   latency_s=(row["latency_s"] or 0) + (o["latency_s"] or 0))
                        row["production_extra_cost_usd"] = extra
            rows.append(row)
        folder = path / f"ensemble_{name}"
        folder.mkdir()
        with (folder / "score.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        (folder / "derived.json").write_text(json.dumps({
            "alias": name, "approach": approach, "task": "video type (derived from DE, no extra API call)",
            "source": SOURCE, "questions_used": used, "production_question_tokens": q_tokens,
            "escalation": {"config": escalate[name][0], "below_confidence": escalate[name][1],
                           "answers_from": base_dir.name} if name in escalate else None}, indent=1) + "\n")
    return summary(path, src, base_dir)


def summary(path, src, base_dir):
    """ensemble_summary.csv: every strategy against D (D in this experiment, else in the baseline)."""
    d_dir = path / "gemini_decision" if (path / "gemini_decision" / "score.jsonl").exists() else \
        (base_dir / "gemini_decision" if base_dir else None)
    d_rows = first_rows(d_dir / "score.jsonl") if d_dir else {}
    gold = {c: r["category"] for c, r in src.items()}
    clips = sorted(gold)
    out = []
    folders = [(f"DE (D's question in the call)", path / SOURCE)] + \
        sorted(((json.loads((p / "derived.json").read_text())["alias"], p) for p in path.glob("ensemble_E*")),
               key=lambda x: int(x[0][1:]))
    for alias, folder in folders:
        rows = first_rows(folder / "score.jsonl")
        pred = {c: rows[c].get("video_type") for c in clips if c in rows}
        right = {c: pred.get(c) == gold[c] for c in clips}
        fixed = sum(right[c] and d_rows.get(c, {}).get("video_type") != gold[c] for c in clips) if d_rows else ""
        broke = sum(not right[c] and d_rows.get(c, {}).get("video_type") == gold[c] for c in clips) if d_rows else ""
        conf = {c: rows[c].get("confidence", confidence_of(rows[c])) for c in clips if c in rows}
        ranked = sorted((c for c in clips if conf.get(c) is not None), key=lambda c: -conf[c])
        cover = {k: (sum(right[c] for c in ranked[:max(1, round(k * len(ranked)))]) /
                     max(1, round(k * len(ranked)))) if ranked else "" for k in (0.8, 0.5)}
        cost = [prices.cost_usd(r["usage"], r["started"]) + r.get("extra_cost_usd", 0) for r in rows.values() if r.get("usage")]
        prod = [prices.cost_usd(r["production_usage"]) + r.get("production_extra_cost_usd", 0)
                for r in rows.values() if r.get("production_usage")]
        out.append({"strategy": alias, "approach": approach_of(folder), "clips": len(clips),
                    "accuracy": round(sum(right.values()) / len(clips), 3),
                    "fixed_vs_D": fixed, "broke_vs_D": broke,
                    "sign_test_p": round(sign_test(fixed, broke), 3) if d_rows else "",
                    "accuracy_top80pct_confident": round(cover[0.8], 3) if ranked else "",
                    "accuracy_top50pct_confident": round(cover[0.5], 3) if ranked else "",
                    "usd_per_1000_as_run": round(st.mean(cost) * 1000, 3) if cost else "",
                    "usd_per_1000_only_questions_used": round(st.mean(prod) * 1000, 3) if prod else "",
                    "escalated": sum(bool(r.get("escalated_to") or r.get("routed_to")) for r in rows.values())})
    with (path / "ensemble_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    calibration(path, folders, gold)
    if d_rows:   # does asking all the questions change the answer to D's question?
        same = sum(src[c].get("video_type") == d_rows[c].get("video_type") for c in clips if c in d_rows)
        print(f"DE vs D alone ({d_dir.parent.name}): same answer on {same}/{sum(c in d_rows for c in clips)} clips")
    return out


def calibration(path, folders, gold):
    """ensemble_calibration.csv: per strategy and confidence band, clips and accuracy."""
    out = []
    for alias, folder in folders:
        rows = first_rows(folder / "score.jsonl")
        for lo, hi in BANDS:
            band = [c for c, r in rows.items() if r.get("video_type")
                    and lo <= (r.get("confidence") or confidence_of(r) or 0) < hi]
            out.append({"strategy": alias.split(" ")[0], "confidence_band": f"{lo:.1f}-{min(hi, 1):.1f}",
                        "clips": len(band),
                        "accuracy": round(sum(rows[c]["video_type"] == gold[c] for c in band) / len(band), 3)
                        if band else ""})
    with (path / "ensemble_calibration.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def confidence_of(row):
    answer = (row.get("raw") or {}).get("answers", {}).get("video_type") or {}
    return answer.get("confidence")


def approach_of(folder):
    meta = folder / "derived.json"
    return json.loads(meta.read_text())["approach"] if meta.exists() else "D's question inside the 13-question call"


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment with config DE (e.g. prompt-ensemble)")
    ap.add_argument("--baseline", default="baseline",
                    help="experiment on the same split with D, A and B (for fixed/broke and E12/E13); '' = none")
    args = ap.parse_args()
    path, _ = experiments.resolve(args.exp)
    out = derive(path, args.baseline or None)
    if out is None:
        raise SystemExit(f"{path.name}: no {SOURCE} results yet (run: python -m bench.run score --exp "
                         f"{args.exp} --config DE)")
    cols = ["strategy", "accuracy", "fixed_vs_D", "broke_vs_D", "sign_test_p", "accuracy_top80pct_confident",
            "accuracy_top50pct_confident", "usd_per_1000_as_run", "usd_per_1000_only_questions_used", "approach"]
    print(" | ".join(cols))
    for r in out:
        print(" | ".join(str(r[c]) for c in cols))
    print(f"-> {path}/ensemble_summary.csv and {path}/ensemble_E*/ (run bench.report or bench.metrics for the PDF)")


if __name__ == "__main__":
    main()
