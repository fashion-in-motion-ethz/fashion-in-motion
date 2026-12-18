"""Prompt fixes on config DF (6 Decisions API questions in one call per clip). Offline: no API call.

    python -m bench.prompt_fixes --exp prompt-fixes [--baseline v5-baseline]
    python -m bench.prompt_fixes --exp prompt-fixes-test --baseline self   # edge sets from this call's control

Reads <experiment>/gemini_decision_fixes/score.jsonl and writes <experiment>/prompt_fixes_summary.csv,
prompt_fixes_per_clip.csv and prompt_fixes_calibration.csv. Variants, fixed before the paid run:

    F0   the official question (config D's text), asked inside the same call: the control
    F1   official text + fix 1 (events) + fix 2 (product is not clothing)
    F2   official text + fixes 1 to 5
    F3   two-step by subject: P(NOT) = 1 - P(subject is clothing), then the official type question
    F4   F3 with the type question that has fixes 1, 4 and 5
    F5   F0, but when its top two answers are less than 0.3 apart, F2 decides (second step only when unsure)

Edge sets come from the --baseline experiment (config D alone, before any fix): "close" = its top two answers
were less than 0.3 apart, "confident_wrong" = wrong with confidence >= 0.77. Both fixed before this run.
"""
import argparse
import csv
import json
import math

from bench import experiments
from bench.configs import _decision_common as d
from bench.run import read_jsonl
from bench.taxonomy import VIDEO_TYPES

BASE_SOURCE = "gemini_decision"
MARGIN, CONFIDENT = 0.3, 0.77
BANDS = [(0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)]
NOT = VIDEO_TYPES.index("NOT_FASHION")


def norm(p):
    s = sum(p)
    return [x / s for x in p] if s > 0 else [1 / len(p)] * len(p)


def choice(a, key):
    probs = a[key]["probabilities"]
    return norm([probs.get(t, 0.0) for t in VIDEO_TYPES])


def by_subject(a, type_key, subject_key="subject"):
    fashion = a[subject_key]["probabilities"].get(d.SUBJECT_FASHION, 0.0)
    types = a[type_key]["probabilities"]
    return norm([1 - fashion if t == "NOT_FASHION" else fashion * types.get(t, 0.0) for t in VIDEO_TYPES])


def margin(p):
    s = sorted(p, reverse=True)
    return s[0] - s[1]


def when_unsure(a):
    p = choice(a, "video_type")
    return choice(a, "fix_1_5") if margin(p) < MARGIN else p


VARIANTS = {
    "F0": ("official question (control)", lambda a: choice(a, "video_type")),
    "F1": ("official + fixes 1-2", lambda a: choice(a, "fix_1_2")),
    "F2": ("official + fixes 1-5", lambda a: choice(a, "fix_1_5")),
    "F3": ("subject, then official type question", lambda a: by_subject(a, "fashion_type")),
    "F4": ("subject, then type question with fixes", lambda a: by_subject(a, "fashion_type_fixed")),
    "F5": ("official; fixes 1-5 decide when top two < 0.3 apart", when_unsure),
}


def with_talk(a):
    """G2, but FASHION_COMMENTARY becomes NOT_FASHION when the talk is most likely about something else."""
    p = by_subject(a, "fashion_type_v2", "subject_v2")
    talk = a["talk"]["probabilities"]
    if max(range(len(p)), key=p.__getitem__) == VIDEO_TYPES.index("FASHION_COMMENTARY") and \
            max(talk, key=talk.get) == "OTHER_TOPIC":
        p = [x + 1.0 if t == "NOT_FASHION" else x for t, x in zip(VIDEO_TYPES, p)]
    return norm(p)


# round 2 (config DF2). The control is G0 = F4 of round 1, asked again inside the same call.
VARIANTS2 = {
    "G0": ("round 1: subject, then type question with fixes (= F4)", lambda a: by_subject(a, "fashion_type_fixed")),
    "G1": ("subject v2, then round-1 type question", lambda a: by_subject(a, "fashion_type_fixed", "subject_v2")),
    "G2": ("subject v2, then type question v2", lambda a: by_subject(a, "fashion_type_v2", "subject_v2")),
    "G3": ("G2; commentary about another topic -> NOT_FASHION (talk question)", with_talk),
    "G4": ("round-1 subject, then type question v2", lambda a: by_subject(a, "fashion_type_v2")),
}
ROUNDS = {"1": ("gemini_decision_fixes", VARIANTS), "2": ("gemini_decision_fixes2", VARIANTS2)}


def answers_of(row):
    raw = row["raw"] if isinstance(row["raw"], dict) else json.loads(row["raw"])
    return raw["answers"]


def first_rows(path):
    rows = {}
    for r in read_jsonl(path):
        if r.get("raw") and not r.get("error") and r["clip_id"] not in rows:
            rows[r["clip_id"]] = r
    return rows


def sign_test(fixed, broke):
    n, k = fixed + broke, min(fixed, broke)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.959964):
    if n == 0:
        return "", ""
    p, den = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round((p + z * z / (2 * n)) / den - half, 3), round((p + z * z / (2 * n)) / den + half, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--baseline", default="v5-baseline")
    ap.add_argument("--round", default="1", choices=list(ROUNDS), help="1 = config DF (F0-F5), 2 = config DF2 (G0-G4)")
    args = ap.parse_args()
    path, _ = experiments.resolve(args.exp)
    SOURCE, VARIANTS = ROUNDS[args.round]
    CONTROL = next(iter(VARIANTS))
    rows = first_rows(path / SOURCE / "score.jsonl")
    gold = {c: r["category"] for c, r in rows.items()}
    dists = {v: {c: f(answers_of(r)) for c, r in rows.items()} for v, (_, f) in VARIANTS.items()}
    pred = {v: {c: VIDEO_TYPES[max(range(len(p)), key=p.__getitem__)] for c, p in ds.items()} for v, ds in dists.items()}

    if args.baseline == "self":   # no run of D alone on these clips: the control question of this call
        base_rows = rows
    else:
        base_rows = first_rows(experiments.resolve(args.baseline)[0] / BASE_SOURCE / "score.jsonl")
    base = {c: choice(answers_of(r), "video_type") for c, r in base_rows.items()}
    base_pred = {c: VIDEO_TYPES[max(range(len(p)), key=p.__getitem__)] for c, p in base.items()}
    close = {c for c, p in base.items() if margin(p) < MARGIN and c in gold}
    confident_wrong = {c for c, p in base.items() if c in gold and base_pred[c] != gold[c] and max(p) >= CONFIDENT}

    def correct(v, ids):
        return sum(pred[v][c] == gold[c] for c in ids)

    ids = sorted(gold)
    fashion = [c for c in ids if gold[c] != "NOT_FASHION"]
    not_fashion = [c for c in ids if gold[c] == "NOT_FASHION"]
    summary = []
    for v, (what, _) in VARIANTS.items():
        fixed = sum(pred[v][c] == gold[c] != pred[CONTROL][c] for c in ids)
        broke = sum(pred[CONTROL][c] == gold[c] != pred[v][c] for c in ids)
        lo, hi = wilson(correct(v, ids), len(ids))
        row = {"variant": v, "what": what, "clips": len(ids), "accuracy": round(correct(v, ids) / len(ids), 3),
               "accuracy_low": lo, "accuracy_high": hi,
               "not_fashion_recall": round(correct(v, not_fashion) / len(not_fashion), 3),
               "fashion_clips_called_not": sum(pred[v][c] == "NOT_FASHION" for c in fashion),
               "fashion_type_correct": f"{correct(v, fashion)}/{len(fashion)}",
               "fixed_vs_control": fixed, "broke_vs_control": broke, "sign_test_p": round(sign_test(fixed, broke), 3),
               "close_calls_correct": f"{correct(v, close)}/{len(close)}",
               "confident_wrong_correct": f"{correct(v, confident_wrong)}/{len(confident_wrong)}"}
        for t in VIDEO_TYPES:
            of = [c for c in ids if gold[c] == t]
            row[f"recall_{t}"] = f"{correct(v, of)}/{len(of)}"
        summary.append(row)
    with (path / "prompt_fixes_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    with (path / "prompt_fixes_per_clip.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "label", "baseline_D", "close_call", "confident_wrong"]
                   + [x for v in VARIANTS for x in (v, f"{v}_confidence")])
        for c in ids:
            w.writerow([c, gold[c], base_pred.get(c, ""), int(c in close), int(c in confident_wrong)]
                       + [x for v in VARIANTS for x in (pred[v][c], round(max(dists[v][c]), 3))])

    with (path / "prompt_fixes_calibration.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "predicted", "confidence_band", "clips", "correct", "accuracy", "low", "high"])
        for v in VARIANTS:
            for t in ["ALL"] + VIDEO_TYPES:
                for lo, hi in BANDS:
                    b = [c for c in ids if lo <= max(dists[v][c]) < hi and t in ("ALL", pred[v][c])]
                    if b:
                        k = correct(v, b)
                        w.writerow([v, t, f"{lo:.1f}-{min(hi, 1.0):.1f}", len(b), k, round(k / len(b), 3), *wilson(k, len(b))])

    for r in summary:
        print(f"{r['variant']} acc {r['accuracy']:.2f}  NOT recall {r['not_fashion_recall']:.2f}  "
              f"fashion lost {r['fashion_clips_called_not']}  fixed {r['fixed_vs_control']} broke {r['broke_vs_control']} "
              f"(p={r['sign_test_p']})  close {r['close_calls_correct']}  confident-wrong "
              f"{r['confident_wrong_correct']}  | {r['what']}")


if __name__ == "__main__":
    main()
