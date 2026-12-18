"""Compare jumeyer's hand labels of mined pool videos with the Decisions API answers.

Reads the selection (to_label.csv: clip, group, API answer) and the labels from the labelling notebook folder,
copies the labels into experiments/pool_hand_labels/labels/ and writes comparison.csv + summary.json there.

    python pool_mining/hand_labels.py --labelling ~/Documents/ETH/DSLab/pool_labelling
"""
import argparse
import collections
import csv
import json
import shutil
from pathlib import Path

D = Path(__file__).resolve().parent / "experiments" / "pool_hand_labels"
C = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "FASHION_COMMENTARY", "NOT_FASHION"]
COLS = ["clip_id", "group", "ai_predicted", "ai_confidence", "ai_second", "ai_margin", "ai_p_not_fashion",
        "hand_category", "hand_unsure", "hand_difficult", "hand_notes"]
SELECTION = ("pool_mining/mine_pool.py select --n-haul 20 --n-shopping 20 --n-outfit 20 --n-edge 15 --n-border 10 "
             "--n-random 15 (+ all 5 blocked); then mine_pool.py add --category FASHION_COMMENTARY --n 10 "
             "(most confident) and --n 10 --random")


def fashion(x):
    return x != "NOT_FASHION"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelling", type=Path, default=Path.home() / "Documents/ETH/DSLab/pool_labelling")
    ap.add_argument("--labeller", default="jumeyer")
    args = ap.parse_args()

    sel = list(csv.DictReader((args.labelling / "to_label.csv").open(encoding="utf-8")))
    (D / "labels").mkdir(parents=True, exist_ok=True)
    for p in (args.labelling / "labels_json" / args.labeller).glob("*.json"):
        shutil.copy(p, D / "labels" / p.name)
    labs = {json.loads(p.read_text())["clip_id"]: json.loads(p.read_text()) for p in (D / "labels").glob("*.json")}
    missing = [r["AMANDA_ASSET_ID"] for r in sel if r["AMANDA_ASSET_ID"] not in labs]
    if missing:
        raise SystemExit(f"{len(missing)} selected videos have no label yet (e.g. {missing[0]})")

    with (D / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for r in sel:
            lab = labs[r["AMANDA_ASSET_ID"]]
            w.writerow({"clip_id": r["AMANDA_ASSET_ID"], "group": r["reason"], "ai_predicted": r["predicted"],
                        "ai_confidence": r["confidence"], "ai_second": r["second"], "ai_margin": r["margin"],
                        "ai_p_not_fashion": r["p_not_fashion"], "hand_category": lab["category"],
                        "hand_unsure": lab["category_unsure"], "hand_difficult": lab["difficult"],
                        "hand_notes": lab["notes"]})

    ai = [(r, labs[r["AMANDA_ASSET_ID"]]) for r in sel if r["predicted"]]
    groups = {}
    for g in sorted({r["reason"] for r in sel}):
        m = [(r, labs[r["AMANDA_ASSET_ID"]]) for r in sel if r["reason"] == g]
        groups[g] = {"videos": len(m), "hand_labels": dict(collections.Counter(lab["category"] for _, lab in m))}
        if g != "blocked_by_google":
            groups[g].update(same_category=sum(r["predicted"] == lab["category"] for r, lab in m),
                             same_fashion_vs_not=sum(fashion(r["predicted"]) == fashion(lab["category"]) for r, lab in m))
    conf = {}
    for name, lo, hi in [("0.9+", 0.9, 1.01), ("0.7-0.9", 0.7, 0.9), ("0.5-0.7", 0.5, 0.7), ("<0.5", 0, 0.5)]:
        m = [(r, lab) for r, lab in ai if lo <= float(r["confidence"]) < hi]
        conf[name] = {"videos": len(m), "same_category": sum(r["predicted"] == lab["category"] for r, lab in m)}
    matrix = {a: {h: sum(1 for r in sel if (r["predicted"] or "BLOCKED") == a
                         and labs[r["AMANDA_ASSET_ID"]]["category"] == h) for h in C} for a in C + ["BLOCKED"]}
    dates = collections.Counter(labs[r["AMANDA_ASSET_ID"]]["labeled_at"][:10] for r in sel)
    (D / "summary.json").write_text(json.dumps({
        "experiment": "pool_hand_labels",
        "what": f"{len(sel)} pool videos picked from the Decisions API answers (experiments/pool_decisions) and "
                "labelled by hand, blind to the API answer, in random order",
        "selection": SELECTION,
        "labeller": args.labeller, "labelled_on": dict(sorted(dates.items())),
        "guide_version": "v4-intent-taxonomy-2026-11-17",
        "tool": "label_videos.ipynb (labelling notebook from the Inditex dataset package)",
        "files": {"labels/": "one JSON per video, same format as labels_v2 (category, unsure, difficult, keyframes, notes)",
                  "comparison.csv": "clip_id, group, the API answer and hand label side by side (no URLs or usernames)"},
        "results": {"ai_answered": len(ai), "same_category": sum(r["predicted"] == lab["category"] for r, lab in ai),
                    "same_fashion_vs_not": sum(fashion(r["predicted"]) == fashion(lab["category"]) for r, lab in ai),
                    "by_group": groups, "by_confidence": conf, "confusion_ai_rows_hand_cols": matrix},
        "caution": "Groups were chosen on purpose (confident candidates + edge cases), so the overall agreement is "
                   "not the API's accuracy; use the frozen test split for that.",
        "report": "Henrique doc, tab 'Decisions API: 5,000 pool videos'"}, indent=1))
    print(f"{len(labs)} labels · {len(ai)} answered by the API")
    for g, v in groups.items():
        print(f"  {g:28s} {v['videos']:3d}  same category {v.get('same_category', '-')}  "
              f"same fashion/not {v.get('same_fashion_vs_not', '-')}  hand: {v['hand_labels']}")
    print("by confidence:", conf)
    print("confusion (API rows, hand cols):")
    for a, row in matrix.items():
        print(f"  {a:20s}", [row[h] for h in C])


if __name__ == "__main__":
    main()
