"""Small random eval split over the v2 labels (video-category taxonomy).

One gold label per clip:
  - single-labelled clip      -> that label
  - double-labelled, agree    -> that label (gold_source = "agreed")
  - double-labelled, disagree -> split = "ambiguous" (kept out of dev/test, used to report the human ceiling)

Splits (creator-grouped, category-stratified, seeded):
  - test (100): frozen. Run the model once per configuration, never tune on it.
  - dev  (50) : iterate prompts / taxonomy / few-shot choices here.
  - pool      : everything else (few-shot examples, extra analysis, later training).

All clips of one Instagram account go to the same split so the model can't score on creator style
(and few-shot examples from dev/pool never share a creator with test).
Minority classes get a floor in test/dev so per-class metrics are not computed on 1-2 clips;
report macro-F1 as the headline and accuracy re-weighted to the full label distribution.

splits_v2.csv (clip_id,split) is FROZEN once written and is the source of truth (committed to git).
Rerunning never rewrites it: it checks that a fresh run still reproduces it and rebuilds the local
secrets/splits_v2_full.csv (video URL, gold label, creator, keyframes) from it. --force overwrites the frozen file
(don't, once results exist).

    python labelling/make_split_v2.py [--csv secrets/itx_instagram_videos.csv] [--force]
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels_v2"
OUT = HERE / "splits_v2.csv"            # clip_id,split: frozen, in git
SECRETS = HERE.parent / "secrets"      # gitignored: Inditex data
OUT_FULL = SECRETS / "splits_v2_full.csv"  # + URL, labels, creator: local only
SEED = 42
CATS = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "FASHION_COMMENTARY", "NOT_FASHION"]
QUOTA = {  # per split; minority classes above their proportional share
    "test": {"HAUL": 5, "SHOPPING_DISCOVERY": 8, "OUTFIT_STYLING": 12, "FASHION_COMMENTARY": 32, "NOT_FASHION": 43},
    "dev": {"HAUL": 3, "SHOPPING_DISCOVERY": 4, "OUTFIT_STYLING": 6, "FASHION_COMMENTARY": 16, "NOT_FASHION": 21},
}
COLS = ["clip_id", "split", "category", "url", "gold_source", "all_labels", "labeler", "username", "post_id",
        "created_date", "category_unsure", "difficult", "n_keyframes", "keyframes_s"]


def load_clips():
    by_clip = collections.defaultdict(list)
    for p in sorted(LABELS.glob("*/*.json")):
        lab = json.loads(p.read_text())
        if lab.get("status") == "done":
            by_clip[lab["clip_id"]].append(lab)
    clips = {}
    for cid, labs in by_clip.items():
        cats = {l["category"] for l in labs}
        main = next((l for l in labs if l["role"] == "main"), labs[0])
        clips[cid] = {
            "clip_id": cid,
            "category": main["category"] if len(cats) == 1 else "",
            "gold_source": "single" if len(labs) == 1 else ("agreed" if len(cats) == 1 else "disagree"),
            "all_labels": "|".join(f"{l['labeler']}:{l['category']}" for l in labs),
            "labeler": main["labeler"],
            "category_unsure": any(l["category_unsure"] for l in labs),
            "difficult": any(l["difficult"] for l in labs),
            "n_keyframes": len(main["keyframes"]),
            "keyframes_s": " ".join(f"{k['timestamp_s']:g}" for k in main["keyframes"]),
        }
    return clips


def fill(groups, order, quota):
    """Walk creators in random order; take a creator's whole group if it fits the remaining quota."""
    left, taken = dict(quota), []
    for g in order:
        need = collections.Counter(c["category"] for c in groups[g])
        if all(need[k] <= left[k] for k in need):
            for k in need:
                left[k] -= need[k]
            taken.append(g)
        if not any(left.values()):
            return taken
    return None  # quota not reachable with this order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(SECRETS / "itx_instagram_videos.csv"))
    ap.add_argument("--force", action="store_true", help="overwrite the frozen splits_v2.csv")
    args = ap.parse_args()

    clips = load_clips()
    meta = {r["AMANDA_ASSET_ID"].strip(): r for r in csv.DictReader(open(args.csv, encoding="utf-8-sig"))}
    for c in clips.values():
        m = meta.get(c["clip_id"], {})
        c["username"] = m.get("USERNAME", "") or f"_unknown_{c['clip_id']}"
        c["post_id"] = m.get("ID_POST", "")
        c["created_date"] = m.get("CREATED_DATE", "")
        c["url"] = (m.get("AMANDA_DELIVERY_URL") or "").strip()
        c["split"] = "ambiguous" if c["gold_source"] == "disagree" else "pool"

    # creators that own an ambiguous clip stay out of dev/test entirely
    blocked = {c["username"] for c in clips.values() if c["split"] == "ambiguous"}
    groups = collections.defaultdict(list)
    for c in clips.values():
        if c["split"] == "pool" and c["username"] not in blocked:
            groups[c["username"]].append(c)

    def draw(candidates, quota, seed):
        """First seed (from `seed` up) whose shuffled creator order fills the quota exactly."""
        for attempt in range(10_000):
            order = sorted(candidates)
            random.Random(seed + attempt).shuffle(order)
            taken = fill(groups, order, quota)
            if taken is not None:
                return taken, attempt
        raise SystemExit("no split found: loosen the quotas")

    # test is drawn first and on its own, so changing the dev size never changes test
    test, attempt = draw(groups, QUOTA["test"], SEED)
    dev, dev_attempt = draw(set(groups) - set(test), QUOTA["dev"], SEED + 1_000_000)
    attempt = f"{attempt} (dev +1000000+{dev_attempt})"
    for name, gs in (("test", test), ("dev", dev)):
        for g in gs:
            for c in groups[g]:
                c["split"] = name

    rows = list(clips.values())
    assert all(c["url"] for c in rows), "clip without a URL in the video CSV"
    by_split = collections.defaultdict(set)
    for c in rows:
        by_split[c["username"]].add(c["split"])
    assert all(len(v) == 1 for v in by_split.values() if v & {"test", "dev"}), "creator leaks into test/dev"

    order = {"test": 0, "dev": 1, "pool": 2, "ambiguous": 3, "unassigned": 4}
    if OUT.exists() and not args.force:  # frozen: never rewrite, the frozen assignment wins
        frozen = {r["clip_id"]: r["split"] for r in csv.DictReader(OUT.open())}
        now = {c["clip_id"]: c["split"] for c in rows}
        diff = sorted(k for k in frozen.keys() | now.keys() if frozen.get(k) != now.get(k))
        if diff:
            print(f"WARNING: a fresh run differs from the frozen {OUT.name} on {len(diff)} clips (e.g. {diff[:3]}): "
                  "labels or code changed. Using the frozen split; clips not in it are 'unassigned'.")
        else:
            print(f"{OUT.name} is frozen and a fresh run reproduces it exactly ({len(now)} clips). Not rewritten.")
        for c in rows:
            c["split"] = frozen.get(c["clip_id"], "unassigned")
    else:
        with OUT.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["clip_id", "split"])
            for c in sorted(rows, key=lambda c: (order[c["split"]], c["clip_id"])):
                w.writerow([c["clip_id"], c["split"]])
        print(f"seed {SEED}+{attempt} -> {OUT}")

    # local, not in git (has the Inditex URLs): rebuilt every run from the frozen split
    with OUT_FULL.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for c in sorted(rows, key=lambda c: (order[c["split"]], c["category"], c["clip_id"])):
            w.writerow({k: c[k] for k in COLS})
    print(f"-> {OUT_FULL} (local only)")

    for s in ["test", "dev", "pool", "ambiguous"]:
        sub = [c for c in rows if c["split"] == s]
        cat = collections.Counter(c["category"] for c in sub)
        print(f"{s:9s} n={len(sub):3d} creators={len({c['username'] for c in sub}):3d} "
              f"unsure={sum(c['category_unsure'] for c in sub):2d} difficult={sum(c['difficult'] for c in sub):2d} "
              f"agreed={sum(c['gold_source'] == 'agreed' for c in sub):2d} | "
              + " ".join(f"{k[:4]}={cat[k]}" for k in CATS)
              + " | by labeler " + str(dict(collections.Counter(c['labeler'] for c in sub))))


if __name__ == "__main__":
    main()
