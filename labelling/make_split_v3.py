"""Eval split v3: Inditex-reviewed labels (6 categories), 300 test / 100 dev, no pool.

Gold label = `etiqueta_revisada` of secrets/video_labels_ground_truth.csv (one Inditex reviewer per clip,
all 400 clips of the v2 labelling). Written to labels_v3.csv (clip_id, category, reviewer_note; no usernames).
Code names: "RUNWAYS/EVENTS" -> RUNWAYS_EVENTS, "NOT FASHION" -> NOT_FASHION.

Split (see splits_v3.md for the numbers and the reasons):
  - the 100 test clips and the 50 dev clips of splits_v2.csv stay where they are
    (dev clips were tuned on, so none of them may enter test);
  - the 250 pool + ambiguous clips are all used: whole creators go to dev until dev holds DEV_TARGET
    (about a quarter of every category), everything else goes to test;
  - all clips of one Instagram account stay in the same split.
The draw has no random generator: creators are walked in the order of sha256("SEED:attempt:username") and a
creator is taken if all its clips fit the remaining dev quota; the first attempt that fills the quota exactly wins.

splits_v3.csv (clip_id,split) is FROZEN once written and is the source of truth (committed to git).
Rerunning never rewrites it: it checks that a fresh draw reproduces it and rebuilds labels_v3.csv and, when the
Inditex video list is present, the local secrets/splits_v3_full.csv (URL, gold label, creator). --force overwrites.

    python labelling/make_split_v3.py [--force]
"""
import argparse
import collections
import csv
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECRETS = HERE.parent / "secrets"                 # gitignored: Inditex data
GT = SECRETS / "video_labels_ground_truth.csv"    # from Inditex: id_video, usuario, etiqueta_revisada, ...
VIDEOS = SECRETS / "itx_instagram_videos.csv"     # Inditex video list (URLs), only needed for the full file
SPLIT_V2 = HERE / "splits_v2.csv"
LABELS = HERE / "labels_v3.csv"                   # clip_id,category,reviewer_note: in git
OUT = HERE / "splits_v3.csv"                      # clip_id,split: frozen, in git
OUT_FULL = SECRETS / "splits_v3_full.csv"         # + URL, creator: local only
SEED = 42
CATS = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "RUNWAYS_EVENTS", "FASHION_COMMENTARY", "NOT_FASHION"]
DEV_TARGET = {"HAUL": 2, "SHOPPING_DISCOVERY": 5, "OUTFIT_STYLING": 17, "RUNWAYS_EVENTS": 23,
              "FASHION_COMMENTARY": 3, "NOT_FASHION": 50}   # 100 clips; test gets the other 300
COLS = ["clip_id", "split", "category", "url", "gold_source", "split_v2", "label_v2", "reviewer_note", "username",
        "post_id", "created_date"]


def load_clips():
    v2 = {r["clip_id"]: r["split"] for r in csv.DictReader(SPLIT_V2.open())}
    clips = {}
    for r in csv.DictReader(GT.open(encoding="utf-8-sig", newline="")):
        cid = r["id_video"].strip()
        cat = re.sub(r"[ /]", "_", r["etiqueta_revisada"].strip())
        assert cat in CATS, f"unknown category {cat!r} for {cid}"
        clips[cid] = {
            "clip_id": cid, "category": cat, "gold_source": "inditex_review",
            "username": r["usuario"] or f"_unknown_{cid}",
            "reviewer_note": " ".join(r["descripcion_revisada"].split()),
            "label_v2": r["etiqueta_estudiante"].strip(), "split_v2": v2[cid],
        }
    assert set(clips) == set(v2), "the ground truth and splits_v2.csv do not hold the same clips"
    return clips


def draw(clips):
    """clip_id -> split. Old test and dev stay; whole pool creators fill dev up to DEV_TARGET, the rest is test."""
    split = {c["clip_id"]: "dev" if c["split_v2"] == "dev" else "test" for c in clips.values()}
    groups = collections.defaultdict(list)
    for c in clips.values():
        if c["split_v2"] in ("pool", "ambiguous"):
            groups[c["username"]].append(c)
    quota = dict(DEV_TARGET)
    for c in clips.values():
        if c["split_v2"] == "dev":
            quota[c["category"]] -= 1
    for attempt in range(10_000):
        left, taken = dict(quota), []
        key = {g: hashlib.sha256(f"{SEED}:{attempt}:{g}".encode()).hexdigest() for g in groups}
        for g in sorted(groups, key=lambda g: (key[g], g)):
            need = collections.Counter(c["category"] for c in groups[g])
            if any(need[k] > left[k] for k in need):
                continue
            for k in need:
                left[k] -= need[k]
            taken.append(g)
            if not any(left.values()):
                for t in taken:
                    for c in groups[t]:
                        split[c["clip_id"]] = "dev"
                return split, attempt
    raise SystemExit("no split found: loosen DEV_TARGET")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite the frozen splits_v3.csv")
    args = ap.parse_args()

    clips = load_clips()
    fresh, attempt = draw(clips)
    order = {"test": 0, "dev": 1, "unassigned": 2}

    if OUT.exists() and not args.force:   # frozen: never rewrite, the frozen assignment wins
        frozen = {r["clip_id"]: r["split"] for r in csv.DictReader(OUT.open())}
        diff = sorted(k for k in frozen.keys() | fresh.keys() if frozen.get(k) != fresh.get(k))
        if diff:
            print(f"WARNING: a fresh draw differs from the frozen {OUT.name} on {len(diff)} clips (e.g. {diff[:3]}): "
                  "labels or code changed. Using the frozen split; clips not in it are 'unassigned'.")
        else:
            print(f"{OUT.name} is frozen and a fresh draw reproduces it exactly ({len(fresh)} clips). Not rewritten.")
        for c in clips.values():
            c["split"] = frozen.get(c["clip_id"], "unassigned")
    else:
        for c in clips.values():
            c["split"] = fresh[c["clip_id"]]
        with OUT.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["clip_id", "split"])
            for c in sorted(clips.values(), key=lambda c: (order[c["split"]], c["clip_id"])):
                w.writerow([c["clip_id"], c["split"]])
        print(f"seed {SEED}, attempt {attempt} -> {OUT}")

    rows = list(clips.values())
    by_creator = collections.defaultdict(set)
    for c in rows:
        by_creator[c["username"]].add(c["split"])
    assert all(len(v) == 1 for v in by_creator.values()), "a creator is in both splits"
    assert all(c["split"] == "dev" for c in rows if c["split_v2"] == "dev"), "a v2 dev clip left dev"
    assert all(c["split"] == "test" for c in rows if c["split_v2"] == "test"), "a v2 test clip left test"

    with LABELS.open("w", newline="") as f:   # derived from the Inditex file, without usernames
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["clip_id", "category", "reviewer_note"])
        for c in sorted(rows, key=lambda c: c["clip_id"]):
            w.writerow([c["clip_id"], c["category"], c["reviewer_note"]])
    print(f"-> {LABELS}")

    if VIDEOS.exists():   # local, not in git (has the Inditex URLs): rebuilt every run from the frozen split
        meta = {r["AMANDA_ASSET_ID"].strip(): r for r in csv.DictReader(VIDEOS.open(encoding="utf-8-sig"))}
        for c in rows:
            m = meta.get(c["clip_id"], {})
            c["url"] = (m.get("AMANDA_DELIVERY_URL") or "").strip()
            c["post_id"] = m.get("ID_POST", "")
            c["created_date"] = m.get("CREATED_DATE", "")
        assert all(c["url"] for c in rows), "clip without a URL in the video CSV"
        with OUT_FULL.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for c in sorted(rows, key=lambda c: (order[c["split"]], c["category"], c["clip_id"])):
                w.writerow({k: c[k] for k in COLS})
        print(f"-> {OUT_FULL} (local only)")
    else:
        print(f"{VIDEOS.name} not found: {OUT_FULL.name} not written")

    for s in ["test", "dev"]:
        sub = [c for c in rows if c["split"] == s]
        cat = collections.Counter(c["category"] for c in sub)
        print(f"{s:5s} n={len(sub):3d} creators={len({c['username'] for c in sub}):3d} | "
              + " ".join(f"{k}={cat[k]}" for k in CATS)
              + " | from v2 " + str(dict(collections.Counter(c["split_v2"] for c in sub))))


if __name__ == "__main__":
    main()
