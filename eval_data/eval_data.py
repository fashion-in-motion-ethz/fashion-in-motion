"""Shared evaluation data: the exact clip lists and labels every final test must use.

Everyone reads the CSVs in this folder (committed to git); nobody re-draws a split. Three commands:

    python eval_data/eval_data.py verify                       # anyone: are my CSVs the shared ones?
    python eval_data/eval_data.py clips --set test [--download] [--from DIR ...] [--full]
                                                                # anyone: put the mp4s of a set in eval_data/clips/
    python eval_data/eval_data.py build [--force]              # Juan Carlos: rebuild the CSVs from the sources

In Python:

    import sys; sys.path.insert(0, "eval_data")
    from eval_data import load
    dev = load("video_type", "dev")          # list of dicts, one per clip
    gt = load("garments", "test")            # families as a list in row["families"]

Sets (see README.md for the reasons):
    video_type/dev.csv, test.csv, all.csv   400 clips, Inditex's reviewed 6-category labels, Vassili's frozen split v3
    video_type/balanced.csv                 125 pool clips (about 25 per class), never used for tuning
    garments/dev.csv, test.csv, all.csv     200 clips of the garment ground truth, same split as video_type

Sources for `build` (not in git, they hold usernames or are local):
    secrets/video_labels_ground_truth.csv (or ./video_labels_ground_truth.csv)   Henrique's reviewed labels
    eval_data/sources/splits_v3.csv          Vassili's frozen split (origin/vass/testing 444e32e), copied here
    garment_gt/garments_gt.csv + garment_gt/labels/jumeyer/*.json               garment ground truth
    pool_mining/experiments/pool_hand_labels/comparison.csv                     the 125 pool clips and their groups
    eval_data/sources/balanced_inditex.csv   Inditex's labels for the 125 (clip_id, category), once they send them
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = HERE / "sources"
MANIFEST = HERE / "MANIFEST.json"

INDITEX_GT = [ROOT / "secrets" / "video_labels_ground_truth.csv", ROOT / "video_labels_ground_truth.csv"]
SPLITS_V3 = SOURCES / "splits_v3.csv"
SPLITS_V3_ORIGIN = "origin/vass/testing 444e32e labelling/splits_v3.csv (frozen, 2026-12-04)"
GARMENTS_GT = ROOT / "garment_gt" / "garments_gt.csv"
GARMENT_LABELS = ROOT / "garment_gt" / "labels" / "jumeyer"
POOL = ROOT / "pool_mining" / "experiments" / "pool_hand_labels" / "comparison.csv"
BALANCED_INDITEX = SOURCES / "balanced_inditex.csv"
VIDEO_LIST = ROOT / "labelling" / "itx_instagram_videos.csv"      # Inditex list with URLs, local only

CATS = ["HAUL", "SHOPPING_DISCOVERY", "OUTFIT_STYLING", "RUNWAYS_EVENTS", "FASHION_COMMENTARY", "NOT_FASHION"]
CLIP_DIRS = [ROOT / "labelling" / "clips", ROOT / "labelling" / "labelling_data" / "clips",
             Path.home() / "Documents/ETH/DSLab/fashion_in_motion_pool_labels/clips"]

COLS = {
    "video_type": ["clip_id", "split", "category", "label_v2", "reviewer_note", "in_garment_gt"],
    "balanced": ["clip_id", "split", "category", "category_source", "selection_group", "plain_random",
                 "label_jumeyer_5cat", "jumeyer_unsure", "api_category", "api_confidence"],
    "garments": ["clip_id", "split", "category", "in_scope", "families", "n_families", "unsure", "notes"],
}
FILES = {
    "video_type/all.csv": "video_type", "video_type/dev.csv": "video_type", "video_type/test.csv": "video_type",
    "video_type/balanced.csv": "balanced",
    "garments/all.csv": "garments", "garments/dev.csv": "garments", "garments/test.csv": "garments",
}


def code(cat):
    """'RUNWAYS/EVENTS' -> RUNWAYS_EVENTS, 'NOT FASHION' -> NOT_FASHION (same code names as split v3)."""
    c = re.sub(r"[ /]", "_", cat.strip().upper())
    assert c in CATS, f"unknown category {cat!r}"
    return c


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, **kw):
    with open(path, newline="", encoding=kw.pop("encoding", "utf-8")) as f:
        return list(csv.DictReader(f, **kw))


def load(task, split="all"):
    """Rows of a shared set. task: 'video_type' or 'garments'; split: 'dev', 'test', 'all' or 'balanced'."""
    rows = read(HERE / task / f"{split}.csv")
    for r in rows:
        if "families" in r:
            r["families"] = [f for f in r["families"].split("|") if f]
    return rows


# ---------------------------------------------------------------- build (needs the local sources)

def build_rows():
    gt_path = next((p for p in INDITEX_GT if p.exists()), None)
    if gt_path is None:
        sys.exit("Henrique's video_labels_ground_truth.csv not found in secrets/ or the repo root")
    inditex = {r["id_video"].strip(): r for r in read(gt_path, encoding="utf-8-sig")}
    split = {r["clip_id"]: r["split"] for r in read(SPLITS_V3)}
    assert set(split) == set(inditex), "Henrique's file and split v3 do not hold the same 400 clips"
    garments = {r["clip_id"]: r["garments"] for r in read(GARMENTS_GT)}
    assert set(garments) <= set(split), "garment ground truth has clips outside the 400"

    vt = []
    for cid in sorted(split):
        r = inditex[cid]
        vt.append({"clip_id": cid, "split": split[cid], "category": code(r["etiqueta_revisada"]),
                   "label_v2": r["etiqueta_estudiante"].strip(),
                   "reviewer_note": " ".join(r["descripcion_revisada"].split()),
                   "in_garment_gt": cid in garments})

    cat = {r["clip_id"]: r["category"] for r in vt}
    gm = []
    for cid in sorted(garments):
        lab = json.loads((GARMENT_LABELS / f"{cid}.json").read_text())
        fams = [f for f in garments[cid].split("|") if f]
        gm.append({"clip_id": cid, "split": split[cid], "category": cat[cid],
                   "in_scope": cat[cid] != "NOT_FASHION", "families": "|".join(fams), "n_families": len(fams),
                   "unsure": bool(lab.get("unsure")), "notes": " ".join((lab.get("notes") or "").split())})

    ind = {}
    if BALANCED_INDITEX.exists():
        ind = {r["clip_id"]: code(r["category"]) for r in read(BALANCED_INDITEX)}
    bal = []
    for r in sorted(read(POOL), key=lambda r: r["clip_id"]):
        cid = r["clip_id"]
        assert cid not in split, f"pool clip {cid} is also in the 400"
        bal.append({"clip_id": cid, "split": "balanced", "category": ind.get(cid, ""),
                    "category_source": "inditex_review" if cid in ind else "pending_inditex",
                    "selection_group": r["group"], "plain_random": r["group"] == "random",
                    "label_jumeyer_5cat": r["hand_category"], "jumeyer_unsure": r["hand_unsure"],
                    "api_category": r["ai_predicted"], "api_confidence": r["ai_confidence"]})

    return {
        "video_type/all.csv": vt,
        "video_type/dev.csv": [r for r in vt if r["split"] == "dev"],
        "video_type/test.csv": [r for r in vt if r["split"] == "test"],
        "video_type/balanced.csv": bal,
        "garments/all.csv": gm,
        "garments/dev.csv": [r for r in gm if r["split"] == "dev"],
        "garments/test.csv": [r for r in gm if r["split"] == "test"],
    }, gt_path


def to_csv(kind, rows):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS[kind], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def counts(rows):
    out = {}
    for r in rows:
        k = r["category"] or "pending"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def cmd_build(args):
    sets, gt_path = build_rows()
    texts = {name: to_csv(FILES[name], rows) for name, rows in sets.items()}
    changed = [n for n, t in texts.items() if not (HERE / n).exists() or (HERE / n).read_text() != t]
    frozen = [n for n in changed if (HERE / n).exists() and n != "video_type/balanced.csv"]
    if frozen and not args.force:
        sys.exit("these shared files would change: " + ", ".join(frozen) +
                 "\nThey are frozen: tell the team first, then rerun with --force.")
    for n, t in texts.items():
        (HERE / n).parent.mkdir(parents=True, exist_ok=True)
        (HERE / n).write_text(t)
    manifest = {
        "note": "sha256 of every shared file; `verify` checks your copy against it.",
        "files": {n: {"sha256": hashlib.sha256(t.encode()).hexdigest(), "clips": len(sets[n]),
                      "by_category": counts(sets[n])} for n, t in texts.items()},
        "sources": {
            "inditex_labels": {"file": gt_path.name, "sha256": sha(gt_path),
                               "what": "Henrique's reviewed labels for the 400 clips (etiqueta_revisada)"},
            "split": {"file": "eval_data/sources/splits_v3.csv", "sha256": sha(SPLITS_V3), "origin": SPLITS_V3_ORIGIN},
            "garments": {"file": "garment_gt/garments_gt.csv", "sha256": sha(GARMENTS_GT)},
            "pool": {"file": str(POOL.relative_to(ROOT)), "sha256": sha(POOL)},
            "balanced_inditex": ({"file": str(BALANCED_INDITEX.relative_to(ROOT)), "sha256": sha(BALANCED_INDITEX)}
                                 if BALANCED_INDITEX.exists() else "not received yet"),
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    for n in texts:
        print(f"{n:26s} {len(sets[n]):4d} clips  {counts(sets[n])}")
    print("changed:", ", ".join(changed) if changed else "nothing")


# ---------------------------------------------------------------- verify (anyone)

def cmd_verify(args):
    m = json.loads(MANIFEST.read_text())
    bad = 0
    for n, info in m["files"].items():
        p = HERE / n
        ok = p.exists() and sha(p) == info["sha256"]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {n:26s} {info['clips']:4d} clips")
    sys.exit("some files differ from the shared version: git checkout eval_data/" if bad else 0)


# ---------------------------------------------------------------- clips (anyone)

def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("no ffmpeg: install it, or  pip install imageio-ffmpeg")


def cmd_clips(args):
    task, split = ("video_type", "balanced") if args.set == "balanced" else (args.task, args.set)
    ids = [r["clip_id"] for r in read(HERE / task / f"{split}.csv")]
    out = HERE / ("clips_full" if args.full else "clips")
    out.mkdir(exist_ok=True)
    dirs = [Path(d).expanduser() for d in args.sources] + ([] if args.full else CLIP_DIRS)
    missing = []
    for cid in ids:
        dst = out / f"{cid}.mp4"
        if dst.exists():
            continue
        hit = next((d / f"{cid}.mp4" for d in dirs if (d / f"{cid}.mp4").exists()), None)
        if hit:
            shutil.copy2(hit, dst)
        else:
            missing.append(cid)
    if missing and args.download:
        if not VIDEO_LIST.exists():
            sys.exit(f"--download needs Inditex's video list at {VIDEO_LIST.relative_to(ROOT)}")
        url = {r["AMANDA_ASSET_ID"]: r["AMANDA_DELIVERY_URL"] for r in read(VIDEO_LIST, encoding="utf-8-sig")}
        exe, still = ffmpeg(), []
        for k, cid in enumerate(missing, 1):
            cut = [] if args.full else ["-t", "20"]
            cmd = [exe, "-y", "-loglevel", "error", "-user_agent", "Mozilla/5.0", "-i", url[cid], *cut,
                   "-c", "copy", "-movflags", "+faststart", str(out / f"{cid}.mp4")]
            ok = subprocess.run(cmd, capture_output=True, timeout=300).returncode == 0
            print(f"[{k}/{len(missing)}] {cid[:8]} {'ok' if ok else 'FAILED'}")
            if not ok:
                (out / f"{cid}.mp4").unlink(missing_ok=True)
                still.append(cid)
        missing = still
    have = len(ids) - len(missing)
    print(f"{task}/{split}: {have}/{len(ids)} clips in {out.relative_to(ROOT)}/"
          + (f"; missing {len(missing)} (use --download or --from DIR)" if missing else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true", help="overwrite frozen files (tell the team first)")
    sub.add_parser("verify")
    c = sub.add_parser("clips")
    c.add_argument("--set", required=True, choices=["dev", "test", "all", "balanced"])
    c.add_argument("--task", default="video_type", choices=["video_type", "garments"])
    c.add_argument("--from", dest="sources", nargs="*", default=[], help="folders with <clip_id>.mp4 to copy from")
    c.add_argument("--download", action="store_true", help="cut missing clips from Inditex's URLs")
    c.add_argument("--full", action="store_true", help="full-length videos (into clips_full/) instead of 20 s")
    args = ap.parse_args()
    {"build": cmd_build, "verify": cmd_verify, "clips": cmd_clips}[args.cmd](args)


if __name__ == "__main__":
    main()
