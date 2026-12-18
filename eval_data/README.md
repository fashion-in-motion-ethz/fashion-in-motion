# Shared evaluation data (final report)

Every number in the final report must come from the clip lists in this folder, with these labels.
Until now each of us tested on different clips (50 dev, 100 dev, 300 test, 136 test fashion clips) and with
different label versions (our 5-category v1 labels, Inditex's 6-category review), so our scores could not be
compared. From now on: same clips, same labels, same files.

## What to report

For every strategy:

1. **Dev** (`dev.csv`): only for choosing and tuning prompts and settings. Never report a dev score as a final result.
2. **Test** (`test.csv`): the main result. Run a configuration on test only when it is final (already run on dev).
3. **All hand-labelled clips** (`all.csv` = dev + test): the largest sample. Prompts were tuned on dev, so this
   score is slightly optimistic; always give the test score next to it.
The pool set (`video_type/balanced.csv`, 125 clips) is **not used for the final scores**: its labels use the old
5-category definitions and were never reviewed by Inditex. It stays here only as a record of the clips. The three
rare classes (HAUL 8, FASHION_COMMENTARY 12, SHOPPING_DISCOVERY 18 clips in all 400) are reported as not
measurable.

## Files

| File | Clips | What it is |
|---|---|---|
| `video_type/dev.csv` | 100 | Tuning set. Inditex's reviewed label in `category` |
| `video_type/test.csv` | 300 | Final test set |
| `video_type/all.csv` | 400 | dev + test |
| `video_type/balanced.csv` | 125 | Pool clips. Not used for the final scores (old 5-category labels only, `category` is empty) |
| `garments/dev.csv` | 50 | Garment ground truth clips in dev. `families` = pipe-separated garment families |
| `garments/test.csv` | 150 | Garment ground truth clips in test |
| `garments/all.csv` | 200 | dev + test |
| `MANIFEST.json` | | sha256 and class counts of every file, and of the sources they were built from |
| `sources/splits_v3.csv` | 400 | Vassili's frozen split v3, copied from `origin/vass/testing` 444e32e |

### Columns

- `category`: Inditex's reviewed label (Henrique's `video_labels_ground_truth.csv`, column `etiqueta_revisada`).
  Code names: `RUNWAYS_EVENTS` and `NOT_FASHION`; write "RUNWAYS/EVENTS" and "NOT FASHION" in the report.
- `label_v2`: our own label before Inditex's review (5 categories). For reference only, never as ground truth.
- `reviewer_note`: Inditex reviewer's explanation, when there is one.
- `in_garment_gt` (video_type): the clip is also in the garment ground truth.
- `in_scope` (garments): False when Inditex now labels the clip NOT FASHION (15 clips: 4 dev, 11 test, e.g.
  bridalwear or costumes). **Garment scores use `in_scope == True` only** (46 dev, 139 test clips); report how
  many clips were dropped.
- `unsure`, `notes` (garments): the labeller's flags (see `garment_gt/prompts/notes_for_next_version.md`).
- `selection_group` (balanced): why the clip was picked. Most groups were picked from the clips where the
  Decisions API gave that answer with high confidence, so the set favours the Decisions API and is not a sample
  of normal traffic. `plain_random == True` marks the 15 clips of a plain random draw.
- `label_jumeyer_5cat`, `api_category`, `api_confidence` (balanced): Juan Carlos's 5-category label and the
  Decisions API's answer from the pool run, for reference.

## Class counts

| Category | dev | test | all | garments dev / test |
|---|---|---|---|---|
| NOT_FASHION | 50 | 148 | 198 | 4 / 11 (out of scope) |
| RUNWAYS_EVENTS | 23 | 71 | 94 | 22 / 69 |
| OUTFIT_STYLING | 17 | 53 | 70 | 15 / 48 |
| SHOPPING_DISCOVERY | 5 | 13 | 18 | 4 / 7 |
| FASHION_COMMENTARY | 3 | 9 | 12 | 3 / 9 |
| HAUL | 2 | 6 | 8 | 2 / 6 |
| **Total** | **100** | **300** | **400** | **50 / 150** |

All clips of one Instagram account are in the same split (see Vassili's `labelling/splits_v3.md` on
`origin/vass/testing`). The 125 balanced clips share no clip and no creator with the 400.

## Commands

```bash
# 1. check that your copy is the shared one (sha256 against MANIFEST.json)
python eval_data/eval_data.py verify

# 2. put the mp4s of a set into eval_data/clips/ (first 20 s; not in git)
python eval_data/eval_data.py clips --set test                        # copies from labelling/clips if you have them
python eval_data/eval_data.py clips --set test --from ~/my/clips      # or from any folder of <clip_id>.mp4
python eval_data/eval_data.py clips --set balanced --download         # or cut them from Inditex's URLs
python eval_data/eval_data.py clips --set dev --full --download       # full-length videos, into clips_full/
```

`--download` needs Inditex's video list at `labelling/itx_instagram_videos.csv` (local, not in git) and ffmpeg
(or `pip install imageio-ffmpeg`).

In Python:

```python
import sys; sys.path.insert(0, "eval_data")
from eval_data import load
test = load("video_type", "test")                                   # list of dicts
gt = [r for r in load("garments", "test") if r["in_scope"] == "True"] # families is a list
```

## Rules

- Don't edit these CSVs and don't draw your own split. If something looks wrong, tell Juan Carlos.
- `dev`, `test` and `all` are frozen: `build` refuses to change them without `--force`.
- `balanced.csv` is not used for the final scores; don't compute results on it.
- Results computed on older splits (v2: 50 dev / 100 test, 5 categories) are not comparable and must be rerun.

## Rebuilding (Juan Carlos)

`python eval_data/eval_data.py build` reads Henrique's file (`secrets/` or the repo root; it has usernames and
stays out of git), `sources/splits_v3.csv`, `garment_gt/` and `pool_mining/experiments/pool_hand_labels/`.
