# Eval split v3 (2026-12-04)

300 test / 100 dev clips, labelled with the 6-category taxonomy. Replaces `splits_v2.csv` (100 test / 50 dev / 244 pool / 6 ambiguous, 5 categories) for every new experiment. Old experiments keep using v2 and are not comparable.

| File | What | In git |
|---|---|---|
| `labels_v3.csv` | `clip_id, category, reviewer_note`: the gold label of each clip | yes |
| `splits_v3.csv` | `clip_id, split`: frozen | yes |
| `make_split_v3.py` | rebuilds the two files above from the Inditex file and checks that the frozen split is reproduced | yes |
| `secrets/video_labels_ground_truth.csv` | the file Inditex sent (has usernames) | no |
| `secrets/splits_v3_full.csv` | split + gold label + URL + creator, written by the script | no |

## Gold labels

Inditex reviewed all 400 clips of the v2 labelling with the new definitions (one reviewer per clip). Their label is the gold label as it is, with no second pass by us. In code the labels are `RUNWAYS_EVENTS` and `NOT_FASHION`; the official spellings "RUNWAYS/EVENTS" and "NOT FASHION" are for reports only.

152 of the 400 labels differ from our v2 labels. The largest moves: 91 clips FASHION_COMMENTARY -> RUNWAYS_EVENTS, 24 FASHION_COMMENTARY -> OUTFIT_STYLING, 10 FASHION_COMMENTARY -> NOT_FASHION. 82 clips have a reviewer note that explains the decision.

## How the split was drawn

- The 100 test clips and the 50 dev clips of v2 stay where they are. Dev clips were used for tuning, so none of them may enter test.
- The 250 pool and ambiguous clips are all used, because no configuration needs a separate pool: few-shot examples can come from dev. 50 of them go to dev, 200 to test.
- Dev holds about a quarter of every category (`DEV_TARGET` in the script). Test gets the rest.
- All clips of one Instagram account are in the same split (257 creators: 186 in test, 71 in dev, none in both).
- The draw is deterministic: creators are walked in the order of `sha256("42:<attempt>:<username>")` and taken if they fit the remaining dev quota. Attempt 0 filled the quota exactly.

## Size and what it can measure

Margins are 95% Wilson half-widths for a true score of 0.75 (narrower if the score is higher). For a category the score is its recall.

| Category | Test clips | Margin | Dev clips | Margin |
|---|---|---|---|---|
| All clips (accuracy) | 300 | ±5 | 100 | ±8 |
| NOT_FASHION | 148 | ±7 | 50 | ±12 |
| RUNWAYS_EVENTS | 71 | ±10 | 23 | ±17 |
| OUTFIT_STYLING | 53 | ±11 | 17 | ±19 |
| SHOPPING_DISCOVERY | 13 | ±22 | 5 | ±31 |
| FASHION_COMMENTARY | 9 | ±25 | 3 | ±35 |
| HAUL | 6 | ±29 | 2 | ±39 |

- Accuracy and fashion vs not fashion are measurable on both splits. Dev is for coarse choices only: a gap under about 8 points between two configurations on dev is noise. Compare configurations on the same clips with a paired test (McNemar).
- The three large categories are readable on test, coarse on dev.
- SHOPPING_DISCOVERY, FASHION_COMMENTARY and HAUL are **not measurable** with this data (38 clips in total). Report them as such. About 30 more test clips of each would bring them to about ±15.

## Rules

- Tune on dev only. Run a configuration on test only with a prompt that was already run on dev.
- `splits_v3.csv` is frozen: the script never rewrites it without `--force`.
