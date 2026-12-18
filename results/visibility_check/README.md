# Visibility check: stage 7 vs human labels

Tests **only the visibility step** (`pipeline/stages/s07_visibility.py`), not the full pipeline.
For each labelled clip, the biggest person in each frame (a test shortcut, not the pipeline's protagonist choice)
is passed through the original `region_score` and `view_of`, and the answers are compared with protagonist #1 of
the human label. Notebook: `simple/visibility_check.ipynb`.

- Labels: 23 videos with a protagonist, labelled by jumeyer (guide v3)
- Settings: `kp_conf=0.5`, `edge_margin=0.01`, `view_margin=0.15` (config.yaml), `SCORE_MIN=0.5`, `MIN_FRAMES=2`, 2 fps
- `head` is not compared: s07 has no head region. `lower_body` = s07 `lower` or `legs`.

## Agreement with the human label

| answer | baseline (upper = shoulders + hips) | upper = shoulders only |
|---|---|---|
| upper_body | 91% | **100%** |
| arms | 91% | 91% |
| lower_body | 91% | 91% |
| feet | 87% | 87% |
| upper_body front | 87% | **96%** |
| upper_body back | 91% | 91% |
| lower_body front | 87% | 87% |
| lower_body back | 91% | 91% |

The shoulders-only change added no false positives (no case where s07 says visible and the label says no).

## Why it disagrees (baseline)

The `failures/*.jpg` images are not published: they are frames of Inditex's videos with faces visible.

| # | image | what goes wrong | belongs to | status |
|---|---|---|---|---|
| 1 | `failures/1_hands_and_objects.jpg` | hands/objects near the camera; body points land on hands | detection / "useful?" filter | open, low priority |
| 2 | `failures/2_closeup_no_hips.jpg` | upper body visible but hips out of frame | s07 `REGIONS` | **fixed** (shoulders only) |
| 3 | `failures/3_turning_never_back.jpg` | face stays visible in profile, so never "back" | s07 `view_of` | open |
| 4 | `failures/4_wrong_person.jpg` | biggest person is not the labelled protagonist | stage 6 / test shortcut | open: retest with pipeline protagonists |
| 5 | `failures/5_sitting_side_on.jpg` | side-on, labelled "front" (guide says side = neither) | label or s07 `view_of` | open: check the label first |

## Limits

23 videos, one labeller. Only protagonist #1 is compared, with the biggest person per frame.
