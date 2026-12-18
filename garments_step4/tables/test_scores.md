# Step 4: garment extraction input, v3 test split

150 ground-truth clips in v3 test; 139 of them are fashion in Henrique's review (main table). Ground truth: Juan Carlos's garment GT (Gemini 3.1 Pro draft from 20 s video + human keyframes, family level corrected by hand; blind check on 10 clips: F1 0.75). It leans towards Gemini and towards video + keyframe inputs, so Decisions API rows are at a disadvantage. Family level only: attributes are not scored.

## Main: 139 fashion clips (each candidate on the clips it has)

| group | candidate | clips | Taxonomy F1 [95%] | precision | recall | grouped F1 | recall clothing / footwear / accessories | families/video (GT) | USD per 10 s (billed / no cache discount / 2027 list) | API s per 10 s | what |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new | **V** | 139 | 0.744 [0.70-0.79] | 0.919 | 0.631 | 0.780 | 0.68 / 0.43 / 0.63 | 3.2 (4.66) | 0.01409 / 0.01820 / 0.02818 | 19.64 | whole 20 s clip, Gemini default 1 frame/s + audio |
| new | **P4** | 139 (2 no call) | 0.665 [0.62-0.71] | 0.868 | 0.515 | 0.700 | 0.51 / 0.51 / 0.53 | 2.77 (4.66) | 0.01466 / 0.01845 / 0.02932 | 19.19 | up to 4 keyframes from the modular pipeline (YOLO pose, tracking, protagonist, coverage), picked as in bench/configs/_modular_common.py |
| new | **VP4** | 138 (1 failed) (2 no call) | 0.756 [0.71-0.80] | 0.902 | 0.640 | 0.786 | 0.66 / 0.53 / 0.64 | 3.33 (4.69) | 0.01613 / 0.02001 / 0.03225 | 21.10 | whole clip + the same pipeline keyframes |
| reference | **PRO** | 139 | 0.968 [0.94-0.99] | 0.983 | 0.986 | 0.981 | 0.99 / 0.94 / 1.00 | 4.68 (4.66) |  /  /  |  | Gemini 3.1 Pro draft the GT was corrected from (biased upwards; reference only) |

## By Henrique's video type (Taxonomy F1 [95%], clips)

| candidate | RUNWAYS_EVENTS | other fashion | NOT_FASHION (Henrique) |
|---|---|---|---|
| V | 0.735 [0.68-0.79], 69 | 0.753 [0.69-0.82], 70 | 0.855 [0.71-0.96], 11 |
| P4 | 0.656 [0.59-0.72], 69 | 0.673 [0.61-0.74], 70 | 0.886 [0.81-0.96], 11 |
| VP4 | 0.755 [0.69-0.81], 69 | 0.757 [0.69-0.82], 69 | 0.896 [0.82-0.96], 11 |
| PRO | 0.993 [0.98-1.00], 69 | 0.944 [0.90-0.98], 70 | 0.901 [0.71-1.00], 11 |

## Shortlist (rule fixed in PROTOCOL.md before any result)

- V: 0.744, minus best (VP4) -0.014 [-0.055, +0.028] -> cannot be told apart; USD per 10 s billed 0.01409, without cache discount 0.0182
- P4: 0.665, minus best (VP4) -0.094 [-0.129, -0.059] -> clearly worse; USD per 10 s billed 0.01466, without cache discount 0.01845
- VP4: 0.756, minus best (VP4) +0.000 [+0.000, +0.000] -> cannot be told apart; USD per 10 s billed 0.01613, without cache discount 0.02001
- cheapest that cannot be told apart from the best: V without cache discount, V as billed

**Recommendation (first) and shortlist: V, VP4**

## Where the money goes (mean per call, fashion clips; step 4b)

| input | prompt text tokens | media tokens | cached | output | thinking | prompt text share of cost | output+thinking share | USD per call (intro) |
|---|---|---|---|---|---|---|---|---|
| V | 14,077 | 1,092 | 7,885 | 990 | 2,269 | 29% | 67% | $0.0183 |
| P4 | 14,110 | 2,192 | 7,383 | 747 | 2,466 | 29% | 62% | $0.0193 |
| VP4 | 14,124 | 3,298 | 7,604 | 1,013 | 2,560 | 26% | 63% | $0.0213 |

Paired against V (whole video), same clips, mean difference in per-clip F1 [95% bootstrap]:

- P4: -0.079 [-0.126, -0.034] -> worse (139 clips)
- VP4: +0.014 [-0.028, +0.055] -> within noise (138 clips)
- PRO: +0.224 [+0.180, +0.266] -> better (139 clips)

Clothing / footwear / accessories in the GT of these clips: 385 / 89 / 174 family occurrences.
Cost: bench/prices.py rules (cached input at the cache price), USD per 10 s of video; BG/AG/DG include the video-type question they answer in the same call. IH: sum of its per-image calls. API time excludes local YOLO time. PRO: cost not recorded here (about $0.10 per clip with Gemini Pro, Juan Carlos).
