# Step 4: garment extraction input, v3 dev split

50 ground-truth clips in v3 dev; 46 of them are fashion in Henrique's review (main table). Ground truth: Juan Carlos's garment GT (Gemini 3.1 Pro draft from 20 s video + human keyframes, family level corrected by hand; blind check on 10 clips: F1 0.75). It leans towards Gemini and towards video + keyframe inputs, so Decisions API rows are at a disadvantage. Family level only: attributes are not scored.

## Main: 46 fashion clips (each candidate on the clips it has)

| group | candidate | clips | Taxonomy F1 [95%] | precision | recall | grouped F1 | recall clothing / footwear / accessories | families/video (GT) | USD per 10 s (billed / no cache discount / 2027 list) | API s per 10 s | what |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new | **V** | 46 | 0.776 [0.70-0.84] | 0.934 | 0.670 | 0.797 | 0.69 / 0.52 / 0.68 | 3.63 (5.07) | 0.01544 / 0.01753 / 0.03089 | 16.93 | whole 20 s clip, Gemini default 1 frame/s + audio |
| new | **V2** | 46 | 0.758 [0.67-0.83] | 0.956 | 0.652 | 0.771 | 0.67 / 0.62 / 0.63 | 3.46 (5.07) | 0.01174 / 0.01730 / 0.02347 | 16.43 | repeat of V, identical request (measures run-to-run noise; not a candidate) |
| new | **U4** | 46 | 0.750 [0.68-0.82] | 0.890 | 0.627 | 0.774 | 0.66 / 0.48 / 0.60 | 3.57 (5.07) | 0.01750 / 0.02046 / 0.03500 | 18.35 | 4 evenly spaced full-resolution frames |
| new | **U8** | 45 (1 failed) | 0.741 [0.66-0.81] | 0.930 | 0.635 | 0.748 | 0.64 / 0.65 / 0.63 | 3.49 (5.11) | 0.01918 / 0.02322 / 0.03837 | 18.74 | 8 evenly spaced full-resolution frames |
| new | **P4** | 46 | 0.744 [0.67-0.81] | 0.922 | 0.609 | 0.757 | 0.61 / 0.57 / 0.63 | 3.35 (5.07) | 0.01509 / 0.01870 / 0.03018 | 18.20 | up to 4 keyframes from the modular pipeline (YOLO pose, tracking, protagonist, coverage), picked as in bench/configs/_modular_common.py |
| new | **VP4** | 46 | 0.791 [0.71-0.86] | 0.952 | 0.682 | 0.798 | 0.69 / 0.62 / 0.68 | 3.63 (5.07) | 0.01626 / 0.01997 / 0.03252 | 19.69 | whole clip + the same pipeline keyframes |
| new | **H** | 46 | 0.766 [0.70-0.83] | 0.926 | 0.648 | 0.773 | 0.69 / 0.52 / 0.61 | 3.54 (5.07) | 0.01734 / 0.02133 / 0.03469 | 19.43 | the human keyframes: union of every labeller's keyframes in the v2 labels, exact frames (as the GT draft used; ceiling for frame choice, not available in production) |
| existing | **DG** | 26 | 0.447 [0.35-0.54] | 0.369 | 0.629 | 0.561 | 0.71 / 0.61 / 0.47 | 8.65 (5.08) | 0.00035 / 0.00035 / 0.00035 | 1.43 | Decisions API, 36 yes/no garment questions, 20 s clip (bench run as is: no garments if it called the video NOT_FASHION) [Chris, 4 Dec] |
| existing | **DG-ungated** | 26 | 0.431 [0.34-0.51] | 0.361 | 0.659 | 0.551 | 0.73 / 0.61 / 0.53 | 9.27 (5.08) | 0.00035 / 0.00035 / 0.00035 | 1.43 | same DG answers, garments kept on every clip (p(yes) >= 0.5) |
| existing | **DGF** | 26 | 0.442 [0.34-0.54] | 0.364 | 0.629 | 0.555 | 0.70 / 0.69 / 0.47 | 8.77 (5.08) | 0.00040 / 0.00040 / 0.00040 | 1.30 | Decisions API garments on the full-length video [Chris, 4 Dec] |
| existing | **BG** | 26 | 0.721 [0.62-0.81] | 0.686 | 0.811 | 0.801 | 0.85 / 0.61 / 0.80 | 6.0 (5.08) | 0.00297 / 0.00297 / 0.00595 | 5.58 | Gemini 3.8 Flash 1 fps, video type + garment list in one call [23 Nov baseline] |
| existing | **AG** | 26 | 0.743 [0.63-0.84] | 0.675 | 0.848 | 0.786 | 0.89 / 0.77 / 0.80 | 6.38 (5.08) | 0.00976 / 0.00976 / 0.01953 | 19.37 | Gemini 3.8 Flash agentic, video type + garment list in one call [23 Nov baseline] |
| existing | **IH** | 26 | 0.801 [0.73-0.87] | 0.838 | 0.742 | 0.817 | 0.73 / 0.69 / 0.78 | 4.5 (5.08) | 0.06020 / 0.07117 / 0.12040 | 66.22 | Inditex's own method: production prompt, one call PER IMAGE, human keyframes [your 1 Dec run] |
| reference | **PRO** | 46 | 0.986 [0.97-1.00] | 0.987 | 0.991 | 0.991 | 1.00 / 0.91 / 1.00 | 5.09 (5.07) |  /  /  |  | Gemini 3.1 Pro draft the GT was corrected from (biased upwards; reference only) |

## Same 26 clips for every candidate (the fashion clips the existing predictions cover)

| group | candidate | clips | Taxonomy F1 [95%] | precision | recall | grouped F1 | recall clothing / footwear / accessories | families/video (GT) | USD per 10 s (billed / no cache discount / 2027 list) | API s per 10 s | what |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new | **V** | 26 | 0.789 [0.70-0.88] | 0.919 | 0.689 | 0.819 | 0.70 / 0.46 / 0.75 | 3.81 (5.08) | 0.01621 / 0.01803 / 0.03243 | 17.29 | whole 20 s clip, Gemini default 1 frame/s + audio |
| new | **V2** | 26 | 0.780 [0.66-0.89] | 0.949 | 0.705 | 0.796 | 0.71 / 0.61 / 0.72 | 3.77 (5.08) | 0.01202 / 0.01763 / 0.02404 | 16.35 | repeat of V, identical request (measures run-to-run noise; not a candidate) |
| new | **U4** | 26 | 0.763 [0.66-0.86] | 0.887 | 0.652 | 0.794 | 0.68 / 0.31 / 0.70 | 3.73 (5.08) | 0.01718 / 0.02054 / 0.03437 | 18.57 | 4 evenly spaced full-resolution frames |
| new | **U8** | 25 (1 failed) | 0.764 [0.64-0.86] | 0.935 | 0.667 | 0.770 | 0.68 / 0.58 / 0.68 | 3.68 (5.16) | 0.02025 / 0.02406 / 0.04049 | 19.80 | 8 evenly spaced full-resolution frames |
| new | **P4** | 26 | 0.795 [0.72-0.87] | 0.935 | 0.652 | 0.801 | 0.66 / 0.46 / 0.70 | 3.54 (5.08) | 0.01478 / 0.01884 / 0.02956 | 18.38 | up to 4 keyframes from the modular pipeline (YOLO pose, tracking, protagonist, coverage), picked as in bench/configs/_modular_common.py |
| new | **VP4** | 26 | 0.790 [0.69-0.88] | 0.948 | 0.697 | 0.800 | 0.72 / 0.54 / 0.70 | 3.73 (5.08) | 0.01652 / 0.02023 / 0.03304 | 20.84 | whole clip + the same pipeline keyframes |
| new | **H** | 26 | 0.813 [0.76-0.87] | 0.929 | 0.689 | 0.821 | 0.70 / 0.54 / 0.72 | 3.77 (5.08) | 0.01770 / 0.02171 / 0.03540 | 20.35 | the human keyframes: union of every labeller's keyframes in the v2 labels, exact frames (as the GT draft used; ceiling for frame choice, not available in production) |
| existing | **DG** | 26 | 0.447 [0.35-0.54] | 0.369 | 0.629 | 0.561 | 0.71 / 0.61 / 0.47 | 8.65 (5.08) | 0.00035 / 0.00035 / 0.00035 | 1.43 | Decisions API, 36 yes/no garment questions, 20 s clip (bench run as is: no garments if it called the video NOT_FASHION) [Chris, 4 Dec] |
| existing | **DG-ungated** | 26 | 0.431 [0.34-0.51] | 0.361 | 0.659 | 0.551 | 0.73 / 0.61 / 0.53 | 9.27 (5.08) | 0.00035 / 0.00035 / 0.00035 | 1.43 | same DG answers, garments kept on every clip (p(yes) >= 0.5) |
| existing | **DGF** | 26 | 0.442 [0.34-0.54] | 0.364 | 0.629 | 0.555 | 0.70 / 0.69 / 0.47 | 8.77 (5.08) | 0.00040 / 0.00040 / 0.00040 | 1.30 | Decisions API garments on the full-length video [Chris, 4 Dec] |
| existing | **BG** | 26 | 0.721 [0.62-0.81] | 0.686 | 0.811 | 0.801 | 0.85 / 0.61 / 0.80 | 6.0 (5.08) | 0.00297 / 0.00297 / 0.00595 | 5.58 | Gemini 3.8 Flash 1 fps, video type + garment list in one call [23 Nov baseline] |
| existing | **AG** | 26 | 0.743 [0.63-0.84] | 0.675 | 0.848 | 0.786 | 0.89 / 0.77 / 0.80 | 6.38 (5.08) | 0.00976 / 0.00976 / 0.01953 | 19.37 | Gemini 3.8 Flash agentic, video type + garment list in one call [23 Nov baseline] |
| existing | **IH** | 26 | 0.801 [0.73-0.87] | 0.838 | 0.742 | 0.817 | 0.73 / 0.69 / 0.78 | 4.5 (5.08) | 0.06020 / 0.07117 / 0.12040 | 66.22 | Inditex's own method: production prompt, one call PER IMAGE, human keyframes [your 1 Dec run] |
| reference | **PRO** | 26 | 0.976 [0.95-1.00] | 0.977 | 0.985 | 0.984 | 1.00 / 0.85 / 1.00 | 5.12 (5.08) |  /  /  |  | Gemini 3.1 Pro draft the GT was corrected from (biased upwards; reference only) |

## By Henrique's video type (Taxonomy F1 [95%], clips)

| candidate | RUNWAYS_EVENTS | other fashion | NOT_FASHION (Henrique) |
|---|---|---|---|
| V | 0.762 [0.64-0.86], 22 | 0.790 [0.70-0.87], 24 | 0.850 [0.70-1.00], 4 |
| V2 | 0.745 [0.61-0.85], 22 | 0.770 [0.64-0.87], 24 | 0.900 [0.80-1.00], 4 |
| U4 | 0.716 [0.60-0.82], 22 | 0.780 [0.69-0.86], 24 | 0.848 [0.70-1.00], 4 |
| U8 | 0.721 [0.59-0.83], 22 | 0.759 [0.66-0.85], 23 | 0.848 [0.70-1.00], 4 |
| P4 | 0.709 [0.59-0.81], 22 | 0.777 [0.69-0.85], 24 | 0.825 [0.62-1.00], 4 |
| VP4 | 0.766 [0.63-0.87], 22 | 0.813 [0.71-0.89], 24 | 0.936 [0.87-1.00], 4 |
| H | 0.752 [0.66-0.84], 22 | 0.779 [0.68-0.85], 24 | 0.807 [0.61-1.00], 4 |
| DG | 0.484 [0.29-0.68], 8 | 0.431 [0.32-0.53], 18 | 0.372 [0.00-0.61], 3 |
| DG-ungated | 0.359 [0.17-0.53], 8 | 0.463 [0.37-0.55], 18 | 0.594 [0.50-0.67], 3 |
| DGF | 0.497 [0.30-0.70], 8 | 0.417 [0.31-0.52], 18 | 0.333 [0.00-0.50], 3 |
| BG | 0.737 [0.60-0.87], 8 | 0.714 [0.56-0.84], 18 | 0.509 [0.00-0.80], 3 |
| AG | 0.776 [0.64-0.90], 8 | 0.728 [0.57-0.86], 18 | 0.509 [0.00-0.80], 3 |
| IH | 0.738 [0.59-0.88], 8 | 0.829 [0.76-0.89], 18 | 0.746 [0.57-1.00], 3 |
| PRO | 0.991 [0.97-1.00], 22 | 0.982 [0.96-1.00], 24 | 1.000 [1.00-1.00], 4 |

## Shortlist (rule fixed in PROTOCOL.md before any result)

- V: 0.776, minus best (VP4) -0.014 [-0.054, +0.024] -> cannot be told apart; USD per 10 s billed 0.01544, without cache discount 0.01753
- U4: 0.750, minus best (VP4) -0.041 [-0.114, +0.030] -> cannot be told apart; USD per 10 s billed 0.0175, without cache discount 0.02046
- U8: 0.741, minus best (VP4) -0.045 [-0.089, -0.006] -> clearly worse; USD per 10 s billed 0.01918, without cache discount 0.02322
- P4: 0.744, minus best (VP4) -0.046 [-0.113, +0.027] -> cannot be told apart; USD per 10 s billed 0.01509, without cache discount 0.0187
- VP4: 0.791, minus best (VP4) +0.000 [+0.000, +0.000] -> cannot be told apart; USD per 10 s billed 0.01626, without cache discount 0.01997
- cheapest that cannot be told apart from the best: V without cache discount, P4 as billed

**Shortlist for test: V, P4, VP4**

Run-to-run noise (V repeated as V2, identical requests, 46 clips): Taxonomy F1 0.776 vs 0.758 (difference -0.019 [-0.063, +0.020]); per-clip answer changed on 13 clips.

## Where the money goes (mean per call, fashion clips; step 4b)

| input | prompt text tokens | media tokens | cached | output | thinking | prompt text share of cost | output+thinking share | USD per call (intro) |
|---|---|---|---|---|---|---|---|---|
| V | 14,077 | 1,176 | 4,165 | 1,076 | 2,176 | 37% | 59% | $0.0208 |
| V2 | 14,077 | 1,176 | 11,113 | 1,026 | 2,144 | 19% | 75% | $0.0158 |
| U4 | 14,131 | 4,337 | 5,906 | 1,048 | 2,615 | 28% | 58% | $0.0236 |
| U8 | 14,175 | 8,672 | 7,982 | 1,071 | 2,618 | 20% | 54% | $0.0256 |
| P4 | 14,111 | 2,384 | 7,225 | 922 | 2,505 | 28% | 63% | $0.0203 |
| VP4 | 14,125 | 3,561 | 7,418 | 1,100 | 2,544 | 25% | 62% | $0.0219 |
| H | 14,131 | 4,357 | 7,969 | 1,088 | 2,886 | 22% | 64% | $0.0234 |

Paired against V (whole video), same clips, mean difference in per-clip F1 [95% bootstrap]:

- V2: -0.019 [-0.063, +0.020] -> within noise (46 clips)
- U4: -0.027 [-0.100, +0.042] -> within noise (46 clips)
- U8: -0.031 [-0.076, +0.013] -> within noise (45 clips)
- P4: -0.032 [-0.105, +0.046] -> within noise (46 clips)
- VP4: +0.014 [-0.024, +0.054] -> within noise (46 clips)
- H: -0.011 [-0.058, +0.037] -> within noise (46 clips)
- DG: -0.342 [-0.474, -0.202] -> worse (26 clips)
- DG-ungated: -0.359 [-0.494, -0.215] -> worse (26 clips)
- DGF: -0.348 [-0.478, -0.207] -> worse (26 clips)
- BG: -0.068 [-0.209, +0.073] -> within noise (26 clips)
- AG: -0.047 [-0.180, +0.085] -> within noise (26 clips)
- IH: +0.012 [-0.059, +0.083] -> within noise (26 clips)
- PRO: +0.210 [+0.144, +0.281] -> better (46 clips)

Clothing / footwear / accessories in the GT of these clips: 137 / 21 / 75 family occurrences.
Cost: bench/prices.py rules (cached input at the cache price), USD per 10 s of video; BG/AG/DG include the video-type question they answer in the same call. IH: sum of its per-image calls. API time excludes local YOLO time. PRO: cost not recorded here (about $0.10 per clip with Gemini Pro, Juan Carlos).
