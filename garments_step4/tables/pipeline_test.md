# Whole pipeline on the v3 test clips (offline: existing answers, no API call)

300 test clips (152 fashion, 148 not fashion, Henrique's labels); garment score on the 139 fashion clips with garment GT (a clip stage 1 blocks gets no garments). Stage 1 = Vassili's configurations (origin/vass/testing, bench/experiments/2026-12-05_test_pareto-test); stage 2 = our garment tagger. Cost = stage 1 on every video + stage 2 on the videos stage 1 passes, USD per 1,000 videos of this test mix (billed, intro price). Gate = keep only videos whose stage-1 confidence (highest class probability, Vassili's rule) is at least the threshold; the others are discarded (paid for stage 1, no garments). With a gate, the garment F1 is on the kept fashion clips only, and 'fashion passed' shows how many fashion videos lose their garments.

| stage 1 | gate | stage 2 | video type accuracy | fashion passed | not-fashion passed | videos kept | end-to-end garment F1 [95%] | USD per 1,000 videos | of which stage 1 |
|---|---|---|---|---|---|---|---|---|---|
| perfect (Henrique's labels) |  | V | 1.0 | 100% | 0% | 100% | 0.744 (139 clips) | 9.26 | 0.0 |
| perfect (Henrique's labels) |  | VP4 | 1.0 | 100% | 0% | 100% | 0.756 (138 clips) | 10.81 | 0.0 |
| D |  | V | 0.697 | 100% | 48% | 100% | 0.744 [0.7-0.789] (139 clips) | 13.82 | 0.23 |
| D |  | VP4 | 0.697 | 100% | 48% | 100% | 0.756 [0.711-0.798] (138 clips) | 16.09 | 0.23 |
| L12 |  | V | 0.81 | 97% | 24% | 100% | 0.726 [0.677-0.775] (139 clips) | 11.24 | 0.03 |
| L12 |  | VP4 | 0.81 | 97% | 24% | 100% | 0.739 [0.688-0.786] (138 clips) | 13.11 | 0.03 |
| L12 | >= 0.7 | V | 0.905 | 56% | 10% | 63% | 0.702 [0.644-0.759] (82 clips) | 6.06 | 0.03 |
| L12 | >= 0.7 | VP4 | 0.905 | 56% | 10% | 63% | 0.712 [0.655-0.768] (82 clips) | 7.07 | 0.03 |
| L12 | >= 0.9 | V | 0.99 | 30% | 1% | 33% | 0.714 [0.651-0.777] (44 clips) | 2.89 | 0.03 |
| L12 | >= 0.9 | VP4 | 0.99 | 30% | 1% | 33% | 0.714 [0.631-0.781] (44 clips) | 3.37 | 0.03 |
| RS7 |  | V | 0.853 | 93% | 10% | 100% | 0.71 [0.661-0.758] (139 clips) | 9.56 | 0.06 |
| RS7 |  | VP4 | 0.853 | 93% | 10% | 100% | 0.722 [0.672-0.769] (138 clips) | 11.15 | 0.06 |
| RS7 | >= 0.7 | V | 0.957 | 49% | 1% | 61% | 0.706 [0.643-0.767] (73 clips) | 4.75 | 0.06 |
| RS7 | >= 0.7 | VP4 | 0.957 | 49% | 1% | 61% | 0.691 [0.628-0.755] (73 clips) | 5.54 | 0.06 |
| R7 |  | V | 0.897 | 94% | 7% | 100% | 0.704 [0.653-0.756] (139 clips) | 9.48 | 0.16 |
| R7 |  | VP4 | 0.897 | 94% | 7% | 100% | 0.72 [0.672-0.769] (138 clips) | 11.04 | 0.16 |
| R7 | >= 0.7 | V | 0.966 | 71% | 3% | 78% | 0.738 [0.685-0.789] (100 clips) | 6.98 | 0.16 |
| R7 | >= 0.7 | VP4 | 0.966 | 71% | 3% | 78% | 0.746 [0.696-0.79] (100 clips) | 8.12 | 0.16 |
| R1 |  | V | 0.903 | 99% | 10% | 100% | 0.73 [0.682-0.78] (139 clips) | 10.28 | 0.23 |
| R1 |  | VP4 | 0.903 | 99% | 10% | 100% | 0.742 [0.696-0.786] (138 clips) | 11.96 | 0.23 |

Scale: Inditex's video list has 87,198 videos. At the cost per 1,000 videos above, the whole list costs about perfect (Henrique's labels): $807, D: $1,205, L12: $980, RS7: $834, R7: $827, R1: $896 (first 20 s of each video, intro price, test mix).
