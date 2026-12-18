# Whole pipeline with N1-low (test, offline from saved answers, as 13_unified.py)

Garment F1 on 136 fashion clips (a blocked clip gets no garments); cost per 1,000 videos of the 300-clip test mix, billed, introductory price; usd_unique_list = x 86,036 unique videos.

| stage1 | stage2 | f1 | lo | hi | clips | fashion_passed | notfashion_passed | usd_per_1000_videos | usd_stage1 | usd_unique_list |
|---|---|---|---|---|---|---|---|---|---|---|
| R7 | N1 | 0.763 | 0.718 | 0.807 | 136 | 0.941 | 0.068 | 9.56 | 0.16 | 823 |
| R7 | N1-low | 0.779 | 0.734 | 0.823 | 136 | 0.941 | 0.068 | 4.01 | 0.16 | 345 |
| R1 | N1 | 0.785 | 0.741 | 0.826 | 136 | 0.987 | 0.101 | 10.37 | 0.23 | 892 |
| R1 | N1-low | 0.797 | 0.755 | 0.836 | 136 | 0.987 | 0.101 | 4.38 | 0.23 | 377 |
| perfect | N1 | 0.798 | 0.759 | 0.836 | 136 | 1.0 | 0.0 | 9.34 | 0.0 | 804 |
| perfect | N1-low | 0.808 | 0.77 | 0.844 | 136 | 1.0 | 0.0 | 3.82 | 0.0 | 329 |
