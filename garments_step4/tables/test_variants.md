# Round 3: thinking level and model, test (rules: PROTOCOL.md, written before any call)

Same 136 test clips as Table 3 (clips without an answer from a variant are dropped from its paired comparison and counted under 'missing'). Paired range = bootstrap of the per-clip F1 difference to N1. Costs: USD per hour of video at introductory prices (no cache = Table 3's unit; billed = with the cache discount), and billed at list prices from 2027.

| tag | what changes | clips (missing) | F1 [95%] | vs N1 [95%] | P | R | $/h no cache | $/h billed | $/h billed 2027 | thinking tok | output tok | latency s | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N1 | 3.8 Flash, model default thinking (MEDIUM): the baseline | 136 (0) | 0.798 [0.759, 0.836] | +0.000 [+0.000, +0.000] | 0.87 | 0.75 | 7.09 | 5.12 | 10.23 | 2,449 | 1,296 | 25.7 | baseline |
| N1_low | 3.8 Flash, thinking LOW | 136 (0) | 0.818 [0.779, 0.854] | +0.020 [-0.017, +0.057] | 0.88 | 0.77 | 4.19 | 2.27 | 4.55 | 24 | 930 | 8.4 | no loss (range above -0.03) |
| N1_low2 | 3.8 Flash, thinking LOW, identical repeat of N1_low (addendum) | 136 (0) | 0.808 [0.770, 0.844] | +0.010 [-0.029, +0.049] | 0.86 | 0.77 | 4.21 | 2.10 | 4.19 | 19 | 960 | 8.5 | no loss (range above -0.03) |
| N1_high | 3.8 Flash, thinking HIGH | 136 (0) | 0.826 [0.792, 0.858] | +0.028 [+0.005, +0.052] | 0.80 | 0.84 | 15.91 | 13.96 | 27.92 | 10,153 | 2,059 | 77.1 | reported: difference with its range |
| N1_lite | 3.5 Flash-Lite, its default thinking (MINIMAL) | 136 (0) | 0.659 [0.612, 0.714] | -0.138 [-0.186, -0.092] | 0.78 | 0.61 | 2.00 | 1.87 | 1.87 | 0 | 1,043 | 4.8 | loss (range below 0) |
| N1_h4low | Gemini 4 Hydrogen, thinking LOW | 136 (0) | 0.818 [0.782, 0.852] | +0.020 [-0.015, +0.054] | 0.76 | 0.89 | 13.07 | 11.76 | 11.76 | 1,353 | 1,904 | 24.1 | reported: difference with its range |

Known bias: the answer key was drafted by Gemini 3.1 Pro; a model that finds garments the key missed is counted wrong, so a newer model's gain is a lower bound. Latency: mean seconds per call with the run's own parallel workers (not comparable across runs made at different times of day).
