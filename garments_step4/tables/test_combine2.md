# Round 2: can the prompt fix go higher? test (rules: PROTOCOL.md, written before any N2 call)

136 of 139 test fashion clips have every answer used here (missing per tagger: {'V': 0, 'VP4': 3, 'N1': 0, 'N2': 73}). Baseline N1; paired range = bootstrap of the per-clip difference to N1. + = union of the two answers (two calls).

| candidate | F1 [95%] | vs N1 [95%] | precision | recall | clothing / shoes / accessories found | grouped F1 | listed per video (GT) | USD/h no cache (billed) |
|---|---|---|---|---|---|---|---|---|
| V | 0.741 [0.698-0.786] | -0.057 [-0.090, -0.024] | 0.92 | 0.63 | 0.68 / 0.42 / 0.63 | 0.779 | 3.22 (4.71) | 6.49 (5.03) |
| VP4 | 0.767 [0.726-0.808] | -0.031 [-0.064, +0.001] | 0.90 | 0.65 | 0.67 / 0.53 / 0.64 | 0.798 | 3.38 (4.71) | 7.35 (5.92) |
| N1 | 0.798 [0.759-0.836] |  | 0.87 | 0.75 | 0.77 / 0.56 / 0.78 | 0.832 | 4.02 (4.71) | 7.09 (5.12) |
| N1+VP4 | 0.823 [0.789-0.857] | +0.025 [+0.009, +0.042] | 0.84 | 0.81 | 0.83 / 0.66 / 0.83 | 0.858 | 4.5 (4.71) | 14.44 (11.04) |

Decision rule (PROTOCOL.md): the dev pick (N1+VP4) against N1.

- **N1+VP4 (dev pick): improves on N1 (paired range above 0)**, +0.025 [+0.009, +0.042].
- Other rows: description only.

Known bias: the answer key was drafted with the old prompt, so added items count as wrong wherever the key missed them; the 25-video check of disputed items is the test of that.
