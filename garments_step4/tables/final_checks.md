# Two final checks on test (rules: PROTOCOL.md, written before running)

v3 test split: 300 clips, 152 fashion (Henrique's labels), 139 of them with garment GT. Garment score = Taxonomy F1 (mean per-clip set F1, family level), 95% bootstrap range; paired range = bootstrap of the per-clip difference (4_score.py functions).

## Check A: the real pipeline (stage 1 = Vassili's R1, its video type given to the tagger)

- Same prompt and settings as the test run: yes (results/test_pipeline/frozen.json = results/test/frozen.json).
- New calls: 40 answers for 40 planned clips; cost $0.77.
- **Real pipeline, garment score on 139 fashion clips: 0.735 [0.688-0.784]** (offline estimate on the same clips 0.730; paired difference +0.005 [-0.001, +0.013]).
- Verdict (rule): no measurable effect of the video type given to the tagger (paired range includes 0).
- 28 clips got a different video type than in the test run: the garment list changed on 8; the score went up on 6, down on 2.
- Not-fashion videos R1 lets through: 15 of 148. Tagged: 15; **with at least one garment: 11**, 1.5 garments per video on average (junk rows in the inventory). Most frequent: JEWELRY 6, DRESSES 3, PANTS 3, SHIRTS 2, JACKETS 2, JEANS 1.

## Check B: the 23 Nov one-call method (BG) vs the whole video (V)

- 150 clips called, 150 usable answers.
- Same 139 fashion clips for both:

| method | garment score [95%] | precision | recall | USD per hour of video (billed / no cache) |
|---|---|---|---|---|
| V: whole video, Inditex's prompt (test run) | 0.744 [0.700-0.789] | 0.92 | 0.63 | 5.07 / 6.55 |
| BG: 23 Nov one call, type + families | 0.702 [0.650-0.751] | 0.68 | 0.83 | 1.14 / 1.14 |

- **Paired difference BG - V: -0.042 [-0.101, +0.014]. Verdict (rule): BG cannot be told apart from V on garment families (paired range includes 0): cheaper option, but families only, no attributes.**
- BG called 9 of these fashion videos NOT_FASHION (its prompt then empties the list); 10 got an empty list.

### How the two differ (description, not part of the rule)

| | V: whole video, Inditex's prompt | BG: 23 Nov one call |
|---|---|---|
| garments listed per video (answer key: 4.66) | 3.20 | 5.70 |
| listed but not in the answer key (total) | 36 | 254 |
| in the answer key but missed (total) | 239 | 110 |
| recall clothing / footwear / accessories | 0.68 / 0.43 / 0.63 | 0.86 / 0.74 / 0.80 |
| grouped F1 (look-alike families merged) | 0.780 | 0.738 |
| most often listed wrongly | SWEATERS 4, SANDALS 4, TOPS 4, SHORTS & BERMUDAS 3 | JEWELRY 26, HEELS 24, PANTS 18, SHOES 15 |
| most often missed | TOPS 20, JEWELRY 20, HEELS 20, SKIRTS 13 | BAGS 17, DRESSES 10, JACKETS 8, SKIRTS 8 |
| whole pipeline after R1, garment score | see check A | 0.690 [0.637-0.743] (BG gets no type from R1) |
| USD per 1,000 videos, R1 + tagger (intro, billed) | 10.28 | 2.49 |
| Inditex's 87,198 videos (intro, billed) | ~$897 | ~$217 |

Reading: V lists fewer garments and is rarely wrong, but misses more; BG lists more, misses less, and about a third of what it lists is not in the answer key. The answer key was drafted by Gemini Pro with the same Inditex prompt as V and then corrected by hand, so it shares V's conventions: this comparison leans towards V. Labels made without any model (blind check) are the fair tie-breaker.

