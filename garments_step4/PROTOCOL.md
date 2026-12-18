# Garment extraction: protocol

The rules below were fixed before each round of runs. This file states them in their final form; Sections 4.2 and 7.1 of the report say which runs fell outside them.

## Fixed for every method
- Clips: the frozen dev/test split in `eval_data/`, clips with garment labels, scored on the fashion clips (45 dev, 136 test: those where every method has an answer).
- Answer key: the garment ground truth in `eval_data/garments/`, family level (36 worn families).
- Tagger: Gemini 3.8 Flash, temperature 0, one call per video, first 20 s of the video, Inditex's tagging prompt with the video note. Only the input, the prompt note, the thinking level or the model changes, one at a time.

## Methods
| Code | What changes |
|---|---|
| V | whole clip (1 frame/s, with audio) |
| U4, U8 | 4 or 8 evenly spaced frames |
| P4 | up to 4 YOLO keyframes |
| VP4 | whole clip and the P4 keyframes |
| H | keyframes chosen by the labellers (reference only, not usable in practice) |
| N1 | V plus `prompts/note_v3_completeness.txt` |
| N2 | N1 plus `prompts/note_v3b_looks.txt` |
| BG | short one-call prompt (video type and garment families) |
| N1-low, N1-high | N1 with low or high thinking |
| N1-lite, N1-G4 | N1 on Gemini 3.5 Flash-Lite, or on Gemini 4 Hydrogen with low thinking |
| X+Y | union of the answers of X and Y (two calls); [fa]: only footwear and accessories from Y |

## Metrics
- F1 per clip between predicted and reference family sets, averaged over clips; precision and recall pooled over clips; F1 with look-alike families grouped; recall for clothing, footwear and accessories.
- 95% ranges: bootstrap over clips, 2,000 resamples. Comparisons between two methods: paired bootstrap of the per-clip F1 difference.
- Cost: USD from the tokens of each call at introductory prices, without the cache discount (the billed cost is reported too).

## Selection rule
1. Dev decides what goes to test: every method on the dev Pareto front (cost against F1; the rerun V2 and H are left out).
2. Test decides the recommendation: the cheapest method from step 1 with no loss against N1, meaning the paired 95% range of the F1 difference lies above -0.03. It must pass again in an identical rerun, and it is shown with its lower run.
3. A method improves on another only if the paired 95% range lies entirely above 0. A two-call method replaces the recommended one-call method only under this rule.
4. All other test rows are descriptive. Every run is reported whatever it shows, including failed or blocked calls.

## Known limits
- The answer key was drafted by Gemini 3.1 Pro with the same prompt and corrected by hand, so it probably favours answers in that style; gains of newer or more eager models are lower bounds.
- Garment families only: no colours, materials or other attributes.
- Several comparisons reuse the same test clips.
