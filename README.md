# Fashion in Motion: cost-aware video classification and garment extraction

Code and results of the ETH Zurich Data Science Lab project (Fall 2026) with Inditex. For a list of 86,036
Instagram videos we (1) classify each video into one of six video types and (2) list the garment families worn by
the women in fashion videos, and compare every configuration on cost and accuracy.

Recommended pipeline: **R7** (Decisions API, two-step prompt, one frame every 4 s, no audio: 0.90 accuracy,
$0.16 per 1,000 videos) followed by **N1-low** (Gemini 3.8 Flash, Inditex's prompt with a completeness note, low
thinking: family-level F1 0.81, $15.18 per 1,000 videos). End to end: F1 0.78, about $680 for the whole list.

## Where things are

| Folder | What | Report section | Main author |
|---|---|---|---|
| [`eval_data/`](eval_data/) | Shared evaluation sets: frozen 100 dev / 300 test split, Inditex-reviewed video type labels, garment ground truth. **Start here.** | 3 | Juan Carlos Meyer |
| [`labelling/`](labelling/) | Labelling notebooks, guides, splits v2 and v3, hand labels of the 400 clips | 3.1 | Juan Carlos Meyer, Vassili De Palma (split v3), all (labels) |
| [`labelling_checker/`](labelling_checker/) | Second-pass check of the 400 labels (original and checked labels per labeller) | 3.1 | Juan Carlos Meyer |
| [`pool_mining/`](pool_mining/) | Pool set: Decisions API run on 5,000 videos, selection and hand labels of 125 clips, two-stage and cascade tests | 3.2 | Juan Carlos Meyer |
| [`garment_gt/`](garment_gt/) | Garment ground truth: draft with Gemini 3.1 Pro, correction notebook, blind check, labelling rules | 3.3 | Juan Carlos Meyer |
| [`bench/`](bench/) | Benchmark: one config per method, frozen runs, scoring, MLflow store, Pareto fronts. Video type: all 66 configurations, prompt fixes, confidence thresholds | 4.1, 5, 6.1, 6.4 | Vassili De Palma (video type), Christophe Hatoum (shared benchmark, full-length runs) |
| [`garments_step4/`](garments_step4/) | Garment extraction: inputs, prompts, scoring, paired tests, plots and tables | 4.2, 6.2, 6.3 | Hugo Posada Saiz |
| [`audio_routing/`](audio_routing/) | Transcripts of the audio and a test of routing by speech | 7 | Juan Carlos Meyer |
| [`docs/`](docs/) | The poster's QR pages, served by GitHub Pages: what every method name in the two plots means, with all results (video type: 66 configurations; garments: 17 methods) | 6 | Hugo Posada Saiz |
| [`pipeline/`](pipeline/), `run.py`, [`simple/`](simple/), [`results/`](results/), [`eval/`](eval/), [`demo/`](demo/), [`tests/`](tests/) | First prototype: YOLO keyframe pipeline (detection, tracking, visibility, frame selection, tagging) and its evaluation. Used for the keyframe inputs (P4, VP4) | 2, 4.2 | Juan Carlos Meyer, Christophe Hatoum |

Each folder has its own README or notebook with the commands that produced its numbers. Every final number in the
report is computed on the clips listed in `eval_data/`.

## Setup

```bash
pip install -r requirements.txt            # Python 3.10+; bench/environment.yml for the conda environment
python eval_data/eval_data.py verify       # checks the shared sets against MANIFEST.json
```

The Gemini models run on Vertex AI (`gcloud auth application-default login`) and the Decisions API with a Gemini
API key; both go in `secrets/.env` (see [`secrets/README.md`](secrets/README.md)).

## Not in this repository

Inditex's data stays private: the video list and URLs, the videos and clips, Instagram usernames, Inditex's
garment tagging prompt and garment taxonomy, and raw model answers on the videos. Code that needs them reads them
from `secrets/` and says so. Frames of the videos are not published; notebook outputs are cleared for that reason.

## Licence

MIT, see [LICENSE](LICENSE). Authors: Juan Carlos Meyer, Hugo Posada Saiz, Vassili De Palma, Christophe Hatoum.
