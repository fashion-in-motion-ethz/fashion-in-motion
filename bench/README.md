# Video API benchmark: video classification (+ garments)

Compares Google video APIs on the frozen v3 dev and test splits (`secrets/splits_v3_full.csv`: 100 dev / 300 test
clips, Inditex-reviewed labels in 6 categories, see `labelling/splits_v3.md`). Experiments dated before 2026-12-04
used the v2 split and the 5-category taxonomy: their numbers are not comparable with later ones.


| | Config | Task | File |
|---|---|---|---|
| A | Gemini 3.8 Flash, agentic processing (v1beta1) | video type | `configs/gemini_agentic.py` |
| AG | same as A | video type + garments | `configs/gemini_agentic_garments.py` |
| B | Gemini 3.8 Flash, static processing at 1 fps (same endpoint) | video type | `configs/gemini_static.py` |
| BG | same as B | video type + garments | `configs/gemini_static_garments.py` |
| D | Gemini Decision 1 (Decisions API, Developer API key), one choice question, calibrated probabilities | video type | `configs/gemini_decision.py` |
| DG | same as D + one yes/no question per garment family (worn if p >= 0.5) | video type + garments | `configs/gemini_decision_garments.py` |
| D2 | Decisions API, two choice questions in one call: about fashion? (FASHION / NOT_FASHION) + which of the 4 fashion types; NOT_FASHION if the first says so | video type | `configs/gemini_decision_two_questions.py` |
| D2-lean | same as D2, the FASHION option of the first question without the 4 type descriptions (fewer tokens) | video type | `configs/gemini_decision_two_questions_lean.py` |
| DE | Decisions API, 14 questions in one call (D's question, 4 rewordings, two-step, yes/no per class, OUTFIT vs RUNWAYS); `bench/ensemble.py` derives strategies E1-E13 offline | video type | `configs/gemini_decision_ensemble.py` |
| C | Video Intelligence, label detection, fixed rules | video type | `configs/video_intel.py` |
| CG | Video Intelligence, label + person detection, fixed rules + mapping table | video type + garments | `configs/video_intel_garments.py` |

All Gemini configs share the model, endpoint and classification text (`configs/_gemini_common.py`).
The `+ garments` versions only add the garment instruction and field, so A vs AG and B vs BG show
what the garment task costs in tokens, latency and classification quality.
The Decisions API (D, DG) runs on the Gemini Developer API with `GEMINI_API_KEY` in `secrets/.env`
(paid tier: free-tier data may be used by Google); without the key, D and DG are skipped.
Video Intelligence takes no prompt: C and CG share labels, mapping and rules (`configs/_video_intel_common.py`).
Both get the video type from labels only, so CG adds only person detection (garment attributes) and its cost.

Positive = HAUL, SHOPPING_DISCOVERY, OUTFIT_STYLING, RUNWAYS_EVENTS, FASHION_COMMENTARY. Negative = NOT_FASHION
(also bridalwear and costumes). Categories, definitions and rules are the official Inditex text, in `taxonomy.py`.
SHOPPING_DISCOVERY, FASHION_COMMENTARY and HAUL have too few clips for a reliable per-class score.
The APIs get the first 20 s of each video (what the labellers saw).
Garments (FAMILY level of the official taxonomy) are predicted by AG, BG and CG but not scored until
garment ground truth exists (`bench/garments_gt.csv`: `clip_id,garments`, e.g. `abc...,DRESSES|BAGS`).

## Setup (on the machine that runs it)

Inditex data and config live in the gitignored `secrets/` folder (see `secrets/README.md`):
copy `itx_instagram_videos.csv` and `itx_clothing_woman_taxonomy.csv` there and fill `secrets/.env`
(`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`, optional `BENCH_BUCKET` = bucket name without gs://).
Without `BENCH_BUCKET`, the clips stay in `secrets/clips/` and each request sends the video bytes inline
(latency and throughput then include the upload); every result row records `input` = `gcs` or `inline`.

```bash
conda env create -f bench/environment.yml  # python, ffmpeg, pandas, gcloud, Google SDKs
conda activate inditex               # (or: pip install -r bench/requirements.txt + ffmpeg)
gcloud auth application-default login
gcloud auth application-default set-quota-project $GOOGLE_CLOUD_PROJECT
gcloud services enable aiplatform.googleapis.com videointelligence.googleapis.com storage.googleapis.com
python labelling/make_split_v3.py          # rebuilds secrets/splits_v3_full.csv (needs secrets/video_labels_ground_truth.csv)
```

Google Cloud: a project with billing, optionally a bucket in that project (`BENCH_BUCKET`), and an account that can call
Vertex AI (role Vertex AI User), Video Intelligence and write to the bucket (Storage Object Admin on it).

## Experiments

Every run belongs to an experiment, in its own folder. Nothing is overwritten: a new prompt is a new experiment.
`bench/experiments/INDEX.md` lists them all (split, configs, best accuracy, spend, git, note, conclusion).

```
bench/experiments/<YYYY-MM-DD>_<split>_<name>/      e.g. 2026-11-23_dev_baseline
    experiment.json        id, split, note (what changed / tested), conclusion (write it by hand),
                           every command run in it (UTC, argv, git, configs, number + sha256 of the clips)
    <config>/              frozen.json, score.jsonl, throughput.jsonl, run.log, predictions.csv, confusion.csv
    summary.csv            full metrics table (with throughput)
    benchmark.csv          one row per configuration: quality, recall per class, cost, latency, git
    benchmark_per_clip.csv one row per clip: label and every configuration's answer
    benchmark.html / .pdf  the table on one page (PDF if Chrome/Chromium is installed)
```

Rules (enforced by `bench.run`):
- The prompt / schema / mapping of a configuration is frozen per experiment (`<config>/frozen.json`).
  To change it, start a new experiment.
- Tune on **dev** only. On **test**, a configuration runs only with a prompt / schema / mapping that was
  already run in a dev experiment.
- Commit the code before a paid run: every row stores the git state. `bench/experiments/` never makes the code dirty.
- Experiments are committed, except `2026-11-23_test_pilot10` (local only: raw logs too large for GitHub).

## Run (all commands from the repo root)

```bash
python -m bench.run prepare --split dev                  # trim (+ upload if BENCH_BUCKET) the split's clips once
python -m bench.run score --exp prompt-v2 --split dev --note "Sharper COMMENTARY vs OUTFIT" --config B,D --runs 1 --dry-run
python -m bench.run score --exp prompt-v2 --split dev --note "Sharper COMMENTARY vs OUTFIT" --config B,D --runs 1
python -m bench.run score --exp prompt-v2 --config A --runs 1      # add a config to (or resume) an experiment
python -m bench.run throughput --exp prompt-v2 --config B --max-concurrency 64 --dry-run
python -m bench.metrics --exp prompt-v2                  # summary, benchmark CSVs, PDF, INDEX.md
python -m bench.report --exp prompt-v2                   # only the benchmark CSVs, PDF, INDEX.md (no pandas)
python -m bench.usage --exp prompt-v2                    # tokens / minutes / cost per config
```

`--exp` takes the full id or the short name. A new name needs `--split` and `--note`.

- Every raw response goes to `<experiment>/<config>/{score,throughput}.jsonl`. `metrics` and `report` use only
  those files and the ground truth, so they can run again without calling the APIs.
- Nothing paid is ever sent twice: `score` resumes and skips every answered request (also unusable
  answers, which are kept and counted as wrong); only API errors are retried. `throughput` saves each
  row as it returns and refuses to measure a config again unless `--repeat`.
- Provenance: every row of `score.jsonl` / `throughput.jsonl` holds what was sent (`request`: model, endpoint,
  prompt, schema, processing mode; the video as size + sha256), what came back (`raw`), UTC times and the git
  state (`commit`, `dirty`, `diff_sha256` of uncommitted changes).
  `<config>/run.log` has a header per run (time, command, git, SDK versions) and one line per request.
  The tables state which commits produced the results and when they were generated.
- Change prices or metrics later and rerun `metrics`: no API call needed.
- Throughput: per group (positive, negative), all clips in parallel, then double the concurrency
  (reusing clips) until a 429, an error, < 5 % gain or `--max-concurrency`.
- Prices live in `prices.py` only, taken from `google_cloud_ai_pricing_2026-11-23.csv` (official pages).
  Gemini: by request date (introductory price until 2026-12-31, double from 2027-01-01) and endpoint
  (regional = +10 %); cached input tokens at the cache rate. Video Intelligence: $0.10/min per feature,
  partial minutes rounded up per video. Free tiers are ignored (production cost).

## Decisions API ensemble (config DE)

One request per clip asks 14 questions about the same video. The video (~2,000 tokens) is paid once and each
question adds only its text, so a 14-question call costs ~3x a D call, and every strategy below comes from
that one run, offline (`bench/ensemble.py`, fixed before the run):

| | Strategy | Questions it needs |
|---|---|---|
| DE | D's question inside the call (checks that the other questions do not change its answer) | 1 |
| E1 / E2 / E3 | 5 wordings (official, creator intent, retailer use, contrastive, examples only): mean / confidence-weighted mean / product | 5 |
| E4 | soft two-step: P(not fashion), P(fashion) x P(type) (jcm's D2-lean questions, combined softly) | 2 |
| E5 | 5 wordings + E4 | 7 |
| E6 / E7 | one yes/no question per class / + the 5 wordings | 5 / 10 |
| E8 | mean of all of the above | 12 |
| E9 | E8, OUTFIT vs RUNWAYS pair question breaks that tie | 14 |
| E10 / E11 | per-class bias on E8 / logistic regression on all answers, learned with 5-fold cross-validation | 12 / 13 |
| E12 / E13 | E8, clips below confidence 0.6 / 0.7 go to B / A (their answers from the `baseline` experiment) | 12 + Gemini |
| E14 | D's question, NOT_FASHION whenever P(NOT_FASHION) >= 0.3 (jcm's threshold) | 1 |
| E15 / E16 | D's question first; if its confidence < 0.7 / its top two are < 0.2 apart, a 2nd call with E8's questions | 1 (+12 when unsure) |

```bash
python -m bench.run score --exp prompt-ensemble --split dev --note "..." --config D,DE --runs 1
python -m bench.metrics --exp prompt-ensemble      # runs bench.ensemble, then tables + PDF (one column per strategy)
python -m bench.ensemble --exp prompt-ensemble     # only the strategies: ensemble_summary.csv
```

`ensemble_summary.csv` adds, per strategy: clips fixed / broken against D, a sign test p-value (p < 0.05 means
the difference is unlikely to be chance), accuracy on the 80 % / 50 % most confident clips (the rest would go to
a person), and the cost per 1,000 videos with only the questions that strategy needs.
`ensemble_calibration.csv`: accuracy per confidence band, to check that the thresholds can be trusted.

## Decisions API cost cutting (configs L1-L12)

Same model and question as D, fewer input tokens. Each L config cuts frames (first N s, or the clip sped up so
fewer frames cover the same 20 s: the API reads ~1 frame per second of video), audio, and/or the question text
(short = only the official one-line question per class). Variants are in `configs/gemini_decision_lean.py`;
the cut / sped-up / silent copies are made with ffmpeg on first use and cached in `secrets/clips_media/`.

| | Frames | Audio | Question | est. $ / 1,000 |
|---|---|---|---|---|
| D | 20 s at 1/s | yes | full | 0.20 |
| L1 / L2 / L3 | 20 s at 1/s | no / yes / no | full / short / short | 0.16 / 0.15 / 0.11 |
| L4 / L5 | first 10 s / 5 s at 1/s | yes | full | 0.15 / 0.11 |
| L6 / L7 / L8 | 20 s at 0.5 / 0.25 / 0.1 per s | no | full | 0.11 / 0.09 / 0.08 |
| L9 | 20 s at 0.5/s | yes (sped up 2x) | full | 0.14 |
| L10 / L11 / L12 | first 10 s at 1/s / 20 s at 0.25/s / 20 s at 0.1/s | no | short | 0.07 / 0.04 / 0.03 |

Not tested, on purpose: images instead of video (an image is >= 280 tokens, a video frame ~70), higher
resolution (more tokens), batch / flex / caching (not available for gemini-decision-1).

```bash
python -m bench.run score --exp lean --split dev --note "..." --config D,L1,L2,L3,L4,L5,L6,L7,L8,L9,L10,L11,L12 --runs 1
python -m bench.metrics --exp lean   # table + page 2 of benchmark.pdf: cost vs accuracy, Pareto front (pareto.csv)
```

Every report now has a second page: cost per 1,000 videos (log) against accuracy, the Pareto front as a line,
and the baseline's Gemini configurations in grey for reference.

## MLflow viewer (optional)

```bash
python -m bench.mlflow_export                      # all experiments -> mlflow.db (local, gitignored)
mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://127.0.0.1:5000
```

One MLflow experiment per benchmark experiment, one run per configuration or strategy (params, metrics,
frozen.json / derived.json, PDF). Same store as jcm's `mlflow_view.py`. The experiment folders stay the source.

**Pareto fronts and side experiments** (`bench/mlflow_view.py`, needs `pip install plotly`): after
`mlflow_export`, `python -m bench.mlflow_view --experiments ../garment_pipeline/pool_mining/experiments` adds the
side experiments (folders `<name>/frozen.json` + `summary.json`) and, for every MLflow experiment, a `pareto` run
with `pareto.html` (interactive charts of cost / latency vs accuracy / macro-F1, readable names, hover for details,
a table of all configurations) plus `pareto_*` flags (1 = on the front) on every run. New configurations get a
readable name in `NAMES` in `bench/pareto.py`.

## Add a configuration

Add one file in `configs/` with `ALIAS`, `RUNS`, `APPROACH`, `FROZEN`, `predict(clip) -> Result` and
`estimate_usage(clip)`. Nothing else changes.
