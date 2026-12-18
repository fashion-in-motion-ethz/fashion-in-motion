# secrets/

Everything in this folder is gitignored except this file. Put here, never in git:

| File | What | From |
|---|---|---|
| `.env` | project, location, bucket, keys (`KEY=value` lines) | template below; `bench/` loads it, real env vars win |
| `itx_instagram_videos.csv` | Inditex video list (URLs) | Inditex / team drive |
| `itx_clothing_woman_taxonomy.csv` | official Inditex woman garment taxonomy | Inditex / team drive |
| `splits_v2_full.csv` | eval split + URLs + gold labels | `python labelling/make_split_v2.py` |
| `video_labels_ground_truth.csv` | Inditex-reviewed labels of the 400 clips, 6 categories (has usernames) | Inditex |
| `splits_v3_full.csv` | eval split v3 (300 test / 100 dev) + URLs + gold labels | `python labelling/make_split_v3.py` |
| `clips/`, `clips.json` | trimmed benchmark clips and the frozen sample (ids, URLs) | `python -m bench.run prepare` |
| `*.json` key files | service-account keys, if any | GCP console |

`.env` template:

```
GOOGLE_CLOUD_PROJECT=
GOOGLE_CLOUD_LOCATION=global
GEMINI_API_KEY=        # Gemini Developer API key (Decisions API, configs D/DG); PAID tier only for Inditex data
BENCH_BUCKET=          # optional: empty = send clips inline (no Cloud Storage needed)
# GOOGLE_APPLICATION_CREDENTIALS=/abs/path/to/secrets/service-account.json   # only without gcloud ADC
```
