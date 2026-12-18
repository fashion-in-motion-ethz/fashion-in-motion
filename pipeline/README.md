# Video garment tagging

Run the commands below from the repository root.
Video in, a small set of keyframe crops of the protagonist(s) out, and garment tags for each crop (Gemini by default).
It's a working baseline: each stage is deliberately simple and can be swapped on its own.

```
video ──► 1 sample ──► 3 quality ──► 4 detect ──► 5 track ──► 6 protagonist ──► 7 visibility ──► 8 select ──► 9 export ──► 11 tag
     └──► 2 scenes ─────────────────────────────┘                                                                    └─► 10 report
```

| # | Stage | What it does (baseline) | Output | Obvious upgrade |
|---|---|---|---|---|
| 1 | `sample` | decode, keep N fps, downscale | `frames.json`, `frames/` | decode only I-frames / seek |
| 2 | `scenes` | shot cuts with PySceneDetect | `scenes.json` | TransNetV2 |
| 3 | `quality` | drop blurry / dark / flat frames | `quality.json` | learned IQA |
| 4 | `detect` | YOLO11-pose: boxes + 17 keypoints | `detections.json` | bigger model, person segmentation |
| 5 | `track` | greedy IoU tracker, per scene | `tracks.json` | ByteTrack / BoT-SORT + re-ID |
| 6 | `protagonist` | most prominent (size × centrality × presence) track | `protagonists.json` | learned / rules from Inditex |
| 7 | `visibility` | per frame: visible body regions, front/back view, size, cut-off, occlusion, crop sharpness | `visibility.json` | face/orientation model, garment segmentation |
| 8 | `select` | keyframes per scene and protagonist (4 strategies) | `keyframes.json` | see below |
| 9 | `export` | full-res frame, person crop, top and bottom crops | `manifest.json`, `crops/` | — |
| 11 | `tag` | Gemini tags each crop (person / top / bottom): garment type, colour, pattern, ... with confidence | `tags.json` | the Inditex tagger (same interface) |
| 10 | `report` | HTML to inspect and demo a run (shows the tags; runs after `tag`) | `report.html` | — |

**Independence rule:** stages never import each other. They talk only through JSON files in the run folder
(`runs/<video>/`). Each declares what it needs and produces (`python run.py --list`). To improve a stage, change
its file (or write a new one with the same output format) and rerun from that stage.

## Install and run

The `tag` stage calls Gemini on Vertex AI (project and model in `config.yaml`, block `tag`). Sign in once with
`gcloud auth application-default login`, or set `tag.backend=null` to run without tags and without network.

```bash
pip install -r requirements.txt          # Python 3.10+
python run.py my_video.mp4               # -> runs/my_video/report.html
```

The pose model (`models/yolo11n-pose.pt`) is included; other YOLO weights download automatically.

To remove a stage, delete it from `steps:` in `config.yaml`. `runs/<video>/run_log.json` records which stages ran,
were removed or stopped, and how long each took.

```bash
python run.py v.mp4 --from select                            # rerun selection onwards, reuse the rest
python run.py v.mp4 --only visibility select report          # just these stages
python run.py v.mp4 --from select --set select.strategy=gate --out runs/v_gate --reuse-from runs/v
python run.py v.mp4 --set sample.fps=1 --set detect.imgsz=960 # any config value from the CLI
python -m pytest tests -q                                     # selection logic on toy cases
```

## Frame selection (`pipeline/selection.py`)

Pure functions, no I/O, so they're easy to test and swap:

- `uniform`: evenly spaced (baseline)
- `sharpness`: sharpest whole frames (the original Laplacian approach)
- `gate`: best full-body views of the protagonist
- `coverage` (default): greedy set cover over *units* = body region × view (`upper_front`, `upper_back`, `arms`,
  `lower_front`, `lower_back`, `legs`, `feet`). It keeps adding the frame that shows the most not-yet-seen evidence,
  and stops when nothing new is added. This handles people who are never fully visible (it combines a torso frame
  and a legs frame) and drops redundant frames.

The report compares all strategies at the same budget using a **coverage** score. Caution: that score comes from
the same pose signals `coverage` optimises, so it favours that strategy. Use it to debug, not as proof. Real
evaluation needs human labels or tagger output.

## Known limitations of this baseline

- **Small people** (wide shots) are missed at `detect.imgsz=640`. `960` finds about 5× more people on the sample
  video at about 2× the detection time.
- **Front/back view** comes from shoulder order + face confidence. It's unreliable for small or side-on people.
- **Tracking** at 2 fps with a greedy IoU tracker fragments when people cross. Tracks never cross scene cuts.
- **No cross-scene identity yet**: coverage is per scene. Merging the same person and garment across scenes belongs
  after the tagger (or in a re-ID stage between 6 and 7).
- `pipeline/tagger.py` defines the tagger interface. `GeminiTagger` is the default; another tagger (e.g. Inditex's)
  only needs a `tag(image_path, region)` method. Model access differs per project: here only `global` + recent
  Gemini models work, so keep `tag.model` / `tag.location` in the config.
