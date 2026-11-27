# Drone SAR Mission Control (web app)

FastAPI backend + static pages (Tailwind, vanilla JS canvas/SVG, optional Three.js view). The backend runs the project's own search
environment and agents (`src/sar`), so every route in the browser is a route the notebooks evaluated.

| Page | What it does |
|---|---|
| `/` | Landing: the question, headline numbers, a 3D search playing in the background |
| `/app#mission` | **Test missions**: pick one of the 101 locked test photos, a world (static / people move / altitude) and a battery; lawnmower, the best rule and the final agent of notebook 06 fly it on three side-by-side 2D maps (belief heat, numbered route, green = found, red ✕ = false alarm; 3D view behind a toggle). Below: drone-camera crop of each look, people found vs. battery against the test-set mean curves, scoreboard, how typical the photo is, and how the overview model and detector did on it. Charts are interactive (crosshair tooltip, click to seek, legend toggles, hover links to the maps) |
| `/app#analyze` | **Analyse a photo**: one click on a sample (8 locked-test photos) or upload your own; the overview model and the cell detector run live (same pipeline as `scripts/score_test.py`), then the agents plan a flight. Shows detections and a gallery of the cells where the detector fires, not "people found" (no labels on a new photo) |
| `/app#play` | **You fly**: you pick the cells; people stay hidden until found; at the end you are compared with the rule and the agent on the same photo |
| `/about` | Method, every metric (CV vs. test: ROC-AUC, AP, balanced accuracy, why plain accuracy misleads), search results, limitations |

## Run locally

```bash
pip install -r webapp/requirements.txt      # or the repo's requirements.txt + fastapi uvicorn python-multipart
uvicorn webapp.main:app --port 8001         # from the repository root, then open http://localhost:8001
```

## Live demo (offline)

```bash
bash scripts/demo.sh        # checks weights / photos / samples, starts the server, opens the home page http://localhost:8001
```

No internet needed: Tailwind (3.4.5 Play CDN build), Three.js r128 + OrbitControls and the Inter / JetBrains Mono
fonts (latin subsets, SIL OFL) are vendored in `webapp/static/vendor/`. The local app is the complete version
(own-photo upload, moving-people play); the static Space is a subset and needs to be public to load its files.

## Upload mode: model weights (not in git)

Download them with `python scripts/reproduce.py weights` (Hugging Face), or copy the checkpoints from Google Drive (`MyDrive/drone-sar-rl/checkpoints/`):

```
webapp/models/overview/ov25_cnx/fold0.pt ... fold4.pt      # ConvNeXt-T overview, seed 0
webapp/models/overview/ov25_cnx_s1/fold0.pt ... fold4.pt  # seed 1 (folds 2 to 4 retrained in notebook 02c)
webapp/models/overview/ov25_cnx_s2/fold0.pt ... fold4.pt  # seed 2 (retrained in notebook 02c)
webapp/models/detector/fold0.pt ... fold4.pt               # from checkpoints/detector/r18_centre/
webapp/models/detector_sard/fold0.pt ... fold4.pt          # optional, from MyDrive/drone-sar-rl/sard_finetune/ (notebook 08b)
```

Without them the app runs everything except upload mode (`/api/meta` reports `"upload": false`).

Two upload modes. **Quick**: the 5 seed-0 overview models and the 5 detector folds without flip averaging; on 40
test photos its prior correlates 0.98 with the full one (within-image AUC 0.975 vs. 0.980). **Full ensemble**:
all 15 overview models and the 5 detector folds with 4-flip TTA, the planned test pipeline. The locked test of notebook 06
used the 7 overview models that survived; with those 7 the app reproduces the committed test prior to 1e-5, and the 8
retrained ones (notebook 02c) give the 15-model robustness check in `results/test/full_prior/`.

**Speed.** Inference runs on the Apple-silicon GPU (MPS) when there is one, else CPU (`SAR_DEVICE=cpu|mps|cuda`
overrides). Per photo: quick 0.5 s, full 1.7 s with 15 overview models on an M-series Mac (CPU with 7 models: 5.4 s / 22.9 s); MPS logits equal the CPU
ones to 1e-5. On a GPU the page ticks "Full ensemble" by default.

**Detector switch** (shown when `webapp/models/detector_sard/` holds all 5 folds): *HERIDAL* is the frozen detector
of the locked test; *SARD-adapted* is the same 5 folds fine-tuned on 31 SARD video blocks (notebook 08b), with the
threshold (5 % false alarms) and Platt scaling fitted on the 11 SARD calibration blocks
(`results/sard/adapt/summary.json`). Use it for photos from other cameras and altitudes. The overview prior stays the
HERIDAL ensemble (it transferred to SARD unchanged). Check: on 6 SARD frames the app's logits match notebook 08b's
to 0.005 (Colab used fp16 autocast) and the fire/no-fire decision agrees on every cell. Example: `gss1955.jpg` from
a held-out SARD block, 5 cells with people: HERIDAL detector 0 hits, SARD-adapted 5 hits + 1 false alarm.

Photos (gitignored, made on Colab by `ProjectNotebookRuns/webapp_photos.ipynb` from the HERIDAL zip on Drive, copy in
Drive `results_sync/webapp_photos.zip`):

- `webapp/thumbs/<photo>.jpg`: the 101 test photos at 1600x1200 (maps and drone-camera crops). Without them the
  128x96 overview is used.
- `webapp/samples/<photo>.jpg`: 8 test photos at 2000x1500 for the analyse demo (`/api/samples`). Locked-test photos
  only: the models never saw them. At this size a cell is about 250 px, close to the detector's 256 px input.

## Numbers and deployment

- `python scripts/webapp_metrics.py` recomputes `webapp/metrics.json` from committed results.
- `python scripts/webapp_curves.py` (about 20 s) flies every strategy on all test photos through `/api/search` and
  writes `webapp/curves.json` (mean share found vs. battery used, per world and battery); its final values reproduce
  the notebook 06 table (checked in `tests/test_webapp.py`).
- Strategy colours are checked with a colour-vision validator against the dark panel (lawnmower amber, greedy green,
  scan-greedy blue, agent pink); names always sit next to the colour.
### Online version (static Space, free): https://huggingface.co/spaces/xhoja/drone-sar-mission-control

```bash
hf auth login                                                    # write token, once
python scripts/build_static.py --out /tmp/sar_static --repo xhoja/drone-sar-mission-control
```

`build_static.py` (about 20 s, 138 MB; the first run also analyses the samples, about 10 min, cached in `webapp/samples/cache/`) turns the app into plain files that the free static Space can host:

| Mode | Online | How |
|---|---|---|
| Test missions | yes | all 1,515 searches the page can ask for (101 photos × static / moving-people / altitude with 3 scan costs × batteries 16/24/32), recorded through the same `webapp.main.search` route, as `data/search/*.json` |
| Play, static world | yes | `js/static-play.js`, a JavaScript port of `SearchEnv` (battery rule, detector outcomes, `BeliefModel.update`); `tests/test_static_play.py` checks it against the server's `/api/play` routes step by step |
| Play, moving people | local only | people's walks come from numpy's random generator |
| Analyse: sample photos | yes | analysed at build time with the full ensemble at every battery (`data/samples/*.json`) |
| Analyse: your own photo | local only | needs the 20 model weights (about 2 GB) |

`js/static-api.js` (added to the pages only by the build) answers the pages' `/api/*` calls from these files, so
the pages are the same as the local app's. The Space is a copy of the build, not of the repo: rerun the command
above after changing the app.

### Docker Space (all modes; needs Hugging Face PRO on CPU hardware)

`python scripts/build_space.py --out /tmp/sar_space [--repo USER/SPACE]` bundles only what the app reads
(about 8 MB plus weights) with the `Dockerfile`, and uploads it to a Hugging Face Space (Docker SDK, port 7860).
