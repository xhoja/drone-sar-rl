# Drone SAR Mission Control (web app)

FastAPI backend + static pages (Tailwind, vanilla JS, Three.js). The backend runs the project's own search
environment and agents (`src/sar`), so every route in the browser is a route the notebooks evaluated.

| Page | What it does |
|---|---|
| `/` | Landing: the question, headline numbers, a 3D search playing in the background |
| `/app#mission` | **Test missions**: pick one of the 101 locked test photos, a world (static / people move / altitude) and a battery; lawnmower, the best rule and the final agent of notebook 07 fly it side by side in 3D (belief = column height, finds = green beacons, false alarms = red) |
| `/app#analyze` | **Your photo**: upload an aerial photo; the overview model and the cell detector run live (same pipeline as `scripts/score_test.py`), then the agents plan a flight. Shows detections, not "people found" (no labels on a new photo) |
| `/app#play` | **Play**: you pick the cells; people stay hidden until found; at the end you are compared with the rule and the agent on the same photo |
| `/about` | Method, every metric (CV vs. test: ROC-AUC, AP, balanced accuracy, why plain accuracy misleads), search results, limitations |

## Run locally

```bash
pip install -r webapp/requirements.txt      # or the repo's requirements.txt + fastapi uvicorn python-multipart
uvicorn webapp.main:app --port 8001         # from the repository root, then open http://localhost:8001
```

## Upload mode: model weights (not in git)

Copy the checkpoints from Google Drive (`MyDrive/drone-sar-rl/checkpoints/`):

```
webapp/models/overview/ov25_cnx/fold0.pt ... fold4.pt      # ConvNeXt-T overview, seed 0
webapp/models/overview/ov25_cnx_s1/fold0.pt, fold1.pt     # seed 1 (the 7 models of the test prior)
webapp/models/detector/fold0.pt ... fold4.pt               # from checkpoints/detector/r18_centre/
```

Without them the app runs everything except upload mode (`/api/meta` reports `"upload": false`).

Two upload modes. **Quick** (default): the 5 seed-0 overview models and the 5 detector folds without flip
averaging, about 5 s on a laptop CPU; on 40 test photos its prior correlates 0.98 with the full one (within-image
AUC 0.975 vs. 0.980). **Full ensemble** (checkbox): exactly the test pipeline of notebook 07 (7 + 5 models, 4-flip
TTA), about 22 s. Check: the full overview on the 101 test overviews reproduces the committed test prior to 1e-5.

Sharp 3D ground: `webapp/thumbs/<photo>.jpg` (1024x768 thumbnails of the test photos, made on Colab from the full
photos; gitignored). Without them the 128x96 overview is used.

## Numbers and deployment

- `python scripts/webapp_metrics.py` recomputes `webapp/metrics.json` from committed results.
### Online version (static Space, free): https://huggingface.co/spaces/xhoja/drone-sar-mission-control

```bash
hf auth login                                                    # write token, once
python scripts/build_static.py --out /tmp/sar_static --repo xhoja/drone-sar-mission-control
```

`build_static.py` (about 16 s, 89 MB) turns the app into plain files that the free static Space can host:

| Mode | Online | How |
|---|---|---|
| Test missions | yes | all 1,515 searches the page can ask for (101 photos × static / moving-people / altitude with 3 scan costs × batteries 16/24/32), recorded through the same `webapp.main.search` route, as `data/search/*.json` |
| Play, static world | yes | `js/static-play.js`, a JavaScript port of `SearchEnv` (battery rule, detector outcomes, `BeliefModel.update`); `tests/test_static_play.py` checks it against the server's `/api/play` routes step by step |
| Play, moving people | local only | people's walks come from numpy's random generator |
| Your photo | local only | needs the 12 model weights (about 1 GB) |

`js/static-api.js` (added to the pages only by the build) answers the pages' `/api/*` calls from these files, so
the pages are the same as the local app's. The Space is a copy of the build, not of the repo: rerun the command
above after changing the app.

### Docker Space (all modes; needs Hugging Face PRO on CPU hardware)

`python scripts/build_space.py --out /tmp/sar_space [--repo USER/SPACE]` bundles only what the app reads
(about 8 MB plus weights) with the `Dockerfile`, and uploads it to a Hugging Face Space (Docker SDK, port 7860).
