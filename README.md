# Can a Drone Learn Where to Look? Deep RL for Drone Search-and-Rescue

Master's project for the Deep Learning & Reinforcement Learning course.

A search drone first sees a wilderness photo from altitude (a blurry overview), then chooses which grid cells to inspect up close under a battery budget that charges for every visit and every metre flown. CNNs trained on real aerial search-and-rescue photos (HERIDAL) estimate where people are; a reinforcement-learning agent (MaskablePPO, compared with REINFORCE) learns the search route. It is compared with the lawnmower sweep used in practice and with centre-first, greedy and oracle strategies.

> **Status (week 1 of 6):** data pipeline, cleaning and leakage-free cross-validation done; overview model next. Research questions, protocol and schedule: [`PLAN.md`](PLAN.md).

## Notebooks

All notebooks run on Google Colab (T4) and are committed **with their outputs**, so results can be read without rerunning.

| Notebook | Content | Status |
|---|---|---|
| [`00_colab_setup`](notebooks/00_colab_setup.ipynb) | Reproducible environment, dataset download and integrity check | executed |
| [`01_data_cleaning_preprocessing`](notebooks/01_data_cleaning_preprocessing.ipynb) | Audit, cleaning, EDA, cell-label rules, near-duplicates, site-grouped folds, overviews, patches, augmentation | running |
| `02_overview_model` | 5-fold overview model, size choice, calibration, Grad-CAM | planned |
| `03_cell_detector` | ResNet-18 vs. scratch CNN, thresholds, out-of-fold scores | planned |
| `04_yolo_detector` | Tiled YOLO person detector (extension) | planned |
| `05_environment_baselines` | Search environment with battery budget, six baselines | planned |
| `06_rl_training` | MaskablePPO and REINFORCE | planned |
| `07_final_test` | One-time evaluation on the locked test set | planned |
| `08_explain_findability` | Grad-CAM, SAM masks, what makes a person findable | planned |
| `09_demo` | Interactive Gradio demo and search animations | planned |

## Evaluation protocol in one paragraph

The 101 HERIDAL test photos are a lockbox, opened once by `07_final_test`. All model selection uses **site-grouped 5-fold cross-validation** (`data/processed/folds.json`): whole survey sites go to one fold, because neighbouring frames of a flight are near-duplicates and would otherwise leak between training and validation. Every training run is logged to `results/runs.csv`. Numbers are reported as mean ± std over folds and seeds, with cluster-bootstrap confidence intervals over photos.

## Reproduce

**Colab:** open a notebook from the GitHub tab (*File → Open notebook → GitHub*) and *Run all*. One-time prerequisites (read-only GitHub token as the Colab secret `GH_TOKEN`) are described at the top of `00_colab_setup`. The HERIDAL zip is cached on Google Drive.

**Local (CPU):**
```bash
pip install -r requirements.txt
python scripts/download_data.py                 # 8.3 GB, resumable, md5-checked
python scripts/make_folds.py                    # rebuilds data/processed/folds.json
python scripts/eda.py
python scripts/build_overviews.py --size 128 96
python scripts/build_patches.py
pytest
```

## Repository layout

```
src/sar/        data.py (parsing, labels, folds, overviews, patches) · metrics.py · registry.py
scripts/        download_data · make_folds · make_splits · eda · build_overviews · build_patches
notebooks/      executed notebooks, one per stage
data/processed/ folds.json and splits.json (committed); overviews, patches, cells.csv (regenerable)
results/        metrics JSON and runs.csv      figures/   generated figures
tests/          pytest suite                   archive/   superseded week-1 versions (see archive/README.md)
```

## Dataset

HERIDAL, keras-retinanet PASCAL VOC copy on Zenodo (<https://zenodo.org/records/5662351>, CC BY 3.0). Cite:

> D. Božić-Štulić, Ž. Marušić, S. Gotovac. Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions. *International Journal of Computer Vision*, 127(9):1256–1278, 2019. https://doi.org/10.1007/s11263-019-01177-1
