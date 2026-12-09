# Can a Drone Learn Where to Look?

### Deep Learning and Reinforcement Learning for Drone Search-and-Rescue

> **Master's project, Deep Learning & Reinforcement Learning**<br>
> Real aerial search-and-rescue photos, a battery-limited drone, and the question of when learning beats a simple rule.<br>
> **Status: complete** (9 Dec 2026). Code, executed notebooks, report, slides and weights are final.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white) ![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-2E7D32) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.3-0081A5) ![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688?logo=fastapi&logoColor=white) ![ConvNeXt-Tiny](https://img.shields.io/badge/ConvNeXt--Tiny-Overview%20prior-6A1B9A) ![ResNet-18](https://img.shields.io/badge/ResNet--18-Cell%20detector-E65100) ![MaskablePPO](https://img.shields.io/badge/MaskablePPO-Search%20agent-D6336C) ![YOLO11](https://img.shields.io/badge/YOLO11s-Detector%20check-00B4D8) ![SAM](https://img.shields.io/badge/SAM-Findability-455A64) ![Colab](https://img.shields.io/badge/Colab-T4%20training-F9AB00?logo=googlecolab&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-FFD21E?logo=huggingface&logoColor=black) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

![The same test photo searched three ways at battery 24: the lawnmower finds 0 of 3 people, greedy search and PPO find 3 of 3](figures/readme_hero.png)

*One locked test photo, same battery. The lawnmower sweep finds nobody; belief-guided search and the PPO agent find all three people.*

## The problem

A drone sees a wilderness photo from high up as a blurry 128×96 overview, split into 48 cells. It then flies low over one cell at a time, and a detector says whether a person is there. Every visit and every metre costs battery, and the drone must get home. The question: **which cells, in which order?**

Two CNNs trained on HERIDAL (real SAR drone photos) estimate where people are. A reinforcement-learning agent (MaskablePPO, checked against a hand-written REINFORCE) learns the route. Both are compared with the lawnmower sweep teams fly in practice, greedy rules, planners and an oracle.

## Key results

- **Perception decides the search.** A sharper overview prior lifted every strategy by 0.09 to 0.17. 77 % of missed people sit in cells the prior ranked low; only 23 % are detector misses.
- **Smart search doubles the sweep.** At battery 24 the PPO agent finds 90 % of people, the lawnmower 45 %, the oracle 95 % (cross-validation on unseen sites).
- **With people standing still, PPO ties the greedy rule.** It makes the greedy choice on 99 % of decisions, because greedy is near-optimal here.
- **Learning pays only when people move slowly.** PPO then beats the corrected greedy rule by 1 to 3 points (significant in cross-validation). Planners such as MCTS only tie greedy, at 50 to 200× the decision time.
- **The locked test set confirms every comparison.** It was opened once, after everything was frozen.
- **It transfers to a second dataset.** On SARD the ranking of strategies holds zero-shot; only the detector loses recall. Fine-tuning the detector on 730 labelled frames brings PPO from 0.47 to 0.95 of people found.

## How it works

| Stage | Model | Role |
|---|---|---|
| Overview prior | ConvNeXt-Tiny, 3 seeds × 5 folds | ranks the 48 cells from the blurry overview |
| Cell detector | ResNet-18, 5 folds | checks the sharp crop of each visited cell |
| Belief map | Bayes update with Platt-calibrated scores | probability of a person per cell, after every look |
| Search policy | Residual MaskablePPO | starts as the greedy rule and learns corrections |

The environment is a Gymnasium env with 9 observation planes (prior, belief, visited, outcome, position, reachable, cost, battery, budget), 48 masked actions and the share of people found as reward. Three batteries let a lawnmower cover 16, 24 or 32 cells.

## Results

### Perception

| Model | Metric | Unseen sites (CV) | Test, clean 26 | Test, full 101 |
|---|---|---|---|---|
| Overview prior | ROC AUC within a photo | 0.947 | 0.952 | 0.973 |
| Cell detector | AP | 0.754 | 0.795 | 0.861 |
| Cell detector | ROC AUC | 0.970 | 0.914 | 0.951 |
| Block detector (altitude scans) | AP | 0.753 | 0.879 | 0.895 |

ImageNet pretraining is decisive: the same detector from scratch reaches AP 0.06. For the prior, the backbone family mattered (ResNet-18 0.87 → ConvNeXt-Tiny 0.94), depth did not.

### Search, people standing still

Share of people found at battery 16 / 24 / 32.

| Strategy | Unseen sites (817 photos) | Test, full (101 photos) |
|---|---|---|
| Lawnmower | 0.262 / 0.451 / 0.661 | 0.202 / 0.431 / 0.667 |
| Greedy-distance | 0.834 / 0.900 / 0.921 | 0.923 / 0.956 / 0.957 |
| Greedy-posterior | 0.826 / 0.901 / 0.918 | 0.908 / 0.937 / 0.944 |
| **PPO** | 0.825 / 0.900 / 0.916 | 0.907 / 0.938 / 0.944 |
| REINFORCE | 0.825 / 0.898 / 0.915 | |
| Oracle | 0.938 / 0.947 / 0.947 | 0.960 / 0.964 / 0.964 |

PPO equals greedy-posterior within ±0.01 (equivalence test) and beats the lawnmower by 0.28 to 0.71 (Holm p < 0.0001). The test photos are easier for the prior than the training sites, so compare strategies on the same set, not across sets.

### When does learning pay off?

Each extension breaks one condition that makes greedy strong. Learned agent minus the best hand-written rule, battery 24, cross-validation.

| World | Result |
|---|---|
| 4× larger area (12×16 mosaic) | tie |
| Time-critical reward | −0.006 |
| Altitude action (block scans) | scans never pay; PPO learns to skip them |
| Ensemble uncertainty as input | tie; the agent ignores it |
| **People move** (rules with the corrected belief) | **PPO +0.012, distilled MCTS + PPO +0.031** (significant) |
| People move, locked test | PPO +0.023, same sign, not significant on 101 photos |

A move-rate sweep shows the gain only at slow movement (0.025 to 0.05): standing still, greedy is enough; moving fast, the map goes stale before planning helps. The first moving-people gain (+6 to 8 points) came mostly from a flaw in the rules' belief, which was fixed for every strategy before comparing.

### Second dataset (SARD)

All models and agents frozen, then the detector adapted on a few labelled frames. 42 held-out SARD video blocks, PPO at battery 32.

| | Zero-shot | Recalibrated | Fine-tuned |
|---|---|---|---|
| Detector AP | 0.546 | 0.546 | **0.916** |
| Detector recall | 0.48 | 0.65 | **0.95** |
| PPO share found | 0.469 | 0.639 | **0.947** |
| Oracle route | 0.474 | 0.653 | 0.978 |

The overview prior transfers unchanged (ROC AUC 0.944). The drop on SARD is the detector, not the policy: fine-tuning only the detector closes the gap without retraining the agent.

## Evaluation protocol

- **Site-grouped 5-fold CV** for every choice, so each score comes from terrain the model never saw. Nested: fold *k*+1 for early stopping, three folds for fitting.
- **Clean test set.** 75 of the 101 official HERIDAL test photos have a near-identical twin in training. The 26 clean photos are the primary test; the full 101 are reported for comparison.
- **Locked test**, opened once (19 Nov 2026) after every model and extension was frozen.
- **Statistics:** paired Wilcoxon tests with Holm correction, photo-level cluster bootstrap intervals, TOST equivalence for ties.
- **Deviation:** the locked test prior averaged 7 of the 15 overview models (8 checkpoints were lost). They were retrained bit for bit in `02c`; re-running the test with all 15 moves PPO by at most 0.008, so no conclusion changes.

## Notebooks

Numbered by pipeline stage, not by run order. A letter marks a follow-up in the same stage. All are committed with their outputs.

| Notebook | What it does |
|---|---|
| [`00_colab_setup`](notebooks/00_colab_setup.ipynb) | Colab environment, dataset download and integrity check |
| [`01_data_cleaning_preprocessing`](notebooks/01_data_cleaning_preprocessing.ipynb) | Cleaning, cell labels, duplicate audit, site-grouped folds |
| [`02_overview_model`](notebooks/02_overview_model.ipynb) | First overview model, altitude choice, calibration, Grad-CAM |
| [`02b_overview_v2`](notebooks/02b_overview_v2.ipynb) | Better prior: ConvNeXt-Tiny, flip TTA, seed ensemble, judged by search gain |
| [`02c_overview_checkpoints`](notebooks/02c_overview_checkpoints.ipynb) | Retrains the 8 lost overview checkpoints (bit-exact) |
| [`03_cell_detector`](notebooks/03_cell_detector.ipynb) | ResNet-18 vs. scratch CNN, label rules, focal loss |
| [`03b_detector_overfitting`](notebooks/03b_detector_overfitting.ipynb) | Overfitting audit: the gap is site shift, not memorising |
| [`03c_block_detector`](notebooks/03c_block_detector.ipynb) | Mid-altitude detector on 2×2 blocks, for the altitude action |
| [`03d_yolo_detector`](notebooks/03d_yolo_detector.ipynb) | Tiled YOLO11s as a check: no better than the ResNet-18 |
| [`04_environment_baselines`](notebooks/04_environment_baselines.ipynb) | Search environment, battery levels, hand-written strategies |
| [`05_rl_training`](notebooks/05_rl_training.ipynb) | MaskablePPO and REINFORCE, tuning, ablations, paired tests |
| [`05b_harder_worlds`](notebooks/05b_harder_worlds.ipynb) | Larger area, time-critical reward, moving people |
| [`05c_planners`](notebooks/05c_planners.ipynb) | Rollout, MCTS, distillation into PPO, quality vs. time |
| [`05d_altitude`](notebooks/05d_altitude.ipynb) | Altitude action with block scans |
| [`05e_uncertainty`](notebooks/05e_uncertainty.ipynb) | Ensemble spread as a search input |
| [`06_final_test`](notebooks/06_final_test.ipynb) | The locked test, run once |
| [`07_findability`](notebooks/07_findability.ipynb) | Who gets missed, with SAM masks |
| [`08_sard_validation`](notebooks/08_sard_validation.ipynb) | Zero-shot check on SARD |
| [`08b_sard_finetune`](notebooks/08b_sard_finetune.ipynb) | Detector fine-tuned on a few SARD frames |
| [`09_demo`](notebooks/09_demo.ipynb) | Search animations and the Gradio demo |

Research questions, decisions and the full log: [`PLAN.md`](PLAN.md). Report: [`report/report.pdf`](report/report.pdf). Slides: [`Presentation/`](Presentation/).

## Web app

`webapp/` is a FastAPI app that replays the test missions side by side, analyses a photo with the full pipeline, or lets you fly the search yourself. It runs offline:

```bash
bash scripts/demo.sh        # http://localhost:8001
```

Weights and details: [`webapp/README.md`](webapp/README.md).

## Reproduce

**Check every search number in about 5 minutes** (CPU only, no dataset needed):

```bash
pip install -r requirements.txt
python scripts/reproduce.py            # rebuilds Table 2, re-runs rules, replays 69 agents
python scripts/reproduce.py weights    # 342 weight files (2.27 GB), SHA-256 checked
```

Weights are in the Hugging Face repo [`xhoja/drone-sar-weights`](https://huggingface.co/xhoja/drone-sar-weights) (public, no login needed).

**Retrain from the photos:** open a notebook in Colab (*File → Open notebook → GitHub*) and *Run all*. `00_colab_setup` explains the one-time `GH_TOKEN` secret; the HERIDAL zip is cached on Drive. Locally:

```bash
python scripts/download_data.py        # HERIDAL, 8.3 GB, resumable
python scripts/build_overviews.py --size 128 96
python scripts/build_patches.py
pytest
```

**SARD:** the notebooks run in seconds from the committed files. To redo the scoring from the frames, see `scripts/sard_eval.py` and `scripts/sard_adapt.py` (`--help`).

## Repository layout

```
src/sar/         data, overview and detector models, search environment, baselines, planners, RL
scripts/         data building, training, evaluation, reproduce.py
notebooks/       executed notebooks, one per stage
webapp/          FastAPI app
results/         metrics per stage, runs.csv          figures/   generated figures
report/          report.tex and report.pdf            tests/     pytest suite
Presentation/    final slide deck (pptx + pdf)        weights/   HF model card, checksums
data/processed/  folds, splits and episode files (committed)
```

## Data

**HERIDAL** (Zenodo [5662351](https://zenodo.org/records/5662351), CC BY 3.0)
> D. Božić-Štulić, Ž. Marušić, S. Gotovac. Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions. *IJCV* 127(9):1256–1278, 2019.

**SARD**, external validation only (DOI 10.21227/ahxm-k331, CC BY 4.0)
> S. Sambolek, M. Ivasic-Kos. Automatic Person Detection in Search and Rescue Operations Using Deep CNN Detectors. *IEEE Access* 9:37905–37922, 2021.

## License

The code is released under the [MIT License](LICENSE). The data keeps its own license: HERIDAL photos and anything derived from them (thumbnails, figures, model weights) under CC BY 3.0, SARD under CC BY 4.0, both with the citations above. The optional YOLO notebook (`03d`) uses Ultralytics, which is AGPL-3.0.
