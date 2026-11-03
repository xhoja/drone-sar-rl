# PLAN: Can a Drone Learn Where to Look? Deep RL for Drone Search-and-Rescue

*Last updated: 2026-11-03. Schedule: Mon 2 Nov – Sun 13 Dec 2026 (5 work weeks + 1 buffer week). Presentation in the week of 14 Dec 2026. Budget: about 10–12 h/week, one person.*

Living version with diagrams: <https://claude.ai/artifact/1VqGzphRrcHfp1LVUngnvK>. Professor-facing proposal: <https://claude.ai/artifact/2pKswHysQXU96vyGhxHE2r>.

---

## 0. Decisions log

| Decision | Choice | Date |
|---|---|---|
| Topic | Drone SAR active search (replaces clickbait detection, which moved to the NLP course: no RL component) | 2026-10-30 |
| Dataset | HERIDAL (Zenodo AIR copy, CC BY 3.0); WiSARD as backup | 2026-10-30 |
| DL part | CNN patch classifier: ImageNet ResNet-18 fine-tuned vs. small CNN from scratch | 2026-10-30 |
| RL part | MaskablePPO (sb3-contrib) + hand-written REINFORCE (VAS-style) | 2026-10-30 |
| Compute trick | Precompute detector scores + overview features once on GPU; env is pure numpy, RL on CPU | 2026-10-30 |
| Seeds | Dev: seed 0. Final: seeds {0, 1, 2} for every learned model | 2026-10-30 |
| Google Earth / satellite data | Rejected: 30–60 cm/px makes a person 1–3 px, no labels, ToS bans datasets. OSM/land-cover search prior = future work only | 2026-11-02 |
| Train/val split | 85/15 by **blocks of 20 consecutive frames** (site + flight + block), seed 42, not by single image: neighbouring frames of one flight may overlap | 2026-11-02 |
| Unlabelled images | 37 train JPEGs without XML (`train_MED_1001`–`1036`, `train_BRK_2052`) excluded; image lists = `ImageSets/Main/trainval.txt` + `test.txt` | 2026-11-02 |
| Week-1 gate | **PASS** (2026-11-03, seed 0, val, final epoch): overview-only ResNet-18 FCN cell AUC 0.860 at 256×192, 0.970 at 512×384; centre prior 0.662, random 0.506. People found in top-8 cells: 80% / 96% vs prior 35%. Overview resolution is now a design choice, see open item | 2026-11-03 |
| Overview too informative | At 512×384 greedy-overview already finds 96% of people in 8 cells, leaving RL no room. Overview resolution becomes a deliberate setting (= flight altitude): sweep 128×96 … 512×384 with a fixed 512×384 model input, block and site-held-out splits; pick the size where greedy finds about 60–70% at the smallest budget | 2026-11-03 |
| Overview size | **128×96** (upsampled to a 512×384 model input). Sweep 2026-11-03 (seed 0, `results/gate_sweep/`, `figures/gate/sweep.png`): site-held-out val AUC 0.812, greedy finds 68% of people in 8 cells (target 60–70%); 192×144: 0.900 / 81%; 512×384: 0.921 / 85%. Block split is 0.05–0.10 AUC higher at every size (neighbour-frame leakage and/or seen sites), so site-held-out numbers are the honest ones | 2026-11-03 |
| Travel cost | **Core, not optional.** Budget = battery: each visit costs 1 + flight distance from the previous cell; drone starts at a launch corner. Visit order then matters, which greedy-by-score ignores. Visit-count budget kept only as an ablation (E5) | 2026-11-03 |
| Extra baselines | Centre-first (EDA: people cluster mid-frame) and greedy-with-distance (score − λ·distance, λ tuned on val) so RL is compared with the strongest simple heuristics | 2026-11-03 |
| Data storage on Colab | Only the zip on Drive (free Drive is 15 GB); extract to `/content/data/raw` each session | 2026-11-02 |

**Open items to confirm with the professor:** topic change approval, report format and page limit, presentation length, code submission.

---

## 1. Research questions

- **RQ1 (search efficiency).** Within the same battery budget (visits + flight distance), does the RL agent find more people, and the first one sooner, than random, lawnmower, centre-first, greedy-overview and greedy-with-distance search?
- **RQ2 (learned behaviour).** Does it exploit terrain cues visible from altitude (trails, clearings), and how do its paths differ from a sweep?
- **RQ3 (detector in the loop).** How much search performance is lost when the oracle detector is replaced by the trained CNN?
- **RQ4 (design choices).** ResNet-18 vs. scratch CNN as detector; PPO vs. REINFORCE as learner.

---

## 2. Related work (checked 2026-10-30)

| Work | Setting | Gap for us |
|---|---|---|
| Visual Active Search, Sarkar et al., WACV 2024 (arXiv 2211.15788) | REINFORCE picks grid cells on satellite images (xView, DOTA); ResNet-34 overview + outcome map + budget; xView small car N=30, C=75: ANT 9.88 vs 4.78 greedy. PPO did worse | Vehicles/ships, oracle query |
| PSRL-VAS, NeurIPS 2023 (arXiv 2310.09689) | Prediction + search modules, meta-learned | Same |
| AiRLoc, ICLR 2023 ML4RS (arXiv 2209.03694) | REINFORCE + LSTM localises a given goal patch on 5×5/7×7 grid; 67.6% success | Goal given, no people/detector |
| Ewers et al., Front. Robot. AI 2025 | SAC drone paths over synthetic probability maps; 238% of lawnmower | No imagery |
| Manzini & Murphy 2023 (arXiv 2307.14527) | Real search: EfficientDet 91.5 AP on HERIDAL, but false alarms on rocks/limbs in the field | Motivates detector-in-the-loop (RQ3) |

Contribution: VAS-style active search on real wilderness SAR imagery, with a trained detector instead of an oracle, lawnmower as main baseline, PPO vs. REINFORCE.

---

## 3. Data

- HERIDAL: 4000×3000 px, 40–65 m altitude, Croatia/BiH; 1,583 train + 101 test images (test: 337 people). One 8.3 GB zip, md5 `c2b625ae986898a870b9d8a907aefe45`, PASCAL VOC.
- Usable (EDA 2026-11-02, `results/eda/eda.json`): train 1,546 images (561 with no person), 2,892 people; test 101 images, all with people, 337 people. 4 test sites never appear in train (BLI, CAB, GRO, MOB).
- People are small and sparse: median box long side 72 px; 3.0% of all train cells hold a person (4.8% in images with people, about 2 of 48 cells); 21% of boxes cross a cell border. People cluster toward the image centre, so a **centre-first** heuristic baseline is needed to keep the RL comparison fair.
- Test set (101) untouched until final runs. Train split 85/15 by blocks of 20 consecutive frames, seed 42 → train 1,298 / val 248 images, in `data/processed/splits.json` (`scripts/make_splits.py`).
- Derived: 8×6 grid of 500×500 px cells (label = person box centre in cell); overview = photo downscaled to 128×96 (chosen by the week-1 sweep, `results/gate_sweep/`), upsampled to 512×384 for the CNN; 8× flip/rotation augmentation for episodes.

---

## 4. Method

**Detector (DL).** Cell → 224×224 → P(person). Weighted CE, flips/rotations/colour jitter, dropout, early stop on val recall at 5% FPR. Threshold chosen on val.

**Environment (Gymnasium).**
- Observation: overview features (frozen ResNet-18, 8×6 map) + outcome map (0 unvisited, +1 found, −1 nothing) + remaining budget, stacked as grid channels.
- Action: one of 48 cells; visited cells and cells the remaining battery cannot reach are masked.
- Reward: +1 per new person detected; −0.05 per step.
- Battery budget: each visit costs 1 (inspection) + Euclidean flight distance in cell units from the previous cell; the drone starts at a launch corner; the episode ends when the battery cannot pay for any further visit. Three budget levels, set on val in week 3 so a lawnmower sweep covers about 1/3, 1/2 and 2/3 of the grid; random level in training.
- Position is part of the observation (one-hot channel of the current cell).
- Metrics scored against true boxes (false alarms earn reward but are not "found").

**Policies.** Random · Lawnmower · Centre-first · Greedy-overview (supervised overview classifier, descending score) · Greedy-with-distance (score − λ·distance) · MaskablePPO · REINFORCE · Oracle (upper bound).

---

## 5. Experiments

| # | Experiment | RQ |
|---|---|---|
| E1 | 8 policies × 3 battery budgets, CNN detector | RQ1 |
| E2 | Same, oracle detector | RQ3 |
| E3 | ResNet-18 vs scratch detector, PPO fixed | RQ4 |
| E4 | PPO vs REINFORCE curves, final ANT, seed variance | RQ4 |
| E5 | Battery budget vs plain visit-count budget (travel cost off) | RQ1 |
| E6 | Visit heatmaps + 5 animated episodes vs lawnmower | RQ2 |

Metrics: ANT (people found), recall, steps to first find, zero-find rate; detector recall@5%FPR, precision, F1, PR-AUC. Mean ± std over 3 seeds; Wilcoxon signed-rank per test image (RL vs greedy). Tune on val with seed 0 only.

---

## 6. Week-by-week tasks

### Week 1 (2–8 Nov): Data and the go/no-go gate
- [ ] Private GitHub repo, Colab setup notebook (1.5 h)
- [x] `scripts/download_data.py`: HERIDAL zip + md5; VOC parsing; EDA (people per image, box sizes, empty images) (2 h)
- [ ] Tiling, patch dataset, overview images, train/val split by image (2 h)
- [x] **Gate check:** overview-only classifier for "cell has person", val ROC-AUC (2 h)
- [x] Overview-resolution sweep + site-held-out leakage check; choose overview size (1 h)
- [ ] **Gate decision Sun 8 Nov:** AUC ≥ 0.65 → go; else fallback (§7) (0.5 h)
- [ ] Report: Data section draft (1 h)

### Week 2 (9–15 Nov): CNN detector
- [ ] Dataset/DataLoader with augmentation + class weights (1.5 h)
- [ ] ResNet-18 fine-tune + scratch CNN on Colab, seed 0 (3 h)
- [ ] Threshold at 5% FPR; PR curves; error gallery (2 h)
- [ ] Precompute detector scores + overview features for all cells (1 h)
- [ ] Report: DL method + detector results (1.5 h)

### Week 3 (16–22 Nov): Environment and baselines
- [ ] `env.py` with action mask, battery budget (visits + distance), launch corner, reward + tests (3 h)
- [ ] Baselines + `evaluate.py` (3 h)
- [ ] Baseline numbers on val; sanity order oracle > greedy > lawnmower ≈ random (1 h)
- [ ] `render.py`: path-over-photo GIFs (2 h)

### Week 4 (23–29 Nov): RL agents
- [ ] MaskablePPO; tune lr + entropy on val (3 h)
- [ ] REINFORCE, same policy net (3 h)
- [ ] Final training: 3 seeds × 2 algorithms × 2 detectors (1 h active)
- [ ] Report: RL method (2 h)

### Week 5 (30 Nov–6 Dec): Evaluation and demo
- [ ] Test runs E1–E5, tables, Wilcoxon (3 h)
- [ ] Heatmaps + animations (E6) (2 h)
- [ ] Gradio demo: RL vs lawnmower side by side (2 h)
- [ ] Report: results + discussion (3 h)

### Week 6 (7–13 Dec): Buffer
- [ ] Intro, related work, conclusion, abstract; proofread (3 h)
- [ ] Slides + backup video (2 h)
- [ ] Rerun broken runs; README; final commit (2 h)
- [ ] Rehearse 2× (1 h)

---

## 7. Risks and fallbacks

| Risk | Early sign | Fallback |
|---|---|---|
| No terrain signal in overview | Gate AUC < 0.65 | Multi-scale "zoom" action, or WiSARD thermal |
| Sparse reward | Many 0–1 person images | Stitch 2×2 photos; drop empty images from training episodes |
| RL ≈ greedy | Val ANT within noise | Valid finding; analyse adaptation after misses + travel cost |
| Detector false alarms | Precision < 0.3 | Report as RQ3; stretch: "confirm" re-inspection action |
| PPO unstable | Flat/collapsing returns | Lower lr, more entropy, check mask; REINFORCE as second method |
| Overfitting (~1.3k photos) | Train ANT ≫ val ANT | 8× augmentation, frozen encoder, early stop |
| Colab dies | Disconnects | Only week 2 needs GPU; checkpoints to Drive; Kaggle backup |
| Falling behind | < 70% of week done | Cut list |

**Cut order:** E5 visit-count ablation → Gradio demo (keep GIFs) → REINFORCE → scratch CNN → budgets 8/16. **Never cut:** CNN detector, PPO, battery budget, the baselines, 3 seeds, test table, animations.

---

## 8. Folder structure

```
drone-sar-rl/
├── PLAN.md  README.md  requirements.txt  pyproject.toml  .gitignore
├── configs/                 # detector.yaml, ppo.yaml, reinforce.yaml
├── data/raw/                # HERIDAL zip + extracted (gitignored)
├── data/processed/          # tiles, cached features .npz (gitignored); splits.json (committed)
├── src/sar/
│   ├── data.py              # VOC parsing, tiling, overview, splits
│   ├── detector.py          # ResNet-18 / scratch CNN, training, thresholding
│   ├── features.py          # precompute detector scores + overview features
│   ├── env.py               # Gymnasium SearchEnv with action mask
│   ├── baselines.py         # random, lawnmower, greedy-overview, oracle
│   ├── agents.py            # MaskablePPO setup, REINFORCE
│   ├── evaluate.py          # ANT, recall, steps-to-first, stats tests
│   └── render.py            # path-over-photo GIFs
├── scripts/  notebooks/  tests/  results/  figures/  demo/  report/
```
