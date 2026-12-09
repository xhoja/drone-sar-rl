# PLAN: Can a Drone Learn Where to Look? Deep RL for Drone Search-and-Rescue

*Last updated: 2026-12-09. **Project complete**: all experiments, the locked test, SARD validation, report, slides, web app and public release are done (see §10). Schedule: Mon 2 Nov – Thu 10 Dec 2026. **Presentation (10 min) on Thu 10 Dec 2026**; report (4–6 pages, PDF) and public Colab links due then. Budget: about 10–12 h/week, one person.*

Living version with diagrams (pre-v2, out of date): <https://claude.ai/artifact/1VqGzphRrcHfp1LVUngnvK>. Professor-facing proposal: <https://claude.ai/artifact/2pKswHysQXU96vyGhxHE2r>.

---

**v2 (2026-11-03):** aim for a master-level A: lockbox test, site-grouped cross-validation, anti-overfitting toolkit, tiered extras, one executed notebook per stage.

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
| Train/val split (v1, superseded by v2 folds for model selection) | 85/15 by **blocks of 20 consecutive frames** (site + flight + block), seed 42, not by single image: neighbouring frames of one flight may overlap | 2026-11-02 |
| Unlabelled images | 37 train JPEGs without XML (`train_MED_1001`–`1036`, `train_BRK_2052`) excluded; image lists = `ImageSets/Main/trainval.txt` + `test.txt` | 2026-11-02 |
| Week-1 gate | **PASS** (2026-11-03, seed 0, val, final epoch): overview-only ResNet-18 FCN cell AUC 0.860 at 256×192, 0.970 at 512×384; centre prior 0.662, random 0.506. People found in top-8 cells: 80% / 96% vs prior 35%. Overview resolution is now a design choice, see open item | 2026-11-03 |
| Overview too informative | At 512×384 greedy-overview already finds 96% of people in 8 cells, leaving RL no room. Overview resolution becomes a deliberate setting (= flight altitude): sweep 128×96 … 512×384 with a fixed 512×384 model input, block and site-held-out splits; pick the size where greedy finds about 60–70% at the smallest budget | 2026-11-03 |
| Overview size | **128×96** (upsampled to a 512×384 model input). Sweep 2026-11-03 (seed 0, `archive/week1/results/gate_sweep/`, `archive/week1/figures/sweep.png`): site-held-out val AUC 0.812, greedy finds 68% of people in 8 cells (target 60–70%); 192×144: 0.900 / 81%; 512×384: 0.921 / 85%. Block split is 0.05–0.10 AUC higher at every size (neighbour-frame leakage and/or seen sites), so site-held-out numbers are the honest ones | 2026-11-03 |
| Travel cost | **Core, not optional.** Budget = battery: each visit costs 1 + flight distance from the previous cell; drone starts at a launch corner. Visit order then matters, which greedy-by-score ignores. Visit-count budget kept only as an ablation (E5) | 2026-11-03 |
| Extra baselines | Centre-first (EDA: people cluster mid-frame) and greedy-with-distance (score − λ·distance, λ tuned on val) so RL is compared with the strongest simple heuristics | 2026-11-03 |
| Data storage on Colab | Only the zip on Drive (free Drive is 15 GB); extract to `/content/data/raw` each session | 2026-11-02 |
| Nested CV for supervised models | Outer fold k = held-out evaluation; inner fold (k+1) mod 5 = early stopping; remaining 3 folds = training. Out-of-fold predictions are therefore never touched by any training or stopping decision. The 5 outer models form the ensemble used on test | 2026-11-03 |
| Evaluation protocol (v2) | **Test set is a lockbox**: read once, at the end, by `06_final_test`. Every training run is evaluated on held-out validation data automatically; tuning uses validation only. Supervised models use **site-grouped 5-fold cross-validation** (no site in two folds); RL is tuned on one held-out site group | 2026-11-03 (proposed) |
| Out-of-fold features for RL | Detector and overview scores fed to RL for a training image must come from the fold model that did **not** train on that image (out-of-fold predictions). Otherwise RL learns to trust over-confident scores and collapses on test | 2026-11-03 (proposed) |
| Final supervised models | 5-fold ensemble (mean of fold models) + flip test-time augmentation; ensemble spread doubles as an uncertainty estimate | 2026-11-03 (proposed) |
| **Official test set is contaminated** | Notebook 01 (2026-11-03): 75 of 101 test photos have an image-hash twin in train (median distance 0 bits), and 64 have a train photo with the same people within 10 px, i.e. the same photo annotated twice. Test codes GRO = train GOR and MOB = train BLA, so only BLI and CAB are truly unseen sites. Duplicates never cross our CV folds. **Decision:** primary test numbers on the de-duplicated subset `data/processed/test_clean.json` (26 photos / 156 people after box match + hash check, notebook 02; box match alone left 37 / 204), secondary on the full official test only for comparison with published HERIDAL results, clearly flagged; CV out-of-fold results (1,546 photos) reported as the main evidence | 2026-11-03 (**accepted**) |
| Extras ("wow" tiers) | Tier 1: calibrated belief map, Grad-CAM, learning curves, Gradio demo. Tier 2: tiled YOLO person detector with AP vs. literature; SAM box-prompted person masks + "what makes a person findable from altitude" analysis. Tier 3: altitude/zoom action. See §7. All tiers delivered (Gradio replaced by the FastAPI web app) | 2026-11-03 |
| Notebooks | One executed notebook per stage (outputs kept), each ending with a "what we tried / what we changed" log. Week-1 gate notebooks, scripts and results moved to `archive/week1/` | 2026-11-03 (proposed) |

| Cell label rule + detector | **ResNet-18, centre labels** (OOF AP 0.745), chosen by the pre-registered simplicity rule; soft labels 0.776 (+0.031 paired, 4/5 folds, not significant). Scratch CNN fails (AP 0.060) | 2026-11-05 |
| Detector overfitting (03b) | None harmful: train 0.987 / inner 0.923 / unseen 0.881 AP at equal class mix; the gap is site shift (folds 1, 2). Inner-fold 5 %-FPR threshold kept (higher recall), its 1–20 % false-alarm spread reported | 2026-11-06 |
| Calibration | Cross-fitted **Platt scaling** for overview and detector (temperature scaling alone failed: pos_weight shifts the logits) | 2026-11-03 |
| Return-home rule | Cells the drone could not fly back from are masked: battery always covers the return flight | 2026-11-03 |
| Battery levels | Set so the lawnmower covers 16 / 24 / 32 of 48 cells (33.3 / 55.6 / 67.2 battery units); one agent serves all three via a budget plane | 2026-11-03 |
| Empty photos in RL | Excluded from training and evaluation (search quality is undefined without people); false alarms reported separately | 2026-11-05 |
| RL policy network | Fully convolutional, weights shared over cells (a position-specific head memorised training photos: .58 train vs .40 held-out). **Residual policy**: logits = β·log(belief/cost) + zero-init correction, so the untrained agent is greedy-posterior | 2026-11-05 |
| Rollout planner baseline | One-step lookahead over greedy-posterior added as the strongest non-learned baseline | 2026-11-05 |
| RL tuning (fold 0) | PPO lr 3e-4, β₀ 5 (mean 0.827 vs greedy-distance 0.808); REINFORCE lr 3e-4, β₀ 5 | 2026-11-06 |
| RL result (folds 1–4) | PPO 0.670 / 0.783 / 0.824 ties greedy-distance, greedy-posterior and rollout (no Holm-significant difference); +0.16–0.41 over lawnmower. REINFORCE = greedy-posterior. No overfitting (gap 0.03 from the first evaluation, seed std ≤ 0.006). RL runs locally (8 cores, 4 min per run; Colab's 2 cores take 19 min) | 2026-11-06 |
| Extra RL ablations | Pure network for 1M steps; residual PPO + raw 128×96 overview pixels (`train_rl.py --pixels`) | 2026-11-09 |
| Proposal abstract | One page, five required fields, Option D: <https://claude.ai/artifact/NgGBVKohL2jJB1DtL4j3Hr> | 2026-11-09 |

| Overview prior v2 | ConvNeXt-T, overlap25 labels, TTA, 3-seed ensemble (`02b`): greedy share .766 → .894; frozen (logit mixes gave no gain) | 2026-11-11 |
| RL on prior v2 (`05`) | PPO .825 / .900 / .916 ties every greedy rule and the rollout planner (no Holm-significant difference); makes greedy-posterior's choices on ~790/817 photos. Belief map, raw pixels, longer training add nothing; without the greedy term −.05 to −.08. Oracle gap .10 / .05 / .03 | 2026-11-12 |
| Lockbox notebook (`06`) | Built and smoke-tested (`score_test.py` + local RL part); **not run** until the v3 extensions below are frozen, so the test set is read once for everything | 2026-11-12 |
| **v3 scope** | The null result becomes the question: *when does learning beat hand-written search and planning?* Extensions A (harder worlds), B (planner ladder + distillation), C (altitude action), D (findability), E (uncertainty channel), G (demo). See §7b | 2026-11-12 |
| Found-aware belief; `05c` ladder | 05b's A3 gain came from the rules' belief keeping resolved cells (found people, false alarms) high. With `found_aware=True` greedy-posterior beats PPO (.769 vs .740 at battery 24). `05c` runs on that corrected world: greedy, movement-aware rollout, MCTS 64/256/1024 (settings on fold 0), PPO-FA, distilled teacher (BC + DAgger, teacher ≤ 15 ms/decision) and distilled + PPO; all 817 photos of folds 1–4 | 2026-11-17 |
| `05c` result | Like-for-like (found-aware belief for all), movement-aware rollout and MCTS-64/256/1024 tie corrected greedy (Holm p = 1) at 2.7–56 ms per decision; PPO-FA beats it (+.009/+.012/+.023, sig.); distilled MCTS ties its teacher; distilled + PPO best (.724/.800/.814), n.s. vs PPO-FA. Planners dropped; PPO-FA and distilled + PPO go to `06` as A3 agents | 2026-11-17 |
| Lockbox run (`06`) | Test opened once for every agent; test prior = 7 of 15 overview models (8 checkpoints not saved; retrained in `02c`, bit-exact, full-15 re-run moves PPO ≤ 0.008, conclusions unchanged). Static: learned ≈ greedy ≈ 2× lawnmower; moving: PPO-FA ahead, n.s. after Holm (best p = 0.17) | 2026-11-19 |
| Greedy agreement | Static PPO picks greedy-posterior's cell in 99 % of decisions (96 % test); moving agents override it in 24–50 %, and the overrides carry the gain | 2026-11-25 |
| YOLO (`03d`) | Tiled YOLO11s, fold 0 only, exploratory (after the lockbox): cell AP .793 vs .832 for the ResNet-18, same within-photo ranking; detector choice holds | 2026-11-26 |
| Post-review checks | TOST equivalence (±0.01), test bootstrap intervals, motion-rate sweep (inverted U: gain only at slow movement 0.025–0.05), false-alarm audit (precision ≥ .69), pooled threshold (gaps move ≤ .005); fair-chance PPO skipped (existing runs answer it) | 2026-11-26 |
| Reproducibility | `scripts/reproduce.py`: Table 2 (90 numbers), rules (54), 69 saved agents and 6 analysis scripts all reproduce; 329 weight files in the HF model repo (342 since 27 Nov, with the 8 retrained overview folds and the 5 SARD detector folds) `xhoja/drone-sar-weights` (public since 3 Dec, CC BY 3.0) | 2026-11-26 |
| SARD (`08`) | Zero-shot second dataset, frozen everything, native + 2×2 mosaic framings, 84-block bootstrap: prior transfers (AUC .944), detector recall .49–.58 at the frozen threshold; every strategy comparison keeps its sign, PPO = greedy-posterior within .002 | 2026-11-27 |
| SARD adaptation (`08b`) | Zero-shot rule lifted on purpose to test the diagnosis. Block split 31 train / 11 calib / 42 test. Recal (threshold + Platt on calib): recall .48 → .65, AP unchanged, PPO @32 .47 → .64. Fine-tune 5 detector folds on train (6–8 epochs, early stop on calib AP): AP .55 → .92, recall .95 at 5 % FPR, PPO @32 .95 (oracle .98; +.48, CI .39–.56). Planner unchanged; detector was the whole gap | 2026-11-27 |
| Lost checkpoints (`02c`) | 8 overview folds retrained on T4, OOF max abs diff 0.0 vs originals. Test re-run with all 15 (robustness only, locked numbers kept): prior AUC .973 → .975, PPO moves ≤ .008, every strategy ≤ .026, all CIs of the change include 0, PPO still = greedy-posterior | 2026-11-27 |

| Release | GitHub repo and Hugging Face weights made public; HF Space dropped, web app runs locally (`bash scripts/demo.sh`) | 2026-12-03 |
| Report final | Rewritten to the final state: 15-model re-run recorded as closed, new figures (move-rate sweep, SARD adaptation, miss breakdown), appendix removed so no figure follows Limitations; 8 pages incl. references | 2026-12-07 |

**Pending:** nothing. The project is complete as of 9 Dec 2026; only the talk on 10 Dec remains.

---

## 1. Research questions

- **RQ1 (search efficiency).** Within the same battery budget (visits + flight distance), does the RL agent find more people, and the first one sooner, than random, lawnmower, centre-first, greedy-overview and greedy-with-distance search?
- **RQ2 (learned behaviour).** What does the agent look at from altitude (Grad-CAM on the overview model), and how do its paths differ from a sweep?
- **RQ3 (detector in the loop).** How much search performance is lost when the oracle detector is replaced by the trained CNN, and does a calibrated belief map recover part of it?
- **RQ4 (design choices).** ResNet-18 vs. scratch CNN vs. tiled YOLO as detector; PPO vs. REINFORCE as learner.
- **RQ5 (findability, tier 2).** Which person properties (pixel area, contrast with background, pose, occlusion; from SAM masks) predict whether a person is visible in the overview and found by the agent?
- **RQ6 (when does learning pay off?, v3).** As the search problem gets harder in realistic ways (larger area, time-critical survival reward, a moving person, a choice of flying altitude), where does a learned policy overtake the greedy rules, and where does it still lose to explicit planning (rollout, MCTS)?
- **RQ7 (learning to plan, v3).** Can a network distilled from a planner (imitation, then PPO fine-tuning) keep the planner's quality at a fraction of its decision time?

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
- Usable (EDA 2026-11-02, `results/eda/eda.json`): train 1,546 images (561 with no person), 2,892 people, 13 sites; test 101 images, all with people, 337 people. Test site codes GRO and MOB are aliases of train GOR and BLA; only BLI and CAB are genuinely unseen. 4 photos are 4000×2250 instead of 4000×3000 (grid cells 500×375 there).
- **Test contamination:** most official test photos duplicate train photos (`results/data/test_overlap.json`); see §0.
- People are small and sparse: median box long side 72 px; about 2 of 48 cells hold a person in images with people; 21 % of boxes cross a cell border; strong centre bias.
- Known traps (diagnostics 2026-11-03): ZRI is 115 images but ~44 % of train people (crowds), so people-weighted metrics are dominated by it; neighbouring frames overlap (15 % of block-split val frames have a train frame within ±2); test has no empty images while train has 38 %.
- Derived: 8×6 grid of 500×500 px cells; overview = photo downscaled (128×96 provisional) and upsampled to 512×384 for the CNN.

**Data notebook `01_data_cleaning_preprocessing`** (executed on Colab, outputs kept) documents every step: raw audit (counts, mismatches, empty XMLs, wrong `<filename>`, unlabelled images), box sanity checks, **near-duplicate check** (perceptual hashes within train and train↔test), site/people distributions, label-rule comparison with pictures, split construction and leakage measurement, overview and cell-patch generation, augmentation previews, and the final processed files with their sizes and hashes.

---

## 4. Evaluation protocol: how we train, test and tune without fooling ourselves

1. **Three levels of data.** Train folds (fit) → validation fold (tune, early-stop, choose) → test lockbox (report once). "Test after every training" means: every run is automatically scored on its **validation fold**; the real test set is opened only by `06_final_test`, once, with frozen code.
2. **Site-grouped 5-fold CV** for every supervised model: the 13 train sites are split into 5 folds balanced by image count (ZRI's crowds kept in one fold), fixed seed, committed as `data/processed/folds.json`. Every number is mean ± std over folds. This removes neighbour-frame leakage and mimics the unseen test sites.
3. **RL** trains on the sites of folds 1–4 and is tuned on fold 0 (held-out sites); detector/overview inputs are out-of-fold predictions.
4. **The loop after every training run:** score on validation → compare with the previous best in the run registry → look at the error gallery (worst false positives/negatives) → change **one** thing → rerun. Every run appends a row to `results/runs.csv` (run id, git commit, config, fold, seed, train metric, val metric, train–val gap, minutes).
5. **Overfitting monitors in every run:** train vs. val curves saved as figures; early stopping on the validation metric with patience; the train–val gap is reported, not just the val score.
6. **Search-relevant metrics, not only AUC:** within-image AUC and per-image recall@k (each image weighs the same, so ZRI's crowds cannot dominate) next to the pooled numbers; detector: recall at 5 % FPR, PR-AUC, calibration error (ECE); RL: people found, first-find step, battery used.
7. **Statistics:** 3 seeds for every final model; 95 % confidence intervals by **cluster bootstrap over images** (people in one photo are not independent); Wilcoxon signed-rank per test image for RL vs. the best baseline; Holm correction across comparisons.
8. **Reproducibility:** pinned requirements, configs in `configs/*.yaml`, splits/folds committed, seeds logged, every figure produced by a script.

---

## 5. Highest accuracy without overfitting: the toolkit

Ordered by expected gain per hour. Each lever is tried on validation folds and kept only if it helps the **mean over folds**.

| Lever | Overview model | Cell detector | RL agent |
|---|---|---|---|
| Transfer learning | ImageNet ResNet-18; lower learning rate for the backbone than for the head | Same; compare with scratch CNN (RQ4) | Inputs are the calibrated out-of-fold probabilities of both models; raw overview pixels as an ablation |
| Early stopping | Patience 4 on inner-fold within-image AUC | Patience 3 on inner-fold AP | None: fixed 300k steps, last policy kept (no checkpoint picked on held-out photos) |
| Augmentation | Flips, 180° rotation, colour jitter, random blur/downscale (altitude jitter) | All 8 flips/rotations, colour jitter, scale jitter, blur, cutout | 4 flips of every episode (the 6×8 grid is not square, so no 90° turns); random battery level |
| Regularisation | Weight decay 1e-2, spatial dropout 0.2, label smoothing 0.05 | Weight decay 1e-2, dropout 0.3, focal loss vs. weighted BCE | Entropy bonus, small policy network (~25k parameters) with weights shared over cells |
| Hard examples | — | Hard-negative mining (rocks, branches, bags: the known false alarms) | — |
| Labels | Rule chosen by experiment (centre / ≥25 % overlap / soft area) | Same rule; border-crossing people counted in every cell they cover | "Found" = visiting a cell holding ≥25 % of a person box |
| Hyper-parameters | Fixed defaults; overview size by a pre-registered rule | Label rule and loss variants (5 runs) | Pre-declared grid on fold 0: lr × β₀, 4 runs per learner |
| Ensembling + TTA | Mean of 5 fold models + horizontal/vertical flips | Same | — |
| Calibration | Cross-fitted Platt scaling; ECE 0.474 → 0.004 | Same, ECE 0.040 → 0.007; threshold at 5 % FPR on the inner fold | Uses calibrated probabilities |
| Diagnostics | Learning curve (25/50/100 %): still rising | Train vs. inner vs. unseen AP at equal class mix (03b) | Train vs. held-out share found every 50k steps |

---

## 6. Method

**Overview model.** Overview (128×96) → upsampled 512×384 → ResNet-18 FCN → 8×6 person probabilities. 5-fold, ensembled, calibrated.

**Cell detector (DL core).** Cell 500×500 → 224×224 → P(person). ResNet-18 fine-tuned vs. small CNN from scratch, both with the §5 toolkit. Threshold at 5 % FPR on validation. Out-of-fold scores for every train cell; ensemble scores for test.

**Tiled YOLO detector (tier 2).** Person boxes on 1024 px tiles (ultralytics, AGPL-3.0, academic use; version pinned at implementation). Reported as AP50 on the test lockbox next to published HERIDAL results; cell score = max box confidence in the cell. Answers "does a modern detector change the search results?" (RQ4).

**Belief map (tier 1).** Prior per cell = calibrated overview probability; after visiting a cell, Bayes update with the detector's validation true/false-positive rates. Gives a principled "greedy-posterior" baseline and an uncertainty-aware RL observation (RQ3).

**Environment (Gymnasium).**
- Observation channels on the 8×6 grid: belief map, ensemble uncertainty, outcome map (0 unvisited, +1 found, −1 nothing), current position (one-hot), remaining battery.
- Action: one of 48 cells; visited cells and cells the battery cannot reach are masked.
- Reward: +1 per new person found; −0.05 per step.
- Battery: each visit costs 1 + Euclidean flight distance (cells) from the previous cell; start at a launch corner; three battery levels set on validation so a lawnmower covers about 1/3, 1/2 and 2/3 of the grid.
- Training episodes from fold 1–4 images × 8 flips/rotations; empty images at a reduced share (decided on validation); evaluation on images with people (as in test) plus a separate empty-image false-alarm report.

**Policies.** Random · Lawnmower · Centre-first · Greedy-overview · Greedy-with-distance · Greedy-posterior (belief map) · MaskablePPO · REINFORCE · Oracle (upper bound).

---

## 7. Extras for the wow factor (planned, tiered, each with a clear question)

| Tier | Extra | Question it answers | Cost |
|---|---|---|---|
| 1 | Calibrated belief map + uncertainty channel | Does knowing *how sure* the detector is make search better? (RQ3) | 2 h |
| 1 | Grad-CAM on the overview model | What does it see at 128×96, where a person is ~2 px: the person, trails, clearings? (RQ2) | 1.5 h |
| 1 | Learning curves | Are we data-limited? (would more photos help) | 1 h |
| 1 | Gradio demo + search GIFs | Pick a test photo, watch lawnmower vs. greedy vs. RL search side by side, belief map updating live | 3 h |
| 2 | Tiled YOLO detector, AP vs. literature | Is our detector competitive with published HERIDAL results? | 5 h |
| 2 | SAM box-prompted person masks | Pixel-accurate people for figures; per-person area and contrast for the findability analysis (RQ5) | 4 h |
| 3 | Altitude/zoom action | Can the agent learn when to fly lower for a sharper look? | 6 h+ |

SAM masks are generated from the ground-truth boxes (no mask labels exist), checked by eye on a sample of 50, and used for analysis and figures, not as training targets. Segmentation as a trained model is not planned: with box-only labels it would add cost without answering a research question.

### 7b. v3 extensions (decided 2026-11-12)
Every extension uses the same frozen perception (overview prior v2, ResNet-18 detector) and the same cross-fitted protocol as `05` (tune on fold 0, report folds 1–4 × 3 seeds, paired tests with Holm). The lockbox (`06`) evaluates the chosen agent of each extension once, after all of them are frozen.

| Id | Extension | What changes | Notebook |
|---|---|---|---|
| E | Uncertainty channel | Spread of the overview ensemble per cell (3 seeds OOF; 15 fold models on test) as an extra observation plane | `05` §12 |
| A | Harder worlds | (A1) 2×2 photo mosaic = 12×16 grid, battery scaled; (A2) time-critical reward: a find at battery used b is worth exp(−b/τ); (A3) moving person: random walk between visits, belief diffused accordingly. Oracle gap, RL vs. greedy vs. rollout per world | `05b` |
| B | Planner ladder | Monte-Carlo tree search on the belief (POMCP-style, sampled people from the belief); imitation of rollout/MCTS (behaviour cloning + DAgger) then PPO fine-tuning; quality vs. decision time | `05c` |
| C | Altitude action | Second detector on 2×2-cell blocks at half resolution (mid altitude, nested 5-fold, `03c`); action set = 48 low visits + 12 block scans (cheaper per area, coarser); a find still needs a low visit | `03c`, `05d` |
| D | Findability | SAM box-prompted masks; person area, contrast, local clutter vs. overview score, detector score and found-rate (logistic model, per-site) | `07` |
| G | Demo | Gradio app + GIFs: lawnmower / greedy / RL side by side on test photos, belief map live | `09` |

---

## 8. Experiments

| # | Experiment | RQ |
|---|---|---|
| E1 | 9 policies × 3 battery budgets, ensemble detector, test lockbox | RQ1 |
| E2 | Same, oracle detector vs. CNN detector vs. YOLO | RQ3, RQ4 |
| E3 | ResNet-18 vs. scratch CNN detector (5-fold, + learning curve) | RQ4 |
| E4 | PPO vs. REINFORCE: curves, final score, seed variance | RQ4 |
| E5 | Battery budget vs. plain visit-count budget | RQ1 |
| E6 | Belief map + uncertainty channel on vs. off | RQ3 |
| E7 | Grad-CAM, visit heatmaps, 5 animated episodes | RQ2 |
| E8 | Findability: person area/contrast vs. overview score and found-rate | RQ5 |
| E9 | Harder worlds A1–A3: RL vs. greedy vs. rollout vs. oracle, per world and battery | RQ6 |
| E10 | Planner ladder: rollout, MCTS (several budgets), distilled policy, distilled + PPO; share found vs. ms per decision | RQ6, RQ7 |
| E11 | Altitude action: block-scan detector AP; agent with vs. without scans | RQ6 |
| E12 | Uncertainty channel on vs. off | RQ3 |

---

## 9. Notebooks (all executed on Colab, outputs kept in the repo)

| Notebook | Content |
|---|---|
| `00_colab_setup` | GPU, Drive, clone, installs, data |
| `01_data_cleaning_preprocessing` | Audit, cleaning, duplicates, labels, folds, overviews, patches (§3) |
| `02_overview_model` | 5-fold overview model, size choice, calibration, learning curve, Grad-CAM |
| `02b_overview_v2` | Stronger overview prior (ConvNeXt-T ensemble) |
| `02c_overview_checkpoints` | Retrains the 8 lost overview fold models (bit-exact); with `scripts/test_full_prior.py`: locked test re-run on the full 15-model prior |
| `03_cell_detector` | ResNet-18 vs. scratch, toolkit ablations, thresholds, error gallery, OOF scores |
| `03b_detector_overfitting` | Generalisation audit of the detector |
| `03c_block_detector` (v3) | Mid-altitude block detector for the altitude action |
| `03d_yolo_detector` (tier 2) | Tiled YOLO, AP, cell scores |
| `04_environment_baselines` | Env tests, baselines on validation, battery levels |
| `05_rl_training` | PPO + REINFORCE tuning, 3 seeds, curves, ablations (spread plane moved to `05e`) |
| `05b_harder_worlds` (v3) | Mosaic, time-critical, moving person |
| `05c_planners` (v3) | MCTS, imitation + PPO fine-tuning |
| `05d_altitude` (v3) | Altitude action |
| `05e_uncertainty` (v3) | Overview-ensemble spread: information test, greedy-UCB, PPO + spread plane (E12) |
| `06_final_test` | Lockbox: every final model once on test, tables, CIs, Wilcoxon |
| `07_findability` (v3) | SAM masks, findability features, RQ5 analysis |
| `08_sard_validation` | Zero-shot external validation on SARD |
| `08b_sard_finetune` | Detector fine-tuned on 31 SARD blocks (with `scripts/sard_adapt.py`: zero-shot vs. recal vs. fine-tune) |
| `09_demo` | Gradio app + GIFs |

Each notebook ends with a "What we tried → what we changed" table copied from `results/runs.csv`. Week-1 notebooks (`week1_overview_gate`, `week1_overview_sweep`) and their scripts/results are in `archive/week1/`.

---

## 10. Schedule (rewritten 2026-11-09; about two weeks ahead of the original plan)

### Done (2–9 Nov)
- [x] Data cleaning, test contamination check, site-grouped folds (`01`)
- [x] Overview model, size choice, calibration, Grad-CAM, learning curve (`02`)
- [x] Cell detector, label rules, focal + hard negatives (`03`); generalisation audit (`03b`)
- [x] Environment, battery levels, 7 baselines + rollout planner (`04`)
- [x] RL: tuning, cross-fitted PPO + REINFORCE × 3 seeds, ablations, paired tests (`05`)
- [x] Proposal abstract (one page)

### Week of 9–15 Nov
- [x] Overview prior v2 (`02b`); `04` and `05` rerun on it, pixel ablation, findings (12 Nov)
- [x] `06` built and smoke-tested (not run)
- [x] Build `03c` (block detector) and `07` (SAM) → user runs both on Colab T4 (both run + findings 13 Nov)
- [x] E: uncertainty channel: `05e_uncertainty` run 17 Nov (clean negative)
- [x] A: `05b` harder worlds: run 17 Nov (A1/A2 tie; A3 PPO win traced to a belief flaw, fixed in 05c)

### Week of 16–22 Nov
- [x] A: finish `05b`
- [x] B: `05c` planners + distillation: run locally 17 Nov (~4 h); learning beats corrected greedy in A3, planners tie
- [x] C: `05d` altitude environment + agent: run 18 Nov (~2.7 h local); clean negative: scans never beat greedy at s ∈ {0.5, 1, 2}; PPO-scan beats its base rule but not greedy
- [x] D: `07` analysis (run + findings 13 Nov)

### Week of 23–29 Nov: lockbox test
- [x] Extend `06` / `score_test.py` to the v3 agents (A3, altitude, block detector; uncertainty dropped after `05e`), freeze, run once (19 Nov; test prior = 7 of 15 fold models)
- [x] G: `09` Gradio demo + GIFs (19 Nov; GIFs on full photos via Colab, app in demo/app.py)

### Week of 30 Nov–6 Dec: report and slides
- [x] Report (`report/report.pdf`): first version 25–26 Nov, SARD added 27 Nov, final rewrite 7 Dec (8 pages incl. references, no appendix)
- [x] Slides with speaker notes (final deck: 25 slides, `Presentation/`)
- [x] Post-review checks and one-command reproducibility (26 Nov, see §0)
- [x] Canva pass, re-export `.pptx` + PDF, commit (29 Nov, c1c8336)

### 1–9 Dec: release and final pass
- [x] Repo and HF weights public, Space link removed (3 Dec)
- [x] Report final rewrite (7 Dec)
- [x] Whole-repo consistency pass: README, PLAN, sub-READMEs, weights card licence (9 Dec)

### 10 Dec: present (10 min), demo with `bash scripts/demo.sh` offline

---

## 11. Risks and fallbacks

| Risk | Early sign | Fallback |
|---|---|---|
| Near-duplicates between train and test | Hash check in `01` | Report it; drop duplicated test images or evaluate on unseen-site test images separately |
| Overfitting (~1.3k photos, 13 sites) | Train–val gap grows; fold std large | §5 toolkit; frozen backbone; ensemble |
| Folds unbalanced (ZRI crowds) | Fold metrics swing | Per-image metrics; report per-fold table |
| RL ≈ greedy-posterior | Val people-found within noise | Valid finding; analyse adaptation after misses and route efficiency |
| Detector false alarms | Precision < 0.3 at 5 % FPR | Hard negatives; belief map absorbs false alarms; report as RQ3 |
| PPO unstable | Flat or collapsing returns | Lower lr, more entropy, check mask; REINFORCE |
| YOLO setup eats time | > 3 h without a trained model | Drop tier 2 YOLO |
| Colab limits | Disconnects, GPU quota | Checkpoints to Drive; Kaggle (30 GPU h/week) |
| Falling behind | < 70 % of a week done | Cut list |

**Cut order (v3):** C altitude → A3 moving person → B distillation → YOLO → Gradio app (keep GIFs). **Never cut:** lockbox test, 5-fold CV, early stopping, ensemble detector, PPO, battery budget, all baselines, 3 seeds, CIs, data notebook, animations.

---

## 12. Folder structure

```
drone-sar-rl/
├── PLAN.md  README.md  LICENSE  requirements.txt  pyproject.toml  .gitignore
├── data/processed/          # folds.json, splits, test_clean.json, episode files (committed); raw photos gitignored
├── src/sar/
│   ├── data.py              # VOC parsing, labels, overviews, patches, folds
│   ├── metrics.py           # within-image AUC, recall@k, ECE, cluster bootstrap
│   ├── overview.py          # overview FCN, training loop, calibration
│   ├── detector.py          # ResNet-18 / scratch CNN, training, thresholding
│   ├── yolo.py              # tiled YOLO11s check (03d)
│   ├── env.py               # Gymnasium SearchEnv: belief map, battery, mask
│   ├── worlds.py            # mosaic, time-critical, moving people, altitude
│   ├── baselines.py         # random, lawnmower, centre-first, greedy x3, oracle
│   ├── planners.py          # rollout, MCTS
│   ├── distill.py           # BC + DAgger distillation
│   ├── rl.py  rl_eval.py    # residual MaskablePPO, REINFORCE, cross-fitted evaluation
│   ├── registry.py          # results/runs.csv logging
│   ├── recover.py           # rebuilds lost checkpoints (02c)
│   ├── viz.py  demo.py      # figures, GIFs, Gradio demo helpers
├── scripts/                 # data building, training, evaluation, reproduce.py, demo.sh
├── notebooks/  tests/  results/  figures/  report/  Presentation/  demo/
├── webapp/                  # FastAPI web app (see webapp/README.md)
├── weights/                 # Hugging Face model card + MANIFEST.sha256
└── archive/                 # superseded versions (week-1 gate/sweep, prior v1), see archive/README.md
```
