# Can a Drone Learn Where to Look? Deep RL for Drone Search-and-Rescue

Master's project for the Deep Learning & Reinforcement Learning course.

A search drone first sees a wilderness photo from altitude (a blurry overview), then chooses which grid cells to inspect up close under a battery budget that charges for every visit and every metre flown. CNNs trained on real aerial search-and-rescue photos (HERIDAL) estimate where people are; a reinforcement-learning agent (MaskablePPO, compared with REINFORCE) learns the search route. It is compared with the lawnmower sweep used in practice and with centre-first, greedy and oracle strategies.

> **Status (19 Nov 2026):** data (`01`), overview model (`02`, plus a stronger v2 prior in `02b`), cell detector (`03`, plus a generalisation audit in `03b`), search environment and baselines (`04`) and RL agents (`05`) are done and evaluated on unseen sites, all on the v2 prior. Result of `05`: PPO beats the lawnmower by 25–56 points but ties the greedy rules. This null result is now the question of the **v3 extensions**: *when does learning beat hand-written search and planning?* Done in v3: the mid-altitude block detector (`03c`), the harder worlds (`05b`: when people move, PPO beats the original rules by 6–8 points, but most of that gain comes from a flaw in the rules' belief), the planner ladder (`05c`: with the corrected belief for everyone, movement-aware planners and MCTS only tie greedy, while PPO beats it by 1–2 points and PPO warm-started from a distilled MCTS planner by up to 3 points), the uncertainty channel (`05e`, a clean negative: the overview ensemble's spread adds nothing), the altitude action (`05d`, a clean negative: block scans carry real information but never pay for their battery; PPO repairs a badly tuned scan rule but not beyond "don't scan") and the findability analysis (`07`). The locked test set (`06`) was opened once, on 19 Nov after all v3 notebooks were frozen, and confirms every cross-validated comparison (the moving-people gain points the same way but is no longer significant on 101 photos). The demo (`09`) shows the searches on test photos: GIFs and report strips in `figures/gifs/`, interactive app in `demo/app.py`. A zero-shot check on a second dataset, SARD (`08`, 27 Nov), keeps every strategy comparison; only the detector loses recall. Fine-tuning the detector on 31 labelled SARD video blocks (`08b`) wins it back: PPO then finds 0.95 of the people on the held-out SARD blocks (zero-shot 0.47). Research questions, protocol and schedule: [`PLAN.md`](PLAN.md).

## Key findings (cross-validated on unseen sites, checked once on the locked test set)

- **Perception decides most of the search.** A sharper overview prior (ConvNeXt-Tiny ensemble, within-image AUC 0.948) lifted every search strategy by 0.09–0.17; 77 % of the people the search misses are in cells the prior ranked low, only 23 % are detector misses. (notebooks `02b`, `07`)
- **Learned and greedy search both beat the lawnmower used in practice by a wide margin**: at battery 24, PPO finds 90 % of people vs. 45 % for the lawnmower (oracle 95 %). (notebooks `04`, `05`)
- **In a static world, PPO ties the greedy rules.** With a sharp prior, a small grid, people who stay put and an additive reward, "likely cells first, nearby first" is near-optimal; a 4× larger area or a time-critical reward does not change that. (notebooks `05`, `05b`)
- **Knowing what the prior doesn't know does not help.** The disagreement of the three overview seeds carries a little calibration information but no ranking information; an uncertainty-seeking rule (greedy-UCB) and PPO with a spread input both tie plain greedy/PPO (notebook `05e`)
- **A second, coarser sensor does not help either.** Letting the drone climb and scan 2×2 blocks with the `03c` detector adds real information (belief cell AP 0.50 → 0.62 after scanning everything), but at every scan cost tried the battery is worth more spent on low visits: the best scan rule loses 0.017–0.047 to greedy, PPO-scan loses up to 0.022 and only ties where it learns not to scan (notebook `05d`)
- **When people move, learning beats the best hand-written rule, by a small margin, and planning does not.** PPO first beat the original rules by 6–8 points, mostly because the rules kept flying back to cells they had already resolved (found people, false alarms); with that flaw in the belief fixed, greedy reaches 0.769 at battery 24 (notebook `05b`). Like-for-like, with the corrected belief for every strategy, PPO still beats corrected greedy (0.781 vs. 0.769, +0.009 to +0.023, significant), and PPO warm-started from a distilled MCTS planner reaches 0.800 (+0.031 / +0.032 at batteries 24 / 32). Movement-aware rollout and MCTS with up to 1,024 simulations only tie greedy, at 50–200× the decision time of the learned agent (notebook `05c`)
- **The locked test set confirms it.** On 101 unseen test photos, opened once, PPO again finds far more than the lawnmower (0.938 vs. 0.431 at battery 24) and ties the greedy rules; with moving people PPO is again ahead of greedy (+0.012 to +0.030), but on this smaller set the gain is not significant after correction. (notebook `06`)
- **It also holds on a second dataset, zero-shot.** All frozen models and agents ran unchanged on SARD (drone video from another country and camera, 1,981 frames, 5,669 people). The overview prior transfers (within-image AUC 0.944 vs. 0.947); the detector fires on only about half of the people at the HERIDAL threshold, so shares found drop to 0.46–0.63. Every comparison keeps its sign: greedy and PPO beat the lawnmower by 0.06–0.23, PPO equals greedy-posterior within 0.002. A perception domain shift, not an overfit policy. (notebook `08`)
- **A few labels fix it.** Fine-tuning only the five detector folds on 730 labelled SARD frames (31 video blocks) lifts detector AP from 0.55 to 0.92 and recall from 0.48 to 0.95 at 5 % false alarms; with the unchanged planner, PPO finds 0.95 of the people on the 42 held-out blocks (oracle 0.98, zero-shot 0.47). Re-fitting only the threshold gets to 0.64. (notebook `08b`, `scripts/sard_adapt.py`)

## Results so far

**Data (`01`).** The official HERIDAL test set is contaminated: 75 of 101 test photos have a near-identical twin in the training set (image hash, mostly the same photo annotated twice), and two "test" sites are renamed training sites. Primary test numbers will therefore use the de-duplicated subset (`data/processed/test_clean.json`, 26 photos / 156 people); the full official test is reported only for comparison with published work, clearly flagged. Duplicates never cross our CV folds.

**Overview model (`02`).** Out-of-fold on unseen sites (mean ± std over 5 folds; recall@8 = share of people found by inspecting the 8 highest-scoring of 48 cells):

| Model | Within-image AUC | Recall@8 |
|---|---|---|
| Random | 0.502 ± 0.013 | 0.156 ± 0.016 |
| Centre prior | 0.627 ± 0.058 | 0.268 ± 0.076 |
| ResNet-18 FCN, 128×96, no regularisation | 0.705 ± 0.017 | 0.486 ± 0.010 |
| **ResNet-18 FCN, 128×96, regularised** (chosen) | **0.820 ± 0.038** | **0.676 ± 0.068** |
| ResNet-18 FCN, 192×144, regularised | 0.878 ± 0.044 | 0.771 ± 0.077 |

The overview resolution acts as flight altitude and was fixed at 128×96 by a pre-registered rule (recall@8 closest to 0.675), so the overview helps but leaves room for the search policy. Platt scaling brings calibration error from 0.474 to 0.004. The learning curve is still rising (0.726 → 0.782 → 0.820 at 25/50/100 % of data), and Grad-CAM shows the model relies on context (roads, vehicles, bright objects, groups); isolated people in grass are invisible at this altitude. Full numbers: `results/overview/summary.json`.

**Overview prior v2 (`02b`).** Run after `03b`, `04` and `05` (below), which showed the bottleneck is the overview prior, not the detector or the policy, so `02b` tries to improve the prior at the same 128×96 altitude. Each change is one experiment, scored out-of-fold against the ≥25 %-overlap target (mean ± std over 5 folds) and, as pre-registered, by what the search gains (mean share found by greedy-distance and greedy-posterior over the three batteries, 985 photos):

| Prior | Within-image AUC | Recall@8 | Search score |
|---|---|---|---|
| ResNet-18, centre labels (`reg_128`, used so far) | 0.819 ± 0.037 | 0.673 ± 0.067 | 0.766 |
| + flip TTA and v2 training recipe | 0.857 ± 0.041 | 0.736 ± 0.077 | 0.805 |
| + overlap25 labels (the search's "found" rule) | 0.866 ± 0.037 | 0.736 ± 0.074 | 0.806 |
| ResNet-34 backbone | 0.869 ± 0.030 | 0.763 ± 0.064 | 0.803 |
| ConvNeXt-Tiny backbone | 0.943 ± 0.024 | 0.876 ± 0.067 | 0.886 |
| **ConvNeXt-Tiny, 3-seed ensemble** (chosen) | **0.948 ± 0.018** | **0.883 ± 0.062** | **0.894** |

The gain comes from the backbone family: ConvNeXt-Tiny adds +0.08 on every fold, while a deeper ResNet adds nothing and matching the labels to the search target changes the search by 0.001. TTA plus the new recipe adds +0.04; three seeds add +0.009 and cut the fold spread of recall@16 by 40 % (0.034 → 0.020). Platt ECE 0.45 → 0.007. With the new prior, greedy search finds far more:

| Strategy (prior v2) | Battery 16 | Battery 24 | Battery 32 |
|---|---|---|---|
| Greedy-overview | 0.845 | 0.900 | 0.915 |
| Greedy-distance | 0.848 | 0.909 | 0.928 |
| Greedy-posterior | 0.843 | 0.909 | 0.928 |
| *Greedy-distance with the old prior* | *0.676* | *0.791* | *0.827* |

This sits above the 0.60–0.75 recall@8 band that fixed the altitude in `02`, so the room left for the RL agent shrinks (oracle ≈ 0.95). Baselines (`04`) are rerun on these episodes (`data/processed/episodes_ov2.npz`) below; the RL agents of `05` are rerun on them too. Full numbers: `results/overview_v2/`.

**Cell detector (`03`).** Out-of-fold on unseen sites, evaluated against the ≥25 %-overlap target (mean ± std over 5 folds):

| Model | AP | Within-image AUC | Recall@8 |
|---|---|---|---|
| Scratch CNN, centre labels | 0.060 ± 0.036 | 0.622 ± 0.134 | 0.301 |
| **ResNet-18, centre labels** (chosen) | **0.745 ± 0.095** | **0.981 ± 0.011** | **0.964** |
| ResNet-18, overlap25 labels | 0.755 ± 0.063 | 0.983 ± 0.006 | 0.967 |
| ResNet-18, soft labels | 0.776 ± 0.105 | 0.988 ± 0.007 | 0.977 |
| ResNet-18, soft + focal loss + hard negatives | 0.764 ± 0.071 | 0.985 ± 0.007 | 0.967 |

ImageNet pretraining is decisive: the scratch CNN barely learns from ~1,500 photos. Soft labels are best on average, but the centre rule lies within one fold-std and is chosen by the pre-registered simplicity rule; focal loss and hard negatives do not help. Once the drone looks at a cell, the detector almost always recognises the person (within-image AUC ≈ 0.98), so the open problem is *where* to look. Many of the most confident "false alarms" are unlabelled bystanders in park scenes, so measured precision is a lower bound. Platt scaling: ECE 0.040 → 0.007.

**Detector generalisation audit (`03b`).** Audits the detector chosen in `03`: at the same class mix, it scores AP 0.987 on its training cells, 0.923 on the early-stopping fold and 0.881 on unseen sites. Early stopping removes the small post-peak drop (≤ 0.016). Most of the train–test gap comes from two folds with new terrain (GOR; BRA/JAS/TRS), so it is site shift, not memorisation. The 5 % false-alarm threshold transfers poorly (1–20 % on new sites); a single threshold on all pooled out-of-fold negatives narrows it to 1–10 % but lowers every rule's CV share by 1–4 points, with strategy gaps unchanged (≤ 0.005; `scripts/threshold_study.py` → `results/threshold/`). Soft labels beat centre labels on 4 of 5 folds (+0.031 AP), not significant with 5 folds.

**Block detector (`03c`, v3 extension C).** Trained for the altitude action of `05d` (see v3 below), with the same nested 5-fold protocol as `03`. A ResNet-18 on 2×2-cell blocks at half resolution (mid altitude), One block scan reaches AP 0.767 (ROC-AUC 0.933, folds 0.730 ± 0.127) against 0.815 (0.955, 0.812 ± 0.098) for the cell detector's best of four low passes, so the scan is coarser but usable. As evidence for the belief map, a block that fires multiplies the odds of a person by 13.7, a silent block by 0.19; Platt ECE 0.024 → 0.007. The worst fold (AP 0.544) is new terrain again (site shift). A find still needs a low visit. Full numbers: `results/block_detector/`.

**Search environment and baselines (`04`, prior v2).** Share of a photo's people found within the battery (985 training-pool photos with people, cross-fitted over folds, CNN detector); the three batteries let the lawnmower sweep 16, 24 and 32 of the 48 cells. In italics: the same rule with the v1 prior of `02`:

| Strategy | Battery 16 | Battery 24 | Battery 32 |
|---|---|---|---|
| Random | 0.141 | 0.253 | 0.290 |
| Lawnmower (what SAR teams fly) | 0.284 | 0.474 | 0.671 |
| Centre-first | 0.287 | 0.468 | 0.525 |
| Greedy-overview | 0.845 | 0.900 | 0.915 |
| **Greedy-distance** | **0.848** | **0.909** | **0.928** |
| Greedy-posterior (belief map) | 0.843 | **0.909** | **0.928** |
| *Greedy-distance, v1 prior* | *0.673* | *0.792* | *0.829* |
| Oracle (knows where people are) | 0.949 | 0.956 | 0.956 |

Using the overview triples what the sweep finds at the tightest battery. Distance-aware rules still win under a battery, but by less than with the v1 prior (+0.003 to +0.013 over greedy-overview, was +0.025 to +0.076): a sharper prior already puts likely cells close together. The belief map adds nothing to a greedy rule. The trained detector costs 0.03–0.04 against a perfect one and brings 1–2 false alarms per photo. The gap to the oracle shrank to 0.100 / 0.047 / 0.028 (v1: 0.28 / 0.16 / 0.13), which is all the room left for the RL agent. Full tables: `results/env_ov2/baselines.json` (v1: `results/env/`).

**RL search agents (`05`).** Folds 1–4 (817 photos with people), mean over 3 seeds, cross-fitted, overview prior v2; the agent is a residual policy that starts as the greedy-posterior rule and learns corrections:

| Strategy | Battery 16 | Battery 24 | Battery 32 |
|---|---|---|---|
| Lawnmower | 0.262 | 0.451 | 0.661 |
| Greedy-distance | 0.834 | 0.900 | **0.921** |
| Greedy-posterior | 0.826 | 0.901 | 0.918 |
| Rollout planner (one-step lookahead) | **0.841** | **0.903** | 0.915 |
| **MaskablePPO** | 0.825 | 0.900 | 0.916 |
| REINFORCE | 0.825 | 0.898 | 0.915 |
| PPO without belief map (E6) | 0.835 | 0.900 | 0.922 |
| PPO without greedy term (pure network) | 0.779 | 0.825 | 0.849 |
| PPO + raw overview pixels (seed 0) | 0.825 | 0.899 | 0.917 |
| Oracle | 0.938 | 0.947 | 0.947 |

PPO beats the lawnmower by 25–56 points but **ties** the best hand-written rules (no difference survives Holm correction); it makes greedy-posterior's choices on about 790 of 817 photos, and REINFORCE does the same. No overfitting (train/held-out gap ≈ 0.005, seed spread ≤ 0.002). Neither the belief map nor the raw overview pixels help; without the greedy term the network falls 0.05–0.08 behind. The v2 prior lifted PPO by 0.16 / 0.12 / 0.09 over the v1 run (0.670 / 0.783 / 0.824, `results/rl/`), so the gains come from perception: with a sharp prior, "likely cells first, nearby first" is within 0.03–0.11 of the oracle, and the residual agents do not find more. Full numbers: `results/rl_ov2/`, figures `figures/rl_ov2/`.

### v3: when does learning pay off?

With a sharp prior, a small 6×8 grid, a short horizon, an additive reward and people who stay put, greedy search is close to optimal, which explains the tie in `05`: the untrained residual agent already matches trained PPO, one-step lookahead gains ≤ 0.007, and the oracle gap is missing information (the prior), not bad decisions. The v3 extensions break these conditions one at a time, on the same frozen perception and the same cross-fitted protocol (tune on fold 0, report folds 1–4 × 3 seeds, paired tests with Holm):

| Notebook | Id | Extension | Status |
|---|---|---|---|
| `03c`, `05d` | C | Altitude action: 48 low visits + 12 cheaper, coarser block scans (`03c` block detector, `05d` agent) | done |
| `05b` | A | Harder worlds: 2×2 photo mosaic (12×16 grid), time-critical reward exp(−b/τ), moving person | done |
| `05c` | B | Planner ladder on the moving-people world from `05b`: found-aware greedy, movement-aware rollout and MCTS, imitation (BC + DAgger) then PPO fine-tuning | done |
| `05e` | E | Uncertainty channel: spread of the `02b` overview ensemble as an extra observation | done |
| `07` | D | Findability: which people are hard to find, and why | done |
| `09` | G | Demo: Gradio app and search animations | done |

**Harder worlds (`05b`, v3 extension A).** Same frozen perception and the same PPO settings as `05`; only the world changes. Score = share of people found (A2: survival-weighted share, a find at battery *b* is worth exp(−*b*/25)). Folds 1–4, PPO = mean of 3 seeds; "best rule" is picked on fold 0; paired tests with Holm over 36 comparisons:

| World | Battery | Lawnmower | Best rule | Rollout | **PPO** | Oracle | PPO − best rule |
|---|---|---|---|---|---|---|---|
| Base (6×8) | 16 / 24 / 32 | 0.262 / 0.451 / 0.661 | 0.841 / 0.903 / 0.915 | (best) | 0.825 / 0.900 / 0.916 | 0.938 / 0.947 / 0.947 | tie |
| A1 mosaic (12×16) | 64 / 96 / 128 | 0.314 / 0.459 / 0.588 | 0.841 / 0.885 / 0.911 | 0.826 / 0.886 / 0.907 | 0.826 / 0.880 / 0.905 | 0.942 | tie |
| A2 time-critical | 16 / 24 / 32 | 0.140 / 0.178 / 0.199 | 0.593 / 0.608 / 0.610 | 0.595 / 0.605 / 0.606 | 0.586 / 0.602 / 0.604 | 0.713 / 0.716 / 0.716 | −0.006 (sig.) |
| A3 moving people (original rules) | 16 / 24 / 32 | 0.239 / 0.399 / 0.541 | 0.627 / 0.659 / 0.674 | 0.538 / 0.542 / 0.537 | 0.689 / 0.740 / 0.754 | 0.963 / 0.987 / 0.989 | +0.063 / +0.081 / +0.080 |
| **A3, rules with found-aware belief** (check) | 16 / 24 / 32 | 0.239 / 0.399 / 0.541 | **0.713 / 0.769 / 0.782** | 0.632 / 0.638 / 0.619 | 0.689 / 0.740 / 0.754 | 0.963 / 0.987 / 0.989 | −0.024 / −0.029 / −0.027 (sig.) |

A bigger area does not make greedy search worse: the oracle gap of the mosaic matches the base world, and PPO ties the best rule. A time-critical reward rewards finding people early, which greedy-distance already does, so PPO is 0.006 behind. **When people move, PPO beats every rule as originally written** (all Holm p < 0.001, wins on 229–268 photos vs. 67–80 losses), mainly by revisiting less (8.3 revisits per episode vs. 13.7 for greedy-posterior and 16.4 for greedy-distance). **A follow-up check explains why:** revisits are allowed, and a cell where the detector fired keeps a high belief (a found person stays there and keeps the detector firing; a false alarm fires again), so greedy-posterior keeps flying back to cells it has already resolved. A firing visit resolves a cell completely (the drone either finds everyone there or sees a false alarm). With a belief that uses this (*found-aware*: a cell where the detector fired returns to the base rate), greedy-posterior reaches 0.713 / 0.769 / 0.782 and **beats PPO** by 0.024–0.029 (Holm p < 0.001). PPO learned part of the fix by itself, but a hand-written rule with the correct belief does better. The one-step rollout planner assumes a static world and stays at 0.62–0.64 even with the fix, so planning *with* the motion model is the open question for `05c`; there PPO trained with the corrected belief beats corrected greedy again (next paragraph). Full numbers: `results/worlds/`, `results/rl_worlds/`, figures `figures/worlds/`.

**Planners vs. learning when people move (`05c`, v3 extension B).** Builds on `05b` (world A3, people move with `move_rate` 0.05) and uses the found-aware belief for every strategy, including PPO's input. Planners: rollout-motion (one-step lookahead with the belief diffused by the walk) and open-loop MCTS in belief space (settings tuned on fold 0: c = 1.0, top 4 cells; 64 / 256 / 1024 simulations). Learning: PPO with `05`'s settings (PPO-FA), a student network distilled from MCTS-256 (behaviour cloning + 2 DAgger rounds) and PPO fine-tuned from that student. Folds 1–4, 817 photos, learned agents = mean of 3 seeds, Holm over 42 paired comparisons:

| Strategy (A3, found-aware) | Battery 16 / 24 / 32 | ms per decision | vs. greedy-posterior |
|---|---|---|---|
| Greedy-posterior (corrected rule) | 0.713 / 0.769 / 0.782 | 0.005 | – |
| Rollout (static world) | 0.632 / 0.638 / 0.619 | 0.2 | −0.08 to −0.16 (sig.) |
| Rollout-motion | 0.719 / 0.773 / 0.783 | 0.3 | tie |
| MCTS-64 / 256 / 1024 | 0.710–0.722 / 0.757–0.759 / 0.766–0.781 | 2.7 / 12.6 / 55.6 | tie |
| PPO-FA | 0.722 / 0.781 / 0.804 | 0.25 | +0.009 / +0.012 / +0.023 (sig.) |
| Distilled from MCTS-256 | 0.713 / 0.760 / 0.778 | 0.16 | tie |
| **Distilled + PPO** | **0.724 / 0.800 / 0.814** | 0.23 | +0.011 (n.s.) / +0.031 / +0.032 (sig.) |
| Oracle | 0.963 / 0.987 / 0.989 | – | – |

Modelling the movement does not help the planners: the belief already spreads with the people, and greedy on that belief is as good as search in belief space (more MCTS simulations even score slightly lower). Learning does help: PPO with the corrected belief revisits less (6.2 vs. 8.0 per episode) and beats corrected greedy at every battery, which revises the `05b` check (there the corrected rule faced a PPO that saw the flawed belief). The distilled student only copies its teacher's level (it agrees with MCTS on ~51 % of decisions, which mostly picks among near-tied cells), but as a warm start it gives the best agent: distilled + PPO has the fewest revisits (4.3) and is 0.002 / 0.018 / 0.010 ahead of PPO-FA, not significant after Holm (best p = 0.11). In the static base world the planners reach the level of the best rule from `05b` and no more. PPO-FA and distilled + PPO are the A3 agents for `06`. Full numbers: `results/planners/`, `results/rl_planners/`, figure `figures/planners/quality_vs_time.png`.

**Uncertainty channel (`05e`, v3 extension E).** The overview prior of `02b` is the mean of three ConvNeXt-Tiny seeds; their disagreement (spread) per cell is tested as a search signal, with the same folds, seeds and PPO settings as `05`:

| Test | Result |
|---|---|
| Information beyond the calibrated mean | log-loss −0.0034 per cell (CI [0.0023, 0.0044]), but within-image AUC 0.947 → 0.943 |
| Spread-aware prior in greedy search | greedy-distance +0.001 (n.s.), greedy-posterior −0.007 |
| Greedy-UCB (look where seeds disagree) | fold 0 picks κ = 0, i.e. plain greedy-posterior |
| PPO + spread plane vs. PPO | 0.827 / 0.901 / 0.917 vs. 0.825 / 0.900 / 0.916, all Holm p = 1 |
| Spread plane set to zero | score changes ≤ 0.0004: the agent ignores it |

The spread says a little about how confident the prior should be, nothing about *which* cell holds a person, so no strategy can use it. Clean negative result; the spread is not carried into `05c`/`05d`. Full numbers: `results/uncertainty/`, `results/rl_ov2/e12_ppo_unc/`, figures `figures/uncertainty/`.

**Altitude action (`05d`, v3 extension C).** The static base world plus 12 block scans: a scan flies to a 2×2 block's centre, costs a hover s plus the flight, finds nobody, and moves the four cells' beliefs by the `03c` block detector's likelihood ratio (exact under cell independence). Pre-registered scan costs s ∈ {0.5, 1, 2} (a scan's hover = half / one / two low hovers); rules tuned on fold 0: scan-greedy (best visit by belief/cost vs. best scan by κ · block mass / scan cost, κ = 0.75 at s ≤ 1, 0.1 at s = 2) and scan-first (k = 1); PPO-scan = `05`'s residual PPO with 60 actions, block logits starting at the tuned rule. Folds 1–4, share found at batteries 16 / 24 / 32, Holm over 66 comparisons:

| Strategy | s = 0.5 | s = 1 | s = 2 | Scans per episode (s = 0.5 / 1 / 2) |
|---|---|---|---|---|
| greedy-posterior (no scans) | 0.826 / 0.901 / 0.918 | same | same | 0 |
| scan-greedy | 0.781 / 0.866 / 0.901 | 0.779 / 0.857 / 0.890 | = greedy | 8.2 / 7.0 / 0 |
| scan-first (1 scan) | 0.817 / 0.902 / 0.919 | 0.814 / 0.900 / 0.919 | 0.802 / 0.895 / 0.918 | 1 |
| PPO-scan | 0.806 / 0.879 / 0.913 | 0.812 / 0.879 / 0.905 | 0.825 / 0.899 / 0.916 | 6.3 / 3.4 / 0 |

A scan is informative (one scan: block AP 0.753 vs. 0.610 for the prior's block mass), yet no strategy with scans beats greedy-posterior at any cost or battery. PPO-scan beats its own base rule by 0.012–0.034 (Holm p < 0.001) by scanning less and later, but still trails greedy at batteries 16 / 24 for s ≤ 1, and at s = 2 it learns not to scan at all. The fold-0 choice of heavy scanning (+0.008 to +0.016 on that near-ceiling fold) did not transfer, a lesson about tuning on an easy fold. With a prior this sharp, a scan seldom changes which cells get visited. Full numbers: `results/altitude/`, `results/rl_altitude/`, figures `figures/altitude/`.

**Final test (`06`, the locked test set, opened once on 19 Nov 2026).** Every model frozen; agents retrained on all five pool folds with the settings chosen in `05`, `05c` and `05d` (3 seeds each); 101 test photos (337 people, 12 sites), of which 26 are in the de-duplicated clean subset. The frozen models carry over: overview within-image AUC 0.952 clean / 0.973 full (CV 0.947), cell detector AP 0.795 / 0.861 (CV 0.745), block detector AP 0.879 / 0.895 (CV 0.767). The test photos are easier for the prior than the pool (recall@8 0.929 vs. 0.877 on the full set), so absolute shares are higher than in CV; the comparisons between strategies on the same photos are the result. Share found at batteries 16 / 24 / 32:

| Strategy | Clean test (26 photos) | Full test (101 photos) |
|---|---|---|
| Lawnmower | 0.363 / 0.569 / 0.785 | 0.202 / 0.431 / 0.667 |
| Greedy-distance | **0.836** / 0.890 / 0.897 | **0.923 / 0.956 / 0.957** |
| Greedy-posterior | 0.823 / 0.880 / **0.898** | 0.908 / 0.937 / 0.944 |
| Rollout | 0.823 / **0.895 / 0.898** | **0.923** / 0.953 / 0.947 |
| **PPO** | 0.815 / 0.880 / 0.897 | 0.907 / 0.938 / 0.944 |
| Oracle (perfect search) | 0.909 / 0.917 / 0.917 | 0.960 / 0.964 / 0.964 |
| A3 (people move): greedy-posterior | 0.713 / 0.771 / 0.776 | 0.804 / 0.844 / 0.856 |
| A3: **PPO-FA** | **0.734 / 0.786 / 0.811** | 0.816 / **0.867 / 0.886** |
| A3: distilled + PPO | 0.732 / 0.760 / 0.801 | **0.823** / 0.837 / 0.868 |
| Altitude (s = 0.5): PPO-scan | 0.804 / 0.866 / 0.875 | 0.898 / 0.945 / 0.950 |

Every cross-validated comparison keeps its sign. PPO beats the lawnmower by 0.28–0.71 (Holm p < 0.0001) and ties the greedy rules (it equals greedy-posterior on 97–98 of 101 photos; greedy-distance is 0.013–0.018 ahead, not significant). The detector costs 0.014–0.035 against a perfect one. In the moving-people world PPO-FA beats greedy by +0.012 / +0.023 / +0.030 (confidence interval above 0 at batteries 24 / 32), the same direction as `05c`, but with 101 photos and Holm over 33 comparisons it is not significant (best p = 0.17); distilled + PPO is not better than PPO-FA. Scans again never beat plain greedy. Deviation: the test prior averages 7 of the 15 overview fold models of `02b` (the other 8 checkpoints were never saved to Drive). Notebook `02c` retrained the 8; they reproduce the original out-of-fold predictions bit for bit. Re-running the test with all 15 (`scripts/test_full_prior.py`, `results/test/full_prior/`) moves PPO by at most 0.008 and every strategy by at most 0.026, all 95 % CIs of the change include 0, and PPO still ties greedy-posterior; the locked numbers above stay as reported. Full numbers: `results/test/`, figures `figures/test/`.

**Findability (`07`, v3 extension D).** Combines the overview prior of `02b`, the detector of `03` and the search routes of `04` and `05`. SAM box-prompted masks for all 2,892 people in the training pool, with size, colour contrast (ΔE), brightness contrast, local clutter and group size, related to three outcomes: in the overview's top 8 (0.812 of people), detector fires when visited (0.968), found by the search (greedy-distance 0.894, PPO 0.878, lawnmower 0.483). Of the 307 people greedy search misses, **77 % are search misses** (the prior ranks their cell 18th on median vs. 2nd for found people) and only 23 % are detector misses. Pooled odds ratios: the detector finds larger people (OR 2.36 per log-area unit), people in groups (2.28) and higher-contrast people (ΔE 1.39), and struggles in clutter (0.71). But these effects do not transfer across sites: a site-grouped logistic model predicts every outcome at chance (AUC 0.42–0.53), so person features are not used as a search input. Hardest sites: TRS (found 0.73) and ZRI (crowds the prior misses). Full numbers: `results/findability/`, figures `figures/findability/`.

**Demo (`09`, v3 extension G).** Search animations on full-resolution photos, battery 24: lawnmower, greedy-posterior and the learned agent side by side, on 3 test photos per world (the final agents of `06`) and 2 pool photos per world (held-out fold agents); "best" and "typical" picks are fixed rules and named in every file. They show the measured results on single photos: in the static world PPO and greedy find the same people on the same routes while the lawnmower finds 0/3; with moving people, on `test_MOB_0002` the learned agent follows a person who walks away (3/3 vs. 2/3 for greedy); with the altitude action the scans spend battery without finding more. Report strips (steps 0 / 6 / 12 / last) and stills: `figures/gifs/*.png` (GIFs regenerate with `scripts/make_gifs.py`). Interactive app `demo/app.py` (Gradio): *Watch* the strategies on any photo, or *Play* the search yourself and compare with greedy and the agent on the same photo.

**External validation on SARD (`08`).** Zero-shot: no model, threshold or agent is retrained or re-tuned. SARD (Sambolek & Ivasic-Kos 2021, CC BY 4.0) is 35 minutes of drone video of actors in grass, quarries, roads and forest shade: 1,981 labelled frames, 5,669 people. Two framings: **native** (each frame centre-cropped to 4:3 is one search area; people are 0.31 of a cell side vs. 0.12 in HERIDAL) and **mosaic** (2×2 frames from different video blocks, 0.16 of a cell side). Consecutive frames are near-duplicates, so intervals are cluster bootstraps over 84 blocks of 25 frames.

| | HERIDAL CV | SARD native | SARD mosaic |
|---|---|---|---|
| Overview within-image AUC | 0.947 | **0.944** | 0.863 |
| Detector ROC-AUC / AP | 0.970 / 0.754 | 0.892 / 0.555 | 0.868 / 0.735 |
| Detector recall at frozen threshold (false alarms) | 0.94 (0.07) | **0.49** (0.02) | **0.58** (0.04) |
| Lawnmower, battery 16 / 24 / 32 | 0.262 / 0.451 / 0.661 | 0.233 / 0.350 / 0.428 | 0.295 / 0.344 / 0.492 |
| Greedy-posterior | 0.826 / 0.901 / 0.918 | 0.457 / 0.483 / 0.486 | 0.463 / 0.569 / 0.602 |
| PPO (final agents, 3 seeds) | 0.825 / 0.900 / 0.916 | 0.458 / 0.482 / 0.486 | 0.464 / 0.569 / 0.602 |
| Greedy-distance | 0.834 / 0.900 / 0.921 | 0.474 / 0.487 / 0.489 | 0.513 / 0.610 / 0.629 |
| Oracle route (same detector) | 0.938 / 0.947 / 0.947 | 0.492 | 0.653 / 0.663 / 0.663 |

Every comparison keeps its sign: the lawnmower is 0.06–0.23 behind greedy-posterior (all intervals exclude 0), PPO minus greedy-posterior is at most 0.001 in size with every 95 % interval inside ±0.01, and greedy-distance / rollout are slightly ahead (more so on mosaics, where the prior is weaker). The absolute drop is the detector: on native frames even the oracle route finds only 0.49, while greedy-posterior with a perfect detector finds 0.85 / 0.94 / 0.96. **Not overfitting:** the models keep their accuracy on HERIDAL's unseen sites and locked test set, the prior transfers, and the policy (which acts like greedy) adds no error of its own; what fails is the transfer of one detector threshold to another camera, altitude and kind of person (people lying or sitting, seen closer). Full numbers: `results/sard/`, figure `figures/sard/sard_search.png`.

**Adapting to SARD with a few labels (`08b`, `scripts/sard_adapt.py`).** The zero-shot rule is lifted on purpose here, to test the diagnosis above. SARD's 84 native blocks are split once, in video order (`results/sard/adapt/split.json`): **31 train** blocks (730 frames), **11 calib** blocks (258 frames) and **42 test** blocks (993 frames), so near-duplicate frames never cross the split. Three detectors, same frozen prior and agents, judged on the test blocks only:
- **zero-shot**: HERIDAL threshold and calibration (as in `08`);
- **recal** (fixes A + B): threshold at 5 % false alarms and Platt scaling re-fitted on the calib blocks; the network is unchanged;
- **fine-tune** (fix C, notebook `08b` on a Colab T4, ~1.5 h): each of the 5 HERIDAL detector folds is fine-tuned on the train blocks (lower learning rates 3e-5 / 3e-4, balanced sampling, early stopping on calib AP after 6–8 epochs; calib AP 0.54–0.65 → 0.87–0.89 per fold), then threshold + Platt re-fitted on calib.

| Test blocks (993 frames) | Zero-shot | Recal | Fine-tune |
|---|---|---|---|
| Detector AP / ROC-AUC | 0.546 / 0.889 | 0.546 / 0.889 | **0.916 / 0.989** |
| Recall (false alarms) | 0.48 (0.02) | 0.65 (0.06) | **0.95** (0.05) |
| Lawnmower, battery 16 / 24 / 32 | 0.235 / 0.348 / 0.419 | 0.300 / 0.451 / 0.563 | 0.394 / 0.646 / 0.812 |
| Greedy-posterior | 0.448 / 0.467 / 0.468 | 0.597 / 0.631 / 0.640 | 0.850 / 0.929 / 0.947 |
| PPO (final agents, 3 seeds) | 0.448 / 0.466 / 0.469 | 0.595 / 0.632 / 0.639 | **0.850 / 0.929 / 0.947** |
| Greedy-distance | 0.458 / 0.468 / 0.471 | 0.616 / 0.640 / 0.646 | 0.883 / 0.931 / 0.950 |
| Oracle route (same detector) | 0.474 | 0.653 | 0.978 |

Gain over zero-shot for PPO at battery 32: recal +0.17 (95 % block-bootstrap CI 0.13–0.21), fine-tune **+0.48** (0.39–0.56). Recalibration moves the operating point but not the ranking (AP unchanged); fine-tuning learns SARD's people (lying, sitting, seen closer), so AP jumps and nearly the whole gap to HERIDAL closes without retraining the planner. With a near-perfect detector the ranking of strategies is the HERIDAL one again: PPO = greedy-posterior, greedy-distance slightly ahead, the lawnmower far behind at small batteries. Full numbers: `results/sard/adapt/` (`summary.json`, `perception.csv`, `search_table.csv`, `finetune_history.json`).

## Web application

`webapp/` is a FastAPI app: replay the recorded searches on the 101 locked test photos (static, moving-people and altitude worlds) on side-by-side mission maps with the measured numbers next to them (people found vs. battery against the test-set mean, scoreboard, per-photo model quality, drone-camera crops; 3D view optional), analyse a sample test photo or upload your own and watch the overview model, the detector and the agent work on it, or search a photo yourself and compare with the rule and the agent. It is an optional extra on top of the project. Run `bash scripts/demo.sh` (or `uvicorn webapp.main:app --port 8001`) from the repository root; it works offline; details, weights and deployment in [`webapp/README.md`](webapp/README.md).

## Notebooks

All notebooks run on Google Colab (T4) and are committed **with their outputs**, so results can be read without rerunning.

Numbers follow the pipeline, not the order in which the notebooks ran: `00`–`01` setup and data, `02` overview prior, `03` cell and block detectors, `04` search environment and rules, `05` RL agents, `06` the locked test, `07` error analysis, `08` the second dataset (SARD), `09` the demo. A letter marks a follow-up within the same stage (for example `02b`, the better prior, ran after `05` had shown that the prior is the bottleneck; `02c` retrained its lost checkpoints after the test).

| Notebook | Content | Status |
|---|---|---|
| [`00_colab_setup`](notebooks/00_colab_setup.ipynb) | Reproducible environment, dataset download and integrity check | executed |
| [`01_data_cleaning_preprocessing`](notebooks/01_data_cleaning_preprocessing.ipynb) | Audit, cleaning, EDA, cell-label rules, near-duplicates, test contamination, site-grouped folds, overviews, patches, augmentation | executed |
| [`02_overview_model`](notebooks/02_overview_model.ipynb) | Nested 5-fold overview model, regularisation, size choice, calibration, learning curve, Grad-CAM | executed |
| [`02b_overview_v2`](notebooks/02b_overview_v2.ipynb) | Overview prior v2: overlap25 labels, ResNet-34, ConvNeXt-Tiny, flip TTA, seed ensemble, judged by search gain; writes the v2 episodes | executed |
| [`02c_overview_checkpoints`](notebooks/02c_overview_checkpoints.ipynb) | Retrains the 8 lost overview fold models with the original seeds; they match the original out-of-fold predictions bit for bit. `scripts/test_full_prior.py` then re-runs the locked test on all 15: PPO moves ≤ 0.008 | executed (Colab T4) |
| [`03_cell_detector`](notebooks/03_cell_detector.ipynb) | ResNet-18 vs. scratch CNN, label rules, focal loss + hard negatives, out-of-fold scores | executed |
| [`03b_detector_overfitting`](notebooks/03b_detector_overfitting.ipynb) | Generalisation audit of 03: train vs. early-stopping vs. held-out AP at equal class mix, threshold transfer, per-site AP, paired variant comparison | executed |
| [`03c_block_detector`](notebooks/03c_block_detector.ipynb) | v3: mid-altitude detector on 2×2-cell blocks (for the altitude action): block AP 0.767 vs. 0.815 for four low passes, LR 13.7 fire / 0.19 silent | executed |
| [`03d_yolo_detector`](notebooks/03d_yolo_detector.ipynb) | Tiled YOLO11-s person detector, box AP50, cell scores in the detector format (extension). Outer fold 0 only, run after the test set (exploratory): cell AP 0.79 vs. 0.83 for the ResNet-18 on that fold, same within-image AUC (0.995 vs. 0.993), box AP50 0.66, so the ResNet-18 stays the detector | executed (fold 0) |
| [`04_environment_baselines`](notebooks/04_environment_baselines.ipynb) | Gymnasium search environment (battery + return-home mask, belief map), 3 battery levels, 7 cross-fitted baselines, CNN vs. oracle detector, battery vs. visit budget | executed |
| [`05_rl_training`](notebooks/05_rl_training.ipynb) | Residual MaskablePPO and REINFORCE, rollout planner, fold-0 tuning, cross-fitted folds 1–4 × 3 seeds, belief-map, greedy-term and raw-pixel ablations, paired tests, behaviour (overview prior v2; v1 run in `archive/prior_v1/`) | executed |
| [`05b_harder_worlds`](notebooks/05b_harder_worlds.ipynb) | v3: when does learning pay off? Photo mosaic 12×16, time-critical reward, moving people; rules vs. PPO vs. oracle per world: PPO ties in the mosaic, is 0.006 behind under time pressure, beats the original rules by 0.06–0.08 when people move but loses to a rule with a corrected (found-aware) belief | executed (local) |
| [`05c_planners`](notebooks/05c_planners.ipynb) | v3: moving-people world with a found-aware belief: greedy, movement-aware rollout and MCTS, PPO, imitation (BC + DAgger) + PPO fine-tuning, quality vs. decision time | done |
| [`05d_altitude`](notebooks/05d_altitude.ipynb) | v3: altitude action: 12 block scans (`03c` block detector) beside the 48 low visits; scan rules vs. PPO over a pre-registered scan-cost sweep | done |
| [`05e_uncertainty`](notebooks/05e_uncertainty.ipynb) | v3: overview-ensemble spread as a search signal: information test, greedy-UCB, PPO + spread plane: small calibration information, no ranking information; greedy-UCB picks κ = 0, PPO + spread ties PPO | executed (local) |
| [`06_final_test`](notebooks/06_final_test.ipynb) | One-time evaluation on the locked test set (clean 26 + full 101 photos): frozen models carry over, PPO ties greedy and beats the lawnmower, A3 gain same direction but n.s., scans no gain | executed once (19 Nov) |
| [`07_findability`](notebooks/07_findability.ipynb) | v3: which people are hard to find? SAM masks, contrast, clutter, size vs. prior, detector and search: 77% of misses are search misses (prior), person features do not transfer across sites | executed |
| [`08_sard_validation`](notebooks/08_sard_validation.ipynb) | Zero-shot external validation on SARD (second dataset): frozen perception and agents, native and mosaic framings, block bootstrap; same strategy ranking, PPO = greedy, detector recall halves | executed (local) |
| [`08b_sard_finetune`](notebooks/08b_sard_finetune.ipynb) | Few-label adaptation on SARD: the 5 detector folds fine-tuned on 31 SARD blocks (early stopping on 11 calib blocks), cells re-scored; with `scripts/sard_adapt.py` (recal vs. fine-tune, 42 test blocks): AP 0.55 → 0.92, PPO share 0.47 → 0.95 | executed (Colab T4) |
| [`09_demo`](notebooks/09_demo.ipynb) | Search animations (GIFs + report strips) on test and pool photos, Gradio app (`demo/app.py`): watch three strategies side by side, or search a photo yourself | executed (Colab, full photos) |

## Evaluation protocol in one paragraph

The HERIDAL test photos are a lockbox, opened once by `06_final_test`; the de-duplicated subset is the primary test. All model selection uses **site-grouped 5-fold cross-validation** (`data/processed/folds.json`): whole survey sites go to one fold, so every validation score is on sites the model never saw. Training is nested: for outer fold *k*, fold *k*+1 is used for early stopping and the other three folds for fitting; Platt calibration is cross-fitted on the other folds' out-of-fold scores. Out-of-fold scores over all 1,546 training photos are the main evidence and the inputs to the search environment. Every training run is logged to `results/runs.csv`. Numbers are reported as mean ± std over folds and seeds, with cluster-bootstrap confidence intervals over photos.

## Reproduce

**Check the results in ~5 minutes (CPU, no dataset, no GPU, no Drive):**
```bash
pip install -r requirements.txt
python scripts/reproduce.py                     # tables + rules + agents + analyses
python scripts/reproduce.py weights             # fetch the 342 weight files (2.27 GB) from Hugging Face, verify SHA-256
```
| Stage | What it checks | Result | Time |
|---|---|---|---|
| `tables` | rebuilds the report's search table (Table 2) from the committed episode logs, compares with `report.tex` | 90/90 numbers | 10 s |
| `rules` | re-simulates lawnmower, greedy, rollout and oracle (static + moving world, CV + test) from the episode files | 54/54 numbers | 25 s |
| `agents` | loads all 69 saved agents behind Table 2 (PPO, REINFORCE, PPO-FA, distilled + PPO; all folds and seeds) and replays their evaluation | 69/69 identical, episode by episode | 45 s |
| `analyses` | re-runs equivalence, greedy agreement, motion sweep, threshold study, test intervals, report figures | 6/6 tables identical | 2.5 min |

Weights live in the Hugging Face model repo [`xhoja/drone-sar-weights`](https://huggingface.co/xhoja/drone-sar-weights) (private for now; `hf auth login` with access needed), mirrored to their repo paths; `weights/MANIFEST.sha256` lists every file. The overview prior is a 15-model ensemble. 8 checkpoints were lost (`ov25_cnx_s1` folds 2–4, `ov25_cnx_s2` folds 0–4) and retrained in notebook `02c`, which reproduces their out-of-fold predictions exactly (all 15, and the SARD fine-tuned detector, are in the model repo); the locked test prior still averages the 7 original models (see the robustness check above). Retraining and perception scoring need the HERIDAL photos (below).

**SARD external validation (`08`):** the notebook runs in seconds from the committed episode files (`data/processed/sard_*.npz`) and `results/sard/`. To redo it from the photos (download SARD from Zenodo, DOI 10.21227/ahxm-k331, into `data/raw/sard/SARD/`; weights as above):
```bash
python scripts/sard_eval.py score  --framing native --device mps   # ~25 min on an M-series GPU (cpu works, ~10x slower)
python scripts/sard_eval.py score  --framing mosaic --device mps   # ~12 min
python scripts/sard_eval.py search --framing native                # rules + 3 PPO seeds + oracle, ~3 min
python scripts/sard_eval.py search --framing mosaic
python scripts/sard_eval.py summarize                              # block-bootstrap intervals, ~35 min
```
**SARD adaptation (`08b`):** the fine-tuned logits are committed (`results/sard/adapt/finetune_logits.npz`), so the search part runs locally in a few minutes:
```bash
python scripts/sard_adapt.py search --variant zero_shot   # ~1.5 min each
python scripts/sard_adapt.py search --variant recal
python scripts/sard_adapt.py search --variant finetune
python scripts/sard_adapt.py summarize                    # perception table, search table, block-bootstrap gains
```
Re-running the fine-tuning itself needs Colab (`08b`, T4, ~1.5 h; SARD zip and fold checkpoints cached on Drive).

**Colab:** open a notebook from the GitHub tab (*File → Open notebook → GitHub*) and *Run all*. One-time prerequisites (read-only GitHub token as the Colab secret `GH_TOKEN`) are described at the top of `00_colab_setup`. The HERIDAL zip is cached on Google Drive.

**Local (CPU):**
```bash
pip install -r requirements.txt
python scripts/download_data.py                 # 8.3 GB, resumable, md5-checked
python scripts/make_folds.py                    # rebuilds data/processed/folds.json
python scripts/eda.py
python scripts/build_overviews.py --size 128 96
python scripts/build_patches.py
python scripts/test_overlap.py                  # train/test duplicate check
python scripts/train_overview.py --help         # GPU recommended
python scripts/train_detector.py --help
pytest
```

## Repository layout

```
src/sar/        data.py (parsing, labels, folds, overviews, patches) · overview.py · detector.py · yolo.py
                env.py (search environment, any grid, belief map, time-critical reward, moving people)
                baselines.py · planners.py (movement-aware rollout, MCTS) · distill.py (BC + DAgger) · rl.py · rl_eval.py
                worlds.py (photo mosaics) · metrics.py · registry.py · recover.py
scripts/        download_data · make_folds · make_splits · eda · build_overviews · build_patches · build_blocks
                test_overlap · train_overview · predict_overview_oof · build_uncertainty · train_detector
                detector_overfit · equivalence (TOST) · test_ci (bootstrap) · threshold_study (pooled threshold) · train_yolo · build_episodes · run_baselines · train_rl · run_planners · distill · findability_features
                score_test (lockbox scoring) · reproduce (one-command check of every search result) · sard_eval (SARD external validation) · sard_adapt (SARD recal / fine-tune comparison)
notebooks/      executed notebooks, one per stage
data/processed/ folds.json, splits.json, test_clean.json, episodes.npz, episodes_ov2.npz (committed); overviews, patches, cells.csv (regenerable)
results/        metrics JSON/CSV per stage and runs.csv     figures/   generated figures per stage
weights/        MANIFEST.sha256 + Hugging Face model card
tests/          pytest suite                   archive/   superseded week-1 versions (see archive/README.md)
```

## Dataset

HERIDAL, keras-retinanet PASCAL VOC copy on Zenodo (<https://zenodo.org/records/5662351>, CC BY 3.0). Cite:

> D. Božić-Štulić, Ž. Marušić, S. Gotovac. Deep Learning Approach in Aerial Imagery for Supporting Land Search and Rescue Missions. *International Journal of Computer Vision*, 127(9):1256–1278, 2019. https://doi.org/10.1007/s11263-019-01177-1

SARD (external validation only), Zenodo, DOI 10.21227/ahxm-k331, CC BY 4.0. Cite:

> S. Sambolek, M. Ivasic-Kos. Automatic Person Detection in Search and Rescue Operations Using Deep CNN Detectors. *IEEE Access*, 9:37905–37922, 2021.
