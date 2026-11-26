---
license: other
license_name: research-only
tags:
  - reinforcement-learning
  - search-and-rescue
  - drones
  - pytorch
  - stable-baselines3
---

# Can a Drone Learn Where to Look? Model weights

Weights for the MSc Deep Learning & Reinforcement Learning project on drone search-and-rescue
(HERIDAL photos, 8×6 cell grid). Code: GitHub `xhoja/drone-sar-rl`.

The folder layout mirrors the code repository, so a download drops every file where the code
expects it:

| Path | What | Files |
|---|---|---|
| `webapp/models/detector/fold{0..4}.pt` | Cell detector, ResNet-18, one per outer fold | 5 |
| `webapp/models/overview/ov25_cnx/fold{0..4}.pt` | Overview prior, ConvNeXt-T, seed 0 | 5 |
| `webapp/models/overview/ov25_cnx_s1/fold{0,1}.pt` | Overview prior, ConvNeXt-T, seed 1 | 2 |
| `results/**/model.zip` | Search agents (MaskablePPO, Stable-Baselines3), one per fold × seed | 270 |
| `results/**/model.pt` | REINFORCE agents and distilled policies (PyTorch state dicts) | 47 |

`MANIFEST.sha256` lists the SHA-256 checksum, size and path of every file.

**Missing checkpoints.** The overview prior is a 15-model ensemble (3 seeds × 5 folds). Eight
checkpoints were not saved: `ov25_cnx_s1` folds 2–4 and `ov25_cnx_s2` folds 0–4. Their
out-of-fold predictions are in the repository's episode files, so cross-validation results are
unaffected. Only the test-set prior averages the 7 saved models (in CV a single seed was
0.009 AUC worse than the ensemble).

## Checking the results

```bash
git clone https://github.com/xhoja/drone-sar-rl && cd drone-sar-rl
pip install -r requirements.txt
python scripts/reproduce.py weights      # download + verify checksums (~1.2 GB)
python scripts/reproduce.py              # tables, rules, agents, analyses (~5 min, CPU)
```

`reproduce.py` rebuilds the report's search table from the logged episodes (90 numbers),
re-simulates the hand-written strategies (54 numbers), replays all 69 saved agents behind the
table episode by episode, and re-runs the statistics scripts. No GPU, no Google Drive and no
dataset are needed. Retraining the models needs the HERIDAL photos and the notebooks.

Trained on HERIDAL (University of Split). Use for research and teaching only.
