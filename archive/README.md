# Archive

Earlier versions kept for the record. Nothing here is used by the current pipeline; the current
notebooks, scripts and results live in `notebooks/`, `scripts/`, `results/` and `figures/`.

## week1/ (2–3 Nov 2026): overview gate and resolution sweep

| Path | What it was | Superseded by |
|---|---|---|
| `notebooks/week1_overview_gate.ipynb` | First go/no-go gate: overview-only ResNet-18, block split, 256×192 and 512×384 (executed) | `notebooks/02_overview_model` |
| `notebooks/week1_overview_sweep.ipynb` | Overview-resolution sweep 128–512 px, block vs. site-held-out split (executed) | `notebooks/02_overview_model` (5-fold CV, early stopping) |
| `scripts/gate_overview.py`, `scripts/plot_gate_sweep.py` | Training/plotting scripts for the two notebooks above | `src/sar/overview.py` |
| `results/gate/`, `results/gate_sweep/` | Per-run JSON results (single seed, single split, no early stopping) | `results/overview/` |
| `results/environment/colab_2026-11-03.txt` | First Colab environment record | Version printout in `notebooks/00_colab_setup` |
| `figures/sweep.png` | Sweep figure: AUC and top-8 recall vs. overview size | `figures/overview/` |

Key outcomes carried forward (see PLAN.md §0): the gate passed (val AUC 0.86–0.97), the overview was
too informative at 512×384, 128×96 was chosen provisionally, and the block split was 0.05–0.10 AUC
optimistic compared with held-out sites, which led to site-grouped 5-fold cross-validation.
Paths inside these notebooks refer to the repository layout at the time they ran.

## prior_v1/ (5–9 Nov 2026): runs with the ResNet-18 overview prior of notebook 02

| Path | What it was | Superseded by |
|---|---|---|
| `notebooks/05_environment_baselines_prior_v1.ipynb` | Environment and baselines on `episodes.npz` (prior `reg_128`, executed on Colab) | `notebooks/04_environment_baselines` with `PRIOR = "ov2"` (prior from notebook 02b) |

Results of these runs stay where they were written (`results/env/`, `figures/env/`), next to the v2 results in `results/env_ov2/`, `figures/env_ov2/`.
