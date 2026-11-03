"""Search-relevant metrics and honest uncertainty.

Scores and labels are per-cell arrays shaped (N_images, rows, cols).
- within_image_auc: AUC computed inside each image, then averaged. This is what a search needs:
  ranking cells *within* a photo. Pooled AUC also rewards telling photos with people from empty ones.
- recall_at_k: per-image share of people found in the k top-scored cells, averaged over images
  with people, so crowd photos (ZRI) do not dominate. found_at_k is the people-weighted version.
- ece: expected calibration error of probabilities.
- cluster_bootstrap_ci: CI resampling whole images (people in one photo are not independent).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _flat(a: np.ndarray) -> np.ndarray:
    return a.reshape(len(a), -1)


def pooled_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(roc_auc_score((labels > 0).ravel(), scores.ravel()))


def per_image_auc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """AUC per image; NaN where an image has no positive or no negative cell."""
    s, y = _flat(scores), _flat(labels) > 0
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        if 0 < y[i].sum() < y.shape[1]:
            out[i] = roc_auc_score(y[i], s[i])
    return out


def within_image_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(np.nanmean(per_image_auc(scores, labels)))


def per_image_recall_at_k(scores: np.ndarray, counts: np.ndarray, k: int) -> np.ndarray:
    """Share of each image's people inside its k top-scored cells; NaN for images without people."""
    s, c = _flat(scores), _flat(counts).astype(np.float64)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    found = np.take_along_axis(c, top, axis=1).sum(axis=1)
    total = c.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, found / total, np.nan)


def recall_at_k(scores: np.ndarray, counts: np.ndarray, k: int) -> float:
    return float(np.nanmean(per_image_recall_at_k(scores, counts, k)))


def found_at_k(scores: np.ndarray, counts: np.ndarray, k: int) -> float:
    """People-weighted: total found / total people (dominated by crowded images)."""
    s, c = _flat(scores), _flat(counts).astype(np.float64)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return float(np.take_along_axis(c, top, axis=1).sum() / max(c.sum(), 1e-9))


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    p, y = probs.ravel(), (labels > 0).ravel().astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def cluster_bootstrap_ci(per_image: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and (1-alpha) CI of a per-image metric, resampling images with replacement (NaNs dropped)."""
    v = np.asarray(per_image, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def search_metrics(scores: np.ndarray, counts: np.ndarray, budgets=(8, 12, 16)) -> dict:
    """The standard bundle every model reports."""
    out = {
        "pooled_auc": pooled_auc(scores, counts),
        "within_image_auc": within_image_auc(scores, counts),
    }
    for k in budgets:
        out[f"recall_at_{k}"] = recall_at_k(scores, counts, k)
        out[f"found_at_{k}"] = found_at_k(scores, counts, k)
    return out
