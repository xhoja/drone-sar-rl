import numpy as np
import pytest

from sar.data import Annotation, cell_coverage, cell_labels, crop_cells, dhash, hamming_matrix, make_site_folds
from sar.metrics import (cluster_bootstrap_ci, ece, found_at_k, per_image_recall_at_k, pooled_auc, recall_at_k,
                         within_image_auc)
from sar.registry import log_run


def test_cell_coverage_and_rules_border_person():
    # box straddles the column border at x=500: 60% left, 40% right
    boxes = np.array([[470, 100, 520, 150]])
    cov = cell_coverage(boxes)
    assert cov.shape == (1, 6, 8)
    assert cov[0, 0, 0] == pytest.approx(0.6) and cov[0, 0, 1] == pytest.approx(0.4)
    assert cov.sum() == pytest.approx(1.0)
    assert cell_labels(boxes, "centre")[0, 0] == 1 and cell_labels(boxes, "centre")[0, 1] == 0
    o = cell_labels(boxes, "overlap25")
    assert o[0, 0] == 1 and o[0, 1] == 1  # both cells hold >= 25%
    s = cell_labels(boxes, "soft")
    assert s[0, 0] == pytest.approx(0.6) and s[0, 1] == pytest.approx(0.4)


def test_cell_labels_edge_box_and_empty():
    boxes = np.array([[3950, 2950, 4000, 3000]])
    assert cell_labels(boxes, "overlap25")[5, 7] == 1
    assert cell_labels(np.zeros((0, 4)), "soft").sum() == 0
    with pytest.raises(ValueError):
        cell_labels(boxes, "nope")


def _ann(site, n):
    return [Annotation(f"train_{site}_{1000 + i:04d}", "train", 4000, 3000, np.zeros((0, 4), np.int32)) for i in range(n)]


def test_site_folds_keep_sites_whole_and_balance():
    anns = _ann("A", 100) + _ann("B", 60) + _ann("C", 50) + _ann("D", 40) + _ann("E", 30) + _ann("F", 20)
    f = make_site_folds(anns, k=3)
    assert set(f) == set("ABCDEF") and set(f.values()) <= {0, 1, 2}
    loads = [sum(1 for a in anns if f[a.site] == k) for k in range(3)]
    assert max(loads) - min(loads) <= 30
    assert make_site_folds(anns, k=3) == f  # deterministic


def test_dhash_and_hamming():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + 10, 0, 255).astype(np.uint8)  # brighter copy
    c = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    h = np.stack([dhash(a), dhash(b), dhash(c)])
    d = hamming_matrix(h)
    assert d[0, 0] == 0 and d[0, 1] <= 6 and d[0, 2] > 15


def test_crop_cells_order(tmp_path):
    from PIL import Image

    img = np.zeros((3000, 4000, 3), np.uint8)
    img[0:500, 500:1000] = 255  # cell row 0, col 1
    Image.fromarray(img).save(tmp_path / "x.jpg", quality=95)
    cells = crop_cells(tmp_path / "x.jpg", out_size=32)
    assert cells.shape == (48, 32, 32, 3)
    assert cells[1].mean() > 200 and cells[0].mean() < 30 and cells[8].mean() < 30


def test_metrics_perfect_and_weighting():
    counts = np.zeros((2, 6, 8))
    counts[0, 0, 0] = 1
    counts[1, 5, 7] = 10  # crowd image
    perfect = counts.copy()
    assert pooled_auc(perfect, counts) == 1.0 and within_image_auc(perfect, counts) == 1.0
    bad = np.zeros_like(counts)
    bad[1, 5, 7] = 1  # finds the crowd, misses image 0 (ties broken by index -> cell 0 found anyway at k>=1)
    bad[0, 0, 0] = -1
    assert recall_at_k(bad, counts, 1) == pytest.approx(0.5)  # per image: 0 and 1
    assert found_at_k(bad, counts, 1) == pytest.approx(10 / 11)  # people-weighted hides the miss
    assert np.isnan(per_image_recall_at_k(bad, np.zeros_like(counts), 1)).all()


def test_ece_and_bootstrap():
    y = np.array([0, 1] * 50)
    assert ece(y.astype(float), y) == pytest.approx(0.0)
    assert ece(np.full(100, 0.9), y) == pytest.approx(0.4)
    m, lo, hi = cluster_bootstrap_ci(np.r_[np.ones(50), np.zeros(50), [np.nan]])
    assert m == 0.5 and lo < 0.5 < hi


def test_registry_adds_columns(tmp_path):
    p = tmp_path / "runs.csv"
    log_run({"model": "a", "val": 0.5}, p)
    log_run({"model": "b", "val": 0.6, "new_col": 1}, p)
    lines = p.read_text().splitlines()
    assert "new_col" in lines[0] and len(lines) == 3
