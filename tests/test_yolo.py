import numpy as np
import pytest

from sar import yolo as Y


def test_tile_origins_cover_photo_and_short_photos():
    o = Y.tile_origins(4000, 3000)
    assert len(o) == 12 and (3000, 2000) in o
    o2 = Y.tile_origins(4000, 3000, stride=500)
    assert len(o2) == 35
    o3 = Y.tile_origins(4000, 2250)  # 4 HERIDAL photos are 4000x2250
    assert sorted({y for _, y in o3}) == [0, 1000, 1250]
    assert all(x + Y.TILE <= 4000 and y + Y.TILE <= 2250 for x, y in o3)


def test_boxes_in_tile_clip_and_visibility():
    boxes = np.array([[900, 100, 1000, 200], [980, 100, 1080, 200], [10, 10, 50, 50]])
    tb = Y.boxes_in_tile(boxes, 0, 0)
    assert len(tb) == 2  # the second box is only 20% inside
    tb2 = Y.boxes_in_tile(boxes, 1000, 0)
    assert len(tb2) == 1 and tb2[0].tolist() == [0, 100, 80, 200]
    line = Y.yolo_label_lines(tb[:1])
    assert line.startswith("0 0.950000 0.150000 0.100000 0.100000")
    assert Y.yolo_label_lines(np.zeros((0, 4))) == ""


def test_nms_and_iou():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = Y.nms(b, np.array([0.9, 0.8, 0.7]), 0.5)
    assert keep.tolist() == [0, 2]
    assert Y.box_iou(b[:1], b[:1])[0, 0] == pytest.approx(1)


def test_cell_scores_use_25_percent_rule():
    boxes = np.array([[470, 100, 520, 150], [3950, 2950, 4000, 3000]], float)
    s = Y.cell_scores(boxes, np.array([0.8, 0.3]), 4000, 3000)
    assert s[0, 0] == 0.8 and s[0, 1] == 0.8 and s[5, 7] == 0.3 and s[3, 3] == 1e-4


def test_average_precision():
    g = [np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)]
    perfect = [(g[0].copy(), np.array([0.9, 0.8]))]
    assert Y.average_precision(perfect, g) == pytest.approx(1.0)
    # a confident false positive first, then both people: precision 1/2 at recall .5, 2/3 at recall 1
    d = [(np.array([[100, 100, 110, 110], [0, 0, 10, 10], [20, 20, 30, 30]], float), np.array([0.95, 0.9, 0.8]))]
    assert Y.average_precision(d, g) == pytest.approx(0.5 * 2 / 3 + 0.5 * 2 / 3)
    dup = [(np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float), np.array([0.9, 0.8]))]
    assert Y.average_precision(dup, g) == pytest.approx(0.5)  # duplicate is a false positive, one person missed
