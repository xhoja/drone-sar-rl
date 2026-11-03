import numpy as np
import pytest

from sar.data import Annotation, block_id, cell_counts, load_heridal, make_splits, parse_voc

VOC_WITH_SIZE = """<?xml version="1.0"?>
<annotation>
  <object><name>person</name><bndbox><xmin>10</xmin><xmax>70</xmax><ymin>20</ymin><ymax>80</ymax></bndbox></object>
  <filename>VRD_0001</filename>
  <size><width>4000</width><height>3000</height><depth>3</depth></size>
  <object><name>person</name><bndbox><xmin>3900</xmin><xmax>3999</xmax><ymin>2900</ymin><ymax>2999</ymax></bndbox></object>
</annotation>"""

VOC_EMPTY = """<?xml version="1.0"?><annotation></annotation>"""


def _write_dataset(root, train_xml: dict, test_xml: dict):
    d = root / "heridal_keras_retinanet_voc"
    (d / "Annotations").mkdir(parents=True)
    (d / "JPEGImages").mkdir()
    (d / "ImageSets" / "Main").mkdir(parents=True)
    for ids, list_name in ((train_xml, "trainval.txt"), (test_xml, "test.txt")):
        for image_id, xml in ids.items():
            (d / "Annotations" / f"{image_id}.xml").write_text(xml)
            (d / "JPEGImages" / f"{image_id}.jpg").write_bytes(b"")
        (d / "ImageSets" / "Main" / list_name).write_text("\n".join(ids) + "\n")
    return d


def test_parse_voc_objects_after_size(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(VOC_WITH_SIZE)
    boxes, wh = parse_voc(p)
    assert wh == (4000, 3000)
    np.testing.assert_array_equal(boxes, [[10, 20, 70, 80], [3900, 2900, 3999, 2999]])


def test_parse_voc_empty_has_no_size(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(VOC_EMPTY)
    boxes, wh = parse_voc(p)
    assert boxes.shape == (0, 4) and wh is None


def test_parse_voc_rejects_other_class(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(VOC_WITH_SIZE.replace("<name>person</name>", "<name>dog</name>", 1))
    with pytest.raises(ValueError):
        parse_voc(p)


def test_load_heridal_defaults_size_and_keeps_ids(tmp_path):
    _write_dataset(tmp_path, {"train_VRD_0001": VOC_WITH_SIZE, "train_VRD_0002": VOC_EMPTY}, {"test_BLI_0001": VOC_WITH_SIZE})
    train = load_heridal(tmp_path, "train")
    assert [a.image_id for a in train] == ["train_VRD_0001", "train_VRD_0002"]
    assert train[1].n_people == 0 and (train[1].width, train[1].height) == (4000, 3000)
    assert train[0].site == "VRD" and train[0].frame == 1
    assert len(load_heridal(tmp_path, "test")) == 1


def test_load_heridal_missing_jpeg(tmp_path):
    d = _write_dataset(tmp_path, {"train_VRD_0001": VOC_WITH_SIZE}, {})
    (d / "JPEGImages" / "train_VRD_0001.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        load_heridal(tmp_path, "train")
    assert len(load_heridal(tmp_path, "train", require_images=False)) == 1


def test_cell_counts_uses_box_centre_and_edges():
    boxes = np.array([
        [0, 0, 100, 100],        # centre (50, 50) -> cell (0, 0)
        [450, 0, 560, 100],      # centre x=505 -> column 1
        [3900, 2900, 4000, 3000],  # bottom-right corner -> (5, 7)
        [3920, 2920, 4000, 3000],  # same cell, counted twice
    ])
    c = cell_counts(boxes)
    assert c.shape == (6, 8)
    assert c[0, 0] == 1 and c[0, 1] == 1 and c[5, 7] == 2 and c.sum() == 4


def test_block_id():
    assert block_id("train_VRD_3020") == "VRD_3_1"
    assert block_id("train_VRD_3019") == "VRD_3_0"
    assert block_id("train_VRD_0019") != block_id("train_VRD_3019")


def _fake(n_sites=4, per_site=60):
    out = []
    for s in range(n_sites):
        for i in range(per_site):
            out.append(Annotation(f"train_S{s}_{1000 + i:04d}", "train", 4000, 3000, np.zeros((0, 4), np.int32)))
    return out


def test_make_splits_deterministic_disjoint_and_block_pure():
    anns = _fake()
    a, b = make_splits(anns, seed=42), make_splits(anns, seed=42)
    assert a == b
    assert not set(a["train"]) & set(a["val"])
    assert len(a["train"]) + len(a["val"]) == len(anns)
    assert 0.15 <= len(a["val"]) / len(anns) < 0.15 + 20 / len(anns) + 1e-9
    train_blocks = {block_id(i) for i in a["train"]}
    assert not train_blocks & {block_id(i) for i in a["val"]}
    assert make_splits(anns, seed=1) != a


def test_make_overview_size_and_dtype(tmp_path):
    from PIL import Image

    from sar.data import make_overview

    p = tmp_path / "x.jpg"
    Image.new("RGB", (4000, 3000), (10, 200, 30)).save(p, quality=90)
    ov = make_overview(p, (256, 192))
    assert ov.shape == (192, 256, 3) and ov.dtype == np.uint8
    assert abs(int(ov[..., 1].mean()) - 200) < 5
