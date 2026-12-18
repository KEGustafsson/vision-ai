"""training/archipelago_data.py: merging COCO with ABOships-PLUS.

The training itself needs a GPU and the real datasets; every decision about what
the model is taught is made here, in plain functions, and pinned by these tests.
"""

import argparse
import json
import math
import os
import re
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

TRAINING = Path(__file__).resolve().parents[2] / "training"
sys.path.insert(0, str(TRAINING))
import archipelago_data as ad  # noqa: E402

from app.detector.classmap import MODEL_ARCHIPELAGO, label_for_model  # noqa: E402

DS = Path(__file__).resolve().parents[1] / "deepstream"


def test_class_order_matches_the_runtime_class_map():
    assert ad.CLASS_NAMES == [label_for_model(MODEL_ARCHIPELAGO, i)[0] for i in range(5)]
    assert (DS / "labels_archipelago.txt").read_text().split() == ad.CLASS_NAMES


# ── categories ────────────────────────────────────────────────────────────────
def test_abo_superclasses_and_fine_classes_map():
    cats = [
        {"id": 1, "name": "powerboat"},
        {"id": 2, "name": "Sailboat"},
        {"id": 3, "name": "ship"},
        {"id": 4, "name": "stationary"},
        {"id": 5, "name": "passengership"},
        {"id": 6, "name": "Miscellaneous floater"},
        {"id": 7, "name": "seamark"},
        {"id": 8, "name": "motorboat"},
    ]
    m = ad.map_categories(cats, ad.ABO_NAME_MAP, strict=True)
    assert m == {
        1: ad.BOAT,
        2: ad.SAILBOAT,
        3: ad.SHIP,
        4: ad.BUOY,
        5: ad.SHIP,
        6: ad.BUOY,
        7: ad.BUOY,
        8: ad.BOAT,
    }


def test_abo_falls_back_to_supercategory_and_refuses_to_guess():
    m = ad.map_categories(
        [{"id": 1, "name": "tugboat", "supercategory": "ship"}], ad.ABO_NAME_MAP, strict=True
    )
    assert m == {1: ad.SHIP}
    with pytest.raises(ValueError, match="hovercraft"):
        ad.map_categories(
            [{"id": 1, "name": "hovercraft"}, {"id": 2, "name": "ship"}],
            ad.ABO_NAME_MAP,
            strict=True,
        )


def test_coco_keeps_only_person_and_boat():
    m = ad.map_categories(
        [{"id": 1, "name": "person"}, {"id": 9, "name": "boat"}, {"id": 3, "name": "car"}],
        ad.COCO_NAME_MAP,
        strict=False,
    )
    assert m == {1: ad.PERSON, 9: ad.BOAT, 3: None}


# ── reading annotation files ──────────────────────────────────────────────────
def _coco(tmp_path, name, images, anns, cats):
    for img in images:
        p = tmp_path / "imgs" / img["file_name"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    path = tmp_path / name
    path.write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    return path


def test_read_coco_json(tmp_path):
    cats = [{"id": 1, "name": "person"}, {"id": 9, "name": "boat"}, {"id": 3, "name": "car"}]
    images = [
        {"id": i, "file_name": f"{i:06d}.jpg", "width": 640, "height": 480} for i in (1, 2, 3)
    ]
    images.append({"id": 4, "file_name": "gone.jpg", "width": 640, "height": 480})
    anns = [
        {"image_id": 1, "category_id": 9, "bbox": [600, 10, 100, 50]},  # past the edge
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 30]},  # small person
        {"image_id": 1, "category_id": 3, "bbox": [0, 0, 50, 50]},  # car: not ours
        {"image_id": 1, "category_id": 1, "bbox": [5, 5, 0.5, 10]},  # degenerate
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 300, 300], "iscrowd": 1},
        {"image_id": 3, "category_id": 1, "bbox": [0, 0, 300, 400]},
        {"image_id": 4, "category_id": 9, "bbox": [0, 0, 30, 30]},
    ]
    path = _coco(tmp_path, "instances_val2017.json", images, anns, cats)
    (tmp_path / "imgs" / "gone.jpg").unlink()
    recs, stats = ad.read_coco_json(
        path, "coco", ad.COCO_NAME_MAP, False, ad.image_resolver([tmp_path / "imgs"])
    )
    by = {r.key: r for r in recs}
    assert set(by) == {"coco_000001", "coco_000003"}
    assert stats["crowd"] == 1 and stats["missing"] == 1
    r1 = by["coco_000001"]
    assert r1.split == "val"
    # Not clipped yet: the stated size may be wrong (fix_image_sizes clips).
    assert [(b.cls, b.x2) for b in r1.boxes] == [(ad.BOAT, 700.0), (ad.PERSON, 30.0)]
    assert r1.small_person is True
    assert by["coco_000003"].small_person is False


@pytest.mark.parametrize("ext", [".png", ".jpg"])
def test_image_size_reads_the_header(tmp_path, ext):
    import cv2

    p = tmp_path / f"f{ext}"
    cv2.imwrite(str(p), np.zeros((72, 128, 3), dtype=np.uint8))
    assert ad.image_size(p) == (128, 72)


def test_fix_image_sizes_trusts_the_file_not_the_annotation(tmp_path):
    # ABOships-PLUS states box-sized image sizes for its 1280x720 frames.
    import cv2

    p = tmp_path / "201806260750_003.png"
    cv2.imwrite(str(p), np.zeros((72, 128, 3), dtype=np.uint8))
    r = ad.ImageRecord(
        "abo_x",
        "abo",
        p,
        38,
        24,
        [
            ad.Box(ad.SHIP, 50, 10, 90, 40),
            ad.Box(ad.BOAT, 120, 60, 200, 90),
            ad.Box(ad.BUOY, 127.5, 0, 140, 5),
        ],
        split="train",
    )
    assert ad.fix_image_sizes([r]) == 1
    assert (r.width, r.height) == (128, 72)
    assert [(b.cls, b.xyxy()) for b in r.boxes] == [
        (ad.SHIP, (50, 10, 90, 40)),
        (ad.BOAT, (120, 60, 128, 72)),
    ]  # clipped; sliver dropped
    assert ad.fix_image_sizes([r]) == 0


def test_split_from_name():
    assert ad.split_from_name(Path("instances_train2017.json")) == "train"
    assert ad.split_from_name(Path("annotations/valid.json")) == "val"
    assert ad.split_from_name(Path("test_annotations.json")) == "test"
    assert ad.split_from_name(Path("aboships_plus.json")) is None
    assert ad.split_from_name(Path("latest.json")) is None


def test_image_resolver_finds_by_relative_path_then_base_name(tmp_path):
    (tmp_path / "a" / "img").mkdir(parents=True)
    (tmp_path / "b" / "img").mkdir(parents=True)
    (tmp_path / "a" / "img" / "f1.jpg").write_bytes(b"x")
    (tmp_path / "b" / "img" / "f1.jpg").write_bytes(b"x")
    (tmp_path / "b" / "img" / "f2.jpg").write_bytes(b"x")
    resolve = ad.image_resolver([tmp_path])
    ann = tmp_path / "ann"
    assert resolve("f2.jpg", ann) == tmp_path / "b" / "img" / "f2.jpg"
    assert resolve("b/img/f1.jpg", ann) == tmp_path / "b" / "img" / "f1.jpg"
    assert resolve("nope.jpg", ann) is None


# ── splits ────────────────────────────────────────────────────────────────────
def _rec(name, source="abo", split=None, boxes=()):
    return ad.ImageRecord(
        key=f"{source}_{Path(name).stem}",
        source=source,
        path=Path(name),
        width=100,
        height=100,
        boxes=list(boxes),
        split=split,
    )


def test_splits_keep_each_video_together():
    recs = [_rec(f"day{d:02d}_{f:05d}.jpg") for d in range(60) for f in range(30)]
    ad.assign_splits(recs, seed=1)
    by_video = {}
    for r in recs:
        by_video.setdefault(r.group, set()).add(r.split)
    assert len(by_video) == 60 and all(len(s) == 1 for s in by_video.values())
    counts = {s: sum(r.split == s for r in recs) for s in ad.SPLITS}
    assert counts["train"] > counts["val"] > 0 and counts["test"] > 0
    again = [_rec(f"day{d:02d}_{f:05d}.jpg") for d in range(60) for f in range(30)]
    ad.assign_splits(again, seed=1)
    assert [r.split for r in again] == [r.split for r in recs]


def test_splits_fall_back_to_blocks_of_consecutive_frames():
    recs = [_rec(f"frame_{i:05d}.jpg") for i in range(400)]  # one name pattern: one "video"
    ad.assign_splits(recs, seed=0, block=40)
    blocks = {}
    for r in recs:
        blocks.setdefault(r.group, set()).add(r.split)
    assert len(blocks) == 10 and all(len(s) == 1 for s in blocks.values())


def test_splits_respect_a_given_split():
    recs = [_rec("x_1.jpg", split="test")] + [_rec(f"v{i}_1.jpg") for i in range(30)]
    ad.assign_splits(recs)
    assert recs[0].split == "test"


def test_coco_val_is_halved_into_val_and_test():
    recs = [_rec(f"{i}.jpg", source="coco", split="val") for i in range(400)]
    ad.split_coco_val(recs)
    n_test = sum(r.split == "test" for r in recs)
    assert 150 < n_test < 250 and all(r.split in ("val", "test") for r in recs)


# ── choosing COCO images ──────────────────────────────────────────────────────
def test_select_coco_takes_all_boats_and_favours_small_people():
    boat = ad.Box(ad.BOAT, 0, 0, 10, 10)
    person = ad.Box(ad.PERSON, 0, 0, 10, 10)
    recs = [_rec(f"b{i}.jpg", "coco", boxes=[boat]) for i in range(5)]
    for i in range(40):
        r = _rec(f"p{i}.jpg", "coco", boxes=[person])
        r.small_person = i < 10
        recs.append(r)
    chosen = ad.select_coco(recs, person_images=12, seed=0, small_person_share=0.5)
    assert sum(r.key.startswith("coco_b") for r in chosen) == 5
    people = [r for r in chosen if r.key.startswith("coco_p")]
    assert len(people) == 12 and sum(r.small_person for r in people) == 6


def test_select_coco_draws_people_from_the_preferred_pictures_first():
    boat = ad.Box(ad.BOAT, 0, 0, 10, 10)
    person = ad.Box(ad.PERSON, 0, 0, 10, 10)
    recs = [_rec("b0.jpg", "coco", boxes=[boat])]
    for i in range(40):
        r = _rec(f"p{i}.jpg", "coco", boxes=[person])
        r.small_person = i % 4 == 0
        recs.append(r)
    water = {f"coco_p{i}" for i in range(8)}  # 2 small, 6 large
    chosen = ad.select_coco(recs, person_images=12, seed=0, prefer=water)
    people = {r.key for r in chosen if r.key.startswith("coco_p")}
    assert len(people) == 12 and water <= people  # all 8 water pictures, 4 topped up
    assert "coco_b0" in {r.key for r in chosen}
    # Enough water pictures: no others are taken, and the small-person half holds.
    water = {f"coco_p{i}" for i in range(40) if i < 30}
    chosen = ad.select_coco(recs, person_images=12, seed=0, prefer=water)
    people = [r for r in chosen if r.key.startswith("coco_p")]
    assert {r.key for r in people} <= water and sum(r.small_person for r in people) == 6
    # Without a preference the choice is unchanged (the committed recipe relies on it).
    assert ad.select_coco(recs, 12, 0) == ad.select_coco(recs, 12, 0, prefer=None)


def test_water_scenes_need_two_captions_and_use_the_record_keys():
    caps = {
        "images": [
            {"id": 1, "file_name": "000000000001.jpg"},
            {"id": 2, "file_name": "000000000002.jpg"},
            {"id": 3, "file_name": "000000000003.jpg"},
        ],
        "annotations": [
            {"image_id": 1, "caption": "A man swimming in the ocean."},
            {"image_id": 1, "caption": "Someone paddles out past the waves"},
            {"image_id": 1, "caption": "A person outdoors"},
            {"image_id": 2, "caption": "A poster of the Sea on a wall"},
            {"image_id": 2, "caption": "A kitchen with a poster"},
            {"image_id": 3, "caption": "Kids running on the beach"},
            {"image_id": 3, "caption": "Children at the seashore"},  # "seashore" is no word
        ],
    }
    assert ad.water_scene_keys(caps) == {"coco_000000000001"}
    assert ad.water_scene_keys(caps, min_captions=1) == {
        "coco_000000000001",
        "coco_000000000002",
        "coco_000000000003",
    }
    assert ad.coco_key("coco", "000000000001.jpg") == "coco_000000000001"


# ── writing ───────────────────────────────────────────────────────────────────
def test_yolo_lines_normalise_and_clip():
    lines = ad.yolo_lines(
        [ad.Box(2, 50, 25, 150, 75), ad.Box(1, 190, 0, 260, 10), ad.Box(0, 5, 5, 5.5, 9)], 200, 100
    )
    assert lines == [
        "2 0.500000 0.500000 0.500000 0.500000",
        "1 0.975000 0.050000 0.050000 0.100000",
    ]


def test_write_dataset(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.jpg").write_bytes(b"A")
    (src / "b.jpg").write_bytes(b"B")
    r1 = ad.ImageRecord(
        "abo_a", "abo", src / "a.jpg", 200, 100, [ad.Box(ad.SHIP, 50, 25, 150, 75)], split="train"
    )
    r2 = ad.ImageRecord("abo_a", "abo", src / "b.jpg", 200, 100, [], split="val")
    out = tmp_path / "ds"
    manifest = ad.write_dataset([r1, r2], out)
    keys = [e["key"] for e in manifest["images"]]
    assert keys == ["abo_a", "abo_a_1"]  # a name clash gets a suffix
    assert (out / "images/train/abo_a.jpg").is_symlink()
    assert (out / "images/train/abo_a.jpg").read_bytes() == b"A"
    assert (out / "labels/train/abo_a.txt").read_text() == "3 0.500000 0.500000 0.500000 0.500000\n"
    assert (out / "labels/val/abo_a_1.txt").read_text() == ""
    first = ad.load_manifest(out)["images"][0]
    assert first["boxes"] == [[3, 50, 25, 150, 75]]
    assert Path(first["original"]).is_absolute()  # steps may run from another folder
    import yaml

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == dict(enumerate(ad.CLASS_NAMES)) and data["train"] == "images/train"


def test_repeats_and_restore_round_trip(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for n in ("a", "b"):
        (src / f"{n}.jpg").write_bytes(n.encode())
    recs = [
        ad.ImageRecord(
            "abo_a",
            "abo",
            src / "a.jpg",
            200,
            100,
            [ad.Box(ad.BUOY, 10, 10, 20, 30)],
            split="train",
        ),
        ad.ImageRecord("abo_b", "abo", src / "b.jpg", 200, 100, [], split="train"),
    ]
    out = tmp_path / "ds"
    manifest = ad.write_dataset(recs, out)
    assert ad.make_repeats(out, manifest, {"abo_a": 3, "abo_b": 1}) == 2
    rep = out / "images/train/abo_a__rep2.jpg"
    assert rep.read_bytes() == b"a"
    assert (out / "labels/train/abo_a__rep2.txt").read_text() == (
        out / "labels/train/abo_a.txt"
    ).read_text()
    # A painted image and a changed label are put back; the repeats go.
    img = out / "images/train/abo_a.jpg"
    img.unlink()
    img.write_bytes(b"painted")
    (out / "labels/train/abo_a.txt").write_text("")
    ad.restore(out, manifest)
    assert img.is_symlink() and img.read_bytes() == b"a"
    assert ad.label_classes(out / "labels/train/abo_a.txt") == [ad.BUOY]
    assert not list((out / "images/train").glob("*__rep*"))
    assert not list((out / "labels/train").glob("*__rep*"))


# ── harmonising ──────────────────────────────────────────────────────────────
B = ad.Box
D = ad.Det


def _d(cls, x1, y1, x2, y2, conf):
    return D(cls, x1, y1, x2, y2, conf=conf)


def test_abo_gains_confident_people_and_hides_uncertain_ones():
    gt = [B(ad.SHIP, 0, 0, 100, 100)]
    teacher = [
        _d(ad.PERSON, 300, 300, 320, 360, 0.9),  # swimmer, sure: label
        _d(ad.PERSON, 400, 300, 410, 330, 0.4),
    ]  # unsure: painted out
    h = ad.harmonize(gt, "abo", coco_teacher=teacher)
    assert [b.cls for b in h.boxes] == [ad.SHIP, ad.PERSON]
    assert [(r.x1, r.y1) for r in h.ignore] == [(400, 300)]
    assert h.changes["added person"] == 1


def test_abo_hides_small_unlabelled_boats_and_adds_confidently_typed_ones():
    gt = [B(ad.SAILBOAT, 0, 0, 100, 100)]
    coco_teacher = [
        _d(ad.BOAT, 500, 200, 510, 206, 0.5),  # tiny distant boat, no type
        _d(ad.BOAT, 2, 2, 98, 98, 0.9),
    ]  # the labelled sailboat
    abo_teacher = [
        _d(ad.SHIP, 700, 100, 800, 160, 0.8),  # a ship nobody labelled
        _d(ad.BUOY, 900, 300, 905, 310, 0.3),
    ]  # unsure buoy
    h = ad.harmonize(gt, "abo", coco_teacher, abo_teacher)
    assert [b.cls for b in h.boxes] == [ad.SAILBOAT, ad.SHIP]
    assert sorted((r.x1, r.y1) for r in h.ignore) == [(500, 200), (900, 300)]


def test_coco_boats_take_the_abo_teachers_type():
    gt = [
        B(ad.BOAT, 0, 0, 100, 100),
        B(ad.BOAT, 200, 0, 300, 100),
        B(ad.BOAT, 400, 0, 500, 100),
        B(ad.PERSON, 600, 0, 620, 50),
    ]
    abo_teacher = [
        _d(ad.SAILBOAT, 2, 0, 100, 98, 0.7),  # typed
        _d(ad.SHIP, 200, 0, 300, 100, 0.3),  # too unsure to type
        _d(ad.SHIP, 450, 0, 550, 100, 0.9),
    ]  # overlaps too little
    h = ad.harmonize(gt, "coco", abo_teacher=abo_teacher)
    assert [b.cls for b in h.boxes] == [ad.SAILBOAT, ad.BOAT, ad.BOAT, ad.PERSON]
    assert h.changes == {"coco boat → sailboat": 1}


def test_coco_gains_buoys_but_only_hides_extra_people():
    gt = [B(ad.PERSON, 0, 0, 50, 100)]
    abo_teacher = [_d(ad.BUOY, 300, 300, 310, 320, 0.8), _d(ad.BUOY, 400, 300, 410, 320, 0.3)]
    coco_teacher = [
        _d(ad.PERSON, 1, 1, 50, 99, 0.9),  # the labelled person
        _d(ad.PERSON, 200, 0, 240, 90, 0.95),
    ]  # an unlabelled one
    h = ad.harmonize(gt, "coco", coco_teacher, abo_teacher)
    assert [b.cls for b in h.boxes] == [ad.PERSON, ad.BUOY]
    assert sorted((r.x1, r.y1) for r in h.ignore) == [(200, 0), (400, 300)]


def test_never_paints_over_a_label():
    # An unsure person standing on a labelled boat must not erase the boat.
    gt = [B(ad.BOAT, 0, 0, 100, 60)]
    h = ad.harmonize(gt, "abo", coco_teacher=[_d(ad.PERSON, 40, 0, 60, 40, 0.4)])
    assert h.ignore == [] and h.changes == {"ignore skipped (covers a label)": 1}


def test_labels_are_never_removed():
    gt = [B(ad.SHIP, 0, 0, 100, 100), B(ad.BUOY, 200, 200, 205, 210)]
    for source in ("abo", "coco"):
        h = ad.harmonize(gt, source)
        assert [(b.cls, b.xyxy()) for b in h.boxes] == [(b.cls, b.xyxy()) for b in gt]


def test_paint_out_changes_only_the_region():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (120, 90, 60)  # sea
    img[40:50, 40:50] = (255, 255, 255)  # a white boat
    out = ad.paint_out(img, [B(0, 40, 40, 50, 50)], pad=0.2)
    assert out[45, 45].tolist() != [255, 255, 255]
    assert np.abs(out[45, 45].astype(int) - [120, 90, 60]).max() < 40
    assert (out[:30] == img[:30]).all() and (out[70:] == img[70:]).all()
    assert (img[45, 45] == 255).all()  # input untouched


# ── repeat-factor sampling ────────────────────────────────────────────────────
def test_rare_classes_are_repeated():
    imgs = {f"i{i}": [ad.SHIP] for i in range(95)}
    imgs.update({f"b{i}": [ad.SHIP, ad.BUOY] for i in range(5)})  # buoy in 5%
    imgs["empty"] = []
    f = ad.repeat_factors(imgs, threshold=0.2)
    assert f["i0"] == 1.0 and f["empty"] == 1.0
    assert f["b0"] == pytest.approx((0.2 / (5 / 101)) ** 0.5)
    assert ad.repeat_factors(imgs, threshold=10.0, max_repeat=3)["b0"] == 3


def test_repeat_counts_are_deterministic_and_unbiased():
    factors = {f"k{i}": 1.5 for i in range(2000)}
    a, b = ad.repeat_counts(factors, seed=3), ad.repeat_counts(factors, seed=3)
    assert a == b and set(a.values()) == {1, 2}
    assert abs(sum(a.values()) / 2000 - 1.5) < 0.05


# ── evaluation ────────────────────────────────────────────────────────────────
P = ad.Pred


def test_perfect_predictions_score_one():
    gt = {
        "a": ("abo", [B(ad.SHIP, 0, 0, 100, 100), B(ad.BUOY, 200, 200, 210, 220)]),
        "c": ("coco", [B(ad.PERSON, 0, 0, 50, 100)]),
    }
    preds = {
        "a": [P("ship", 0.9, 0, 0, 100, 100), P("buoy", 0.8, 200, 200, 210, 220)],
        "c": [P("person", 0.9, 0, 0, 50, 100)],
    }
    r = ad.evaluate(gt, preds)
    for key in ("abo/vessel", "abo/buoy", "coco/person"):
        assert r[key]["ap50"] == pytest.approx(1.0) and r[key]["recall"] == 1.0
    assert r["abo/vessel"]["type_acc"] == 1.0


def test_only_what_a_source_labels_is_scored():
    # ABOships labels no people: a person found there is not a false alarm.
    gt = {"a": ("abo", [B(ad.SHIP, 0, 0, 100, 100)])}
    preds = {"a": [P("vessel", 0.9, 0, 0, 100, 100), P("person", 0.9, 300, 0, 320, 50)]}
    r = ad.evaluate(gt, preds)
    assert r["abo/vessel"]["precision"] == 1.0 and "abo/person" not in r


def test_a_wrong_type_is_still_found_but_lowers_type_accuracy():
    gt = {"a": ("abo", [B(ad.SHIP, 0, 0, 100, 100), B(ad.SAILBOAT, 200, 0, 300, 100)])}
    preds = {"a": [P("boat", 0.9, 0, 0, 100, 100), P("sailboat", 0.8, 200, 0, 300, 100)]}
    r = ad.evaluate(gt, preds)["abo/vessel"]
    assert r["recall"] == 1.0 and r["type_acc"] == 0.5


def test_false_alarms_misses_and_small_targets():
    gt = {"a": ("abo", [B(ad.BOAT, 0, 0, 100, 100), B(ad.BOAT, 500, 500, 520, 510)])}
    preds = {
        "a": [
            P("boat", 0.9, 0, 0, 100, 100),  # hit (large)
            P("boat", 0.8, 300, 300, 400, 400),  # false alarm
            P("boat", 0.2, 500, 500, 520, 510),
        ]
    }  # finds the small one, below conf
    r = ad.evaluate(gt, preds, conf=0.35)["abo/vessel"]
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["small_recall"] == 0.0
    assert 0.5 < r["ap50"] < 1.0


# ── LaRS as a third source ─────────────────────────────────────────────────────
LARS_CATS = [
    {"id": 1, "name": "Static Obstacle"},
    {"id": 11, "name": "Boat/ship"},
    {"id": 12, "name": "Row boats"},
    {"id": 13, "name": "Paddle board"},
    {"id": 14, "name": "Buoy"},
    {"id": 15, "name": "Swimmer"},
    {"id": 16, "name": "Animal"},
    {"id": 17, "name": "Float"},
    {"id": 19, "name": "Other"},
]


def _lars_file(tmp_path, split, images):
    """images: [(file_name, [(category_id, x, y, w, h, iscrowd)])]"""
    root = tmp_path / "lars"
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    ann_dir = root / "annotations" / split
    ann_dir.mkdir(parents=True, exist_ok=True)
    data = {"categories": LARS_CATS, "images": [], "annotations": []}
    for i, (name, segs) in enumerate(images):
        (root / "images" / split / name).write_bytes(b"")
        data["images"].append({"id": i, "file_name": name, "width": 1280, "height": 720})
        data["annotations"].append(
            {
                "image_id": i,
                "segments_info": [
                    {"id": k, "category_id": c, "bbox": [x, y, w, h], "iscrowd": crowd}
                    for k, (c, x, y, w, h, crowd) in enumerate(segs)
                ],
            }
        )
    path = ann_dir / "panoptic_annotations.json"
    path.write_text(json.dumps(data))
    return ad.read_lars_panoptic(path, ad.image_resolver([root]))


def test_lars_maps_objects_paints_floats_and_drops_crowds(tmp_path):
    recs, stats = _lars_file(
        tmp_path,
        "train",
        [
            (
                "seq_01_00001.jpg",
                [
                    (1, 0, 0, 1280, 300, 0),  # static obstacle: not an object
                    (11, 10, 400, 100, 50, 0),
                    (12, 200, 400, 40, 20, 0),
                    (13, 300, 400, 30, 10, 0),
                    (14, 400, 400, 6, 10, 0),
                    (15, 500, 420, 8, 8, 0),
                    (16, 600, 300, 10, 5, 0),  # animal: skipped
                    (17, 700, 400, 20, 10, 0),
                    (19, 800, 400, 15, 5, 0),
                ],
            ),
            ("seq_01_00002.jpg", [(11, 10, 400, 100, 50, 1)]),  # crowd: dropped
        ],
    )
    (r,) = recs
    assert r.source == "lars" and r.key == "lars_seq_01_00001" and r.split == "train"
    assert [b.cls for b in r.boxes] == [ad.BOAT, ad.BOAT, ad.BOAT, ad.BUOY, ad.PERSON]
    assert [(b.x1, b.y1) for b in r.ignore] == [(700, 400), (800, 400)]
    assert stats["crowd"] == 1 and stats["ignored"] == 2


def test_lars_val_is_test_and_train_scenes_stay_together():
    recs = [
        ad.ImageRecord(
            f"lars_s{s}_{f}", "lars", Path(f"s{s}_{f:05d}.jpg"), 10, 10, [], split="train"
        )
        for s in range(200)
        for f in range(3)
    ] + [ad.ImageRecord("lars_v", "lars", Path("v_00001.jpg"), 10, 10, [], split="val")]
    ad.split_lars(recs, test=0.2, val=0.1)
    assert recs[-1].split == "test"
    by_scene = {}
    for r in recs[:-1]:
        by_scene.setdefault(r.group, set()).add(r.split)
    assert all(len(s) == 1 for s in by_scene.values())
    shares = [sum(next(iter(s)) == k for s in by_scene.values()) / 200 for k in ad.SPLITS]
    assert shares[0] > 0.6 and 0.1 < shares[2] < 0.3 and 0.03 < shares[1] < 0.2


def test_lars_finds_people_aboard_types_boats_and_trusts_its_small_labels():
    gt = [B(ad.BOAT, 0, 0, 100, 100), B(ad.PERSON, 300, 300, 308, 308)]  # boat, swimmer
    coco_teacher = [
        _d(ad.PERSON, 40, 10, 60, 50, 0.9),  # person aboard: becomes a label
        _d(ad.PERSON, 301, 301, 308, 308, 0.8),  # the labelled swimmer
        _d(ad.PERSON, 600, 300, 606, 310, 0.4),  # unsure: painted out
        _d(ad.BOAT, 900, 300, 910, 306, 0.5),  # weak unlabelled boat: left alone
    ]
    abo_teacher = [
        _d(ad.SHIP, 1, 1, 99, 99, 0.8),  # gives the boat a type
        _d(ad.BUOY, 1000, 300, 1004, 308, 0.9),  # confident unlabelled buoy: painted out
    ]
    h = ad.harmonize(gt, "lars", coco_teacher, abo_teacher)
    assert [b.cls for b in h.boxes] == [ad.SHIP, ad.PERSON, ad.PERSON]
    assert sorted((r.x1, r.y1) for r in h.ignore) == [(600, 300), (1000, 300)]
    assert h.changes["lars boat → ship"] == 1 and h.changes["added person"] == 1


def test_fixed_ignore_is_painted_unless_it_would_hide_a_label():
    gt = [B(ad.BOAT, 0, 0, 100, 100)]
    floats = [B(-1, 500, 500, 520, 510), B(-1, 0, 0, 90, 90)]  # second covers the boat
    h = ad.harmonize(gt, "lars", fixed_ignore=floats)
    assert [(r.x1, r.y1) for r in h.ignore] == [(500, 500)]
    assert h.changes["ignore skipped (covers a label)"] == 1


def test_ignore_regions_survive_the_manifest(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"A")
    r = ad.ImageRecord(
        "lars_a", "lars", src, 200, 100, [], split="train", ignore=[B(-1, 10, 10, 20, 20)]
    )
    ad.write_dataset([r], tmp_path / "ds")
    (e,) = ad.load_manifest(tmp_path / "ds")["images"]
    assert [(b.x1, b.y1, b.x2, b.y2) for b in ad.entry_ignore(e)] == [(10, 10, 20, 20)]
    assert ad.entry_ignore({"boxes": []}) == []


def test_lars_is_scored_on_people_vessels_and_buoys_and_absent_sources_are_skipped():
    gt = {"l": ("lars", [B(ad.PERSON, 0, 0, 8, 8), B(ad.BUOY, 100, 0, 106, 10)])}
    preds = {"l": [P("person", 0.9, 0, 0, 8, 8)]}
    r = ad.evaluate(gt, preds)
    assert set(r) == {"lars/person", "lars/vessel", "lars/buoy"}
    assert r["lars/person"]["recall"] == 1.0 and r["lars/buoy"]["recall"] == 0.0


# ── SeaDronesSee ──────────────────────────────────────────────────────────────
def _sds_folder(tmp_path, frames, size=(64, 48)):
    """A mirror-style image folder: JPEGs plus a metadata.jsonl, one line a frame."""
    import cv2

    folder = tmp_path / "data" / "images" / "train" / "shard_000"
    folder.mkdir(parents=True)
    lines = []
    for name, source, frame_no, alt, pitch, objects in frames:
        cv2.imwrite(str(folder / name), np.zeros((size[1], size[0], 3), np.uint8))
        lines.append(
            json.dumps(
                {
                    "file_name": name,
                    "source": source,
                    "frame_no": frame_no,
                    "altitude_m": alt,
                    "gimbal_pitch_deg": pitch,
                    "objects": {
                        "category": [c for c, _ in objects],
                        "bbox": [list(b) for _, b in objects],
                    },
                }
            )
        )
    (folder / "metadata.jsonl").write_text("\n".join(lines) + "\n")
    return folder / "metadata.jsonl"


def test_seadronessee_keeps_low_slanted_views_thins_videos_and_paints_appliances(tmp_path):
    objs = [
        ("swimmer", (10, 10, 6, 5)),
        ("jetski", (30, 10, 12, 6)),
        ("buoy", (50, 30, 3, 4)),
        ("life_saving_appliances", (20, 30, 4, 4)),
    ]
    meta = _sds_folder(
        tmp_path,
        [
            ("1.jpg", "V.MP4", 0, 20.0, 10.0, objs),
            ("2.jpg", "V.MP4", 15, 20.0, 10.0, objs),  # same 60-frame slot: thinned
            ("3.jpg", "V.MP4", 60, 20.0, -0.0, objs),  # next slot, level camera: kept
            ("4.jpg", "W.MP4", 0, 20.0, 90.0, objs),  # straight down: dropped
            ("5.jpg", "rgb", None, None, None, objs),  # no flight data: dropped
            ("6.jpg", "W.MP4", 30, 60.0, 10.0, objs),  # too high: dropped
        ],
    )
    recs, stats = ad.read_seadronessee([meta], max_altitude=50, max_pitch=50, frame_step=60)
    assert [r.key for r in recs] == ["sds_train_1", "sds_train_3"]
    r = recs[0]
    assert r.source == "sds" and r.group == "V.MP4" and r.split is None
    assert (r.width, r.height) == (64, 48)
    assert [b.cls for b in r.boxes] == [ad.PERSON, ad.BOAT, ad.BUOY]
    assert [(b.x1, b.y1, b.x2, b.y2) for b in r.ignore] == [(20, 30, 24, 34)]
    assert stats["view"] == 3 and stats["thinned"] == 1 and stats["images"] == 2


def test_seadronessee_unknown_category_stops_the_run(tmp_path):
    meta = _sds_folder(tmp_path, [("1.jpg", "V.MP4", 0, 20.0, 10.0, [("seal", (1, 1, 5, 5))])])
    with pytest.raises(ValueError, match="seal"):
        ad.read_seadronessee([meta])


def test_seadronessee_split_keeps_each_video_in_one_split():
    recs = [
        ad.ImageRecord(f"sds_{v}_{f}", "sds", Path(f"{v}_{f}.jpg"), 10, 10, [], group=f"v{v}")
        for v in range(200)
        for f in range(3)
    ]
    ad.split_seadronessee(recs, test=0.2, val=0.1)
    by_video = {}
    for r in recs:
        by_video.setdefault(r.group, set()).add(r.split)
    assert all(len(s) == 1 for s in by_video.values())
    shares = [sum(next(iter(s)) == k for s in by_video.values()) / 200 for k in ad.SPLITS]
    assert shares[0] > 0.6 and 0.1 < shares[2] < 0.3 and 0.03 < shares[1] < 0.2


def test_crop_windows_put_people_first_cover_neighbours_and_stay_inside():
    boxes = [
        B(ad.BOAT, 3700, 2000, 3830, 2150),  # bottom-right corner: window clamped
        B(ad.PERSON, 100, 100, 130, 120),
        B(ad.PERSON, 300, 200, 330, 220),  # inside the first person's window
    ]
    wins = ad.crop_windows(3840, 2160, boxes, size=1280, max_crops=3)
    assert wins == [(0, 0, 1280, 1280), (2560, 880, 3840, 2160)]
    assert ad.crop_windows(3840, 2160, boxes, size=1280, max_crops=1) == [(0, 0, 1280, 1280)]
    assert ad.crop_windows(1231, 933, boxes, size=1280) == [(0, 0, 1231, 933)]
    assert ad.crop_windows(1920, 1080, [], size=1280) == [(320, 0, 1600, 1080)]


def test_crop_boxes_keep_mostly_visible_labels_and_paint_slivers():
    boxes = [
        B(ad.PERSON, 10, 10, 20, 20),  # inside
        B(ad.BOAT, 90, 10, 110, 20),  # half inside: painted out
        B(ad.BOAT, 95, 50, 103, 60),  # 5/8 inside: kept, clipped
        B(ad.BUOY, 200, 200, 210, 210),  # outside: gone
    ]
    kept, ignore = ad.crop_boxes(boxes, [B(-1, 0, 0, 5, 5)], (0, 0, 100, 100))
    assert [(b.cls, b.x1, b.x2) for b in kept] == [(ad.PERSON, 10, 20), (ad.BOAT, 95, 100)]
    assert [(b.cls, b.x1, b.y1, b.x2, b.y2) for b in ignore] == [
        (-1, 90, 10, 100, 20),
        (-1, 0, 0, 5, 5),
    ]
    kept, _ = ad.crop_boxes([B(ad.PERSON, 1010, 510, 1020, 520)], [], (1000, 500, 1100, 600))
    assert [(b.x1, b.y1, b.x2, b.y2) for b in kept] == [(10, 10, 20, 20)]


def test_seadronessee_finds_people_aboard_and_completes_distant_boats():
    gt = [B(ad.BOAT, 0, 0, 100, 100), B(ad.PERSON, 300, 300, 308, 308)]  # boat, swimmer
    coco_teacher = [
        _d(ad.PERSON, 40, 10, 60, 50, 0.9),  # person aboard: becomes a label
        _d(ad.BOAT, 900, 20, 910, 26, 0.3),  # weak distant boat: painted out, not sea
    ]
    abo_teacher = [
        _d(ad.SHIP, 1, 1, 99, 99, 0.8),  # gives the boat a type
        _d(ad.SAILBOAT, 700, 20, 706, 32, 0.7),  # confident horizon sailboat: labelled
    ]
    lsa = [B(-1, 500, 500, 510, 510)]  # a life ring
    h = ad.harmonize(gt, "sds", coco_teacher, abo_teacher, fixed_ignore=lsa)
    assert [b.cls for b in h.boxes] == [ad.SHIP, ad.PERSON, ad.PERSON, ad.SAILBOAT]
    assert sorted((r.x1, r.y1) for r in h.ignore) == [(500, 500), (900, 20)]
    assert h.changes["sds boat → ship"] == 1 and h.changes["added sailboat"] == 1
    # LaRS, which labels small objects, leaves the same weak boat alone
    lars = ad.harmonize(gt, "lars", coco_teacher, abo_teacher)
    assert (900, 20) not in [(r.x1, r.y1) for r in lars.ignore]


def test_seadronessee_is_scored_on_people_vessels_and_buoys():
    r = ad.evaluate(
        {"s": ("sds", [B(ad.PERSON, 0, 0, 8, 8)])}, {"s": [P("person", 0.9, 0, 0, 8, 8)]}
    )
    assert set(r) == {"sds/person", "sds/vessel", "sds/buoy"} and r["sds/person"]["recall"] == 1.0


def test_all_trains_the_teacher_with_defaults_and_the_model_gently(tmp_path, monkeypatch):
    import train_archipelago as ta

    seen = {}
    for step in ("fetch_coco", "prepare", "harmonize", "export", "evaluate"):
        monkeypatch.setattr(ta, f"cmd_{step}", lambda args: None)
    monkeypatch.setattr(ta, "cmd_teacher", lambda a: seen.update(teacher=ta._train_kwargs(a, "t")))
    monkeypatch.setattr(ta, "cmd_train", lambda a: seen.update(model=ta._train_kwargs(a, "m")))
    monkeypatch.setattr(ta, "_ultralytics_cfg_keys", lambda: {"epochs", "distill_model"})
    gentle = ["--optimizer", "SGD", "--lr0", "0.002", "--freeze", "5", "--distill", "s.pt"]
    ta.main(["all", "--work", str(tmp_path), "--abo", str(tmp_path / "abo.zip"), *gentle])
    names = {"optimizer", "lr0", "freeze", "distill_model"}
    assert not names & set(seen["teacher"])
    assert {k: seen["model"][k] for k in names} == {
        "optimizer": "SGD",
        "lr0": 0.002,
        "freeze": 5,
        "distill_model": "s.pt",
    }


def test_seadronessee_frames_become_full_resolution_crops(tmp_path):
    import argparse

    import cv2
    import train_archipelago as ta

    swimmer, cut = ("swimmer", (100, 100, 30, 20)), ("boat", (1260, 1000, 60, 40))
    _sds_folder(
        tmp_path / "sds",
        [("1.jpg", "V.MP4", 0, 20.0, 10.0, [swimmer, cut])],
        size=(1920, 1080),
    )
    args = argparse.Namespace(
        seadronessee=tmp_path / "sds",
        work=tmp_path / "work",
        seed=0,
        limit=0,
        sds_max_altitude=50.0,
        sds_max_pitch=50.0,
        sds_frame_step=60,
        sds_crop=1280,
        sds_max_crops=3,
    )
    crops = ta._read_sds(args)
    assert [(c.key, c.width, c.height, c.source, c.group) for c in crops] == [
        ("sds_train_1_c0", 1280, 1080, "sds", "V.MP4"),
        ("sds_train_1_c1", 1280, 1080, "sds", "V.MP4"),
    ]
    assert all(c.split == crops[0].split for c in crops)
    first = crops[0]  # the swimmer's window, x 0..1280: the boat is a third inside
    assert [(b.cls, b.x1, b.y1) for b in first.boxes] == [(ad.PERSON, 100, 100)]
    assert [(b.x1, b.x2) for b in first.ignore] == [(1260, 1280)]
    assert cv2.imread(str(first.path)).shape == (1080, 1280, 3)
    mtime = first.path.stat().st_mtime_ns
    again = ta._read_sds(args)  # a re-run reuses the crops
    assert [c.path for c in again] == [c.path for c in crops]
    assert first.path.stat().st_mtime_ns == mtime
    # Another file at the same place (here: a new mtime) is cropped afresh, not
    # served the old crop: the cache is keyed by the source, not by its name.
    (frame,) = (tmp_path / "sds").rglob("1.jpg")
    st = frame.stat()
    os.utime(frame, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    fresh = ta._read_sds(args)
    assert [c.key for c in fresh] == [c.key for c in crops]
    assert not {c.path for c in fresh} & {c.path for c in crops}
    assert all(c.path.is_file() for c in fresh)


# ── review fixes: the training CLI's safety rails ─────────────────────────────
def test_distill_is_checked_before_any_step_runs(tmp_path, monkeypatch):
    import train_archipelago as ta

    ran = []
    for step in ("fetch_coco", "prepare", "teacher", "harmonize", "export", "evaluate"):
        monkeypatch.setattr(ta, f"cmd_{step}", lambda a, s=step: ran.append(s))
    monkeypatch.setattr(ta, "_ultralytics_cfg_keys", lambda: {"epochs", "lr0"})
    abo = ["--abo", str(tmp_path / "abo.zip")]
    with pytest.raises(SystemExit, match="distill_model"):
        ta.main(["all", "--work", str(tmp_path), *abo, "--distill", "s.pt"])
    assert ran == []
    with pytest.raises(SystemExit, match="distill_model"):  # before the dataset is touched
        ta.main(["train", "--work", str(tmp_path), "--distill", "s.pt"])
    # Without --distill nothing is asked of Ultralytics.
    monkeypatch.setattr(ta, "_ultralytics_cfg_keys", lambda: pytest.fail("not needed"))
    monkeypatch.setattr(ta, "cmd_train", lambda a: ran.append("train"))
    ta.main(["all", "--work", str(tmp_path), *abo])
    assert ran[0] == "fetch_coco"


def _harmonize_setup(tmp_path, monkeypatch):
    import cv2
    import train_archipelago as ta

    src = tmp_path / "src" / "a.png"
    src.parent.mkdir()
    img = np.zeros((48, 64, 3), np.uint8)
    img[10:30, 40:50] = 255
    cv2.imwrite(str(src), img)
    data = tmp_path / "ds"
    ad.write_dataset([ad.ImageRecord("abo_a", "abo", src, 64, 48, [], split="train")], data)
    dets = [_d(ad.PERSON, 5, 5, 15, 25, 0.9), _d(ad.PERSON, 40, 10, 50, 30, 0.4)]
    monkeypatch.setattr(ta, "_yolo", lambda w: types.SimpleNamespace(names={0: "person"}))
    monkeypatch.setattr(ta, "_predict", lambda m, paths, cmap, a: {p: dets for p in paths})
    args = argparse.Namespace(data=data, coco_teacher="c.pt", abo_teacher=None, hi=0.6, lo=0.25)
    return ta, args, data, src


def test_harmonize_swaps_the_painted_image_in_and_clears_its_marker(tmp_path, monkeypatch):
    import cv2

    ta, args, data, src = _harmonize_setup(tmp_path, monkeypatch)
    ta.cmd_harmonize(args)
    img = data / "images/train/abo_a.png"
    assert not img.is_symlink() and cv2.imread(str(img))[20, 45].max() < 255
    assert ad.label_classes(data / "labels/train/abo_a.txt") == [ad.PERSON]
    assert not (data / ad.HARMONIZE_MARKER).exists()
    assert (data / "harmonize_report.json").is_file()
    assert sorted(p.name for p in (data / "images/train").iterdir()) == ["abo_a.png"]


def test_a_failed_painted_write_keeps_the_original_and_train_refuses(tmp_path, monkeypatch):
    import cv2

    ta, args, data, src = _harmonize_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: False)
    with pytest.raises(SystemExit, match="cannot write"):
        ta.cmd_harmonize(args)
    img = data / "images/train/abo_a.png"
    assert img.is_symlink() and img.read_bytes() == src.read_bytes()
    assert (data / "labels/train/abo_a.txt").read_text() == ""  # no new label on an old image
    assert sorted(p.name for p in (data / "images/train").iterdir()) == ["abo_a.png"]
    assert (data / ad.HARMONIZE_MARKER).exists()
    with pytest.raises(SystemExit, match="harmonize"):
        ta.cmd_train(argparse.Namespace(data=data, work=tmp_path, name="x"))


def test_prepare_clears_a_stale_marker_and_tests_on_the_fixed_coco_split(tmp_path, monkeypatch):
    import train_archipelago as ta

    def coco_records(coco, keep=None, must_exist=True):
        val = [
            ad.ImageRecord(f"coco_{i:012d}", "coco", tmp_path / f"{i}.jpg", 10, 10, [])
            for i in range(60)
        ]
        return {"train2017": [], "val2017": val}

    monkeypatch.setattr(ta, "_read_abo", lambda a: [])
    monkeypatch.setattr(ta, "_coco_records", coco_records)
    monkeypatch.setattr(ad, "fix_image_sizes", lambda recs: 0)
    data = tmp_path / "ds"
    data.mkdir()
    (data / "manifest.json").write_text("{}")
    (data / ta.PREPARED_FOR).write_text(str(data.absolute()))
    (data / ad.HARMONIZE_MARKER).write_text("")
    args = argparse.Namespace(
        abo=tmp_path / "abo", coco=tmp_path / "coco", data=data, limit=0, seed=7, copy=False
    )
    ta.cmd_prepare(args)
    assert not (data / ad.HARMONIZE_MARKER).exists()
    got = {e["key"]: e["split"] for e in ad.load_manifest(data)["images"]}

    def split(seed):
        recs = coco_records(None)["val2017"]
        for r in recs:
            r.split = "val"
        ad.split_coco_val(recs, seed=seed)
        return {r.key: r.split for r in recs}

    # --seed 7 picks the training images, but the test images are the default
    # run's (seed 0), so every committed score stays comparable.
    assert ta.EVAL_SPLIT_SEED == 0 and got == split(0) and got != split(7)
    defaults = {}
    monkeypatch.setattr(ta, "cmd_prepare", lambda a: defaults.update(seed=a.seed))
    ta.main(["prepare", "--abo", str(tmp_path / "abo.zip")])
    assert defaults["seed"] == ta.EVAL_SPLIT_SEED


def _files(folder):
    """The folder's files, without export's lock files."""
    return sorted(p.name for p in folder.iterdir() if not p.name.endswith(".export-lock"))


def _export_setup(tmp_path, monkeypatch, nc=5, valid=True):
    import train_archipelago as ta

    stock = tmp_path / "best.onnx"
    stock.write_text("stock")
    weights = tmp_path / "best.pt"
    weights.write_text("NEWPT")
    model = types.SimpleNamespace(
        names=dict(enumerate(ad.CLASS_NAMES)), export=lambda **kw: str(stock)
    )
    monkeypatch.setattr(ta, "_yolo", lambda w: model)

    def convert(src, out, force, imgsz):
        Path(out).write_text("NEW")
        return 100, nc

    def validate(src, out, imgsz):
        if not valid:
            raise SystemExit("VALIDATION FAILED: 3 label mismatches")

    conv = types.ModuleType("convert_to_deepstream")
    conv.convert, conv.validate = convert, validate
    monkeypatch.setitem(sys.modules, "convert_to_deepstream", conv)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    (deploy / "archipelago.onnx").write_text("OLD")
    (deploy / "archipelago.pt").write_text("OLDPT")
    args = argparse.Namespace(
        weights=weights,
        work=tmp_path,
        name="archipelago",
        imgsz=768,
        out=deploy / "archipelago.onnx",
        pt_out=deploy / "archipelago.pt",
    )
    return ta, args, deploy


@pytest.mark.parametrize("nc, valid", [(5, False), (80, True)])
def test_a_failed_export_keeps_the_old_model(tmp_path, monkeypatch, nc, valid):
    ta, args, deploy = _export_setup(tmp_path, monkeypatch, nc=nc, valid=valid)
    with pytest.raises(SystemExit):
        ta.cmd_export(args)
    assert (deploy / "archipelago.onnx").read_text() == "OLD"
    assert (deploy / "archipelago.pt").read_text() == "OLDPT"
    assert _files(deploy) == ["archipelago.onnx", "archipelago.pt"]


def test_a_failed_weights_copy_publishes_none_of_the_export(tmp_path, monkeypatch):
    ta, args, deploy = _export_setup(tmp_path, monkeypatch)

    def copy(src, dst):
        Path(dst).write_text("PART")
        raise OSError("disk full")

    monkeypatch.setattr(ta.shutil, "copyfile", copy)
    with pytest.raises(OSError):
        ta.cmd_export(args)
    assert (deploy / "archipelago.onnx").read_text() == "OLD"
    assert (deploy / "archipelago.pt").read_text() == "OLDPT"
    assert _files(deploy) == ["archipelago.onnx", "archipelago.pt"]


def test_a_checked_export_replaces_the_model(tmp_path, monkeypatch):
    ta, args, deploy = _export_setup(tmp_path, monkeypatch)
    ta.cmd_export(args)
    assert (deploy / "archipelago.onnx").read_text() == "NEW"
    assert (deploy / "archipelago.pt").read_text() == "NEWPT"
    assert (deploy / "labels_archipelago.txt").read_text().split() == ad.CLASS_NAMES
    assert _files(deploy) == [
        "archipelago.onnx",
        "archipelago.pt",
        "labels_archipelago.txt",
    ]


def test_export_writes_under_the_work_dir_unless_told_where(tmp_path, monkeypatch):
    import train_archipelago as ta

    seen = []
    monkeypatch.setattr(ta, "cmd_export", lambda a: seen.append((a.out, a.pt_out)))
    monkeypatch.setattr(ta, "cmd_all", lambda a: seen.append((a.out, a.pt_out)))
    work = tmp_path.resolve()
    ta.main(["export", "--work", str(work)])
    ta.main(["all", "--work", str(work), "--abo", str(work / "abo.zip")])
    default = (work / "export" / "archipelago.onnx", work / "export" / "archipelago.pt")
    assert seen == [default, default]
    ta.main(["export", "--work", str(work), "--out", str(work / "x.onnx")])
    assert seen[-1] == (work / "x.onnx", default[1])


def test_evaluate_writes_strict_json(tmp_path, monkeypatch):
    import train_archipelago as ta

    src = tmp_path / "a.jpg"
    src.write_bytes(b"x")
    rec = ad.ImageRecord("abo_a", "abo", src, 200, 100, [B(ad.SHIP, 0, 0, 100, 100)], split="test")
    data = tmp_path / "ds"
    ad.write_dataset([rec], data)

    class _L(list):
        def tolist(self):
            return list(self)

    boxes = types.SimpleNamespace(xyxy=_L([[0, 0, 100, 100]]), conf=_L([0.9]), cls=_L([3]))
    model = types.SimpleNamespace(
        predict=lambda source, **kw: [types.SimpleNamespace(boxes=boxes) for _ in source]
    )
    loaded = []
    monkeypatch.setattr(ta, "_yolo", lambda w: loaded.append(w) or model)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"WEIGHTS")
    args = argparse.Namespace(
        data=data,
        split="test",
        model=[f"archipelago={weights}", "coco=yolo11n.pt"],
        imgsz=768,
        device="cpu",
        conf=0.35,
        out=None,
    )
    ta.cmd_evaluate(args)
    text = (data / "evaluation_test.json").read_text()

    def strict(c):
        raise ValueError(f"not JSON: {c}")

    whole = json.loads(text, parse_constant=strict)
    report = whole[f"archipelago={weights}"]
    assert whole["weights_sha256"] == {
        f"archipelago={weights}": ta._sha256(weights),  # the bytes scored
        "coco=yolo11n.pt": None,  # a stock name, not a file here
    }
    assert loaded[0] != str(weights) and loaded[1] == "yolo11n.pt"  # scored a private copy
    assert report["abo/vessel"]["recall"] == 1.0
    assert report["abo/buoy"]["ap50"] is None and report["abo/buoy"]["n_gt"] == 0


def test_json_safe_turns_undefined_metrics_into_null():
    nan, inf = float("nan"), float("inf")
    value = {"a": nan, "b": [inf, 1.5, (-inf, 2)], "c": {"d": 0.25, "e": 3, "f": "x"}}
    assert ad.json_safe(value) == {"a": None, "b": [None, 1.5, [None, 2]], "c": value["c"]}
    assert ad.json_safe(np.float64("nan")) is None and ad.json_safe(np.float64(0.5)) == 0.5
    json.dumps(ad.json_safe(value), allow_nan=False)
    assert math.isnan(value["a"])  # the input is not changed


def test_image_resolver_matches_whole_folder_names_and_refuses_to_guess(tmp_path):
    for rel in ("a/b/img/f.jpg", "xb/img/f.jpg", "xb/img/g.jpg", "c/g.jpg"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    for rel in ("p/b/img/h.jpg", "q/b/img/h.jpg"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    resolve = ad.image_resolver([tmp_path])
    ann = tmp_path / "ann"
    # "xb/img" ends with the string "b/img" but is not the folder b/img.
    assert resolve("b/img/f.jpg", ann) == tmp_path / "a/b/img/f.jpg"
    assert resolve("b/img/g.jpg", ann) is None  # only xb/img/g.jpg and c/g.jpg
    assert resolve("b/img/h.jpg", ann) is None  # two equal matches: no guess
    assert resolve("p/b/img/h.jpg", ann) == tmp_path / "p/b/img/h.jpg"  # direct lookup


def test_dataset_keys_never_collide_with_suffixed_ones(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    names = ["cam/a.png", "cam/a_1.png", "cam_a.png"]
    for i, n in enumerate(names):
        (src / f"{i}.png").write_bytes(n.encode())

    def recs(order):
        return [
            ad.ImageRecord(
                ad.coco_key("src", names[i]), "abo", src / f"{i}.png", 10, 10, [], "train"
            )
            for i in order
        ]

    for order, want in (
        ((0, 1, 2), ["src_cam_a", "src_cam_a_1", "src_cam_a_2"]),
        ((0, 2, 1), ["src_cam_a", "src_cam_a_1", "src_cam_a_1_1"]),
    ):
        out = tmp_path / f"ds{order}"
        manifest = ad.write_dataset(recs(order), out)
        assert [e["key"] for e in manifest["images"]] == want
        files = sorted((out / "images/train").iterdir())
        assert len(files) == 3 and len({f.read_bytes() for f in files}) == 3


def test_restore_puts_back_a_painted_copy_whatever_its_timestamp(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"original")
    out = tmp_path / "ds"
    manifest = ad.write_dataset(
        [ad.ImageRecord("abo_a", "abo", src, 10, 10, [], split="train")], out, copy=True
    )
    img = out / "images/train/abo_a.jpg"
    img.write_bytes(b"painted")
    os.utime(img, (0, 0))  # older than the original: mtime says "unchanged"
    ad.restore(out, manifest)
    assert not img.is_symlink() and img.read_bytes() == b"original"


def test_paint_out_protects_a_label_from_all_regions_together_as_painted():
    assert ad._union_area([(0, 0, 10, 10), (5, 5, 15, 15)]) == 175
    boat = [B(ad.BOAT, 0, 0, 100, 100)]  # protect 0.1: at most 1000 px of it
    # Each hides ~6% (padded: 805 and 910 px), but together 1715 px: only one is painted.
    a, b = B(-1, 0, 0, 20, 30), B(-1, 60, 0, 80, 30)
    h = ad.harmonize(boat, "lars", fixed_ignore=[a, b])
    assert [r.xyxy() for r in h.ignore] == [a.xyxy()]
    assert h.changes["ignore skipped (covers a label)"] == 1
    # 990 px as given, but paint_out grows it to 35 x 38 = 1330 px: not painted.
    h = ad.harmonize(boat, "lars", fixed_ignore=[B(-1, 0, 0, 30, 33)])
    assert h.ignore == []
    assert ad.paint_rect(B(-1, 0, 0, 30, 33)) == (0, 0, 35, 38)


def test_type_accuracy_is_scored_only_where_the_label_has_a_type():
    gt = {
        "c": ("coco", [B(ad.BOAT, 0, 0, 100, 100)]),  # COCO "boat": no type
        "a": ("abo", [B(ad.SHIP, 0, 0, 100, 100)]),
    }
    preds = {"c": [P("sailboat", 0.9, 0, 0, 100, 100)], "a": [P("boat", 0.9, 0, 0, 100, 100)]}
    r = ad.evaluate(gt, preds)
    assert r["coco/vessel"]["recall"] == 1.0 and math.isnan(r["coco/vessel"]["type_acc"])
    assert r["abo/vessel"]["type_acc"] == 0.0


def test_water_scenes_fetch_the_annotations_zip_when_captions_are_missing(tmp_path, monkeypatch):
    import train_archipelago as ta

    monkeypatch.setattr(ta, "COCO_ANN_SHA256", None)  # a fake zip
    caps = {
        "images": [{"id": 1, "file_name": "000000000001.jpg"}],
        "annotations": [{"image_id": 1, "caption": "a man swimming in the sea"}] * 2,
    }
    fetched = []

    def download(url, dest):
        fetched.append(url)
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("annotations/captions_train2017.json", json.dumps(caps))

    monkeypatch.setattr(ta, "_download", download)
    coco = tmp_path / "coco"
    (coco / "annotations").mkdir(parents=True)  # instances there, captions not
    zpath = coco / "annotations_trainval2017.zip"
    assert ta._water_scenes(coco, zpath) == {"coco_000000000001"}
    assert fetched == [ta.COCO_ANN_URL]
    zpath.unlink()  # captions now extracted: no download needed
    assert ta._water_scenes(coco, zpath) == {"coco_000000000001"} and len(fetched) == 1


def test_reselect_writes_a_selection_in_the_recipes_shape(tmp_path, monkeypatch):
    import train_archipelago as ta

    coco = tmp_path / "coco"
    for f, _ in ta.COCO_SETS:
        (coco / "annotations").mkdir(parents=True, exist_ok=True)
        (coco / "annotations" / f"instances_{f}.json").write_text("{}")

    def records(coco_dir, keep=None, must_exist=True):
        def rec(folder, i, cls):
            key = f"coco_{folder}_{i}"
            return ad.ImageRecord(
                key, "coco", coco / folder / f"{i}.jpg", 10, 10, [B(cls, 0, 0, 5, 5)]
            )

        return {
            f: [rec(f, i, ad.BOAT if i < 2 else ad.PERSON) for i in range(8)]
            for f, _ in ta.COCO_SETS
        }

    monkeypatch.setattr(ta, "_coco_records", records)
    monkeypatch.setattr(ta, "_download", lambda url, dest: None)
    args = argparse.Namespace(
        coco=coco, reselect=True, person_images=3, val_person_images=1, seed=0, limit=2
    )
    ta.cmd_fetch_coco(args)
    committed = json.loads(ta.COCO_RECIPE.read_text())
    new = json.loads((coco / ta.COCO_RECIPE.name).read_text())
    assert set(new) == set(committed) and set(new["params"]) >= set(committed["params"])
    assert new["about"] == committed["about"] and new["annotations"]["url"] == ta.COCO_ANN_URL
    assert len(new["images"]["train2017"]) == 5 and len(new["images"]["val2017"]) == 3
    selection = json.loads((coco / "selection.json").read_text())  # prepare's, cut by --limit
    assert len(selection["train2017"]) == 2


# ── ABOships-PLUS split by recording day ───────────────────────────────────────
def test_recording_day_groups_the_pieces_of_one_days_recording():
    assert ad.recording_day("201806260750_003.png") == "20180626"
    assert ad.recording_day("201806260801_000.png") == "20180626"
    assert ad.recording_day("harbour_clip_12.jpg") == "harbour_clip"


def test_group_split_keeps_groups_whole_and_near_the_ratios():
    sizes = {f"d{i:02d}": 400 + 37 * i for i in range(13)}
    split = ad.group_split(sizes)
    days = [d for s in ad.SPLITS for d in split[s]]
    assert sorted(days) == sorted(sizes)  # every group once, none split
    total = sum(sizes.values())
    share = {s: sum(sizes[d] for d in split[s]) / total for s in ad.SPLITS}
    assert abs(share["test"] - 0.15) < 0.03 and abs(share["val"] - 0.15) < 0.03
    assert ad.group_split(sizes) == split  # stable
    many = {f"v{i:03d}": 40 + i % 9 for i in range(200)}  # the dealing path
    split = ad.group_split(many)
    assert sorted(d for s in ad.SPLITS for d in split[s]) == sorted(many)
    total = sum(many.values())
    assert abs(sum(many[d] for d in split["test"]) / total - 0.15) < 0.02


def test_committed_day_split_is_disjoint_and_matches_its_generator(tmp_path):
    import train_archipelago as ta

    recipe = json.loads(ta.ABO_DAY_RECIPE.read_text())
    splits = recipe["splits"]
    days = [d for s in ad.SPLITS for d in splits[s]]
    assert len(days) == len(set(days))  # no day in two splits
    published = json.loads(ta.ABO_RECIPE.read_text())["splits"]
    every = {ad.recording_day(n) for v in published.values() for n in v}
    assert set(days) == every
    out = tmp_path / "day.json"
    ta.cmd_abo_day_split(argparse.Namespace(seed=recipe["seed"], out=out))
    assert json.loads(out.read_text()) == recipe  # regenerating gives the committed file


def _abo_record(name, split):
    return ad.ImageRecord(
        key=name, source="abo", path=Path("/x") / name, width=10, height=10, boxes=[], split=split
    )


def test_day_split_moves_whole_days_and_published_keeps_the_dataset_split():
    import train_archipelago as ta

    splits = json.loads(ta.ABO_DAY_RECIPE.read_text())["splits"]
    test_day, train_day = splits["test"][0], splits["train"][0]
    recs = [
        _abo_record(f"{test_day}0750_001.png", "train"),  # published: train
        _abo_record(f"{test_day}1210_007.png", "test"),
        _abo_record(f"{train_day}0801_000.png", "test"),
        _abo_record("209901010000_001.png", "val"),  # a day the recipe lacks
        _abo_record("209901010012_002.png", "train"),
    ]
    ta._apply_day_split(recs)
    assert [r.split for r in recs[:3]] == ["test", "test", "train"]
    assert recs[3].split == recs[4].split  # an unknown day still stays whole
    assert {r.group for r in recs[:2]} == {test_day}


def test_prepare_and_all_split_by_day_unless_told_published(monkeypatch):
    import train_archipelago as ta

    seen = []
    monkeypatch.setattr(ta, "cmd_prepare", lambda a: seen.append(a.abo_split))
    ta.main(["prepare", "--abo", "x.zip"])
    ta.main(["prepare", "--abo", "x.zip", "--abo-split", "published"])
    assert seen == ["day", "published"]


def test_a_coco_annotations_zip_that_is_not_the_official_one_is_refused(tmp_path, monkeypatch):
    import train_archipelago as ta

    coco = tmp_path / "coco"
    coco.mkdir()
    zpath = coco / "annotations_trainval2017.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("annotations/instances_val2017.json", "{}")
    assert ta.COCO_ANN_URL.startswith("https://")
    with pytest.raises(SystemExit, match="not the official"):
        ta._ensure_annotations(coco, zpath, ["annotations/instances_val2017.json"])
    assert not (coco / "annotations").exists()  # nothing extracted
    monkeypatch.setattr(ta, "COCO_ANN_SHA256", ta._sha256(zpath))
    ta._ensure_annotations(coco, zpath, ["annotations/instances_val2017.json"])
    assert (coco / "annotations/instances_val2017.json").is_file()


# ── the dataset lock and its unfinished-rewrite marker ─────────────────────────
# The holder as it wrote itself, or (where the OS will not let the locked file
# be read, as on Windows) "another run"; either way the dataset is named in use.
HELD_BY = r"(?:{} \(pid \d+\)|another run) is using this dataset"


def _try_lock_elsewhere(data):
    """Try the lock from another process; returns its exit code and output."""
    import subprocess

    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import archipelago_data as ad\n"
        "with ad.dataset_lock(sys.argv[2], 'harmonize'): print('got it')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, str(TRAINING), str(data)], capture_output=True, text=True
    )
    return r.returncode, r.stdout + r.stderr


def test_one_run_at_a_time_holds_the_dataset(tmp_path):
    data = tmp_path / "ds"
    with ad.dataset_lock(data, "teacher"):
        with ad.dataset_lock(data, "train"):  # re-entrant within one process (all)
            pass
        assert str(ad.lock_path(data)) in ad._HELD  # the inner exit kept the outer hold
        code, out = _try_lock_elsewhere(data)
        assert code != 0 and re.search(HELD_BY.format("teacher"), out)
    code, out = _try_lock_elsewhere(data)  # released on exit
    assert code == 0 and "got it" in out
    assert ad.lock_path(data).parent == tmp_path  # beside the dataset, not in it


def test_rewrites_need_the_lock(tmp_path):
    with pytest.raises(RuntimeError, match="without holding"):
        ad.mark_writing(tmp_path, "harmonize")
    with ad.dataset_lock(tmp_path, "harmonize"):
        ad.mark_writing(tmp_path, "harmonize")
        assert ad.dataset_mark(tmp_path) == "harmonize"
        ad.mark_done(tmp_path)
        assert ad.dataset_mark(tmp_path) is None


def test_train_refuses_only_a_dataset_left_part_rewritten(tmp_path):
    for text, refused in (
        ("harmonize", True),
        ("teacher", True),  # stopped during restore
        ("train", False),  # train redoes its own repeats
        ("teacher 123 abc writing", True),  # the previous "step pid id phase" format
        ("teacher 123 abc reading", False),  # ... stopped after its rewrite had finished
        ("harmonize started; rerun it before train", True),  # the first format
    ):
        (tmp_path / ad.HARMONIZE_MARKER).write_text(text + "\n")
        if refused:
            with pytest.raises(SystemExit, match="did not finish"):
                ad.check_trainable(tmp_path)
        else:
            ad.check_trainable(tmp_path)


def test_a_teacher_stopped_during_restore_leaves_a_dataset_train_refuses(tmp_path, monkeypatch):
    import train_archipelago as ta

    def boom(*a):
        raise RuntimeError("stopped")

    monkeypatch.setattr(ad, "load_manifest", lambda d: {"images": []})
    monkeypatch.setattr(ad, "restore", boom)
    with pytest.raises(RuntimeError):
        ta.cmd_teacher(argparse.Namespace(data=tmp_path, work=tmp_path))
    assert ad.dataset_mark(tmp_path) == "teacher"
    assert not ad._HELD  # the lock went with the run
    with pytest.raises(SystemExit, match="did not finish"):
        ta.cmd_train(argparse.Namespace(data=tmp_path, work=tmp_path, name="x"))


def _prepare_args(tmp_path, monkeypatch, data):
    """prepare with one ABOships image; set ``args.key`` to change the image it reads."""
    import train_archipelago as ta

    def read_abo(a):
        (tmp_path / f"{a.key}.jpg").write_bytes(a.key.encode())
        rec = ad.ImageRecord(a.key, "abo", tmp_path / f"{a.key}.jpg", 10, 10, [])
        rec.split, rec.group = "train", a.key
        return [rec]

    monkeypatch.setattr(ta, "_read_abo", read_abo)
    monkeypatch.setattr(ta, "_coco_records", lambda coco, keep=None, must_exist=True: {})
    monkeypatch.setattr(ta, "COCO_SETS", [])
    monkeypatch.setattr(ta, "COCO_RECIPE", tmp_path / "none.json")
    monkeypatch.setattr(ta, "_select", lambda recs, a: {})
    monkeypatch.setattr(ad, "fix_image_sizes", lambda recs: 0)
    return ta, argparse.Namespace(
        abo=tmp_path / "abo",
        coco=tmp_path / "coco",
        data=data,
        limit=0,
        seed=0,
        copy=False,
        key="abo_old",
    )


def _dataset_keys(data):
    return sorted(p.stem for p in (data / "images/train").iterdir())


def _hidden(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".ds"))


def test_a_stopped_prepare_keeps_the_old_dataset_and_a_held_one_is_refused(tmp_path, monkeypatch):
    data = tmp_path / "ds"
    ta, args = _prepare_args(tmp_path, monkeypatch, data)
    ta.cmd_prepare(args)
    old = (data / "manifest.json").read_text()
    assert "path: " + str(data) in (data / "data.yaml").read_text()  # the final folder

    real = ad.write_dataset

    def stopped(records, out, **kw):
        real(records, out, **kw)
        assert "path: " + str(data) in (Path(out) / "data.yaml").read_text()  # before the swap
        raise KeyboardInterrupt  # files written, swap not reached

    monkeypatch.setattr(ad, "write_dataset", stopped)
    args.key = "abo_new"
    with pytest.raises(KeyboardInterrupt):
        ta.cmd_prepare(args)
    assert (data / "manifest.json").read_text() == old
    assert _dataset_keys(data) == ["abo_old"]  # nothing rewritten in place
    assert (data / "labels/train/abo_old.txt").is_file()
    assert not (data / "labels/train/abo_new.txt").exists()
    monkeypatch.setattr(ad, "write_dataset", real)
    ta.cmd_prepare(args)
    assert _dataset_keys(data) == ["abo_new"]
    assert _hidden(tmp_path) == [".ds.lock"]

    import subprocess

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; sys.path.insert(0, sys.argv[1]); import archipelago_data as ad\n"
            "with ad.dataset_lock(sys.argv[2], 'train'):\n"
            "    print('held', flush=True); time.sleep(30)",
            str(TRAINING),
            str(data),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        reads = []
        monkeypatch.setattr(ta, "_read_abo", lambda a: reads.append(a) or [])
        with pytest.raises(SystemExit, match=HELD_BY.format("train")):
            ta.cmd_prepare(args)
        assert reads == []  # refused before reading any input
        assert _dataset_keys(data) == ["abo_new"]
    finally:
        holder.kill()
        holder.wait()


def test_a_prepare_stopped_mid_swap_is_put_back_and_others_folders_are_left(tmp_path, monkeypatch):
    data = tmp_path / "ds"
    ta, args = _prepare_args(tmp_path, monkeypatch, data)
    ta.cmd_prepare(args)
    for name in (".ds.old", ".ds.preparing", ".ds.old-12345678"):  # not prepare's
        (tmp_path / name).mkdir()
        (tmp_path / name / "keep.txt").write_text("someone else's")

    real_rename = Path.rename

    def rename(self, target):
        if self.name.startswith(".ds.preparing-"):
            raise KeyboardInterrupt  # the old dataset moved aside, the new one not yet in
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    args.key = "abo_new"
    with pytest.raises(KeyboardInterrupt):
        ta.cmd_prepare(args)
    assert not data.exists()
    monkeypatch.setattr(Path, "rename", real_rename)

    real = ad.write_dataset

    def fails(records, out, **kw):
        real(records, out, **kw)
        raise OSError("disk full")

    monkeypatch.setattr(ad, "write_dataset", fails)
    with pytest.raises(OSError):
        ta.cmd_prepare(args)  # the retry fails too: the old dataset is back regardless
    assert _dataset_keys(data) == ["abo_old"]
    assert _hidden(tmp_path) == [".ds.lock", ".ds.old", ".ds.old-12345678", ".ds.preparing"]
    for name in (".ds.old", ".ds.preparing", ".ds.old-12345678"):
        assert (tmp_path / name / "keep.txt").read_text() == "someone else's"


def test_all_holds_the_lock_from_the_coco_selection_to_the_report(tmp_path, monkeypatch):
    import train_archipelago as ta

    data = tmp_path / "ds"
    held, seen = [], {}

    def step(name, result=None):
        def run(a):
            held.append((name, str(ad.lock_path(data)) in ad._HELD))
            return result

        return run

    monkeypatch.setattr(ta, "cmd_fetch_coco", step("fetch", {"val2017": {"coco_1"}}))
    monkeypatch.setattr(ta, "cmd_prepare", lambda a: seen.update(keep=a.coco_keep))
    for name in ("cmd_teacher", "cmd_harmonize", "cmd_train", "cmd_export", "cmd_evaluate"):
        monkeypatch.setattr(ta, name, step(name))
    monkeypatch.setattr(ta, "_check_distill", lambda a: None)
    args = argparse.Namespace(
        data=data,
        work=tmp_path,
        name="x",
        teacher_model="t.pt",
        teacher_epochs=1,
        coco_baseline="c.pt",
    )
    ta.cmd_all(args)
    assert all(h for _, h in held) and [n for n, _ in held][-1] == "cmd_evaluate"
    assert seen["keep"] == {"val2017": {"coco_1"}}  # its own selection, not selection.json
    assert not ad._HELD


def test_a_failed_lock_setup_closes_the_file(tmp_path, monkeypatch):
    real_write = os.write

    def write(fd, b):
        raise OSError("no space")

    monkeypatch.setattr(os, "write", write)
    with pytest.raises(OSError, match="no space"):
        with ad.dataset_lock(tmp_path / "ds", "train"):
            pass
    monkeypatch.setattr(os, "write", real_write)
    assert not ad._HELD
    code, out = _try_lock_elsewhere(tmp_path / "ds")  # a leaked descriptor would still hold it
    assert code == 0, out


def test_the_holder_message_survives_an_unreadable_lock_file(monkeypatch):
    def read(fd, n):
        raise PermissionError("locked region")

    monkeypatch.setattr(os, "read", read)
    assert ad._holder(0) == "another run"


def test_zip_members_are_extracted_whole_and_only_inside_the_folder(tmp_path):
    import train_archipelago as ta

    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("ann/x.json", "{}")
        z.writestr("../evil.json", "{}")
    out = tmp_path / "out"
    with zipfile.ZipFile(zpath) as z:
        assert ta._extract(z, "ann/x.json", out).read_text() == "{}"
        with pytest.raises(SystemExit, match="outside"):
            ta._extract(z, "../evil.json", out)
    assert not (tmp_path / "evil.json").exists()
    assert sorted(p.name for p in (out / "ann").iterdir()) == ["x.json"]  # no temp left


def test_a_retry_whose_inputs_are_gone_still_gets_the_old_dataset_back(tmp_path, monkeypatch):
    data = tmp_path / "ds"
    ta, args = _prepare_args(tmp_path, monkeypatch, data)
    ta.cmd_prepare(args)
    real_rename = Path.rename

    def rename(self, target):
        if self.name.startswith(".ds.preparing-"):
            raise KeyboardInterrupt
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    args.key = "abo_new"
    with pytest.raises(KeyboardInterrupt):
        ta.cmd_prepare(args)
    monkeypatch.setattr(Path, "rename", real_rename)
    assert not data.exists()

    def gone(a):
        raise SystemExit("--abo: no such file")

    monkeypatch.setattr(ta, "_read_abo", gone)
    with pytest.raises(SystemExit, match="no such file"):
        ta.cmd_prepare(args)
    assert _dataset_keys(data) == ["abo_old"]  # put back before the inputs were read


def test_only_the_backup_the_swap_record_names_is_put_back(tmp_path, monkeypatch):
    import train_archipelago as ta

    data = tmp_path / "ds"
    for name in (".ds.old-retired1", ".ds.old-current"):
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(name)
        (d / ta.PREPARED_FOR).write_text(str(data))
    os.utime(tmp_path / ".ds.old-retired1", (2e9, 2e9))  # the newer one is not the one
    ta._recover_dataset(data)
    assert not data.exists()  # no record: nothing is put back
    ta._swap_record(data).write_text(".ds.old-current")
    ta._recover_dataset(data)
    assert (data / "manifest.json").read_text() == ".ds.old-current"
    assert not ta._swap_record(data).exists()


def test_zip_members_outside_the_folder_are_refused_before_any_cached_copy(tmp_path):
    import train_archipelago as ta

    zpath = tmp_path / "abo.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("../outside.json", "{}")
    (tmp_path / "outside.json").write_text("{}")  # a "cached" copy outside the folder
    with pytest.raises(SystemExit, match="outside the extraction folder"):
        ta._abo_from_zip(zpath, tmp_path / "extract")


def test_export_refuses_outputs_that_collide(tmp_path, monkeypatch):
    ta, args, deploy = _export_setup(tmp_path, monkeypatch)
    for out, pt_out in (
        (deploy / "archipelago.onnx", deploy / "archipelago.onnx"),
        (deploy / "archipelago.onnx", deploy / "labels_archipelago.txt"),
    ):
        args.out, args.pt_out = out, pt_out
        with pytest.raises(SystemExit, match="three different files"):
            ta.cmd_export(args)
    assert (deploy / "archipelago.onnx").read_text() == "OLD"


def _staged(tmp_path, names=("a.pt", "b.txt", "c.onnx")):
    finals = [tmp_path / n for n in names]
    staged = []
    for f in finals:
        t = tmp_path / f".{f.name}.tmp"
        t.write_text("NEW")
        staged.append((t, f))
    return finals, staged


def test_a_failed_publish_puts_back_only_what_it_replaced(tmp_path, monkeypatch):
    import train_archipelago as ta

    finals, staged = _staged(tmp_path)
    finals[0].write_text("OLD")  # b.txt is new to this folder; c.onnx is never reached
    finals[2].write_text("OLD")
    (tmp_path / ".c.previous.onnx").write_text("someone's")  # a backup-like name: kept
    real = os.replace

    def replace(src, dst):
        if Path(dst).name == "c.onnx" and Path(src).name.endswith(".tmp"):
            raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(ta.os, "replace", replace)
    with pytest.raises(OSError):
        ta._publish(staged)
    monkeypatch.setattr(ta.os, "replace", real)
    assert finals[0].read_text() == "OLD" and not finals[1].exists()
    assert finals[2].read_text() == "OLD"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".c.previous.onnx", "a.pt", "c.onnx"]
    for t, f in staged:
        t.write_text("NEW")
    ta._publish(staged)
    assert [f.read_text() for f in finals] == ["NEW", "NEW", "NEW"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".c.previous.onnx",
        "a.pt",
        "b.txt",
        "c.onnx",
    ]


def test_an_interrupt_just_after_a_rename_still_rolls_it_back(tmp_path, monkeypatch):
    import train_archipelago as ta

    finals, staged = _staged(tmp_path)
    for f in finals:
        f.write_text("OLD")
    real = os.replace

    def replace(src, dst):
        real(src, dst)
        if Path(dst).name == "b.txt" and Path(src).name.endswith(".tmp"):
            raise KeyboardInterrupt  # Ctrl-C after b.txt is in place, before the next line

    monkeypatch.setattr(ta.os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        ta._publish(staged)
    assert [f.read_text() for f in finals] == ["OLD", "OLD", "OLD"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pt", "b.txt", "c.onnx"]


def test_a_failed_restore_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    import train_archipelago as ta

    finals, staged = _staged(tmp_path)
    for f in finals:
        f.write_text("OLD")
    real = os.replace

    def replace(src, dst):
        if Path(dst).name == "c.onnx" and Path(src).name.endswith(".tmp"):
            raise OSError("disk full")
        if Path(dst).name == "b.txt" and ".previous" in Path(src).name:
            raise OSError("read-only")  # b.txt, restored first, cannot be put back
        return real(src, dst)

    monkeypatch.setattr(ta.os, "replace", replace)
    with pytest.raises(OSError, match="disk full"):
        ta._publish(staged)
    assert finals[0].read_text() == "OLD"  # restored after b.txt failed
    assert finals[1].read_text() == "NEW" and finals[2].read_text() == "OLD"
    assert "could not restore" in capsys.readouterr().err
    kept = [p for p in tmp_path.iterdir() if ".previous" in p.name]
    assert [p.name.startswith(".b.") for p in kept] == [True]  # b.txt's old file, kept
    assert kept[0].read_text() == "OLD"


def test_export_reads_one_private_copy_and_keeps_out_when_names_clash(tmp_path, monkeypatch):
    ta, args, deploy = _export_setup(tmp_path, monkeypatch, valid=False)
    weights = deploy / "archipelago.pt"  # the checkpoint beside --out, same stem
    loaded = []

    def yolo(w):
        loaded.append(w)

        def export(**kw):  # Ultralytics writes the stock ONNX beside the weights
            stock = Path(w).with_suffix(".onnx")
            stock.write_text("stock")
            return str(stock)

        return types.SimpleNamespace(names=dict(enumerate(ad.CLASS_NAMES)), export=export)

    monkeypatch.setattr(ta, "_yolo", yolo)
    args.weights = weights
    with pytest.raises(SystemExit):
        ta.cmd_export(args)
    assert (deploy / "archipelago.onnx").read_text() == "OLD"  # not the stock export
    assert Path(loaded[0]).parent != deploy and not Path(loaded[0]).exists()  # private, gone


def test_a_backup_never_overwrites_and_a_failed_copy_leaves_nothing(tmp_path, monkeypatch):
    import train_archipelago as ta

    final = tmp_path / "a.pt"
    final.write_text("OLD")
    taken = tmp_path / f".a.{'0' * 32}.previous.pt"
    taken.write_text("someone's")
    ids = iter([types.SimpleNamespace(hex="0" * 32), types.SimpleNamespace(hex="1" * 32)])
    monkeypatch.setattr(ta.uuid, "uuid4", lambda: next(ids))
    prev = ta._backup(final)  # the first name is taken: another is used
    assert taken.read_text() == "someone's" and prev.name == f".a.{'1' * 32}.previous.pt"
    prev.unlink()

    def no_links(src, dst):
        raise PermissionError("no hard links on this filesystem")

    def broken(src, dst, length=0):
        dst.write(b"PA")
        raise OSError("disk full")

    monkeypatch.setattr(ta.uuid, "uuid4", lambda: types.SimpleNamespace(hex="2" * 32))
    monkeypatch.setattr(ta.os, "link", no_links)
    monkeypatch.setattr(ta.shutil, "copyfileobj", broken)
    with pytest.raises(OSError, match="disk full"):
        ta._backup(final)
    assert sorted(p.name for p in tmp_path.iterdir()) == [taken.name, "a.pt"]


def test_a_symlink_to_a_runs_checkpoint_is_that_run(tmp_path):
    import train_archipelago as ta

    ckpt = tmp_path / "runs" / "x" / "weights" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("w")
    link = tmp_path / "elsewhere" / "best.pt"
    link.parent.mkdir()
    link.symlink_to(ckpt)
    args = argparse.Namespace(work=tmp_path)
    assert ta._managed_runs(args, link) == ["x"]


def test_a_symlinked_run_folder_holds_the_name_its_trainer_locks(tmp_path):
    import train_archipelago as ta

    real = tmp_path / "runs" / "y" / "weights" / "best.pt"
    real.parent.mkdir(parents=True)
    real.write_text("w")
    (tmp_path / "runs" / "x").symlink_to(tmp_path / "runs" / "y")
    args = argparse.Namespace(work=tmp_path)
    # train --name x holds runs/.x.lock while writing into y, and train --name y
    # holds .y.lock: an export by any of these paths must meet both
    assert ta._managed_runs(args, tmp_path / "runs/x/weights/best.pt") == ["x", "y"]
    link = tmp_path / "elsewhere.pt"
    link.symlink_to(tmp_path / "runs/x/weights/best.pt")
    assert ta._managed_runs(args, link) == ["x", "y"]
    assert ta._managed_runs(args, real) == ["x", "y"]


def test_runs_and_crops_stay_out_of_the_dataset(tmp_path, monkeypatch):
    import train_archipelago as ta

    def args(data, work=tmp_path):
        return argparse.Namespace(data=data, work=work, coco=tmp_path / "coco")

    ta._check_not_inside_dataset(args(tmp_path / "ds"))  # beside them: fine
    for data, match in (
        (tmp_path / "runs", "inside .*runs"),
        (tmp_path / "runs" / "x" / "ds", "inside .*runs"),
        (tmp_path / "seadronessee_crops", "SeaDronesSee crops"),
    ):
        with pytest.raises(SystemExit, match=match):
            ta._check_not_inside_dataset(args(data))
    ta._check_not_inside_dataset(args(tmp_path / "runs_other"))  # a sibling, not inside


def test_export_of_a_named_runs_checkpoint_holds_that_run(tmp_path, monkeypatch):
    ta, args, deploy = _export_setup(tmp_path, monkeypatch)
    ckpt = tmp_path / "runs" / "other" / "weights" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("NEWPT")
    args.weights = ckpt
    held = []
    run = tmp_path / "runs" / "other"
    monkeypatch.setattr(
        ta, "_export", lambda a, w, labels: held.append(str(ad.lock_path(run)) in ad._HELD)
    )
    ta.cmd_export(args)
    assert held == [True] and not ad._HELD
    assert ta._managed_runs(args, ckpt) == ["other"]
    assert ta._managed_runs(args, tmp_path / "elsewhere.pt") == []


def test_two_exports_to_one_place_take_turns(tmp_path, monkeypatch):
    import subprocess

    ta, args, deploy = _export_setup(tmp_path, monkeypatch)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; sys.path.insert(0, sys.argv[1]); import train_archipelago as ta\n"
            "from pathlib import Path\n"
            "with ta._destination_lock(Path(sys.argv[2]), 'export'):\n"
            "    print('held', flush=True); time.sleep(30)",
            str(TRAINING),
            str(deploy / "archipelago.pt"),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "TMPDIR": str(tmp_path / "elsewhere")},  # another temp folder
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(SystemExit, match="is using this export destination"):
            ta.cmd_export(args)
        assert (deploy / "archipelago.onnx").read_text() == "OLD"
    finally:
        holder.kill()
        holder.wait()
    ta.cmd_export(args)  # free again
    assert (deploy / "archipelago.onnx").read_text() == "NEW"


def test_prepare_replaces_only_its_own_dataset_and_keeps_inputs_out_of_it(tmp_path, monkeypatch):
    data = tmp_path / "ds"
    ta, args = _prepare_args(tmp_path, monkeypatch, data)
    data.mkdir()
    (data / "manifest.json").write_text("{}")  # a manifest alone proves nothing
    with pytest.raises(SystemExit, match="not a dataset prepare wrote"):
        ta.cmd_prepare(args)
    assert (data / "manifest.json").read_text() == "{}"
    (data / "manifest.json").unlink()
    ta.cmd_prepare(args)  # an empty folder is fine
    assert _dataset_keys(data) == ["abo_old"]
    for attr, inside in (("work", data), ("coco", data / "coco"), ("abo_extract", data / "x")):
        bad = argparse.Namespace(**{**vars(args), attr: inside})
        with pytest.raises(SystemExit, match="inside --data"):
            ta.cmd_prepare(bad)
    args.work = tmp_path  # --data inside --work is the normal layout
    ta.cmd_prepare(args)


def test_each_aboships_zip_gets_its_own_cache_and_members_keep_their_names(tmp_path):
    import train_archipelago as ta

    zips = []
    for i in range(2):
        z = tmp_path / f"abo{i}.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("ann/a.json", "{}")
            f.writestr("deep/dir/img.png", f"image {i}")
        zips.append(z)
    caches = {ta._file_tag(z) for z in zips}
    assert len(caches) == 2  # one cache folder per archive
    files, resolve, extract = ta._abo_from_zip(zips[1], tmp_path / "cache")
    path = resolve("img.png", tmp_path)
    extract([path])
    assert path.read_text() == "image 1" and path.parent.name == "dir"


def test_train_and_export_hold_their_run_folder(tmp_path, monkeypatch):
    import train_archipelago as ta

    run = tmp_path / "runs" / "x"
    held = []

    def step(*a):
        held.append(str(ad.lock_path(run)) in ad._HELD)
        code, out = _try_lock_elsewhere(run)  # another process, same --work and run name
        held.append(code != 0 and "is using this dataset" in out)

    monkeypatch.setattr(ta, "_check_distill", lambda a: None)
    monkeypatch.setattr(ad, "load_manifest", lambda d: {"images": []})
    monkeypatch.setattr(ta, "_train_model", step)
    monkeypatch.setattr(ta, "_export", step)
    args = argparse.Namespace(
        data=tmp_path / "ds",
        work=tmp_path,
        name="x",
        weights=None,
        out=tmp_path / "export" / "archipelago.onnx",
        pt_out=tmp_path / "export" / "archipelago.pt",
    )
    ta.cmd_train(args)
    ta.cmd_export(args)
    assert held == [True, True, True, True] and not ad._HELD


class _Response:
    """urlopen's response: ``body`` read in one go, then ``fail`` raised if set."""

    def __init__(self, body, length=None, fail=None):
        self.chunks = [body] + ([fail] if fail else [])
        self.headers = {"Content-Length": str(length)} if length is not None else {}

    def read(self, n=-1):
        if not self.chunks:
            return b""
        c = self.chunks.pop(0)
        if isinstance(c, BaseException):
            raise c
        return c

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _download_with(monkeypatch, responses):
    import train_archipelago as ta

    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return responses.pop(0)

    monkeypatch.setattr(ta.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(ta.time, "sleep", lambda s: None)
    return ta, calls


def test_a_failed_download_leaves_no_part_file_behind(tmp_path, monkeypatch):
    ta, calls = _download_with(
        monkeypatch,
        [_Response(b"half", fail=OSError("connection reset")) for _ in range(2)],
    )
    with pytest.raises(SystemExit, match="download failed"):
        ta._download("https://example.invalid/x.zip", tmp_path / "x.zip", retries=2)
    assert len(calls) == 2 and list(tmp_path.iterdir()) == []
    assert ta._part(tmp_path / "a.jpg") != ta._part(tmp_path / "a.jpg")
    assert ta._part(tmp_path / "a.jpg").suffix == ".jpg"


def test_a_cut_off_download_is_retried_and_only_a_whole_one_kept(tmp_path, monkeypatch):
    ta, calls = _download_with(
        monkeypatch, [_Response(b"half", length=8), _Response(b"complete", length=8)]
    )
    ta._download("https://example.invalid/x.zip", tmp_path / "x.zip", retries=2)
    assert len(calls) == 2 and (tmp_path / "x.zip").read_bytes() == b"complete"
    assert [p.name for p in tmp_path.iterdir()] == ["x.zip"]
    ta, calls = _download_with(monkeypatch, [_Response(b"no length header")])
    ta._download("https://example.invalid/y.zip", tmp_path / "y.zip", retries=1)
    assert (tmp_path / "y.zip").read_bytes() == b"no length header"


def test_ctrl_c_during_a_download_stops_and_leaves_nothing(tmp_path, monkeypatch):
    ta, calls = _download_with(
        monkeypatch, [_Response(b"half", fail=KeyboardInterrupt()), _Response(b"x")]
    )
    with pytest.raises(KeyboardInterrupt):
        ta._download("https://example.invalid/x.zip", tmp_path / "x.zip", retries=3)
    assert len(calls) == 1 and list(tmp_path.iterdir()) == []  # not retried


def test_restore_drops_the_harmonize_report(tmp_path):
    (tmp_path / "harmonize_report.json").write_text("{}")
    ad.restore(tmp_path, {"images": []})
    assert not (tmp_path / "harmonize_report.json").exists()
