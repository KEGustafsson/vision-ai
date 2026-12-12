"""training/archipelago_data.py: merging COCO with ABOships-PLUS.

The training itself needs a GPU and the real datasets; every decision about what
the model is taught is made here, in plain functions, and pinned by these tests.
"""

import json
import sys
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
