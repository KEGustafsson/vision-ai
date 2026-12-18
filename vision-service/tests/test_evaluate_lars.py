"""training/evaluate_lars.py: scoring models on LaRS, images no model trained on.

The real dataset is licensed for local research use only, so these tests build a
tiny LaRS-shaped panoptic file and pin the reading and scoring rules.
"""

import json
import math
import sys
from pathlib import Path

import pytest

TRAINING = Path(__file__).resolve().parents[2] / "training"
sys.path.insert(0, str(TRAINING))
import archipelago_data as ad  # noqa: E402
import evaluate_lars as el  # noqa: E402

CATS = [
    {"id": 1, "name": "Static Obstacle"},
    {"id": 11, "name": "Boat/ship"},
    {"id": 13, "name": "Paddle board"},
    {"id": 14, "name": "Buoy"},
    {"id": 15, "name": "Swimmer"},
    {"id": 16, "name": "Animal"},
    {"id": 17, "name": "Float"},
]


def _seg(cat, x, y, w, h, crowd=0):
    return {"id": cat * 100 + x, "category_id": cat, "bbox": [x, y, w, h], "iscrowd": crowd}


def _lars(tmp_path, segments):
    split = tmp_path / "lars" / "train"
    (split / "images").mkdir(parents=True)
    (split / "images" / "a.jpg").write_bytes(b"")
    ann = {
        "categories": CATS,
        "images": [{"id": 7, "file_name": "a.jpg"}],
        "annotations": [{"image_id": 7, "file_name": "a.png", "segments_info": segments}],
    }
    (split / "panoptic_annotations.json").write_text(json.dumps(ann))
    return el.read_lars(tmp_path / "lars")


def _pred(label, x, y, w, h, conf=0.9):
    return ad.Pred(label, conf, x, y, x + w, y + h)


def test_read_keeps_obstacles_drops_stuff_animals_and_crowds(tmp_path):
    gt = _lars(
        tmp_path,
        [
            _seg(1, 0, 0, 500, 100),  # static obstacle: not an object
            _seg(11, 10, 10, 50, 50),
            _seg(16, 200, 10, 20, 20),  # animal: not scored
            _seg(15, 300, 10, 20, 20, crowd=1),
            _seg(15, 400, 10, 20, 20),
        ],
    )
    ((path, boxes, names),) = gt.values()
    assert path.name == "a.jpg"
    assert names == ["Boat/ship", "Swimmer"]
    assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2) == (10, 10, 60, 60)


def test_types_within_a_group_are_ignored_and_any_counts_every_class(tmp_path):
    gt = _lars(
        tmp_path,
        [
            _seg(11, 0, 0, 100, 100),  # boat, found as "kayak": still a vessel hit
            _seg(13, 200, 0, 100, 100),  # paddle board, found only as a person
            _seg(15, 400, 0, 20, 20),  # swimmer (small), found as a person
            _seg(17, 500, 0, 40, 40),  # float, found as a buoy: not debris, but seen
        ],
    )
    ((path, _, _),) = gt.values()
    preds = {
        str(path): [
            _pred("kayak", 0, 0, 100, 100),
            _pred("person", 200, 0, 100, 100),
            _pred("person", 400, 0, 20, 20),
            _pred("buoy", 500, 0, 40, 40),
        ]
    }
    r = el.score(gt, preds)
    assert r["Boat/ship"]["recall"] == 1.0
    assert r["Paddle board"]["recall"] == 0.0 and r["Paddle board"]["any"] == 1.0
    assert r["Swimmer"]["recall"] == 1.0 and r["Swimmer"]["small_recall"] == 1.0
    assert r["Float"]["recall"] == 0.0 and r["Float"]["any"] == 1.0
    assert r["vessel"]["n_gt"] == 2 and r["vessel"]["recall"] == 0.5
    # the person on the paddle board is a false person: LaRS labels the board
    assert r["person"]["precision"] == 0.5
    assert math.isnan(r["Boat/ship"]["ap50"]) and r["vessel"]["ap50"] == 0.5


def test_one_prediction_counts_for_one_object_and_conf_is_the_operating_point(tmp_path):
    gt = _lars(tmp_path, [_seg(11, 0, 0, 100, 100), _seg(11, 2, 2, 100, 100)])
    ((path, _, _),) = gt.values()
    preds = {str(path): [_pred("boat", 0, 0, 100, 100), _pred("ship", 2, 2, 100, 100, 0.2)]}
    r = el.score(gt, preds, conf=0.35)
    assert r["vessel"]["recall"] == 0.5  # the 0.2 detection is below conf
    assert r["vessel"]["ap50"] == 1.0  # ...but counts for AP over all confidences
    assert el.score(gt, {str(path): preds[str(path)][:1]})["vessel"]["recall"] == 0.5


def _two_splits(tmp_path):
    root = tmp_path / "lars"
    for split, name, segs in (
        ("train", "t.jpg", [_seg(11, 0, 0, 50, 50), _seg(15, 100, 0, 10, 10)]),
        ("val", "v.jpg", [_seg(11, 0, 0, 50, 50)]),
    ):
        (root / split / "images").mkdir(parents=True)
        (root / split / "images" / name).write_bytes(b"")
        ann = {
            "categories": CATS,
            "images": [{"id": 1, "file_name": name}],
            "annotations": [{"image_id": 1, "segments_info": segs}],
        }
        (root / split / "panoptic_annotations.json").write_text(json.dumps(ann))
    return root


def test_splits_choose_what_is_scored(tmp_path):
    root = _two_splits(tmp_path)
    assert sorted(el.read_lars(root)) == ["train/t", "val/v"]
    assert sorted(el.read_lars(root, ("val",))) == ["val/v"]
    assert el._splits("val") == ("val",) and el._splits("val,train") == ("train", "val")
    with pytest.raises(SystemExit):  # LaRS publishes no test labels
        el.main(["--lars", str(root), "--model", "coco=x.pt", "--splits", "test"])


def test_main_scores_val_only_and_writes_strict_json(tmp_path, monkeypatch):
    root = _two_splits(tmp_path)
    seen = []
    monkeypatch.setattr(el, "predict", lambda spec, paths, device: seen.append(paths) or {})
    el.main(["--lars", str(root), "--model", "coco=x.pt", "--splits", "val", "--device", "cpu"])
    assert [Path(p).name for p in seen[0]] == ["v.jpg"]
    assert not (root / "evaluation_lars.json").exists()  # the train+val report is kept

    def strict(c):
        raise ValueError(f"not JSON: {c}")

    text = (root / "evaluation_lars_val.json").read_text()
    r = json.loads(text, parse_constant=strict)["coco=x.pt"]
    assert r["vessel"]["n_gt"] == 1 and r["vessel"]["recall"] == 0.0
    assert r["Swimmer"]["n_gt"] == 0 and r["Swimmer"]["recall"] is None
    assert r["vessel"]["precision"] is None
