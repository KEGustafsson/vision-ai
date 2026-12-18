"""The torch/TensorRT detector refuses weights whose own class names do not
fit the selected class table: decoding them with the wrong table would drop or
mislabel detections without any error (COCO raw 8 "boat" is not an archipelago
class, so every vessel would vanish)."""

from __future__ import annotations

import json
import sys
import types

import pytest

from app.detector.classmap import model_class_mismatch
from app.detector.yolo_torch import YoloTorchDetector, engine_class_names

COCO = {i: f"c{i}" for i in range(80)}
COCO.update({0: "person", 8: "boat"})
ARCHIPELAGO = {0: "person", 1: "boat", 2: "sailboat", 3: "ship", 4: "buoy"}


@pytest.mark.parametrize(
    "model, names, ok",
    [
        ("coco", COCO, True),
        ("coco", ARCHIPELAGO, False),
        ("archipelago", ARCHIPELAGO, True),
        ("archipelago", {str(k): v for k, v in ARCHIPELAGO.items()}, True),  # JSON keys
        ("archipelago", COCO, False),
        ("archipelago", {0: "person", 1: "boat", 2: "ship", 3: "sailboat", 4: "buoy"}, False),
        ("forward-watch", COCO, False),
        ("forward-watch", {i: f"fw{i}" for i in range(8)}, True),  # 0.2.8 has 8 classes
        ("forward-watch", {0: "ship"}, False),  # too few for its table
        ("archipelago", None, True),  # nothing to tell by
        ("archipelago", {}, True),
    ],
)
def test_weights_must_fit_the_selected_class_table(model, names, ok):
    assert (model_class_mismatch(model, names) is None) == ok


def _engine(path, meta):
    head = json.dumps(meta).encode()
    path.write_bytes(len(head).to_bytes(4, "little") + head + b"\x00ENGINE")
    return str(path)


def test_engine_names_come_from_the_metadata_header(tmp_path):
    names = {str(k): v for k, v in ARCHIPELAGO.items()}
    assert engine_class_names(_engine(tmp_path / "a.engine", {"names": names})) == names
    assert engine_class_names(_engine(tmp_path / "r.engine", {"names": repr(ARCHIPELAGO)})) == (
        ARCHIPELAGO
    )
    (tmp_path / "raw.engine").write_bytes(b"\xff\xff\xff\x7fnot a header")  # trtexec-built
    assert engine_class_names(str(tmp_path / "raw.engine")) is None
    assert engine_class_names(str(tmp_path / "missing.engine")) is None


def _fake_ultralytics(monkeypatch, inner):
    mod = types.ModuleType("ultralytics")
    mod.YOLO = lambda weights: types.SimpleNamespace(model=inner(weights))
    monkeypatch.setitem(sys.modules, "ultralytics", mod)


def test_the_detector_refuses_a_coco_engine_selected_as_archipelago(tmp_path, monkeypatch):
    engine = _engine(tmp_path / "yolo11n.engine", {"names": {str(k): v for k, v in COCO.items()}})
    _fake_ultralytics(monkeypatch, lambda w: w)  # an engine: the model is still its path
    with pytest.raises(ValueError, match="weights are a COCO model"):
        YoloTorchDetector(weights=engine, model_name="archipelago")


def test_the_detector_checks_torch_weights_by_their_names(monkeypatch):
    _fake_ultralytics(monkeypatch, lambda w: types.SimpleNamespace(names=ARCHIPELAGO))
    with pytest.raises(ValueError, match="'coco'"):
        YoloTorchDetector(weights="archipelago.pt", model_name="coco")
    det = YoloTorchDetector(weights="archipelago.pt", model_name="archipelago")
    assert det._model_name == "archipelago"
