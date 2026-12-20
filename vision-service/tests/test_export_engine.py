"""export_engine.py --for-config: the engine it builds is the one the service
opens, from weights it can vouch for, or it refuses (so ``&& up -d`` does not
start a service without its engine)."""

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import app.config as config
from app.config import DetectorConfig

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "export_engine", _ROOT / "scripts" / "export_engine.py"
)
ee = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ee)


@pytest.fixture
def models(monkeypatch, tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", d)
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")  # no stray weights where it runs
    return d


def _det(**kw):
    base = dict(backend="tensorrt", model="coco", model_engine="yolo11n.engine", imgsz=640)
    base.update(kw)
    return DetectorConfig(**base)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_the_default_builds_the_stock_engine_where_the_service_opens_it(models):
    p = ee.plan_for_config(_det(), None, {})
    assert p == ee.Plan(
        "coco", str(models / "yolo11n.pt"), str(models / "yolo11n.engine"), 640, 1, False
    )


def test_batched_cameras_get_a_batch_1_to_2_engine(models):
    p = ee.plan_for_config(_det(batch_cameras=True), None, {})
    assert (p.batch, p.dynamic) == (2, True)


def test_the_selected_size_and_engine_path_are_used(models, tmp_path):
    p = ee.plan_for_config(
        _det(imgsz=768, model_engine=str(tmp_path / "my engine.engine")), None, {}
    )
    assert (p.imgsz, p.engine) == (768, str(tmp_path / "my engine.engine"))


def test_a_relative_engine_path_is_written_where_it_resolves(models, tmp_path, monkeypatch):
    (models / "x.engine").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    p = ee.plan_for_config(_det(model_engine="models/x.engine"), None, {})
    assert p.engine == str(tmp_path / "models" / "x.engine")


def test_archipelago_builds_from_the_images_weights(models):
    (models / "archipelago.pt").write_bytes(b"v12")
    p = ee.plan_for_config(
        _det(model="archipelago", model_engine="archipelago.engine"),
        None,
        {"archipelago.pt": _sha(b"v12")},
    )
    assert (p.weights, p.engine) == (
        str(models / "archipelago.pt"),
        str(models / "archipelago.engine"),
    )


def test_weights_that_are_not_the_images_are_refused(models):
    # A volume an older build created, or weights of the operator's own.
    (models / "archipelago.pt").write_bytes(b"older")
    with pytest.raises(ee.Refused, match="not this image's archipelago.pt.*--weights"):
        ee.plan_for_config(
            _det(model="archipelago", model_engine="archipelago.engine"),
            None,
            {"archipelago.pt": _sha(b"v12")},
        )


def test_missing_image_weights_are_refused(models):
    with pytest.raises(ee.Refused, match="missing"):
        ee.plan_for_config(
            _det(model="archipelago", model_engine="archipelago.engine"),
            None,
            {"archipelago.pt": _sha(b"v12")},
        )


def test_explicit_weights_are_built_whatever_the_record_says(models):
    (models / "archipelago.pt").write_bytes(b"mine")
    p = ee.plan_for_config(
        _det(model="archipelago", model_engine="archipelago.engine"),
        "archipelago.pt",
        {"archipelago.pt": _sha(b"v12")},
    )
    assert p.weights == "archipelago.pt"


def test_a_model_no_image_ships_needs_explicit_weights(models):
    with pytest.raises(ee.Refused, match="no image ships weights"):
        ee.plan_for_config(_det(model="forward-watch", model_engine="fw.engine"), None, {})


def test_a_config_that_runs_no_engine_is_refused(models):
    with pytest.raises(ee.Refused, match="not a TensorRT engine"):
        ee.plan_for_config(_det(backend="torch-cpu"), None, {})


def test_the_image_record_is_read_from_sha256sum_output(tmp_path):
    f = tmp_path / "image-weights.sha256"
    f.write_text("abc  models/archipelago.pt\ndef *models/other.pt\n")
    assert ee.read_image_weights(f) == {"archipelago.pt": "abc", "other.pt": "def"}
    assert ee.read_image_weights(tmp_path / "none") == {}


@pytest.mark.parametrize(
    "env,want",
    [
        ({}, "model coco, weights "),
        (
            {"VISION_DETECTOR_MODEL": "archipelago", "VISION_MODEL_ENGINE": "archipelago.engine"},
            "model archipelago, weights ",
        ),
    ],
)
def test_dry_run_over_the_shipped_jetson_config(env, want, tmp_path):
    # End to end as the image runs it: from the service's directory, over
    # config/jetson.yaml and the environment, building nothing.
    e = {k: v for k, v in os.environ.items() if not k.startswith("VISION_")}
    e.update(VISION_MODE="jetson", **env)
    r = subprocess.run(
        [sys.executable, "scripts/export_engine.py", "--for-config", "--dry-run"],
        cwd=_ROOT,
        env=e,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert want in r.stdout and "imgsz 640, batch 1" in r.stdout


def test_a_refusal_exits_non_zero_so_up_does_not_run():
    e = {k: v for k, v in os.environ.items() if not k.startswith("VISION_")}
    e.update(VISION_MODE="jetson", VISION_DETECTOR_MODEL="forward-watch")
    r = subprocess.run(
        [sys.executable, "scripts/export_engine.py", "--for-config", "--dry-run"],
        cwd=_ROOT,
        env=e,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1
    assert "not building" in r.stderr
