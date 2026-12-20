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


class _FakeYOLO:
    """Ultralytics as the export sees it: the engine is written beside the
    weights it loads, the file opened (truncated) before the write that fails."""

    fail = False

    def __init__(self, weights):
        self.weights = Path(weights)

    def export(self, **kw):
        f = self.weights.with_suffix(".engine")
        with open(f, "wb") as fh:
            if self.fail:
                raise OSError("No space left on device")
            fh.write(b"engine from " + self.weights.read_bytes())
        return str(f)


@pytest.fixture
def fake_ultralytics(monkeypatch):
    mod = type(sys)("ultralytics")
    mod.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setattr(_FakeYOLO, "fail", False)
    return _FakeYOLO


def test_a_failed_write_leaves_the_engine_in_place(models, fake_ultralytics):
    # The engine Ultralytics would write over is the one the service runs.
    (models / "archipelago.pt").write_bytes(b"v12")
    (models / "archipelago.engine").write_bytes(b"working engine")
    fake_ultralytics.fail = True
    with pytest.raises(OSError):
        ee.export(str(models / "archipelago.pt"), str(models / "archipelago.engine"))
    assert (models / "archipelago.engine").read_bytes() == b"working engine"
    assert sorted(p.name for p in models.iterdir()) == ["archipelago.engine", "archipelago.pt"]


def test_a_finished_export_replaces_the_engine(models, fake_ultralytics):
    (models / "archipelago.pt").write_bytes(b"v12")
    (models / "archipelago.engine").write_bytes(b"old engine")
    out = ee.export(str(models / "archipelago.pt"), str(models / "archipelago.engine"))
    assert out == str(models / "archipelago.engine")
    assert (models / "archipelago.engine").read_bytes() == b"engine from v12"
    assert sorted(p.name for p in models.iterdir()) == ["archipelago.engine", "archipelago.pt"]


def test_without_out_the_engine_lands_beside_the_weights(models, fake_ultralytics):
    (models / "yolo11n.pt").write_bytes(b"coco")
    assert ee.export(str(models / "yolo11n.pt"), None) == str(models / "yolo11n.engine")
    assert (models / "yolo11n.engine").read_bytes() == b"engine from coco"


def test_a_relative_engine_path_not_built_yet_is_built_where_the_service_opens_it(
    models, fake_ultralytics, tmp_path, monkeypatch
):
    # As in the image: run from the service directory, models/ beneath it,
    # and a fresh per-release volume without the engine.
    svc = tmp_path / "svc"
    (svc / "models").mkdir(parents=True)
    monkeypatch.setattr(config, "MODELS_DIR", svc / "models")
    monkeypatch.chdir(svc)
    (svc / "models" / "yolo11n.pt").write_bytes(b"coco")
    p = ee.plan_for_config(_det(model_engine="models/custom.engine"), None, {})
    ee.export(p.weights, p.engine)
    assert config.resolve_model_file("models/custom.engine") == p.engine
    assert Path(p.engine).read_bytes() == b"engine from coco"
    # A second build finds and replaces the same file.
    assert ee.plan_for_config(_det(model_engine="models/custom.engine"), None, {}) == p


class _FakeDownloadingYOLO(_FakeYOLO):
    """A stock name that is not on disk: downloaded to the path given, the
    engine written somewhere else (another filesystem, say)."""

    elsewhere = None

    def __init__(self, weights):
        super().__init__(weights)
        if not self.weights.exists():
            self.weights.write_bytes(b"downloaded")

    def export(self, **kw):
        f = self.elsewhere / self.weights.with_suffix(".engine").name
        f.write_bytes(b"engine from " + self.weights.read_bytes())
        return str(f)


def test_a_downloaded_export_replaces_the_engine_only_once_beside_it(
    models, fake_ultralytics, tmp_path, monkeypatch
):
    import shutil

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(_FakeDownloadingYOLO, "elsewhere", elsewhere)
    monkeypatch.setattr(sys.modules["ultralytics"], "YOLO", _FakeDownloadingYOLO)
    (models / "yolo11n.engine").write_bytes(b"working engine")
    weights, out = str(models / "yolo11n.pt"), str(models / "yolo11n.engine")

    # A move across filesystems copies, truncating its destination first; a
    # failed copy must not reach the engine the service restarts with.
    real_move = shutil.move

    def failing_move(src, dst):
        open(dst, "wb").close()
        raise OSError("No space left on device")

    monkeypatch.setattr(shutil, "move", failing_move)
    with pytest.raises(OSError):
        ee.export(weights, out)
    assert (models / "yolo11n.engine").read_bytes() == b"working engine"
    assert sorted(p.name for p in models.iterdir()) == ["yolo11n.engine"]

    monkeypatch.setattr(shutil, "move", real_move)
    assert ee.export(weights, out) == out
    assert (models / "yolo11n.engine").read_bytes() == b"engine from downloaded"
    # The download stays where the weights were named, as it did before.
    assert (models / "yolo11n.pt").read_bytes() == b"downloaded"
    assert sorted(p.name for p in models.iterdir()) == ["yolo11n.engine", "yolo11n.pt"]
