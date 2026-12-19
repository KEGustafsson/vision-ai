import pytest
import yaml

import app.config as config
from app.config import DetectorConfig, _apply_env


def test_identity_retention_must_cover_reid_gap():
    # Retention shorter than the re-id gap would prune the waterline re-id's
    # candidate footprints before the gap closes — reject at config load.
    with pytest.raises(ValueError, match="track_memory_frames"):
        DetectorConfig(track_memory_frames=50, reid_max_gap_frames=120)


def test_default_identity_windows_are_consistent():
    d = DetectorConfig()
    assert d.track_memory_frames >= d.reid_max_gap_frames


# --- env overlay of the model selectors -------------------------------------
# The compose files pass VISION_DETECTOR_MODEL / VISION_MODEL_PT /
# VISION_MODEL_ENGINE as `${VAR:-}`, i.e. an EMPTY string when the operator did
# not set them. An empty value must leave a mounted YAML's model in force; a set
# value must still override it.

_MODEL_VARS = {
    "VISION_DETECTOR_MODEL": "model",
    "VISION_MODEL_PT": "model_pt",
    "VISION_MODEL_ENGINE": "model_engine",
}


@pytest.mark.parametrize("var,key", sorted(_MODEL_VARS.items()))
def test_empty_model_env_leaves_yaml_value(monkeypatch, var, key):
    monkeypatch.setenv(var, "")
    raw = _apply_env({"detector": {key: "from-yaml"}})
    assert raw["detector"][key] == "from-yaml"


@pytest.mark.parametrize("var,key", sorted(_MODEL_VARS.items()))
def test_set_model_env_overrides_yaml_value(monkeypatch, var, key):
    monkeypatch.setenv(var, "from-env")
    raw = _apply_env({"detector": {key: "from-yaml"}})
    assert raw["detector"][key] == "from-env"


def test_mounted_yaml_model_survives_empty_compose_env(monkeypatch, tmp_path):
    # End to end through load_settings: a mounted cpu.yaml selecting archipelago
    # is not overridden by the empty values compose passes when .env is silent.
    real = config.CONFIG_DIR
    (tmp_path / "default.yaml").write_text((real / "default.yaml").read_text())
    cpu = yaml.safe_load((real / "cpu.yaml").read_text()) or {}
    cpu.setdefault("detector", {}).update(model="archipelago", model_pt="archipelago.pt")
    (tmp_path / "cpu.yaml").write_text(yaml.safe_dump(cpu))
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    monkeypatch.setenv("VISION_MODE", "cpu")
    for var in _MODEL_VARS:
        monkeypatch.setenv(var, "")
    s = config.load_settings()
    assert s.detector.model == "archipelago"
    assert s.detector.model_pt == "archipelago.pt"

    monkeypatch.setenv("VISION_DETECTOR_MODEL", "coco")
    monkeypatch.setenv("VISION_MODEL_PT", "yolo11n.pt")
    s = config.load_settings()
    assert s.detector.model == "coco"
    assert s.detector.model_pt == "yolo11n.pt"


# --- the default model ---------------------------------------------------------
_ROOT = config.CONFIG_DIR.parent


def _shipped_settings(monkeypatch, mode: str):
    monkeypatch.setenv("VISION_MODE", mode)
    for var in _MODEL_VARS:
        monkeypatch.delenv(var, raising=False)
    return config.load_settings()


def test_deepstream_runs_the_archipelago_model_the_images_ship(monkeypatch):
    # Orin and Xavier both read config/deepstream.yaml. Its model must be one
    # whose ONNX is in deepstream/ (baked into the image, and in the checkout a
    # source build mounts), or nvinfer would start with no detector.
    from app.detector.classmap import MODEL_PGIE_CONFIG

    s = _shipped_settings(monkeypatch, "deepstream")
    assert s.detector.model == "archipelago"
    pgie = _ROOT / "deepstream" / MODEL_PGIE_CONFIG[s.detector.model]
    onnx = [
        line.split("=", 1)[1].strip()
        for line in pgie.read_text().splitlines()
        if line.split("=", 1)[0].strip() == "onnx-file"
    ]
    assert onnx == ["archipelago.onnx"]
    assert (_ROOT / "deepstream" / onnx[0]).is_file()


def test_cpu_runs_the_archipelago_model_with_its_own_weights(monkeypatch):
    # The model and its weights are set as a pair: the service refuses weights
    # whose classes do not match the model.
    s = _shipped_settings(monkeypatch, "cpu")
    assert (s.detector.model, s.detector.model_pt) == ("archipelago", "archipelago.pt")
    assert (_ROOT / "models" / "archipelago.pt").is_file()


def test_jetson_stays_on_coco_until_an_archipelago_engine_is_built(monkeypatch):
    # The TensorRT engine is built on the host, so no image can ship an
    # archipelago one; defaulting to it would refuse to start.
    s = _shipped_settings(monkeypatch, "jetson")
    assert (s.detector.model, s.detector.model_engine) == ("coco", "yolo11n.engine")
