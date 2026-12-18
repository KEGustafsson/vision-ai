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
