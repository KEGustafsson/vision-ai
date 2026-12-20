import logging
from pathlib import Path

import pytest
import yaml

import app.config as config
from app.config import DetectorConfig, _apply_env


@pytest.fixture(autouse=True)
def _empty_working_directory(monkeypatch, tmp_path):
    # The detector loads a bare weights name from the working directory when a
    # file of that name is there, and the pairing goes by the file loaded: a
    # stray yolo11n.pt where pytest runs must not change what these tests see.
    monkeypatch.chdir(tmp_path)


def _image(weights: str) -> str:
    """The image's own weights, as the pairing writes them: by full path."""
    return str(config.MODELS_DIR / weights)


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


@pytest.mark.parametrize(
    "yaml_pair,env_model,want_pt",
    [
        # cpu.yaml's shipped pair, .env switched back to coco (an earlier guide
        # said to set only the selector): coco's own weights come with it.
        (("archipelago", "archipelago.pt"), "coco", _image("yolo11n.pt")),
        (("coco", "yolo11n.pt"), "archipelago", _image("archipelago.pt")),
        # weights the operator chose in the YAML are theirs: left alone
        (("archipelago", "my-run.pt"), "coco", "my-run.pt"),
        # no shipped weights for the new model: nothing to pair with
        (("coco", "yolo11n.pt"), "forward-watch", "yolo11n.pt"),
        # the same model: nothing changes
        (("archipelago", "archipelago.pt"), "archipelago", "archipelago.pt"),
    ],
)
def test_a_model_selected_alone_keeps_its_shipped_weights(
    monkeypatch, yaml_pair, env_model, want_pt
):
    monkeypatch.setenv("VISION_DETECTOR_MODEL", env_model)
    monkeypatch.delenv("VISION_MODEL_PT", raising=False)
    model, pt = yaml_pair
    det = _apply_env({"detector": {"backend": "torch-cpu", "model": model, "model_pt": pt}})[
        "detector"
    ]
    assert (det["model"], det["model_pt"]) == (env_model, want_pt)


@pytest.mark.parametrize(
    "yaml_pair,env_pt,want_model",
    [
        # an older release's .env pinned the stock weights alone: coco follows
        (("archipelago", "archipelago.pt"), "yolo11n.pt", "coco"),
        (("coco", "yolo11n.pt"), "archipelago.pt", "archipelago"),
        # weights that are no image's say nothing about the model
        (("archipelago", "archipelago.pt"), "my-run.pt", "archipelago"),
        # a model the YAML paired with weights of its own is left alone
        (("archipelago", "my-run.pt"), "yolo11n.pt", "archipelago"),
    ],
)
def test_shipped_weights_selected_alone_bring_their_model(
    monkeypatch, yaml_pair, env_pt, want_model
):
    monkeypatch.delenv("VISION_DETECTOR_MODEL", raising=False)
    monkeypatch.setenv("VISION_MODEL_PT", env_pt)
    model, pt = yaml_pair
    det = _apply_env({"detector": {"backend": "torch-cpu", "model": model, "model_pt": pt}})[
        "detector"
    ]
    assert (det["model"], det["model_pt"]) == (want_model, env_pt)


@pytest.mark.parametrize(
    "env_var,value",
    [("VISION_MODEL_PT", "archipelago.pt"), ("VISION_DETECTOR_MODEL", "archipelago")],
)
def test_a_tensorrt_config_pairs_nothing(monkeypatch, env_var, value):
    # The engine is what runs there: weights in .env must not move the model
    # off it, and a selector brings no weights the backend would not load.
    for var in ("VISION_MODEL_PT", "VISION_DETECTOR_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(env_var, value)
    det = _apply_env({"detector": {"backend": "tensorrt", "model": "coco"}})["detector"]
    assert det.get("model_pt", "yolo11n.pt") == (
        value if env_var == "VISION_MODEL_PT" else "yolo11n.pt"
    )
    assert det["model"] == ("coco" if env_var == "VISION_MODEL_PT" else "archipelago")


def test_pinning_the_stock_weights_on_the_cpu_image(monkeypatch):
    # End to end over the shipped config/cpu.yaml, as compose passes it.
    monkeypatch.setenv("VISION_MODE", "cpu")
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "")
    monkeypatch.setenv("VISION_MODEL_PT", "yolo11n.pt")
    monkeypatch.delenv("VISION_MODEL_ENGINE", raising=False)
    s = config.load_settings()
    assert (s.detector.model, s.detector.model_pt) == ("coco", "yolo11n.pt")


@pytest.mark.parametrize(
    "stock",
    [
        # the path the detector resolves the bare name to
        # (/opt/vision-service/models/yolo11n.pt in the image) ...
        str(Path(config.__file__).resolve().parent.parent / "models" / "yolo11n.pt"),
        # ... and a relative pin with no such file beside it, which the
        # detector falls back to models/ for
        "./yolo11n.pt",
    ],
)
def test_pinning_the_stock_weights_by_path_on_the_cpu_image(monkeypatch, tmp_path, stock):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VISION_MODE", "cpu")
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "")
    monkeypatch.setenv("VISION_MODEL_PT", stock)
    monkeypatch.delenv("VISION_MODEL_ENGINE", raising=False)
    s = config.load_settings()
    assert (s.detector.model, s.detector.model_pt) == ("coco", stock)


def test_an_own_file_under_a_stock_name_is_not_the_images(monkeypatch, tmp_path):
    # The detector loads ./yolo11n.pt from the working directory when there is
    # one: that file is the operator's, not the image's, so a selector alone
    # must not replace it with the image's archipelago.pt.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "yolo11n.pt").write_bytes(b"own weights")
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "archipelago")
    monkeypatch.delenv("VISION_MODEL_PT", raising=False)
    det = _apply_env(
        {"detector": {"backend": "torch-cpu", "model": "coco", "model_pt": "yolo11n.pt"}}
    )["detector"]
    assert (det["model"], det["model_pt"]) == ("archipelago", "yolo11n.pt")


def test_paired_weights_are_the_images_even_beside_a_same_named_file(monkeypatch, tmp_path):
    # Pairing brings the image's archipelago.pt, not a ./archipelago.pt that a
    # bare name would load from the working directory.
    (tmp_path / "archipelago.pt").write_bytes(b"other weights")
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "archipelago")
    monkeypatch.delenv("VISION_MODEL_PT", raising=False)
    raw = {"detector": {"backend": "torch-cpu", "model": "coco", "model_pt": "yolo11n.pt"}}
    det = _apply_env(raw)["detector"]
    assert config.resolve_model_file(det["model_pt"]) == _image("archipelago.pt")


def test_pairing_says_which_weights_it_replaced(monkeypatch, caplog):
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "archipelago")
    monkeypatch.delenv("VISION_MODEL_PT", raising=False)
    with caplog.at_level(logging.WARNING, logger="vision"):
        _apply_env(
            {"detector": {"backend": "torch-cpu", "model": "coco", "model_pt": "yolo11n.pt"}}
        )
    assert "loading archipelago.pt in place of yolo11n.pt" in caplog.text
    assert "VISION_MODEL_PT" in caplog.text


def test_set_weights_always_win_over_the_pairing(monkeypatch):
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "coco")
    monkeypatch.setenv("VISION_MODEL_PT", "archipelago.pt")
    det = _apply_env({"detector": {"model": "archipelago", "model_pt": "archipelago.pt"}})
    assert det["detector"]["model_pt"] == "archipelago.pt"


def test_switching_the_cpu_image_back_to_coco_by_selector_alone(monkeypatch):
    # End to end over the shipped config/cpu.yaml.
    monkeypatch.setenv("VISION_MODE", "cpu")
    monkeypatch.setenv("VISION_DETECTOR_MODEL", "coco")
    monkeypatch.setenv("VISION_MODEL_PT", "")
    monkeypatch.delenv("VISION_MODEL_ENGINE", raising=False)
    s = config.load_settings()
    assert (s.detector.model, s.detector.model_pt) == ("coco", _image("yolo11n.pt"))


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


def test_null_yaml_weights_take_the_env_override(monkeypatch):
    for var in _MODEL_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VISION_MODEL_PT", "yolo11n.pt")
    raw = {"detector": {"backend": "torch-cpu", "model": "coco", "model_pt": None}}
    det = _apply_env(raw)["detector"]
    assert (det["model"], det["model_pt"]) == ("coco", "yolo11n.pt")
