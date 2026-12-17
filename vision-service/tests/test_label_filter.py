"""The operator's object-type selection must admit vessels by subtype.

The archipelago model names vessels boat/sailboat/ship and never emits the
literal "vessel". The SignalK plugin's default selection is person/vessel/buoy,
pushed to the container via /control ``labels``; an exact-label filter dropped
every archipelago vessel — no collision or dark-target input at all. Both
backends filter on ``classmap.expand_labels``; /health and /control keep
reporting the selection as the operator made it.
"""

import logging

import numpy as np
from fastapi.testclient import TestClient

from app.camera.base import Frame
from app.config import load_settings
from app.detector.base import RawTrack
from app.detector.mock import MockDetector
from app.main import create_app
from app.pipeline import CameraWorker, Pipeline
from app.pipeline_deepstream import DeepStreamPipeline, _StreamState
from app.schemas import Backend
from app.util import EventBuffer, LatestFrame

LOG = logging.getLogger("test-label-filter")

DEFAULT_SELECTION = ["person", "vessel", "buoy"]
W, H = 1280, 960

# One archipelago frame (synthetic class ids 94-98) plus a forward-watch log.
_FRAME_TRACKS = [
    ("person", 94),
    ("boat", 95),
    ("sailboat", 96),
    ("ship", 97),
    ("buoy", 98),
    ("log", 86),
]


def _tracks():
    # Small, side-by-side boxes above the waterline region so no other filter
    # (oversize, nested-box, min-range) interferes.
    return [
        RawTrack(
            track_id=i + 1,
            cls=cls,
            label=label,
            confidence=0.9,
            x=40.0 + 150 * i,
            y=300.0,
            w=40.0,
            h=30.0,
        )
        for i, (label, cls) in enumerate(_FRAME_TRACKS)
    ]


# ── torch / TensorRT / mock backend ──────────────────────────────────────────


def _torch_pipeline(classes=None):
    settings = load_settings("mock")
    settings.detector.classes = classes
    p = Pipeline(settings, LOG)
    cam = settings.cameras[0]
    w = CameraWorker(cam, settings, EventBuffer(maxlen=10), LatestFrame(), LOG, MockDetector())
    w.min_target_range_m = 0.0
    p.workers = {cam.name: w}
    return p, w


def _torch_labels(w):
    frame = Frame(image=np.zeros((H, W, 3), dtype=np.uint8), seq=1)
    ev = w._build_event(frame, _tracks(), Backend.mock, 1.0)
    return sorted(t.label for t in ev.targets)


def test_torch_default_selection_admits_archipelago_vessels():
    p, w = _torch_pipeline()
    p.set_labels(DEFAULT_SELECTION)
    assert _torch_labels(w) == ["boat", "buoy", "person", "sailboat", "ship"]
    # Reported as the operator selected it, not the expansion.
    assert p.labels() == ["buoy", "person", "vessel"]


def test_torch_subtype_selection_filters_exactly():
    p, w = _torch_pipeline()
    p.set_labels(["ship"])
    assert _torch_labels(w) == ["ship"]
    assert p.labels() == ["ship"]


def test_torch_empty_selection_admits_everything():
    p, w = _torch_pipeline()
    p.set_labels(["ship"])
    p.set_labels([])
    assert _torch_labels(w) == ["boat", "buoy", "log", "person", "sailboat", "ship"]
    assert p.labels() is None


def test_torch_config_seed_is_expanded():
    p, w = _torch_pipeline(classes=["vessel"])
    assert _torch_labels(w) == ["boat", "sailboat", "ship"]
    assert p.labels() == ["vessel"]


# ── DeepStream backend (no pyds needed for event construction) ───────────────


def _ds_pipeline(classes=None):
    settings = load_settings("deepstream")
    settings.detector.classes = classes
    settings.detector.min_target_range_m = 0.0
    p = DeepStreamPipeline(settings, LOG)
    cam = settings.cameras[0]
    p._states[cam.name] = _StreamState(
        cam=cam, settings=settings, stabilizer=None, allowed_labels=p._allowed_labels
    )
    return p, p._states[cam.name]


def _ds_labels(p, state):
    ev = p._build_event(
        state,
        _tracks(),
        W,
        H,
        conf_thresh=0.3,
        allowed=p._allowed_labels,
        max_det=50,
        latency_ms=1.0,
        frame_num=1,
    )
    return sorted(t.label for t in ev.targets)


def test_deepstream_default_selection_admits_archipelago_vessels():
    p, state = _ds_pipeline()
    p.set_labels(DEFAULT_SELECTION)
    assert state.allowed_labels == p._allowed_labels
    assert _ds_labels(p, state) == ["boat", "buoy", "person", "sailboat", "ship"]
    assert p.labels() == ["buoy", "person", "vessel"]


def test_deepstream_subtype_selection_filters_exactly():
    p, state = _ds_pipeline()
    p.set_labels(["ship"])
    assert _ds_labels(p, state) == ["ship"]
    assert p.labels() == ["ship"]


def test_deepstream_empty_selection_admits_everything():
    p, state = _ds_pipeline()
    p.set_labels(["ship"])
    p.set_labels(None)
    assert _ds_labels(p, state) == ["boat", "buoy", "log", "person", "sailboat", "ship"]
    assert p.labels() is None


def test_deepstream_config_seed_is_expanded():
    p, state = _ds_pipeline(classes=["vessel"])
    assert _ds_labels(p, state) == ["boat", "sailboat", "ship"]
    assert p.labels() == ["vessel"]


# ── REST: /control and /health report the operator's selection ──────────────


def test_control_and_health_report_the_selection_not_its_expansion():
    with TestClient(create_app(load_settings("mock"))) as client:
        r = client.post("/control", json={"labels": DEFAULT_SELECTION})
        assert r.status_code == 200
        assert r.json()["applied"]["labels"] == ["buoy", "person", "vessel"]
        assert client.get("/health").json()["labels"] == ["buoy", "person", "vessel"]
        workers = client.app.state.pipeline.workers.values()
        assert all("ship" in w.allowed_labels for w in workers)
