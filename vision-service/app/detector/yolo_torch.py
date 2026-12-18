"""YOLO11 detection + ByteTrack tracking via the Ultralytics PyTorch backend.

Runs on CPU (dev/fallback) or CUDA. The Jetson TensorRT backend
(:mod:`yolo_trt`) shares this class with a different weights file.

Two execution paths:

* default — one camera at a time through ``model.track`` (per-camera tracker
  swapped under a lock), as Ultralytics intends for a single stream.
* ``batch_cameras`` — concurrent per-camera calls are coalesced into a single
  ``model.predict`` over both frames (one GPU inference for the pair), then each
  camera's ByteTrack is driven manually. This removes the serialize-on-lock wait
  when a batch-capable engine is loaded; it degrades gracefully to per-frame
  inference if the engine is batch=1 or the cameras don't arrive together.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional

from ..camera.base import Frame
from .base import Detector, RawTrack
from .classmap import label_for_model, model_class_mismatch
from .tracker import VelocityTracker

_log = logging.getLogger("vision")


def engine_class_names(path: str) -> Optional[dict]:
    """Class names an Ultralytics ``.engine`` export carries in its metadata
    header (a 4-byte little-endian length, then JSON), read without TensorRT;
    None if the file has no such header."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(4), byteorder="little")
            if not 0 < n <= f.seek(0, 2) - 4:
                return None
            f.seek(4)
            names = json.loads(f.read(n)).get("names")
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(names, str):  # some versions store the dict's repr
        import ast

        try:
            names = ast.literal_eval(names)
        except (ValueError, SyntaxError):
            return None
    return names if isinstance(names, dict) else None


def weights_class_names(model, weights: str) -> Optional[dict]:
    """The loaded weights' own class names, where they can be read without
    running inference: a torch module's, or an engine's metadata header."""
    inner = getattr(model, "model", None)
    if inner is not None and not isinstance(inner, (str, Path)):
        names = getattr(inner, "names", None)
        if names:
            return dict(enumerate(names)) if isinstance(names, (list, tuple)) else names
    if str(weights).endswith(".engine"):
        return engine_class_names(weights)
    return None


def _resolve_tracker_cfg(cfg: str) -> str:
    """Absolute path for a repo-local tracker config (e.g.
    ``config/trackers/bytetrack_marine.yaml``), resolved against the CWD and
    then the vision-service root, so the preset is found regardless of where
    the process was launched. Anything else (an Ultralytics stock name like
    ``bytetrack.yaml``) passes through for Ultralytics to resolve itself."""
    p = Path(cfg)
    if p.is_file():
        return str(p.resolve())
    local = Path(__file__).resolve().parents[2] / cfg
    if local.is_file():
        return str(local)
    return cfg


class _Batcher:
    """Coalesce concurrent detect calls (one per camera thread) into one batched
    run. The first caller of a round becomes the leader: it waits up to
    ``wait_s`` for the other camera, then runs the batch for everyone and hands
    each caller its slice. Robust for two cameras — a caller that misses a round
    just retries, so it can never deadlock (worst case: a solo inference)."""

    def __init__(self, run_fn, max_batch: int, wait_s: float):
        self._run = run_fn
        self._max = max_batch
        self._wait = wait_s
        self._cv = threading.Condition()
        self._pending: dict = {}
        self._done: dict = {}
        self._gen = 0
        self._busy = False

    def submit(self, stream: str, item):
        with self._cv:
            while True:
                self._pending[stream] = item
                self._cv.notify_all()
                if not self._busy:
                    # Leader: gather peers (briefly), then run the whole batch.
                    self._busy = True
                    if len(self._pending) < self._max:
                        self._cv.wait_for(
                            lambda: len(self._pending) >= self._max, timeout=self._wait)
                    batch = dict(self._pending)
                    self._pending.clear()
                    gen = self._gen
                    err = None
                    try:
                        res = self._run(batch)          # holds lock; peers wait
                    except Exception as e:              # pragma: no cover
                        res, err = {}, e
                    self._done = {gen: res}
                    self._gen = gen + 1
                    self._busy = False
                    self._cv.notify_all()
                    if stream in res:
                        return res[stream]
                    if err is not None:
                        raise err
                    continue                            # missed own slice; retry
                # Follower: wait for the in-flight round, then take my slice.
                start = self._gen
                self._cv.wait_for(lambda: self._gen != start)
                r = self._done.get(start)
                if r and stream in r:
                    return r[stream]
                # Not included in that round — loop and try as a fresh leader.


class YoloTorchDetector(Detector):
    """One YOLO model shared across all cameras.

    A single model means one load and one CUDA/TensorRT context — critical on
    the 8 GB Orin Nano, where two concurrent model inits race the CUDA allocator
    and one camera dies (NvMap ENOMEM / CUDACachingAllocator assert). Inference
    is serialised by ``_lock``; Ultralytics keeps its ByteTracker on
    ``model.predictor.trackers``, so we swap in the calling camera's own tracker
    under that lock to keep track IDs and the motion model isolated per camera.
    """

    def __init__(self, weights: str, device: str = "cpu", confidence: float = 0.35,
                 imgsz: int = 640, tracker_cfg: str = "bytetrack.yaml",
                 backend_name: str = "torch-cpu", batch_cameras: bool = False,
                 batch_wait_ms: int = 20, batch_size: int = 2,
                 model_name: str = "coco", reid_opts: dict | None = None):
        from ultralytics import YOLO  # imported lazily so mock mode needs no torch

        self.backend = backend_name
        self._model = YOLO(weights)
        # Which class map the weights use ("coco" | "forward-watch" |
        # "marine-surveillance"). Must match the loaded weights: raw class ids
        # collide across models (forward-watch 0 = ship, COCO 0 = person), so
        # decoding with the wrong table mislabels every detection — a "ship"
        # read as "person" below the horizon becomes a phantom man-overboard.
        self._model_name = model_name
        names = weights_class_names(self._model, weights)
        problem = model_class_mismatch(model_name, names)
        if problem:
            # Refuse to start rather than serve detections decoded with the
            # wrong table (silently missing vessels or phantom persons).
            raise ValueError(f"{weights}: {problem}; set detector.model and the weights "
                             "as a pair (docs/training-archipelago.md)")
        if names is None:
            _log.warning("%s: no class names to check against detector.model=%r",
                        weights, model_name)
        self._device = device
        self._conf = confidence
        self._imgsz = imgsz
        self._tracker_cfg = _resolve_tracker_cfg(tracker_cfg)
        self._lock = threading.Lock()
        # Waterline re-identification settings for each camera's VelocityTracker.
        self._reid_opts = reid_opts or {}
        # Per-camera state. _trackers holds each camera's Ultralytics ByteTracker
        # list (swapped into the predictor before each call); _vels holds each
        # camera's pixel-velocity history.
        self._trackers: Dict[str, list] = {}
        self._vels: Dict[str, VelocityTracker] = {}
        # Batched path: one ByteTracker per stream driven manually.
        self._bt: Dict[str, object] = {}
        self._batcher = (_Batcher(self._run_batch, batch_size, batch_wait_ms / 1000.0)
                         if batch_cameras else None)

    def detect_and_track(
        self, frame: Frame, stream: str = "default", max_det: int | None = None
    ) -> List[RawTrack]:
        if self._batcher is not None:
            return self._batcher.submit(stream, (frame, max_det))
        with self._lock:
            # Always call with persist=True. Ultralytics only (re)registers its
            # tracker callbacks when the predictor has no `trackers` attribute,
            # and a persist=False call leaves a callback that recreates the
            # tracker every frame (resetting IDs). So we keep `trackers` set at
            # all times: restore the calling camera's saved tracker, or hand a
            # newly-built one to a camera we haven't seen yet (never delete the
            # attr — that would re-register callbacks and double-update tracks).
            pred = getattr(self._model, "predictor", None)
            if pred is not None:
                pred.trackers = self._trackers.get(stream) or self._new_trackers()
            results = self._model.track(
                frame.image, persist=True, tracker=self._tracker_cfg,
                conf=self._conf, imgsz=self._imgsz, device=self._device,
                max_det=max_det, verbose=False,
            )
            self._trackers[stream] = self._model.predictor.trackers
            vel = self._vels.setdefault(stream, VelocityTracker(
                frame_w=float(frame.image.shape[1]), **self._reid_opts))
            tracks = self._parse(results, frame, vel)
            if max_det is not None:
                tracks = sorted(tracks, key=lambda tr: tr.confidence, reverse=True)[:max_det]
            return tracks

    def _run_batch(self, batch: dict) -> dict:
        """Run one batched inference over {stream: (frame, max_det)} and return
        {stream: [RawTrack]}. One GPU inference for all frames; each stream's
        ByteTrack is then updated manually (mirrors Ultralytics' tracker wiring).
        """
        import torch

        streams = list(batch.keys())
        imgs = [batch[s][0].image for s in streams]
        max_det = max((batch[s][1] or 0) for s in streams) or None
        with self._lock:  # single CUDA context; only one batched run at a time
            results = self._model.predict(
                imgs, conf=self._conf, imgsz=self._imgsz, device=self._device,
                max_det=max_det, verbose=False)
            out: dict = {}
            for s, result in zip(streams, results):
                tracker = self._bt.get(s) or self._new_trackers()[0]
                self._bt[s] = tracker
                det = result.boxes.cpu().numpy()
                tracks = tracker.update(det, result.orig_img)
                if len(tracks):
                    idx = tracks[:, -1].astype(int)
                    result = result[idx]
                    result.update(boxes=torch.as_tensor(tracks[:, :-1]))
                # else: leave raw boxes (no ids), matching Ultralytics behaviour
                vel = self._vels.setdefault(s, VelocityTracker(
                    frame_w=float(batch[s][0].image.shape[1]), **self._reid_opts))
                trk = self._parse([result], batch[s][0], vel)
                md = batch[s][1]
                if md is not None:
                    trk = sorted(trk, key=lambda t: t.confidence, reverse=True)[:md]
                out[s] = trk
            return out

    def _new_trackers(self) -> list:
        """Build a fresh ByteTracker list the way Ultralytics' on_predict_start
        does, so a new camera starts with its own tracker instead of inheriting
        whichever camera ran last."""
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(self._tracker_cfg)))
        return [TRACKER_MAP[cfg.tracker_type](args=cfg)]

    @staticmethod
    def _box_arrays(boxes):
        """Pull the whole result off the device in four transfers.

        Iterating a Boxes object and reading ``b.cls[0]`` / ``b.conf[0]`` /
        ``b.xyxy[0]`` / ``b.id[0]`` per detection is four device-to-host copies
        (each a CUDA sync) per box — ~80 syncs a frame at max_det 20, all of it
        inside the detector lock, so the other camera's inference waits on it.
        The tensors are contiguous, so one .cpu() each covers every box.
        """
        def host(t):
            if t is None:
                return None
            cpu = getattr(t, "cpu", None)
            return t if cpu is None else cpu().numpy()

        return host(boxes.xyxy), host(boxes.conf), host(boxes.cls), host(boxes.id)

    def _parse(self, results, frame: Frame, vel: VelocityTracker) -> List[RawTrack]:
        out: List[RawTrack] = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None:
            return out
        xyxy, confs, classes, ids = self._box_arrays(boxes)
        active = set()
        for i in range(len(xyxy)):
            raw_cls = int(classes[i])
            conf = float(confs[i])
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            w, h = x2 - x1, y2 - y1
            tid: Optional[int] = None if ids is None else int(ids[i])
            # Decode through the active model's class map (and remap non-COCO raw
            # ids into their wire-safe synthetic band), same as the DeepStream
            # pipeline, so `coco_class` on the wire is unambiguous.
            label, cls = label_for_model(self._model_name, raw_cls)
            vx = vy = 0.0
            age = 0
            disp = tid
            stable = None
            if tid is not None:
                # Waterline re-id first: a partial re-detection (hull only) of a
                # known target must continue that track, not mint a new id. All
                # per-track state is keyed on the canonical id it returns, and
                # velocity is anchored at the bbox bottom-center (the waterline),
                # which stays put when the box flips partial <-> full.
                tid = vel.resolve(tid, frame.seq, x1, y1, w, h, label)
                vx, vy, age = vel.update(tid, frame.seq, x1 + w / 2, y1 + h)
                disp = vel.display_id(tid)
                stable = vel.stable_id(tid)
                active.add(tid)
            out.append(RawTrack(track_id=disp, stable_id=stable, cls=cls,
                                label=label, confidence=conf,
                                x=x1, y=y1, w=w, h=h, vx=vx, vy=vy, age_frames=age))
        vel.prune(active, frame.seq)
        return out
