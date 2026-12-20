"""DeepStream GPU pipeline — zero-copy decode → inference → tracking.

Architecture
============
All camera frames stay in NVMM (Jetson unified GPU/CPU memory) from RTSP
decode through TRT inference. The CPU never touches a pixel before inference.

    rtspsrc(N)
        → nvv4l2decoder       # hardware H.264/H.265 decode; output: NVMM NV12
        → nvvideoconvert      # colour-space: stays in NVMM
        → nvstreammux         # batch N cameras into one NVMM buffer (native WxH)
        → nvinfer             # reads NVMM directly → TRT engine (FP16) → detections
                              # (VIC letterbox-scales the batch to imgsz on the way in)
        → nvtracker           # NvDCF on GPU → stable track IDs
        → [nvvideoconvert(NVMM NV12) → nvof]   # OPTIONAL (detector.optical_flow):
                              # Orin OFA hardware block; attaches per-source flow
                              # vectors as frame user meta. Off by default.
        → nvvideoconvert      # → NVMM RGBA (for nvdsosd; probe maps it for horizon)
        → queue               # own streaming thread: the Python probe below can
                              # never stall the GPU chain above (see _build_pipeline)
        → [pad probe]         # reads NvDsObjectMeta + attaches display meta (no pixel copy)
        → nvstreamdemux       # split batch back into per-camera NVMM buffers
        → (per camera) nvdsosd → nvvideoconvert(NVMM I420) → nvjpegenc → appsink
                              # per-camera OSD renders only that source's display meta

Display path is now fully zero-copy: pixels stay in NVMM through overlay + JPEG
encode and only the compressed bytes reach the CPU, on the per-camera appsink
(_on_jpeg_sample → LatestFrame). The single remaining host pixel access is the
auto-horizon surface map, throttled to ~1/s per camera (_horizon_for); explicit
horizon calibration avoids it entirely.

What is eliminated vs. pipeline.py
====================================
  Before: nvv4l2dec(NVMM) → nvvidconv(BGRx NVMM) → videoconvert(BGR CPU)
          → numpy → model.track() CUDA memcpy → TRT
  After:  nvv4l2dec(NVMM) → nvstreammux(NVMM batch) → nvinfer(TRT reads NVMM)

  GPU tracking:
    Before: ByteTrack in Python on CPU
    After:  NvDCF in nvtracker on GPU

  Batch serialisation:
    Before: CameraWorker threads serialize on a Python lock (one camera at a time)
    After:  nvstreammux batches both cameras; nvinfer infers the full batch in one
            kernel call; nvtracker updates both streams in parallel on GPU

Prerequisites
=============
  sudo apt-get install deepstream-7.1
  pip install /opt/nvidia/deepstream/deepstream/lib/pyds-*.whl

  # Build custom deepstream-yolo nvinfer parser (C, one-time on Jetson; shared
  # by YOLOv8- and YOLO11-format output):
  git clone https://github.com/marcoslucianops/DeepStream-Yolo /tmp/ds-yolo
  CUDA_VER=$(nvcc --version | grep -oP 'V\\K[0-9]+\\.[0-9]+') \\
      make -C /tmp/ds-yolo/nvdsinfer_custom_impl_Yolo
  cp /tmp/ds-yolo/nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so \\
      vision-service/deepstream/

  # Export raw YOLO11n ONNX (no end-to-end NMS — deepstream-yolo requirement),
  # sized to match detector.imgsz:
  cp /tmp/ds-yolo/utils/export_yolo11.py .
  python3 export_yolo11.py -w models/yolo11n.pt -s 768 --opset 16 --dynamic --simplify
  # nvinfer auto-builds the engine on first run; or pre-build with trtexec:
  # trtexec --onnx=deepstream/yolo11n_ds.onnx --fp16 \\
  #         --saveEngine=deepstream/yolo11n_ds.onnx_b2_gpu0_fp16.engine \\
  #         --minShapes=images:1x3x768x768 --optShapes=images:2x3x768x768 \\
  #         --maxShapes=images:2x3x768x768
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .api.osd import draw_event
from .attitude import AttitudeStore
from .config import CameraConfig, Settings
from .detector.base import RawTrack
from .detector.classmap import (
    MODEL_PGIE_CONFIG,
    expand_labels,
    label_for_model,
)
from .detector.stabilizer import TrackStabilizer, cap_targets_sticky, make_stabilizer
from .detector.tracker import VelocityTracker, reid_options
from .geometry import (
    detect_horizon_y,
    estimate_bearing,
    estimate_range,
    person_in_water,
    resolve_horizon,
)
from .motion import CameraFlowState, estimate_global_motion
from .pipeline import _drop_contained_targets  # shared geometry filter, same package
from .schemas import (
    Backend,
    BBox,
    CalibrationStatus,
    DetectionEvent,
    FrameSize,
    Geometry,
    Inference,
    PixelVelocity,
    RangeMethod,
    Target,
)
from .util import EventBuffer, LatestFrame

_STALL_TIMEOUT_S = 5.0  # mirror pipeline.py: flag a camera with no frames this long
# Self-heal threshold: if EVERY camera has been silent this long while detection
# is enabled, the fault is pipeline-level (stale RTSP sessions, stuck muxer —
# cases where the bus posts no ERROR so the supervisor won't act on its own).
# The watchdog quits the loop so the supervisor rebuilds with fresh RTSP
# connections. Comfortably above the RTSP preroll time so a slow start can't
# trigger a rebuild storm.
_STALL_REBUILD_S = 20.0
# Same self-heal for a SUBSET of the cameras. rtspsrc never re-establishes a
# session it has lost, and a dead source posts nothing on the bus, so a dome
# that misses the rebuild above (still booting, its switch/DHCP server not back
# yet) stays dark for the life of the container while the others keep streaming
# — observed after a modem/switch reboot: one rebuild, then "no frames for 649s"
# climbing forever. Longer than the all-stalled threshold: a camera that is
# merely slow to re-preroll gets time to come back on its own first.
_SINGLE_STALL_REBUILD_S = 60.0
# Rebuilding for one dead camera costs the healthy ones a few seconds of
# detection and re-allocates every NVMM pool, so a dome that stays dead
# (unplugged, failed PSU) must not churn the pipeline forever: each attempt that
# does not bring it back doubles the wait, up to the cap. Delivery from every
# camera resets the spacing to the initial value (see _watchdog).
_SINGLE_STALL_COOLDOWN_S = 120.0
_SINGLE_STALL_COOLDOWN_MAX_S = 900.0
# Zero-copy keeps pixels in NVMM, so auto-horizon (which needs host pixels) is
# refreshed by mapping the RGBA surface at most this often per camera — rare
# enough that the per-frame path stays copy-free, frequent enough to track a
# horizon that drifts with the boat's pitch/roll.
_HORIZON_REFRESH_S = 1.0
_GST_CLOCK_TIME_NONE = 0xFFFF_FFFF_FFFF_FFFF  # GStreamer "invalid timestamp" sentinel
# Auto-restart after a fatal GStreamer error/EOS: a transient RTSP/decoder glitch
# must not take detection down until a manual container restart. The supervisor
# rebuilds the pipeline with exponential backoff and keeps trying (a safety
# system should keep attempting to recover) — in-process while that can work,
# and via a process exit for the restart policy when it cannot (see
# _RESTART_MAX_SHORT_LIVED); the restart count and last error are surfaced in
# /health so a flapping feed is visible.
_RESTART_BACKOFF_INITIAL_S = 2.0
_RESTART_BACKOFF_MAX_S = 30.0
# Window after a rebuild during which /health still reports "degraded". Once a
# restart is older than this and the pipeline has stayed up, health returns to
# "ok" — a single recovered restart shouldn't mark the container unhealthy for
# its whole life. Comfortably longer than the max backoff so a flapping pipeline
# (which restarts again before the window closes) keeps reading degraded.
_RESTART_DEGRADED_WINDOW_S = 120.0
# Longest a teardown may take to reach NULL. Normally about a second, RTSP
# TEARDOWN included. Beyond this the graph is wedged, and nothing inside the
# process can unwedge it: observed on an Orin Nano when a rebuild ran short of
# NVMM, the decoders sat waiting on buffer pools that could never fill, and
# set_state(NULL) never returned — the supervisor hung with it, so detection
# stayed down indefinitely while the process, and so the container, stayed up.
# A fresh process starts cleanly under the same memory pressure (it does not
# carry the old graph's allocations), so exit and let the container's restart
# policy provide one.
_TEARDOWN_TIMEOUT_S = 15.0
# Exit status for that case (EX_SOFTWARE), distinct from a normal shutdown.
_WEDGED_EXIT_CODE = 70
# How long a rebuilt pipeline must keep running before the fault that ends it
# counts as a NEW, isolated one rather than the same unresolved trouble. Without
# this the backoff resets on any pipeline that merely reaches PLAYING — and the
# failure mode below does reach PLAYING, dying about a second later on its first
# buffer. Observed 2026-09-18: four rebuilds all logged "rebuilding in 2s" and
# re-allocated a two-camera graph every ~3s at exactly the moment the board had
# no memory to give.
_RESTART_HOLDDOWN_S = 60.0
# Consecutive rebuilds that reach PLAYING and then die inside the hold-down
# before the supervisor gives up on this process. The trigger is a graph that
# aborts or leaks its GPU/NVMM allocations (a CUDA fault during teardown, an
# nvtracker OOM): what the next rebuild is short of is precisely what the failed
# ones are still holding, so no in-process attempt can win — measured here as
# 11 OOMs in 20 in-process rebuilds, against a fresh process that comes up
# cleanly under the same pressure. A bring-up that never reaches PLAYING is
# deliberately NOT counted: that is a missing plugin or a bad camera URL, which
# a container restart does not fix, so it keeps retrying in-process forever.
_RESTART_MAX_SHORT_LIVED = 3
# Exit status for that case (EX_OSERR — the board, not the code, ran out).
_UNRECOVERABLE_EXIT_CODE = 71
# Liveness check that does not depend on the supervisor. Every recovery above
# runs on the supervisor thread or in the GLib loop, so if that thread itself
# blocks in a GStreamer/GLib call that no timeout covers, nothing acts. Seen on
# an Orin Nano 2026-12-18: after a CUDA fault the fresh process's third rebuild
# died on "failed to activate bufferpool", the supervisor never logged again
# (no restart counted, no teardown timeout, no exit), and detection stayed down
# for 12 hours while /health said "degraded" and the process, and so the
# container, stayed up. A plain thread that touches no GStreamer therefore exits
# the process when detection is enabled and there has been neither a frame nor
# a supervisor step for _HANG_EXIT_S, and the restart policy brings a fresh one.
# Normal recovery never goes that long without a step: a stall rebuild comes
# every _STALL_REBUILD_S, a backoff is at most _RESTART_BACKOFF_MAX_S and a
# teardown at most _TEARDOWN_TIMEOUT_S, so a camera outage keeps riding along
# in-process as before.
_HANG_EXIT_S = 180.0
# The same, while a pipeline is being brought up: nvinfer builds a missing
# TensorRT engine inside that call, which takes minutes on an Orin and longer
# on a Xavier, with no frame and no supervisor step meanwhile.
_BRING_UP_HANG_EXIT_S = 1800.0
_HANG_CHECK_S = 5.0
# How long the hang exit waits for its log line before exiting regardless: the
# logging lock could be part of what is stuck.
_HANG_LOG_TIMEOUT_S = 5.0
# Element names of the optional NVIDIA OFA (optical flow) branch. Kept in one
# place so the bus-error handler can recognise an OFA fault and fall back.
_OF_ELEMENTS = ("ofconv", "ofcaps", "of")
_DEEPSTREAM_DIR = Path(__file__).resolve().parent.parent / "deepstream"
_TRACKER_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
_TRACKER_CFG_STOCK = Path(
    "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app"
    "/config_tracker_NvDCF_perf.yml"
)


def stale_engine_error(pgie_cfg: Path, stale: str) -> Optional[str]:
    """Why the selected model must not start, or None.

    ``stale`` is VISION_DS_STALE_ENGINES from the container entrypoint: the
    ONNX files whose cached TensorRT engine it could not check or remove. nvinfer
    would run such an engine even when it was built from another ONNX, i.e. a
    different detector than the one selected, so that model fails closed. It
    also names an image's model the entrypoint could not install over the
    volume's older copy, which must not run in its place either. Other models
    in the list do not matter: they are not running.
    """
    names = set(stale.split())
    if not names:
        return None
    onnx = None
    for line in Path(pgie_cfg).read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "onnx-file":
            onnx = Path(value.strip()).name
    if onnx not in names:
        return None
    return (
        f"the cached TensorRT engine for {onnx} may be built from another "
        f"{onnx}, and the container could not check or remove it, or could not "
        f"install the image's {onnx} (see the deepstream-entrypoint lines above "
        "in the log). If it says 'cannot refresh', make room in the deepstream "
        "volume, or make it writable for UID 10001, and restart: the next start "
        "copies the image's model in. If it says 'cannot "
        f"hash', make deepstream/{onnx} readable or copy in a good one again. "
        f"If it says 'cannot remove' or 'cannot record', remove "
        f"deepstream/{onnx}_b*.engine and make the folder writable for UID "
        "10001: on a source build with "
        "vision-service/scripts/fix_host_permissions.sh, on a release image in "
        "the deepstream volume (docs/training-archipelago.md shows how). Then "
        "restart."
    )


def _main_chain_links(mux, pgie, tracker, of_chain, dispconv, dispcaps, probeq,
                      demux) -> List[tuple]:
    """Element pairs to link for the batched chain, in order.

    Pure list-building, kept out of _build_pipeline so the optical-flow splice
    and the probe-queue placement can be asserted without GStreamer: a wrong
    order here would only surface as a link failure on the Jetson.

        mux → pgie → tracker [→ ofconv → ofcaps → nvof] → dispconv → dispcaps
            → probeq → demux
    """
    links = [(mux, pgie), (pgie, tracker)]
    if of_chain:
        # Chain the OFA elements between the tracker and dispconv, in the order
        # _build_optical_flow returned them.
        links += list(zip((tracker, *of_chain), (*of_chain, dispconv)))
    else:
        links.append((tracker, dispconv))
    links += [(dispconv, dispcaps), (dispcaps, probeq), (probeq, demux)]
    return links


# NvDCF requires its working resolution to be a multiple of this (both axes).
_TRACKER_ALIGN = 32


def _tracker_dims(imgsz: int, mux_w: int, mux_h: int) -> tuple:
    """NvDCF working resolution ``(width, height)`` for the tracker.

    Width follows the inference size (``imgsz``); height keeps the muxer's
    aspect ratio so the frame the tracker sees is a uniform downscale of the
    camera image, not a squashed one — the correlation filter and the
    colour-names features behave the same in x and y, and a hull keeps its
    shape between frames. Both axes are rounded to a multiple of 32 (an NvDCF
    requirement) and never below 32.

    1280x960 at imgsz 768 → 768x576; at 640 → 640x480. (The previous fixed
    768x384 was inherited from NVIDIA's 16:9 sample and squashed a 4:3 source
    2:1 vertically, halving the vertical resolution the tracker had to work
    with.)
    """
    a = _TRACKER_ALIGN
    w = max(a, (int(imgsz) // a) * a)
    if mux_w <= 0 or mux_h <= 0:
        return w, w
    h = int(round(w * mux_h / mux_w / a)) * a
    return w, max(a, h)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _check_imports() -> None:
    """Raise ImportError with actionable install instructions if pyds/GI is absent."""
    try:
        import gi
        gi.require_version("Gst", "1.0")
        import pyds  # noqa: F401  # type: ignore[import]
        from gi.repository import Gst  # noqa: F401
    except Exception as exc:
        raise ImportError(
            "DeepStream Python bindings (pyds) not available.\n"
            "Both DeepStream images ship them; this usually means the service is\n"
            "running outside one. Install to match the board's JetPack:\n"
            "  JetPack 6: sudo apt-get install deepstream-7.1\n"
            "  JetPack 5: sudo apt-get install deepstream-6.3\n"
            "  pip install /opt/nvidia/deepstream/deepstream/lib/pyds-*.whl\n"
            "See vision-service/config/deepstream.yaml for full setup instructions."
        ) from exc


def _tracker_cfg_path() -> str:
    """Return path to the NvDCF YAML config, preferring our tuned copy."""
    local = _DEEPSTREAM_DIR / "nvdcf_config.yml"
    if local.exists():
        return str(local)
    if _TRACKER_CFG_STOCK.exists():
        return str(_TRACKER_CFG_STOCK)
    raise FileNotFoundError(
        f"NvDCF tracker config not found at {local} or {_TRACKER_CFG_STOCK}. "
        "Either install DeepStream (7.x on JetPack 6, 6.3 on JetPack 5) or create "
        "vision-service/deepstream/nvdcf_config.yml."
    )


# ── Per-camera lightweight proxy (exposed as pipeline.workers for /health) ──


@dataclass
class _CameraProxy:
    """Stand-in for CameraWorker; exposes .error for /health and /control."""
    name: str
    error: Optional[str] = None
    # MONOTONIC time of the last frame this camera produced; the watchdog flags
    # a wedged RTSP feed as an error after STALL_TIMEOUT_S (one dead camera in a
    # multi-cam batch otherwise goes unnoticed because the pipeline stays alive).
    # Monotonic, not wall-clock: a Jetson has no battery RTC, so chrony/GPS steps
    # the clock — typically while RTSP is still prerolling. A forward step would
    # read as "every camera stalled" and rebuild a healthy pipeline; a backward
    # step would mask a real stall for the length of the step.
    last_frame_at: float = field(default_factory=time.monotonic)
    # Has this camera produced a frame since the current pipeline was built?
    # _bring_up resets last_frame_at to "now" for everyone, so the stall clock
    # alone cannot tell "delivering again" from "freshly rebuilt and still
    # silent" — and the watchdog must not read the latter as a recovery.
    delivered: bool = False


# ── Per-camera mutable inference state (accessed only from GLib probe thread) ──


@dataclass
class _StreamState:
    cam: CameraConfig
    settings: Settings
    stabilizer: Optional[TrackStabilizer]
    vel: VelocityTracker = field(default_factory=VelocityTracker)
    seq: int = 0
    confidence: float = 0.35
    allowed_labels: Optional[frozenset] = None
    min_target_range_m: float = 0.0
    # Last processed buffer PTS — used to drop muxer frame repeats so output never
    # exceeds the camera's real frame rate. dup_skipped counts those drops.
    last_pts: int = -1
    dup_skipped: int = 0
    # Throttled auto-horizon cache (zero-copy path): last detected horizon and the
    # monotonic time it was computed, so we only map the surface ~1/s.
    horizon_y_cached: Optional[float] = None
    last_horizon_t: float = 0.0
    # Track ids emitted in the last event, for the sticky max-targets cap.
    emitted_ids: set = field(default_factory=set)


# ── Main pipeline ─────────────────────────────────────────────────────────────


class DeepStreamPipeline:
    """Drop-in replacement for Pipeline using NVIDIA DeepStream.

    Exposes exactly the same interface as Pipeline (events, frames, workers,
    start/stop, set_* methods) so main.py can select either without changes to
    the rest of the service.
    """

    def __init__(self, settings: Settings, logger) -> None:
        self.settings = settings
        self._log = logger
        self.events = EventBuffer(maxlen=settings.server.event_buffer)
        self.frames = LatestFrame()
        # workers mirrors Pipeline.workers: name → proxy with .error for /health
        self.workers: Dict[str, _CameraProxy] = {
            cam.name: _CameraProxy(cam.name) for cam in settings.cameras
        }
        self.started_at = time.time()
        self.active_camera: str = settings.cameras[0].name if settings.cameras else "forward"
        self.mode_hint: Optional[str] = None
        self.enabled: bool = True
        # Boat attitude pushed by the SignalK plugin (POST /attitude), read per
        # frame for IMU horizon compensation.
        self.attitude = AttitudeStore()

        # Per-camera inference state — written only during start(), read only
        # from the GLib probe callback thread after that.
        self._states: Dict[str, _StreamState] = {}

        # Map source_id (0, 1, …) → camera name; populated during start().
        self._src_idx_to_name: Dict[int, str] = {}

        # GStreamer pipeline + GLib main loop (in daemon thread)
        self._gst = None
        self._loop = None
        # Bus signal watch and watchdog timer of the CURRENT pipeline, so
        # _tear_down can remove both instead of leaving one behind per rebuild.
        self._bus = None
        self._watchdog_id: Optional[int] = None
        self._GLib = None
        # Binding modules, cached by start() for the per-frame callbacks.
        self._Gst = None
        self._pyds = None
        # Supervisor thread: runs the GLib loop and rebuilds the pipeline with
        # backoff after a fatal GStreamer error/EOS (see _supervise).
        self._supervisor: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        # The hang watch (see _HANG_EXIT_S): the last supervisor step, whether a
        # bring-up is under way, and the thread that checks them.
        self._progress_at = time.monotonic()
        self._bringing_up = False
        self._hang_thread: Optional[threading.Thread] = None
        # The watch's one log helper (see _hang_log_off_thread).
        self._hang_log: Optional[threading.Thread] = None
        # Process exit for a wedged teardown; a seam so tests can observe it.
        self._exit = os._exit
        self._restart_count = 0
        self._last_error: Optional[str] = None
        # Frames whose probe work raised (see _probe_callback); logged with a
        # traceback on the first and every 100th so a repeating fault is visible
        # without flooding the vessel's log.
        self._probe_errors = 0
        # Why the GLib loop was quit deliberately (detection toggle, watchdog
        # stall rebuild) — None when it exited on its own (bus ERROR/EOS).
        # Written by _quit_loop / consumed once by _supervise.
        self._exit_reason: Optional[str] = None
        # Gates supervisor rebuilds: cleared while detection is disabled so the
        # pipeline stays fully torn down (a live RTSP pipeline can't sit PAUSED
        # — the sessions go stale and never deliver frames again on resume).
        self._enabled_evt = threading.Event()
        self._enabled_evt.set()
        # Monotonic timestamp of the most recent rebuild, so /health can treat a
        # restart as "degraded" only while it is recent (actively recovering)
        # rather than latching on the cumulative count for the container's life.
        self._last_restart_ts: Optional[float] = None
        # Single-camera stall rebuilds (see _watchdog): when the last one fired
        # and how long to wait before the next. Kept on the pipeline, not on the
        # watchdog timer, so the escalation survives the rebuild it triggers.
        self._last_single_stall_rebuild: Optional[float] = None
        self._single_stall_cooldown: float = _SINGLE_STALL_COOLDOWN_S

        # Holds generated nvdewarper config files; cleaned up on stop().
        self._dewarp_tmp: Optional[tempfile.TemporaryDirectory] = None

        # ── NVIDIA OFA (optical flow), optional and measurement-only ──────────
        # Per-camera state objects: written by the probe thread, read by the
        # FastAPI thread via optical_flow_status(). One object per camera, so
        # two streams never share flow history.
        self._of_enabled: bool = bool(settings.detector.optical_flow)
        self._of_stale_s: float = settings.detector.optical_flow_stale_ms / 1000.0
        # Set when OFA has failed and was dropped so the vision pipeline can
        # keep running; the next rebuild then omits the nvof elements. Stays
        # None when optical_flow_required is set (the fault must stay visible).
        self._of_failed: Optional[str] = None
        self._flow: Dict[str, CameraFlowState] = {
            cam.name: CameraFlowState(cam.name, enabled=self._of_enabled)
            for cam in settings.cameras
        }

        # Runtime-adjustable via /control; guarded by _lock because they are
        # written from FastAPI/uvicorn threads and read from the GLib probe thread.
        self._lock = threading.Lock()
        self._confidence: float = settings.detector.confidence
        # The operator's object-type selection as given (None => all), reported
        # by labels(); detections are filtered on its expansion, in which
        # "vessel" also admits the vessel subtypes (boat, ship, ...).
        self._selected_labels: Optional[List[str]] = (
            sorted(set(settings.detector.classes)) if settings.detector.classes else None
        )
        self._allowed_labels: Optional[frozenset] = expand_labels(settings.detector.classes)
        self._min_target_range_m: float = settings.detector.min_target_range_m
        self._max_det: int = settings.detector.max_det

    # ── Public Pipeline interface ─────────────────────────────────────────────

    def start(self) -> None:
        _check_imports()
        import gi
        gi.require_version("Gst", "1.0")
        import pyds  # type: ignore[import]
        from gi.repository import GLib, Gst

        Gst.init(None)
        # Cache the bindings: the appsink and probe callbacks run per frame and
        # per batch, and `gi.require_version` + `from gi.repository import`
        # on every call is avoidable overhead on those hot paths.
        self._Gst = Gst
        self._pyds = pyds
        self._stopping.clear()
        self._beat()
        # Started before the first bring-up, so a bring-up that never returns is
        # caught too (after _BRING_UP_HANG_EXIT_S, which leaves an engine build
        # its time).
        self._hang_thread = threading.Thread(
            target=self._hang_watch, daemon=True, name="ds-hang-watch")
        self._hang_thread.start()

        # First bring-up happens synchronously so a hard misconfiguration (bad
        # RTSP URL, missing plugin) still fails fast at startup. Subsequent
        # failures are recovered by the supervisor instead of going dark.
        try:
            self._watched_bring_up(Gst, GLib)
        except Exception:
            self._stopping.set()  # no pipeline to watch: end the hang watch too
            raise
        self._supervisor = threading.Thread(
            target=self._supervise, args=(Gst, GLib), daemon=True, name="ds-supervisor")
        self._supervisor.start()

    def _bring_up(self, Gst, GLib) -> None:
        """Build the pipeline, set it PLAYING, and create (but do not run) the
        GLib loop + stall watchdog. Raises on a hard state-change failure."""
        # FRESH per-stream inference state on every (re)build — never carry it
        # across pipelines. A rebuilt nvtracker restarts track IDs from scratch,
        # so stale TrackStabilizer state would hand a NEW track that reuses an
        # old ID the dead track's identity: already past the confirm debounce,
        # hysteresis latched ON (emits below the confidence gate), EMA seeded by
        # the old boat, stale coast velocity (observed live after a detection
        # off/on toggle: 0.19-0.29 confidence targets streaming immediately).
        # last_pts must reset too or the dup-frame guard can drop every frame of
        # a new pipeline whose PTS restarts lower. Runtime /control values are
        # preserved via their mirrors (self._confidence & co). Safe to swap
        # wholesale: no probe is running here (old pipeline is torn down).
        d = self.settings.detector
        for i, cam in enumerate(self.settings.cameras):
            self._src_idx_to_name[i] = cam.name
            stab = make_stabilizer(d)
            with self._lock:
                # A supervised rebuild replaces the whole _StreamState, but the
                # stable_id counter must survive it: a repeated serial would
                # rebind a blip identity (VIS-<cam>-<n>) to a different vessel
                # within the same service session.
                prev = self._states.get(cam.name)
                serial_start = prev.vel.next_serial if prev is not None else 1
                self._states[cam.name] = _StreamState(
                    cam=cam, settings=self.settings, stabilizer=stab,
                    confidence=self._confidence, allowed_labels=self._allowed_labels,
                    min_target_range_m=self._min_target_range_m,
                    # Display ids use the full 10..99 pool regardless of the
                    # max-targets cap: the cap bounds how many targets are
                    # SHOWN per frame, not what they are NAMED — a small pool
                    # sized to the cap recycles numbers so fast that a freed id
                    # lands on a different vessel within seconds.
                    # frame_w: detections are in mux (native camera) coordinates,
                    # so the re-id edge-clip relaxation must judge against the
                    # mux width, not the inference square.
                    vel=VelocityTracker(frame_w=float(d.mux_width),
                                        serial_start=serial_start,
                                        **reid_options(d)),
                )

        # Optical flow is temporal: a rebuilt pipeline starts a new nvof epoch,
        # so the previous camera's flow history must not survive into it. The
        # first frame after a (re)build legitimately carries no flow metadata.
        for flow in self._flow.values():
            flow.reset()
            if self._of_failed:
                flow.fail(self._of_failed)

        # _build_pipeline assigns self._gst as soon as the Pipeline object
        # exists, so a throw part-way through construction still leaves the
        # half-built graph reachable for _tear_down.
        self._build_pipeline(Gst)

        bus = self._gst.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)
        self._bus = bus

        ret = self._gst.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            # Leave nothing behind in READY/PAUSED: GStreamer refuses to dispose
            # elements that are not NULL, so a half-started graph keeps its RTSP
            # sockets, NVDEC instances and NVMM buffer pools for the life of the
            # process. On a board where bring-up failed for lack of NVMM in the
            # first place, that makes every following attempt likelier to fail.
            self._tear_down(Gst)
            raise RuntimeError(
                "DeepStream pipeline failed to enter PLAYING state. "
                "Check GStreamer plugin availability and RTSP camera URLs."
            )

        self._loop = GLib.MainLoop()
        # Stall watchdog: fires in the GLib loop thread. last_frame_at is written
        # by the per-camera appsink streaming threads (_on_jpeg_sample); a float
        # attribute store is atomic under the GIL, so no extra locking. Reset
        # each camera's clock to "now" first so the RTSP preroll grace period
        # starts here.
        now = time.monotonic()
        for proxy in self.workers.values():
            proxy.last_frame_at = now
            proxy.delivered = False
            # Clear any error left from a prior fault (the GStreamer error stamped
            # on every camera by _on_bus_message, or a stale "no frames" flag);
            # the pipeline is healthy again here. Historical detail is kept in
            # self._last_error / /health's pipeline_last_error.
            proxy.error = None
        # Keep the source id: a GLib timer cannot fire while no main loop is
        # running the default context, so a watchdog from a previous pipeline
        # survives the gap between loops and then sees a running loop again.
        # Over a flapping multi-day deployment those accumulate, every one of
        # them able to quit the loop. Remove ours explicitly on teardown.
        self._watchdog_id = GLib.timeout_add_seconds(2, self._watchdog)
        self._GLib = GLib
        # Respect a current disable across rebuilds: if detection was toggled off,
        # a recovered pipeline must come back PAUSED, not silently resume PLAYING.
        if not self.enabled:
            try:
                self._gst.set_state(Gst.State.PAUSED)
            except Exception:  # pragma: no cover - hardware dependent
                pass
        self._log.info(
            "DeepStream pipeline %s: %d camera(s) → nvinfer(%s) → nvtracker",
            "PLAYING" if self.enabled else "PAUSED (detection disabled)",
            len(self.settings.cameras), self.settings.detector.model,
        )

    def _tear_down(self, Gst) -> None:
        """Set the current pipeline to NULL and drop the loop reference. Safe to
        call repeatedly (used between supervised restarts and on stop)."""
        if self._watchdog_id is not None:
            if self._GLib is not None:
                try:
                    self._GLib.source_remove(self._watchdog_id)
                except Exception:  # pragma: no cover - already removed
                    pass
            self._watchdog_id = None
        if self._bus is not None:
            # Pairs with add_signal_watch() in _bring_up; without it each rebuild
            # leaks a GSource and a closure holding this pipeline.
            try:
                self._bus.remove_signal_watch()
            except Exception:  # pragma: no cover - bus already disposed
                pass
            self._bus = None
        if self._gst is not None:
            pipeline, self._gst = self._gst, None
            self._set_null_or_exit(Gst, pipeline)
        self._loop = None

    def _set_null_or_exit(self, Gst, pipeline) -> None:
        """Drive ``pipeline`` to NULL, or give up on the process if it can't.

        The state change runs on a helper thread so the caller can stop waiting:
        a graph wedged in buffer-pool allocation never finishes going to NULL,
        and without a bound the supervisor (or stop()) blocks on it for good.
        Past ``_TEARDOWN_TIMEOUT_S`` the process exits so the container restarts
        it — an in-process rebuild is not possible once teardown itself hangs.
        """
        done = threading.Event()

        def to_null() -> None:
            try:
                pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
            finally:
                done.set()

        threading.Thread(target=to_null, name="ds-teardown", daemon=True).start()
        if done.wait(timeout=_TEARDOWN_TIMEOUT_S):
            return
        self._exit_process(
            _WEDGED_EXIT_CODE,
            "DeepStream teardown did not reach NULL within %.0fs — the graph is "
            "wedged (typically decoders stuck waiting for NVMM buffers). Exiting "
            "so the container restarts with a fresh process.", _TEARDOWN_TIMEOUT_S)

    def _exit_process(self, code: int, msg: str, *args) -> None:
        """Log why, flush the log, and end the process.

        The container's restart policy then provides the fresh process that the
        in-process paths could not. Flushing first matters: os._exit skips
        atexit and buffered handlers, and the reason for the restart is the one
        line that explains an otherwise silent container bounce in the log.
        """
        self._log_flushed(msg, *args)
        self._exit(code)

    def _log_flushed(self, msg: str, *args) -> None:
        """Log at critical and flush every handler."""
        self._log.critical(msg, *args)
        for handler in logging.getLogger().handlers:
            try:
                handler.flush()
            except Exception:  # pragma: no cover - best effort before exit
                pass

    def _supervise(self, Gst, GLib) -> None:
        """Run the GLib loop; on a fatal error/EOS, rebuild with backoff.

        start() has already brought up the first pipeline, so the first iteration
        runs that loop. When it exits (a bus ERROR/EOS quits it via
        _on_bus_message), we tear down and — unless stop() was called — rebuild
        and try again, so a transient RTSP/decoder fault can't leave detection
        permanently offline.

        The backoff escalates until a rebuild actually stays up for
        _RESTART_HOLDDOWN_S, not merely until one reaches PLAYING, and after
        _RESTART_MAX_SHORT_LIVED rebuilds that die inside that window the
        process exits for the container's restart policy — rebuilding in-process
        is the one thing that cannot fix a graph whose own leaked GPU memory is
        what the next attempt is short of.
        """
        backoff = _RESTART_BACKOFF_INITIAL_S
        short_lived = 0
        first = True
        while not self._stopping.is_set():
            if not first:
                # Stay fully torn down while detection is disabled; enable sets
                # the event and we rebuild with fresh RTSP sessions.
                while not self._stopping.is_set() and not self._enabled_evt.wait(timeout=1.0):
                    self._beat()
                if self._stopping.is_set():
                    break
                try:
                    # Deliberately no backoff reset here: reaching PLAYING is not
                    # yet recovery (see _RESTART_HOLDDOWN_S). It is reset below,
                    # once the pipeline has actually stayed up.
                    self._watched_bring_up(Gst, GLib)
                except Exception as exc:  # pragma: no cover - hardware dependent
                    # Same reasoning as the FAILURE branch in _bring_up: whatever
                    # was built before the throw must go to NULL, or it leaks.
                    self._tear_down(Gst)
                    self._last_error = str(exc)
                    self._log.error("DeepStream bring-up failed: %s", exc)
                    for proxy in self.workers.values():
                        proxy.error = f"pipeline down: {exc}"
                    if self._stopping.wait(timeout=backoff):
                        break
                    backoff = min(backoff * 2, _RESTART_BACKOFF_MAX_S)
                    continue
            first = False

            playing_since = time.monotonic()
            loop = self._loop
            if loop is not None:
                try:
                    loop.run()  # blocks until quit (error / EOS / stop)
                except Exception as exc:  # pragma: no cover - hardware dependent
                    self._last_error = str(exc)
                    self._log.error("DeepStream loop error: %s", exc)

            lived = time.monotonic() - playing_since
            self._beat()
            reason = self._exit_reason
            self._exit_reason = None
            self._tear_down(Gst)
            self._beat()
            if self._stopping.is_set():
                break

            if reason in ("detection disabled", "detection re-enabled"):
                # Deliberate teardown from the /control toggle: not a fault. No
                # restart count, no error, no backoff — the loop top gates on
                # _enabled_evt and rebuilds as soon as detection is enabled.
                self._log.info("DeepStream pipeline torn down (%s)", reason)
                continue

            if reason:
                # Watchdog-initiated rebuild (silent stall): surface it in
                # /health like any other pipeline fault.
                self._last_error = reason
            self._restart_count += 1
            self._last_restart_ts = time.monotonic()
            if lived >= _RESTART_HOLDDOWN_S:
                # It ran. Whatever ended it is a new fault, not the previous one
                # still unresolved, so meet it with a fast first retry again.
                backoff = _RESTART_BACKOFF_INITIAL_S
                short_lived = 0
            elif reason is None:
                # Counted only for a pipeline the bus killed. A watchdog rebuild
                # (reason set) is deliberate and routinely short-lived: both
                # domes off the network rebuild every _STALL_REBUILD_S, and
                # bouncing the container every third one would take the service
                # down for the length of a camera outage it is meant to ride out.
                short_lived += 1
                if short_lived >= _RESTART_MAX_SHORT_LIVED:
                    self._exit_process(
                        _UNRECOVERABLE_EXIT_CODE,
                        "DeepStream pipeline died %d times in a row within %.0fs "
                        "of reaching PLAYING (last error: %s). The failed graphs "
                        "still hold the GPU/NVMM memory the next rebuild needs, "
                        "so no in-process rebuild can win. Exiting so the "
                        "container restarts with a fresh process.",
                        short_lived, _RESTART_HOLDDOWN_S, self._last_error)
                    return
            self._log.error(
                "DeepStream pipeline exited after %.0fs (restart #%d, "
                "last_error=%s); rebuilding in %.0fs",
                lived, self._restart_count, self._last_error, backoff)
            if self._stopping.wait(timeout=backoff):
                break
            backoff = min(backoff * 2, _RESTART_BACKOFF_MAX_S)

    def _beat(self) -> None:
        """Record a supervisor step for the hang watch."""
        self._progress_at = time.monotonic()

    def _watched_bring_up(self, Gst, GLib) -> None:
        """_bring_up, with the hang watch on its longer bring-up limit."""
        self._bringing_up = True
        self._beat()
        try:
            self._bring_up(Gst, GLib)
        finally:
            # Step first, flag second: _hang_reason reads the flag before the
            # times, so a cleared flag always comes with a current step.
            self._beat()
            self._bringing_up = False

    def _hang_reason(self, now: float) -> Optional[str]:
        """Why the process should exit as hung, or None.

        Hung means detection is enabled and there has been neither a frame from
        any camera nor a supervisor step for longer than the limit. A rebuild
        resets every camera's last_frame_at, so it counts as a step as well.
        """
        if self._stopping.is_set() or not self.enabled:
            return None
        # The flag before the times (see _watched_bring_up): read the other way
        # round, a bring-up ending in between would pair its start time with
        # the short limit.
        bringing_up = self._bringing_up
        last = max([self._progress_at] + [p.last_frame_at for p in self.workers.values()])
        limit = _BRING_UP_HANG_EXIT_S if bringing_up else _HANG_EXIT_S
        idle = now - last
        if idle <= limit:
            return None
        during = " during bring-up" if bringing_up else ""
        return (f"no frame and no pipeline step for {idle:.0f}s{during} "
                f"(limit {limit:.0f}s; last error: {self._last_error})")

    def _hang_log_off_thread(self, log, *args) -> Optional[threading.Thread]:
        """Run one of the hang watch's log calls on a helper thread.

        One helper at a time: while an earlier one is still inside its log call,
        logging is stuck, so the call is skipped rather than leaving another
        blocked thread behind each time. Returns the helper, or None if skipped.
        """
        if self._hang_log is not None and self._hang_log.is_alive():
            return None
        self._hang_log = threading.Thread(
            target=log, args=args, daemon=True, name="ds-hang-log")
        self._hang_log.start()
        return self._hang_log

    def _hang_watch(self) -> None:
        """Exit the process when the pipeline is hung (see _HANG_EXIT_S)."""
        while not self._stopping.wait(timeout=_HANG_CHECK_S):
            reason = self._hang_reason(time.monotonic())
            if reason is None:
                continue
            # Log on a helper thread: if the logging lock is part of the hang,
            # the exit must not wait on it for longer than the bounded join.
            logged = self._hang_log_off_thread(
                self._log_flushed,
                "DeepStream pipeline hung: %s. Nothing in this process is "
                "recovering it, so exiting so the container restarts with a "
                "fresh process.", reason)
            if logged is not None:
                logged.join(timeout=_HANG_LOG_TIMEOUT_S)
            # Check again before committing: a stop, a /control off or a frame
            # during the wait cancels the exit, and the watch carries on. That
            # note is logged off this thread as well: a log call that blocks
            # here would end the watch, and with it any later hang's exit.
            if self._hang_reason(time.monotonic()) is None:
                self._hang_log_off_thread(
                    self._log.warning, "DeepStream hang cleared before the exit; not exiting.")
                continue
            self._exit(_WEDGED_EXIT_CODE)
            return

    def restart_info(self) -> Dict[str, object]:
        """Auto-restart telemetry for /health: how many times the GStreamer
        pipeline has been rebuilt after a fault, the last error seen, and whether
        the most recent rebuild is recent enough to still count as degraded."""
        ts = self._last_restart_ts
        recent = ts is not None and (time.monotonic() - ts) < _RESTART_DEGRADED_WINDOW_S
        return {
            "restarts": self._restart_count,
            "last_error": self._last_error,
            "recent": recent,
        }

    def stop(self) -> None:
        self._stopping.set()
        if self._loop is not None:
            self._loop.quit()
        if self._supervisor is not None:
            self._supervisor.join(timeout=5.0)
            self._supervisor = None
        if self._hang_thread is not None:
            self._hang_thread.join(timeout=_HANG_CHECK_S + 1.0)
            self._hang_thread = None
        # Ensure the pipeline is released even if the supervisor never ran.
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
            self._tear_down(Gst)
        except Exception:
            pass
        if self._dewarp_tmp is not None:
            self._dewarp_tmp.cleanup()
            self._dewarp_tmp = None
        self._log.info("DeepStream pipeline stopped")

    def set_confidence(self, value: float) -> None:
        with self._lock:
            self._confidence = value
            for st in self._states.values():
                st.confidence = value

    def set_min_target_range(self, value: float) -> None:
        with self._lock:
            self._min_target_range_m = value
            for st in self._states.values():
                st.min_target_range_m = value

    def set_labels(self, labels: Optional[list]) -> None:
        """Restrict surfaced detections to these canonical labels; empty or None
        means "all". "vessel" also admits the vessel subtypes (expand_labels)."""
        fs = expand_labels(labels)
        selected = sorted(set(labels)) if labels else None
        with self._lock:
            self._selected_labels = selected
            self._allowed_labels = fs
            for st in self._states.values():
                st.allowed_labels = fs

    def labels(self) -> Optional[list]:
        """The operator's selection as set (None => all), not its expansion."""
        with self._lock:
            selected = self._selected_labels
        return None if selected is None else list(selected)

    def set_max_targets(self, value: int) -> None:
        with self._lock:
            self._max_det = value
            self.settings.detector.max_det = value

    def max_targets(self) -> int:
        with self._lock:
            return self._max_det

    def set_active_camera(self, name: str) -> None:
        if name in self.workers:
            self.active_camera = name

    def set_enabled(self, value: bool) -> None:
        # /control re-POSTs the current state every plugin cycle — only act on a
        # real transition, otherwise we'd tear the pipeline down once a second.
        if value == self.enabled:
            return
        self.enabled = value
        # Disable must NOT merely PAUSE the pipeline: rtspsrc stops pulling from
        # the sockets, the domes' live sessions go stale, and on resume the
        # pipeline never delivers another frame (both cameras stall permanently
        # — observed live). Instead the supervisor tears the pipeline fully down
        # (NULL: decoders + nvinfer off the GPU, RTSP sessions closed — the
        # power/thermal saving PAUSED was after) and rebuilds it from scratch
        # with fresh RTSP connections on enable.
        if value:
            self.frames.resume()
            self._beat()  # the hang watch starts counting again from here
            self._enabled_evt.set()
            # If a pipeline is somehow still up (e.g. disable landed mid-rebuild
            # and left a PAUSED graph), recycle it too rather than resume stale.
            self._quit_loop("detection re-enabled")
        else:
            self.frames.pause()
            self._enabled_evt.clear()
            self._quit_loop("detection disabled")

    def _quit_loop(self, reason: str) -> None:
        """Ask the supervisor to tear down the current pipeline: record why and
        quit the GLib loop. No-op (including the reason) when no loop is up —
        a reason recorded with nothing to quit would linger and mislabel the
        NEXT genuine crash as a deliberate teardown, skipping its backoff."""
        loop = self._loop
        if loop is None:
            return
        self._exit_reason = reason
        try:
            loop.quit()
        except Exception:  # pragma: no cover - hardware dependent
            pass

    def camera_errors(self) -> Dict[str, str]:
        return {name: p.error for name, p in self.workers.items() if p.error}

    def _watchdog(self) -> bool:
        """Flag any camera that has produced no frames for STALL_TIMEOUT_S.

        Runs on the GLib loop timer. Returns True to stay scheduled; stops once
        the loop is torn down (GLib drops the source when the loop is gone).
        """
        if self._loop is None or not self._loop.is_running():
            return False
        if not self.enabled:
            # Detection disabled: the pipeline is being torn down (or sits in a
            # brief PAUSED window if the disable raced a rebuild) — silence is
            # expected, don't flag cameras or self-heal.
            return True
        now = time.monotonic()
        stalls = {name: now - p.last_frame_at for name, p in self.workers.items()}
        for name, proxy in self.workers.items():
            if stalls[name] > _STALL_TIMEOUT_S:
                # Don't clobber a hard GStreamer error already recorded on the bus.
                if not proxy.error or proxy.error.startswith("no frames"):
                    proxy.error = (f"no frames for {int(stalls[name])}s "
                                   "(camera/RTSP stalled)")
        # Every camera delivering again, each having produced a frame under THIS
        # pipeline: the feed is genuinely healthy, so the single-camera rebuild
        # below starts from its initial spacing next time rather than inheriting
        # an escalation from an outage the boat has long since driven out of.
        if (all(s <= _STALL_TIMEOUT_S for s in stalls.values())
                and all(p.delivered for p in self.workers.values())):
            self._last_single_stall_rebuild = None
            self._single_stall_cooldown = _SINGLE_STALL_COOLDOWN_S
        # Self-heal: EVERY camera silent at once is a pipeline-level fault the
        # bus never reported (stale RTSP sessions, stuck muxer) — the supervisor
        # would otherwise wait forever. Quit the loop so it rebuilds with fresh
        # RTSP connections.
        if self.workers and all(s > _STALL_REBUILD_S for s in stalls.values()):
            self._log.error(
                "DeepStream watchdog: all cameras stalled > %.0fs — rebuilding pipeline",
                _STALL_REBUILD_S)
            self._quit_loop(f"all cameras stalled > {int(_STALL_REBUILD_S)}s")
            # Returning False destroys this timer. Forget its id so _tear_down
            # doesn't try to remove it again (GLib warns "Source ID ... was not
            # found"). Only here: the loop is running, so this is the current
            # pipeline's watchdog, not a stale one.
            self._watchdog_id = None
            return False

        # Same fault, one camera at a time: the bus stays quiet, the other
        # cameras keep the pipeline alive, and nothing inside rtspsrc ever
        # retries the session it lost, so a rebuild is the only way back. Held
        # off by the escalating cooldown so a permanently dead dome interrupts
        # the working ones at a decreasing rate instead of every minute forever.
        stalled = sorted(n for n, s in stalls.items() if s > _SINGLE_STALL_REBUILD_S)
        last = self._last_single_stall_rebuild
        if stalled and (last is None or now - last >= self._single_stall_cooldown):
            self._last_single_stall_rebuild = now
            self._single_stall_cooldown = min(
                self._single_stall_cooldown * 2, _SINGLE_STALL_COOLDOWN_MAX_S)
            self._log.error(
                "DeepStream watchdog: %s stalled > %.0fs — rebuilding pipeline "
                "(if it stays dark, next attempt in %.0fs)",
                ", ".join(stalled), _SINGLE_STALL_REBUILD_S,
                self._single_stall_cooldown)
            self._quit_loop(
                f"{', '.join(stalled)} stalled > {int(_SINGLE_STALL_REBUILD_S)}s")
            self._watchdog_id = None  # see the all-stalled branch above
            return False
        return True

    def _dewarper_config_for(self, cam: CameraConfig, w: int, h: int) -> Optional[str]:
        """Return a path to an nvdewarper config for this camera, or None.

        If the camera sets an explicit ``dewarper_config`` we use it verbatim.
        Otherwise we synthesise a single-surface *perspective* (projection-type=3)
        config from the same knobs the CPU Undistorter uses — focal length as a
        fraction of width, a single radial term ``k1``, and an image-plane roll to
        level the horizon. nvdewarper applies this on the GPU in NVMM before the
        mux, so inference and geometry run on the corrected frame.

        NOTE: the key names mirror NVIDIA's ``config_dewarper_perspective.txt``
        sample. The coefficients are the existing *eyeballed* values — verify and
        re-tune on the Jetson against a checkerboard; nvdewarper's distortion model
        is not guaranteed bit-identical to OpenCV's. Returns None when undistort is
        off so the caller leaves the camera branch uncorrected.
        """
        if not cam.undistort:
            return None
        if cam.dewarper_config:
            p = Path(cam.dewarper_config)
            if p.exists():
                return str(p)
            self._log.warning(
                "camera %s: dewarper_config %s not found; generating one",
                cam.name, cam.dewarper_config)

        if self._dewarp_tmp is None:
            self._dewarp_tmp = tempfile.TemporaryDirectory(prefix="vision-dewarp-")

        focal = cam.undistort_f_factor * w
        cfg = (
            "# Auto-generated nvdewarper perspective config — re-tune on hardware.\n"
            "# Keys follow NVIDIA's config_dewarper_perspective.txt; nvdewarper warns\n"
            "# (non-fatally) on unrecognised keys, so keep this to known-valid ones.\n"
            "[property]\n"
            f"output-width={w}\n"
            f"output-height={h}\n"
            "num-batch-buffers=1\n"
            "\n"
            "[surface0]\n"
            "projection-type=3\n"          # 3 = PerspectivePerspective
            "surface-index=0\n"
            f"width={w}\n"
            f"height={h}\n"
            # Optical center is assumed at the image centre by nvdewarper.
            f"focal-length={focal:.3f}\n"
            # Single radial term (k1); negative corrects barrel — matches Undistorter.
            f"distortion={cam.undistort_k1:.5f};0.0;0.0;0.0;0.0\n"
            # CCW image-plane rotation to level a tilted mount.
            f"roll={cam.undistort_rotation_deg:.3f}\n"
        )
        path = Path(self._dewarp_tmp.name) / f"dewarper_{cam.name}.txt"
        path.write_text(cfg)
        return str(path)

    # ── Optical flow (NVIDIA OFA) element construction ────────────────────────

    def _build_optical_flow(self, Gst, pipeline, make, cams) -> tuple:
        """Create the optional OFA branch and return its elements in link order.

        Returns an empty tuple when optical flow is off (nothing is created —
        the pipeline is exactly what it was before this feature existed) or
        when nvof is unavailable and we fall back to running without it.

        Placement: ONE nvof on the batched stream, after nvstreammux. That is
        forced by how DeepStream reports flow — ``NvDsOpticalFlowMeta`` is
        attached to ``NvDsFrameMeta.frame_user_meta_list``, and frame meta only
        exists inside the ``NvDsBatchMeta`` that nvstreammux creates, so an
        nvof placed per-camera BEFORE the muxer would have nowhere to attach
        its output. NVIDIA's own multi-source optical-flow sample and their
        Orin Nano reference pipeline both put nvof after the muxer, and the
        flow map is emitted per source (one NvDsOpticalFlowMeta per
        NvDsFrameMeta), so each camera still gets its own temporal flow stream
        — the temporal isolation lives inside the plugin's per-batch-slot state
        rather than in separate elements. See docs/jetson-deepstream.md.
        """
        d = self.settings.detector
        if not self._of_enabled or self._of_failed:
            return ()

        if Gst.ElementFactory.find("nvof") is None:
            return self._of_unavailable(
                "GStreamer element 'nvof' not found — the DeepStream optical-flow "
                "plugin is missing, or this GPU/SoC has no OFA block")

        created = []
        try:
            # nvof consumes NV12 only. This conversion stays in NVMM (GPU
            # colour conversion, no host copy) and is a near no-op when the
            # upstream branch is already NV12 (undistort/dewarp off).
            conv = make("nvvideoconvert", "ofconv")
            created.append(conv)
            caps = make("capsfilter", "ofcaps")
            created.append(caps)
            caps.set_property(
                "caps",
                Gst.Caps.from_string("video/x-raw(memory:NVMM),format=NV12"),
            )
            of = make("nvof", "of")
            created.append(of)
            try:
                of.set_property("preset-level", int(d.optical_flow_preset_level))
            except Exception as exc:  # pragma: no cover - hardware dependent
                self._log.warning(
                    "optical flow: nvof preset-level not settable (%s); using plugin default",
                    exc)
        except Exception as exc:  # pragma: no cover - hardware dependent
            # Leave no half-built branch behind: an element added to the
            # pipeline but never linked would sit unlinked and could hold the
            # whole pipeline out of PLAYING.
            for el in created:
                try:
                    pipeline.remove(el)
                except Exception:
                    pass
            return self._of_unavailable(f"nvof setup failed: {exc}")

        # Logged once per pipeline build — never per frame.
        self._log.info(
            "optical flow: NVIDIA OFA enabled via nvof (preset-level=%d) for camera(s): %s",
            d.optical_flow_preset_level, ", ".join(c.name for c in cams))
        return (conv, caps, of)

    def _of_unavailable(self, reason: str) -> tuple:
        """Handle an OFA that was requested but cannot be built.

        Fail-safe by default: record the reason, surface it in /health and keep
        the vision pipeline running without OFA — an optional diagnostic must
        never take detection down. With detector.optical_flow_required the
        operator has asked for the opposite, so startup fails loudly instead,
        with an error that names OFA.
        """
        if self.settings.detector.optical_flow_required:
            raise RuntimeError(
                "optical flow (OFA) is required by config "
                f"(detector.optical_flow_required) but unavailable: {reason}")
        self._of_failed = reason
        for flow in self._flow.values():
            flow.fail(reason)
        self._log.error(
            "optical flow: %s — continuing WITHOUT OFA; detection/tracking unaffected",
            reason)
        return ()

    # ── GStreamer pipeline construction ───────────────────────────────────────

    def _build_pipeline(self, Gst):
        """Create, configure, and link all GStreamer/DeepStream elements."""
        pipeline = Gst.Pipeline.new("vision-ai-ds")
        # Publish it immediately. Construction below can raise (a missing
        # plugin, a property a build lacks, NVMM pressure), and only a pipeline
        # reachable through self._gst can be driven to NULL by _tear_down —
        # GStreamer refuses to dispose elements left in READY/PAUSED, so an
        # unreachable half-built graph holds its RTSP sockets, decoder
        # instances and buffer pools for the life of the process.
        self._gst = pipeline
        cams = self.settings.cameras
        n = len(cams)
        # nvstreammux output = display + geometry resolution (native camera res).
        # nvinfer rescales this to imgsz internally on the GPU for inference, and
        # DeepStream maps detection coords back into this WxH space, so bboxes and
        # horizon_y stay in native pixels. (Inference still happens at imgsz.)
        W = self.settings.detector.mux_width
        H = self.settings.detector.mux_height

        # Exactly one detection model runs at a time, selected by detector.model.
        model = self.settings.detector.model
        cfg_name = MODEL_PGIE_CONFIG.get(model)
        if cfg_name is None:
            raise ValueError(
                f"detector.model={model!r} is not supported. "
                f"Choose one of: {sorted(MODEL_PGIE_CONFIG)}."
            )
        pgie_cfg = str(_DEEPSTREAM_DIR / cfg_name)
        if not Path(pgie_cfg).exists():
            raise FileNotFoundError(
                f"nvinfer config for model {model!r} not found at {pgie_cfg}."
            )
        stale = stale_engine_error(
            Path(pgie_cfg), os.environ.get("VISION_DS_STALE_ENGINES", "")
        )
        if stale:
            raise RuntimeError(f"detector.model={model!r} not started: {stale}")
        tracker_cfg = _tracker_cfg_path()

        def make(factory: str, name: str, **props):
            el = Gst.ElementFactory.make(factory, name)
            if el is None:
                raise RuntimeError(
                    f"Cannot create GStreamer element '{factory}' (name={name!r}). "
                    "Verify DeepStream is installed (7.x on JetPack 6, 6.3 on "
                    "JetPack 5) and GST_PLUGIN_PATH is set."
                )
            for k, v in props.items():
                el.set_property(k.replace("_", "-"), v)
            pipeline.add(el)
            return el

        def try_set(el, prop: str, value) -> bool:
            """Set a tuning property that not every plugin build exposes.
            PyGObject raises on an unknown property; a missing knob must
            degrade to the plugin default, never fail the build."""
            try:
                el.set_property(prop, value)
                return True
            except Exception as exc:
                self._log.debug("%s: property %s not settable (%s); using default",
                                el.get_name(), prop, exc)
                return False

        # nvstreammux: batches all camera feeds into a single NVMM buffer.
        # batched-push-timeout (µs): how long to wait for a full batch before
        # pushing a partial one. Kept LONGER than the camera frame interval so the
        # muxer waits for real frames rather than timing out early and repeating
        # the last frame to fill the batch (which would push output above the input
        # rate). The probe also drops any residual PTS repeat as a hard guard.
        push_timeout_us = max(self.settings.detector.mux_batch_timeout_ms, 1) * 1000
        mux = make("nvstreammux", "mux",
                   batch_size=n, width=W, height=H,
                   batched_push_timeout=push_timeout_us,
                   live_source=1,
                   enable_padding=1)  # letterbox: preserve aspect ratio with black bars

        for i, cam in enumerate(cams):
            if not cam.url:
                raise ValueError(
                    f"camera {cam.name!r}: RTSP URL is required for DeepStream mode. "
                    f"Set via VISION_CAMERA_{cam.name.upper()}_URL or url: in deepstream.yaml."
                )

            # All Hikvision domes use H.264; add H.265 support by extending
            # CameraConfig with a `codec` field if needed.
            depay = make("rtph264depay", f"depay{i}")
            parser = make("h264parse", f"parse{i}")
            decoder = make("nvv4l2decoder", f"dec{i}")
            # Run NVDEC at its max clock instead of letting it DVFS down between
            # frames: lower and steadier decode latency per frame for a small,
            # bounded power cost (NVIDIA's own low-latency pipelines set this).
            # Best-effort — the L4T plugin has carried it since r32, but a
            # build without it must still come up.
            try_set(decoder, "enable-max-performance", True)

            # GPU lens correction (optional, in NVMM): nvdewarper straightens the
            # frame before the mux, so inference + geometry see the corrected image
            # (same as undistort_before_detect). It needs RGBA in/out; without it we
            # stay on the cheaper NV12 path. If the element can't be created we fall
            # back to no-dewarp here; note a *bad config* instead surfaces later as a
            # bus error at PLAYING (nvdewarper validates the config at state change).
            dewarp = None
            dewarp_cfg = self._dewarper_config_for(cam, W, H)
            if dewarp_cfg:
                try:
                    dewarp = make("nvdewarper", f"dewarp{i}",
                                  config_file=dewarp_cfg,
                                  source_id=i,
                                  num_batch_buffers=1)
                    self._log.info("camera %s: GPU dewarp via nvdewarper (%s)",
                                   cam.name, dewarp_cfg)
                except Exception as exc:
                    dewarp = None
                    self._log.warning(
                        "camera %s: nvdewarper unavailable (%s); running uncorrected",
                        cam.name, exc)

            fmt = "RGBA" if dewarp is not None else "NV12"
            conv = make("nvvideoconvert", f"conv{i}")
            caps = make("capsfilter", f"caps{i}")
            caps.set_property(
                "caps",
                Gst.Caps.from_string(f"video/x-raw(memory:NVMM),format={fmt}"),
            )
            # Queue between converter and mux: decouples camera timing so one
            # slow camera does not stall the other.
            que = make("queue", f"q{i}")
            que.set_property("max-size-buffers", 4)
            que.set_property("leaky", 2)  # GST_QUEUE_LEAK_DOWNSTREAM — drop oldest

            # Static links: depay → parse → decode → conv → caps [→ dewarp] → queue
            chain = [(depay, parser), (parser, decoder), (decoder, conv), (conv, caps)]
            chain += [(caps, dewarp), (dewarp, que)] if dewarp is not None else [(caps, que)]
            for src_el, dst_el in chain:
                if not src_el.link(dst_el):
                    raise RuntimeError(
                        f"Failed to link {src_el.get_name()} → {dst_el.get_name()}"
                    )

            # queue → mux.sink_N (request pad)
            mux_sink = mux.get_request_pad(f"sink_{i}")
            q_src = que.get_static_pad("src")
            if q_src.link(mux_sink) != Gst.PadLinkReturn.OK:
                raise RuntimeError(f"Failed to link q{i}.src → mux.sink_{i}")

            # rtspsrc produces dynamic pads; connect via signal once the stream
            # prerolls (usually within 1–2 seconds of PLAYING).
            src = make("rtspsrc", f"src{i}",
                       location=cam.url,
                       latency=50)
            src.set_property("protocols", 4)          # GST_RTSP_LOWER_TRANS_TCP
            src.set_property("drop-on-latency", True)
            src.connect("pad-added", self._on_src_pad_added, depay)

        # nvinfer: TensorRT inference. Reads the batched NVMM buffer directly —
        # no host-side copy. Uses custom deepstream-yolo parser for YOLOv8-format
        # output (YOLO11 shares the same layout, so the SAME .so parses both —
        # see config/deepstream.yaml). The default `archipelago` model is a
        # YOLO11s, `coco` a YOLO11n; the config (and thus the model) is
        # selected by detector.model above.
        pgie = make("nvinfer", "pgie",
                    config_file_path=pgie_cfg,
                    batch_size=n)
        self._log.info("nvinfer model=%s config=%s", model, cfg_name)

        # nvtracker: NvDCF GPU tracker. Assigns stable object_id (track ID) to
        # each detection across frames. Runs entirely on the GPU.
        # Tracker works at its own internal resolution (GPU cost scales with it);
        # keep it decoupled from the larger native display res: width follows
        # the inference size, height keeps the mux aspect ratio so the tracker
        # sees a uniform downscale rather than a squashed frame (_tracker_dims).
        # Coords are still reported in the streammux WxH space, so this does not
        # affect bbox geometry.
        trk_w, trk_h = _tracker_dims(self.settings.detector.imgsz, W, H)
        tracker = make("nvtracker", "tracker",
                       ll_lib_file=_TRACKER_LIB,
                       ll_config_file=tracker_cfg,
                       tracker_width=trk_w,
                       tracker_height=trk_h,
                       # 0 = don't let the tracker stamp "<label> <id>" object text
                       # onto the OSD: we draw every label ourselves from the
                       # stabilized event (draw_event), so this would double up.
                       display_tracking_id=0)
        self._log.info("nvtracker NvDCF working resolution %dx%d (mux %dx%d, imgsz %d)",
                       trk_w, trk_h, W, H, self.settings.detector.imgsz)

        # ── Zero-copy NVMM display + HW JPEG path ─────────────────────────────
        # Everything from here stays in NVMM until nvjpegenc emits compressed
        # bytes: the frame pixels never round-trip to host. nvvideoconvert lifts
        # the tracker's NV12 to RGBA (needed by the per-camera nvdsosd, and what
        # the probe maps for the throttled auto-horizon read); the probe attaches
        # display meta per frame; nvstreamdemux splits the batch into per-camera
        # buffers; each branch has its OWN nvdsosd (a single OSD before the demux
        # renders every source's meta onto one surface — boxes/HUD leak between
        # cameras), then converts to NVMM I420 and HW-encodes to JPEG.
        dispconv = make("nvvideoconvert", "dispconv")
        dispcaps = make("capsfilter", "dispcaps")
        dispcaps.set_property(
            "caps",
            Gst.Caps.from_string("video/x-raw(memory:NVMM),format=RGBA"),
        )
        # Probe queue: a pad probe runs synchronously on whichever thread pushes
        # the buffer, and everything upstream of it (mux → nvinfer → nvtracker →
        # dispconv) is one GPU chain. Without this queue the Python probe
        # (stabilizer, geometry, Pydantic dump, display meta — milliseconds per
        # batch) executes on the tracker's output thread and holds the whole
        # chain until it returns, so GPU inference of batch N+1 cannot overlap
        # the host-side processing of batch N. The queue gives the probe its own
        # streaming thread; the metadata travels with the buffer, so nothing
        # else changes. NOT leaky: a momentarily slow probe applies back-pressure
        # and the per-camera source queues (leaky, drop-oldest) shed the load at
        # the decoder, where dropping means "skip a stale frame" rather than
        # "lose a batch that was already inferred and tracked". Two buffers is
        # enough to keep the GPU busy; a deeper queue only adds latency.
        probeq = make("queue", "probeq")
        probeq.set_property("max-size-buffers", 2)
        probeq.set_property("max-size-bytes", 0)
        probeq.set_property("max-size-time", 0)
        demux = make("nvstreamdemux", "demux")

        of_chain = self._build_optical_flow(Gst, pipeline, make, cams)

        # Main batched chain: mux → pgie → tracker [→ nvvideoconvert(NV12) → nvof]
        #                     → dispconv → dispcaps(RGBA) → probeq → nvstreamdemux.
        # The OFA branch is spliced in AFTER the tracker: nvinfer keeps seeing
        # exactly the buffer format it sees today (detection is untouched), and
        # the flow is measured on the same corrected, mux-resolution image that
        # detection and tracking used.
        for src_el, dst_el in _main_chain_links(
                mux, pgie, tracker, of_chain, dispconv, dispcaps, probeq, demux):
            if not src_el.link(dst_el):
                raise RuntimeError(
                    f"Failed to link {src_el.get_name()} → {dst_el.get_name()}"
                )

        # Probe on the probe queue's src pad: fires after tracking + RGBA
        # conversion, on the queue's own thread, and BEFORE the demux, so the
        # display meta it attaches to each frame_meta travels with that frame to
        # its per-camera nvdsosd. It reads NvDsObjectMeta (small) to build events
        # and, at most once per _HORIZON_REFRESH_S, maps the RGBA surface to
        # re-detect the horizon.
        probe_pad = probeq.get_static_pad("src")
        probe_pad.add_probe(Gst.PadProbeType.BUFFER, self._probe_callback, None)

        # Per-camera tail: demux.src_N → queue → nvdsosd → nvvideoconvert → NVMM
        # I420 → nvjpegenc → appsink. The per-camera nvdsosd renders only that
        # source's display meta; appsink hands finished JPEG bytes to the camera's
        # LatestFrame via _on_jpeg_sample (generic GObject signals, so the GstApp
        # typelib is not required).
        for i, cam in enumerate(cams):
            que = make("queue", f"encq{i}")
            que.set_property("max-size-buffers", 2)
            que.set_property("leaky", 2)  # drop oldest: MJPEG is latest-frame-wins
            osd = make("nvdsosd", f"osd{i}")
            osd.set_property("process-mode", 1)  # 1 = GPU (cairo) — supports text
            jconv = make("nvvideoconvert", f"jconv{i}")
            jcaps = make("capsfilter", f"jcaps{i}")
            jcaps.set_property(
                "caps",
                Gst.Caps.from_string("video/x-raw(memory:NVMM),format=I420"),
            )
            enc = make("nvjpegenc", f"nvjpegenc{i}",
                       quality=self.settings.server.jpeg_quality)
            appsink = make("appsink", f"appsink{i}",
                           emit_signals=True, sync=False,
                           max_buffers=1, drop=True)
            appsink.connect("new-sample", self._on_jpeg_sample, cam.name)

            demux_src = demux.get_request_pad(f"src_{i}")
            q_sink = que.get_static_pad("sink")
            if demux_src.link(q_sink) != Gst.PadLinkReturn.OK:
                raise RuntimeError(f"Failed to link demux.src_{i} → encq{i}")
            for src_el, dst_el in [(que, osd), (osd, jconv), (jconv, jcaps),
                                   (jcaps, enc), (enc, appsink)]:
                if not src_el.link(dst_el):
                    raise RuntimeError(
                        f"Failed to link {src_el.get_name()} → {dst_el.get_name()}"
                    )

        return pipeline

    def _on_src_pad_added(self, src_elem, new_pad, depay) -> None:
        """Link the rtspsrc dynamic pad to the depayloader sink.

        rtspsrc may emit multiple pads (audio + video). We only link the one
        that carries RTP video.
        """
        sink = depay.get_static_pad("sink")
        if sink.is_linked():
            return
        caps = new_pad.get_current_caps() or new_pad.query_caps(None)
        if not caps:
            return
        struct_name = caps.get_structure(0).get_name()
        if not struct_name.startswith("application/x-rtp"):
            return
        media = caps.get_structure(0).get_string("media") or ""
        if media and media != "video":
            return
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        ret = new_pad.link(sink)
        if ret != Gst.PadLinkReturn.OK:
            self._log.warning(
                "rtspsrc pad link returned %s for %s", ret, src_elem.get_name()
            )

    # ── appsink callback: finished HW-JPEG bytes per camera ──────────────────

    def _on_jpeg_sample(self, appsink, cam_name):
        """Pull a HW-encoded JPEG from a per-camera appsink and store it.

        Runs in the appsink's streaming thread. The bytes are the only thing that
        ever leaves NVMM on the display path; LatestFrame.set() is a no-op while
        paused (detection disabled), so a frame can't resurface after a disable.
        """
        Gst = self._Gst
        sample = appsink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        gbuf = sample.get_buffer()
        ok, info = gbuf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            jpeg = bytes(info.data)
        finally:
            gbuf.unmap(info)
        if jpeg:
            self.frames.set(cam_name, jpeg)
            proxy = self.workers.get(cam_name)
            if proxy is not None:
                proxy.last_frame_at = time.monotonic()
                proxy.delivered = True
                if proxy.error and proxy.error.startswith("no frames"):
                    proxy.error = None  # recovered from a stall
        return Gst.FlowReturn.OK

    # ── Probe callback (GLib thread, every batch buffer) ─────────────────────

    def _probe_callback(self, pad, info, user_data):
        """Guard the per-batch work so a metadata surprise can't stall the graph.

        A GI callback that raises returns a zero-initialised value, and
        ``0 == Gst.PadProbeReturn.DROP`` — so a single unexpected exception
        (an out-of-range value a Pydantic validator rejects, an unusual box)
        would silently drop the whole BATCH: both cameras lose that frame, and
        nothing reaches the OSD, the encoder or the appsinks. If the trigger
        repeats, no frames arrive at all, the watchdog declares every camera
        stalled and rebuilds — into the same exception, forever, while
        inference itself is perfectly healthy. Losing one frame's detections is
        bad; losing the video and the pipeline with it is worse.
        """
        try:
            return self._probe_frames(pad, info, user_data)
        except Exception:
            self._probe_errors += 1
            if self._probe_errors % 100 == 1:
                self._log.exception(
                    "DeepStream probe error #%d (frame skipped)", self._probe_errors)
            return 1  # Gst.PadProbeReturn.OK — let the buffer through regardless

    def _probe_frames(self, pad, info, user_data):
        """Extract detections from NvDsObjectMeta and emit DetectionEvents.

        Runs on the probe queue's streaming thread (see _build_pipeline) for
        every batch that leaves nvtracker — not on the GLib main loop and not
        on the GPU chain's thread, so the Python work here overlaps the next
        batch's inference. Only NvDsObjectMeta structs (small) are read — no
        pixel data is copied to host (the throttled auto-horizon map aside).

        Returns Gst.PadProbeReturn.OK (= 1) to let the buffer continue.
        """
        pyds = self._pyds
        if pyds is None:
            try:
                import pyds  # type: ignore[import]
            except ImportError:
                return 1  # Gst.PadProbeReturn.OK

        if not self.enabled:
            return 1

        gst_buf = info.get_buffer()
        if gst_buf is None:
            return 1

        try:
            batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buf))
        except Exception:
            return 1
        if batch_meta is None:
            return 1

        t0 = time.perf_counter()

        # Sentinel for untracked objects (pyds.UNTRACKED_OBJECT_ID on DS 7.x)
        untracked = getattr(pyds, "UNTRACKED_OBJECT_ID", 0xFFFF_FFFF_FFFF_FFFF)

        # Active model selects the class map (only one model runs at a time).
        model = self.settings.detector.model

        with self._lock:
            conf_thresh = self._confidence
            allowed = self._allowed_labels
            max_det = self._max_det

        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            except StopIteration:
                break

            src_idx = frame_meta.source_id
            cam_name = self._src_idx_to_name.get(src_idx)
            if cam_name is None:
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
                continue

            state = self._states.get(cam_name)
            if state is None:
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
                continue

            # Respect the input frame rate as the ceiling: if the muxer handed us a
            # frame whose PTS is not newer than the last one we processed for this
            # camera, it is a repeat (the camera produced nothing new) — skip it so
            # we never emit more events/MJPEG frames than the camera actually sent.
            pts = frame_meta.buf_pts
            if pts != _GST_CLOCK_TIME_NONE and pts <= state.last_pts:
                state.dup_skipped += 1
                if state.dup_skipped % 200 == 1:
                    self._log.debug("camera %s: dropped %d muxer frame repeat(s)",
                                    cam_name, state.dup_skipped)
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
                continue
            if pts != _GST_CLOCK_TIME_NONE:
                state.last_pts = pts

            state.seq += 1

            # ── Optical flow (optional, measurement-only) ───────────────────
            # Read before the detection work so a flow estimate is recorded for
            # every real (non-repeat) frame, independently of what detection
            # does with it — which is nothing: OFA feeds diagnostics only.
            self._read_optical_flow(pyds, frame_meta, cam_name)

            # Detection coords + display surface are in the streammux (native)
            # resolution, NOT imgsz — see _build_pipeline. Geometry (bearing,
            # range, horizon_y) and the bbox overlay all key off this WxH.
            W = self.settings.detector.mux_width
            H = self.settings.detector.mux_height

            # ── Extract raw detections from NvDsObjectMeta ─────────────────
            # NvDsObjectMeta contains the bbox, class_id, confidence, and
            # tracker object_id populated by nvinfer + nvtracker. Reading this
            # struct does NOT touch frame pixel data — it is metadata-only.
            raw_tracks: List[RawTrack] = []
            active_ids: set = set()

            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                try:
                    obj = pyds.NvDsObjectMeta.cast(l_obj.data)
                except StopIteration:
                    break

                r = obj.rect_params
                # Suppress nvdsosd's default per-object box AND text: we draw every
                # box/label ourselves from the stabilized event (which also includes
                # coasted tracks that have no obj meta), so the raw nvinfer/tracker
                # rect+label must not be rendered too. border_width=0 drops the box;
                # blanking display_text + bg drops the "<label> <id>" stamp.
                r.border_width = 0
                obj.text_params.display_text = ""
                obj.text_params.set_bg_clr = 0
                cls_id = int(obj.class_id)
                conf = float(obj.confidence)
                tid_raw = int(obj.object_id)
                tid = None if tid_raw == untracked else tid_raw
                lbl, cls_id = label_for_model(model, cls_id)
                vx = vy = 0.0
                age = 0
                disp = tid
                stable = None

                if tid is not None:
                    # Waterline re-id first: a partial re-detection (hull only)
                    # of a known target continues that track instead of minting
                    # a new id. Velocity is anchored at the bbox bottom-center
                    # (the waterline), which stays put when the detected extent
                    # flips partial <-> full (see VelocityTracker.update).
                    tid = state.vel.resolve(
                        tid, state.seq, r.left, r.top, r.width, r.height, lbl)
                    cx = r.left + r.width / 2.0
                    vx, vy, age = state.vel.update(
                        tid, state.seq, cx, r.top + r.height)
                    disp = state.vel.display_id(tid)
                    stable = state.vel.stable_id(tid)
                    active_ids.add(tid)

                raw_tracks.append(RawTrack(
                    track_id=disp,
                    stable_id=stable,
                    cls=cls_id,
                    label=lbl,
                    confidence=conf,
                    x=r.left, y=r.top, w=r.width, h=r.height,
                    vx=vx, vy=vy,
                    age_frames=age,
                ))

                try:
                    l_obj = l_obj.next
                except StopIteration:
                    break

            state.vel.prune(active_ids, state.seq)

            # ── Horizon (throttled, zero-copy friendly) ─────────────────────
            # Explicit calibration wins. Otherwise auto-horizon needs host pixels,
            # so we map the RGBA surface at most once per _HORIZON_REFRESH_S and
            # cache the result; every other frame reuses the cached value and the
            # pipeline stays copy-free.
            horizon_y = self._horizon_for(state, pyds, gst_buf, frame_meta)

            # ── Stabilizer (Python, per-camera) ────────────────────────────
            # NvDCF already provides track IDs; the Python stabilizer adds
            # confidence hysteresis and coasting on top.
            if state.stabilizer is not None:
                raw_tracks = state.stabilizer.update(raw_tracks, state.seq, conf_thresh)

            # ── Build DetectionEvent ────────────────────────────────────────
            latency_ms = (time.perf_counter() - t0) * 1000.0
            event = self._build_event(
                state, raw_tracks, W, H,
                conf_thresh, allowed, max_det,
                latency_ms, frame_meta.frame_num,
                horizon_y=horizon_y,
            )

            self.events.publish(event.model_dump(mode="json"))

            # ── Overlay on the GPU ───────────────────────────────────────────
            # Attach display meta for nvdsosd (downstream) to burn onto the NVMM
            # surface. No pixels touched here; the encoded JPEG arrives later on
            # the per-camera appsink (_on_jpeg_sample), which updates last_frame_at.
            draw_event(pyds, batch_meta, frame_meta, event)

            try:
                l_frame = l_frame.next
            except StopIteration:
                break

        return 1  # Gst.PadProbeReturn.OK

    # ── Optical flow (NVIDIA OFA) metadata ────────────────────────────────────

    def _read_optical_flow(self, pyds, frame_meta, cam_name: str) -> None:
        """Update this camera's global image motion from NvDsOpticalFlowMeta.

        nvof attaches one NvDsOpticalFlowMeta per frame to
        ``frame_meta.frame_user_meta_list``. Only that compact block-vector map
        is read (a few tens of thousands of int16 pairs, not pixels) — the frame
        surface is never touched, so the NVMM zero-copy property holds.

        Missing metadata is normal, not an error: optical flow needs a previous
        frame, so the first frame after pipeline start, an RTSP reconnect or a
        detection off/on toggle carries none. We simply leave the last estimate
        (or "no data") in place.
        """
        flow = self._flow.get(cam_name)
        if flow is None or not flow.enabled or self._of_failed:
            return  # off, unknown camera, or already fallen back to no-OFA
        meta_type = getattr(getattr(pyds, "NvDsMetaType", None),
                            "NVDS_OPTICAL_FLOW_META", None)
        if meta_type is None:
            if flow.fail("pyds has no NVDS_OPTICAL_FLOW_META (DeepStream bindings too old)"):
                self._log.error("optical flow: %s", flow.error)
            return

        try:
            l_user = frame_meta.frame_user_meta_list
            while l_user is not None:
                try:
                    user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                except StopIteration:
                    break
                if user_meta.base_meta.meta_type == meta_type:
                    of_meta = pyds.NvDsOpticalFlowMeta.cast(user_meta.user_meta_data)
                    # Flat float32 array of RAW S10.5 components (x, y, x, y …);
                    # estimate_global_motion applies the /32 scaling.
                    stats = estimate_global_motion(
                        pyds.get_optical_flow_vectors(of_meta),
                        frame_num=int(of_meta.frame_num),
                    )
                    if stats.valid:
                        flow.update(stats)
                    return
                try:
                    l_user = l_user.next
                except StopIteration:
                    break
        except Exception as exc:
            # Never let a metadata surprise kill the probe (and with it the
            # pipeline): record it once and carry on with detection.
            if flow.fail(f"optical flow metadata parse failed: {exc}"):
                self._log.warning("optical flow (%s): %s", cam_name, flow.error)

    def optical_flow_status(self) -> Dict[str, dict]:
        """Per-camera OFA diagnostics for /health.

        Always one entry per configured camera — when the feature is off the
        entry reports state "disabled" rather than vanishing, so a consumer can
        tell "OFA is switched off" apart from "this backend has no OFA at all"
        (the other backends expose no such method and report nothing).
        """
        now = time.monotonic()
        return {name: flow.snapshot(now, self._of_stale_s)
                for name, flow in self._flow.items()}

    # ── Horizon (throttled host-pixel access) ──────────────────────────────────

    def _horizon_for(self, state, pyds, gst_buf, frame_meta) -> Optional[float]:
        """Horizon line for this frame. Explicit calibration wins; otherwise
        auto-detect from the RGBA surface, but only once per _HORIZON_REFRESH_S
        (the cached value is reused in between so the per-frame path is copy-free).

        This is the ONLY host pixel access left on the display path; it runs about
        once a second per camera, not per frame, so the zero-copy property holds.
        """
        cam = state.cam
        if cam.horizon_y is not None:
            return cam.horizon_y
        if not self.settings.geometry.auto_horizon:
            return None
        # Monotonic: a clock step must not freeze the refresh for hours (forward)
        # or make it run every frame (backward).
        now = time.monotonic()
        if (state.horizon_y_cached is not None
                and now - state.last_horizon_t < _HORIZON_REFRESH_S):
            return state.horizon_y_cached

        # Stamp the throttle now, before attempting the map, so a persistent
        # failure backs off to ~1/s too instead of retrying (and logging) every
        # frame; the cached value (if any) is preserved on error.
        state.last_horizon_t = now
        try:
            import numpy as np
            n_frame = pyds.get_nvds_buf_surface(hash(gst_buf), frame_meta.batch_id)
            rgba = np.array(n_frame, copy=True)            # cache-coherent on Jetson
            bgr = rgba[:, :, :3][:, :, ::-1].copy()        # RGBA → BGR, drop alpha
            state.horizon_y_cached = detect_horizon_y(bgr)
        except Exception as exc:
            self._log.debug("horizon refresh failed (%s): %s", cam.name, exc)
        finally:
            # Release the mapping (Jetson leaks NvBufSurface maps otherwise).
            _unmap = getattr(pyds, "unmap_nvds_buf_surface", None)
            if _unmap is not None:
                try:
                    _unmap(hash(gst_buf), frame_meta.batch_id)
                except Exception:
                    pass
        return state.horizon_y_cached

    # ── Event construction ────────────────────────────────────────────────────

    def _build_event(
        self,
        state: _StreamState,
        tracks: List[RawTrack],
        W: int, H: int,
        conf_thresh: float,
        allowed: Optional[frozenset],
        max_det: int,
        latency_ms: float,
        frame_num: int,
        horizon_y: Optional[float] = None,
    ) -> DetectionEvent:
        cam = state.cam

        # Horizon is resolved by the caller (_horizon_for): explicit calibration,
        # else a throttled auto-detect, else None.
        calib = (
            CalibrationStatus.ok if cam.horizon_y is not None
            else CalibrationStatus.auto if horizon_y is not None
            else CalibrationStatus.uncalibrated
        )
        # IMU horizon compensation (pure arithmetic, no pixels touched).
        base_horizon_y = horizon_y
        attitude = self.attitude.get(self.settings.geometry.attitude_max_age_s)
        horizon, compensated = resolve_horizon(cam, base_horizon_y, W, H, attitude)
        horizon_y = horizon.y_center if horizon is not None else None
        horizon_slope = horizon.slope if horizon is not None else 0.0

        frame_area = float(W * H) or 1.0
        max_area = self.settings.detector.max_area_frac

        targets: List[Target] = []
        for tr in tracks:
            # When stabilizer is off, apply the plain threshold gate here.
            if state.stabilizer is None and tr.confidence < conf_thresh:
                continue
            if allowed is not None and tr.label not in allowed:
                continue
            # person is EXEMPT from the oversized-box drop: a man-overboard close
            # to the hull legitimately fills much of the frame, and dropping it
            # before the is_person_in_water classification below would lose the
            # most safety-critical detection (mirrors pipeline.py and the
            # person-exempt min-range filter).
            if tr.label != "person" and (tr.w * tr.h) / frame_area > max_area:
                continue

            brg = estimate_bearing(tr, cam, W)
            rng, method, rconf = estimate_range(
                tr, cam, self.settings.geometry, W, H, horizon_y, horizon_slope,
                compensated)

            # Minimum-range gate (own-hull / very-near clutter), applied EARLY so
            # neither the event nor the overlay shows a too-close object. person is
            # exempt (MOB must be seen up close); unknown range is kept. The value
            # is owned by the SignalK plugin (detector.minTargetRangeM via /control).
            if (state.min_target_range_m > 0 and tr.label != "person"
                    and rng is not None and 0 < rng < state.min_target_range_m):
                continue

            piw = person_in_water(tr, horizon, base_horizon_y)
            targets.append(Target(
                track_id=tr.track_id,
                stable_id=tr.stable_id,
                label=tr.label,
                coco_class=tr.cls,
                confidence=tr.confidence,
                bbox=BBox(x=tr.x, y=tr.y, w=tr.w, h=tr.h),
                is_person_in_water=piw,
                geometry=Geometry(
                    relative_bearing_deg=brg,
                    range_m=rng,
                    range_method=RangeMethod(method) if method else None,
                    range_confidence=rconf,
                ),
                pixel_velocity=PixelVelocity(vx=tr.vx, vy=tr.vy),
                age_frames=tr.age_frames,
                coasting=tr.coasting,
            ))

        targets = _drop_contained_targets(targets, self.settings.detector.contained_frac)
        targets = cap_targets_sticky(
            targets, max_det, state.emitted_ids,
            self.settings.detector.max_det_sticky_margin)
        state.emitted_ids = {t.track_id for t in targets if t.track_id is not None}

        return DetectionEvent(
            camera=cam.name,
            timestamp=_now_iso(),
            frame_seq=frame_num,
            frame_size=FrameSize(w=W, h=H),
            horizon_y=horizon_y,
            horizon_slope=horizon_slope,
            attitude_compensated=compensated,
            inference=Inference(backend=Backend.deepstream, latency_ms=latency_ms),
            calibration_status=calib,
            targets=targets,
        )

    # ── GLib bus message handler ──────────────────────────────────────────────

    def _note_optical_flow_error(self, err, debug, src) -> None:
        """If a fatal bus error came from the OFA branch (element creation
        succeeded but e.g. caps negotiation or the OFA block itself failed),
        drop OFA so the supervisor's next rebuild brings the vision pipeline
        back WITHOUT it instead of failing forever on an optional diagnostic.

        With detector.optical_flow_required the fault is left in place: the
        operator asked for OFA, so the pipeline keeps retrying and /health stays
        degraded rather than quietly running blind.
        """
        if not self._of_enabled or self._of_failed:
            return
        try:
            src_name = src.get_name() if src is not None else ""
        except Exception:
            src_name = ""
        if src_name not in _OF_ELEMENTS and "nvof" not in (debug or ""):
            return
        reason = f"nvof failed: {err.message}"
        for flow in self._flow.values():
            flow.fail(reason)
        if self.settings.detector.optical_flow_required:
            self._log.error(
                "optical flow: %s — OFA is configured as required, so the pipeline "
                "will keep retrying with it", reason)
            return
        self._of_failed = reason
        self._log.error(
            "optical flow: %s — rebuilding WITHOUT OFA; detection/tracking unaffected",
            reason)

    def _on_bus_message(self, bus, message) -> None:
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except ImportError:
            return

        t = message.type
        if t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            self._log.error(
                "DeepStream GStreamer error: %s\n  debug: %s", err.message, debug)
            self._last_error = err.message
            for proxy in self.workers.values():
                proxy.error = f"GStreamer error: {err.message}"
            self._note_optical_flow_error(err, debug, message.src)
            # Quitting the loop hands control to the supervisor, which rebuilds the
            # pipeline with backoff instead of leaving detection down (see _supervise).
            if self._loop:
                self._loop.quit()
        elif t == Gst.MessageType.WARNING:
            warn, _ = message.parse_warning()
            self._log.warning("DeepStream GStreamer warning: %s", warn.message)
        elif t == Gst.MessageType.EOS:
            self._log.info("DeepStream pipeline EOS")
            if self._loop:
                self._loop.quit()
        elif t == Gst.MessageType.STATE_CHANGED:
            if message.src == self._gst:
                _old, new, _pending = message.parse_state_changed()
                self._log.debug(
                    "Pipeline state → %s",
                    Gst.Element.state_get_name(new),
                )
