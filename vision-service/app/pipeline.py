"""Per-camera processing pipeline: read -> detect+track -> geometry -> emit.

Each camera runs in its own daemon thread at a capped cadence. Output goes to
two decoupled buffers: the detection :class:`EventBuffer` (WebSocket) and the
:class:`LatestFrame` annotated-JPEG store (MJPEG). The API layer reads from the
buffers and never blocks the inference loop.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone

from .api.jpeg import make_jpeg_encoder
from .api.overlay import annotate
from .api.undistort import Undistorter
from .attitude import AttitudeStore
from .camera import create_source
from .config import CameraConfig, Settings
from .detector import create_detector
from .detector.classmap import expand_labels
from .detector.stabilizer import cap_targets_sticky, make_stabilizer
from .geometry import (
    detect_horizon_y,
    estimate_bearing,
    estimate_range,
    person_in_water,
    resolve_horizon,
)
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _contained_fraction(inner: BBox, outer: BBox) -> float:
    """Fraction of *inner*'s area that overlaps *outer* (0..1)."""
    ix = max(inner.x, outer.x)
    iy = max(inner.y, outer.y)
    ax = min(inner.x + inner.w, outer.x + outer.w)
    ay = min(inner.y + inner.h, outer.y + outer.h)
    overlap = max(0.0, ax - ix) * max(0.0, ay - iy)
    inner_area = inner.w * inner.h
    return overlap / inner_area if inner_area > 0 else 0.0


def _drop_contained_targets(targets: list, frac: float) -> list:
    """Drop detections whose bbox lies largely inside a larger detection's bbox
    (a buoy/person on a vessel's deck, a duplicate nested box). The larger
    containing object is kept; a person-in-water is never dropped (MOB safety)."""
    if frac >= 1.0 or len(targets) < 2:
        return targets
    keep = [True] * len(targets)
    for i, outer in enumerate(targets):
        for j, inner in enumerate(targets):
            if i == j or not keep[i] or not keep[j] or inner.is_person_in_water:
                continue
            # `inner` must be the strictly smaller box of the pair.
            if outer.bbox.w * outer.bbox.h <= inner.bbox.w * inner.bbox.h:
                continue
            if _contained_fraction(inner.bbox, outer.bbox) > frac:
                keep[j] = False
    return [t for k, t in enumerate(targets) if keep[k]]


# A camera whose source returns no frames for this long is reported as an error
# in /health, instead of silently disappearing (read()==None sets no error).
STALL_TIMEOUT_S = 5.0
# ...and after this long it is torn down and re-created. A GStreamer capture
# does not recover on its own: once rtspsrc has errored or hit EOS (camera
# reboot, TCP reset, a cable pulled and replaced) every later read() returns
# None forever, so the camera stays dead until someone restarts the container.
# Re-creating the source is what the DeepStream backend's watchdog already does
# for its graph, and what docs/onboard-verification.md promises should happen.
STALL_REOPEN_S = 15.0


class CameraWorker(threading.Thread):
    def __init__(self, cam: CameraConfig, settings: Settings,
                 events: EventBuffer, frames: LatestFrame, logger, detector,
                 attitude: AttitudeStore | None = None):
        super().__init__(daemon=True, name=f"cam-{cam.name}")
        self._cam = cam
        # Shared boat attitude for IMU horizon compensation (None => never).
        self._attitude = attitude
        self._settings = settings
        self._events = events
        self._frames = frames
        self._log = logger
        # One detector instance is shared across all camera workers (single
        # model / CUDA context); it isolates tracker state per camera name.
        self._detector = detector
        # NB: not `_stop` — threading.Thread has its own private _stop() that
        # join()/is_alive() call once the thread has finished; shadowing it with
        # an Event made both raise TypeError, so Pipeline.stop() never joined a
        # worker or released its capture.
        self._stopping = threading.Event()
        # Master on/off (set => running). When cleared the worker releases its
        # capture device and idles; toggled from SignalK via /control `enabled`.
        self._enabled = threading.Event()
        self._enabled.set()
        self._source = None
        # Lazily built once the frame size is known; only when undistort is on.
        self._undistorter: Undistorter | None = None
        # Per-worker JPEG encoder (the HW GStreamer pipeline isn't thread-safe, so
        # each camera owns its own). Falls back to CPU cv2.imencode when nvjpegenc
        # is unavailable, so a stale hw_jpeg flag can't take the stream down.
        self._encoder = make_jpeg_encoder(
            quality=settings.server.jpeg_quality,
            hw=settings.server.hw_jpeg,
            logger=logger,
        )
        # Per-camera flicker damping: keeps a detected track alive (coasted)
        # across short dropouts instead of blinking it off. State is per camera.
        self._stabilizer = make_stabilizer(settings.detector)
        # Runtime-adjustable via /control.
        self.confidence = settings.detector.confidence
        # Drop detections closer than this (m); seeded from config, owned by the
        # SignalK plugin (minTargetRangeM) which pushes it via /control. 0 => off.
        self.min_target_range_m = settings.detector.min_target_range_m
        # Canonical labels to surface; None => all. Seeded from config, then
        # driven by the SignalK plugin's object-type selection via /control.
        # Expanded so "vessel" also admits the vessel subtypes (boat, ship, ...)
        # that models such as archipelago emit instead.
        self.allowed_labels: frozenset | None = expand_labels(settings.detector.classes)
        # Track ids emitted in the last event, for the sticky max-targets cap.
        self._emitted_ids: set = set()
        self.error: str | None = None
        # Monotonic time of the last frame processed, so a worker wedged INSIDE
        # a blocking call (a GStreamer read with no timeout, a stalled GPU)
        # still shows up in /health. The stall flag below only catches a read()
        # that returns; this catches one that never does.
        self.last_frame_at = time.monotonic()
        # Whether the annotate/encode path ran last frame (see _publish_frame).
        self._display_active = False
        # Frame sequence numbers must keep rising across a source re-create.
        # Each FrameSource starts its own counter at 1, but the stabilizer and
        # the per-camera VelocityTracker are long-lived and key their coast /
        # prune / re-id windows on the difference between sequence numbers. A
        # restart to 1 makes every one of those differences negative, so no
        # state ever ages out: the stabilizer re-emits every pre-restart track
        # as a coasting (dashed) box — which also feeds CPA — for as many
        # frames as the camera had been up, and the tracker keeps matching new
        # detections against long-dead identities. Carry an offset instead.
        self._seq_base = 0
        self._last_seq = 0

    def stop(self) -> None:
        self._stopping.set()
        # Unblock the run loop if it's parked in the disabled-idle wait.
        self._enabled.set()

    def set_enabled(self, value: bool) -> None:
        if value:
            self._enabled.set()
        else:
            self._enabled.clear()

    def close_source(self) -> None:
        """Release the capture device; safe to call from another thread once the
        worker loop has exited (used as a fallback if join() times out)."""
        if self._source is not None:
            try:
                self._source.close()
            except Exception:  # pragma: no cover
                pass
            self._source = None
        # The replacement source restarts its counter at 1; keep the sequence
        # the rest of the pipeline sees monotonic (see _seq_base).
        self._seq_base = self._last_seq

    def run(self) -> None:
        if self._detector is None:
            self.error = "detector unavailable (init failed)"
            self._log.error("camera %s: no detector", self._cam.name)
            return

        period = 1.0 / max(self._settings.server.target_fps, 0.1)
        backend = Backend(self._detector.backend)
        stalled_since: float | None = None
        try:
            while not self._stopping.is_set():
                t0 = time.perf_counter()

                # Detection disabled from SignalK: release the capture device so
                # we stop decoding the feed entirely, drop the last frame, and
                # park until re-enabled (wakes within 0.5s of a toggle).
                if not self._enabled.is_set():
                    if self._source is not None:
                        self.close_source()
                    self._frames.clear(self._cam.name)
                    self.error = None
                    stalled_since = None
                    # Keep the liveness clock fresh while deliberately idle, so
                    # re-enabling doesn't report the paused time as a stall.
                    self.last_frame_at = time.monotonic()
                    self._enabled.wait(timeout=0.5)
                    continue

                # Lazily (re)open the source — on first enable and after a
                # disable/enable cycle. A failed open is retried, not fatal, so a
                # camera that's briefly unreachable recovers on its own.
                if self._source is None:
                    try:
                        self._source = create_source(self._cam, self._settings)
                    except Exception as exc:  # pragma: no cover - hardware dependent
                        self.error = f"init failed: {exc}"
                        self._log.error("camera %s init failed: %s", self._cam.name, exc)
                        if self._stopping.wait(timeout=2.0):
                            break
                        continue

                try:
                    frame = self._source.read()
                    if frame is None:
                        # No frame: flag a sustained stall so a wedged RTSP feed
                        # shows up in /health rather than vanishing silently,
                        # then re-create the source — a capture that has errored
                        # or hit EOS never yields another frame on its own.
                        if stalled_since is None:
                            stalled_since = t0
                        elif t0 - stalled_since > STALL_REOPEN_S:
                            self._log.warning(
                                "camera %s: reopening source after %ds without a frame",
                                self._cam.name, int(t0 - stalled_since))
                            self.close_source()
                            stalled_since = t0
                        elif t0 - stalled_since > STALL_TIMEOUT_S:
                            self.error = (f"no frames for {int(t0 - stalled_since)}s "
                                          "(camera/RTSP stalled)")
                        time.sleep(0.1)
                        continue
                    stalled_since = None
                    # Keep the sequence monotonic across a source re-create.
                    frame.seq += self._seq_base
                    self._last_seq = frame.seq
                    t_infer = time.perf_counter()

                    # EXPERIMENTAL: correct the frame before detection so the
                    # detector + geometry see the straightened image. Otherwise
                    # correction is display-only (see _for_display).
                    if self._cam.undistort and self._cam.undistort_before_detect:
                        h, w = frame.image.shape[:2]
                        frame.image = self._undistorter_for(w, h).image(frame.image)

                    tracks = self._detector.detect_and_track(
                        frame, self._cam.name, max_det=self._settings.detector.max_det)
                    if self._stabilizer is not None:
                        # Coast/hysteresis/debounce. conf_on tracks the runtime
                        # publish threshold so /control confidence still applies.
                        tracks = self._stabilizer.update(
                            tracks, frame.seq, self.confidence)
                    # Measured from AFTER the read: waiting for the camera is
                    # not inference cost, and mixing the two makes the reported
                    # latency (event + HUD) useless for tuning.
                    latency_ms = (time.perf_counter() - t_infer) * 1000.0
                    event = self._build_event(frame, tracks, backend, latency_ms)

                    payload = event.model_dump(mode="json")
                    self._events.publish(payload)
                    self._publish_frame(frame, event)
                    self.last_frame_at = time.monotonic()
                    self.error = None
                except Exception as exc:
                    # One bad frame must not kill the camera; log and carry on.
                    # A persistent fault repeats at the frame rate, so log the
                    # full traceback once per distinct message instead of
                    # filling the vessel's log with thousands of identical
                    # one-liners a day (and no traceback when it matters).
                    msg = f"frame error: {exc}"
                    if msg != self.error:
                        self._log.error("camera %s %s", self._cam.name, msg, exc_info=True)
                    self.error = msg
                    time.sleep(0.2)

                dt = time.perf_counter() - t0
                if dt < period:
                    time.sleep(period - dt)
        finally:
            self.close_source()
            self._encoder.close()

    def _publish_frame(self, frame, event: DetectionEvent) -> None:
        """Annotate + JPEG-encode the frame for the MJPEG/snapshot viewers.

        Skipped entirely when nobody is watching. Annotating and encoding a
        1280x960 frame is the single most expensive CPU step after inference,
        and on a vessel underway the video is usually closed — spending it on
        frames no one will see steals cycles from detection. The frame store is
        cleared on the way into the idle state so a snapshot can never serve an
        old image as current; a snapshot request marks demand and the next frame
        is encoded (see LatestFrame.note_demand)."""
        if not self._frames.wanted(self._cam.name):
            if self._display_active:
                # Going idle: drop the retained frame so /snapshot can never
                # hand back an image older than the demand that produced it.
                self._display_active = False
                self._frames.clear(self._cam.name)
            return
        self._display_active = True
        # Display-only lens correction: undistort the shown frame and remap the
        # overlay to match. The published event keeps the raw-frame geometry, so
        # bearings/range are unaffected.
        disp_img, disp_event = self._for_display(frame.image, event)
        # annotate() may draw straight onto the frame: it is this worker's own
        # buffer (every source hands back a fresh array) and nothing reads it
        # after this point, so the full-frame copy it would otherwise make is
        # pure memcpy on the hot path.
        jpeg = self._encoder.encode(annotate(disp_img, disp_event, inplace=True))
        # set() is a no-op while the store is paused (detection off), so a frame
        # encoded just before a disable cannot resurface.
        if jpeg:
            self._frames.set(self._cam.name, jpeg)

    def _undistorter_for(self, w, h) -> Undistorter:
        """Lazily build + cache this camera's undistorter for the frame size."""
        u = self._undistorter
        if u is None or u.size != (w, h):
            u = self._undistorter = Undistorter(self._cam, w, h)
            self._log.info("camera %s undistort backend: %s (before_detect=%s)",
                           self._cam.name, u.backend, self._cam.undistort_before_detect)
        return u

    def _for_display(self, image, event: DetectionEvent):
        """Return (display_image, display_event) with optional cosmetic lens
        correction applied to both, so the overlay still lands correctly. When
        the camera has no undistort config — or it was already corrected before
        detection — this is a cheap pass-through."""
        if not self._cam.undistort or self._cam.undistort_before_detect:
            return image, event
        h, w = image.shape[:2]
        u = self._undistorter_for(w, h)
        disp = u.image(image)
        ev = event.model_copy(deep=True)
        if ev.horizon_y is not None:
            if ev.attitude_compensated:
                ev.horizon_y, ev.horizon_slope = u.horizon_line(
                    ev.horizon_y, ev.horizon_slope, w)
            else:
                ev.horizon_y = u.horizon_y(ev.horizon_y, w)
        for t in ev.targets:
            bx, by, bw, bh = u.bbox(t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h)
            t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h = bx, by, bw, bh
        return disp, ev

    def _resolve_horizon(self, frame) -> float | None:
        if self._cam.horizon_y is not None:
            return self._cam.horizon_y
        if self._settings.geometry.auto_horizon:
            return detect_horizon_y(frame.image)
        return None

    def _build_event(self, frame, tracks, backend: Backend, latency_ms: float) -> DetectionEvent:
        h, w = frame.image.shape[:2]
        base_horizon_y = self._resolve_horizon(frame)
        calib = (CalibrationStatus.ok if self._cam.horizon_y is not None
                 else CalibrationStatus.auto if base_horizon_y is not None
                 else CalibrationStatus.uncalibrated)
        attitude = (self._attitude.get(self._settings.geometry.attitude_max_age_s)
                    if self._attitude is not None else None)
        horizon, compensated = resolve_horizon(self._cam, base_horizon_y, w, h, attitude)
        horizon_y = horizon.y_center if horizon is not None else None
        horizon_slope = horizon.slope if horizon is not None else 0.0

        targets = []
        max_area_frac = self._settings.detector.max_area_frac
        frame_area = float(w * h) or 1.0
        for tr in tracks:
            # The stabilizer already applied the confidence gate (with
            # hysteresis); only filter here when it's disabled.
            if self._stabilizer is None and tr.confidence < self.confidence:
                continue
            # Only surface the operator-selected object types (set via the
            # SignalK plugin). None => all. Filtering here also keeps the
            # annotated overlay limited to the selected classes.
            if self.allowed_labels is not None and tr.label not in self.allowed_labels:
                continue
            # Drop oversized detections (own hull / very-near structure): they
            # swamp the frame and create phantom dark-target/collision alerts.
            # person is EXEMPT: a man-overboard close to the hull legitimately
            # fills much of the frame, and dropping it here — before the
            # is_person_in_water classification below — would silently lose the
            # most safety-critical detection. (Consistent with the min-range
            # filter, which also exempts person.)
            if tr.label != "person" and (tr.w * tr.h) / frame_area > max_area_frac:
                continue
            brg = estimate_bearing(tr, self._cam, w)
            rng, method, rconf = estimate_range(
                tr, self._cam, self._settings.geometry, w, h, horizon_y, horizon_slope,
                compensated)
            # Minimum-range gate (own-hull / very-near clutter), applied EARLY so
            # neither the event nor the overlay shows a too-close object. person is
            # exempt (MOB must be seen up close); unknown range is kept. The value
            # is owned by the SignalK plugin (detector.minTargetRangeM via /control).
            if (self.min_target_range_m > 0 and tr.label != "person"
                    and rng is not None and 0 < rng < self.min_target_range_m):
                continue
            # Use the waterline (bbox bottom) consistently with range estimation.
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
        # Drop detections nested inside a larger detection's box (deck clutter,
        # duplicate nested boxes) before ranking/capping.
        targets = _drop_contained_targets(
            targets, self._settings.detector.contained_frac)
        targets = cap_targets_sticky(
            targets, self._settings.detector.max_det, self._emitted_ids,
            self._settings.detector.max_det_sticky_margin)
        self._emitted_ids = {t.track_id for t in targets if t.track_id is not None}

        return DetectionEvent(
            camera=self._cam.name,
            timestamp=_now_iso(),
            frame_seq=frame.seq,
            frame_size=FrameSize(w=w, h=h),
            horizon_y=horizon_y,
            horizon_slope=horizon_slope,
            attitude_compensated=compensated,
            inference=Inference(backend=backend, latency_ms=latency_ms),
            calibration_status=calib,
            targets=targets,
        )


class Pipeline:
    def __init__(self, settings: Settings, logger):
        self.settings = settings
        self._log = logger
        self.events = EventBuffer(maxlen=settings.server.event_buffer)
        self.frames = LatestFrame()
        self.workers: dict[str, CameraWorker] = {}
        self.detector = None  # shared across workers; created in start()
        self.started_at = time.time()
        self.active_camera: str = settings.cameras[0].name if settings.cameras else "forward"
        self.mode_hint: str | None = None
        self.enabled: bool = True
        # The operator's object-type selection as given (None => all), reported
        # back by labels(). Workers filter on its expansion (expand_labels).
        self._selected_labels: list | None = (
            sorted(set(settings.detector.classes)) if settings.detector.classes else None)
        # Boat attitude pushed by the SignalK plugin (POST /attitude), read per
        # frame for IMU horizon compensation.
        self.attitude = AttitudeStore()

    def start(self) -> None:
        # One detector for all cameras: a single model load / CUDA context. Two
        # concurrent TensorRT inits on the Orin Nano race the allocator and one
        # camera dies (NvMap ENOMEM); sharing avoids that entirely.
        detector = None
        try:
            detector = create_detector(self.settings)
        except Exception as exc:  # pragma: no cover - hardware/runtime dependent
            self._log.error("detector init failed: %s", exc)
        self.detector = detector
        for cam in self.settings.cameras:
            w = CameraWorker(cam, self.settings, self.events, self.frames, self._log, detector,
                             attitude=self.attitude)
            # Apply the current selection, so labels() reports what filters
            # even if set_labels ran before start().
            w.allowed_labels = expand_labels(self._selected_labels)
            self.workers[cam.name] = w
            w.start()
            self._log.info("started camera worker: %s", cam.name)

    def stop(self) -> None:
        for w in self.workers.values():
            w.stop()
        for w in self.workers.values():
            w.join(timeout=2.0)
            # If the read() call was blocked and the join timed out, release the
            # capture device anyway so we don't leak it across restarts.
            if w.is_alive():
                w.close_source()

    def set_confidence(self, value: float) -> None:
        for w in self.workers.values():
            w.confidence = value

    def set_min_target_range(self, value: float) -> None:
        for w in self.workers.values():
            w.min_target_range_m = value

    def set_labels(self, labels: list | None) -> None:
        """Restrict surfaced detections to these canonical labels. An empty list
        or None means "all" (a safe default — never blacks out detection).
        "vessel" also admits the vessel subtypes (see expand_labels)."""
        allowed = expand_labels(labels)
        self._selected_labels = sorted(set(labels)) if labels else None
        for w in self.workers.values():
            w.allowed_labels = allowed

    def labels(self) -> list | None:
        """The operator's selection as set (None => all), not its expansion."""
        return None if self._selected_labels is None else list(self._selected_labels)

    def set_max_targets(self, value: int) -> None:
        self.settings.detector.max_det = value

    def max_targets(self) -> int:
        return self.settings.detector.max_det

    def set_active_camera(self, name: str) -> None:
        if name in self.workers:
            self.active_camera = name

    def set_enabled(self, value: bool) -> None:
        """Master on/off. Disabling pauses every camera worker (capture released,
        no inference); enabling resumes them. Idempotent."""
        self.enabled = value
        # Flip the frame store first: pause() atomically blocks further writes
        # and drops retained frames, so a worker finishing a frame concurrently
        # with this disable can't re-publish a stale image (its set() is rejected
        # under the same lock). resume() re-allows writes on enable.
        if value:
            self.frames.resume()
        else:
            self.frames.pause()
        for w in self.workers.values():
            w.set_enabled(value)

    def camera_errors(self) -> dict:
        """Per-camera error strings for /health.

        Includes a liveness check: the worker's own stall flag only fires when
        read() RETURNS without a frame. A worker blocked inside a read with no
        timeout, or on a wedged GPU call, would otherwise keep /health green
        while producing nothing at all.
        """
        now = time.monotonic()
        errors = {}
        for name, w in self.workers.items():
            if w.error:
                errors[name] = w.error
            elif self.enabled and now - w.last_frame_at > STALL_TIMEOUT_S:
                errors[name] = (f"no frames for {int(now - w.last_frame_at)}s "
                                "(worker stalled)")
        return errors
