"""DeepStream graph construction, without DeepStream.

``DeepStreamPipeline._build_pipeline`` only ever ran on a Jetson, so a wrong
link, a probe on the wrong pad or a tuning property that silently stopped
being applied would surface on the water, not in CI. This fakes just enough
of ``Gst`` (elements, pads, links, probes) to build the graph on any machine
and assert its shape: which element the probe hangs off, where the probe
queue sits, what the decoders and the tracker are configured with.
"""

import logging
import threading
import time
from types import SimpleNamespace

import pytest

from app.config import load_settings
import app.pipeline_deepstream as ds
from app.pipeline_deepstream import DeepStreamPipeline, _tracker_dims

LOG = logging.getLogger("test-ds-graph")

_OK = 0  # Gst.PadLinkReturn.OK
_BUFFER = 16  # Gst.PadProbeType.BUFFER


class _Pad:
    def __init__(self, element, name):
        self.element = element
        self.name = name
        self.peer = None
        self.probes: list = []

    def link(self, other):
        self.peer, other.peer = other, self
        return _OK

    def is_linked(self):
        return self.peer is not None

    def add_probe(self, mask, callback, user_data):
        self.probes.append((mask, callback))


class _Element:
    """Records properties, pads, links and signal connections."""

    def __init__(self, factory, name, graph):
        self.factory = factory
        self.name = name
        self.props: dict = {}
        self.pads: dict = {}
        self.signals: list = []
        self._graph = graph

    def set_property(self, key, value):
        if (key, self.factory) in self._graph.unsupported:
            raise TypeError(f"object of type {self.factory} does not have property {key!r}")
        self.props[key] = value

    def get_name(self):
        return self.name

    def link(self, other):
        self._graph.links.append((self.name, other.name))
        return True

    def _pad(self, name):
        return self.pads.setdefault(name, _Pad(self, name))

    get_static_pad = _pad
    get_request_pad = _pad

    def connect(self, signal, callback, *args):
        self.signals.append((signal, callback, args))


class _Graph:
    """Everything the fake Gst created while _build_pipeline ran."""

    def __init__(self, unsupported=()):
        self.elements: list = []
        self.links: list = []
        self.added: list = []
        # (property, factory) pairs the fake refuses, to model a plugin build
        # without that knob.
        self.unsupported = set(unsupported)

    def make(self, factory, name):
        el = _Element(factory, name, self)
        self.elements.append(el)
        return el

    def by_name(self, name):
        return next(el for el in self.elements if el.name == name)

    def by_factory(self, factory):
        return [el for el in self.elements if el.factory == factory]

    def gst(self):
        graph = self

        class _Pipeline:
            def add(self, el):
                graph.added.append(el.name)

            def remove(self, el):
                graph.added.remove(el.name)

        return SimpleNamespace(
            Pipeline=SimpleNamespace(new=lambda name: _Pipeline()),
            ElementFactory=SimpleNamespace(make=self.make, find=lambda name: object()),
            Caps=SimpleNamespace(from_string=lambda s: s),
            PadLinkReturn=SimpleNamespace(OK=_OK),
            PadProbeType=SimpleNamespace(BUFFER=_BUFFER),
        )


def _pipeline(undistort=False, optical_flow=False) -> DeepStreamPipeline:
    settings = load_settings("deepstream")
    for i, cam in enumerate(settings.cameras):
        cam.url = f"rtsp://user:pass@192.0.2.{i + 1}/stream"
        cam.undistort = undistort
    settings.detector.optical_flow = optical_flow
    settings.detector.optical_flow_required = False
    return DeepStreamPipeline(settings, LOG)


def _build(p: DeepStreamPipeline, unsupported=()):
    graph = _Graph(unsupported)
    p._build_pipeline(graph.gst())
    if p._dewarp_tmp is not None:
        p._dewarp_tmp.cleanup()
        p._dewarp_tmp = None
    return graph


# ── Probe placement ───────────────────────────────────────────────────────────


def test_probe_runs_on_its_own_queue_thread_not_the_gpu_chain():
    graph = _build(_pipeline())
    probeq = graph.by_name("probeq")
    assert probeq.factory == "queue"

    # The probe hangs off the queue's src pad (the queue's own streaming
    # thread) — nowhere else in the graph carries a probe.
    probed = [
        (el.name, pad.name) for el in graph.elements for pad in el.pads.values() if pad.probes
    ]
    assert probed == [("probeq", "src")]
    ((mask, callback),) = probeq.pads["src"].probes
    assert mask == _BUFFER
    assert callback.__func__ is DeepStreamPipeline._probe_callback

    # ... and it sits between the RGBA capsfilter and the demux.
    assert ("dispcaps", "probeq") in graph.links
    assert ("probeq", "demux") in graph.links
    assert ("dispcaps", "demux") not in graph.links


def test_probe_queue_is_shallow_and_not_leaky():
    # Back-pressure, not batch loss: a slow probe must push back to the leaky
    # per-camera source queues (drop a stale decoded frame) rather than drop a
    # batch that nvinfer/nvtracker already processed. Two buffers keep the GPU
    # chain busy; more only adds latency.
    probeq = _build(_pipeline()).by_name("probeq")
    assert probeq.props["max-size-buffers"] == 2
    assert probeq.props["max-size-bytes"] == 0
    assert probeq.props["max-size-time"] == 0
    assert "leaky" not in probeq.props


def test_batched_chain_order_is_mux_infer_track_convert_queue_demux():
    graph = _build(_pipeline())
    main = [
        (a, b)
        for a, b in graph.links
        if a in ("mux", "pgie", "tracker", "dispconv", "dispcaps", "probeq")
    ]
    assert main == [
        ("mux", "pgie"),
        ("pgie", "tracker"),
        ("tracker", "dispconv"),
        ("dispconv", "dispcaps"),
        ("dispcaps", "probeq"),
        ("probeq", "demux"),
    ]


def test_optical_flow_branch_still_precedes_the_probe_queue():
    graph = _build(_pipeline(optical_flow=True))
    assert ("tracker", "ofconv") in graph.links
    assert ("of", "dispconv") in graph.links
    assert ("dispcaps", "probeq") in graph.links


# ── Per-camera front end ──────────────────────────────────────────────────────


def test_every_decoder_runs_at_max_performance():
    graph = _build(_pipeline())
    decoders = graph.by_factory("nvv4l2decoder")
    assert len(decoders) == 2
    assert all(d.props.get("enable-max-performance") is True for d in decoders)


def test_decoder_without_the_clock_knob_still_builds():
    # A plugin build that lacks the property must degrade to its default, not
    # fail the pipeline build (which would take detection down at startup).
    graph = _build(_pipeline(), unsupported={("enable-max-performance", "nvv4l2decoder")})
    decoders = graph.by_factory("nvv4l2decoder")
    assert len(decoders) == 2
    assert all("enable-max-performance" not in d.props for d in decoders)
    assert ("dispcaps", "probeq") in graph.links  # the rest of the graph is intact


def test_source_queues_are_leaky_so_load_is_shed_at_the_decoder():
    graph = _build(_pipeline())
    for i in range(2):
        q = graph.by_name(f"q{i}")
        assert q.props["leaky"] == 2
        assert q.props["max-size-buffers"] == 4
        assert (f"q{i}", "mux") not in graph.links  # request-pad link, not element link
        assert q.pads["src"].peer is graph.by_name("mux").pads[f"sink_{i}"]


# ── Tracker working resolution ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "imgsz,mux_w,mux_h,expected",
    [
        (768, 1280, 960, (768, 576)),  # the deployed 4:3 domes
        (640, 1280, 960, (640, 480)),
        (768, 1920, 1080, (768, 448)),  # 16:9: 432 rounds to the nearest multiple of 32
        (640, 1920, 1080, (640, 352)),  # 360 → 352
        (800, 1280, 960, (800, 608)),  # 600 rounds up to the nearest multiple of 32
        (700, 1280, 960, (672, 512)),  # width itself snaps down to a multiple of 32
        (16, 1280, 960, (32, 32)),  # never below the 32-px NvDCF minimum
        (768, 0, 0, (768, 768)),  # degenerate mux size: fall back to square
    ],
)
def test_tracker_dims_keep_mux_aspect_on_a_32_grid(imgsz, mux_w, mux_h, expected):
    w, h = _tracker_dims(imgsz, mux_w, mux_h)
    assert (w, h) == expected
    assert w % 32 == 0 and h % 32 == 0


def test_tracker_is_configured_with_aspect_correct_dims():
    p = _pipeline()
    d = p.settings.detector
    tracker = _build(p).by_name("tracker")
    w, h = _tracker_dims(d.imgsz, d.mux_width, d.mux_height)
    assert tracker.props["tracker-width"] == w
    assert tracker.props["tracker-height"] == h
    # A 4:3 source must not be handed to NvDCF squashed 2:1 (the old fixed 384).
    assert abs(w / h - d.mux_width / d.mux_height) < 0.1
    assert tracker.props["display-tracking-id"] == 0


# ── Display tail ──────────────────────────────────────────────────────────────


def test_each_camera_gets_its_own_osd_and_hw_jpeg_tail():
    graph = _build(_pipeline())
    for i in range(2):
        for a, b in [
            (f"encq{i}", f"osd{i}"),
            (f"osd{i}", f"jconv{i}"),
            (f"jconv{i}", f"jcaps{i}"),
            (f"jcaps{i}", f"nvjpegenc{i}"),
            (f"nvjpegenc{i}", f"appsink{i}"),
        ]:
            assert (a, b) in graph.links
        assert graph.by_name(f"jcaps{i}").props["caps"] == "video/x-raw(memory:NVMM),format=I420"
        sink = graph.by_name(f"appsink{i}")
        assert sink.props["sync"] is False and sink.props["drop"] is True
        assert sink.props["max-buffers"] == 1
        assert [s[0] for s in sink.signals] == ["new-sample"]


# ── Fault containment ─────────────────────────────────────────────────────────


def test_probe_never_drops_the_batch_when_the_frame_work_raises():
    """A GI callback that raises returns 0 — which is Gst.PadProbeReturn.DROP,
    so one unexpected exception would swallow the whole batch (both cameras:
    no OSD, no JPEG, no event) and, if it repeated, starve the watchdog into
    rebuilding the pipeline forever. The guard must pass the buffer through."""
    p = _pipeline()

    def boom(pad, info, user_data):
        raise ValueError("unexpected metadata")

    p._probe_frames = boom
    assert p._probe_callback(None, None, None) == 1  # Gst.PadProbeReturn.OK
    assert p._probe_errors == 1
    assert p._probe_callback(None, None, None) == 1
    assert p._probe_errors == 2


def test_teardown_removes_the_watchdog_timer_and_the_bus_watch():
    """Both are re-created on every bring-up. A GLib timer cannot fire while no
    main loop runs the default context, so a stale watchdog survives the gap
    between loops and then runs alongside the new one; the bus signal watch
    leaks a source and a closure holding the pipeline. Over a flapping
    multi-day deployment they accumulate."""
    p = _pipeline()
    removed: list = []
    watches_removed: list = []

    p._GLib = SimpleNamespace(source_remove=removed.append)
    p._watchdog_id = 4242
    p._bus = SimpleNamespace(remove_signal_watch=lambda: watches_removed.append(True))
    p._gst = SimpleNamespace(set_state=lambda state: None)

    p._tear_down(SimpleNamespace(State=SimpleNamespace(NULL=0)))

    assert removed == [4242]
    assert watches_removed == [True]
    assert p._watchdog_id is None and p._bus is None and p._gst is None

    # Idempotent: a second teardown (stop() after a supervised restart) is a
    # no-op rather than a double remove.
    p._tear_down(SimpleNamespace(State=SimpleNamespace(NULL=0)))
    assert removed == [4242]


def test_a_pipeline_that_fails_to_build_is_still_reachable_for_teardown():
    """Only a pipeline reachable through self._gst can be driven to NULL, and
    GStreamer refuses to dispose elements left in READY/PAUSED — so a graph that
    throws part-way through construction must already be published, or every
    failed bring-up leaks its sockets, decoders and buffer pools."""
    p = _pipeline()
    graph = _Graph()
    gst = graph.gst()
    # Fail construction immediately after the Pipeline object exists.
    boom = RuntimeError("no such element")
    gst.ElementFactory.make = lambda factory, name: (_ for _ in ()).throw(boom)

    with pytest.raises(RuntimeError):
        p._build_pipeline(gst)
    assert p._gst is not None, "half-built pipeline was left unreachable"

    states: list = []
    p._gst = SimpleNamespace(set_state=states.append)
    p._tear_down(SimpleNamespace(State=SimpleNamespace(NULL=0)))
    assert states == [0] and p._gst is None


def test_a_teardown_that_never_reaches_null_exits_the_process(monkeypatch):
    """Seen on the Orin Nano: a rebuild ran short of NVMM, the decoders waited
    on buffer pools that could never fill, and set_state(NULL) never returned.
    The supervisor hung inside teardown, so detection stayed down with the
    process (and the container) still up. Nothing in-process can recover that,
    so teardown must stop waiting and exit for the restart policy."""
    monkeypatch.setattr(ds, "_TEARDOWN_TIMEOUT_S", 0.1)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    release = threading.Event()
    p._gst = SimpleNamespace(set_state=lambda state: release.wait(10))

    t0 = time.monotonic()
    try:
        p._tear_down(SimpleNamespace(State=SimpleNamespace(NULL=0)))
    finally:
        release.set()

    assert exits == [ds._WEDGED_EXIT_CODE]
    assert time.monotonic() - t0 < 2.0, "teardown waited on the wedged graph"
    assert p._gst is None


def test_a_teardown_that_reaches_null_does_not_exit(monkeypatch):
    monkeypatch.setattr(ds, "_TEARDOWN_TIMEOUT_S", 5.0)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    states: list = []
    p._gst = SimpleNamespace(set_state=states.append)

    p._tear_down(SimpleNamespace(State=SimpleNamespace(NULL=0)))

    assert states == [0] and exits == []


def test_the_stall_rebuild_forgets_the_timer_it_is_ending():
    """Returning False from a GLib timer destroys it. If teardown then removed
    the same id, GLib logs "Source ID ... was not found" on every stall rebuild
    — seen on the boat right after the watchdog fired."""
    p = _pipeline()
    removed: list = []
    p._GLib = SimpleNamespace(source_remove=removed.append)
    p._watchdog_id = 6
    p._loop = SimpleNamespace(is_running=lambda: True, quit=lambda: None)
    long_ago = time.monotonic() - ds._STALL_REBUILD_S - 5
    for proxy in p.workers.values():
        proxy.last_frame_at = long_ago

    assert p._watchdog() is False
    assert p._watchdog_id is None

    p._gst = SimpleNamespace(set_state=lambda state: None)
    p._tear_down(SimpleNamespace(State=SimpleNamespace(NULL=0)))
    assert removed == []


def _watchdog_ready(p, monkeypatch=None):
    """A pipeline with a running loop and a live watchdog timer."""
    p._GLib = SimpleNamespace(source_remove=lambda _id: None)
    p._watchdog_id = 7
    p._loop = SimpleNamespace(is_running=lambda: True, quit=lambda: None)
    for proxy in p.workers.values():
        proxy.last_frame_at = time.monotonic()
        proxy.delivered = True
    return p


def test_one_stalled_camera_rebuilds_the_pipeline():
    """A dome that misses the all-stalled rebuild (its switch still booting)
    posts nothing on the bus and rtspsrc never retries, so without a rebuild for
    the single stall it stays dark for the life of the container — seen on the
    boat as "aft: no frames for 649s" with the restart count stuck at 1."""
    p = _watchdog_ready(_pipeline())
    names = sorted(p.workers)
    assert len(names) > 1, "needs a multi-camera config to stall just one"
    p.workers[names[0]].last_frame_at = time.monotonic() - ds._SINGLE_STALL_REBUILD_S - 1

    assert p._watchdog() is False          # timer destroyed → supervisor rebuilds
    assert p._watchdog_id is None
    assert names[0] in p._exit_reason and "stalled" in p._exit_reason


def test_a_camera_stalled_below_the_single_threshold_is_only_flagged():
    """Between STALL_TIMEOUT_S and SINGLE_STALL_REBUILD_S the camera is reported
    in /health but the healthy ones keep running: a slow re-preroll must not
    cost the other domes their detection."""
    p = _watchdog_ready(_pipeline())
    name = sorted(p.workers)[0]
    p.workers[name].last_frame_at = time.monotonic() - ds._STALL_TIMEOUT_S - 1

    assert p._watchdog() is True
    assert p.workers[name].error.startswith("no frames")
    assert p._exit_reason is None


def test_a_dome_that_stays_dead_backs_off_instead_of_churning():
    """Every rebuild costs the working cameras detection and re-allocates NVMM.
    An unplugged dome would otherwise trigger one every minute, forever."""
    p = _watchdog_ready(_pipeline())
    name = sorted(p.workers)[0]
    dead = time.monotonic() - ds._SINGLE_STALL_REBUILD_S - 1
    p.workers[name].last_frame_at = dead

    assert p._watchdog() is False
    first_wait = p._single_stall_cooldown
    assert first_wait > ds._SINGLE_STALL_COOLDOWN_S

    # Rebuilt, still dark: the next attempt waits out the cooldown.
    p = _watchdog_ready(p)
    p._exit_reason = None
    p.workers[name].last_frame_at = dead
    p.workers[name].delivered = False
    assert p._watchdog() is True, "rebuilt again inside the cooldown"
    assert p._exit_reason is None

    p._last_single_stall_rebuild = time.monotonic() - first_wait - 1
    assert p._watchdog() is False
    assert p._single_stall_cooldown == min(first_wait * 2,
                                           ds._SINGLE_STALL_COOLDOWN_MAX_S)


def test_a_recovered_camera_resets_the_backoff():
    p = _watchdog_ready(_pipeline())
    p._single_stall_cooldown = ds._SINGLE_STALL_COOLDOWN_MAX_S
    p._last_single_stall_rebuild = time.monotonic()

    assert p._watchdog() is True
    assert p._single_stall_cooldown == ds._SINGLE_STALL_COOLDOWN_S
    assert p._last_single_stall_rebuild is None


def test_a_freshly_rebuilt_pipeline_is_not_mistaken_for_a_recovery():
    """_bring_up resets every stall clock to "now", so a camera that has not
    delivered a single frame yet looks healthy for the first poll. Resetting the
    backoff there would let a dead dome rebuild every minute again."""
    p = _watchdog_ready(_pipeline())
    p._single_stall_cooldown = ds._SINGLE_STALL_COOLDOWN_MAX_S
    started = time.monotonic()
    p._last_single_stall_rebuild = started
    for proxy in p.workers.values():
        proxy.delivered = False

    assert p._watchdog() is True
    assert p._single_stall_cooldown == ds._SINGLE_STALL_COOLDOWN_MAX_S
    assert p._last_single_stall_rebuild == started


# ── Supervised rebuilds: backoff hold-down and giving up ──────────────────────


class _Stopper:
    """threading.Event stand-in for _supervise's _stopping.

    Records every backoff wait the supervisor makes (the whole point of these
    tests) and can end the loop after a fixed number of them.
    """

    def __init__(self, stop_after=99):
        self.waits: list = []
        self._stop_after = stop_after
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True

    def wait(self, timeout=None) -> bool:
        self.waits.append(timeout)
        if len(self.waits) >= self._stop_after:
            self._set = True
        return self._set


def _supervised(monkeypatch, run, stop_after=99, holddown=0.05):
    """Run _supervise with a faked GLib loop whose run() is ``run``.

    _bring_up/_tear_down are stubbed out (the graph itself is covered above);
    what is under test is only the restart policy around them.
    """
    monkeypatch.setattr(ds, "_RESTART_HOLDDOWN_S", holddown)
    p = _pipeline()
    p._stopping = _Stopper(stop_after)
    p._loop = SimpleNamespace(run=lambda: run(p))
    p._bring_up = lambda Gst, GLib: None
    p._tear_down = lambda Gst: None
    exits: list = []
    p._exit = exits.append
    p._supervise(SimpleNamespace(), SimpleNamespace())
    return p, p._stopping.waits, exits


def test_a_pipeline_that_only_reaches_playing_does_not_reset_the_backoff(monkeypatch):
    """Observed 2026-09-18: an nvtracker OOM killed each rebuild about a second
    after PLAYING, and because bring-up had "succeeded" the backoff reset every
    time — four rebuilds, all logged "rebuilding in 2s", re-allocating a
    two-camera graph every ~3s exactly when the board had no memory to spare.
    Recovery has to mean staying up, not reaching PLAYING."""
    _, waits, _ = _supervised(monkeypatch, lambda p: None)

    assert waits == [ds._RESTART_BACKOFF_INITIAL_S, ds._RESTART_BACKOFF_INITIAL_S * 2]


def test_rebuilds_that_keep_dying_young_exit_for_a_fresh_process(monkeypatch):
    """A graph that aborts or leaks holds the GPU/NVMM memory the next rebuild
    needs, so retrying in-process is the one move that cannot work. Measured:
    11 OOMs in 20 in-process rebuilds, while a fresh process comes up cleanly
    under the same pressure."""
    _, waits, exits = _supervised(monkeypatch, lambda p: None)

    assert exits == [ds._UNRECOVERABLE_EXIT_CODE]
    assert len(waits) == ds._RESTART_MAX_SHORT_LIVED - 1, "gave up on the wrong attempt"


def test_a_rebuild_that_stays_up_earns_a_fast_retry_again(monkeypatch):
    """The escalation must not latch for the life of the container: once a
    pipeline has actually run, the next fault is a new one and deserves the
    same quick first retry the first fault got."""

    def long_run(p):
        time.sleep(0.08)

    _, waits, exits = _supervised(monkeypatch, long_run, stop_after=3)

    assert waits == [ds._RESTART_BACKOFF_INITIAL_S] * 3
    assert exits == []


def test_watchdog_stall_rebuilds_never_bounce_the_container(monkeypatch):
    """Both domes off the network rebuild every _STALL_REBUILD_S — far inside
    the hold-down. Counting those would exit the process every third one and
    take the whole service down for the length of an outage it exists to ride
    out; only a pipeline the bus killed counts."""

    def stalled(p):
        p._exit_reason = f"all cameras stalled > {int(ds._STALL_REBUILD_S)}s"

    _, waits, exits = _supervised(monkeypatch, stalled, stop_after=6)

    assert exits == []
    assert len(waits) == 6, "a stall rebuild was miscounted as a fatal fault"
    assert waits[-1] == ds._RESTART_BACKOFF_MAX_S, "stall rebuilds must still back off"


def test_a_detection_toggle_is_not_a_fault(monkeypatch):
    """The /control off/on teardown must not count towards giving up."""

    toggles = []

    def toggled(p):
        toggles.append(1)
        p._exit_reason = "detection disabled" if len(toggles) % 2 else "detection re-enabled"
        if len(toggles) > 2 * ds._RESTART_MAX_SHORT_LIVED:
            p._stopping.set()

    p, waits, exits = _supervised(monkeypatch, toggled)

    assert exits == [], "a /control toggle was counted as a fault"
    assert waits == [] and p._restart_count == 0



# ── The hang watch: exit when nothing is moving ──────────────────────────────


def _idle(p, seconds: float, now: float) -> None:
    """No frame from any camera and no supervisor step for ``seconds``."""
    p._progress_at = now - seconds
    for proxy in p.workers.values():
        proxy.last_frame_at = now - seconds


def test_a_pipeline_with_no_frame_and_no_step_is_hung():
    p = _pipeline()
    now = time.monotonic()
    _idle(p, ds._HANG_EXIT_S + 1, now)
    reason = p._hang_reason(now)
    assert reason and "no frame and no pipeline step" in reason


@pytest.mark.parametrize("what", ["one camera's frame", "a supervisor step"])
def test_any_frame_or_supervisor_step_is_progress(what):
    p = _pipeline()
    now = time.monotonic()
    _idle(p, ds._HANG_EXIT_S + 1, now)
    if what == "a supervisor step":
        p._progress_at = now - 1
    else:
        next(iter(p.workers.values())).last_frame_at = now - 1
    assert p._hang_reason(now) is None


def test_disabled_or_stopping_is_never_hung():
    p = _pipeline()
    now = time.monotonic()
    _idle(p, ds._HANG_EXIT_S * 10, now)
    p.enabled = False
    assert p._hang_reason(now) is None
    p.enabled = True
    p._stopping.set()
    assert p._hang_reason(now) is None


def test_a_bring_up_gets_time_to_build_an_engine():
    # nvinfer builds a missing TensorRT engine inside the bring-up: minutes
    # with no frame and no step, which must not count as a hang.
    p = _pipeline()
    now = time.monotonic()
    p._bringing_up = True
    _idle(p, ds._HANG_EXIT_S + 1, now)
    assert p._hang_reason(now) is None
    _idle(p, ds._BRING_UP_HANG_EXIT_S + 1, now)
    assert "during bring-up" in p._hang_reason(now)


def test_a_supervisor_stuck_for_good_exits_the_process(monkeypatch):
    """Seen 2026-12-18 on an Orin Nano: after a rebuild died on "failed to
    activate bufferpool" the supervisor never returned, no timeout of its own
    fired, and detection stayed down for 12 hours in a process that looked
    alive. The hang watch runs apart from it and must end the process."""
    monkeypatch.setattr(ds, "_HANG_EXIT_S", 0.2)
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.02)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    stuck = threading.Event()
    p._loop = SimpleNamespace(run=lambda: stuck.wait(10))  # never quits
    supervisor = threading.Thread(
        target=p._supervise, args=(SimpleNamespace(), SimpleNamespace()), daemon=True)
    supervisor.start()
    try:
        watch = threading.Thread(target=p._hang_watch, daemon=True)
        watch.start()
        watch.join(timeout=5)
        assert not watch.is_alive()
        assert exits == [ds._WEDGED_EXIT_CODE]
    finally:
        p._stopping.set()
        stuck.set()


def test_the_hang_exit_does_not_wait_on_a_stuck_log(monkeypatch):
    # The logging lock could be part of the hang: exit after a bounded wait.
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.01)
    monkeypatch.setattr(ds, "_HANG_LOG_TIMEOUT_S", 0.05)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    blocked = threading.Event()
    p._log_flushed = lambda *a: blocked.wait(10)
    _idle(p, ds._HANG_EXIT_S + 1, time.monotonic())
    try:
        t0 = time.monotonic()
        p._hang_watch()
        assert exits == [ds._WEDGED_EXIT_CODE]
        assert time.monotonic() - t0 < 2.0
    finally:
        blocked.set()


def test_the_hang_exit_happens_even_if_its_log_call_raises(monkeypatch):
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.01)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append

    def broken(*a):
        raise OSError("stderr is closed")

    p._log_flushed = broken
    _idle(p, ds._HANG_EXIT_S + 1, time.monotonic())
    p._hang_watch()
    assert exits == [ds._WEDGED_EXIT_CODE]


@pytest.mark.parametrize("change", ["detection off", "a frame", "a stop"])
def test_a_hang_that_clears_while_logging_does_not_exit(monkeypatch, change):
    # The exit is decided again after the log wait: an operator's /control off,
    # a shutdown or a recovered camera in that window cancels it.
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.01)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    logged = threading.Event()

    def log(*a):
        if change == "detection off":
            p.enabled = False
        elif change == "a frame":
            next(iter(p.workers.values())).last_frame_at = time.monotonic()
        else:
            p._stopping.set()
        logged.set()

    p._log_flushed = log
    _idle(p, ds._HANG_EXIT_S + 1, time.monotonic())
    watch = threading.Thread(target=p._hang_watch, daemon=True)
    watch.start()
    try:
        assert logged.wait(2)
        time.sleep(0.1)
        assert exits == []
        # The watch carries on unless the pipeline itself stopped.
        assert watch.is_alive() == (change != "a stop")
    finally:
        p._stopping.set()
        watch.join(timeout=2)
    assert exits == []


def test_a_stuck_log_after_a_cleared_hang_does_not_end_the_watch(monkeypatch):
    # The "not exiting" note must not block the watch: a later hang still exits.
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.01)
    monkeypatch.setattr(ds, "_HANG_LOG_TIMEOUT_S", 0.05)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    blocked = threading.Event()
    noted = threading.Event()

    def warning(*a):
        noted.set()
        blocked.wait(10)

    p._log = SimpleNamespace(warning=warning, critical=lambda *a: None)
    first = []

    def log(*a):
        if not first:  # the first hang clears while it is being logged
            first.append(1)
            p._progress_at = time.monotonic() + 3600
    p._log_flushed = log
    _idle(p, ds._HANG_EXIT_S + 1, time.monotonic())
    watch = threading.Thread(target=p._hang_watch, daemon=True)
    watch.start()
    try:
        # Hang again only once the note is stuck, or the test could pass
        # without the watch ever reaching it.
        assert noted.wait(2)
        assert exits == []
        _idle(p, ds._HANG_EXIT_S + 1, time.monotonic())  # hung again
        watch.join(timeout=2)
        assert not watch.is_alive() and exits == [ds._WEDGED_EXIT_CODE]
    finally:
        blocked.set()
        p._stopping.set()


def test_a_stuck_log_leaves_one_helper_however_often_a_hang_clears(monkeypatch):
    # A blocked log call must not leave one more blocked thread per hang.
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.001)
    monkeypatch.setattr(ds, "_HANG_LOG_TIMEOUT_S", 0.001)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    blocked = threading.Event()
    calls = []

    def stuck(*a):
        calls.append(a)
        blocked.wait(10)

    p._log_flushed = stuck
    p._log = SimpleNamespace(warning=stuck, critical=lambda *a: None)
    checks = []

    def reason(now):  # hung, then cleared by the recheck, twenty times over
        checks.append(now)
        if len(checks) >= 40:
            p._stopping.set()
        return "hung" if len(checks) % 2 else None

    p._hang_reason = reason
    try:
        p._hang_watch()
        assert exits == [] and len(checks) == 40
        assert len(calls) == 1
    finally:
        blocked.set()


def test_a_bring_up_ending_is_never_read_as_a_hang(monkeypatch):
    # The flag is read before the times and cleared only after the step that
    # ends the bring-up, so a long bring-up that finishes while the watch is
    # checking never pairs its start time with the short limit.
    p = _pipeline()
    start = time.monotonic() - ds._HANG_EXIT_S - 10
    _idle(p, ds._HANG_EXIT_S + 10, time.monotonic())
    p._bringing_up = True
    p._progress_at = start
    order: list = []

    def bring_up(Gst, GLib):
        order.append("bring-up")

    p._bring_up = bring_up
    real_beat = p._beat

    def beat():
        real_beat()
        order.append(("beat", p._bringing_up))

    p._beat = beat
    p._watched_bring_up(SimpleNamespace(), SimpleNamespace())
    # The closing step happened while the flag was still set.
    assert order[-1] == ("beat", True) and p._bringing_up is False
    assert p._hang_reason(time.monotonic()) is None


def test_the_supervisor_steps_count_as_progress(monkeypatch):
    # A camera outage rides along in-process: each stall rebuild is a step, so
    # the hang watch never fires while the supervisor keeps cycling.
    def stalled(p):
        p._exit_reason = f"all cameras stalled > {int(ds._STALL_REBUILD_S)}s"

    t0 = time.monotonic()
    p, _, exits = _supervised(monkeypatch, stalled, stop_after=3)
    assert p._progress_at >= t0
    assert exits == []


def test_the_hang_watch_ends_with_the_pipeline(monkeypatch):
    monkeypatch.setattr(ds, "_HANG_CHECK_S", 0.01)
    p = _pipeline()
    exits: list = []
    p._exit = exits.append
    watch = threading.Thread(target=p._hang_watch, daemon=True)
    watch.start()
    p._stopping.set()
    watch.join(timeout=2)
    assert not watch.is_alive() and exits == []

def test_a_stale_engine_stops_only_the_selected_model(tmp_path):
    cfg = tmp_path / "pgie_archipelago.txt"
    cfg.write_text("[property]\n# onnx-file=old.onnx\nonnx-file=archipelago.onnx\n")
    assert ds.stale_engine_error(cfg, "") is None
    assert ds.stale_engine_error(cfg, "yolo11n_ds.onnx forward-watch.onnx") is None
    err = ds.stale_engine_error(cfg, "yolo11n_ds.onnx archipelago.onnx")
    assert err and "archipelago.onnx_b*.engine" in err  # a removal that failed
    assert "make deepstream/archipelago.onnx readable" in err  # a hash that failed
    assert "make room in the deepstream volume" in err  # an install that failed


def test_every_shipped_pgie_config_names_its_onnx():
    # stale_engine_error finds the model by onnx-file: each config must have one
    for name in ds.MODEL_PGIE_CONFIG.values():
        cfg = ds._DEEPSTREAM_DIR / name
        onnx = [
            ln.split("=", 1)[1].strip()
            for ln in cfg.read_text().splitlines()
            if ln.split("=", 1)[0].strip() == "onnx-file"
        ]
        assert len(onnx) == 1, name
        assert ds.stale_engine_error(cfg, onnx[0]) is not None
