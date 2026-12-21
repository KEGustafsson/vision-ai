# Marine Vision-AI 🛥️📡

A **"visual radar"** for boats: two cameras (forward + aft) feeding a YOLO
detector on an **NVIDIA Jetson** (Orin Nano Super or Xavier NX), turned into georeferenced,
AIS-fused, navigation-aware situational awareness inside **[SignalK](https://signalk.org)**.

> **⚠️ Read first — this project ships as two separate parts, and you need both.**
>
> 1. **`signalk-vision-ai` plugin** ([`signalk-plugin/`](signalk-plugin/)) — installed
>    from the **SignalK App Store** into your SignalK server. It does the
>    navigation-relative math and publishes the `vision.*` deltas and notifications.
> 2. **Vision-AI container** ([`vision-service/`](vision-service/)) — a separate
>    service (typically on an NVIDIA Jetson) that owns the cameras, the GPU and the
>    detector, and emits detection events. It is **not** part of the App Store
>    install and **must be deployed manually**.
>
> Installing the plugin alone is not enough: you also have to bring up the
> container yourself and point the plugin at its host/port. With only the plugin
> there is nothing to detect; with only the container nothing reaches SignalK. See
> [Quick start](#quick-start-no-gpu-no-cameras) and
> [Deployment modes](#deployment-modes) for the setup of each part.

## What it does

The system doesn't just draw boxes on a video feed. It treats each camera as a
bearing/range sensor and, using the boat's own position and heading from
SignalK, produces:

- 🎯 **Visual radar targets** — every detection becomes a true-bearing + range
  track, georeferenced to a lat/lon and published as a Signal K camera sensor
  target (`targets.camera:*`) when enabled. Freeboard-SK draws it as a camera
  target, and with Target Fusion a boat AIS also reports is drawn once.
- 🕶️ **Dark-target alerts** — visual targets are correlated against AIS; a
  vessel that is *seen but not transmitting AIS* is flagged as a collision
  hazard (`notifications.vision.darkTarget.*`).
- 🆘 **Man-overboard detection** — a person detected in the water raises an
  `notifications.mob` **emergency** with the estimated drop position when it is
  known (otherwise the true bearing).
- ⚠️ **Collision risk** — per-track CPA/TCPA with graded
  `notifications.navigation.closestApproach.*` alarms, drawn on the chart, and
  **one alarm per boat**: it stands down for boats the Collision Alerts plugin
  or another producer already alarms.
- 📺 **Captain webapp** — an annotated live MJPEG stream with a colour-coded
  target list and own-ship readout, embedded in the SignalK UI.
- 🧭 **Context-aware control** — the plugin steers the container (active camera,
  confidence, day/night) based on the boat's speed and time of day.

## Demo

Running on a Jetson Orin Nano Super — 2× cameras (bow + aft), 10 fps each, the
DeepStream backend.

**Captain webapp** — annotated live stream embedded in the SignalK UI:

![Captain webapp: annotated live camera stream with detection boxes, a colour-coded target list, and own-ship readout.](docs/images/Marine_Vision-AI.png)

**Detections on the chart** — each detection georeferenced (screenshot from the
earlier synthetic-AIS output; chartplotters that show sensor targets now draw
them as camera targets):

![Chart view: camera-detected targets georeferenced and drawn on the map.](docs/images/synthetic_vessels.png)

**Jetson load** (`jtop`):

![NVIDIA Jetson jtop view showing GPU, CPU, and memory utilisation while the pipeline runs.](docs/images/nVidia_Nano_jtop.png)

## How it works

### Architecture

![System architecture: two cameras feed the vision-service container over RTSP; it emits DetectionEvent JSON over WebSocket (plus MJPEG video and a REST control channel) to the signalk-vision-ai plugin, which publishes vision.* deltas and notifications to the SignalK server for the MFD/chart and Captain view.](docs/images/architecture-overview.svg)

Two processes, one contract. The container owns the GPU/pixels/geometry and
emits a single JSON event schema (`docs/event-schema.md`). The plugin owns all
navigation-relative math because only it has live SignalK state. The boundary
schema is generated from the container's Pydantic models, so the two sides can't
drift.

| Component | Path | Stack |
|-----------|------|-------|
| Vision service | [`vision-service/`](vision-service/) | Python, FastAPI, OpenCV, YOLO11s archipelago model (DeepStream, production) or Ultralytics YOLO11 (torch/TensorRT) |
| SignalK plugin | [`signalk-plugin/`](signalk-plugin/) | TypeScript, ws, ajv |

### From pixels to targets

Every detection runs the same pipeline: the camera frame is decoded and a
YOLO detector + tracker pass yields a tracked bounding box (model and tracker
depend on the backend — see [Deployment modes](#deployment-modes) below);
the container turns that box's **pixel column** into a relative **bearing** and
its **waterline row** into a **range** (monocular geometry — see
[Geometry & calibration](docs/geometry.md)); the plugin then fuses in the
boat's own heading and position to georeference the target, correlates it
against AIS, and raises any MOB / collision / dark-target alerts.

![The full detection process: the container decodes a camera frame, detects and tracks objects with a YOLO detector and tracker, computes a relative bearing from the pixel column and a range from the horizon depression or known size, then filters and emits a DetectionEvent; the plugin enriches it to a true bearing and lat/lon, fuses it with AIS, estimates CPA/TCPA, raises notifications, and publishes camera sensor targets (targets.*) and vision.* paths to SignalK.](docs/images/detection-process.svg)

### Bearing & range from one camera

This is what makes it a *radar* rather than a video feed: with a known field of
view, mounting height, and horizon row, a single camera measures **where** an
object is, not just **that** it's there.

- **Bearing** — a detection's horizontal pixel position maps linearly to an
  angle off the optical axis. Dead centre is straight ahead; the image edges are
  ±½ the horizontal field of view. Add the camera's mount offset and the boat's
  heading and you have a true bearing.
- **Range** — an object's waterline sits *below the horizon* by a small angle
  that shrinks with distance. Since the camera height is known, `range = height /
  tan(angle)`. With no usable horizon, a known object width gives a coarser
  fallback.

![Top-down view of relative bearing: a detection at pixel column px lies at an angle off the camera's optical axis, scaled by the horizontal field of view.](docs/images/geometry-bearing.svg)

![Side view of range by horizon depression: an object's waterline sits below the horizon by an angle theta, and range equals camera height divided by tan(theta).](docs/images/geometry-range-horizon.svg)

Monocular range is deliberately **coarse** — it's gated by a confidence value and
treated as an aid, not a survey instrument. See
[Geometry & calibration](docs/geometry.md) for the full derivation, the
known-size fallback, and the calibration procedure.

## Quick start (no GPU, no cameras)

Everything runs in a **mock mode** with synthetic frames and a deterministic
detector, so you can develop and demo on a laptop.

```bash
# 1. Vision container (synthetic forward + aft scenes, MOB on aft)
cd vision-service
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # or just the light deps for mock
VISION_MODE=mock python -m uvicorn app.main:app --port 7000

# open http://localhost:7000/stream/forward.mjpg  → annotated video
# open http://localhost:7000/stream/aft.mjpg       → includes a person-in-water

# 2. SignalK plugin
cd ../signalk-plugin
npm install && npm run build && npm test
```

Then install the plugin into a SignalK server and point it at the container —
see [`docs/dev-quickstart.md`](docs/dev-quickstart.md). Or skip the manual setup
and bring the whole stack up with Docker — see the `mock` mode under
[Deployment modes](#deployment-modes) below.

## Install from a release (no build)

Every release publishes ready-made images for all of the modes below
(`ghcr.io/kegustafsson/vision-ai`, for Jetson Orin, Jetson Xavier, any
computer's CPU, and mock), with compose files that pull them. Install the
Signal K plugin, open its webapp, and while no container answers it shows the
steps for your hardware. The same steps, plus updating and calibration, are in
[Prebuilt images and releases](docs/release.md).

## Deployment modes

To build the images on the board from a git checkout instead, use the compose
files at the repository root. Four run modes (`mock`, `cpu`, `jetson`,
`deepstream`), selected by `VISION_MODE`; all emit the same `DetectionEvent`.
The root compose files cover `mock`, `jetson` and `deepstream`; `cpu` runs
from its release image ([docs/release.md](docs/release.md)).
Each has a **self-contained compose file** (a single `-f`, no base needed).
`deepstream` is the **production backend** (see [Demo](#demo)) and builds and
runs from a clean clone in one command — no prior image build, no manual model
step. `jetson` is the alternative Ultralytics/TensorRT backend; it needs one
device-specific step first: build the TensorRT engine on the board (engines
aren't portable), then run.

| Mode | Where | Command |
|------|-------|---------|
| **`mock`** | any laptop, no GPU/cameras | `docker compose -f docker-compose.mock.yml up -d --build` |
| **`deepstream`** | Jetson Orin Nano Super (JetPack 6), full-GPU pipeline (production) | `docker compose -f docker-compose.deepstream.yml up -d --build` |
| **`deepstream`** | Jetson Xavier NX (JetPack 5), same pipeline | `docker compose -f docker-compose.deepstream.xavier.yml up -d --build` |
| **`jetson`** | Jetson, TensorRT (alternative) | build the engine once (below), then `docker compose -f docker-compose.jetson.yml up -d` |

Set the camera URLs first for the GPU modes (`.env` or exported):

```bash
export VISION_CAMERA_FORWARD_URL="rtsp://user:pass@192.168.1.10:554/stream"
export VISION_CAMERA_AFT_URL="rtsp://user:pass@192.168.1.11:554/stream"
```

### `mock` — laptop / dev (no GPU, no cameras)

Runs the vision service on synthetic frames, for the Signal K server you
already run. Start it on the same computer as Signal K, install the plugin
there and leave its **Vision container base URL** at `http://localhost:7000`.
The service listens on that computer only; to reach it from Signal K on
another computer, see
[Signal K on another computer](docs/release.md#signal-k-on-another-computer).

```bash
docker compose -f docker-compose.mock.yml up -d --build
# Captain view: http://<your-signalk>:3000/signalk-vision-ai/
```

The aft camera's made-up person in the water raises a real man-overboard
alarm, so use a test server.

### `deepstream` — fully GPU-resident NVIDIA DeepStream (production backend)

The backend actually run in production (see [Demo](#demo)) — every stage runs
on the GPU (see [DeepStream architecture](#deepstream-architecture) for the
design). Default detection model is **archipelago** (v12: YOLO11s fine-tuned on
COCO + ABOships-PLUS, 5 classes person/boat/sailboat/ship/buoy, 768×768), which
the images ship. It costs about three times the GPU of the stock COCO
**YOLO11n** (768×768), which stays selectable with `VISION_DETECTOR_MODEL=coco`.
It needs Signal K plugin 0.2.0 or newer: upgrade the plugin before the
container (see [The archipelago model](docs/training-archipelago.md#use-it)).
The `cpu` mode defaults to archipelago as well; the `jetson` backend below stays
on the COCO YOLO11n weights (640×640) via Ultralytics, because its TensorRT
engine is built on the board and no image can ship it. Two marine-tuned
alternatives (YOLOv8-based) are also selectable; see
[Detection model selection](docs/jetson-deepstream.md#detection-model-selection).
The image builds from a clean clone in one command (it exports the ONNX and
supplies the nvinfer parser itself; nvinfer builds the TensorRT engine on first
start). Pick the compose file for the board — the pipeline, the code and
`config/deepstream.yaml` are identical, only the DeepStream/CUDA/TensorRT layer
differs:

```bash
# Orin Nano Super — JetPack 6, DeepStream 7.1
docker compose -f docker-compose.deepstream.yml up -d --build
# Xavier NX — JetPack 5, DeepStream 6.3
docker compose -f docker-compose.deepstream.xavier.yml up -d --build
```

For a reproducible / air-gapped build, pin the export base to a digest by
exporting `VISION_JETSON_BASE` before the command (it feeds the `EXPORT_BASE`
build arg — resolve the aarch64 digest on the board):

```bash
export VISION_JETSON_BASE="ultralytics/ultralytics@sha256:<digest>"
docker compose -f docker-compose.deepstream.yml up -d --build
```

See [Jetson setup & deployment](docs/jetson-setup.md) for shared prerequisites
and camera calibration, and [DeepStream GPU pipeline](docs/jetson-deepstream.md)
for this backend's model selection and tuning — plus
[Hardware targets](docs/jetson-deepstream.md#hardware-targets) and
[Xavier NX notes](docs/jetson-deepstream.md#xavier-nx-notes) for what differs
between the two boards.

### `jetson` — Ultralytics YOLO11 on TensorRT (alternative backend)

Decode in a GStreamer pipeline, inference + tracking (BoT-SORT with
camera-motion compensation by default; see
[Tracking stability](docs/tracking-stability.md)) in Python. Optional
`server.hw_jpeg` offloads the MJPEG encode to the Jetson NVJPG block
(`nvjpegenc`) instead of CPU `cv2.imencode`. TensorRT engines are
device-specific, so build the engine **on the Jetson** once before running:

```bash
cd vision-service
python3 scripts/download_models.py --model yolo11n.pt
python3 scripts/export_engine.py --weights models/yolo11n.pt --imgsz 640  # → models/yolo11n.engine
cd ..
docker compose -f docker-compose.jetson.yml up -d
```

## DeepStream architecture

On a Jetson the `deepstream` backend replaces the Python decode/inference/track
loop with a **single GStreamer graph that lives entirely in GPU memory (NVMM)**.
Both cameras are batched once and run through inference and tracking in one pass;
the CPU never touches a pixel — it only ever receives the finished JPEG bytes.

![DeepStream GStreamer pipeline, fully GPU-resident in NVMM: rtspsrc → nvv4l2decoder → optional nvdewarper → nvstreammux (batches both cameras) → nvinfer (TensorRT) → nvtracker (NvDCF) → nvvideoconvert (RGBA) → a queue whose source-pad probe reads metadata only on its own thread → nvstreamdemux; then per camera: nvdsosd (GPU overlay) → nvjpegenc (I420 to JPEG) → appsink → LatestFrame. Detection metadata also feeds the bearing/range geometry into the DetectionEvent without copying any pixels.](docs/images/deepstream-pipeline.svg)

**One batched front end, two zero-copy outputs.** `nvstreammux` batches both
camera streams so `nvinfer` (TensorRT) and `nvtracker` (NvDCF) run on the batch
in a single pass at the camera's native resolution (inference rescales to `imgsz`
internally on the GPU). A pad probe then reads the detection metadata **without
copying pixels** and the graph forks:

- **Geometry / event path** — the probe turns each track's box into a
  bearing/range and emits the `DetectionEvent` (host side, metadata only). This
  is the same contract every other backend produces, so the plugin is unchanged.
- **Display path** — the probe attaches GPU overlay metadata; a per-camera
  `nvdsosd` burns the boxes/labels/HUD onto the NVMM surface and `nvjpegenc`
  encodes the JPEG on the NVJPG block, delivered via `appsink` → `LatestFrame`
  for MJPEG.

**GPU lens correction** (`nvdewarper`, optional) applies barrel + rotation before
inference. The lone host-side pixel access is auto-horizon detection, throttled to
~1/s per camera and skipped entirely when a camera has an explicit `horizon_y`
calibration. A per-camera PTS guard in the probe drops `nvstreammux` frame repeats
so output never exceeds the camera's input rate.

**Optical flow** (`nvof`, optional and off by default) runs the Orin's dedicated
OFA hardware block on the batched stream after tracking and reports one robust
per-camera global image-motion vector in `GET /health`. It is a measurement only
— no detection, geometry, or alert logic reads it — and its absence never affects
the pipeline. See [Optical flow (OFA)](docs/jetson-deepstream.md#optical-flow-ofa).

See [Architecture & data flow](docs/architecture.md#inference-backends) for how
this fits the wider system and [DeepStream GPU pipeline](docs/jetson-deepstream.md)
for the build, model selection, and tuning.

## Documentation

- [Architecture & data flow](docs/architecture.md)
- [Detection event contract](docs/event-schema.md)
- [Vision container API](docs/container-api.md)
- [SignalK `vision.*` paths](docs/signalk-paths.md)
- [Geometry & calibration](docs/geometry.md)
- [Tracking stability (id lock & anti-flicker)](docs/tracking-stability.md)
- [DeepStream GPU pipeline](docs/jetson-deepstream.md) (`deepstream` backend, production)
- [Jetson setup & deployment](docs/jetson-setup.md) (`jetson` backend, alternative)
- [Prebuilt images and releases](docs/release.md) (install, update, calibrate, cut a release)
- [Dev quickstart (end-to-end)](docs/dev-quickstart.md)
- [Onboard verification runbook](docs/onboard-verification.md)

## Tests

```bash
(cd vision-service && pytest)        # geometry, schema, synthetic pipeline
(cd signalk-plugin && npm test)      # geo, enrich, AIS fusion, CPA, publisher
```

## Safety note

Vision-derived alerts are an *aid*, not a replacement for proper lookout, radar
or AIS. Range is monocular and coarse, and auto-MOB is a best-effort guess —
all alerting features are configurable. Publishing targets to the chart
("Publish targets to the chart" / `enableVisualRadar`) is **off by default**.
The alerts themselves — man overboard (`enableMob`), collision
(`notifyCollision`) and dark target (`notifyDarkTarget`) — are **on by
default**; turn off any you don't want raised.
