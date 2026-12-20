# Onboard verification runbook (Jetson + SignalK)

> **Audience: the operator agent (me) running on/near the boat's NVIDIA Jetson
> Orin Nano, plus the human skipper.** When live access is enabled, read this
> file top-to-bottom and execute the phases in order. Each step lists the exact
> command, the **PASS** criterion, and what to do on failure. Steps marked
> **[NEEDS YOU]** require the skipper (physical measurement or visual
> confirmation); everything else I can run and judge myself.

---

## 0. Before starting

### 0.1 Information to collect from the skipper
- `NANO_HOST` / port of the **vision container** (default `:7000`) and whether it
  is bound to localhost or a LAN IP.
- `SK_HOST` / port of the **SignalK server** (default `:3000`) and an admin
  login / token if the API requires auth.
- Camera **RTSP URLs** already configured (in `VISION_CAMERA_FORWARD_URL` /
  `VISION_CAMERA_AFT_URL` or `config/<mode>.yaml`: `config/deepstream.yaml`
  on the DeepStream deployments, `config/jetson.yaml` on TensorRT).
- Whether a **TensorRT `.engine`** has been built, and which **model** runs
  (`model` / `model_labels` in `/health`). DeepStream and CPU default to
  `archipelago` (person, boat, sailboat, ship, buoy; never a literal `vessel`);
  the TensorRT `jetson` deployment defaults to stock COCO (person, vessel; no
  `buoy`). See `docs/jetson-deepstream.md#detection-model-selection`.
- The **Signal K plugin version**. With `archipelago` it must be **0.2.0 or
  newer**: older plugins drop all of its vessels before collision and
  dark-target alerting, while the boxes still show on the video. Check it in
  the Signal K admin (Server → Plugin Config) and update the plugin before the
  container.
- Calibration values if known: camera **height above waterline (m)**, **HFOV
  (deg)**, mounting **yaw offset**, and **horizon row (px)** — used in Phase 7.

### 0.2 Safety preconditions ⚠️
- The alerting features publish **real** `notifications.*` to the boat's
  SignalK, which may sound alarms on the MFD/plotter. **Tell the crew before
  testing**, and prefer the destructive notification tests (Phase 5) on a
  **second, isolated test instance** (different ports, `VISION_MODE=cpu` with a
  recorded clip) so the live helm display isn't spammed.
- **Never stage a real man-overboard.** Use a fender/mannequin, a person safely
  on a dock at close range with the crew informed, or a recorded video clip.
- I will not change thresholds or restart the live service without confirming
  with the skipper first.

### 0.3 Set convenience variables
```bash
export NANO=http://127.0.0.1:7000          # vision container
export SK=http://127.0.0.1:3000            # SignalK server
export OUT=/tmp/vision-verify && mkdir -p $OUT
```

---

## 1. Environment discovery

```bash
docker ps                                   # find vision-service + signalk containers; STATUS shows (healthy)/(unhealthy)
cat /etc/nv_tegra_release                    # L4T / JetPack version
sudo nvpmodel -q                             # power mode (Orin: MAXN/"Super"; Xavier NX: 20W 6CORE)
sudo jetson_clocks --show | head             # clocks pinned?
tegrastats --interval 1000 | head -n 3       # baseline GPU/CPU/EMC/temp/power
```
**PASS:** containers running and `(healthy)` in `docker ps` (the image ships a
`HEALTHCHECK` that polls `/health`; `(unhealthy)` means unreachable or
`status:"degraded"` — go to 2.1. Allow the start-period to elapse first, as the
first start may build the TensorRT engine); power mode is the high-performance
one (else `sudo nvpmodel -m 0 && sudo jetson_clocks` on an Orin Nano,
`sudo nvpmodel -m 8 && sudo jetson_clocks` on a Xavier NX). Record the board and
JetPack version for the report — the DeepStream backend runs on both JetPack 6
(Orin) and JetPack 5 (Xavier); see
[Hardware targets](jetson-deepstream.md#hardware-targets).

---

## 2. Vision container

### 2.1 Health & backend
```bash
curl -s $NANO/health | jq
```
**PASS:** `status:"ok"`, both cameras listed, `camera_errors:{}`, an
`active_camera`, and `mode`/`backend` matching the deployment you actually
started (in particular, NOT `mock`):

| Deployment | compose file | expected `mode` | expected `backend` |
|---|---|---|---|
| Orin Nano Super, DeepStream | `docker-compose.deepstream.yml` | `deepstream` | `deepstream` |
| Xavier NX, DeepStream | `docker-compose.deepstream.xavier.yml` | `deepstream` | `deepstream` |
| Jetson, Ultralytics/TensorRT | `docker-compose.jetson.yml` | `jetson` | `tensorrt` |

**FAIL → `camera_errors` shows `detector unavailable (init failed)` for every
camera:** no detector loaded (`backend` still reads the configured one), and
`docker logs` shows `detector init failed: …`. On `jetson` deployments the
engine is missing (`models/yolo11n.engine`, or the file `VISION_MODEL_ENGINE`
names) or its classes do not match `detector.model` / `VISION_DETECTOR_MODEL`:
rebuild it with `scripts/export_engine.py` on the Jetson, or fix the pair, then
restart. This is not a camera fault: don't debug it as 2.2.
**FAIL → no response at all (`deepstream` deployments):** on a first start
nvinfer is still building the TensorRT engine and the HTTP server has not opened
yet — this can take ~20 min on a Xavier NX. `docker logs` shows
`Trying to create engine from model files`; wait for it rather than restarting,
or the build starts over. See
[DeepStream GPU pipeline](jetson-deepstream.md#ram).
**FAIL → camera_errors non-empty (other errors):** go to 2.2 debug.

### 2.2 Cameras & ingestion
```bash
curl -s $NANO/cameras
for c in forward aft; do curl -s $NANO/snapshot/$c -o $OUT/snap_$c.jpg; done
ls -l $OUT/*.jpg
```
I will then **send the snapshots to the skipper** (SendUserFile) for a visual
sanity check (right scene, right camera, focused, horizon roughly level).
**PASS:** a non-trivial JPEG (>5 KB) for each camera and the skipper confirms the
view. **[NEEDS YOU]** confirm forward/aft aren't swapped.
**FAIL:** RTSP/GStreamer issue — check the URL, try `VISION_MODE=cpu` (software decode)
to isolate HW-decode vs connectivity; see `docs/jetson-setup.md` troubleshooting.

### 2.3 Inference performance
```bash
# watch a few seconds of events and read backend/latency/seq
curl -s "$NANO/events/recent?n=5" | jq '.[] | {cam:.camera, seq:.frame_seq, backend:.inference.backend, ms:.inference.latency_ms, n:(.targets|length)}'
# in parallel, sample the GPU/thermals
timeout 20 tegrastats --interval 1000 | tee $OUT/tegrastats.log
```
**PASS:** `frame_seq` advancing for both cameras; a usable rate per camera; no
thermal throttling in `tegrastats` (watch the temps and the `... GR3D_FREQ`
load). Record measured FPS and peak temp. The rate check depends on the backend:
- `jetson` (YOLO11n, TensorRT): `latency_ms` consistent with ≈ 15–20 FPS per
  camera (with two cameras the context loop prioritises one).
- `deepstream` (archipelago YOLO11s at 768 by default): `latency_ms` is not the
  inference cost there. Count events per camera per second as in
  [v12's README, "Check it keeps up"](../training/archipelago_models/v12/README.md#check-it-keeps-up).
  About 6/s per camera on an Orin Nano Super is normal, the same as `coco`;
  `server.target_fps` (12) is a cap, not the expected rate.

### 2.4 Detection sanity
```bash
curl -s "$NANO/events/recent?n=1" | jq '.[0].targets[] | {label, confidence, bbox}'
```
**PASS:** labels are sensible for what the cameras see. **Note the model:** read
`model` from `/health`. With `archipelago` (DeepStream and CPU default) vessels
come as `boat` / `sailboat` / `ship`, never `vessel`, and `buoy` is expected.
With stock COCO (`jetson` default) only `person`/`vessel` are reliable and
absence of `buoy` is expected — flag this, don't fail on it.

### 2.5 Geometry sign & calibration state
```bash
curl -s "$NANO/events/recent?n=1" | jq '.[0] | {horizon_y, calibration_status, targets:[.targets[]|{label, brg:.geometry.relative_bearing_deg, rng:.geometry.range_m, method:.geometry.range_method, rconf:.geometry.range_confidence}]}'
```
**PASS:** an object visually on the **right** of the forward frame reports a
**positive** `relative_bearing_deg` (starboard); `calibration_status:"ok"` if
`horizon_y` is set. **[NEEDS YOU]** confirm bearing sign against the live view.
If `uncalibrated`/range mostly null → Phase 7.

---

## 3. SignalK plugin

### 3.1 Plugin connected
- Check the plugin status in the SignalK admin UI (or server log) — it should
  read `N targets, X fps, active=...` and not be stuck reconnecting.
```bash
curl -s "$SK/signalk/v1/api/vessels/self/vision/system" | jq
```
**PASS:** `inferenceFps`, `backend`, `activeCamera`, `horizonY` present →
the plugin's WS consumer is receiving container events.
**FAIL:** check the plugin's `containerUrl` points at `$NANO`; check reachability
from the SignalK host to the container.

### 3.2 camera targets, vision.* tree & metadata
```bash
# camera sensor targets — needs "Publish targets to the chart" on:
curl -s "$SK/signalk/v1/api/targets" | jq '[keys[]|select(test("^camera:visionai-"))]'
curl -s "$SK/signalk/v1/api/vessels/self/vision/fusion" | jq
# metadata on the fps path (units only — no zones, by design):
curl -s "$SK/signalk/v1/api/vessels/self/vision/system/inferenceFps/meta" | jq
```
**PASS:** `targets.camera:visionai-<camera>-<id>` appear (with `navigation.position`
+ `VIS-…` name) while targets are in view, Freeboard-SK draws each as a camera
target (orange ring), and with Target Fusion installed a boat AIS also reports
gets a `sameAs` link and is drawn once; `vision.fusion.darkTargetCount`/
`aisCorrelatedCount` present; `inferenceFps` meta carries `units:"Hz"`.

### 3.3 Live delta stream
```bash
# stream self deltas for ~15s and grep the vision/notification paths
{
  printf '{"context":"vessels.self","subscribe":[{"path":"vision.*"},{"path":"notifications.*"}]}\n'
  sleep 15
} | timeout 20 websocat "$SK/signalk/v1/stream?subscribe=none" 2>/dev/null \
  | tee "$OUT/sk-deltas.log" | head -40
```
(If `websocat` is unavailable I'll use a short Node/Python WS client instead.)
**PASS:** live `vision.fusion.*` / `vision.system.*` deltas arrive at roughly the
processing cadence. Camera-target position updates arrive on their own
`targets.camera:visionai-*` contexts (subscribe with `"context":"targets.*"`), one
per new sighting, not on every processing cycle.

### 3.4 Plugin REST proxy (same-origin, behind SignalK auth)
```bash
curl -s "$SK/plugins/signalk-vision-ai/targets" | jq '{own:.ownShip, system:.system, n:(.targets|length)}'
curl -s "$SK/plugins/signalk-vision-ai/config" | jq          # MUST show no RTSP creds
curl -s "$SK/plugins/signalk-vision-ai/snapshot/forward" -o $OUT/sk_proxy_forward.jpg && ls -l $OUT/sk_proxy_forward.jpg
```
**PASS:** `/targets` returns own-ship + enriched targets; `/config` (answered
by Signal K itself with the plugin's stored settings, which shadow the
plugin's own route) holds no camera URLs, and its `containerUrl` no
`user:pass@`; the proxied snapshot is a valid JPEG. Also check the container's own config:
`curl -s $NANO/config | jq '.cameras[].url'` shows `***redacted***`.

---

## 4. End-to-end enrichment & fusion (the high-value ground-truth checks)

### 4.1 Own-ship nav present (prerequisite)
```bash
for p in navigation/position navigation/headingTrue navigation/speedOverGround navigation/courseOverGroundTrue; do
  echo -n "$p = "; curl -s "$SK/signalk/v1/api/vessels/self/$p" | jq -c '.value'
done
```
**PASS:** position + `headingTrue` at minimum. Only `navigation.headingTrue` is
used — a magnetic heading is **not** converted (compass deviation is unknown; on
Arabella the fluxgate plus variation read 33° off the GNSS true heading) and COG
is never substituted. Without a true heading the camera targets'
`navigation.position` will be null (not published) and 4.2–4.4 can't run — fix
the nav source first.

### 4.2 True-bearing check **[NEEDS YOU]**
Pick a target visible in the camera and by eye/compass. Read its camera
target's `navigation.position` (`targets.camera:visionai-<cam>-<id>`, named
`VIS-<cam>-<overlay number>`) and compare
the bearing from own-ship to that fix against the hand-compass bearing.
**PASS:** within a few degrees once calibrated.

### 4.3 AIS cross-check (best quantitative validation)
When a **real AIS vessel** is within camera view, compare the vision estimate to
the AIS ground truth:
```bash
# list AIS contacts with bearing/range as SignalK sees them, and the vision targets
curl -s "$SK/plugins/signalk-vision-ai/targets" | jq '.targets[] | select(.aisCorrelated==true) | {id:.key, mmsi:.aisMmsi, visBrgDeg:(.bearingTrue*57.2958), visRngM:.geometry.range_m, cpa, tcpa}'
```
Then for each `aisMmsi`, read the AIS contact's actual position from SignalK and
compute true bearing/range from own position (I'll do this math) and diff.
**PASS:** a vessel in view shows `aisCorrelated:true` with the right MMSI, and
vision bearing matches AIS within a few degrees; range within the coarse
monocular tolerance. This validates geometry **and** fusion together.

### 4.4 Dark-target check **[NEEDS YOU]**
With a small craft in view that is **not** transmitting AIS (and within
`darkTargetRangeM`): **PASS:** `aisCorrelated:false` and a
`notifications.vision.darkTarget.*` alert appears; it **clears** when the craft
leaves range/view.

### 4.5 CPA/TCPA sanity
For a moving correlated target, check `cpa`/`tcpa` signs and magnitudes are
physical (closing target → positive `tcpa`, decreasing range; diverging →
`threatLevel:"none"`). Cross-check against the MFD's own CPA if available.

---

## 5. Notifications ⚠️ (real alarms — see 0.2)

Prefer a **second isolated instance** for these:
```bash
# example: a throwaway CPU instance replaying a clip, on a spare port, from a
# checkout (the cpu mode needs the torch requirements and models/archipelago.pt,
# which is committed)
cd vision-service
pip install -c constraints.txt -r requirements-cpu.txt
VISION_MODE=cpu VISION_MOCK_SOURCE=/path/clip.mp4 VISION_PORT=8001 \
  python -m uvicorn app.main:app --port 8001
```
- **MOB:** trigger safely (fender/mannequin/clip). **PASS:** `notifications.mob`
  = `emergency` with the position in the message when it is known (otherwise
  the true bearing); it persists through brief dropouts
  (60 s hold) and clears afterwards.
- **Collision:** with a closing target crossing the TCPA/CPA thresholds, expect
  `notifications.navigation.closestApproach.visionai*` `warn`→`alarm`; **PASS:**
  it fires, Freeboard-SK draws the ring and the course lines to the closest
  approach, and it later clears (`value:null`) when the risk passes.
- **One alarm per boat:** with the Collision Alerts plugin enabled and
  "Publish targets to the chart" on, the same encounter shows one alarm at a
  time: Collision Alerts' (`…closestApproach.camera:visionai-*` or the AIS
  vessel's id) once it raises one, vision-ai's (`…closestApproach.visionai*`)
  only while Collision Alerts has none for that boat. A boat both cameras see, or that AIS also
  reports, raises one alarm and no dark-target alert alongside it.
```bash
curl -s "$SK/signalk/v1/api/vessels/self/notifications" | jq
```

---

## 6. Captain webapp
Open `${SK}/signalk-vision-ai/` in a browser (or I fetch the proxied MJPEG/
snapshot and send a frame to the skipper). **PASS:** annotated stream renders,
the target list matches `/targets`, own-ship line shows live nav, threat colours
and the camera switch work.

---

## 7. Calibration loop **[NEEDS YOU for measurements]**
When 2.5 / 4.2 show bearing or range error:
1. Collect per-camera **HFOV** (datasheet), **height_m** (measure), **yaw
   offset**, and **horizon_y** (read the pixel row of the horizon from a Phase
   2.2 snapshot with the boat level).
2. I set them in `config/<mode>.yaml` (`cameras[]`; `config/deepstream.yaml`
   on DeepStream, `config/jetson.yaml` on TensorRT), restart the container, and
   re-run **4.3 (AIS cross-check)** to measure the new error.
3. Iterate to minimise bearing/range error; then tune detection/alert thresholds
   from observed false-positives/negatives: `minConfidence`,
   `darkTargetRangeM`, `correlationBearingDeg`/`correlationRangeFrac`,
   `collisionTcpaS`/`collisionCpaM`, `mobMinConfidence`/`mobPersistFrames`
   (plugin config). Background and formulas: `docs/geometry.md`.

---

## 8. Soak & resilience
```bash
timeout 600 tegrastats --interval 2000 | tee $OUT/soak-tegrastats.log   # 10 min
```
- Watch for thermal throttling, memory growth, and FPS decay over time.
- **Recovery test [NEEDS YOU]:** briefly disconnect one camera → `/health`
  should show that camera in `camera_errors` and the other keep running; on
  reconnect it should recover without a restart.

---

## 9. Troubleshooting quick map

| Symptom | Check | Likely fix |
|---------|-------|-----------|
| `camera_errors` = `detector unavailable (init failed)` | `docker logs` (`detector init failed: …`), engine path / `VISION_MODEL_ENGINE`, model/engine pair | build `.engine` with `scripts/export_engine.py`, or fix the pair; restart |
| `camera_errors` set (other errors) | RTSP URL, GStreamer | verify URL; test `VISION_MODE=cpu`; check L4T multimedia/`nvv4l2decoder` |
| `vision.system.*` absent in SignalK | plugin `containerUrl`, reachability | fix URL; confirm WS connects |
| `notifications.vision.containerDown` | container reachable on `containerUrl`? | container crashed/stopped or wrong URL — `docker ps` (look for non-`(healthy)`), restart it |
| `notifications.vision.containerDegraded` | message detail (camera vs pipeline) | camera stall → 2.2; repeated `pipeline restarted Nx` → see `jetson-deepstream.md` (deepstream backend's auto-recovery) |
| container `(unhealthy)` in `docker ps` | `curl $NANO/health` | maps to `status:"degraded"`/unreachable — same as the two rows above |
| `bearingTrue`/`position` null | own-ship heading/position | fix nav source; see 4.1 |
| range mostly null / wild | `horizon_y`, `calibration_status` | calibrate (Phase 7) |
| low FPS / hot | `nvpmodel`, both cameras full-rate | set MAXN+`jetson_clocks`; rely on context-camera prioritisation; on DeepStream set `VISION_DETECTOR_MODEL=coco` in `.env` and run `VISION_DETECTOR_MODEL=coco docker compose -f <file> up -d`, or v12's 640 export on a Xavier |
| RTSP creds visible in `/config` | should be redacted | regression — check `rest.get_config` |

---

## 10. Output of this runbook
At the end I produce a **verification report**: PASS/FAIL per phase, measured
numbers (FPS, latency, temps, bearing/range error vs AIS), the saved annotated
snapshots, and a list of recommended config/calibration changes — with anything
still requiring a sea trial called out separately. I will **not** declare the
system field-ready on my own; that needs the skipper's sea-trial sign-off.
