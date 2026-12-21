# Vision container API

The HTTP/WebSocket interface exposed by the vision service (`vision-service/`).
It is a small control + introspection surface around three transports: a
**WebSocket** event stream, an **MJPEG** video stream, and a **REST** control
channel (the same split described in [architecture.md](architecture.md)).

- **Base URL** — `http://<container>:7000` (default port `7000`). On a boat the
  container usually binds to `127.0.0.1:7000` and the SignalK plugin reverse-
  proxies the streams and control behind SignalK's authentication
  (`/plugins/signalk-vision-ai/…`, see [the plugin README](../signalk-plugin/README.md)).
  Endpoints here are **unauthenticated** — don't expose the port to an untrusted
  network.
- **Units** — the container speaks its native units (**degrees**, **metres**,
  **pixels**). The plugin converts to SI at the boundary. See
  [event-schema.md](event-schema.md) and [geometry.md](geometry.md).
- **Source of truth** — request/response models live in
  `vision-service/app/schemas.py`; routes in `vision-service/app/api/`.

## REST endpoints

| Method & path | Purpose | Success | Errors |
|---|---|---|---|
| `GET /health` | Liveness + backend/camera state | `200` `HealthResponse` | — |
| `GET /config` | Effective settings (camera `url`s redacted; other fields as configured) | `200` settings object | — |
| `GET /cameras` | Configured camera names | `200` `["forward","aft"]` | — |
| `GET /events/recent?n=` | Last `n` detection events (`n` 1–1000, default 20) | `200` `DetectionEvent[]` | — |
| `POST /control` | Change runtime behaviour, no restart | `200` `{ "applied": { … } }` | `404` unknown camera: `confidence`, `max_targets` and `min_target_range_m` are already applied by then, whatever their order in the body; `mode_hint`, `labels` and `enabled` are not · `409` superseded client |
| `POST /attitude` | Boat pitch/roll for IMU horizon compensation | `200` `{ "ok": true }` | `422` out of range (±π/2 rad) |
| `GET /ptz` | Names of PTZ-capable cameras | `200` `{ "cameras": [...] }` | — |
| `POST /ptz/{camera}` | ONVIF pan/tilt/zoom | `200` `{ "ok": true, "action": … }` | `404` no PTZ · `400` bad action · `502` camera unreachable |
| `GET /snapshot/{camera}` | Latest annotated frame | `200` `image/jpeg` | `404` no frame yet |
| `GET /stream/{camera}.mjpg` | Annotated MJPEG stream | `200` `multipart/x-mixed-replace` | `404` unknown camera · `503` too many clients |

### `GET /health`

Polled by the Docker `HEALTHCHECK` and by the plugin. `status` is `"degraded"`
when any camera has an error or (DeepStream) the pipeline is actively
restarting, else `"ok"`.

```jsonc
{
  "status": "ok",                  // "ok" | "degraded"
  "mode": "jetson",                // run mode from config/env
  "backend": "tensorrt",           // mock | torch-cpu | torch-cuda | tensorrt | deepstream
  "cameras": ["forward", "aft"],
  "uptime_s": 1843.2,
  "active_camera": "forward",      // camera prioritised by context control; may be null
  "camera_errors": {},             // { "<camera>": "<last error>" } when a feed is failing
  "detection_enabled": true,       // master on/off (see POST /control `enabled`)
  "max_targets": 20,               // active per-frame detection cap
  "labels": ["buoy", "person", "vessel"],  // active label filter, sorted; null => all
  "model": "coco",                 // active detection model
  "model_labels": ["buoy", "person", "vessel"],  // labels this model can produce
  "pipeline_restarts": 0,          // DeepStream auto-restart count (0 on other backends)
  "pipeline_last_error": null,
  "attitude": {                    // last POST /attitude; null when none received
    "pitch_deg": 1.8,              // +ve bow up   — copy into horizon_ref_pitch_deg
    "roll_deg": -0.6,              // +ve list to starboard — horizon_ref_roll_deg
    "age_s": 0.12,
    "active": true                 // fresh enough to be applied (geometry.attitude_max_age_s)
  },
  "optical_flow": {                // NVIDIA OFA per camera (DeepStream); {} on other backends
    "forward": {
      "enabled": true,
      "state": "active",           // disabled | no_data | active | stale | error
      "active": true,
      "global_dx": 1.42,           // median image motion, px per frame interval
      "global_dy": -0.31,
      "vectors": 51840,            // vectors kept after filtering
      "confidence": 0.98,          // share of the frame's vectors kept
      "age_ms": 42,
      "error": null
    }
  }
}
```

On the DeepStream backend every configured camera always has an entry — `state`
is `"disabled"` when `detector.optical_flow` is off — so a consumer can tell a
switched-off feature from a backend that has no OFA path at all (those report
`{}`). `optical_flow` is a measurement only: it feeds no detection, geometry or
alert logic, and stale/absent flow does not degrade `status` unless
`detector.optical_flow_required` is set. See
[jetson-deepstream.md](jetson-deepstream.md#optical-flow-ofa).

### `POST /control`

Every field is optional; only those present are applied, and the response echoes
what actually took effect. The plugin owns these settings and pushes them so the
annotated overlay and the event stream always agree.

```jsonc
// request body (ControlRequest) — any subset:
{
  "active_camera": "aft",          // switch prioritised camera (404 if unknown)
  "confidence": 0.45,              // detection confidence floor, 0..1
  "max_targets": 20,              // per-frame cap, 1..300
  "min_target_range_m": 8,        // drop closer detections (person exempt); 0 disables
  "mode_hint": "docking",         // "underway" | "docking" | "anchored"
  "labels": ["person", "vessel"], // canonical labels to surface; [] => all (see below)
  "enabled": true,                 // master on/off: false releases cameras, stops inference
  "client_generation": 1757761234  // optional ordering token — see below
}

// response:
{ "applied": { "active_camera": "aft", "confidence": 0.45 } }
```

**`labels`** filters on canonical labels, with one expansion: `"vessel"` also
admits the vessel subtypes `boat`, `sailboat`, `ship`, `speedboat` and
`warship` (`classmap.VESSEL_SUBTYPES`), because some models (archipelago,
marine-surveillance) name vessels by subtype instead of emitting `"vessel"`.
Every other label, a subtype selected on its own included, matches exactly, so
`["ship"]` surfaces ships alone. `kayak` is not a vessel subtype. The response
and `/health` report the selection as sent, not its expansion. The same
expansion applies to `detector.classes` in the config.

**`client_generation`** identifies the client instance that composed the
request; the plugin stamps its own start time. A request whose token is older
than the one last seen is refused with `409` and **nothing is applied** — the
plugin is stopped and restarted whenever its settings are saved, and a request
composed before that restart can otherwise be delivered afterwards, landing
behind the new instance's push and quietly restoring the settings the operator
just changed. The field is optional and additive: a client that omits it is
applied as before, and omitting it never moves the fence.

The fence covers the seconds around a restart, so it expires once the client
goes quiet (the plugin re-pushes every 5 s, which keeps it fresh). That matters
on a boat computer with no battery-backed clock: after a reboot its plugin can
stamp a *lower* token than the container remembers from before, and an
unexpiring fence would refuse that plugin for the life of the container.

### `POST /attitude`

The boat's attitude for IMU horizon compensation, pushed by the plugin (when its
`enableAttitudeCompensation` is on) at ~5 Hz from SignalK `navigation.attitude`,
already low-pass filtered. SignalK units and signs: radians, pitch +ve = bow up,
roll +ve = list to starboard.

```jsonc
{ "pitch_rad": 0.031, "roll_rad": -0.105 }
```

The container applies the latest sample to every camera's horizon until it is
older than `geometry.attitude_max_age_s` (default 2 s, measured on the
container's own clock from receipt), then falls back to the uncompensated
horizon. It is a measurement, not a setting, so it is not behind the
`client_generation` fence: the newest sample wins. See
[geometry.md](geometry.md#imu-horizon-compensation).

### `POST /ptz/{camera}`

For ONVIF PTZ cameras only (those listed by `GET /ptz`). `move` uses normalised
velocities in `-1..1` (`+pan` = right, `+tilt` = up, `+zoom` = in).

```jsonc
{ "action": "move", "pan": 0.5, "tilt": 0.0, "zoom": 0.0 }  // action: move | stop | home
```

### `GET /snapshot/{camera}` · `GET /stream/{camera}.mjpg`

`snapshot` returns the single latest annotated JPEG. `stream` is a
`multipart/x-mixed-replace; boundary=frame` MJPEG feed; each frame is forwarded
as soon as the pipeline produces it (output rate tracks real production, and
nothing is re-sent), and a slow client can never stall inference.
Stream clients are capped (`server.max_stream_clients`); over the cap returns
`503`.

On the **CPU/Jetson backends** (`mock`, `cpu`, `jetson`), annotating and
JPEG-encoding is done **only while someone is watching** — a live stream client,
or for a few seconds after a `snapshot` — so a vessel underway with the video
closed spends that CPU on detection instead. A `snapshot` after an idle period
therefore waits briefly for the next frame rather than returning a stale one;
`404` means no frame arrived in that window (camera down, or detection
disabled). The **`deepstream` backend is not demand-gated**: its overlay
(`nvdsosd`) and JPEG encode (`nvjpegenc`) are elements inside the GStreamer
graph and run for every frame regardless of viewers — on that path the work is
on the GPU/NVJPG block rather than the CPU. Either way, detection, events and
the WebSocket stream are unaffected by whether anyone is watching the video.

## WebSocket — `GET /ws/events`

The primary output. On connect the client receives the recent buffered events
(late-join catch-up, last 20), then a live push of every new `DetectionEvent` as
frames are processed.

- **Query** — optional `?camera=<name>` restricts the stream to one camera.
- **Payload** — one `DetectionEvent` JSON per message. Its shape is the wire
  contract documented in [event-schema.md](event-schema.md).
- **Backpressure / limits** — subscribers are capped
  (`server.max_ws_clients`); over the cap the server closes with code `1013`
  ("try again later").

```bash
# stream forward-camera events with websocat
websocat "ws://localhost:7000/ws/events?camera=forward"
```

## Quick reference

```bash
curl -s localhost:7000/health | jq
curl -s localhost:7000/cameras | jq
curl -s "localhost:7000/events/recent?n=1" | jq '.[0].targets[].label'
curl -s -X POST localhost:7000/control -H 'content-type: application/json' \
  -d '{"active_camera":"aft","confidence":0.45}' | jq
curl -s localhost:7000/snapshot/forward -o forward.jpg
# open http://localhost:7000/stream/forward.mjpg in a browser
```

The plugin re-exposes the streams and control behind SignalK auth; the operator
runbook in [onboard-verification.md](onboard-verification.md) exercises these
endpoints end to end.
