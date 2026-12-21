# Detection event contract

The vision container emits one `DetectionEvent` per processed frame, per camera,
over the WebSocket at `ws://<container>/ws/events`.

**The authoritative definition is `vision-service/app/schemas.py`** (Pydantic).
The JSON Schema the plugin validates against
(`signalk-plugin/schema/detection-event.schema.json`) is generated from it:

```bash
cd vision-service && python scripts/export_schema.py
```

A CI step / the plugin's `EventStream` validates every inbound event against
that schema, so the two sides cannot silently drift.

## Shape

```jsonc
{
  "schema_version": "1.0",
  "camera": "forward",                 // configured camera name (default forward / aft)
  "timestamp": "2026-05-29T12:00:00.123Z",
  "frame_seq": 48213,
  "frame_size": { "w": 1280, "h": 720 },  // processed-frame px (bbox/horizon_y space)
  "horizon_y": 324,                    // px row of the horizon at x = w/2; null if uncalibrated
  "horizon_slope": 0.0,                // rows per column (+ve = lower on the right); heel
  "attitude_compensated": false,       // true => IMU pitch/roll applied to the horizon
  "inference": { "backend": "mock", "latency_ms": 4.2 },  // see backend values below
  "calibration_status": "ok",          // ok | uncalibrated | auto
  "targets": [
    {
      "track_id": 17,                  // 2-digit display id, 10..99 (recycled); null if untracked
      "stable_id": 4,                  // per-session serial, never recycled; null if untracked
      "label": "vessel",               // canonical marine label; depends on the model
      "coco_class": 8,                 // COCO id; a synthetic id (81+) for non-COCO classes
      "confidence": 0.88,
      "bbox": { "x": 980, "y": 360, "w": 120, "h": 46 },  // px, top-left origin
      "is_person_in_water": false,     // container-side MOB candidate rule
      "geometry": {
        "relative_bearing_deg": 3.2,   // from the bow, clockwise, incl. mount offset (aft ≈ 135–225)
        "range_m": 412.0,              // null if not estimable
        "range_method": "horizon",     // horizon | known_size | null
        "range_confidence": 0.6        // 0..1; plugin gates georeferencing on this
      },
      "pixel_velocity": { "vx": -2.1, "vy": 0.3 },  // px/frame
      "first_seen": null,              // reserved; currently always null
      "age_frames": 35,
      "coasting": false                // true => box is extrapolated, not freshly detected
    }
  ]
}
```

## Field notes

- **`inference.backend`** is one of `mock`, `torch-cpu`, `torch-cuda`, `tensorrt`,
  or `deepstream` (the GPU NVMM pipeline). All emit this same schema.
- **`frame_size`** is the resolution everything else (bbox, `horizon_y`) is
  expressed in — the processed frame, not necessarily the raw sensor. For the
  `deepstream` backend this is `nvstreammux`'s output (`detector.mux_width` ×
  `mux_height`), and inference runs at `imgsz` independently of it.
- **`horizon_y` / `horizon_slope` / `attitude_compensated`** — the horizon is a
  line: row `horizon_y` at the centre column, tilting by `horizon_slope` pixel
  rows per column. Without IMU compensation it is the calibrated (or
  auto-detected) row and the slope is `0`. With it (the plugin forwards SignalK
  `navigation.attitude`, see [geometry.md](geometry.md#imu-horizon-compensation))
  the row follows trim/squat and the slope follows heel, and every
  `horizon`-method range was measured against that line at the target's own
  column. Both new fields are additive and optional for consumers: an older
  container omits them, an older plugin ignores them.
- **`relative_bearing_deg`** already includes the camera's mounting offset
  (forward = 0°, aft = 180°), so the plugin only adds own heading.
- **`range_method`** says how the range was found (`horizon` or `known_size`).
  The plugin does not use it: only `range_confidence` gates whether a target is
  georeferenced at all (`minRangeConfidence`, 0.3 by default). A `horizon`
  range scores 1.5 × its depression below the horizon as a fraction of the
  image height, so it passes that gate only close in (about 10 m on a typical
  mount); a `known_size` range always scores 0.4. See
  [geometry.md](geometry.md#range-by-horizon-depression-preferred).
- **`track_id`** is a compact, human-readable **display** id in the range
  **10–99**, stable while an object is tracked and `null` for untracked
  detections. The backend trackers (ByteTrack / NvDCF) hand out ever-growing
  raw ids; the container remaps each to a 2-digit number (per camera stream)
  in `app/detector/tracker.py`. Allocation is lowest-free-first (numbers stay
  small and familiar) and a freed number is **quarantined** before reuse, so
  an id that just left one vessel cannot reappear on another moments later —
  but over a long session a recycled number CAN legitimately name a different
  vessel. Note the range is per camera, so `forward` and `aft` may both show
  e.g. `30` for different objects. The id also survives the detector
  re-acquiring the same vessel with a different box extent (hull only vs
  hull + mast): a new raw track whose box stands on the **waterline
  footprint** (aligned bottom edge, overlapping horizontal extent) of a
  recently seen same-label track is re-identified as that track and keeps its
  id (`detector.reid*` settings; `person` is exempt so two nearby MOB targets
  are never fused).
- **`stable_id`** is a per-camera, per-session serial: monotonically
  increasing and **never recycled**, so it names one physical target for the
  whole session — this is the field downstream identity should key on (the
  SignalK plugin derives its chart target contexts from it, falling back to
  `track_id` for events from an older container). `null` for untracked
  detections. `track_id` remains the number shown on the video overlay.
- **`is_person_in_water`** is decided in the container (person whose waterline is
  below the horizon) so MOB latency is one frame, not a round-trip.
- **`coasting`** (default `false`) is `true` when the track stabilizer is
  *extrapolating* this box across a short detector dropout — last known box
  advanced by its `pixel_velocity` — rather than reporting a fresh detection this
  frame. Safety-relevant: a coasting target has not been re-confirmed by the
  detector, so its position is a prediction (it grows less reliable the longer it
  coasts) and a coasting box does not, on its own, prove the object is still there.
  The plugin still surfaces it (it keeps a track stable across blinks), but treat
  a long-coasting target with appropriate caution.
- Labels are canonical marine terms from `app/detector/classmap.py`,
  independent of the underlying model's class ids, but which ones arrive
  depends on `detector.model`: COCO gives `person`, `vessel`, …; the default
  `archipelago` model gives vessels as subtypes (`boat`, `sailboat`, `ship`;
  others may give `speedboat`, `warship`), never a literal `vessel`. Treat
  `vessel` and every subtype in `classmap.VESSEL_SUBTYPES` as a vessel, as the
  plugin (0.2.0 and newer) does.
