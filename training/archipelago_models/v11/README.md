# archipelago v11: the model to use (YOLO11s)

v11 is the only trial that matches or beats both the `coco` model and v1 in all
12 measured areas. It replaces v10. It is not selected by default:
`detector.model` stays `coco` until you set `VISION_DETECTOR_MODEL=archipelago`.

**It is a YOLO11s, about three times the GPU work of `coco` or v10 per frame.**
On the boat's Xavier NX, run it at 640 with `archipelago_640.onnx` and the steps
[below](#on-the-boat-xavier-nx-at-640). Check it keeps up, and confirm it on the
water with the
[onboard verification](../../../docs/onboard-verification.md) runbook.

An alternative, [v12](../v12/README.md), has the same size and cost. It finds
more people and boats, with fewer false people, but is slightly behind v11 on
buoys and on LaRS swimmers.

| File | Where | sha256 |
|---|---|---|
| `archipelago.onnx` (input 768) | `vision-service/deepstream/` | `6c10deed73fd2014883175652f52be20e3f2e15126aff1cb39e5c7493dbb70f3` |
| `archipelago_640.onnx` (input 640) | here | `5c9373b89df5ed25f3138e3719defa10a69a8d822d34f6a951f92c5c113b6925` |
| `archipelago.pt` | `vision-service/models/` | `6700c19a4b4262eeea03c4b56ab86d7426cf60b148924f58a7e587c44cc22cc4` |

Both ONNX files come from the same weights, through the same export
(`export --imgsz 768` or `640`). Each passed the export's numeric check against
the stock ONNX.

## How it was trained

It uses v10's data and settings, with YOLO11s as the starting point instead of
YOLO11n. The data is the default recipe with 8,000 COCO pictures with people
instead of 4,000. It was trained with SGD at learning rate 0.002, nothing
frozen.

```bash
python3 training/train_archipelago.py all --abo ~/Downloads/ABOships-PLUS.zip --device 0 \
    --abo-split published --reselect --person-images 8000 --optimizer SGD --lr0 0.002 --model yolo11s.pt
```

The ABOships teacher was v1's, trained with the defaults. The run used
AutoBatch on a 6 GB RTX 2060 (batch 10) and early stopping. It stopped at epoch
92; the best epoch was 52. Three GPU faults were resumed from `last.pt`.

## Evaluation (test split, 1,555 images, imgsz 768, conf 0.35)

The test images are v1's: the training data does not overlap them. The ABOships-PLUS split is the published one,
which is not video-disjoint: neighbouring frames of one video can be in both
train and test, so the ABOships rows are somewhat optimistic.

To reproduce these numbers, prepare with `--abo-split published` (as in the
command above). New datasets split ABOships-PLUS by recording day by default;
scores on that split are not comparable with these.

| Row | Model | ap50 | recall | precision | small_recall | type_acc |
|---|---|---|---|---|---|---|
| **coco/person** | coco (yolo11n) | 0.801 | 0.653 | **0.897** | 0.321 | |
| **coco/person** | archipelago v1 | 0.736 | 0.612 | 0.830 | 0.298 | |
| **coco/person** | archipelago v10 | 0.781 | 0.673 | 0.842 | 0.372 | |
| **coco/person** | **archipelago v11** | **0.824** | **0.741** | 0.825 | **0.514** | |
| abo/vessel | coco (yolo11n) | 0.245 | 0.251 | 0.361 | 0.123 | |
| abo/vessel | archipelago v1 | 0.763 | 0.729 | 0.733 | 0.572 | 0.957 |
| abo/vessel | archipelago v10 | 0.759 | 0.723 | **0.735** | 0.538 | 0.959 |
| abo/vessel | **archipelago v11** | **0.772** | **0.771** | 0.716 | **0.619** | **0.961** |
| abo/buoy | coco (yolo11n) | 0.000 | 0.000 | | 0.000 | |
| abo/buoy | archipelago v1 | 0.729 | 0.620 | **0.774** | 0.563 | |
| abo/buoy | archipelago v10 | 0.723 | 0.666 | 0.769 | 0.620 | |
| abo/buoy | **archipelago v11** | **0.745** | **0.687** | 0.754 | **0.642** | |
| coco/vessel | coco (yolo11n) | 0.425 | 0.255 | **0.720** | 0.080 | |
| coco/vessel | archipelago v1 | 0.417 | 0.326 | 0.719 | 0.140 | |
| coco/vessel | archipelago v10 | 0.467 | 0.376 | 0.716 | 0.140 | |
| coco/vessel | **archipelago v11** | **0.499** | **0.418** | 0.711 | **0.180** | |

Person precision is below `coco`'s (0.825 against 0.897). At conf 0.35, v11
raises somewhat more false person detections than `coco`, while finding many
more of the real ones.

### LaRS (new to all the models)

LaRS is a water-level dataset from Slovenian lakes, rivers and coast. None of
these models was trained on it. Its licence does not allow sharing its
annotations or metadata, so only recall at imgsz 768 is given here, not the
report.

| LaRS recall | coco (yolo11n) | archipelago v1 | archipelago v10 | archipelago v11 |
|---|---|---|---|---|
| Swimmers | 0.232 | 0.197 | 0.291 | **0.345** |
| Vessels | 0.252 | 0.278 | 0.310 | **0.328** |
| Buoys | 0.000 | 0.001 | **0.011** | 0.006 |

### At 640 px, with forward-watch

The values are recall, with small-object recall in brackets.

| Row | coco (yolo11n) | archipelago v10 | archipelago v11 | forward-watch (yolov8n) |
|---|---|---|---|---|
| coco/person | 0.620 (0.264) | 0.637 (0.312) | **0.712** (0.446) | 0.000: no person class |
| abo/vessel | 0.216 (0.077) | 0.700 (0.489) | **0.757** (0.569) | 0.110 (0.009) |
| abo/buoy | 0.000 | 0.655 (0.609) | **0.658** (0.606) | 0.000 |
| coco/vessel | 0.255 (0.040) | 0.333 (0.080) | **0.411** (0.120) | 0.170 (0.020) |

v1's 640 values are in `evaluation_test_640_4models.json`.

## On the boat (Xavier NX, at 640)

The published images never contain the archipelago model: it is copied into the
deepstream volume by hand, as below. The steps are written for the Xavier NX
(JetPack 5); on an Orin (JetPack 6, e.g. an Orin Nano Super) use
`docker-compose.deepstream.yml` instead of `docker-compose.deepstream-xavier.yml`.

**First upgrade the Signal K plugin** to 0.2.0 or newer (the release of the
container or newer). The model reports vessels as `boat`, `sailboat` and
`ship`; a plugin older than 0.2.0
with its default object types (person, vessel, buoy) drops them all before
collision and dark-target alerting, while the video overlay still shows them.
See [Use it](../../../docs/training-archipelago.md#use-it).

Copy `archipelago_640.onnx` to the folder on the boat that holds
`docker-compose.deepstream-xavier.yml` and `.env`. Then run:

```bash
C="docker compose -f docker-compose.deepstream-xavier.yml"
sha256sum archipelago_640.onnx   # must match the table above

# 1. Run inference at 640. detector.imgsz has no env override, so mount a config folder.
$C cp vision-service:/opt/vision-service/config ./config
sed -i 's/^  imgsz: 768$/  imgsz: 640/' config/deepstream.yaml
grep -n '^  imgsz:' config/deepstream.yaml     # expect: imgsz: 640
#    In docker-compose.deepstream-xavier.yml, uncomment:
#      - ./config:/opt/vision-service/config:ro

# 2. Stop the service (never change an ONNX while it runs), then put the model in
#    the deepstream volume as archipelago.onnx. Remove only the old archipelago
#    engines: they are named archipelago.onnx_b2_gpu0_fp16.engine.
$C stop vision-service
$C run --rm --no-deps --entrypoint sh vision-service -c \
  'rm -f /opt/vision-service/deepstream/archipelago.onnx_b*'
$C cp archipelago_640.onnx vision-service:/opt/vision-service/deepstream/archipelago.onnx

# 3. Select it and start it again.
grep -q '^VISION_DETECTOR_MODEL=' .env \
  && sed -i 's/^VISION_DETECTOR_MODEL=.*/VISION_DETECTOR_MODEL=archipelago/' .env \
  || echo 'VISION_DETECTOR_MODEL=archipelago' >> .env
$C up -d
$C logs -f vision-service       # the first start builds the TensorRT engine (minutes)
```

Once it runs, put a boat in view and find that boat in the plugin's target
list (the Vision-AI webapp, or `GET /plugins/signalk-vision-ai/targets`). A
working overlay does not show that vessel alerts work, and neither does
`vision.<camera>.targetCount`: it counts every target, a buoy too.

### Check it keeps up

The config's `server.target_fps` is 12 per camera, with two cameras in one
batch. Each batch therefore has about 83 ms.

- **Status:** `curl -s localhost:7000/health` should show `"status": "ok"`,
  `"model": "archipelago"` and `pipeline_restarts: 0`.
- **Events per second:** the container emits one event per processed frame
  per camera. Count them over the last few seconds (`inference.latency_ms` is
  no guide here: on DeepStream it is not the inference cost):

  ```bash
  curl -s 'localhost:7000/events/recent?n=200' | python3 -c "import json,sys,time; from datetime import datetime as d; e=json.load(sys.stdin); now=time.time(); t=lambda x: d.fromisoformat(x['timestamp'].replace('Z','+00:00')).timestamp(); print({c: round(sum(1 for x in e if x['camera']==c and t(x)>now-5)/5,1) or 'STALE' for c in {x['camera'] for x in e}})"
  ```

  It counts only the last 5 s of wall-clock time, so a camera that has stopped
  shows `STALE` rather than its old rate. Each camera should come close to `server.target_fps` (12 here; 6–12/s
  depending on the setting). Clearly fewer means it is not keeping up.
- **GPU load:** `tegrastats` shows GPU load as `GR3D_FREQ`. Pinned at ~99% means
  it is not keeping up.
- **The picture:** on the MJPEG view (`/stream/forward.mjpg`), the overlay
  should move smoothly, not jerk.

If it falls short, roll back. v10 (YOLO11n) is the fallback: it costs the same
GPU as `coco`. Its ONNX is in git history at commit `9812f57`.

### Roll back

1. Remove `VISION_DETECTOR_MODEL=archipelago` from `.env`. That goes back to
   coco.
2. Re-comment the `./config` mount line, or set `imgsz` back to 768.
3. Run `$C up -d`.

The coco model's 768 engine is still in the volume.

**After an image update:** the container refreshes the volume from the new
image and removes the old engines. The image contains no `archipelago.onnx`, so
your copy stays; the first start builds its engine again (minutes).

## The trials that led here

Each model was scored in 12 areas. Eight come from the test split at 768:

- recall and AP50 for COCO people;
- recall and AP50 for ABOships vessels, plus small ABOships vessels;
- recall and AP50 for ABOships buoys;
- recall and AP50 for COCO vessels.

The other four are LaRS swimmers, vessels and buoys. An area counts as "ok"
when the model is within 0.01 of the better of `coco` and v1 there.

| Model | Data | Training | Person recall | Person AP50 | ABO vessels | ABO small vessels | LaRS swimmers | Areas ok |
|---|---|---|---|---|---|---|---|---|
| v1 | recipe | defaults | 0.612 | 0.736 | 0.729 | 0.572 | 0.197 | |
| v2 | 8,000 people | defaults | 0.610 | 0.763 | 0.671 | 0.478 | 0.199 | |
| v4 | water-scene people, SeaDronesSee | defaults | 0.532 | 0.674 | 0.710 | 0.533 | 0.186 | 4/12 |
| v6 | recipe | SGD 0.002, freeze 10 | 0.671 | 0.757 | 0.668 | 0.451 | 0.237 | 7/12 |
| v7 | recipe | as v6, plus distil from yolo11s | 0.671 | 0.773 | 0.606 | 0.364 | 0.210 | 6/12 |
| v8 | 8,000 people | SGD 0.002, freeze 10 | 0.684 | 0.775 | 0.671 | 0.454 | 0.261 | 7/12 |
| v9 | 8,000 people | SGD 0.002, freeze 5 | 0.684 | 0.783 | 0.705 | 0.498 | 0.264 | 8/12 |
| v10 | 8,000 people | SGD 0.002 | 0.673 | 0.781 | 0.723 | 0.538 | 0.291 | 10/12 |
| **v11** | 8,000 people | SGD 0.002, **YOLO11s** | 0.741 | 0.824 | 0.771 | 0.619 | **0.345** | 12/12 |
| v12 | 16,000 people | SGD 0.002, YOLO11s | **0.766** | **0.841** | **0.777** | **0.638** | 0.326 | 12/12 |

Some trials are not listed. v3 added LaRS to training, so it stays private
under LaRS's licence. v5 was skipped.

What the trials show:

- **The gentle learning rate brought people back.** v2 and v10 use the same data
  and differ only in training.
- **Freezing layers cost small, distant boats.** With 10, 5 and 0 layers frozen,
  small ABOships vessel recall was 0.454, 0.498 and 0.538.
- **Distilling from yolo11s cost boats** without adding people (v7).
- **The nano model ran out of room.** v10 could not have both coco's people and
  v1's small boats. The larger YOLO11s has both.

## Files here

| File | What it is |
|---|---|
| `archipelago_640.onnx` | The DeepStream ONNX at 640, for the Xavier NX |
| `evaluation_test.json` | The full report at 768 for coco, v1 and v11 |
| `evaluation_test_640_4models.json` | The report at 640, with v1 and forward-watch |
| `harmonize_report.json` | What the teachers added and painted out (v10's data) |
| `results.csv` | The training curve |

## Licence

The weights are derived from Ultralytics YOLO11, so they are AGPL-3.0, unlike
the MIT code in this repository. They were trained on two datasets:

- **ABOships-PLUS** (CC BY 4.0): "ABOships-PLUS, Winsten, Iancu, Soloviev,
  Lilius, Åbo Akademi University, doi:10.5281/zenodo.10469672".
- **COCO**: annotations CC BY 4.0.
