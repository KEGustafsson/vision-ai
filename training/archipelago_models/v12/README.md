# archipelago v12: the model to use (YOLO11s)

v12 is the committed archipelago model: its files are the ones at
`vision-service/deepstream/archipelago.onnx` and
`vision-service/models/archipelago.pt`. It is v11's recipe trained on twice as
many COCO pictures with people (16,000 instead of 8,000), and it replaces
[v11](../v11/README.md), which stays available.

- **Better than v11** at finding people (recall and precision both up), small
  people, boats, and small, distant boats.
- **Slightly behind v11** on buoys (AP50 0.723 against 0.745 at 768, with more
  false buoy detections) and on LaRS swimmers (0.326 against 0.345 at 768;
  0.280 against 0.286 at 640).

**It is a YOLO11s, about three times the GPU work of `coco` per frame.** On a
slower board such as the boat's Xavier NX, run it at 640 with
`archipelago_640.onnx` and the steps [below](#on-the-boat-xavier-nx-at-640).
Check it keeps up, and confirm it on the water with the
[onboard verification](../../../docs/onboard-verification.md) runbook. It is
the default model of the DeepStream backend and the `cpu` mode, and the
published images ship it (`archipelago.onnx` and `archipelago.pt` below). The
`jetson` backend stays on `coco` until you build an engine from
`archipelago.pt`. It needs Signal K plugin 0.2.0 or newer, so upgrade the
plugin before the container
([Use it](../../../docs/training-archipelago.md#use-it)).

| File | Where | sha256 |
|---|---|---|
| `archipelago.onnx` (input 768) | `vision-service/deepstream/` | `6cd26f4e635736379f009d387353a95c19bda0ec1b4d46a23963e7f06d93f068` |
| `archipelago_640.onnx` (input 640) | here | `7634cf94f7180d2eed75bc6c3e63371682fa78aafe570e3d9b98bd07d7fd8444` |
| `archipelago.pt` | here and `vision-service/models/` | `b39888be79d4252c84a40d728b4b6f18b8ed77977d6a3a15896448bc93cdeddb` |

Both ONNX files come from the same weights, through the same export
(`export --imgsz 768` or `640`). Each passed the export's numeric check against
the stock ONNX. The 768 file ran on an Orin Nano Super (JetPack 6, DeepStream)
at 6 events/s per camera, the same rate as `coco`. To export the weights again:

```bash
python3 training/train_archipelago.py export --weights training/archipelago_models/v12/archipelago.pt \
    --imgsz 768 --out /tmp/v12/archipelago.onnx --pt-out /tmp/v12/archipelago.pt
```

A new export can differ from the committed file byte for byte (and so in its
sha256) while giving the same outputs.

## How it was trained

The same settings as v11 (YOLO11s start, SGD at learning rate 0.002, nothing
frozen), on the default recipe with 16,000 COCO pictures with people:

```bash
python3 training/train_archipelago.py all --abo ~/Downloads/ABOships-PLUS.zip --device 0 \
    --abo-split published --batch -1 \
    --reselect --person-images 16000 --optimizer SGD --lr0 0.002 --model yolo11s.pt
```

That one command runs every step with the code in
[`training/train_archipelago.py`](../../train_archipelago.py); the data comes
from the original sources (COCO 2017 from cocodataset.org, ABOships-PLUS from
Zenodo; see [What you need](../../../docs/training-archipelago.md#what-you-need)).
Its run is the same as v12's, with one difference: `all` trains a new
ABOships teacher, where v12 reused v1's. In steps, with the teacher step that
v12 skipped:

```bash
T=training/train_archipelago.py
WORK=training/_archipelago   # the default work folder; every step must use the same one
python3 $T fetch-coco --work "$WORK" --reselect --person-images 16000
python3 $T prepare --work "$WORK" --data "$WORK/dataset_p16000" \
    --abo ~/Downloads/ABOships-PLUS.zip --abo-split published
python3 $T teacher --work "$WORK" --device 0 --batch -1 --data "$WORK/dataset_p16000"
python3 $T harmonize --work "$WORK" --device 0 --data "$WORK/dataset_p16000" \
    --abo-teacher "$WORK/runs/teacher/weights/best.pt"
python3 $T train --work "$WORK" --device 0 --batch -1 --data "$WORK/dataset_p16000" \
    --name archipelago_v12 --model yolo11s.pt --optimizer SGD --lr0 0.002
python3 $T export --work "$WORK" --data "$WORK/dataset_p16000" \
    --weights "$WORK/runs/archipelago_v12/weights/best.pt" \
    --out "$WORK/export_v12/archipelago.onnx" --pt-out "$WORK/export_v12/archipelago.pt"
python3 $T export --work "$WORK" --weights "$WORK/export_v12/archipelago.pt" --imgsz 640 \
    --out "$WORK/export_v12_640/archipelago.onnx" --pt-out "$WORK/export_v12_640/archipelago.pt"
```

The first export is the committed 768 `archipelago.onnx`; the second is
`archipelago_640.onnx` here.

To use another work folder, change `WORK`: each step reads and writes only
under its `--work`, so all of them need the same value. The `teacher` step
must come after `prepare` and before `harmonize`: it trains on the ABOships
train and val frames with their own labels and writes the
`$WORK/runs/teacher/weights/best.pt` that `harmonize` reads. v12 skipped it and
used the teacher trained for v1, which was made by the same command (60
epochs, AutoBatch, the other settings default) on v1's `$WORK/dataset`. That
dataset has the same ABOships train and val frames and labels as
`dataset_p16000`, so the step trains on the same data. Like any GPU run, it
gives a similar teacher, not the same file.

The run used AutoBatch on a 6 GB RTX 2060 (batch 10), 150 epochs at most with
early stopping (patience 40), seed 0, and imgsz 768. It stopped at epoch 125;
the best epoch was 85. Sixteen GPU faults were resumed from `last.pt`
(`YOLO("$WORK/runs/archipelago_v12/weights/last.pt").train(resume=True)`, with
the path written out), and
training took about a day. A GPU run is not bit-for-bit repeatable, so a
rerun gives a model within about 0.01 of these scores, not the same file.

## Evaluation (test split, 1,555 images, imgsz 768, conf 0.35)

The test images are v1's: the training data does not overlap them. v11's rows
come from `../v11/evaluation_test.json`. The ABOships-PLUS split is the published one,
which is not video-disjoint: neighbouring frames of one video can be in both
train and test, so the ABOships rows are somewhat optimistic.

To reproduce these numbers, prepare with `--abo-split published` (as in the
command above). New datasets split ABOships-PLUS by recording day by default;
scores on that split are not comparable with these.

| Row | Model | ap50 | recall | precision | small_recall | type_acc |
|---|---|---|---|---|---|---|
| **coco/person** | coco (yolo11n) | 0.801 | 0.653 | **0.897** | 0.321 | |
| **coco/person** | archipelago v11 | 0.824 | 0.741 | 0.825 | 0.514 | |
| **coco/person** | **archipelago v12** | **0.841** | **0.766** | 0.845 | **0.528** | |
| abo/vessel | coco (yolo11n) | 0.245 | 0.251 | 0.361 | 0.123 | |
| abo/vessel | archipelago v11 | 0.772 | 0.771 | **0.716** | 0.619 | 0.961 |
| abo/vessel | **archipelago v12** | **0.775** | **0.777** | 0.711 | **0.638** | **0.962** |
| abo/buoy | coco (yolo11n) | 0.000 | 0.000 | | 0.000 | |
| abo/buoy | archipelago v11 | **0.745** | **0.687** | **0.754** | 0.642 | |
| abo/buoy | **archipelago v12** | 0.723 | 0.685 | 0.726 | **0.645** | |
| coco/vessel | coco (yolo11n) | 0.425 | 0.255 | 0.720 | 0.080 | |
| coco/vessel | archipelago v11 | 0.499 | 0.418 | 0.711 | 0.180 | |
| coco/vessel | **archipelago v12** | **0.534** | **0.454** | **0.771** | **0.220** | |

Against `coco` and v1 it is ahead, or within 0.01, in all 12 scored areas
(it trails v1 only on ABOships buoy AP50, 0.723 against 0.729). Against v11 it is
ahead or level in 10; it is behind on ABOships buoy AP50 and LaRS swimmers.

### LaRS (new to all the models)

LaRS is a water-level dataset from Slovenian lakes, rivers and coast. None of
these models was trained on it. Its licence does not allow sharing its
annotations or metadata, so only recall is given here, not the report.

| LaRS recall | coco (yolo11n) | archipelago v11 | archipelago v12 |
|---|---|---|---|
| Swimmers, 768 | 0.232 | **0.345** | 0.326 |
| Swimmers, 640 | 0.191 | **0.286** | 0.280 |
| Vessels, 768 | 0.252 | 0.328 | **0.345** |
| Vessels, 640 | 0.220 | 0.301 | **0.320** |
| Buoys, 768 | 0.000 | **0.006** | 0.003 |

### At 640 px, with forward-watch 0.2.8

Recall, with precision in brackets for people. forward-watch 0.2.8 (released
2026-12-17) is an 8-class YOLOv8n that adds `dock` and `person`. The vision
service's class map knows only its first six classes, so for this test its
class 7 was mapped to `person` by hand.

| Row | coco (yolo11n) | archipelago v11 | archipelago v12 | forward-watch 0.2.8 |
|---|---|---|---|---|
| coco/person | 0.620 (0.894) | 0.712 (0.837) | **0.738** (0.840) | 0.036 (0.727) |
| small people | 0.264 | 0.446 | **0.460** | 0.006 |
| abo/vessel | 0.216 | 0.757 | **0.758** | 0.203 |
| abo/buoy | 0.000 | 0.658 | **0.671** | 0.310 |
| coco/vessel | 0.255 | 0.411 | **0.433** | 0.220 |
| LaRS swimmers | 0.191 | **0.286** | 0.280 | 0.022 |
| LaRS buoys | 0.000 | 0.004 | 0.005 | **0.100** |

## v11 or v12?

- **v12** finds more people and boats, with fewer false people than v11.
- **v11** is a little better on buoys and on LaRS swimmers. The swimmer gap is
  about 7 of 371 swimmers at 768 and 2 at 640.

Neither is better everywhere. v12 is the committed model because people
(man-overboard) and boats (collision) matter most. To try v11 instead, use
[its files](../v11/README.md) with the steps below, and compare the two with
the [onboard verification](../../../docs/onboard-verification.md) runbook.

## Tested on days it never saw

The published ABOships-PLUS split puts neighbouring frames of one video in
both train and test, so the ABOships rows above are somewhat optimistic. To
measure that, v13 trained v12's recipe on a split by recording day
(`--abo-split day`), so no test frame had a near-copy in its training. On that
day split's 1,571 test pictures (1,260 ABOships, 311 COCO) at 768:

| Row | v12 | v13 (day split) |
|---|---|---|
| coco/person recall | 0.766 | 0.768 |
| coco/person AP50 | 0.841 | 0.837 |
| coco/vessel AP50 | 0.534 | 0.536 |
| abo/vessel recall, on the 394 ABOships frames v12 never trained on | 0.772 | 0.756 |
| abo/vessel AP50, same frames | 0.765 | 0.742 |
| abo/buoy AP50, same frames | 0.741 | 0.767 |
| LaRS swimmers recall | 0.326 | 0.329 |
| LaRS vessels recall | 0.345 | 0.336 |

v13 is level with v12 on COCO and LaRS, and about 0.02 behind on ABOships
vessels, where v12 still had other frames of the same days in its training.
v13's 0.756 vessel recall is the only measurement here on days a model never
saw, and it covers just these 394 frames; it says how big the gap to v12's
scores above can be, not what to expect on other days. v13 was not adopted, and its files are not committed.

## On the boat (Xavier NX, at 640)

On an Orin (JetPack 6, e.g. an Orin Nano Super), the published image runs the
768 `archipelago.onnx` out of the box: there is nothing to copy. With two
cameras it runs at about 6 frames/s per camera, and memory is tight: the first
start can retry a few times on GPU memory allocation before it settles.

The images ship only the 768 file, which is heavy for a Xavier NX. The steps
below put `archipelago_640.onnx` in the Xavier's deepstream volume in its
place (JetPack 5, `docker-compose.deepstream-xavier.yml`). An image update
keeps that copy: the volume's refresh replaces an `archipelago.onnx` only if
it is one an image shipped
([Use it](../../../docs/training-archipelago.md#use-it)).

**First upgrade the Signal K plugin** to 0.2.0 or newer (the release of the
container or newer). The model reports vessels as `boat`, `sailboat` and
`ship`; a plugin older than 0.2.0
with its default object types (person, vessel, buoy) drops them all before
collision and dark-target alerting, while the video overlay still shows them.
See [Use it](../../../docs/training-archipelago.md#use-it).

Copy `archipelago_640.onnx` to the folder on the boat that holds
`docker-compose.deepstream-xavier.yml` and `.env`. Each step below runs only
if the one before it worked (`&&`). First, check the file against the
table above (if `sha256sum` reports `FAILED`, stop: copy it again and do not
go on to the second block), create the
container if there is none yet (it is created, not started), and take a
config folder out of it set to 640 (`detector.imgsz` has no env override; a
`./config` you already copied out for calibration is used as it is):

```bash
C="docker compose -f docker-compose.deepstream-xavier.yml"
echo "7634cf94f7180d2eed75bc6c3e63371682fa78aafe570e3d9b98bd07d7fd8444  archipelago_640.onnx" |
  sha256sum -c - &&
  { [ -n "$($C ps -aq vision-service)" ] || $C create vision-service; } &&
  { [ -d config ] || $C cp vision-service:/opt/vision-service/config ./config; } &&
  sed -i -E 's/^(  imgsz:[[:space:]]*)768([[:space:]]*(#.*)?)$/\1640\2/' config/deepstream.yaml &&
  grep -nE '^  imgsz:[[:space:]]*640([[:space:]]|$)' config/deepstream.yaml   # expect: imgsz: 640
```

In `docker-compose.deepstream-xavier.yml`, uncomment
`- ./config:/opt/vision-service/config:ro`. Then stop the service (never
change an ONNX while it runs), remove only the old archipelago engines (named
`archipelago.onnx_b2_gpu0_fp16.engine`), put the model in the deepstream
volume as `archipelago.onnx`, make sure archipelago is selected (the default;
this undoes an earlier `coco`), and start it again:

```bash
C="docker compose -f docker-compose.deepstream-xavier.yml"
$C stop vision-service &&
  $C run --rm --no-deps --entrypoint sh vision-service -c \
    'rm -f /opt/vision-service/deepstream/archipelago.onnx_b*.engine' &&
  $C cp archipelago_640.onnx vision-service:/opt/vision-service/deepstream/archipelago.onnx &&
  { grep -q '^VISION_DETECTOR_MODEL=' .env &&
      sed -i 's/^VISION_DETECTOR_MODEL=.*/VISION_DETECTOR_MODEL=archipelago/' .env ||
      echo 'VISION_DETECTOR_MODEL=archipelago' >> .env; } &&
  VISION_DETECTOR_MODEL=archipelago $C up -d &&
  $C logs -f vision-service   # the first start builds the TensorRT engine (minutes)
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
  python3 -c "import json,time,urllib.request as u; from datetime import datetime as d; g=lambda p: json.load(u.urlopen('http://localhost:7000'+p)); cams=g('/cameras'); e=g('/events/recent?n=200'); now=time.time(); t=lambda x: d.fromisoformat(x['timestamp'].replace('Z','+00:00')).timestamp(); print({c: round(sum(1 for x in e if x['camera']==c and t(x)>now-5)/5,1) or 'STALE' for c in cams})"
  ```

  It prints every camera from `GET /cameras` and counts only the last 5 s of
  wall-clock time, so a camera that has stopped shows `STALE` rather than its
  old rate or nothing. Each camera should come close to what `coco` gives on
  the same board and cameras (about 6/s per camera on the boat's);
  `server.target_fps` (12) is a cap, not the expected rate. Clearly fewer than
  `coco` means it is not keeping up.
- **GPU load:** `tegrastats` shows GPU load as `GR3D_FREQ`. Pinned at ~99% means
  it is not keeping up.
- **The picture:** on the MJPEG view (`/stream/forward.mjpg`), the overlay
  should move smoothly, not jerk.

If it falls short, roll back. v10 (YOLO11n) is the fallback: it costs the same
GPU as `coco`. Its ONNX is in git history at commit `9812f57`
([v10's README](../v10/README.md)).

### Roll back

1. Set `VISION_DETECTOR_MODEL=coco` in `.env` (in place of the `archipelago`
   line). Removing the line is not enough: archipelago is the default.
2. Set `imgsz` back to 768 in `config/deepstream.yaml`, and check it took:
   `sed -i -E 's/^(  imgsz:[[:space:]]*)640([[:space:]]*(#.*)?)$/\1768\2/' config/deepstream.yaml && grep -nE '^  imgsz:[[:space:]]*768([[:space:]]|$)' config/deepstream.yaml`. Keep the
   `./config` mount if you have calibrated the cameras in that folder:
   re-commenting it drops that calibration too.
3. Run `docker compose -f docker-compose.deepstream-xavier.yml up -d`.

If the coco model's 768 engine is still in the volume, it starts in seconds;
otherwise the first start builds it (minutes).

**After an image update:** the container refreshes the volume from the new
image and removes the old engines. The image's `archipelago.onnx` is the 768
file, but the refresh keeps your 640 copy, since no image shipped it (the log
says `kept your archipelago.onnx`); the first start builds its engine again
(minutes). To go back to the image's 768 file, see
[Use it](../../../docs/training-archipelago.md#use-it).

## Files here

| File | What it is |
|---|---|
| `archipelago_640.onnx` | The DeepStream ONNX at 640, for the Xavier NX (the 768 one is `vision-service/deepstream/archipelago.onnx`) |
| `archipelago.pt` | The weights, for the torch/TensorRT backend or another export (the same file as `vision-service/models/archipelago.pt`) |
| `evaluation_test.json` | The full report at 768 for coco, v1 and v12 |
| `evaluation_test_640.json` | The report at 640, with v1, forward-watch and forward-watch 0.2.8 |
| `harmonize_report.json` | What the teachers added and painted out |
| `results.csv` | The training curve |

## Licence

The weights are derived from Ultralytics YOLO11, so they are AGPL-3.0, unlike
the MIT code in this repository. They were trained on two datasets:

- **ABOships-PLUS** (CC BY 4.0): "ABOships-PLUS, Winsten, Iancu, Soloviev,
  Lilius, Åbo Akademi University, doi:10.5281/zenodo.10469672".
- **COCO**: annotations CC BY 4.0.
