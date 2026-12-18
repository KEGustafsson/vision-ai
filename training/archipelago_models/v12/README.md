# archipelago v12: an alternative to v11 (YOLO11s, more people)

v12 is v11's recipe trained on twice as many COCO pictures with people (16,000
instead of 8,000). It is kept **next to v11, not instead of it**: v11 stays the
model in `vision-service/deepstream/archipelago.onnx`.

- **Better than v11** at finding people (recall and precision both up), small
  people, boats, and small, distant boats.
- **Slightly behind v11** on buoys (AP50 0.723 against 0.745 at 768, with more
  false buoy detections) and on LaRS swimmers (0.326 against 0.345 at 768;
  0.280 against 0.286 at 640).

It is the same size as v11 (YOLO11s), so it costs the same GPU: about three
times `coco` per frame. Like v11, it is not selected by default: `detector.model`
stays `coco` until you set `VISION_DETECTOR_MODEL=archipelago`.

| File | Where | sha256 |
|---|---|---|
| `archipelago_640.onnx` (input 640) | here | `7634cf94f7180d2eed75bc6c3e63371682fa78aafe570e3d9b98bd07d7fd8444` |
| `archipelago.pt` | here | `b39888be79d4252c84a40d728b4b6f18b8ed77977d6a3a15896448bc93cdeddb` |

The ONNX passed the export's numeric check against the stock ONNX. For a 768
ONNX, export it from `archipelago.pt`:

```bash
python3 training/train_archipelago.py export --weights training/archipelago_models/v12/archipelago.pt \
    --imgsz 768 --out /tmp/v12/archipelago.onnx --pt-out /tmp/v12/archipelago.pt
```

## How it was trained

The same settings as v11 (YOLO11s start, SGD at learning rate 0.002, nothing
frozen), on the default recipe with 16,000 COCO pictures with people:

```bash
python3 training/train_archipelago.py all --abo ~/Downloads/ABOships-PLUS.zip --device 0 \
    --abo-split published --reselect --person-images 16000 --optimizer SGD --lr0 0.002 --model yolo11s.pt
```

The ABOships teacher was v1's, trained with the defaults. The run used
AutoBatch on a 6 GB RTX 2060 (batch 10) and early stopping. It stopped at epoch
125; the best epoch was 85. Sixteen GPU faults were resumed from `last.pt`.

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

Against `coco` and v1 it is ahead in all 12 scored areas. Against v11 it is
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

Neither is better everywhere. Try one on the water and compare it with the
other using the [onboard verification](../../../docs/onboard-verification.md)
runbook.

## On the boat (Xavier NX, at 640)

Follow [v11's steps](../v11/README.md#on-the-boat-xavier-nx-at-640), with this
folder's `archipelago_640.onnx` and its checksum above, including the Signal K
plugin upgrade before and the vessel check after. The model's name in the
container stays `archipelago.onnx`, so step 2 is:

```bash
$C stop vision-service
$C run --rm --no-deps --entrypoint sh vision-service -c \
  'rm -f /opt/vision-service/deepstream/archipelago.onnx_b*'
$C cp archipelago_640.onnx vision-service:/opt/vision-service/deepstream/archipelago.onnx
```

To switch between v11 and v12 later, repeat step 2 with the other file and run
`$C up -d`. Removing the old engine makes the container build a
new one for the copied model (this takes minutes). Checking it keeps up and
rolling back are as for v11.

## Files here

| File | What it is |
|---|---|
| `archipelago_640.onnx` | The DeepStream ONNX at 640, for the Xavier NX |
| `archipelago.pt` | The weights, for the torch/TensorRT backend or another export |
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
