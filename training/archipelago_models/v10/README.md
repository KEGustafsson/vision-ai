# archipelago v10 (YOLO11n), replaced by v11 and then v12

> **Replaced by [v11](../v11/README.md)**, a YOLO11s that matches or beats
> `coco` and v1 everywhere, and since then by [v12](../v12/README.md), the
> committed model. v10's weights remain in git history at commit
> `9812f57`. v10 is the fallback if a YOLO11s is too heavy for the board: it costs
> the same GPU as `coco`.

v10's files were the ones at `vision-service/deepstream/archipelago.onnx` and
`vision-service/models/archipelago.pt`.

Its `coco/person` recall is above the `coco` model's (0.673 against 0.653),
which the doc requires before the model is used. Two things are still worse than
the best earlier model (see the scorecard below):

- **Person AP50 and precision** are below `coco`'s. At conf 0.35 it raises more
  false person detections than `coco`.
- **Small, distant ABOships boats** are found less often than by v1.

Confirm it on the water with the
[onboard verification](../../../docs/onboard-verification.md) runbook before
relying on it.

| File | sha256 |
|---|---|
| `archipelago.onnx` (input 768) | `307756bfd7258d6354190500e20839734455ab2aacf1881791909d7a8c141ba0` |
| `archipelago.pt` | `e8a5463cc9813993d6ffa52f2c9e0ca3973587174510d1a046f355881a46d1be` |

## How it was trained

It uses the same data as v2: the default recipe, but with 8,000 COCO pictures
with people instead of 4,000. It is fine-tuned more gently than the defaults:
SGD at learning rate 0.002, where Ultralytics' automatic choice is MuSGD at
0.01. Nothing is frozen.

```bash
python3 training/train_archipelago.py all --abo ~/Downloads/ABOships-PLUS.zip --device 0 \
    --abo-split published --reselect --person-images 8000 --optimizer SGD --lr0 0.002
```

The ABOships teacher was v1's, trained with the defaults. The run used
AutoBatch on a 6 GB RTX 2060 (batch 14) and early stopping. It stopped at epoch
149 of 150; the best epoch was 109. Two GPU faults were resumed from `last.pt`.

## Evaluation (test split, 1,555 images, imgsz 768, conf 0.35)

The test images are v1's: the training data does not overlap them.

| Row | Model | ap50 | recall | precision | small_recall | type_acc |
|---|---|---|---|---|---|---|
| **coco/person** | coco (yolo11n) | **0.801** | 0.653 | **0.897** | 0.321 | |
| **coco/person** | archipelago v1 | 0.736 | 0.612 | 0.830 | 0.298 | |
| **coco/person** | archipelago v10 | 0.781 | **0.673** | 0.842 | **0.372** | |
| abo/vessel | coco (yolo11n) | 0.245 | 0.251 | 0.361 | 0.123 | |
| abo/vessel | archipelago v1 | **0.763** | **0.729** | 0.733 | **0.572** | 0.957 |
| abo/vessel | archipelago v10 | 0.759 | 0.723 | **0.735** | 0.538 | **0.959** |
| abo/buoy | coco (yolo11n) | 0.000 | 0.000 | | 0.000 | |
| abo/buoy | archipelago v1 | **0.729** | 0.620 | **0.774** | 0.563 | |
| abo/buoy | archipelago v10 | 0.723 | **0.666** | 0.769 | **0.620** | |
| coco/vessel | coco (yolo11n) | 0.425 | 0.255 | **0.720** | 0.080 | |
| coco/vessel | archipelago v1 | 0.417 | **0.326** | 0.719 | **0.140** | |
| coco/vessel | archipelago v10 | **0.467** | **0.376** | 0.716 | **0.140** | |

### LaRS (new to all three models)

LaRS is a water-level dataset from Slovenian lakes, rivers and coast. None of
these models was trained on it. Its licence does not allow sharing its
annotations or metadata, so only recall at imgsz 768 is given here, not the
report.

| LaRS recall | coco (yolo11n) | archipelago v1 | archipelago v10 |
|---|---|---|---|
| Swimmers | 0.232 | 0.197 | **0.291** |
| Vessels | 0.252 | 0.278 | **0.310** |
| Buoys | 0.000 | 0.001 | **0.011** |

### At 640 px, with forward-watch

The `jetson` config runs at 640, and forward-watch's ONNX is fixed at 640. The
values are recall, with small-object recall in brackets.

| Row | coco (yolo11n) | archipelago v1 | archipelago v10 | forward-watch (yolov8n) |
|---|---|---|---|---|
| coco/person | 0.620 (0.264) | 0.585 (0.253) | **0.637** (0.312) | 0.000: no person class |
| abo/vessel | 0.216 (0.077) | 0.699 (0.502) | **0.700** (0.489) | 0.110 (0.009) |
| abo/buoy | 0.000 | 0.617 (0.563) | **0.655** (0.609) | 0.000 |
| coco/vessel | 0.255 (0.040) | 0.326 (0.100) | **0.333** (0.080) | 0.170 (0.020) |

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
| **v10** | 8,000 people | SGD 0.002 | 0.673 | 0.781 | 0.723 | 0.538 | 0.291 | **10/12** |

Some trials are not listed. v3 added LaRS to training, so it stays private
under LaRS's licence. v5 was skipped.

What the trials show:

- **The gentle learning rate brought people back.** v2 and v10 use the same data
  and differ only in training.
- **Freezing layers cost small, distant boats.** With 10, 5 and 0 layers frozen,
  small ABOships vessel recall was 0.454, 0.498 and 0.538.
- **More COCO people helped people** once training was gentle (v6 against v8).
- **Distilling from yolo11s cost boats** without adding people (v7).

## Files here

| File | What it is |
|---|---|
| `evaluation_test.json` | The full report at 768 for coco, v1 and v10 |
| `evaluation_test_640_4models.json` | The report at 640, with forward-watch |
| `harmonize_report.json` | What the teachers added and painted out |
| `results.csv` | The training curve |

## Licence

The weights are derived from Ultralytics YOLO11, so they are AGPL-3.0, unlike
the MIT code in this repository. They were trained on two datasets:

- **ABOships-PLUS** (CC BY 4.0): "ABOships-PLUS, Winsten, Iancu, Soloviev,
  Lilius, Åbo Akademi University, doi:10.5281/zenodo.10469672".
- **COCO**: annotations CC BY 4.0.
