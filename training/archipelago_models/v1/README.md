# archipelago v1 — FAILED the person check, do not deploy

> **Replaced by [v10](../v10/README.md).** The files at those paths were
> later replaced by v10, v11 and now v12. v1's weights remain in git history: commit `1668ba5`.

The model first committed at `vision-service/deepstream/archipelago.onnx` and
`vision-service/models/archipelago.pt`, with this note. It is the first full run
of `training/train_archipelago.py` with the defaults in
[docs/training-archipelago.md](../../../docs/training-archipelago.md), with
AutoBatch on a 6 GB RTX 2060 (batch 10 for the teacher, 14 for the model).

| File | sha256 |
|---|---|
| `archipelago.onnx` (input 768) | `267dbf6622ba563da5a7627138417769dada5b9835dd1ab690cec91a1a4d7672` |
| `archipelago.pt` | `0827d37ba8b4d2a5c4306a18161ed1a8d812668b9b7606d3e613f8d8509d2b88` |

## Evaluation (test split, 1,555 images, conf 0.35)

| Row | Model | ap50 | recall | precision | small_recall | type_acc |
|---|---|---|---|---|---|---|
| **coco/person** | coco (yolo11n) | 0.801 | **0.653** | 0.897 | 0.321 | |
| **coco/person** | archipelago v1 | 0.736 | **0.612** | 0.830 | 0.298 | |
| abo/vessel | coco (yolo11n) | 0.245 | 0.251 | 0.361 | 0.123 | |
| abo/vessel | archipelago v1 | 0.763 | 0.729 | 0.733 | 0.572 | 0.957 |
| abo/buoy | coco (yolo11n) | 0.000 | 0.000 | | 0.000 | |
| abo/buoy | archipelago v1 | 0.729 | 0.620 | 0.774 | 0.563 | |
| coco/vessel | coco (yolo11n) | 0.425 | 0.255 | 0.720 | 0.080 | |
| coco/vessel | archipelago v1 | 0.417 | 0.326 | 0.719 | 0.140 | |

`coco/person` recall is below the `coco` model's, which is the
man-overboard check the doc makes a precondition for use. The vessel and buoy
gains do not make up for it. Keep `detector.model: coco` on the boat.

## Compared with forward-watch (test split, imgsz 640, conf 0.35)

forward-watch's published ONNX is fixed at 640×640, so all three models were
run at 640 for this table. The ONNX was evaluated in its stock layout, as
downloaded on 2026-12-13 (sha256 `fe4d5857e28e15b4edb6c1cf24678f770d54e6de9f32ec7918c3c68508ff6a8a`).
Values are recall, with small-object recall in brackets.

| Row | coco (yolo11n) | archipelago v1 | forward-watch (yolov8n) |
|---|---|---|---|
| coco/person | **0.620** (0.264) | 0.585 (0.253) | 0.000: no person class |
| abo/vessel | 0.216 (0.077) | **0.699** (0.502) | 0.110 (0.009) |
| abo/buoy | 0.000 | **0.617** (0.563) | 0.000 |
| coco/vessel | 0.255 (0.040) | **0.326** (0.100) | 0.170 (0.020), precision 0.077 |

forward-watch's debris and log classes are not scored (neither dataset labels
them); its kayak class counts as a vessel. Its training footage differs from
ABOships-PLUS, so this measures it on Finnish-archipelago footage, not on
its own domain.

Files here: `evaluation_test.json` (the full report at 768),
`evaluation_test_640_3models.json` (the three-model report at 640), `harmonize_report.json`
(what the teachers added and painted out), `results.csv` (training curve).
