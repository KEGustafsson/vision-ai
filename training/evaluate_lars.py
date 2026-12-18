"""Score detector models on LaRS: images none of this project's models trained on.

LaRS (Žust, Perš, Kristan, ICCV 2023; https://lojzezust.github.io/lars-dataset)
is water-level footage from an uncrewed surface vessel, with human labels for
boats, row boats, paddle boards, buoys, swimmers, floats and other floating
objects. None of coco, archipelago or the ABOships-PLUS/COCO teachers saw it, so
it measures how the models carry over to new waters. (forward-watch's training
data is not published; LaRS may be in it.)

LaRS is CC BY-NC 4.0, for non-commercial research, and may not be shared:
register and download it yourself, keep it out of git. Only the scores this
writes may be shared. Needs the two v1.0.0 zips (images, annotations), extracted
or not:

  python3 training/evaluate_lars.py --lars training/_archipelago/downloads/lars \\
      --model coco=yolo11n.pt \\
      --model archipelago=vision-service/models/archipelago.pt \\
      --model forward-watch=forward-watch.onnx@640

Each LaRS category is scored against the predictions of its group (a swimmer
against person detections, a paddle board against vessel detections...), with
the model's finer type ignored, as in train_archipelago.py evaluate. `any` is
recall against every prediction whatever its class: whether the object was
seen at all. Train and val are both used by default (--splits train,val):
neither was seen by a model trained without LaRS. A model trained with
`train_archipelago.py prepare --lars` saw LaRS train images, so score it with
--splits val only (its LaRS val images are all in its test split). Undefined
scores (no object of a kind) are written as null.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))
import archipelago_data as ad  # noqa: E402
import train_archipelago as ta  # noqa: E402

# LaRS dynamic-obstacle category → the group it is scored as. Animal is not
# scored: no model here has a class for it, and it is no hazard.
LARS_GROUP = {
    "Boat/ship": "vessel",
    "Row boats": "vessel",
    "Paddle board": "vessel",
    "Buoy": "buoy",
    "Swimmer": "person",
    "Float": "debris",
    "Other": "debris",
}
# Canonical model labels → group: ad.GROUP_OF plus forward-watch's floating debris.
GROUP_OF = {**ad.GROUP_OF, "debris": "debris", "log": "debris"}
ANY = "any"


def _find(root: Path, name: str) -> List[Path]:
    return sorted(p for p in root.rglob(name) if "__MACOSX" not in p.parts)


def _extract(root: Path) -> None:
    """Extract the LaRS zips next to themselves, once."""
    for z in sorted(root.glob("lars_v1.0.0_*.zip")):
        done = root / f".{z.stem}.extracted"
        if done.is_file():
            continue
        print(f"extracting {z.name}")
        with zipfile.ZipFile(z) as f:
            f.extractall(root)
        done.write_text("ok\n")


SPLITS = ("train", "val")


def read_lars(
    root: Path, splits: Sequence[str] = SPLITS
) -> Dict[str, Tuple[Path, List[ad.Box], List[str]]]:
    """image key → (image path, boxes, their LaRS category names), for ``splits``."""
    _extract(root)
    anns = [p for p in _find(root, "panoptic_annotations.json") if p.parent.name in splits]
    if not anns:
        raise SystemExit(
            f"no {'/'.join(splits)} panoptic_annotations.json under {root}: "
            "extract the LaRS zips there"
        )
    images = {p.name: p for ext in ("*.jpg", "*.png") for p in _find(root, ext)}
    out: Dict[str, Tuple[Path, List[ad.Box], List[str]]] = {}
    for ann_file in anns:
        split = ann_file.parent.name
        data = json.loads(ann_file.read_text())
        cats = {c["id"]: c["name"] for c in data["categories"]}
        files = {im["id"]: im["file_name"] for im in data["images"]}
        n = 0
        for a in data["annotations"]:
            file_name = files[a["image_id"]]
            path = images.get(Path(file_name).name)
            if path is None:
                stem = Path(file_name).stem
                path = images.get(stem + ".jpg") or images.get(stem + ".png")
            if path is None:
                raise SystemExit(f"{ann_file}: image {file_name} not found under {root}")
            boxes, names = [], []
            for s in a["segments_info"]:
                name = cats.get(s["category_id"], "")
                if name not in LARS_GROUP or s.get("iscrowd", 0):
                    continue
                x, y, w, h = s["bbox"]
                boxes.append(ad.Box(s["category_id"], x, y, x + w, y + h))
                names.append(name)
            out[f"{split}/{path.stem}"] = (path, boxes, names)
            n += 1
        print(f"  {ann_file.parent.name}: {n} images")
    return out


def predict(spec: str, paths: List[str], device: str) -> Dict[str, List[ad.Pred]]:
    """NAME=WEIGHTS[@IMGSZ] → canonical-label predictions per image path."""
    cm = ta._classmap()
    name, _, rest = spec.partition("=")
    weights, _, size = rest.partition("@")
    if name not in cm.MODEL_PGIE_CONFIG or not weights:
        raise SystemExit(f"--model {spec}: use NAME=WEIGHTS[@IMGSZ], NAME a detector.model")
    imgsz = int(size) if size else 768
    model = ta._yolo(weights)
    preds: Dict[str, List[ad.Pred]] = {}
    for i in range(0, len(paths), ta.PREDICT_BATCH):
        chunk = paths[i : i + ta.PREDICT_BATCH]
        for path, res in zip(
            chunk,
            model.predict(
                source=chunk,
                imgsz=imgsz,
                conf=0.01,
                iou=0.6,
                device=device,
                verbose=False,
                stream=True,
                max_det=300,
            ),
        ):
            b = res.boxes
            preds[path] = [
                ad.Pred(cm.label_for_model(name, int(k))[0], float(c), x1, y1, x2, y2)
                for (x1, y1, x2, y2), c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())
            ]
        done = min(i + ta.PREDICT_BATCH, len(paths))
        if done % 512 == 0 or done == len(paths):
            print(f"  {spec}: {done}/{len(paths)}")
    return preds


def _match(
    gts: Sequence[ad.Box], ps: Sequence[ad.Pred], iou_thr: float
) -> Tuple[List[float], List[bool], set]:
    """Greedy one-to-one match by confidence. Returns the predictions' confidences
    (highest first), whether each hit a ground truth, and the indices hit."""
    used: set = set()
    confs, hits = [], []
    for p in sorted(ps, key=lambda p: -p.conf):
        pb = ad.Box(0, p.x1, p.y1, p.x2, p.y2)
        best, j = 0.0, -1
        for i, g in enumerate(gts):
            if i not in used:
                v = ad.iou(pb, g)
                if v > best:
                    best, j = v, i
        ok = best >= iou_thr
        if ok:
            used.add(j)
        confs.append(p.conf)
        hits.append(ok)
    return confs, hits, used


def score(
    gt: Dict[str, Tuple[Path, List[ad.Box], List[str]]],
    preds: Dict[str, List[ad.Pred]],
    conf: float = 0.35,
    iou_thr: float = 0.5,
    small_px: float = 32 * 32,
) -> Dict[str, Dict[str, float]]:
    """Per LaRS category and per group: n_gt, recall and small_recall at ``conf``
    against the group's predictions, and ``any``: recall at ``conf`` against all
    predictions whatever their class. ap50 and precision per group only (a
    category's boxes are a subset of what the group's predictions may hit).
    Each image is matched once per group, one prediction to one object."""
    groups = sorted(set(LARS_GROUP.values()))
    rows = [*LARS_GROUP, *groups]
    n_gt = dict.fromkeys(rows, 0)
    n_small = dict.fromkeys(rows, 0)
    hit = dict.fromkeys(rows, 0)
    small_hit = dict.fromkeys(rows, 0)
    any_hit = dict.fromkeys(rows, 0)
    fp = dict.fromkeys(groups, 0)
    scored: Dict[str, List[Tuple[float, bool]]] = {g: [] for g in groups}
    for path, boxes, names in gt.values():
        ps = preds.get(str(path), [])
        at = [p for p in ps if p.conf >= conf]
        _, _, seen = _match(boxes, at, iou_thr)  # seen by any prediction
        for group in groups:
            idx = [i for i, n in enumerate(names) if LARS_GROUP[n] == group]
            gts = [boxes[i] for i in idx]
            ps_g = [p for p in ps if GROUP_OF.get(p.label) == group]
            confs, hits, _ = _match(gts, ps_g, iou_thr)
            scored[group] += list(zip(confs, hits))
            _, hits_at, found = _match(gts, [p for p in ps_g if p.conf >= conf], iou_thr)
            fp[group] += sum(1 for ok in hits_at if not ok)
            for k, i in enumerate(idx):
                small = boxes[i].area < small_px
                for row in (names[i], group):
                    n_gt[row] += 1
                    n_small[row] += small
                    hit[row] += k in found
                    small_hit[row] += small and k in found
                    any_hit[row] += i in seen
    nan = float("nan")
    out: Dict[str, Dict[str, float]] = {}
    for row in rows:
        is_group = row in groups
        out[row] = {
            "n_gt": n_gt[row],
            "ap50": ad._ap(scored[row], n_gt[row]) if is_group else nan,
            "precision": (
                hit[row] / (hit[row] + fp[row]) if is_group and hit[row] + fp[row] else nan
            ),
            "recall": hit[row] / n_gt[row] if n_gt[row] else nan,
            "small_recall": small_hit[row] / n_small[row] if n_small[row] else nan,
            ANY: any_hit[row] / n_gt[row] if n_gt[row] else nan,
        }
    return out


def _splits(text: str) -> Tuple[str, ...]:
    """--splits: a comma-separated subset of train,val, in LaRS's order."""
    got = {s.strip() for s in text.split(",") if s.strip()}
    if not got or not got <= set(SPLITS):
        raise argparse.ArgumentTypeError(f"{text!r}: give train,val or val (or train)")
    return tuple(s for s in SPLITS if s in got)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lars", type=Path, required=True, help="folder with the LaRS v1.0.0 zips")
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="NAME=WEIGHTS[@IMGSZ] (default imgsz 768), NAME the detector.model; repeat",
    )
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.35, help="the deployed confidence")
    ap.add_argument(
        "--splits",
        type=_splits,
        default=SPLITS,
        help="LaRS splits to score: train,val (default) or val. A checkpoint trained "
        "with LaRS (prepare --lars) saw LaRS train: it must use --splits val",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="default LARS/evaluation_lars.json (LARS/evaluation_lars_val.json with --splits val)",
    )
    args = ap.parse_args(argv)

    print(f"reading LaRS from {args.lars} ({'+'.join(args.splits)})")
    gt = read_lars(args.lars.resolve(), args.splits)
    paths = sorted(str(p) for p, _, _ in gt.values())
    report = {spec: score(gt, predict(spec, paths, args.device), args.conf) for spec in args.model}

    metrics = ("n_gt", "ap50", "recall", "precision", "small_recall", ANY)
    print(f"\nLaRS {'+'.join(args.splits)}, {len(gt)} images; recall/precision at conf {args.conf}")
    for row in next(iter(report.values())):
        print(f"\n  {row}")
        print("    " + f"{'model':<40}" + "".join(f"{m:>13}" for m in metrics))
        for spec, r in report.items():
            cells = "".join(
                f"{int(r[row][m]):>13}" if m == "n_gt" else f"{r[row][m]:>13.3f}" for m in metrics
            )
            print("    " + f"{spec[-40:]:<40}" + cells)
    suffix = "" if tuple(args.splits) == SPLITS else "_" + "_".join(args.splits)
    out = args.out or (args.lars / f"evaluation_lars{suffix}.json")
    out.write_text(json.dumps(ad.json_safe(report), indent=1, allow_nan=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
