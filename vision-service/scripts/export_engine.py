"""Export a YOLO11 .pt model to a TensorRT .engine (run ON the Jetson).

    python scripts/export_engine.py --weights models/yolo11n.pt --imgsz 640

Produces models/yolo11n.engine (FP16). INT8 needs a calibration dataset; see
docs/jetson-setup.md.

    python scripts/export_engine.py --for-config [--dry-run]

builds the engine the service will open, as its config resolves (the YAML in
use and the VISION_* variables): the selected model's weights, the engine path
it loads, its imgsz, and a batch 1-2 engine when batch_cameras is on. Without
--weights it builds only from the weights the image ships for that model, and
refuses weights in the models volume that are not the image's copy (a volume
an older build created, or weights of your own): pass --weights to build from
those. It refuses rather than guesses, and exits non-zero, so
``export ... && up -d`` never starts a service without its engine.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
# sha256 of the weights the image ships, written at build time outside
# models/ (the models volume hides the image's models/ once it exists).
IMAGE_WEIGHTS = ROOT / "image-weights.sha256"


class Plan(NamedTuple):
    model: str
    weights: str
    engine: str
    imgsz: int
    batch: int
    dynamic: bool


class Refused(Exception):
    """The engine to build cannot be decided safely; the message says why."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_image_weights(path: Path) -> Dict[str, str]:
    """name -> sha256 from a ``sha256sum`` listing; empty when there is none
    (a source checkout, which ships no record)."""
    try:
        text = path.read_text()
    except OSError:
        return {}
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[Path(parts[1].lstrip("*")).name] = parts[0]
    return out


def plan_for_config(det, weights: Optional[str], image_weights: Dict[str, str]) -> Plan:
    """The engine ``det`` (a DetectorConfig) loads, and what to build it from."""
    from app.config import _SHIPPED_PT, resolve_model_file

    if det.backend != "tensorrt":
        raise Refused(f"the config in use runs backend {det.backend!r}, not a TensorRT engine")
    if not det.model_engine:
        raise Refused("the config in use names no model_engine")
    if weights is None:
        shipped = _SHIPPED_PT.get(det.model)
        if shipped is None:
            raise Refused(
                f"no image ships weights for model {det.model!r}: "
                "pass --weights with the weights to build from"
            )
        src = Path(resolve_model_file(shipped))
        want = image_weights.get(shipped)
        if want is not None:
            if not src.is_file():
                raise Refused(
                    f"{src} is missing: copy the image's {shipped} into the models "
                    "volume (docs/release.md, Update), or pass --weights"
                )
            if _sha256(src) != want:
                raise Refused(
                    f"{src} is not this image's {shipped} (an older build's copy, or "
                    f"weights of your own): copy the image's in (docs/release.md, "
                    f"Update), or pass --weights {src} to build from it"
                )
        weights = os.path.abspath(src)
    batch = 2 if det.batch_cameras else 1
    return Plan(
        model=det.model,
        weights=weights,
        engine=os.path.abspath(resolve_model_file(det.model_engine)),
        imgsz=int(det.imgsz),
        batch=batch,
        dynamic=batch > 1,
    )


def _plan_from_settings(weights: Optional[str]) -> Plan:
    sys.path.insert(0, str(ROOT))
    from app.config import load_settings

    return plan_for_config(load_settings().detector, weights, read_image_weights(IMAGE_WEIGHTS))


def export(weights: str, out: Optional[str], **kw) -> str:
    """Export ``weights`` to the engine ``out`` (default: beside the weights,
    as Ultralytics names it) and return its path.

    Ultralytics writes the engine beside the weights it loads, opening the
    file only after the build, so a failure while writing it would truncate
    an engine already there (the one a running service restarts with). The
    export therefore runs on a copy of the weights in a directory next to
    ``out`` and the result replaces ``out`` in one step, only once complete;
    weights that are not there (a stock name) are downloaded into it.
    The directory ``out`` names is created if need be (a relative
    ``models/x.engine`` the service resolves inside the models directory).
    """
    import shutil
    import tempfile

    from ultralytics import YOLO

    if out is None:
        out = str(Path(weights).with_suffix(".engine"))
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stage = tempfile.mkdtemp(prefix=".export-", dir=os.path.dirname(out))
    try:
        staged = os.path.join(stage, os.path.basename(weights))
        had_weights = os.path.isfile(weights)
        if had_weights:
            shutil.copyfile(weights, staged)
        else:
            # A stock name: Ultralytics downloads it to the path it is given.
            print(f"export_engine: {weights} not found; Ultralytics fetches "
                  f"{os.path.basename(weights)}")
        path = str(YOLO(staged).export(format="engine", device=0, **kw))
        if os.path.dirname(os.path.abspath(path)) != stage:
            # Wherever it was written, bring it beside ``out`` first (a move
            # across filesystems is a copy), then replace ``out`` in one step.
            moved = os.path.join(stage, "engine")
            shutil.move(path, moved)
            path = moved
        if not had_weights and os.path.isfile(staged):
            # Keep the download where the weights were named, as before.
            os.makedirs(os.path.dirname(os.path.abspath(weights)), exist_ok=True)
            shutil.move(staged, weights)
        os.replace(path, out)  # last: a failure before it leaves the engine as it was
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None,
                    help="weights to export (default models/yolo11n.pt; with "
                         "--for-config, the image's weights for the selected model)")
    ap.add_argument("--imgsz", type=int, default=640)
    # FP16 is the default on Jetson; pass --no-half to export an FP32 engine.
    ap.add_argument("--no-half", dest="half", action="store_false", default=True,
                    help="export FP32 instead of FP16")
    ap.add_argument("--workspace", type=int, default=3)
    # Max batch for the engine. >1 (with --dynamic) lets both cameras run in one
    # inference (see DetectorConfig.batch_cameras). Default 1 = single-stream.
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dynamic", action="store_true",
                    help="dynamic batch 1..batch (needed to also run a single camera)")
    ap.add_argument("--out", default=None,
                    help="rename the exported .engine to this path")
    ap.add_argument("--for-config", action="store_true",
                    help="build the engine the service's config selects (its path, "
                         "imgsz and batching; --imgsz/--batch/--dynamic/--out are ignored)")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --for-config: print what would be built, build nothing")
    args = ap.parse_args()

    if args.for_config:
        try:
            plan = _plan_from_settings(args.weights)
        except Refused as exc:
            print(f"export_engine: not building: {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"export_engine: model {plan.model}, weights {plan.weights}, engine "
              f"{plan.engine}, imgsz {plan.imgsz}, batch {plan.batch}"
              f"{' (dynamic)' if plan.dynamic else ''}")
        if args.dry_run:
            return
        weights, imgsz, batch, dynamic, out = (
            plan.weights, plan.imgsz, plan.batch, plan.dynamic, plan.engine)
    else:
        weights = args.weights or "models/yolo11n.pt"
        imgsz, batch, dynamic, out = args.imgsz, args.batch, args.dynamic, args.out

    try:
        path = export(weights, out, half=args.half, imgsz=imgsz,
                      workspace=args.workspace, batch=batch, dynamic=dynamic)
    except Exception as exc:
        print(f"TensorRT export failed: {exc}")
        print("Ensure this runs on the Jetson with TensorRT installed and CUDA available.")
        raise
    print(f"exported engine: {path}")

if __name__ == "__main__":
    main()
