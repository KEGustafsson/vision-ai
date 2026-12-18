"""Train the archipelago model: COCO YOLO11n fine-tuned on COCO person/boat images
merged with ABOships-PLUS, exported for this project's DeepStream and
torch/TensorRT backends (detector.model: archipelago).

See docs/training-archipelago.md for the why and the full walkthrough; the
dataset rules live in training/archipelago_data.py.

STEPS (each a subcommand; `all` runs them in order)
=====
  fetch-coco  COCO 2017 annotations, then only the images we use (~1 GB, not 19);
              --water-scenes draws the people images from pictures at the water
  prepare     merge ABOships-PLUS and COCO into one YOLO dataset; ABOships-PLUS
              is split by recording day (--abo-split published: its own split,
              which is not video-disjoint)
              (reads the ABOships-PLUS zip directly, extracting only the
              images it needs); --seadronessee adds swimmers from SeaDronesSee
              (CC0) as full-resolution crops, --lars adds LaRS (private only)
  teacher     train an ABOships-only model, used to give COCO boats a type
  harmonize   label/paint out what each source leaves unlabelled, with teachers
  train       repeat-factor sampling, then fine-tune YOLO11n from COCO weights
              (--optimizer/--lr0/--freeze/--distill fine-tune more gently)
  export      DeepStream ONNX + labels, and a .pt for the torch/TensorRT backends,
              into WORK/export/ unless --out/--pt-out name the destination
  evaluate    compare models on the test split, per source and target group

NEEDS a GPU for teacher/harmonize/train (a desktop RTX card: a few hours), plus
`pip install ultralytics onnx onnxruntime onnxslim`. Everything lands under
training/_archipelago/ (git-ignored) unless --work says otherwise.

  python3 training/train_archipelago.py all --abo ABOships-PLUS.zip --device 0
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

TRAINING_DIR = Path(__file__).resolve().parent
REPO_DIR = TRAINING_DIR.parent
VISION_DIR = REPO_DIR / "vision-service"
SCRIPTS_DIR = VISION_DIR / "scripts"
DEEPSTREAM_DIR = VISION_DIR / "deepstream"
MODELS_DIR = VISION_DIR / "models"
DEFAULT_WORK = TRAINING_DIR / "_archipelago"
# The data recipe: which COCO images, and ABOships-PLUS's published splits, so
# every run builds the same dataset. Text only; no images are committed.
RECIPE_DIR = TRAINING_DIR / "archipelago_recipe"
COCO_RECIPE = RECIPE_DIR / "coco_selection.json"
ABO_RECIPE = RECIPE_DIR / "aboships_plus_splits.json"
# ABOships-PLUS split by recording day (abo-day-split writes it from ABO_RECIPE).
ABO_DAY_RECIPE = RECIPE_DIR / "aboships_plus_day_splits.json"

sys.path.insert(0, str(TRAINING_DIR))
import archipelago_data as ad  # noqa: E402

# Over HTTPS: images.cocodataset.org has no certificate of its own, so it is
# reached through its S3 bucket's path-style address.
COCO_BASE = "https://s3.amazonaws.com/images.cocodataset.org"
COCO_ANN_URL = COCO_BASE + "/annotations/annotations_trainval2017.zip"
COCO_IMG_URL = COCO_BASE + "/{split}/{file}"
# sha256 of the official annotations_trainval2017.zip: nothing is extracted
# from a zip that differs (None turns the check off, for tests with fake zips).
COCO_ANN_SHA256: Optional[str] = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
COCO_SETS = (("train2017", "train"), ("val2017", "val"))
# Images per model.predict call. Recent Ultralytics runs a list of paths as ONE
# batch (it ignores batch=), so this is the GPU batch: 8 YOLO11x images at 1280
# take ~3 GB. Older releases ran a list one image at a time; 8 is fine there too.
PREDICT_BATCH = 8
# Seed of the COCO val2017 halving into val and test. Fixed, not --seed, so a
# run with another seed is still tested on the recipe's images; 0 is the
# default --seed every committed score was made with, so the split is unchanged.
EVAL_SPLIT_SEED = 0


def _classmap():
    """vision-service's class map, loaded by file: it needs nothing but the stdlib,
    while importing it as app.detector.classmap would pull in the service's
    pydantic config, which a training container may not have."""
    spec = importlib.util.spec_from_file_location(
        "classmap", VISION_DIR / "app" / "detector" / "classmap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _part(dest: Path) -> Path:
    """A temp file of this operation's own beside ``dest`` (same suffix, so
    OpenCV picks the same format): written whole, then renamed over ``dest``,
    so no reader, in this run or another sharing the folder, sees it part-written."""
    return dest.with_name(f".{dest.stem}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part{dest.suffix}")


def _download(url: str, dest: Path, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        tmp = _part(dest)
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                got = f.tell()
                want = (getattr(r, "headers", None) or {}).get("Content-Length")
            if want and want.isdigit() and int(want) != got:
                raise OSError(f"got {got} of {want} bytes")  # a cut-off transfer: retried
            os.replace(tmp, dest)
            return
        except OSError as e:  # only download errors are retried; Ctrl-C stops
            if attempt == retries - 1:
                raise SystemExit(f"download failed: {url}: {e}")
            time.sleep(2 ** (attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)  # gone after a success; removed on any failure


def _table(rows: Dict[str, Dict[str, int]]) -> str:
    cols = ["images", *ad.CLASS_NAMES]
    lines = ["  " + f"{'split/source':<14}" + "".join(f"{c:>10}" for c in cols)]
    for k in sorted(rows):
        lines.append("  " + f"{k:<14}" + "".join(f"{rows[k][c]:>10}" for c in cols))
    return "\n".join(lines)


# ── fetch-coco ────────────────────────────────────────────────────────────────
def _coco_records(
    coco: Path, keep: Optional[Dict[str, set]] = None, must_exist: bool = True
) -> Dict[str, List[ad.ImageRecord]]:
    """COCO records per set. Without must_exist, image paths are where
    fetch-coco puts them, whether or not they are there yet."""
    out = {}
    for folder, _ in COCO_SETS:
        ann = coco / "annotations" / f"instances_{folder}.json"
        if not ann.is_file():
            raise SystemExit(
                f"{ann} missing: run fetch-coco first, or point --coco at a "
                "COCO 2017 copy with annotations/ and train2017/, val2017/"
            )
        if must_exist:
            resolve = ad.image_resolver([coco / "images" / folder, coco / folder])
        else:

            def resolve(name, _d, folder=folder):
                return coco / "images" / folder / name

        recs, stats = ad.read_coco_json(
            ann,
            "coco",
            ad.COCO_NAME_MAP,
            False,
            resolve,
            keep.get(folder, set()) if keep is not None else None,
        )
        out[folder] = recs
        print(
            f"  {folder}: {len(recs)} images ({stats['crowd']} dropped for crowd regions, "
            f"{stats['missing']} not found)"
        )
    return out


def _select(
    recs: Dict[str, List[ad.ImageRecord]], args, prefer: Optional[set] = None
) -> Dict[str, List[ad.ImageRecord]]:
    return {
        "train2017": ad.select_coco(
            recs["train2017"], args.person_images, args.seed, prefer=prefer
        ),
        "val2017": ad.select_coco(recs["val2017"], args.val_person_images, args.seed),
    }


def _ensure_annotations(coco: Path, zpath: Path, members: Sequence[str]) -> None:
    """Extract ``members`` (e.g. annotations/captions_train2017.json) from the
    COCO annotations zip unless already there; the zip is downloaded only if one
    is missing and the zip is not there either."""
    todo = [m for m in members if not (coco / m).is_file()]
    if not todo:
        return
    if not zpath.is_file():
        print(f"downloading COCO annotations (253 MB) → {zpath}")
        _download(COCO_ANN_URL, zpath)
    if COCO_ANN_SHA256 and _sha256(zpath) != COCO_ANN_SHA256:
        raise SystemExit(
            f"{zpath} is not the official COCO 2017 annotations zip (sha256 differs from "
            f"{COCO_ANN_SHA256[:12]}…): delete it and run fetch-coco again"
        )
    with zipfile.ZipFile(zpath) as z:
        for m in todo:
            _extract(z, m, coco)


def _water_scenes(coco: Path, zpath: Path) -> set:
    """Keys of COCO train images whose captions put them at the water."""
    ann = coco / "annotations" / "captions_train2017.json"
    _ensure_annotations(coco, zpath, ["annotations/captions_train2017.json"])
    keys = ad.water_scene_keys(json.loads(ann.read_text()))
    print(f"  {len(keys)} COCO train images at the water, by their captions")
    return keys


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_recipe(path: Path, chosen: Dict[str, List[ad.ImageRecord]], args, zpath: Path) -> None:
    """A new COCO selection in the recipe's shape (about, params, annotations,
    images), whole (before --limit), to copy over archipelago_recipe/ to adopt it."""
    old = json.loads(COCO_RECIPE.read_text()) if COCO_RECIPE.is_file() else {}
    annotations = {"url": COCO_ANN_URL, "sha256": None}
    if zpath.is_file():
        annotations["sha256"] = _sha256(zpath)
    elif old.get("annotations", {}).get("url") == COCO_ANN_URL:
        annotations = dict(old["annotations"])  # the zip is gone; same source
    params = {
        "person_images": args.person_images,
        "val_person_images": args.val_person_images,
        "seed": args.seed,
        "small_person_share": 0.5,  # select_coco's default, which _select uses
    }
    if getattr(args, "water_scenes", False):
        params["water_scenes"] = True  # val2017 kept from the recipe
    recipe = {
        "about": old.get("about", "COCO 2017 images used for the archipelago model."),
        "params": params,
        "annotations": annotations,
        "images": {f: sorted(r.key for r in rs) for f, rs in chosen.items()},
    }
    path.write_text(json.dumps(recipe, indent=1) + "\n")
    print(
        f"wrote {path} (the whole selection in the recipe's shape: copy it over "
        f"{COCO_RECIPE.relative_to(REPO_DIR)} to make it the recipe)"
    )


def cmd_fetch_coco(args) -> Dict[str, set]:
    coco = args.coco
    zpath = coco / "annotations_trainval2017.zip"
    _ensure_annotations(coco, zpath, [f"annotations/instances_{f}.json" for f, _ in COCO_SETS])
    water = getattr(args, "water_scenes", False)
    if args.reselect or water or not COCO_RECIPE.is_file():
        print(
            f"choosing COCO images ({args.person_images} train, {args.val_person_images} val "
            "people images, plus every boat image)"
        )
        recs = _coco_records(coco, must_exist=False)
        chosen = _select(recs, args, _water_scenes(coco, zpath) if water else None)
        if water and COCO_RECIPE.is_file():
            # Only the training people change: val2017 is also the COCO test
            # split, which stays the recipe's so models compare on the same images.
            keep = set(json.loads(COCO_RECIPE.read_text())["images"]["val2017"])
            chosen["val2017"] = [r for r in recs["val2017"] if r.key in keep]
        _write_recipe(coco / COCO_RECIPE.name, chosen, args, zpath)
    else:
        recipe = json.loads(COCO_RECIPE.read_text())
        want = recipe.get("annotations", {}).get("sha256")
        if want and zpath.is_file() and _sha256(zpath) != want:
            raise SystemExit(
                f"{zpath} differs from the recipe's annotations (sha256 {want[:12]}…): "
                "delete it and run fetch-coco again"
            )
        print(f"using the recipe's COCO selection ({COCO_RECIPE.relative_to(REPO_DIR)})")
        keep = {f: set(v) for f, v in recipe["images"].items()}
        chosen = _coco_records(coco, keep, must_exist=False)
    if args.limit:
        chosen = {
            f: rs[: args.limit if f == "train2017" else max(1, args.limit // 4)]
            for f, rs in chosen.items()
        }
    jobs = [
        (COCO_IMG_URL.format(split=f, file=r.path.name), r.path)
        for f, rs in chosen.items()
        for r in rs
        if not r.path.is_file()
    ]
    print(
        f"selected {sum(len(v) for v in chosen.values())} COCO images; " f"{len(jobs)} to download"
    )
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, _ in enumerate(pool.map(lambda j: _download(*j), jobs), 1):
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")
    selection = {f: sorted(r.key for r in rs) for f, rs in chosen.items()}
    tmp = _part(coco / "selection.json")
    tmp.write_text(json.dumps(selection, indent=1))
    os.replace(tmp, coco / "selection.json")
    print(f"wrote {coco / 'selection.json'} (prepare uses it)")
    return {f: set(v) for f, v in selection.items()}


# ── prepare ───────────────────────────────────────────────────────────────────
def _member_path(extract_dir: Path, name: str) -> Path:
    """Where zip member ``name`` goes under ``extract_dir``; refuses one outside it
    (checked before any cached copy there is trusted)."""
    root = extract_dir.resolve()
    target = (extract_dir / name).resolve()
    if os.path.commonpath([str(root), str(target)]) != str(root):
        raise SystemExit(f"{name}: a zip member outside the extraction folder")
    return target


def _extract(z: zipfile.ZipFile, name: str, extract_dir: Path) -> Path:
    """Extract one member beside its target, then rename it in: another run
    sharing the folder never reads a part-written file."""
    target = _member_path(extract_dir, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _part(target)
    try:
        with z.open(name) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _abo_from_zip(zpath: Path, extract_dir: Path):
    """Read ABOships-PLUS straight from its zip: annotation files are extracted,
    images only once chosen (returns the records and an extract-on-demand step)."""
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    jsons = [n for n in names if n.lower().endswith(".json") and "__macosx" not in n.lower()]
    by_base: Dict[str, List[str]] = {}
    for n in names:
        if Path(n).suffix.lower() in ad.IMAGE_EXTS:
            by_base.setdefault(Path(n).name, []).append(n)
    for n in jsons:
        if not _member_path(extract_dir, n).is_file():
            _extract(z, n, extract_dir)

    member_of: Dict[Path, str] = {}  # each path handed out -> the zip member it is

    def resolve(file_name: str, ann_dir: Path) -> Optional[Path]:
        rel = Path(file_name).as_posix()
        hits = by_base.get(Path(file_name).name, [])
        pick = None
        if len(hits) == 1:
            pick = hits[0]
        else:
            ends = [h for h in hits if h.endswith(rel)]
            pick = ends[0] if len(ends) == 1 else None
        if not pick:
            return None
        path = _member_path(extract_dir, pick)
        member_of[path] = pick
        return path

    def extract(paths: Sequence[Path]) -> None:
        todo = [p for p in paths if not p.is_file()]
        for i, p in enumerate(todo, 1):
            _extract(z, member_of[p], extract_dir)
            if i % 2000 == 0 or i == len(todo):
                print(f"  extracted {i}/{len(todo)} ABOships images")

    files = [_member_path(extract_dir, n) for n in jsons]
    return files, resolve, extract


def _read_abo(args) -> List[ad.ImageRecord]:
    src: Path = args.abo
    if src.is_file() and src.suffix.lower() == ".zip":
        # One cache folder per archive (by its path, size and time), so another
        # ABOships zip never reuses this one's extracted files.
        files, resolve, extract = _abo_from_zip(src, args.abo_extract / _file_tag(src))
    elif src.is_dir():
        files, resolve, extract = ad.find_coco_jsons(src), ad.image_resolver([src]), None
    else:
        raise SystemExit(f"--abo {src}: give the ABOships-PLUS .zip or its extracted folder")
    files = [f for f in files if ad.is_coco_json(f)]
    if not files:
        raise SystemExit(f"no COCO-format annotation file found in {src}")
    records: List[ad.ImageRecord] = []
    for f in files:
        recs, stats = ad.read_coco_json(f, "abo", ad.ABO_NAME_MAP, True, resolve)
        print(
            f"  {f.name}: {stats['images']} images, {stats['boxes']} boxes, "
            f"{stats['missing']} images not found, split from name: {ad.split_from_name(f)}"
        )
        total = stats["images"] + stats["missing"]
        if total and stats["missing"] / total > 0.05:
            raise SystemExit(f"{stats['missing']} of {total} images in {f} not found in {src}")
        records += recs
    seen = set()
    unique = []
    for r in records:  # an image listed in two files (e.g. all.json and train.json)
        if r.path not in seen:
            seen.add(r.path)
            unique.append(r)
    ad.assign_splits(unique, seed=args.seed)
    _check_abo_recipe(unique)
    if getattr(args, "abo_split", "day") == "day":
        _apply_day_split(unique)
    else:
        print("  ABOships-PLUS keeps its published split (not video-disjoint)")
    unique = _limit(unique, args.limit)
    if extract:
        extract([r.path for r in unique])
    return unique


def _check_abo_recipe(records: Sequence[ad.ImageRecord]) -> None:
    """Report how the ABOships-PLUS data read compares with the recipe's splits."""
    if not ABO_RECIPE.is_file():
        return
    want = {s: set(v) for s, v in json.loads(ABO_RECIPE.read_text())["splits"].items()}
    got: Dict[str, set] = {}
    for r in records:
        got.setdefault(r.split, set()).add(r.path.name)
    every = set().union(*want.values())
    missing = sum(len(want[s] - got.get(s, set())) for s in want)
    extra = sum(len(v - every) for v in got.values())
    moved = sum(len((got.get(s, set()) - want[s]) & every) for s in want)
    if not (missing or extra or moved):
        print("  matches the recipe's ABOships-PLUS splits")
    else:
        print(
            f"  differs from the recipe's ABOships-PLUS splits: {missing} images missing, "
            f"{extra} not in the recipe, {moved} in another split (expected with --limit "
            "or another release)"
        )


def _apply_day_split(records: Sequence[ad.ImageRecord]) -> None:
    """Move every ABOships-PLUS frame to its recording day's split (ABO_DAY_RECIPE).

    The published split puts neighbouring frames of one day's recording in train
    and test, so test frames have near-copies in training. Here each day is in
    exactly one split. Days the recipe does not list (another release) are
    split by a stable hash of the day, still whole.
    """
    recipe = json.loads(ABO_DAY_RECIPE.read_text())
    where = {day: split for split, days in recipe["splits"].items() for day in days}
    unknown: Dict[str, List[ad.ImageRecord]] = {}
    for r in records:
        r.group = ad.recording_day(r.path.name)
        if r.group in where:
            r.split = where[r.group]
        else:
            unknown.setdefault(r.group, []).append(r)
    for day, recs in unknown.items():
        b = ad._bucket(f"abo-day:{day}", EVAL_SPLIT_SEED)
        split = "train" if b < 0.70 else "val" if b < 0.85 else "test"
        for r in recs:
            r.split = split
    note = f"; {len(unknown)} days not in the recipe split by hash" if unknown else ""
    print(f"  ABOships-PLUS split by recording day ({ABO_DAY_RECIPE.name}){note}")


def cmd_abo_day_split(args) -> None:
    """Write ABO_DAY_RECIPE: the published ABOships-PLUS images, split by day."""
    names = [n for v in json.loads(ABO_RECIPE.read_text())["splits"].values() for n in v]
    sizes: Dict[str, int] = {}
    for n in names:
        day = ad.recording_day(n)
        sizes[day] = sizes.get(day, 0) + 1
    splits = ad.group_split(sizes, seed=args.seed)
    frames = {s: sum(sizes[d] for d in days) for s, days in splits.items()}
    recipe = {
        "about": "ABOships-PLUS (see aboships_plus_splits.json) split by recording day: "
        "every frame of a day is in one split, so no test frame has a near-copy in "
        "training. prepare uses it by default (--abo-split day); --abo-split published "
        "keeps the dataset's own split, on which the committed models were scored. "
        "Written by train_archipelago.py abo-day-split.",
        "source": ABO_RECIPE.name,
        "method": "whole days; test then val chosen closest to 15% / 15% of frames",
        "seed": args.seed,
        "frames": frames,
        "splits": splits,
    }
    args.out.write_text(json.dumps(recipe, indent=1) + "\n")
    print(
        f"wrote {args.out}: "
        + ", ".join(f"{s} {len(d)} days / {frames[s]} frames" for s, d in splits.items())
    )


def _limit(records: List[ad.ImageRecord], limit: int) -> List[ad.ImageRecord]:
    """--limit: keep at most `limit` train and limit/4 val/test images (smoke tests)."""
    if not limit:
        return records
    out = []
    for split in ad.SPLITS:
        rs = sorted((r for r in records if r.split == split), key=lambda r: r.key)
        n = limit if split == "train" else max(1, limit // 4)
        step = max(1, len(rs) // n)
        out += rs[::step][:n]
    return out


def _read_lars(root: Path, seed: int = 0) -> List[ad.ImageRecord]:
    """LaRS train + val (its test labels are not published), with its splits."""
    files = sorted(
        p
        for p in root.rglob("panoptic_annotations.json")
        if p.parent.name in ("train", "val") and "__MACOSX" not in p.parts
    )
    if not files:
        raise SystemExit(f"--lars {root}: no train/val panoptic_annotations.json under it")
    resolve = ad.image_resolver([root])
    records: List[ad.ImageRecord] = []
    for f in files:
        recs, stats = ad.read_lars_panoptic(f, resolve)
        print(
            f"  {f.parent.name}: {stats['images']} images, {stats['boxes']} boxes, "
            f"{stats['ignored']} floats/other to paint out, {stats['crowd']} dropped for "
            f"crowd regions, {stats['missing']} not found"
        )
        if stats["missing"]:
            raise SystemExit(f"{stats['missing']} LaRS images in {f} not found under {root}")
        records += recs
    ad.split_lars(records, seed=seed)
    return records


def _file_tag(path: Path) -> str:
    """A short tag for a file's identity: its resolved path, size and mtime."""
    st = path.stat()
    ident = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha1(ident.encode()).hexdigest()[:12]


def _read_sds(args) -> List[ad.ImageRecord]:
    """SeaDronesSee: low, slanted frames, split by video, cut into full-size crops.

    The crops are written once to WORK/seadronessee_crops (re-runs reuse them,
    keyed by the source file and window) and become the records; each keeps its
    frame's video as its group.
    """
    import cv2

    root: Path = args.seadronessee
    files = sorted(p for p in root.rglob("metadata.jsonl") if ".cache" not in p.parts)
    if not files:
        raise SystemExit(f"--seadronessee {root}: no metadata.jsonl under it")
    frames, stats = ad.read_seadronessee(
        files, args.sds_max_altitude, args.sds_max_pitch, args.sds_frame_step
    )
    print(
        f"  {stats['frames']} frames: {stats['view']} dropped for the view (altitude >= "
        f"{args.sds_max_altitude:g} m, pitch >= {args.sds_max_pitch:g}° or unknown), "
        f"{stats['thinned']} thinned, {stats['images']} kept with {stats['boxes']} boxes "
        f"and {stats['ignored']} life-saving appliances to paint out, "
        f"{stats['missing']} not found"
    )
    if stats["missing"]:
        raise SystemExit(f"{stats['missing']} SeaDronesSee images not found under {root}")
    ad.split_seadronessee(frames, seed=args.seed)
    frames = _limit(frames, args.limit)
    crop_dir = args.work / "seadronessee_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    out: List[ad.ImageRecord] = []
    for r in frames:
        windows = ad.crop_windows(r.width, r.height, r.boxes, args.sds_crop, args.sds_max_crops)
        image = None
        source = _file_tag(r.path)
        for i, win in enumerate(windows):
            boxes, ignore = ad.crop_boxes(r.boxes, r.ignore, win)
            # Named by the source file's identity and the whole window, so a
            # crop is reused only for the same frame file and the same pixels.
            bounds = "_".join(str(v) for v in win)
            dest = crop_dir / f"{r.key}_c{i}_{bounds}_{source}.jpg"
            if not dest.is_file():
                if image is None:
                    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                    image = cv2.imread(str(r.path), flags)
                    if image is None or image.shape[:2] != (r.height, r.width):
                        raise SystemExit(f"cannot read {r.path} at {r.width}x{r.height}")
                x0, y0, x1, y1 = win
                tmp = _part(dest)
                try:
                    crop = image[y0:y1, x0:x1]
                    if not cv2.imwrite(str(tmp), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise SystemExit(f"cannot write {dest}")
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
            out.append(
                ad.ImageRecord(
                    key=f"{r.key}_c{i}",
                    source="sds",
                    path=dest,
                    width=win[2] - win[0],
                    height=win[3] - win[1],
                    boxes=boxes,
                    split=r.split,
                    group=r.group,
                    ignore=ignore,
                )
            )
    n = {s: sum(1 for r in out if r.split == s) for s in ad.SPLITS}
    videos = {s: len({r.group for r in out if r.split == s}) for s in ad.SPLITS}
    print(
        f"  {len(out)} crops of {args.sds_crop} px from {len(frames)} frames: "
        + ", ".join(f"{s} {n[s]} ({videos[s]} videos)" for s in ad.SPLITS)
    )
    return out


PREPARED_FOR = ".prepared_for"  # in a dataset prepare wrote: the --data it is for


def _prepared_for(d: Path, data: Path) -> bool:
    f = d / PREPARED_FOR
    return f.is_file() and f.read_text().strip() == str(data)


def _swap_record(data: Path) -> Path:
    """Beside --data while prepare swaps a new dataset in: the backup's name."""
    return data.with_name(f".{data.name}.swapping")


def _recover_dataset(data: Path) -> None:
    """Undo a swap a stopped prepare left half done (the caller holds the lock).

    The swap record names the one backup that holds the previous dataset; it
    is put back only if --data is missing. Other marked backups are retired
    copies, never put back. Runs before any input is read, so a retry whose
    inputs are gone still gets the old dataset back.
    """
    data = data.absolute()
    record = _swap_record(data)
    if not record.is_file():
        return
    backup = data.with_name(record.read_text().strip())
    if (
        not data.exists()
        and backup.name.startswith(f".{data.name}.old-")
        and _prepared_for(backup, data)
        and (backup / "manifest.json").is_file()
    ):
        print(f"putting back {backup.name}: a previous prepare stopped while swapping")
        backup.rename(data)
    record.unlink()


def _ours(data: Path, kind: str) -> List[Path]:
    """Folders prepare marked for this --data: kind "preparing" or "old"."""
    if not data.parent.is_dir():
        return []
    return [
        d
        for d in data.parent.iterdir()
        if d.name.startswith(f".{data.name}.{kind}-") and d.is_dir() and _prepared_for(d, data)
    ]


def _replace_dataset(records: List[ad.ImageRecord], args) -> dict:
    """Write the dataset beside ``--data``, then swap it in (the caller holds the
    lock and has run ``_recover_dataset``).

    A run stopped while writing leaves the old dataset as it was. One stopped
    between the swap's two renames leaves the old dataset in the backup the
    swap record names, and the next run puts it back. Only folders marked as
    prepare's for this --data are ever moved back or deleted.
    """
    data = args.data.absolute()
    for d in _ours(data, "preparing"):  # a stopped run's staging folders
        shutil.rmtree(d)
    if data.is_dir() and not any(data.iterdir()):
        data.rmdir()  # empty: nothing to keep
    elif data.exists() and not _prepared_for(data, data):
        raise SystemExit(
            f"--data {args.data} is not a dataset prepare wrote for this path (no "
            f"{PREPARED_FOR} naming it); refusing to replace it. If an older version "
            f"of this script prepared it, delete it or run: echo {data} > {data / PREPARED_FOR}"
        )
    data.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{data.name}.preparing-", dir=data.parent))
    try:
        (staging / PREPARED_FOR).write_text(str(data))
        manifest = ad.write_dataset(
            records,
            staging,
            copy=args.copy,
            meta={"abo_split": getattr(args, "abo_split", "day")},
            final=data,
        )
    except BaseException:
        shutil.rmtree(staging)
        raise
    if data.exists():  # marked as ours when it was staged (checked above)
        backup = data.with_name(f".{data.name}.old-{uuid.uuid4().hex[:8]}")
        record = _swap_record(data)
        tmp = _part(record)
        tmp.write_text(backup.name)
        os.replace(tmp, record)  # before the first rename: recovery knows which backup
        data.rename(backup)
        staging.rename(data)
        record.unlink()
    else:
        staging.rename(data)
    for d in _ours(data, "old"):  # only once the new dataset is in place
        shutil.rmtree(d)
    return manifest


def _check_not_inside_dataset(args) -> None:
    """Refuse inputs or the work folder inside --data: replacing the dataset
    would delete them. --data inside --work is the normal layout."""
    data = os.path.realpath(args.data)

    def inside(path: str, folder: str) -> bool:  # path is folder or within it
        return os.path.commonpath([folder, path]) == folder

    keep = [
        (f"--{a.replace('_', '-')} {getattr(args, a)}", getattr(args, a))
        for a in ("work", "coco", "abo", "abo_extract", "lars", "seadronessee")
        if getattr(args, a, None)
    ]
    if getattr(args, "work", None):
        # Folders written under --work that outlive the dataset: the crop
        # originals the dataset links to, and the training runs.
        keep.append(("the SeaDronesSee crops", args.work / "seadronessee_crops"))
        runs = os.path.realpath(args.work / "runs")
        if inside(data, runs):
            raise SystemExit(
                f"--data {args.data} is inside {args.work / 'runs'}, which train, teacher "
                "and export write; keep it outside (inside --work is fine)"
            )
    for what, value in keep:
        if inside(os.path.realpath(value), data):
            raise SystemExit(
                f"{what} is inside --data {args.data}, which prepare replaces as a "
                "whole; keep it outside"
            )


def cmd_prepare(args) -> None:
    _check_not_inside_dataset(args)
    with ad.dataset_lock(args.data, "prepare"):  # before reading: a second run stops here
        _recover_dataset(args.data)
        _prepare(args)


def _prepare(args) -> None:
    print(f"reading ABOships-PLUS from {args.abo}")
    abo = _read_abo(args)
    print(f"reading COCO from {args.coco}")
    sel_file = args.coco / "selection.json"
    keep = getattr(args, "coco_keep", None)  # all passes its own fetch's selection
    if keep is None and sel_file.is_file():
        keep = {k: set(v) for k, v in json.loads(sel_file.read_text()).items()}
    elif keep is None and COCO_RECIPE.is_file():
        keep = {k: set(v) for k, v in json.loads(COCO_RECIPE.read_text())["images"].items()}
    coco_sets = _coco_records(args.coco, keep) if keep else _select(_coco_records(args.coco), args)
    coco: List[ad.ImageRecord] = []
    for folder, split in COCO_SETS:
        for r in coco_sets[folder]:
            r.split, r.group = split, r.key
            coco.append(r)
    ad.split_coco_val(coco, seed=EVAL_SPLIT_SEED)  # the test images never follow --seed
    coco = _limit(coco, args.limit)
    lars: List[ad.ImageRecord] = []
    if getattr(args, "lars", None):
        print(f"reading LaRS from {args.lars} (non-commercial licence: keep the model private)")
        lars = _limit(_read_lars(args.lars, args.seed), args.limit)
    sds: List[ad.ImageRecord] = []
    if getattr(args, "seadronessee", None):
        print(f"reading SeaDronesSee from {args.seadronessee}")
        sds = _read_sds(args)
    records = abo + coco + lars + sds
    fixed = ad.fix_image_sizes(records)
    if fixed:
        print(
            f"  took the real size from the file for {fixed} images whose annotation "
            "stated another (ABOships-PLUS states box-sized image sizes)"
        )
    manifest = _replace_dataset(records, args)
    print(f"\nwrote {args.data}  ({len(manifest['images'])} images)")
    print(_table(ad.class_counts(manifest["images"])))
    no_person = all(e["source"] != "coco" for e in manifest["images"])
    if no_person:
        print(
            "\nWARNING: no COCO images, so no person labels: the model would lose "
            "man-overboard detection."
        )


# ── models ────────────────────────────────────────────────────────────────────
def _yolo(weights: str):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("needs ultralytics: pip install ultralytics onnx onnxruntime onnxslim")
    return YOLO(weights)


def _ultralytics_cfg_keys() -> set:
    """The training settings the installed Ultralytics accepts."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except ImportError:
        raise SystemExit("needs ultralytics: pip install ultralytics onnx onnxruntime onnxslim")
    return set(DEFAULT_CFG_DICT)


def _check_distill(args) -> None:
    """--distill passes distill_model to the trainer, which not every Ultralytics
    release has: stop before any step runs rather than after hours of them."""
    if getattr(args, "distill", None) and "distill_model" not in _ultralytics_cfg_keys():
        raise SystemExit(
            "--distill: the installed Ultralytics has no distill_model training setting; "
            "install a release that has one, or train without --distill"
        )


def _clear_caches(data: Path) -> None:
    for c in (data / "labels").glob("*.cache"):
        c.unlink()
    for c in data.glob("*.cache"):
        c.unlink()


def _train_kwargs(args, run_name: str) -> dict:
    gentle = {
        "optimizer": getattr(args, "optimizer", None),
        "lr0": getattr(args, "lr0", None),
        "freeze": getattr(args, "freeze", 0),
        "distill_model": getattr(args, "distill", None),
    }
    return dict(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.work / "runs"),
        name=run_name,
        exist_ok=True,
        seed=args.seed,
        cos_lr=True,
        close_mosaic=min(15, args.epochs),
        patience=args.patience,
        plots=True,
        # Gentler fine-tuning (all off by default, as v1 was trained): a lower
        # learning rate and a frozen backbone keep more of what the COCO weights
        # know about people while the head learns the new classes; distilling
        # from a bigger COCO model pulls the features toward its own where it is
        # confident (people, boats).
        **{k: v for k, v in gentle.items() if v},
    )


def _run_lock(args, run_name: str, step: str):
    """Hold the training run folder WORK/runs/<run_name>: runs with other
    datasets but the same --work would otherwise train into, export and score
    one checkpoint."""
    return ad.dataset_lock(args.work / "runs" / run_name, step, "this training run")


def cmd_teacher(args) -> None:
    with ad.dataset_lock(args.data, "teacher"), _run_lock(args, "teacher", "teacher"):
        manifest = ad.load_manifest(args.data)
        ad.mark_writing(args.data, "teacher")
        ad.restore(args.data, manifest)  # train on ABOships' own labels, not harmonised ones
        ad.mark_done(args.data)
        _train_teacher(args, manifest)


def _train_teacher(args, manifest: dict) -> None:
    lists = {}
    for split in ("train", "val"):
        # The paths under images/ (not the symlink targets): the trainer finds
        # each label by swapping images/ for labels/ in the path.
        paths = [
            str(ad.image_file(args.data, e).absolute())
            for e in manifest["images"]
            if e["source"] == "abo" and e["split"] == split
        ]
        lists[split] = args.data / f"abo_{split}.txt"
        lists[split].write_text("\n".join(paths) + "\n")
    data_yaml = ad.write_data_yaml(
        args.data, train=lists["train"].name, val=lists["val"].name, name="teacher.yaml"
    )
    _clear_caches(args.data)
    print(f"training the ABOships teacher from {args.model} on {data_yaml}")
    _yolo(args.model).train(data=str(data_yaml), **_train_kwargs(args, "teacher"))
    best = args.work / "runs" / "teacher" / "weights" / "best.pt"
    print(f"teacher: {best}")


def _teacher_map(model, wanted: Dict[str, int]) -> Dict[int, int]:
    """Teacher class index → unified id, by class name."""
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    return {i: wanted[n] for i, n in names.items() if n in wanted}


def _predict(model, paths: List[str], cls_map: Dict[int, int], args) -> Dict[str, List[ad.Det]]:
    out: Dict[str, List[ad.Det]] = {}
    for i in range(0, len(paths), PREDICT_BATCH):
        chunk = paths[i : i + PREDICT_BATCH]
        for path, res in zip(
            chunk,
            model.predict(
                source=chunk,
                imgsz=args.teacher_imgsz,
                conf=args.lo * 0.8,
                iou=0.6,
                device=args.device,
                verbose=False,
                stream=True,
                max_det=300,
            ),
        ):
            dets = []
            b = res.boxes
            for (x1, y1, x2, y2), c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
                if int(k) in cls_map:
                    dets.append(ad.Det(cls_map[int(k)], x1, y1, x2, y2, conf=float(c)))
            out[path] = dets
        done = min(i + PREDICT_BATCH, len(paths))
        if done % 512 == 0 or done == len(paths):
            print(f"  {done}/{len(paths)}")
    return out


def cmd_harmonize(args) -> None:
    with ad.dataset_lock(args.data, "harmonize"):
        _harmonize(args)


def _harmonize(args) -> None:
    import cv2

    manifest = ad.load_manifest(args.data)
    # Labels and images are rewritten in place from here on: until the report
    # is written, the dataset is neither prepare's nor a finished harmonize's.
    # The mark stays if this run stops early, so train refuses the mixed dataset.
    ad.mark_writing(args.data, "harmonize")
    ad.restore(args.data, manifest)
    entries = [e for e in manifest["images"] if e["split"] in ("train", "val")]
    paths = [str(ad.image_file(args.data, e)) for e in entries]
    bands = ad.Bands(hi=args.hi, lo=args.lo)

    print(f"COCO teacher {args.coco_teacher} on {len(paths)} train/val images")
    coco_t = _yolo(args.coco_teacher)
    coco_dets = _predict(coco_t, paths, _teacher_map(coco_t, ad.COCO_NAME_MAP), args)
    abo_dets: Dict[str, List[ad.Det]] = {}
    if args.abo_teacher:
        print(f"ABOships teacher {args.abo_teacher}")
        abo_t = _yolo(str(args.abo_teacher))
        wanted = {n: i for i, n in enumerate(ad.CLASS_NAMES) if i != ad.PERSON}
        abo_dets = _predict(abo_t, paths, _teacher_map(abo_t, wanted), args)
    else:
        print("no --abo-teacher: COCO boats stay untyped 'boat', no buoys are found in COCO")

    totals: Dict[str, int] = {}
    painted = 0
    for e, path in zip(entries, paths):
        h = ad.harmonize(
            ad.entry_boxes(e),
            e["source"],
            coco_dets.get(path, []),
            abo_dets.get(path, []),
            bands,
            fixed_ignore=ad.entry_ignore(e),
        )
        for k, v in h.changes.items():
            totals[k] = totals.get(k, 0) + v
        if h.ignore:
            img = cv2.imread(e["original"])
            if img is None:
                raise SystemExit(f"cannot read {e['original']}")
            # Written beside the target (same extension: same format), then
            # swapped in, so a failed write leaves the original image in place.
            target = ad.image_file(args.data, e)
            tmp = target.with_name(f".{target.stem}.painting{target.suffix}")
            if not cv2.imwrite(str(tmp), ad.paint_out(img, h.ignore)):
                if tmp.is_file():
                    tmp.unlink()
                raise SystemExit(f"cannot write the painted image {tmp}; harmonize stopped")
            os.replace(tmp, target)
            painted += 1
        # The label only once its image is in place: never a new label on an old image.
        lines = ad.yolo_lines(h.boxes, e["width"], e["height"])
        ad.label_file(args.data, e).write_text("\n".join(lines) + ("\n" if lines else ""))
    report = {
        "bands": vars(bands),
        "coco_teacher": args.coco_teacher,
        "abo_teacher": str(args.abo_teacher or ""),
        "images": len(entries),
        "images_painted": painted,
        "changes": totals,
    }
    (args.data / "harmonize_report.json").write_text(json.dumps(report, indent=1))
    ad.mark_done(args.data)
    print(json.dumps(report, indent=1))


def cmd_train(args) -> None:
    _check_distill(args)
    with ad.dataset_lock(args.data, "train"), _run_lock(args, args.name, "train"):
        ad.check_trainable(args.data)
        if not (args.data / "harmonize_report.json").is_file():
            print(
                f"note: {args.data} is not harmonised (no harmonize_report.json; teacher's "
                "restore undoes it): training on the labels as prepare wrote them"
            )
        _train_model(args, ad.load_manifest(args.data))


def _train_model(args, manifest: dict) -> None:
    ad.mark_writing(args.data, "train")
    ad.clear_repeats(args.data)
    train = [e for e in manifest["images"] if e["split"] == "train"]
    classes = {e["key"]: ad.label_classes(ad.label_file(args.data, e)) for e in train}
    counts = ad.repeat_counts(
        ad.repeat_factors(classes, args.rfs_threshold, args.max_repeat), args.seed
    )
    added = ad.make_repeats(args.data, manifest, counts)
    ad.mark_done(args.data)
    print(f"repeat-factor sampling: {len(train)} training images + {added} repeats")
    _clear_caches(args.data)
    data_yaml = ad.write_data_yaml(args.data, train="images/train")
    print(f"training {args.model} on {data_yaml}")
    _yolo(args.model).train(data=str(data_yaml), **_train_kwargs(args, args.name))
    print(f"model: {args.work / 'runs' / args.name / 'weights' / 'best.pt'}")


# ── export ────────────────────────────────────────────────────────────────────
def _managed_runs(args, weights: Path) -> List[str]:
    """The runs whose checkpoint ``weights`` is: each WORK/runs/<run> it is
    reached through. A symlink to the checkpoint file is followed; a run folder
    that is itself a symlink (runs/x -> runs/y) names both x, the lock its
    trainer holds, and y, the folder it lands in."""
    path = os.path.abspath(weights)
    for _ in range(40):  # follow links to the file itself, not its folders
        if not os.path.islink(path):
            break
        path = os.path.join(os.path.dirname(path), os.readlink(path))
        path = os.path.abspath(path)
    found = set()
    for runs, ckpt in (
        (os.path.abspath(args.work / "runs"), path),
        (os.path.realpath(args.work / "runs"), path),
        (os.path.realpath(args.work / "runs"), os.path.realpath(path)),
    ):
        if os.path.commonpath([runs, ckpt]) == runs and ckpt != runs:
            found.add(Path(os.path.relpath(ckpt, runs)).parts[0])
    runs = args.work / "runs"
    folders = {os.path.realpath(runs / r) for r in found}
    if folders and runs.is_dir():  # and every other name for those folders
        found.update(e.name for e in runs.iterdir() if os.path.realpath(e) in folders)
    return sorted(found)


EXPORT_LOCK = ".export-lock"  # beside each file export writes


def _destination_lock(dest: Path, step: str):
    """Hold one output file, with a lock file beside it: every process that
    writes that file finds the same lock, whatever its --work or TMPDIR."""
    dest = Path(os.path.realpath(dest))
    lock_file = dest.with_name(f".{dest.name}{EXPORT_LOCK}")
    return ad.dataset_lock(dest, step, "this export destination", lock_file=lock_file)


def cmd_export(args) -> None:
    weights = (
        Path(args.weights)
        if args.weights
        else (args.work / "runs" / args.name / "weights" / "best.pt")
    )
    labels = args.out.parent / "labels_archipelago.txt"
    dests = [Path(os.path.abspath(d)) for d in (args.out, labels, args.pt_out)]
    if len(set(dests)) < 3:
        raise SystemExit(
            f"--out {args.out}, its labels file {labels.name} and --pt-out {args.pt_out} "
            "must be three different files"
        )
    with contextlib.ExitStack() as held:
        for run in _managed_runs(args, weights):  # no run may replace its checkpoint meanwhile
            held.enter_context(_run_lock(args, run, "export"))
        for d in sorted(dests):  # the files it publishes, through publication and rollback
            held.enter_context(_destination_lock(d, "export"))
        _export(args, weights, labels)


def _export(args, weights: Path, labels: Path) -> None:
    args.work.mkdir(parents=True, exist_ok=True)
    # One private copy of the checkpoint is loaded, exported (its stock ONNX
    # lands beside it, never beside --out or the original) and copied to
    # --pt-out, so all three outputs come from the same bytes.
    with tempfile.TemporaryDirectory(prefix=".export-", dir=args.work) as snap_dir:
        snap = Path(snap_dir) / "checkpoint.pt"
        shutil.copyfile(weights, snap)
        sha = _sha256(snap)
        model = _yolo(str(snap))
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        got = [names[i] for i in sorted(names)]
        if got != ad.CLASS_NAMES:
            raise SystemExit(f"{weights} has classes {got}, expected {ad.CLASS_NAMES}")
        print(f"exporting {weights} (sha256 {sha[:12]}…, imgsz {args.imgsz})")
        stock = Path(
            model.export(format="onnx", opset=12, dynamic=True, simplify=True, imgsz=args.imgsz)
        )
        sys.path.insert(0, str(SCRIPTS_DIR))
        import convert_to_deepstream as conv

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.pt_out.parent.mkdir(parents=True, exist_ok=True)
        # Each output is written to a temp file of this export's own beside it,
        # and all three are renamed into place only once every one is complete:
        # a failed export leaves whatever was there before untouched.
        staged = [
            (_part(args.out), args.out),
            (_part(labels), labels),
            (_part(args.pt_out), args.pt_out),
        ]
        try:
            n, nc = conv.convert(stock, staged[0][0], force=False, imgsz=args.imgsz)
            if nc != len(ad.CLASS_NAMES):
                raise SystemExit(f"exported model has {nc} classes, expected {len(ad.CLASS_NAMES)}")
            try:
                conv.validate(stock, staged[0][0], imgsz=args.imgsz)
            except ImportError:
                print("  (onnxruntime missing: skipped the numeric cross-check)")
            staged[1][0].write_text("\n".join(ad.CLASS_NAMES) + "\n")
            shutil.copyfile(snap, staged[2][0])
        except BaseException:
            for t, _ in staged:
                t.unlink(missing_ok=True)
            raise
        _publish(list(reversed(staged)))  # the ONNX last: DeepStream's file names the set
    print(f"""
DeepStream ONNX : {args.out}  ({n} anchors x 6, input {args.imgsz})
labels          : {labels}
torch weights   : {args.pt_out}  (sha256 {sha}, as the checkpoint exported)

Nothing is deployed by export; to use it (see docs/training-archipelago.md):
  DeepStream    copy {args.out.name} to {DEEPSTREAM_DIR.relative_to(REPO_DIR)}/archipelago.onnx
                (or the container's deepstream/ folder), set
                VISION_DETECTOR_MODEL=archipelago, remove any old
                archipelago.onnx_b*_gpu0_fp16.engine, restart. detector.imgsz must
                be {args.imgsz}.
  torch/TensorRT  copy {args.pt_out.name} to {MODELS_DIR.relative_to(REPO_DIR)}/archipelago.pt,
                set VISION_DETECTOR_MODEL=archipelago VISION_MODEL_PT=archipelago.pt
                (TensorRT: build the engine from it with scripts/export_engine.py).
Or export straight there with --out and --pt-out.
""")


def _backup(final: Path) -> Path:
    """A private copy of ``final`` under a new name: a hard link where the
    filesystem allows, else an exclusive copy. Never writes over an existing
    file (a taken name is retried with another), and a copy that fails part
    way is removed before the error goes on."""
    for _ in range(100):
        prev = final.with_name(f".{final.stem}.{uuid.uuid4().hex}.previous{final.suffix}")
        try:
            os.link(final, prev)
            return prev
        except FileExistsError:
            continue
        except OSError:
            pass  # no hard links here: copy instead
        try:
            dst = open(prev, "xb")
        except FileExistsError:
            continue
        try:
            with dst, open(final, "rb") as src:
                shutil.copyfileobj(src, dst)
            shutil.copystat(final, prev)
        except BaseException:
            prev.unlink(missing_ok=True)
            raise
        return prev
    raise OSError(f"no free backup name beside {final}")


def _publish(staged: List[tuple]) -> None:
    """Rename each (temp, final) pair into place. If one fails, every final
    already replaced gets its previous file back (or is removed if it had
    none), so the set stays whole; finals not yet replaced are not touched."""
    backups: Dict[Path, Path] = {}  # final -> a private link to its previous file
    started: List[tuple] = []
    try:
        for tmp, final in staged:
            if final.exists():
                backups[final] = _backup(final)  # registered once it is complete
            # Registered before the rename, so an interrupt (Ctrl-C) right after
            # it still rolls this file back; the temp file still being there
            # tells a rename that never happened.
            started.append((tmp, final))
            os.replace(tmp, final)
    except BaseException:
        failed = []
        for tmp, final in reversed(started):
            if os.path.lexists(tmp):
                continue  # not renamed: the final is as it was
            try:
                if final in backups:
                    os.replace(backups.pop(final), final)
                else:
                    final.unlink()
            except OSError as e:  # keep going: restore every other file
                failed.append(f"{final}: {e}")
        for prev in backups.values():  # links to finals that were never replaced
            prev.unlink(missing_ok=True)
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        if failed:
            print("could not restore: " + "; ".join(failed), file=sys.stderr)
        raise
    for prev in backups.values():
        prev.unlink(missing_ok=True)


# ── evaluate ──────────────────────────────────────────────────────────────────
def cmd_evaluate(args) -> None:
    with ad.dataset_lock(args.data, "evaluate"):  # the split and the report's folder stay put
        _evaluate(args)


def _snapshot(weights: str, stack: contextlib.ExitStack) -> Path:
    """A private copy of a weights file for the life of ``stack``; a stock name
    such as yolo11n.pt that is not a file here is returned as it is."""
    src = Path(weights)
    if not src.is_file():
        return src
    snap_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".evaluate-")))
    snap = snap_dir / src.name
    shutil.copyfile(src, snap)
    return snap


def _evaluate(args) -> None:
    cm = _classmap()
    manifest = ad.load_manifest(args.data)
    entries = [e for e in manifest["images"] if e["split"] == args.split]
    gt = {e["original"]: (e["source"], ad.entry_boxes(e)) for e in entries}
    paths = list(gt)
    report = {}
    revisions = {}
    for spec in args.model:
        name, _, weights = spec.partition("=")
        if name not in cm.MODEL_PGIE_CONFIG or not weights:
            raise SystemExit(
                f"--model {spec}: use NAME=WEIGHTS with NAME one of "
                f"{sorted(cm.MODEL_PGIE_CONFIG)}"
            )
        # Scored from a private copy, and the report names its sha256: a later
        # run replacing the file cannot change what was scored, and the report
        # matches an export (whose .pt is the same bytes) by hash, not by name.
        with contextlib.ExitStack() as snaps:
            snap = _snapshot(weights, snaps)
            revisions[spec] = _sha256(snap) if snap != Path(weights) else None
            model = _yolo(str(snap))
            preds: Dict[str, List[ad.Pred]] = {}
            for i in range(0, len(paths), PREDICT_BATCH):
                chunk = paths[i : i + PREDICT_BATCH]
                for path, res in zip(
                    chunk,
                    model.predict(
                        source=chunk,
                        imgsz=args.imgsz,
                        conf=0.01,
                        iou=0.6,
                        device=args.device,
                        verbose=False,
                        stream=True,
                        max_det=300,
                    ),
                ):
                    b = res.boxes
                    preds[path] = [
                        ad.Pred(cm.label_for_model(name, int(k))[0], float(c), x1, y1, x2, y2)
                        for (x1, y1, x2, y2), c, k in zip(
                            b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()
                        )
                    ]
            report[spec] = ad.evaluate(gt, preds, conf=args.conf)
    keys = sorted({k for r in report.values() for k in r})
    metrics = ("n_gt", "ap50", "recall", "precision", "small_recall", "type_acc")
    print(f"\n{args.split} split, {len(entries)} images; recall/precision at conf {args.conf}")
    for k in keys:
        print(f"\n  {k}")
        print("    " + f"{'model':<40}" + "".join(f"{m:>13}" for m in metrics))
        for spec, r in report.items():
            row = r.get(k, {})
            cells = "".join(
                f"{row.get(m, float('nan')):>13.3f}" if m != "n_gt" else f"{int(row.get(m, 0)):>13}"
                for m in metrics
            )
            print("    " + f"{spec[:40]:<40}" + cells)
    out = args.out or (args.data / f"evaluation_{args.split}.json")
    # One key beside the models: each model's weights as scored (None: a stock
    # model name, which Ultralytics downloads, not a file here).
    report["weights_sha256"] = revisions
    out.write_text(json.dumps(ad.json_safe(report), indent=1, allow_nan=False))
    print(f"\nwrote {out}")


def _all_dataset_steps(args) -> None:
    cmd_prepare(args)
    # --optimizer/--lr0/--freeze/--distill are for the model; the teacher keeps
    # the default training.
    teacher_args = argparse.Namespace(
        **{
            **vars(args),
            "model": args.teacher_model,
            "epochs": args.teacher_epochs,
            **{"optimizer": None, "lr0": None, "freeze": 0, "distill": None},
        }
    )
    cmd_teacher(teacher_args)
    args.abo_teacher = args.work / "runs" / "teacher" / "weights" / "best.pt"
    cmd_harmonize(args)
    cmd_train(args)


def cmd_all(args) -> None:
    _check_distill(args)
    _check_not_inside_dataset(args)
    # The dataset and both run folders are held from the COCO selection to the
    # report, so the model is trained, exported and scored on one dataset and
    # one checkpoint, and no other run changes either in between.
    with contextlib.ExitStack() as held:
        held.enter_context(ad.dataset_lock(args.data, "all"))
        held.enter_context(_run_lock(args, "teacher", "all"))
        held.enter_context(_run_lock(args, args.name, "all"))
        _recover_dataset(args.data)  # before any input is read
        args.coco_keep = cmd_fetch_coco(args)
        _all_dataset_steps(args)
        args.weights = None
        cmd_export(args)
        args.model = [
            f"coco={args.coco_baseline}",
            f"archipelago={args.work / 'runs' / args.name / 'weights' / 'best.pt'}",
        ]
        args.split, args.out = "test", None
        cmd_evaluate(args)


# ── arguments ─────────────────────────────────────────────────────────────────
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, *groups: str) -> None:
        p.add_argument("--work", type=Path, default=DEFAULT_WORK, help="working folder")
        p.add_argument("--seed", type=int, default=0)
        if "data" in groups:
            p.add_argument("--data", type=Path, help="the merged dataset (default WORK/dataset)")
        if "coco" in groups:
            p.add_argument("--coco", type=Path, help="COCO 2017 folder (default WORK/coco)")
            p.add_argument(
                "--person-images",
                type=int,
                default=4000,
                help="COCO train images with people (all boat images are kept)",
            )
            p.add_argument("--val-person-images", type=int, default=500)
        if "limit" in groups:
            p.add_argument(
                "--limit",
                type=int,
                default=0,
                help="smoke test: at most this many train images per source",
            )
        if "device" in groups:
            p.add_argument("--device", default="0", help="'0' for the first GPU, 'cpu'")
        if "train" in groups:
            p.add_argument("--epochs", type=int, default=150)
            p.add_argument(
                "--imgsz",
                type=int,
                default=768,
                help="match detector.imgsz in config/deepstream.yaml",
            )
            p.add_argument("--batch", type=int, default=16, help="-1: largest that fits")
            p.add_argument("--workers", type=int, default=8)
            p.add_argument("--patience", type=int, default=40)
            p.add_argument("--optimizer", help="e.g. SGD (default: Ultralytics' choice, 'auto')")
            p.add_argument(
                "--lr0", type=float, help="initial learning rate (default: Ultralytics')"
            )
            p.add_argument(
                "--freeze",
                type=int,
                default=0,
                help="freeze the first N layers (10: YOLO11's backbone), to keep COCO's features",
            )
            p.add_argument(
                "--distill",
                help="teacher weights for feature distillation, e.g. yolo11s.pt (COCO)",
            )
        if "harmonize" in groups:
            p.add_argument(
                "--coco-teacher",
                default="yolo11x.pt",
                help="COCO model that finds people/boats ABOships leaves unlabelled "
                "(bigger is better: it runs once, offline)",
            )
            p.add_argument(
                "--teacher-imgsz",
                type=int,
                default=1280,
                help="teacher input size; large, to see the small objects",
            )
            p.add_argument("--hi", type=float, default=0.60, help="label above this confidence")
            p.add_argument("--lo", type=float, default=0.25, help="paint out between this and --hi")

    def sds_args(p) -> None:
        p.add_argument(
            "--seadronessee",
            type=Path,
            help="also train on SeaDronesSee (CC0): the folder holding its metadata.jsonl "
            "files (the dronefreak/SeaDronesSee Hugging Face layout)",
        )
        p.add_argument("--sds-max-altitude", type=float, default=50.0, help="metres")
        p.add_argument(
            "--sds-max-pitch", type=float, default=50.0, help="degrees down; 90 = straight down"
        )
        p.add_argument(
            "--sds-frame-step",
            type=int,
            default=60,
            help="keep one video frame in this many (frames are near-copies)",
        )
        p.add_argument("--sds-crop", type=int, default=1280, help="crop size, pixels")
        p.add_argument("--sds-max-crops", type=int, default=3, help="crops per frame")

    def export_out(p) -> None:
        p.add_argument(
            "--out",
            type=Path,
            help="DeepStream ONNX, labels_archipelago.txt beside it (default "
            "WORK/export/archipelago.onnx; name vision-service/deepstream/archipelago.onnx "
            "to deploy it)",
        )
        p.add_argument(
            "--pt-out",
            type=Path,
            help="torch weights (default WORK/export/archipelago.pt; name "
            "vision-service/models/archipelago.pt to deploy it)",
        )

    p = sub.add_parser("fetch-coco", help="download COCO annotations and the chosen images")
    common(p, "coco", "limit")
    p.add_argument(
        "--reselect",
        action="store_true",
        help="choose images with --person-images/--val-person-images/--seed "
        "instead of using the recipe's selection",
    )
    p.add_argument(
        "--water-scenes",
        action="store_true",
        help="draw the training people images from COCO pictures at the water "
        "(by their captions); the val/test images stay the recipe's",
    )
    p.set_defaults(func=cmd_fetch_coco)

    def abo_split_arg(p) -> None:
        p.add_argument(
            "--abo-split",
            choices=("day", "published"),
            default="day",
            help="ABOships-PLUS split: by recording day (default: no test frame has a "
            "near-copy in training) or as published (not video-disjoint; the committed "
            "models were scored on it)",
        )

    p = sub.add_parser("prepare", help="merge ABOships-PLUS, COCO (and LaRS, SeaDronesSee)")
    common(p, "data", "coco", "limit")
    p.add_argument("--abo", type=Path, required=True, help="ABOships-PLUS.zip or its folder")
    p.add_argument(
        "--abo-extract",
        type=Path,
        help="where to extract from the zip " "(default WORK/aboships-plus)",
    )
    p.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    abo_split_arg(p)
    p.add_argument(
        "--lars",
        type=Path,
        help="also train on LaRS (its extracted v1.0.0 folder). Non-commercial "
        "licence: a model trained with it must not be published",
    )
    sds_args(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser(
        "abo-day-split", help="write the recipe's ABOships-PLUS split by recording day"
    )
    p.add_argument("--seed", type=int, default=EVAL_SPLIT_SEED, help="breaks ties only")
    p.add_argument("--out", type=Path, default=ABO_DAY_RECIPE)
    p.set_defaults(func=cmd_abo_day_split)

    p = sub.add_parser("teacher", help="train the ABOships-only teacher")
    common(p, "data", "device", "train")
    p.add_argument("--model", default="yolo11s.pt")
    p.set_defaults(func=cmd_teacher, epochs=60)

    p = sub.add_parser("harmonize", help="pseudo-label and paint out with teachers")
    common(p, "data", "device", "harmonize")
    p.add_argument("--abo-teacher", type=Path, help="the teacher step's best.pt (optional)")
    p.set_defaults(func=cmd_harmonize)

    p = sub.add_parser("train", help="train the archipelago model")
    common(p, "data", "device", "train")
    p.add_argument("--model", default="yolo11n.pt", help="start from these COCO weights")
    p.add_argument("--name", default="archipelago", help="run name")
    p.add_argument(
        "--rfs-threshold",
        type=float,
        default=0.30,
        help="classes in fewer than this share of training images are repeated "
        "(with five classes, 0.3 makes buoy and sailboat count)",
    )
    p.add_argument("--max-repeat", type=float, default=4.0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("export", help="DeepStream ONNX + labels, and the .pt")
    common(p, "data")
    p.add_argument("--weights", type=Path, help="default WORK/runs/NAME/weights/best.pt")
    p.add_argument("--name", default="archipelago")
    p.add_argument("--imgsz", type=int, default=768)
    export_out(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("evaluate", help="compare models on the test split")
    common(p, "data", "device")
    p.add_argument(
        "--model",
        action="append",
        required=True,
        help="NAME=WEIGHTS, NAME the detector.model it is (coco, archipelago, "
        "forward-watch...); repeat to compare",
    )
    p.add_argument("--split", default="test", choices=ad.SPLITS)
    p.add_argument("--imgsz", type=int, default=768)
    p.add_argument("--conf", type=float, default=0.35, help="the deployed confidence")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("all", help="every step, in order")
    common(p, "data", "coco", "limit", "device", "train", "harmonize")
    p.add_argument("--abo", type=Path, required=True)
    p.add_argument("--abo-extract", type=Path)
    abo_split_arg(p)
    p.add_argument("--lars", type=Path, help="also train on LaRS (see prepare --help)")
    sds_args(p)
    p.add_argument("--copy", action="store_true")
    p.add_argument("--reselect", action="store_true")
    p.add_argument("--water-scenes", action="store_true")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--name", default="archipelago")
    p.add_argument("--teacher-model", default="yolo11s.pt")
    p.add_argument("--teacher-epochs", type=int, default=60)
    p.add_argument("--rfs-threshold", type=float, default=0.30)
    p.add_argument("--max-repeat", type=float, default=4.0)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument(
        "--coco-baseline",
        default="yolo11n.pt",
        help="the current coco model, for the final comparison",
    )
    export_out(p)
    p.set_defaults(func=cmd_all)

    args = ap.parse_args(argv)
    for k, v in vars(args).items():  # absolute paths: steps may run from anywhere
        if isinstance(v, Path):
            setattr(args, k, v.resolve())
    for attr, default in (("data", "dataset"), ("coco", "coco"), ("abo_extract", "aboships-plus")):
        if hasattr(args, attr) and getattr(args, attr) is None:
            setattr(args, attr, args.work / default)
    if args.cmd in ("export", "all"):  # never into the deployed model folders by default
        for attr, default in (("out", "archipelago.onnx"), ("pt_out", "archipelago.pt")):
            if getattr(args, attr) is None:
                setattr(args, attr, args.work / "export" / default)
    args.func(args)


if __name__ == "__main__":
    main()
