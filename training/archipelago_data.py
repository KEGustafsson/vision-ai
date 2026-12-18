"""Dataset logic for the archipelago model: COCO person/boat images merged with
ABOships-PLUS into one YOLO dataset, harmonised so the two sources don't teach
the model contradictory things.

Pure Python (plus numpy, and OpenCV for painting): no torch or ultralytics
import, so every rule here is unit-tested in CI
(vision-service/tests/test_archipelago_data.py). The training CLI,
train_archipelago.py, runs the models and calls into this module.

WHY MERGING NEEDS MORE THAN CONCATENATION
=========================================
A detector learns from what is labelled AND from what is not: an unlabelled
object is a negative example. Concatenating the two datasets therefore teaches
three wrong lessons:

* ABOships-PLUS labels no people, so every person on a deck or in the water in
  its 9,880 images teaches "a person here is background", which is the
  man-overboard class.
* ABOships-PLUS removed every object smaller than 16x16 pixels, so distant boats
  are left in the images unlabelled and teach "a small boat is background",
  exactly where early warning matters.
* COCO labels "boat" without a type, while ABOships splits vessels into
  powerboat, sailboat and ship.

harmonize() fixes these with teacher models, in three confidence bands: a
confident teacher detection becomes a label; an uncertain one is painted out of
the image (inpainted), so it is neither a positive nor a negative example; a
weak one is left alone. Painting out is how "ignore this region" is expressed
to a YOLO trainer, which has no ignore label. A COCO-trained teacher finds the
people (and small boats) ABOships omits; an ABOships-trained teacher gives COCO
boats a type and finds buoys.

The rest: splits (ABOships-PLUS by recording day by default, see
recording_day/group_split, since its published per-image split is not
video-disjoint; the splits made here for SeaDronesSee, LaRS and data without a
published split keep each video or scene in one split), repeat-factor sampling (rare classes
such as buoy are seen more often in training), and an evaluation that scores
each source only on the classes it actually labels, so models with different
class sets compare fairly.

LaRS (optional third source, see read_lars_panoptic) adds water-level scenes
from many waters with swimmers, paddle boards and small buoys. Its licence is
non-commercial and forbids sharing: a model trained with it stays private.

SeaDronesSee (optional, see read_seadronessee) adds people in the water: drone
video of swimmers, boats and buoys, CC0. Only low, slanted views are kept (the
nearest to a camera on a boat), one frame every few seconds, and each frame is
cut into full-resolution crops around its objects (crop_windows): swimmers are a
few dozen pixels in a 4K frame and would all but vanish if the frame were shrunk.
"""

from __future__ import annotations

import contextlib
import filecmp
import hashlib
import json
import math
import os
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# ── the unified label space ────────────────────────────────────────────────────
# MUST match _AP_LABEL in vision-service/app/detector/classmap.py and
# vision-service/deepstream/labels_archipelago.txt (a test holds them together).
CLASS_NAMES = ["person", "boat", "sailboat", "ship", "buoy"]
PERSON, BOAT, SAILBOAT, SHIP, BUOY = range(5)
VESSELS = (BOAT, SAILBOAT, SHIP)

SPLITS = ("train", "val", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def norm_name(name: str) -> str:
    """Compare category names by letters and digits only, case-insensitively."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


# ABOships-PLUS publishes four superclasses (powerboat, ship, sailboat,
# stationary); the original ABOships had eleven finer ones, which some releases
# keep as category names with the superclass in `supercategory`. Both spellings
# map here. Anything else stops the run (see map_categories) rather than being
# guessed.
ABO_NAME_MAP = {
    norm_name(k): v
    for k, v in {
        "powerboat": BOAT,
        "boat": BOAT,
        "motorboat": BOAT,
        "sailboat": SAILBOAT,
        "ship": SHIP,
        "cargoship": SHIP,
        "cruiseship": SHIP,
        "ferry": SHIP,
        "militaryship": SHIP,
        "passengership": SHIP,
        "miscboat": SHIP,
        "stationary": BUOY,
        "seamark": BUOY,
        "miscellaneous floater": BUOY,
        "misc floater": BUOY,
        "floater": BUOY,
    }.items()
}

# COCO: only these two of its 80 categories are kept; the rest are not ours.
COCO_NAME_MAP = {"person": PERSON, "boat": BOAT}

# LaRS panoptic "thing" categories. Its boats carry no type (harmonize gives
# them one, as for COCO); a paddle board is a small craft to steer clear of, and
# a swimmer is a person in the water. Floats and other floating objects have no
# class here, so they are painted out rather than taught as background. Animals
# and the stuff classes (water, sky, static obstacle) are not objects of ours.
LARS_NAME_MAP = {
    norm_name(k): v
    for k, v in {
        "Boat/ship": BOAT,
        "Row boats": BOAT,
        "Paddle board": BOAT,
        "Buoy": BUOY,
        "Swimmer": PERSON,
    }.items()
}
LARS_IGNORE = {norm_name("Float"), norm_name("Other")}

# SeaDronesSee object-detection v2 classes. A swimmer is a person in the water
# and a jet ski a small craft (harmonize gives boats a type, as for COCO).
# Life-saving appliances (rings, life jackets) have no class here, so they are
# painted out like LaRS floats.
SDS_NAME_MAP = {
    norm_name(k): v
    for k, v in {"swimmer": PERSON, "boat": BOAT, "jetski": BOAT, "buoy": BUOY}.items()
}
SDS_IGNORE = {norm_name("life_saving_appliances")}


# ── boxes ──────────────────────────────────────────────────────────────────────
@dataclass
class Box:
    """A labelled box in image pixels."""

    cls: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class Det(Box):
    """A model detection: a box with a confidence."""

    conf: float = 0.0


def _inter(a: Box, b: Box) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    return w * h if w > 0 and h > 0 else 0.0


def iou(a: Box, b: Box) -> float:
    inter = _inter(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def ioa(a: Box, b: Box) -> float:
    """Intersection over the area of ``a``: how much of ``a`` lies inside ``b``."""
    return _inter(a, b) / a.area if a.area > 0 else 0.0


# ── reading COCO-format annotations ────────────────────────────────────────────
@dataclass
class ImageRecord:
    key: str  # unique name in the merged dataset
    source: str  # "abo" | "coco" | "lars" | "sds" (SeaDronesSee)
    path: Path  # the original image file
    width: int
    height: int
    boxes: List[Box]
    split: Optional[str] = None  # train | val | test, set by the reader or assign_splits
    group: str = ""  # splits made here keep a group together (published splits may not)
    small_person: bool = False  # COCO: holds a person under 1% of the frame
    ignore: List[Box] = field(default_factory=list)  # labelled objects with no class of ours


def map_categories(
    categories: Sequence[dict],
    name_map: Dict[str, int],
    strict: bool,
) -> Dict[int, Optional[int]]:
    """COCO category id → unified class id (None: not one of ours).

    ``strict``: an unknown category is an error, listing every unknown name, so a
    dataset release with renamed classes cannot silently lose a class.
    """
    out: Dict[int, Optional[int]] = {}
    unknown = []
    for cat in categories:
        cls = name_map.get(norm_name(cat.get("name", "")))
        if cls is None and cat.get("supercategory"):
            cls = name_map.get(norm_name(cat["supercategory"]))
        if cls is None and strict:
            unknown.append(cat.get("name"))
        out[int(cat["id"])] = cls
    if unknown:
        raise ValueError(
            f"unknown categories {sorted(unknown)}; add them to ABO_NAME_MAP in "
            "training/archipelago_data.py (mapped to one of " + ", ".join(CLASS_NAMES) + ")"
        )
    return out


def split_from_name(path: Path) -> Optional[str]:
    """A split named in an annotation file's name (instances_val2017, train.json...)."""
    stem = path.stem.lower()
    for split, words in (("train", ("train",)), ("val", ("val", "valid")), ("test", ("test",))):
        if any(re.search(rf"(^|[^a-z]){w}", stem) for w in words):
            return split
    return None


def read_coco_json(
    path: Path,
    source: str,
    name_map: Dict[str, int],
    strict: bool,
    resolve: Callable[[str, Path], Optional[Path]],
    keep_keys: Optional[set] = None,
) -> Tuple[List[ImageRecord], dict]:
    """Read one COCO-format annotation file into ImageRecords.

    Images with a crowd annotation of a kept class are dropped: a crowd region
    holds people (or boats) that are not individually labelled, which would
    teach "background" for them. Images that cannot be found are counted, not
    fatal here; the caller decides how many is too many. ``keep_keys`` limits
    the read to those record keys (a saved selection), skipping the rest unseen.
    """
    data = json.loads(Path(path).read_text())
    catmap = map_categories(data.get("categories", []), name_map, strict)
    anns: Dict[int, List[dict]] = {}
    for a in data.get("annotations", []):
        anns.setdefault(int(a["image_id"]), []).append(a)
    split = split_from_name(Path(path))
    records: List[ImageRecord] = []
    stats = {"images": 0, "missing": 0, "crowd": 0, "boxes": 0, "file": str(path)}
    for img in data.get("images", []):
        iid = int(img["id"])
        key = coco_key(source, img["file_name"])
        if keep_keys is not None and key not in keep_keys:
            continue
        w, h = int(img["width"]), int(img["height"])
        boxes: List[Box] = []
        crowd = False
        small_person = False
        for a in anns.get(iid, []):
            cls = catmap.get(int(a["category_id"]))
            if cls is None:
                continue
            if a.get("iscrowd"):
                crowd = True
                break
            x, y, bw, bh = (float(v) for v in a["bbox"])
            # Not clipped to the stated size here: ABOships-PLUS states wrong image
            # sizes (box-sized), so clipping waits for fix_image_sizes.
            box = Box(cls, max(0.0, x), max(0.0, y), x + bw, y + bh)
            if box.x2 - box.x1 < 1 or box.y2 - box.y1 < 1:
                continue
            if cls == PERSON and box.area < 0.01 * w * h:
                small_person = True
            boxes.append(box)
        if crowd:
            stats["crowd"] += 1
            continue
        file = resolve(img["file_name"], Path(path).parent)
        if file is None:
            stats["missing"] += 1
            continue
        records.append(
            ImageRecord(
                key=key,
                source=source,
                path=file,
                width=w,
                height=h,
                boxes=boxes,
                split=split,
                small_person=small_person,
            )
        )
        stats["images"] += 1
        stats["boxes"] += len(boxes)
    return records, stats


def read_lars_panoptic(
    path: Path, resolve: Callable[[str, Path], Optional[Path]]
) -> Tuple[List[ImageRecord], dict]:
    """Read one LaRS ``panoptic_annotations.json`` (its train or val split).

    Each panoptic segment carries a COCO bbox; "thing" segments of LARS_NAME_MAP
    become boxes, LARS_IGNORE ones become ignore regions (painted out by
    harmonize), the rest is skipped. As for COCO, an image with a crowd segment
    of an object category is dropped: a crowd region holds objects that are not
    individually labelled. ``split`` is the LaRS split (its folder name); LaRS's
    own test labels are not published, so only train and val are read.
    """
    data = json.loads(Path(path).read_text())
    cats = {int(c["id"]): norm_name(c.get("name", "")) for c in data.get("categories", [])}
    images = {int(im["id"]): im for im in data.get("images", [])}
    split = Path(path).parent.name
    records: List[ImageRecord] = []
    stats = {"images": 0, "missing": 0, "crowd": 0, "boxes": 0, "ignored": 0, "file": str(path)}
    for a in data.get("annotations", []):
        img = images[int(a["image_id"])]
        boxes: List[Box] = []
        ignore: List[Box] = []
        crowd = False
        for s in a.get("segments_info", []):
            name = cats.get(int(s["category_id"]), "")
            cls = LARS_NAME_MAP.get(name)
            if cls is None and name not in LARS_IGNORE:
                continue
            if s.get("iscrowd"):
                crowd = True
                break
            x, y, bw, bh = (float(v) for v in s["bbox"])
            box = Box(-1 if cls is None else cls, max(0.0, x), max(0.0, y), x + bw, y + bh)
            if box.x2 - box.x1 < 1 or box.y2 - box.y1 < 1:
                continue
            (boxes if cls is not None else ignore).append(box)
        if crowd:
            stats["crowd"] += 1
            continue
        file = resolve(img["file_name"], Path(path).parent)
        if file is None:
            stats["missing"] += 1
            continue
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(img["file_name"]).stem)
        records.append(
            ImageRecord(
                key=f"lars_{stem}",
                source="lars",
                path=file,
                width=int(img["width"]),
                height=int(img["height"]),
                boxes=boxes,
                split=split,
                ignore=ignore,
            )
        )
        stats["images"] += 1
        stats["boxes"] += len(boxes)
        stats["ignored"] += len(ignore)
    return records, stats


def read_seadronessee(
    files: Sequence[Path],
    max_altitude: float = 50.0,
    max_pitch: float = 50.0,
    frame_step: int = 60,
) -> Tuple[List[ImageRecord], dict]:
    """Read SeaDronesSee object-detection frames from its ``metadata.jsonl`` files.

    The layout is the Hugging Face mirror's (dronefreak/SeaDronesSee, built from
    the official release): one ``metadata.jsonl`` per image folder, each line a
    frame with its flight data (``altitude_m``; ``gimbal_pitch_deg``, 0 = level,
    90 = straight down) and ``objects`` (COCO ``[x, y, w, h]`` boxes and
    category names).

    Kept: frames flown below ``max_altitude`` metres with the camera tilted less
    than ``max_pitch`` degrees down, the nearest a drone comes to a camera on a
    boat; frames without flight data are dropped. Video frames are thinned to
    the first of every ``frame_step`` frames of each video, since neighbouring
    frames are near-copies. ``group`` is the video, so a video never straddles
    splits; the published train/val split shares videos, so it is not used and
    ``split`` is left for split_seadronessee. An unknown category is an error.
    """
    stats = {"frames": 0, "view": 0, "thinned": 0, "images": 0, "boxes": 0}
    stats.update({"ignored": 0, "missing": 0})
    frames: List[Tuple[Path, dict]] = []
    for f in files:
        folder = Path(f).parent
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            stats["frames"] += 1
            alt, pitch = m.get("altitude_m"), m.get("gimbal_pitch_deg")
            if alt is None or pitch is None or alt >= max_altitude or pitch >= max_pitch:
                stats["view"] += 1
                continue
            frames.append((folder, m))
    chosen: Dict[tuple, Tuple[Path, dict]] = {}
    for folder, m in sorted(frames, key=lambda x: (x[1].get("frame_no") or 0, x[1]["file_name"])):
        video, no = str(m.get("source") or ""), m.get("frame_no")
        if no is not None and video:
            slot: tuple = (video, int(no) // max(1, frame_step))
        else:
            slot = (str(folder), m["file_name"])
        chosen.setdefault(slot, (folder, m))
    stats["thinned"] = len(frames) - len(chosen)
    records: List[ImageRecord] = []
    for folder, m in chosen.values():
        path = folder / m["file_name"]
        if not path.is_file():
            stats["missing"] += 1
            continue
        objects = m.get("objects") or {}
        boxes: List[Box] = []
        ignore: List[Box] = []
        for name, (x, y, bw, bh) in zip(objects.get("category", []), objects.get("bbox", [])):
            cls = SDS_NAME_MAP.get(norm_name(name))
            if cls is None and norm_name(name) not in SDS_IGNORE:
                raise ValueError(
                    f"unknown SeaDronesSee category {name!r} in {folder}; add it to "
                    "SDS_NAME_MAP or SDS_IGNORE in training/archipelago_data.py"
                )
            box = Box(-1 if cls is None else cls, max(0.0, x), max(0.0, y), x + bw, y + bh)
            if box.x2 - box.x1 < 1 or box.y2 - box.y1 < 1:
                continue
            (boxes if cls is not None else ignore).append(box)
        w, h = image_size(path)
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)
        video, no = str(m.get("source") or ""), m.get("frame_no")
        records.append(
            ImageRecord(
                key=f"sds_{folder.parent.name}_{stem}",
                source="sds",
                path=path,
                width=w,
                height=h,
                boxes=boxes,
                group=video if (video and no is not None) else f"still:{stem}",
                ignore=ignore,
            )
        )
        stats["images"] += 1
        stats["boxes"] += len(boxes)
        stats["ignored"] += len(ignore)
    records.sort(key=lambda r: r.key)
    return records, stats


def image_size(path: Path) -> Tuple[int, int]:
    """(width, height) of a PNG or JPEG from its header, without decoding it."""
    import struct

    with open(path, "rb") as f:
        head = f.read(26)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)
        if head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                marker = f.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    break
                if marker[1] in (0xD8, 0x01) or 0xD0 <= marker[1] <= 0xD7:
                    continue
                (length,) = struct.unpack(">H", f.read(2))
                if 0xC0 <= marker[1] <= 0xCF and marker[1] not in (0xC4, 0xC8, 0xCC):
                    _, h, w = struct.unpack(">BHH", f.read(5))
                    return int(w), int(h)
                f.seek(length - 2, 1)
    import cv2  # anything else: decode it

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image {path}")
    return int(img.shape[1]), int(img.shape[0])


def fix_image_sizes(records: Sequence[ImageRecord]) -> int:
    """Take each image's size from the file, clip its boxes to it, drop slivers.

    ABOships-PLUS's annotation files state wrong sizes (each image's "width" and
    "height" are box-sized, while the frames are 1280x720), and YOLO labels are
    normalised by the size, so the file is the only trustworthy source.
    Returns how many records had a wrong size.
    """
    fixed = 0
    for r in records:
        w, h = image_size(r.path)
        if (w, h) != (r.width, r.height):
            fixed += 1
            r.width, r.height = w, h
        kept = []
        for b in r.boxes:
            b.x1, b.y1 = max(0.0, b.x1), max(0.0, b.y1)
            b.x2, b.y2 = min(float(w), b.x2), min(float(h), b.y2)
            if b.x2 - b.x1 >= 1 and b.y2 - b.y1 >= 1:
                kept.append(b)
        r.boxes = kept
    return fixed


def image_resolver(roots: Sequence[Path]) -> Callable[[str, Path], Optional[Path]]:
    """Find an image named in an annotation file.

    Tries the name relative to the annotation file's folder (and its parent and
    images/ subfolder), then relative to each root, then by base name anywhere
    under the roots: the one file of that name, or, when several share it, the
    one whose trailing path components equal the name's (None unless exactly
    one does). The base-name index is built once, on first need.
    """
    index: Dict[str, List[Path]] = {}

    def build() -> None:
        for root in roots:
            for p in Path(root).rglob("*"):
                if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                    index.setdefault(p.name, []).append(p)

    def resolve(file_name: str, ann_dir: Path) -> Optional[Path]:
        rel = Path(file_name)
        for base in [
            ann_dir,
            ann_dir.parent,
            ann_dir / "images",
            ann_dir.parent / "images",
            *roots,
        ]:
            cand = Path(base) / rel
            if cand.is_file():
                return cand
        if not index:
            build()
        hits = index.get(rel.name, [])
        if len(hits) == 1:
            return hits[0]
        # Several with that name: the one whose path ends with the name's
        # components (whole folder names, not a string suffix), if only one does.
        n = len(rel.parts)
        ends = [hit for hit in hits if hit.parts[-n:] == rel.parts]
        return ends[0] if len(ends) == 1 else None

    return resolve


def is_coco_json(path: Path) -> bool:
    """Whether ``path`` is a COCO-format annotation file (images, annotations, categories)."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096).decode("utf-8", "ignore")
    except OSError:
        return False
    if not any(k in head for k in ('"images"', '"annotations"', '"categories"')):
        return False
    try:
        data = json.loads(Path(path).read_text())
    except (ValueError, OSError):
        return False
    return isinstance(data, dict) and {"images", "annotations", "categories"} <= set(data)


def find_coco_jsons(root: Path) -> List[Path]:
    """Every COCO-format annotation file under ``root``."""
    return [p for p in sorted(Path(root).rglob("*.json")) if is_coco_json(p)]


# ── choosing the COCO images ───────────────────────────────────────────────────
def select_coco(
    records: Sequence[ImageRecord],
    person_images: int,
    seed: int,
    small_person_share: float = 0.5,
    prefer: Optional[set] = None,
) -> List[ImageRecord]:
    """Every COCO image with a boat, plus ``person_images`` with people.

    Half of the person images (``small_person_share``) are drawn from those
    holding a person under 1% of the frame: a person in the water seen from a
    boat is small, and COCO is dominated by large, near people.

    ``prefer`` (record keys, e.g. water_scene_keys) draws the person images from
    those first, by the same small-person rule, and tops up from the rest only
    if they run short. Without it the choice is exactly as before.
    """
    rng = random.Random(seed)
    boats = [r for r in records if any(b.cls == BOAT for b in r.boxes)]
    has_boat = {id(r) for r in boats}
    people = [r for r in records if id(r) not in has_boat and any(b.cls == PERSON for b in r.boxes)]
    people.sort(key=lambda r: r.key)
    rng.shuffle(people)

    def pick(pool: List[ImageRecord], n: int) -> List[ImageRecord]:
        n_small = int(round(n * small_person_share))
        small = [r for r in pool if r.small_person][:n_small]
        chosen = set(id(r) for r in small)
        rest = [r for r in pool if id(r) not in chosen][: max(0, n - len(small))]
        return small + rest

    if prefer is None:
        picked = pick(people, person_images)
    else:
        picked = pick([r for r in people if r.key in prefer], person_images)
        others = [r for r in people if r.key not in prefer]
        picked += pick(others, person_images - len(picked))
    return sorted(boats + picked, key=lambda r: r.key)


# Caption words that put a COCO picture at the water: swimming, surfing,
# paddling, a beach, a pier. Words, not pixels: a few pictures are beside a river
# rather than on it, which still shows people against water.
WATER_WORDS = re.compile(
    r"\b(sea|ocean|beach|waves?|surf\w*|swim\w*|lake|river|kayak\w*|canoe\w*|paddl\w*"
    r"|harbou?r|pier|shore|raft\w*|in the water|on the water)\b"
)


def coco_key(source: str, file_name: str) -> str:
    """The record key read_coco_json gives an image."""
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(file_name).with_suffix("").as_posix())
    return f"{source}_{stem.replace('/', '_')}"


def water_scene_keys(captions: dict, source: str = "coco", min_captions: int = 2) -> set:
    """Keys of the images that at least ``min_captions`` of their (five) COCO
    captions place at the water (WATER_WORDS). Asking two captioners to agree
    drops pictures where water is a passing word ("a poster of the sea")."""
    hits: Dict[int, int] = {}
    for a in captions.get("annotations", []):
        if WATER_WORDS.search(str(a.get("caption", "")).lower()):
            hits[int(a["image_id"])] = hits.get(int(a["image_id"]), 0) + 1
    return {
        coco_key(source, img["file_name"])
        for img in captions.get("images", [])
        if hits.get(int(img["id"]), 0) >= min_captions
    }


# ── splits ─────────────────────────────────────────────────────────────────────
_FRAME_SUFFIX = re.compile(r"[_\-. ]*\d+$")


def sequence_key(name: str) -> str:
    """The video a frame came from: its name without the trailing frame number."""
    stem = Path(name).stem
    return _FRAME_SUFFIX.sub("", stem) or stem


def _bucket(text: str, seed: int) -> float:
    digest = hashlib.sha1(f"{seed}:{text}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def assign_splits(
    records: Sequence[ImageRecord],
    ratios: Tuple[float, float] = (0.70, 0.15),
    seed: int = 0,
    min_groups: int = 20,
    block: int = 40,
) -> None:
    """Give every record without a split one, keeping each video in one split.

    Records that already have a split keep it: ABOships-PLUS's published
    train/val/test files set one for every image (prepare then moves its frames
    to the recording-day split, unless --abo-split published). This applies only to frames read without a
    split (an annotation file whose name names none). Such frames are 15 s apart
    from whole-day videos: neighbours look alike, so a frame-level random split
    would put near-copies of test frames in training and overstate accuracy.
    Frames are grouped by video (name minus frame number). If names carry no
    usable video id (fewer than ``min_groups`` groups), runs of ``block``
    consecutive frames (10 min at one frame per 15 s) are grouped instead. Each
    group goes to train/val/test by a stable hash, so re-running gives the same
    split.
    """
    todo = [r for r in records if r.split is None]
    groups = {sequence_key(r.path.name) for r in todo}
    if len(groups) >= min_groups:
        for r in todo:
            r.group = sequence_key(r.path.name)
    else:
        for i, r in enumerate(sorted(todo, key=lambda r: r.path.name)):
            r.group = f"block{i // block}"
    train, val = ratios
    for r in todo:
        b = _bucket(f"{r.source}:{r.group}", seed)
        r.split = "train" if b < train else "val" if b < train + val else "test"


_DAY = re.compile(r"^(\d{8})\d{4}")


def recording_day(name: str) -> str:
    """The day an ABOships-PLUS frame was recorded (``201806260801_003.png`` ->
    ``20180626``). Its "videos" are consecutive ~12 min pieces of one day's
    recording, so frames of one day look alike across pieces. Names without a
    date fall back to :func:`sequence_key`."""
    m = _DAY.match(Path(name).stem)
    return m.group(1) if m else sequence_key(name)


def group_split(
    sizes: Dict[str, int], ratios: Tuple[float, float] = (0.70, 0.15), seed: int = 0
) -> Dict[str, List[str]]:
    """Put whole groups in train/val/test, as close to ``ratios`` by size as they go.

    ``sizes`` maps each group (a recording day, say) to its number of frames.
    With up to 20 groups every choice is tried: first the test groups whose
    frames come closest to the test share, then from the rest the val groups
    closest to the val share; the rest train. Ties go to a stable hash of the
    choice and ``seed``. With more groups they are dealt, in hash order, to
    whichever split is furthest below its share. No group is ever split.
    """
    names = sorted(sizes)
    total = sum(sizes.values())
    want = {"train": ratios[0] * total, "val": ratios[1] * total}
    want["test"] = total - want["train"] - want["val"]
    if len(names) <= 20:

        def closest(pool: List[str], target: float) -> List[str]:
            best: Tuple[float, float] = (math.inf, math.inf)
            pick: List[str] = []
            for mask in range(1, 1 << len(pool)):
                chosen = [g for i, g in enumerate(pool) if mask >> i & 1]
                key = (abs(sum(sizes[g] for g in chosen) - target), _bucket(",".join(chosen), seed))
                if key < best:
                    best, pick = key, chosen
            return pick

        test = closest(names, want["test"])
        rest = [g for g in names if g not in test]
        val = closest(rest, want["val"])
        train = [g for g in rest if g not in val]
        return {"train": train, "val": sorted(val), "test": sorted(test)}
    got = {s: 0 for s in SPLITS}
    out: Dict[str, List[str]] = {s: [] for s in SPLITS}
    for g in sorted(names, key=lambda g: _bucket(g, seed)):
        s = max(SPLITS, key=lambda s: want[s] - got[s])
        out[s].append(g)
        got[s] += sizes[g]
    return {s: sorted(v) for s, v in out.items()}


def split_coco_val(records: Sequence[ImageRecord], seed: int = 0) -> None:
    """COCO's own val2017 images: half to val, half to test, by a stable hash."""
    for r in records:
        if r.split == "val":
            r.split = "val" if _bucket(r.key, seed) < 0.5 else "test"


def split_lars(
    records: Sequence[ImageRecord], test: float = 0.20, val: float = 0.10, seed: int = 0
) -> None:
    """LaRS splits: its whole val split is test; of its train split, scenes go
    ``test`` to test, ``val`` to val and the rest to train, by a stable hash.

    LaRS's own test labels are not published, so its val split plus a share of
    train scenes stands in for a test set. Frames are grouped by scene (name
    minus frame number), so near-copies never straddle train and test.
    """
    for r in records:
        r.group = sequence_key(r.path.name)
        if r.split == "val":
            r.split = "test"
            continue
        r.split = _scene_split("lars", r.group, test, val, seed)


def split_seadronessee(
    records: Sequence[ImageRecord], test: float = 0.20, val: float = 0.10, seed: int = 0
) -> None:
    """SeaDronesSee splits: whole videos (``group``) go ``test`` to test, ``val``
    to val and the rest to train, by a stable hash.

    Its published test labels are withheld, and its train and val splits share
    videos, so neither is a fair test; this split is made afresh by video.
    """
    for r in records:
        r.split = _scene_split("sds", r.group, test, val, seed)


def _scene_split(source: str, group: str, test: float, val: float, seed: int) -> str:
    b = _bucket(f"{source}:{group}", seed)
    return "test" if b < test else "val" if b < test + val else "train"


# ── full-resolution crops ──────────────────────────────────────────────────────
def crop_windows(
    width: int, height: int, boxes: Sequence[Box], size: int = 1280, max_crops: int = 3
) -> List[Tuple[int, int, int, int]]:
    """Up to ``max_crops`` windows of ``size`` x ``size`` pixels covering the objects.

    Seen from a drone, a swimmer is a few dozen pixels in a 4K frame; shrunk to
    the training size with the rest of the frame it would be a few pixels. A
    crop keeps it at full resolution, the size a distant swimmer is seen by a
    boat's camera. Windows are centred on objects not yet wholly inside a window,
    people first, then larger objects; they are kept inside the image. A frame
    no larger than ``size`` is one window; a frame with no objects gets one
    centred window (it still shows sea).
    """
    cw, ch = min(size, width), min(size, height)
    if (cw, ch) == (width, height):
        return [(0, 0, width, height)]

    def at(cx: float, cy: float) -> Tuple[int, int, int, int]:
        x0 = int(min(max(0.0, round(cx - cw / 2)), width - cw))
        y0 = int(min(max(0.0, round(cy - ch / 2)), height - ch))
        return (x0, y0, x0 + cw, y0 + ch)

    if not boxes:
        return [at(width / 2, height / 2)]
    windows: List[Tuple[int, int, int, int]] = []
    for b in sorted(boxes, key=lambda b: (b.cls != PERSON, -b.area, b.x1, b.y1)):
        inside = any(
            w[0] <= b.x1 and w[1] <= b.y1 and b.x2 <= w[2] and b.y2 <= w[3] for w in windows
        )
        if inside:
            continue
        windows.append(at((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2))
        if len(windows) >= max_crops:
            break
    return windows


def crop_boxes(
    boxes: Sequence[Box],
    ignore: Sequence[Box],
    window: Tuple[int, int, int, int],
    min_visible: float = 0.6,
) -> Tuple[List[Box], List[Box]]:
    """Labels and ignore regions moved into ``window``'s coordinates.

    A label cut by the window edge stays a label if at least ``min_visible`` of
    it is inside; less than that, it becomes an ignore region (painted out), so
    a sliver of a swimmer teaches neither "swimmer" nor "sea".
    """
    x0, y0, x1, y1 = window

    def clip(b: Box) -> Optional[Box]:
        c = Box(
            b.cls, max(b.x1, x0) - x0, max(b.y1, y0) - y0, min(b.x2, x1) - x0, min(b.y2, y1) - y0
        )
        return c if c.x2 - c.x1 >= 1 and c.y2 - c.y1 >= 1 else None

    kept: List[Box] = []
    out_ignore: List[Box] = []
    for b in boxes:
        c = clip(b)
        if c is None:
            continue
        if c.area >= min_visible * b.area:
            kept.append(c)
        else:
            out_ignore.append(Box(-1, c.x1, c.y1, c.x2, c.y2))
    for b in ignore:
        c = clip(b)
        if c is not None:
            out_ignore.append(Box(-1, c.x1, c.y1, c.x2, c.y2))
    return kept, out_ignore


# ── writing the YOLO dataset ───────────────────────────────────────────────────
def yolo_lines(boxes: Iterable[Box], width: int, height: int) -> List[str]:
    """YOLO label lines: class cx cy w h, normalised to the image size."""
    lines = []
    for b in boxes:
        x1, y1 = max(0.0, b.x1), max(0.0, b.y1)
        x2, y2 = min(float(width), b.x2), min(float(height), b.y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(
            f"{b.cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def _place(src: Path, dest: Path, copy: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    if copy:
        shutil.copy2(src, dest)
    else:
        os.symlink(Path(src).resolve(), dest)


def write_dataset(
    records: Sequence[ImageRecord],
    out: Path,
    copy: bool = False,
    meta: Optional[dict] = None,
    final: Optional[Path] = None,
) -> dict:
    """Write images/, labels/, manifest.json and data.yaml under ``out``.

    Images are symlinked (or copied with ``copy``). The manifest keeps every
    image's original boxes, so harmonising can be re-run from scratch. ``final``
    is where the dataset will live when ``out`` is a staging folder: data.yaml
    names it.
    """
    out = Path(out)
    used: set = set()  # every key given so far, suffixed ones included
    entries = []
    for r in records:
        key = r.key
        n = 0
        while key in used:  # two sources or folders with one file name
            n += 1
            key = f"{r.key}_{n}"
        used.add(key)
        ext = r.path.suffix.lower() or ".jpg"
        img = out / "images" / r.split / f"{key}{ext}"
        _place(r.path, img, copy)
        lbl = out / "labels" / r.split / f"{key}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(
            "\n".join(yolo_lines(r.boxes, r.width, r.height)) + ("\n" if r.boxes else "")
        )
        entries.append(
            {
                "key": key,
                "source": r.source,
                "split": r.split,
                "group": r.group,
                "image": img.relative_to(out).as_posix(),
                "original": str(Path(r.path).absolute()),
                "width": r.width,
                "height": r.height,
                "boxes": [
                    [b.cls, round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2)]
                    for b in r.boxes
                ],
            }
        )
        if r.ignore:
            entries[-1]["ignore"] = [
                [round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2)] for b in r.ignore
            ]
    manifest = {"classes": CLASS_NAMES, "copy": copy, **(meta or {}), "images": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    write_data_yaml(out, train="images/train", root=final)
    return manifest


def write_data_yaml(
    out: Path,
    train: str,
    name: str = "data.yaml",
    val: str = "images/val",
    test: str = "images/test",
    root: Optional[Path] = None,
) -> Path:
    """Write ``name`` in ``out``; its dataset path is ``root`` (default ``out``)."""
    import yaml

    path = Path(out) / name
    path.write_text(
        yaml.safe_dump(
            {
                "path": str(Path(root or out).resolve()),
                "train": train,
                "val": val,
                "test": test,
                "names": {i: n for i, n in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        )
    )
    return path


def load_manifest(out: Path) -> dict:
    manifest = json.loads((Path(out) / "manifest.json").read_text())
    if manifest.get("classes") != CLASS_NAMES:
        raise SystemExit(
            f"{out}/manifest.json was written for classes "
            f"{manifest.get('classes')}, not {CLASS_NAMES}; run prepare again"
        )
    return manifest


def entry_boxes(entry: dict) -> List[Box]:
    return [Box(int(c), x1, y1, x2, y2) for c, x1, y1, x2, y2 in entry["boxes"]]


def entry_ignore(entry: dict) -> List[Box]:
    """A manifest entry's ignore regions (labelled objects with no class of ours)."""
    return [Box(-1, x1, y1, x2, y2) for x1, y1, x2, y2 in entry.get("ignore", [])]


def label_file(out: Path, entry: dict) -> Path:
    return Path(out) / "labels" / entry["split"] / f"{entry['key']}.txt"


def image_file(out: Path, entry: dict) -> Path:
    return Path(out) / entry["image"]


REPEAT_TAG = "__rep"
# Two things guard a dataset. The lock (``dataset_lock``) is an operating-system
# file lock beside the dataset, held for as long as a step uses it, so two runs
# never use one dataset at once; the system drops it when a run ends, however
# it ends. The marker (``mark_writing``) records a rewrite in progress: a step
# that rewrites labels or images in place (teacher's restore, harmonize,
# train's repeats) writes it first and removes it when done, so a run that
# stopped part way leaves it, and train refuses that mixed dataset.
HARMONIZE_MARKER = ".harmonize_incomplete"
_HELD: Dict[str, int] = {}  # lock path -> open file this process locks it with


def lock_path(out: Path) -> Path:
    """The dataset's lock file: beside it, so it outlives prepare replacing the dataset."""
    out = Path(out).absolute()
    return out.parent / f".{out.name}.lock"


def _try_lock(fd: int) -> bool:
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


@contextlib.contextmanager
def dataset_lock(
    out: Path, step: str, what: str = "this dataset", lock_file: Optional[Path] = None
) -> Iterator[None]:
    """Hold the dataset (or another path, named by ``what``) for ``step``;
    refuse at once if another run holds it. ``lock_file`` replaces the default
    lock file beside ``out``.

    Re-entrant within one process, so ``all`` can hold it across its steps.
    """
    path = Path(lock_file) if lock_file else lock_path(out)
    if str(path) in _HELD:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    held = False
    try:
        if not _try_lock(fd):
            raise SystemExit(f"{out}: {_holder(fd)} is using {what}; wait for it to finish")
        held = True
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)  # msvcrt locks the byte at the start of the file
        os.write(fd, f"{step} (pid {os.getpid()})".encode())
        _HELD[str(path)] = fd
        yield
    finally:
        if held:
            _HELD.pop(str(path), None)
        os.close(fd)  # closing the file releases the lock


def _holder(fd: int) -> str:
    """Who holds the lock, as its holder wrote it; only for the message."""
    try:
        return os.read(fd, 200).decode(errors="replace").strip() or "another run"
    except OSError:  # Windows refuses reading the byte another process locks
        return "another run"


def _need_lock(out: Path) -> None:
    if str(lock_path(out)) not in _HELD:
        raise RuntimeError(f"{out}: rewritten without holding dataset_lock")


def dataset_mark(out: Path) -> Optional[str]:
    """The step that left a rewrite unfinished, or None if there is none."""
    m = Path(out) / HARMONIZE_MARKER
    if not m.is_file():
        return None
    parts = m.read_text().split()
    if len(parts) == 4 and parts[1].isdigit():  # the "step pid id phase" format
        return None if parts[3] == "reading" else parts[0]
    if len(parts) == 1:
        return parts[0]
    return "harmonize"  # the first format: free text written by harmonize


def mark_writing(out: Path, step: str) -> None:
    """``step`` starts rewriting labels or images in place (needs the lock)."""
    _need_lock(out)
    (Path(out) / HARMONIZE_MARKER).write_text(step + "\n")


def mark_done(out: Path) -> None:
    """The rewrite finished: the dataset is whole again (needs the lock)."""
    _need_lock(out)
    (Path(out) / HARMONIZE_MARKER).unlink(missing_ok=True)


def check_trainable(out: Path) -> None:
    """Refuse a dataset that teacher or harmonize left part rewritten."""
    step = dataset_mark(out)
    if step and step != "train":  # train redoes its own repeats
        raise SystemExit(
            f"{out}: {step} did not finish (it left {HARMONIZE_MARKER}), so labels and "
            "images are part rewritten; run harmonize again before train"
        )


def clear_repeats(out: Path) -> int:
    """Remove the extra training copies make_repeats wrote; returns how many."""
    n = 0
    for sub in ("images", "labels"):
        for p in (Path(out) / sub / "train").glob(f"*{REPEAT_TAG}*"):
            p.unlink()
            n += sub == "images"
    return n


def restore(out: Path, manifest: dict) -> None:
    """Put every label and image back as prepare wrote it.

    Harmonising and repeat sampling both start from here, so either can be
    re-run with other settings without preparing the dataset again. The
    harmonize report goes too: the labels are no longer harmonised.
    """
    clear_repeats(out)
    (Path(out) / "harmonize_report.json").unlink(missing_ok=True)
    for e in manifest["images"]:
        lbl = label_file(out, e)
        lines = yolo_lines(entry_boxes(e), e["width"], e["height"])
        lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        img = image_file(out, e)
        if img.is_symlink() and manifest.get("copy") is False:
            continue
        if img.is_file() and not img.is_symlink() and manifest.get("copy"):
            # A copy is kept only if it is byte-for-byte the original (a painted
            # one differs); timestamps prove nothing either way.
            if filecmp.cmp(img, e["original"], shallow=False):
                continue
        _place(Path(e["original"]), img, bool(manifest.get("copy")))


def label_classes(path: Path) -> List[int]:
    """The class ids in a YOLO label file."""
    if not path.is_file():
        return []
    return [int(line.split()[0]) for line in path.read_text().splitlines() if line.strip()]


def make_repeats(out: Path, manifest: dict, counts: Dict[str, int]) -> int:
    """Add ``counts[key] - 1`` extra copies of each training image (and its label).

    The copies are symlinks named <key>__rep<k>, so every trainer sees them as
    ordinary images; clear_repeats removes them. Returns how many were added.
    """
    added = 0
    for e in manifest["images"]:
        if e["split"] != "train":
            continue
        img, lbl = image_file(out, e), label_file(out, e)
        target = img.resolve()
        for k in range(1, counts.get(e["key"], 1)):
            rep = img.with_name(f"{e['key']}{REPEAT_TAG}{k}{img.suffix}")
            if rep.is_symlink() or rep.exists():
                rep.unlink()
            os.symlink(target, rep)
            shutil.copyfile(lbl, lbl.with_name(f"{e['key']}{REPEAT_TAG}{k}.txt"))
            added += 1
    return added


def class_counts(entries: Iterable[dict]) -> Dict[str, Dict[str, int]]:
    """Boxes per class, per split and source, for the summary prepare prints."""
    out: Dict[str, Dict[str, int]] = {}
    for e in entries:
        row = out.setdefault(
            f"{e['split']}/{e['source']}", {"images": 0, **{n: 0 for n in CLASS_NAMES}}
        )
        row["images"] += 1
        for b in e["boxes"]:
            row[CLASS_NAMES[int(b[0])]] += 1
    return out


# ── harmonising the two sources with teachers ─────────────────────────────────
@dataclass
class Bands:
    """Teacher-confidence bands: >= hi is a label, >= lo is painted out."""

    hi: float = 0.60
    lo: float = 0.25
    match_iou: float = 0.50  # a teacher box IS a labelled box above this IoU
    novel_iou: float = 0.30  # a teacher box is NEW below this IoU with every label
    subtype_conf: float = 0.40  # least confidence to give a COCO boat a type
    protect: float = 0.10  # never paint over more than this share of a label


@dataclass
class Harmonized:
    boxes: List[Box]
    ignore: List[Box]
    changes: Dict[str, int] = field(default_factory=dict)


def _best(box: Box, others: Iterable[Box]) -> Tuple[float, Optional[Box]]:
    best, hit = 0.0, None
    for o in others:
        v = iou(box, o)
        if v > best:
            best, hit = v, o
    return best, hit


def harmonize(
    gt: Sequence[Box],
    source: str,
    coco_teacher: Sequence[Det] = (),
    abo_teacher: Sequence[Det] = (),
    bands: Bands = Bands(),
    fixed_ignore: Sequence[Box] = (),
    pad: float = 0.15,
) -> Harmonized:
    """Reconcile one image's labels with what the teachers see.

    ``coco_teacher`` detections use the unified ids (person → PERSON, boat →
    BOAT); ``abo_teacher`` ones use BOAT/SAILBOAT/SHIP/BUOY. Human labels are
    never removed; they only gain a type (COCO boats) or neighbours (new boxes).

    ABOships image (no person labels, no boats under 16x16 px):
      * a teacher person ≥ hi becomes a label, lo..hi is painted out;
      * a vessel or buoy no label covers: an ABOships-teacher one ≥ hi becomes a
        label with its type; otherwise, ≥ lo from either teacher, painted out
        (most are small distant boats whose type is unknown).
    COCO image (people labelled; boats untyped; no buoys):
      * each boat takes the type of the ABOships-teacher vessel covering it
        (IoU ≥ match_iou, conf ≥ subtype_conf), else stays "boat";
      * an ABOships-teacher buoy ≥ hi becomes a label, lo..hi is painted out;
      * a teacher person no label covers, ≥ lo, is painted out, not labelled:
        COCO's people are human-labelled, so a miss there is more likely a
        teacher error than a missing label.
    LaRS image (swimmers labelled but not people aboard; boats untyped; small
    objects labelled):
      * people as for ABOships: a teacher person ≥ hi becomes a label, lo..hi
        is painted out;
      * boats take a type as for COCO;
      * a vessel or buoy no label covers is painted out only ≥ hi: LaRS labels
        small objects, so a confident miss is an annotation gap or a teacher
        error, and anything weaker is left as LaRS has it.
    SeaDronesSee crop ("sds"; swimmers labelled but not people aboard; boats
    untyped; distant boats and buoys often unlabelled):
      * people as for LaRS, boats take a type as for COCO;
      * a vessel or buoy no label covers is handled as for ABOships: the
        horizon is full of unlabelled sailboats, which must not be taught as sea.
    ``fixed_ignore`` (LaRS floats and other floating objects, SeaDronesSee
    life-saving appliances, objects cut by a crop's edge) is painted out too.
    A region is painted out only if, together with the regions already kept,
    each grown by ``pad`` as paint_out grows it, it hides at most ``protect`` of
    every label, so painting never erases a labelled object (a person on a
    labelled boat is left alone). ``pad`` must be the one paint_out is given.
    """
    b = bands
    boxes = [Box(x.cls, x.x1, x.y1, x.x2, x.y2) for x in gt]
    ignore: List[Box] = []
    changes: Dict[str, int] = {}

    def bump(k: str) -> None:
        changes[k] = changes.get(k, 0) + 1

    def is_new(d: Box, pool: Sequence[Box]) -> bool:
        return _best(d, pool)[0] < b.novel_iou

    def type_boats() -> None:
        typed = [d for d in abo_teacher if d.cls in VESSELS and d.conf >= b.subtype_conf]
        for box in boxes:
            if box.cls != BOAT:
                continue
            v, hit = _best(box, typed)
            if hit is not None and v >= b.match_iou and hit.cls != BOAT:
                box.cls = hit.cls
                bump(f"{source} boat → {CLASS_NAMES[hit.cls]}")

    def find_people() -> None:
        for d in sorted((d for d in coco_teacher if d.cls == PERSON), key=lambda d: -d.conf):
            if not is_new(d, [x for x in boxes if x.cls == PERSON]):
                continue
            if d.conf >= b.hi:
                boxes.append(Box(PERSON, d.x1, d.y1, d.x2, d.y2))
                bump("added person")
            elif d.conf >= b.lo:
                ignore.append(d)

    def objects() -> List[Tuple[Det, bool]]:
        """Teacher vessels and buoys, with whether the teacher knows their type."""
        return [(d, True) for d in abo_teacher if d.cls in VESSELS + (BUOY,)] + [
            (d, False) for d in coco_teacher if d.cls == BOAT
        ]

    if source == "coco":
        type_boats()
        candidates = [(d, "abo") for d in abo_teacher if d.cls == BUOY]
        people = [d for d in coco_teacher if d.cls == PERSON]
        for d, _ in sorted(candidates, key=lambda x: -x[0].conf):
            if not is_new(d, boxes):
                continue
            if d.conf >= b.hi:
                boxes.append(Box(BUOY, d.x1, d.y1, d.x2, d.y2))
                bump("added buoy")
            elif d.conf >= b.lo:
                ignore.append(d)
        for d in people:
            if d.conf >= b.lo and is_new(d, [x for x in boxes if x.cls == PERSON]):
                ignore.append(d)
    elif source in ("abo", "sds"):
        if source == "sds":
            type_boats()
        find_people()
        for d, typed_teacher in sorted(objects(), key=lambda x: -x[0].conf):
            pool = [x for x in boxes if x.cls != PERSON]
            if not is_new(d, pool):
                continue
            if typed_teacher and d.conf >= b.hi:
                boxes.append(Box(d.cls, d.x1, d.y1, d.x2, d.y2))
                bump(f"added {CLASS_NAMES[d.cls]}")
            elif d.conf >= b.lo:
                ignore.append(d)
    elif source == "lars":
        type_boats()
        find_people()
        for d, _ in objects():
            if d.conf >= b.hi and is_new(d, [x for x in boxes if x.cls != PERSON]):
                ignore.append(d)
    else:
        raise ValueError(f"unknown source {source!r}")
    ignore.extend(fixed_ignore)

    # Protection is checked on what paint_out will really erase: each region
    # grown and rounded as it paints it, and the union of every region kept so
    # far, so several regions that each hide little cannot together hide more
    # than ``protect`` of a label.
    kept: List[Box] = []
    rects: List[Tuple[float, float, float, float]] = []
    for r in ignore:
        rect = paint_rect(r, pad)
        if any(_union_area(_clip_to(lbl, [*rects, rect])) > b.protect * lbl.area for lbl in boxes):
            bump("ignore skipped (covers a label)")
            continue
        if any(iou(r, k) >= b.match_iou for k in kept):
            continue
        kept.append(Box(r.cls, r.x1, r.y1, r.x2, r.y2))
        rects.append(rect)
    if kept:
        changes["painted out"] = len(kept)
    return Harmonized(boxes=boxes, ignore=kept, changes=changes)


def paint_rect(
    r: Box, pad: float = 0.15, width: Optional[int] = None, height: Optional[int] = None
) -> Tuple[int, int, int, int]:
    """The pixels paint_out erases for region ``r``: grown by ``pad`` of its
    size, rounded outwards, clipped to the image (to its far edges only when
    ``width``/``height`` are given)."""
    gx, gy = (r.x2 - r.x1) * pad, (r.y2 - r.y1) * pad
    x1, y1 = max(0, int(math.floor(r.x1 - gx))), max(0, int(math.floor(r.y1 - gy)))
    x2, y2 = int(math.ceil(r.x2 + gx)), int(math.ceil(r.y2 + gy))
    if width is not None:
        x2 = min(width, x2)
    if height is not None:
        y2 = min(height, y2)
    return x1, y1, x2, y2


def _clip_to(box: Box, rects: Iterable[Sequence[float]]) -> List[Tuple[float, ...]]:
    """``rects`` (x1, y1, x2, y2) cut to ``box``; the empty ones dropped."""
    out = []
    for x1, y1, x2, y2 in rects:
        c = (max(x1, box.x1), max(y1, box.y1), min(x2, box.x2), min(y2, box.y2))
        if c[2] > c[0] and c[3] > c[1]:
            out.append(c)
    return out


def _union_area(rects: Sequence[Sequence[float]]) -> float:
    """Area covered by the union of axis-aligned rectangles (x1, y1, x2, y2)."""
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    area = 0.0
    for xa, xb in zip(xs, xs[1:]):
        spans = sorted((r[1], r[3]) for r in rects if r[0] <= xa and r[2] >= xb)
        covered, top, bottom = 0.0, None, None
        for y1, y2 in spans:
            if bottom is None or y1 > bottom:
                if bottom is not None:
                    covered += bottom - top
                top, bottom = y1, y2
            else:
                bottom = max(bottom, y2)
        if bottom is not None:
            covered += bottom - top
        area += (xb - xa) * covered
    return area


def paint_out(image, regions: Sequence[Box], pad: float = 0.15):
    """Inpaint ``regions`` (each grown by ``pad`` of its size) so the object is gone.

    Returns a new image; the input is not modified. Inpainting fills from the
    surrounding sea and sky, so the result is neither the object nor a visible
    patch the model could learn to look for.
    """
    import cv2
    import numpy as np

    out = image.copy()
    if not regions:
        return out
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for r in regions:
        x1, y1, x2, y2 = paint_rect(r, pad, w, h)
        mask[y1:y2, x1:x2] = 255
    return cv2.inpaint(out, mask, 5, cv2.INPAINT_TELEA)


# ── repeat-factor sampling ─────────────────────────────────────────────────────
def repeat_factors(
    image_classes: Dict[str, Sequence[int]], threshold: float = 0.30, max_repeat: float = 4.0
) -> Dict[str, float]:
    """How often each training image should be seen per epoch (LVIS-style RFS).

    A class in fewer than ``threshold`` of the images gets r = sqrt(threshold /
    share); an image takes the largest r of its classes, capped at
    ``max_repeat``. An image with no labels keeps 1.
    """
    n = max(1, len(image_classes))
    share: Dict[int, float] = {}
    for classes in image_classes.values():
        for c in set(classes):
            share[c] = share.get(c, 0) + 1
    r_cls = {c: max(1.0, math.sqrt(threshold / (k / n))) for c, k in share.items()}
    return {
        key: min(max_repeat, max([r_cls[c] for c in set(classes)], default=1.0))
        for key, classes in image_classes.items()
    }


def repeat_counts(factors: Dict[str, float], seed: int = 0) -> Dict[str, int]:
    """Whole copies per image: the integer part, plus one more with the fraction's odds."""
    rng = random.Random(seed)
    out = {}
    for key in sorted(factors):
        f = factors[key]
        out[key] = int(f) + (1 if rng.random() < f - int(f) else 0)
    return out


# ── evaluation ─────────────────────────────────────────────────────────────────
# Canonical label (vision-service classmap) → the group a comparison scores.
GROUP_OF = {
    "person": "person",
    "vessel": "vessel",
    "boat": "vessel",
    "sailboat": "vessel",
    "ship": "vessel",
    "kayak": "vessel",
    "speedboat": "vessel",
    "warship": "vessel",
    "buoy": "buoy",
}
# What each source actually labels: only these groups are scored on its images.
# A model is not penalised for, say, people it finds on ABOships images, which
# label no people. LaRS labels swimmers but not people aboard, so a person found
# on a boat there counts against lars/person precision (recall is unaffected).
SOURCE_GROUPS = {
    "abo": ("vessel", "buoy"),
    "coco": ("person", "vessel"),
    "lars": ("person", "vessel", "buoy"),
    "sds": ("person", "vessel", "buoy"),
}
# Sources whose vessel labels carry a type (power/sail/ship). COCO, LaRS and
# SeaDronesSee label a generic boat (read as "boat"), which says nothing about
# its type, so type_acc is not scored on them; recall still is.
TYPED_VESSEL_SOURCES = ("abo",)


@dataclass
class Pred:
    label: str  # canonical label
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


def _ap(scored: List[Tuple[float, bool]], n_gt: int) -> float:
    """Area under the all-point interpolated precision/recall curve."""
    if n_gt == 0:
        return float("nan")
    scored = sorted(scored, key=lambda s: -s[0])
    tp = fp = 0
    prec, rec = [], []
    for _, ok in scored:
        tp, fp = tp + ok, fp + (not ok)
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    ap, best = 0.0, 0.0
    for i in range(len(prec) - 1, -1, -1):  # precision envelope, right to left
        best = max(best, prec[i])
        prev = rec[i - 1] if i else 0.0
        ap += (rec[i] - prev) * best
    return ap


def evaluate(
    gt: Dict[str, Tuple[str, Sequence[Box]]],
    preds: Dict[str, Sequence[Pred]],
    conf: float = 0.35,
    iou_thr: float = 0.5,
    small_px: float = 32 * 32,
) -> Dict[str, Dict[str, float]]:
    """Score one model's predictions against the labels, per source and group.

    ``gt``: image key → (source, labelled boxes in unified class ids).
    ``preds``: image key → predictions with canonical labels, in pixels.
    Within a group, matching ignores the finer type (a "ship" found as a "boat"
    still counts), so models with different class sets compare fairly; for the
    vessel group, ``type_acc`` then reports how often the type was right, on
    the sources that label a type (TYPED_VESSEL_SOURCES; NaN elsewhere).
    Returns, per "source/group": n_gt, ap50, precision and recall at ``conf``,
    recall on small objects (area < ``small_px``), and type_acc. Undefined
    metrics are NaN; write the result with json_safe.
    """
    results: Dict[str, Dict[str, float]] = {}
    for source, groups in SOURCE_GROUPS.items():
        keys = [k for k, (s, _) in gt.items() if s == source]
        if not keys:  # a dataset without this source
            continue
        for group in groups:
            n_gt = n_small = 0
            scored: List[Tuple[float, bool]] = []
            tp = fp = small_hit = typed = typed_ok = 0
            for k in keys:
                gts = [x for x in gt[k][1] if GROUP_OF.get(CLASS_NAMES[x.cls]) == group]
                n_gt += len(gts)
                n_small += sum(1 for x in gts if x.area < small_px)
                ps = sorted(
                    (p for p in preds.get(k, ()) if GROUP_OF.get(p.label) == group),
                    key=lambda p: -p.conf,
                )
                used = set()
                used_at = set()
                for p in ps:
                    pb = Box(0, p.x1, p.y1, p.x2, p.y2)
                    best, j = 0.0, -1
                    for i, g in enumerate(gts):
                        if i not in used:
                            v = iou(pb, g)
                            if v > best:
                                best, j = v, i
                    ok = best >= iou_thr
                    if ok:
                        used.add(j)
                    scored.append((p.conf, ok))
                    if p.conf >= conf:
                        # the operating point: a separate greedy match at this threshold
                        b2, j2 = 0.0, -1
                        for i, g in enumerate(gts):
                            if i not in used_at:
                                v = iou(pb, g)
                                if v > b2:
                                    b2, j2 = v, i
                        if b2 >= iou_thr:
                            used_at.add(j2)
                            tp += 1
                            g = gts[j2]
                            if g.area < small_px:
                                small_hit += 1
                            if (
                                group == "vessel"
                                and source in TYPED_VESSEL_SOURCES
                                and p.label in ("boat", "sailboat", "ship")
                            ):
                                typed += 1
                                typed_ok += p.label == CLASS_NAMES[g.cls]
                        else:
                            fp += 1
            results[f"{source}/{group}"] = {
                "n_gt": n_gt,
                "ap50": _ap(scored, n_gt),
                "precision": tp / (tp + fp) if tp + fp else float("nan"),
                "recall": tp / n_gt if n_gt else float("nan"),
                "small_recall": small_hit / n_small if n_small else float("nan"),
                "type_acc": typed_ok / typed if typed else float("nan"),
            }
    return results


def json_safe(value):
    """``value`` with every non-finite float (an undefined metric's NaN) as None,
    so it can be written as strict JSON (json.dumps(..., allow_nan=False))."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value
