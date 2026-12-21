"""Map raw model class ids to canonical marine labels, and apply the
person-in-water (man-overboard candidate) rule.

Exactly ONE detection model is active at a time (selected via
``detector.model``). Supported models:

  ``"coco"`` — **COCO** (80 classes); YOLO11n. The default of the jetson
    (TensorRT) mode; DeepStream and cpu default to archipelago (the mode
    YAMLs set it). COCO ids relevant to the marine
    domain: 0=person, 8=boat. Class id 80 is an extension we reserve for "buoy".

  ``"forward-watch"`` — **forward-watch** (6 marine-specific classes)
    0=ship, 1=boat, 2=debris, 3=buoy, 4=kayak, 5=log.

  ``"marine-surveillance"`` — **Roboflow Marine Surveillance YOLOv8s**
    (7 marine classes, kept DISTINCT): boat, buoy, kayak, sailboat, speedboat,
    vessel, warship. Trained on-box from the Roboflow dataset; see
    training/train_marine_surveillance.py. NO person class (no man-overboard).

  ``"archipelago"`` — **COCO + ABOships-PLUS YOLO11s** (5 classes; v12, the
    default of DeepStream and cpu)
    0=person, 1=boat, 2=sailboat, 3=ship, 4=buoy. Fine-tuned from the COCO
    YOLO11s on COCO person/boat images merged with ABOships-PLUS (Finnish
    archipelago, CC BY 4.0); see training/train_archipelago.py. Keeps the
    person class, so man-overboard detection works as with ``"coco"``.

Each non-COCO model's raw class ids are remapped to a private synthetic-id band
(forward-watch → 81–86, marine-surveillance → 87–93, archipelago → 94–98) so the
``coco_class`` field on the wire stays unambiguous regardless of which model
produced the detection.
"""

from __future__ import annotations

from typing import FrozenSet, Iterable, Optional, Tuple

MODEL_COCO = "coco"
MODEL_FORWARD_WATCH = "forward-watch"
MODEL_MARINE_SURVEILLANCE = "marine-surveillance"
MODEL_ARCHIPELAGO = "archipelago"

# Model name -> nvinfer config file (relative to the deepstream/ directory).
MODEL_PGIE_CONFIG = {
    MODEL_COCO: "pgie_yolo11n.txt",
    MODEL_FORWARD_WATCH: "pgie_forward_watch.txt",
    MODEL_MARINE_SURVEILLANCE: "pgie_marine_surveillance.txt",
    MODEL_ARCHIPELAGO: "pgie_archipelago.txt",
}

# Minimal COCO id -> name table for the classes we care to surface.
_COCO = {
    0: "person",
    8: "boat",
    33: "kite",      # occasionally fires on sails; remapped below
}

# Canonical marine label per (possibly remapped) class id.
_MARINE = {
    0: "person",
    8: "vessel",
    80: "buoy",
}

# forward-watch raw class id → canonical marine label.
_FW_LABEL = {
    0: "vessel",   # ship
    1: "vessel",   # boat
    2: "debris",
    3: "buoy",
    4: "kayak",
    5: "log",
}

# forward-watch raw class id → wire-safe synthetic id (avoids COCO collision).
_FW_CLS_REMAP = {
    0: 81,   # ship
    1: 82,   # boat
    2: 83,   # debris
    3: 84,   # buoy
    4: 85,   # kayak
    5: 86,   # log
}

# marine-surveillance raw class id → canonical label. The 7 classes are kept
# DISTINCT (no collapsing into "vessel"). Class order is the dataset's
# data.yaml ``names`` — Roboflow defaults to ALPHABETICAL, which is asserted by
# training/train_marine_surveillance.py before export, so this stays in sync.
_MS_LABEL = {
    0: "boat",
    1: "buoy",
    2: "kayak",
    3: "sailboat",
    4: "speedboat",
    5: "vessel",
    6: "warship",
}

# marine-surveillance raw class id → synthetic id (87–93, after forward-watch).
_MS_CLS_REMAP = {i: 87 + i for i in range(7)}

# archipelago raw class id → canonical label. The order is the training
# dataset's (training/archipelago_data.py CLASS_NAMES, asserted at export), and
# the labels are ones the rest of the system already knows: "person" drives the
# man-overboard rule, "boat"/"sailboat"/"ship" are vessels to the SignalK
# plugin's AIS fusion and dark-target logic, and "buoy" covers ABOships'
# stationary objects (seamarks and other floaters).
_AP_LABEL = {
    0: "person",
    1: "boat",
    2: "sailboat",
    3: "ship",
    4: "buoy",
}

# archipelago raw class id → synthetic id (94–98, after marine-surveillance).
_AP_CLS_REMAP = {i: 94 + i for i in range(5)}

# Registry of non-COCO models: name -> (raw-id→label, raw-id→synthetic-id).
_MODEL_TABLES = {
    MODEL_FORWARD_WATCH: (_FW_LABEL, _FW_CLS_REMAP),
    MODEL_MARINE_SURVEILLANCE: (_MS_LABEL, _MS_CLS_REMAP),
    MODEL_ARCHIPELAGO: (_AP_LABEL, _AP_CLS_REMAP),
}

# Canonical labels each model can produce — derived from the label tables above.
MODEL_LABELS = {
    MODEL_COCO: sorted(set(_MARINE.values())),
    **{name: sorted(set(lbl.values())) for name, (lbl, _) in _MODEL_TABLES.items()},
}

# Global inverse: synthetic id → canonical label, across every non-COCO model.
_SYNTH_INV = {
    eff: lbl[raw]
    for lbl, remap in _MODEL_TABLES.values()
    for raw, eff in remap.items()
}


# Vessel subtypes that some models emit in place of the generic "vessel". COCO
# and forward-watch collapse every craft into "vessel", but archipelago
# (boat/sailboat/ship) and marine-surveillance (boat/sailboat/speedboat/warship
# next to its own "vessel") keep them distinct. The operator's object-type
# selection "vessel" means ANY vessel, so it admits these too — otherwise a
# model that never emits the literal "vessel" would have every boat silently
# filtered out, starving collision and dark-target alerting. "kayak" is
# deliberately absent: it is its own selectable type.
VESSEL_SUBTYPES = ("boat", "sailboat", "ship", "speedboat", "warship")


# Two of COCO's 80 raw names, enough to recognise COCO weights by their names.
_COCO_SIGNATURE = {0: "person", 8: "boat"}


def model_class_mismatch(model: str, names) -> Optional[str]:
    """Why weights whose own class names are ``names`` ({raw id: name}) must not
    be decoded with ``model``'s class table, or None when they may (or when
    there are no names to tell by).

    Decoding with the wrong table mislabels or drops every detection silently:
    COCO raw 8 (boat) is not an archipelago class, so every vessel would vanish.
    """
    if not names:
        return None
    names = {int(k): str(v) for k, v in dict(names).items()}
    looks_coco = len(names) == 80 and all(
        names.get(i) == n for i, n in _COCO_SIGNATURE.items()
    )
    if model == MODEL_COCO:
        if looks_coco:
            return None
        return f"detector.model is 'coco', but the weights have {len(names)} other classes"
    if looks_coco:
        return f"detector.model is {model!r}, but the weights are a COCO model"
    if model == MODEL_ARCHIPELAGO and names != _AP_LABEL:
        return (f"detector.model is 'archipelago', but the weights' classes are "
                f"{sorted(names.values())}, not {sorted(_AP_LABEL.values())}")
    table = _MODEL_TABLES.get(model)
    if table and max(table[0]) >= len(names):
        return (f"detector.model is {model!r}, whose class ids go up to "
                f"{max(table[0])}, but the weights have {len(names)} classes")
    return None


def expand_labels(labels: Optional[Iterable[str]]) -> Optional[FrozenSet[str]]:
    """The set of canonical labels an operator selection admits.

    None or an empty selection means "all" and stays None (a safe default that
    never blacks out detection). A selection containing "vessel" also admits
    every :data:`VESSEL_SUBTYPES` label; any other label, subtypes included,
    matches exactly — so choosing only "ship" still surfaces ships alone.
    """
    allowed = frozenset(labels or ())
    if not allowed:
        return None
    if "vessel" in allowed:
        allowed = allowed | frozenset(VESSEL_SUBTYPES)
    return allowed


def label_for(cls: int) -> str:
    """Canonical label for a (possibly already-remapped) class id.

    Accepts COCO ids and any model's synthetic ids (81+) so callers holding only
    the wire ``coco_class`` can still resolve a label.
    """
    if cls in _MARINE:
        return _MARINE[cls]
    if cls in _SYNTH_INV:
        return _SYNTH_INV[cls]
    return _COCO.get(cls, f"class_{cls}")


def label_for_model(model: str, raw_cls: int) -> Tuple[str, int]:
    """Return ``(canonical_label, effective_cls_id)`` for a raw detection.

    ``model`` is the active ``detector.model`` value. For the COCO model the
    effective class id *is* the raw COCO id; for every other model the raw id is
    remapped into that model's private synthetic-id band so the ``coco_class``
    field on the wire never collides with a real COCO id.
    """
    if model in _MODEL_TABLES:
        labels, remap = _MODEL_TABLES[model]
        label = labels.get(raw_cls, f"class_{raw_cls}")
        eff = remap.get(raw_cls, min(remap.values()) + raw_cls)
        return label, eff
    # Default: COCO path.
    label = _MARINE.get(raw_cls, _COCO.get(raw_cls, f"class_{raw_cls}"))
    return label, raw_cls


def is_person_in_water(label: str, waterline_y: float, horizon_y: Optional[float]) -> bool:
    """A person whose waterline (bbox bottom) sits *below* the horizon is in the
    water.

    Without a calibrated horizon we cannot make the call, so we return False
    (the plugin still receives the person detection and can decide).
    """
    if label != "person":
        return False
    if horizon_y is None:
        return False
    return waterline_y > horizon_y
