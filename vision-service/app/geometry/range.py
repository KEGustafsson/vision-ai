"""Monocular range estimation for objects on the water surface.

Two methods:

1. **Horizon depression** (preferred for floating objects). Given the camera
   height ``h`` above the waterline and the vertical pixel offset of the
   object's waterline below the detected horizon, the depression angle is
   ``theta = (object_y - horizon_y) * IFOV`` where ``IFOV = vfov / H``. The
   range to the waterline contact is ``h / tan(theta)``.

2. **Known-size fallback**. If the real-world width of the class is known,
   ``range = focal_px * real_width / pixel_width`` with
   ``focal_px = (W/2) / tan(hfov/2)``.

Both return ``(range_m, confidence)``. Confidence is 0..1 and the plugin gates
georeferencing on it (``minRangeConfidence``), so it has to say how far a range
can be trusted:

* horizon: ``1 - horizon_error / depression`` (both angles), capped at 0.9.
  ``horizon_error`` is how far the horizon line under the target may be off
  (calibration, and pitch the camera sees but nothing compensates); the range's
  relative error is about that ratio, since ``h / tan(theta)`` scales as
  ``1 / theta``. Close in it is near 0.9; it falls toward the horizon and is 0
  once the depression is no larger than the error.
* known size: a fixed 0.4 (a class's real width varies widely).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple


def vfov_from_hfov(hfov_deg: float, width: int, height: int) -> float:
    """Vertical FOV assuming square pixels."""
    if width <= 0:
        return hfov_deg
    hfov = math.radians(hfov_deg)
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * (height / width))
    return math.degrees(vfov)


# Below this depression — measured as a fraction of the FULL image height, so it
# is independent of where the horizon sits in the frame — the range estimate is
# dominated by horizon/pitch noise, so we decline it.
MIN_DEPRESSION_FRAC = 0.01
# Sanity cap: nothing detectable on the water surface is realistically beyond
# this from a small-craft camera height; larger "estimates" are horizon noise.
MAX_RANGE_M = 5000.0


# Expected error (degrees) of the horizon line under a target when nothing
# better is known: a calibrated row on a boat whose pitch is not compensated.
DEFAULT_HORIZON_ERROR_DEG = 1.0
# Known-size ranging's fixed confidence.
KNOWN_SIZE_CONFIDENCE = 0.4


def range_by_horizon(object_y: float, horizon_y: float, height_m: float,
                     hfov_deg: float, width: int, image_height: int,
                     horizon_error_deg: float = DEFAULT_HORIZON_ERROR_DEG
                     ) -> Optional[Tuple[float, float]]:
    """Return (range_m, confidence) or None if the object is at/above the horizon
    or so close to it that the estimate would be pure noise."""
    if object_y <= horizon_y:
        return None
    if image_height <= 0:
        return None  # invalid frame dimensions; guards the divisions below
    # Depression as a fraction of the full image height (not just the rows below
    # the horizon): this keeps the noise gate independent of the horizon's
    # position in the frame, so two cameras with different horizon rows treat an
    # identical object identically (the confidence, an angle ratio, is too).
    depression_frac = (object_y - horizon_y) / image_height
    if depression_frac < MIN_DEPRESSION_FRAC:
        return None
    vfov = vfov_from_hfov(hfov_deg, width, image_height)
    ifov_deg = vfov / image_height
    theta = math.radians((object_y - horizon_y) * ifov_deg)
    if theta <= 1e-4:
        return None
    rng = height_m / math.tan(theta)
    if rng > MAX_RANGE_M:
        return None
    # The range's relative error is about horizon_error / depression.
    conf = max(0.0, min(0.9, 1.0 - math.radians(max(horizon_error_deg, 0.0)) / theta))
    return rng, conf


def focal_px(hfov_deg: float, width: int) -> float:
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def range_by_size(pixel_width: float, real_width_m: float, hfov_deg: float,
                  width: int) -> Optional[Tuple[float, float]]:
    if pixel_width <= 1.0 or real_width_m <= 0:
        return None
    rng = focal_px(hfov_deg, width) * real_width_m / pixel_width
    # Known-size ranging is coarse: a class's real width varies widely.
    return rng, KNOWN_SIZE_CONFIDENCE
