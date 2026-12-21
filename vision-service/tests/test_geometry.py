import math

import pytest

from app.config import CameraConfig, GeometryConfig
from app.detector.base import RawTrack
from app.geometry.bearing import relative_bearing_deg
from app.geometry.calibration import estimate_range
from app.geometry.range import focal_px, range_by_horizon, range_by_size, vfov_from_hfov


def test_bearing_center_is_zero():
    assert relative_bearing_deg(960, 1920, 90.0) == 0.0


def test_bearing_edges():
    # Right edge -> +half FOV (starboard); left edge -> -half FOV (port).
    assert relative_bearing_deg(1920, 1920, 90.0) == 45.0
    assert relative_bearing_deg(0, 1920, 90.0) == -45.0


def test_vfov_smaller_than_hfov_for_landscape():
    vfov = vfov_from_hfov(90.0, 1920, 1080)
    assert 0 < vfov < 90.0


def test_range_by_horizon_decreases_with_depression():
    # Lower in frame (larger object_y) => closer.
    near = range_by_horizon(700, 540, 2.5, 90.0, 1920, 1080)
    far = range_by_horizon(560, 540, 2.5, 90.0, 1920, 1080)
    assert near is not None and far is not None
    assert near[0] < far[0]


def test_range_by_horizon_none_above_horizon():
    assert range_by_horizon(500, 540, 2.5, 90.0, 1920, 1080) is None


def test_range_by_horizon_none_at_horizon_noise_band():
    # An object 1px below the horizon is within the noise band -> declined.
    assert range_by_horizon(541, 540, 2.5, 90.0, 1920, 1080) is None


def test_range_by_horizon_capped_for_unrealistic_height():
    # A near-horizon object with a very high mount yields a range beyond the cap.
    assert range_by_horizon(546, 540, 40.0, 90.0, 1920, 1080) is None


def test_range_by_size_scales_inversely_with_pixels():
    big = range_by_size(200, 4.0, 90.0, 1920)
    small = range_by_size(50, 4.0, 90.0, 1920)
    assert big is not None and small is not None
    assert big[0] < small[0]


def test_range_by_horizon_matches_formula():
    h, hy, oy = 2.5, 540, 700
    res = range_by_horizon(oy, hy, h, 90.0, 1920, 1080)
    vfov = vfov_from_hfov(90.0, 1920, 1080)
    ifov = vfov / 1080
    theta = math.radians((oy - hy) * ifov)
    assert abs(res[0] - h / math.tan(theta)) < 1e-6


def _depression_deg(object_y, horizon_y, width=1920, height=1080, hfov=90.0):
    return (object_y - horizon_y) * vfov_from_hfov(hfov, width, height) / height


def test_range_by_horizon_confidence_is_one_minus_the_relative_error():
    # The range's relative error is about horizon_error / depression, so a
    # target 4 horizon errors below the horizon scores 0.75.
    oy = 540 + 4.0 / _depression_deg(541, 540)  # 4 degrees below
    res = range_by_horizon(oy, 540, 2.5, 90.0, 1920, 1080, horizon_error_deg=1.0)
    assert res is not None
    assert res[1] == pytest.approx(0.75)


def test_range_by_horizon_confidence_falls_toward_the_horizon_and_stops_at_zero():
    px_per_deg = 1.0 / _depression_deg(541, 540)
    confs = [
        range_by_horizon(540 + d * px_per_deg, 540, 2.5, 90.0, 1920, 1080, 1.0)[1]
        for d in (20.0, 4.0, 2.0, 1.25, 1.0, 0.8)
    ]
    assert confs[0] == 0.9  # capped close in
    assert confs == sorted(confs, reverse=True)
    assert confs[-2:] == [0.0, 0.0]  # no larger than the error: no trust


def test_a_smaller_horizon_error_trusts_the_same_range_more():
    loose = range_by_horizon(600, 540, 2.5, 90.0, 1920, 1080, horizon_error_deg=1.0)
    tight = range_by_horizon(600, 540, 2.5, 90.0, 1920, 1080, horizon_error_deg=0.3)
    assert loose[0] == tight[0]  # the range itself does not change
    assert tight[1] > loose[1]


def test_the_default_error_georeferences_horizon_ranges_out_to_about_100_m():
    # The forward camera's geometry (1280x960, 90 deg, 2.5 m): the plugin's
    # default gate (0.3) passes horizon ranges out to about 100 m, where the old
    # curve stopped at about 10 m.
    vfov = vfov_from_hfov(90.0, 1280, 960)
    for rng, ok in ((50.0, True), (90.0, True), (110.0, False)):
        depression_px = math.degrees(math.atan(2.5 / rng)) / (vfov / 960)
        res = range_by_horizon(300 + depression_px, 300, 2.5, 90.0, 1280, 960)
        assert res is not None and res[0] == pytest.approx(rng)
        assert (res[1] >= 0.3) is ok, (rng, res[1])


def test_range_by_horizon_confidence_independent_of_horizon_row():
    # The SAME object geometry (object 216 px below the horizon, same image) must
    # score the same confidence regardless of where the horizon sits in frame.
    a = range_by_horizon(756, 540, 2.5, 90.0, 1920, 1080)
    b = range_by_horizon(516, 300, 2.5, 90.0, 1920, 1080)
    assert a is not None and b is not None
    assert abs(a[1] - b[1]) < 1e-9


# --- estimate_range: horizon whenever it applies, else known size -----------

_W, _H = 1280, 960


def _vessel_at(rng: float, horizon_y: float = 300.0, height_m: float = 2.5) -> RawTrack:
    """A 3 m-wide vessel whose waterline sits where a target ``rng`` m away does."""
    vfov = vfov_from_hfov(90.0, _W, _H)
    waterline = horizon_y + math.degrees(math.atan(height_m / rng)) / (vfov / _H)
    width_px = focal_px(90.0, _W) * 3.0 / rng
    return RawTrack(
        track_id=1,
        cls=8,
        label="boat",
        confidence=0.9,
        x=600.0,
        y=waterline - 20.0,
        w=width_px,
        h=20.0,
    )


def _cam() -> CameraConfig:
    return CameraConfig(name="forward", hfov_deg=90.0, height_m=2.5, horizon_y=300.0)


def test_close_in_the_horizon_range_wins():
    geo = GeometryConfig(known_widths_m={"boat": 3.0})
    rng, method, conf = estimate_range(_vessel_at(40.0), _cam(), geo, _W, _H, 300.0)
    assert method == "horizon" and rng == pytest.approx(40.0) and conf > 0.4


def test_a_valid_horizon_range_is_kept_even_when_known_size_scores_higher():
    # 150 m: the horizon range scores below known size's 0.4 but still applies,
    # so it is reported; the method does not flip as the two scores cross.
    geo = GeometryConfig(known_widths_m={"boat": 3.0})
    rng, method, conf = estimate_range(_vessel_at(150.0), _cam(), geo, _W, _H, 300.0)
    assert method == "horizon" and rng == pytest.approx(150.0) and conf < 0.4


def test_beyond_the_horizon_gate_known_size_takes_over():
    geo = GeometryConfig(known_widths_m={"boat": 3.0})
    rng, method, conf = estimate_range(_vessel_at(300.0), _cam(), geo, _W, _H, 300.0)
    assert method == "known_size" and conf == 0.4 and rng == pytest.approx(300.0)


def test_compensation_trusts_the_horizon_no_more_by_default():
    # Smoothed attitude leaves wave pitch largely uncompensated.
    geo = GeometryConfig(known_widths_m={"boat": 3.0})
    plain = estimate_range(_vessel_at(80.0), _cam(), geo, _W, _H, 300.0)
    comp = estimate_range(_vessel_at(80.0), _cam(), geo, _W, _H, 300.0, compensated=True)
    assert comp == plain


def test_a_measured_compensated_error_raises_the_horizon_confidence():
    geo = GeometryConfig(known_widths_m={"boat": 3.0}, horizon_error_compensated_deg=0.3)
    plain = estimate_range(_vessel_at(150.0), _cam(), geo, _W, _H, 300.0)
    comp = estimate_range(_vessel_at(150.0), _cam(), geo, _W, _H, 300.0, compensated=True)
    assert comp[:2] == plain[:2] and comp[2] > plain[2]


def test_with_no_width_prior_the_horizon_range_stands_however_low():
    geo = GeometryConfig(known_widths_m={})
    rng, method, conf = estimate_range(_vessel_at(150.0), _cam(), geo, _W, _H, 300.0)
    assert method == "horizon" and rng == pytest.approx(150.0) and conf < 0.4


def test_horizon_errors_must_be_positive():
    with pytest.raises(ValueError):
        GeometryConfig(horizon_error_deg=0)
    with pytest.raises(ValueError):
        GeometryConfig(horizon_error_compensated_deg=-1)
