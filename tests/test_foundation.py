"""Milestone 0 smoke tests for config, models, and synthetic generators."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.models.frame_data import FrameData
from app.utils.config import Config
from tests.synthetic import (
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    SCENARIO_SPECS,
    add_hand,
    make_page,
    make_video,
)


def test_config_defaults() -> None:
    cfg = Config()
    assert cfg.sample_interval_sec == 1.0
    assert cfg.analysis_width == 640
    assert cfg.blur_min_laplacian == 60.0
    assert cfg.brightness_range == (40, 220)
    assert cfg.min_contrast_std == 25.0
    assert cfg.phash_identical_distance == 4
    assert cfg.ssim_near_identical == 0.97
    assert cfg.orb_features == 1500
    assert cfg.match_ratio == 0.75
    assert cfg.min_inliers == 25
    assert cfg.new_content_threshold == 0.08
    assert cfg.supersede_coverage == 0.85
    assert cfg.obstruction_reject_ratio == 0.25
    assert cfg.obstruction_penalty_ratio == 0.10
    assert cfg.enhance is False


def test_frame_data_fields_and_defaults() -> None:
    frame = FrameData(index=0, timestamp_sec=1.5, image_path="frames/f0001.png")
    assert frame.index == 0
    assert frame.timestamp_sec == 1.5
    assert frame.image_path == "frames/f0001.png"
    assert frame.quality_score == 0.0
    assert frame.sharpness == 0.0
    assert frame.obstruction_ratio == 0.0
    assert frame.phash is None
    assert frame.is_selected is False
    assert frame.group_id is None
    assert frame.notes == ""

    full = FrameData(2, 3.0, "a.png", 0.95, 140.0, 0.02, "ff00", True, 1, "clear")
    assert full.is_selected is True
    assert full.group_id == 1
    assert full.notes == "clear"


def test_make_page_deterministic_and_incremental() -> None:
    p1 = make_page(lines=3, seed=101)
    p2 = make_page(lines=3, seed=101)
    p6 = make_page(lines=6, seed=101)

    assert p1.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
    assert p1.dtype == np.uint8
    assert np.array_equal(p1, p2)

    ink_3 = np.count_nonzero(np.any(p1 < 240, axis=2))
    ink_6 = np.count_nonzero(np.any(p6 < 240, axis=2))
    assert ink_3 > 0
    assert ink_6 > ink_3
    # Lines 1..3 remain identical when adding lines 4..6.
    assert np.array_equal(p1[:110, :, :], p6[:110, :, :])
    assert np.array_equal(p1[p1 < 240], p6[p1 < 240])


def test_add_hand_coverage_and_immutability() -> None:
    page = make_page(lines=6, seed=7)
    original = page.copy()

    zero = add_hand(page, coverage=0.0)
    assert np.array_equal(page, original)
    assert np.array_equal(zero, page)

    half = add_hand(page, coverage=0.50)
    assert np.array_equal(page, original)
    changed_ratio = float(np.count_nonzero(np.any(half != page, axis=2))) / (page.shape[0] * page.shape[1])
    assert abs(changed_ratio - 0.50) <= 0.03

    with pytest.raises(ValueError):
        add_hand(page, coverage=1.5)


@pytest.mark.parametrize("scenario", sorted(SCENARIO_SPECS.keys()))
def test_make_video_scenarios_readable(tmp_path: Path, scenario: str) -> None:
    out_file = tmp_path / f"scenario_{scenario}.mp4"
    meta = make_video(out_file, scenario=scenario)

    expected_duration = float(SCENARIO_SPECS[scenario]["duration_sec"])
    expected_frames = int(round(expected_duration * DEFAULT_FPS))

    assert out_file.exists()
    assert out_file.stat().st_size > 0
    assert meta["frame_count"] == expected_frames
    assert meta["duration_sec"] == pytest.approx(expected_duration)

    cap = cv2.VideoCapture(str(out_file))
    try:
        assert cap.isOpened(), f"VideoCapture could not open {out_file}"
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        reported_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        reported_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        reported_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        assert reported_w == DEFAULT_WIDTH
        assert reported_h == DEFAULT_HEIGHT
        assert reported_fps == pytest.approx(DEFAULT_FPS, abs=0.1)
        assert reported_frames == expected_frames
        assert (reported_frames / reported_fps) == pytest.approx(expected_duration, abs=0.2)

        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (DEFAULT_HEIGHT, DEFAULT_WIDTH, 3)
            decoded += 1
        assert decoded == expected_frames
    finally:
        cap.release()


def test_make_video_invalid_scenario(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_video(tmp_path / "bad.mp4", scenario="unknown")
