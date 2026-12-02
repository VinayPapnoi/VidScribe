"""Milestone 2 tests for visibility_detector and quality penalty integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core import frame_quality, visibility_detector
from app.core.frame_extractor import extract_frames
from app.core.visibility_detector import (
    VisibilityDetector,
    detect_obstruction,
    is_mediapipe_available,
    refine_mask_with_landmarks,
    should_reject,
)
from app.utils.config import Config
from tests.synthetic import add_hand, make_page, make_video


def test_scenario_d_rejects_50_percent_hand_keeps_clear(tmp_path: Path) -> None:
    vid_d = tmp_path / "scenario_d.mp4"
    make_video(vid_d, scenario="d")
    cfg = Config(sample_interval_sec=1.0)

    clear_results = []
    hand_results = []
    with VisibilityDetector(config=cfg, use_mediapipe=False) as detector:
        for ts, frame in extract_frames(vid_d, config=cfg):
            vis = detector.detect(frame)
            rejected, penalty = should_reject(vis, cfg)
            if 3.0 <= ts < 7.0:
                hand_results.append((ts, vis, rejected, penalty))
            else:
                clear_results.append((ts, vis, rejected, penalty))

    assert len(clear_results) == 6
    assert len(hand_results) == 4

    for ts, vis, rejected, penalty in clear_results:
        assert vis.obstruction_ratio < 0.01, f"Unexpected obstruction at t={ts}"
        assert rejected is False
        assert penalty == pytest.approx(1.0)

    for ts, vis, rejected, penalty in hand_results:
        assert vis.obstruction_ratio >= 0.40, f"Hand missed at t={ts}"
        assert vis.content_obstruction_ratio > cfg.obstruction_reject_ratio
        assert rejected is True
        assert penalty == 0.0


def test_small_hand_5_percent_is_kept_with_minimal_penalty() -> None:
    cfg = Config()
    page = make_page(lines=7, seed=101)
    small_hand = add_hand(page, coverage=0.05)

    vis = detect_obstruction(small_hand, config=cfg, use_mediapipe=False)
    rejected, penalty = should_reject(vis, cfg)

    assert 0.02 <= vis.obstruction_ratio <= 0.09
    assert vis.mask.shape[:2] == (360, cfg.analysis_width)
    assert rejected is False
    assert 0.85 <= penalty <= 1.0

    clear_q = frame_quality.quality_score(page, cfg)
    small_q = frame_quality.quality_score(small_hand, cfg, obstruction_penalty=penalty)
    assert small_q > 0.7 * clear_q


def test_margin_blob_penalized_less_than_writing_blob() -> None:
    cfg = Config()
    page = make_page(lines=4, seed=101)
    skin_bgr = np.array([138, 168, 218], dtype=np.uint8)

    # Identical 110x320 (~15.3% of 640x360) skin-colored blob in two positions:
    # 1) bottom blank margin below lines 1..4
    margin_blob = page.copy()
    margin_blob[230:340, 200:520] = skin_bgr

    # 2) directly over writing lines 1..4
    writing_blob = page.copy()
    writing_blob[30:140, 150:470] = skin_bgr

    vis_margin = detect_obstruction(margin_blob, config=cfg, use_mediapipe=False)
    vis_writing = detect_obstruction(writing_blob, config=cfg, use_mediapipe=False)

    rej_margin, pen_margin = should_reject(vis_margin, cfg)
    rej_writing, pen_writing = should_reject(vis_writing, cfg)

    assert vis_margin.obstruction_ratio == pytest.approx(vis_writing.obstruction_ratio, abs=0.02)
    assert vis_margin.content_obstruction_ratio < vis_writing.content_obstruction_ratio
    assert rej_margin is False
    assert rej_writing is False
    assert pen_margin > pen_writing

    score_margin = frame_quality.quality_score(margin_blob, cfg, obstruction_penalty=pen_margin)
    score_writing = frame_quality.quality_score(writing_blob, cfg, obstruction_penalty=pen_writing)
    assert score_margin > score_writing


def test_quality_score_obstruction_penalty_parameter() -> None:
    cfg = Config()
    page = make_page(lines=7, seed=101)

    base = frame_quality.quality_score(page, cfg)
    half = frame_quality.quality_score(page, cfg, obstruction_penalty=0.5)
    assert half == pytest.approx(0.5 * base)

    with pytest.raises(ValueError):
        frame_quality.quality_score(page, cfg, obstruction_penalty=-0.1)
    with pytest.raises(ValueError):
        frame_quality.quality_score(page, cfg, obstruction_penalty=1.1)


def test_runs_cleanly_without_mediapipe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(visibility_detector, "_HAS_MEDIAPIPE", False)
    page = make_page(lines=7, seed=101)
    obstructed = add_hand(page, coverage=0.50)

    vis = detect_obstruction(obstructed, config=Config())
    assert vis.used_mediapipe is False
    rejected, _ = should_reject(vis)
    assert rejected is True

    with pytest.raises(RuntimeError):
        VisibilityDetector(use_mediapipe=True)


def test_mediapipe_detector_and_convex_hull_refinement() -> None:
    if not is_mediapipe_available():
        pytest.skip("mediapipe is not installed")

    cfg = Config(use_mediapipe=True)
    page = make_page(lines=7, seed=101)
    obstructed = add_hand(page, coverage=0.50)

    with VisibilityDetector(config=cfg, use_mediapipe=True) as detector:
        vis_clear = detector.detect(page)
        vis_hand = detector.detect(obstructed)

    assert vis_clear.used_mediapipe is True
    assert vis_hand.used_mediapipe is True
    assert should_reject(vis_clear, cfg)[0] is False
    assert should_reject(vis_hand, cfg)[0] is True

    # Verify landmark convex-hull refinement on normalized hand keypoints.
    base_mask = np.zeros((360, 640), dtype=np.uint8)
    fake_hand = SimpleNamespace(
        landmark=[
            SimpleNamespace(x=0.50, y=0.60),
            SimpleNamespace(x=0.45, y=0.45),
            SimpleNamespace(x=0.55, y=0.35),
            SimpleNamespace(x=0.65, y=0.45),
            SimpleNamespace(x=0.60, y=0.65),
        ]
    )
    refined, hand_count = refine_mask_with_landmarks(base_mask, [fake_hand], cfg)
    assert hand_count == 1
    assert np.count_nonzero(refined) > 0
    assert refined[180, 352] == 255  # interior of convex hull filled
