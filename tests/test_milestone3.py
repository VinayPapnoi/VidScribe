"""Milestone 3 tests for duplicate_detector."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.duplicate_detector import (
    FrameRelation,
    _is_valid_homography,
    compare_frames,
)
from app.core.frame_extractor import extract_frames
from app.utils.config import Config
from tests.synthetic import add_hand, make_page, make_video


def test_identical_with_compression_and_noise() -> None:
    cfg = Config()
    page = make_page(lines=7, seed=101)

    ok, encoded = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 75])
    assert ok
    compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    res_comp = compare_frames(page, compressed, config=cfg)
    assert res_comp.relation == FrameRelation.IDENTICAL
    assert res_comp.phash_distance <= cfg.phash_identical_distance
    assert res_comp.ssim >= cfg.ssim_near_identical

    rng = np.random.default_rng(123)
    noise = rng.integers(-8, 9, size=page.shape, dtype=np.int16)
    noisy = np.clip(page.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    res_noisy = compare_frames(page, noisy, config=cfg)
    assert res_noisy.relation == FrameRelation.IDENTICAL
    assert res_noisy.new_ratio_b_vs_a < cfg.new_content_threshold
    assert res_noisy.new_ratio_a_vs_b < cfg.new_content_threshold


def test_scenario_c_gradual_content_supersession(tmp_path: Path) -> None:
    vid_c = tmp_path / "scenario_c.mp4"
    make_video(vid_c, scenario="c")
    cfg = Config(sample_interval_sec=1.0)
    frames = dict(extract_frames(vid_c, config=cfg))

    f3 = frames[1.0]   # 0-6s: 3 lines
    f6 = frames[7.0]   # 6-12s: 6 lines
    f9 = frames[13.0]  # 12-18s: 9 lines

    res_3_6 = compare_frames(f3, f6, config=cfg)
    assert res_3_6.relation == FrameRelation.B_SUPERSEDES_A
    assert res_3_6.coverage_a_in_b >= cfg.supersede_coverage
    assert res_3_6.new_ratio_b_vs_a >= cfg.new_content_threshold

    res_6_9 = compare_frames(f6, f9, config=cfg)
    assert res_6_9.relation == FrameRelation.B_SUPERSEDES_A
    assert res_6_9.coverage_a_in_b >= cfg.supersede_coverage

    # Symmetric reverse comparison: earlier 9-line page supersedes 6-line page.
    res_9_6 = compare_frames(f9, f6, config=cfg)
    assert res_9_6.relation == FrameRelation.A_SUPERSEDES_B


def test_totally_different_pages_and_scenario_b(tmp_path: Path) -> None:
    cfg = Config()
    page_a = make_page(lines=7, seed=101)
    page_b = make_page(lines=8, seed=202)
    res_direct = compare_frames(page_a, page_b, config=cfg)
    assert res_direct.relation == FrameRelation.DIFFERENT

    vid_b = tmp_path / "scenario_b.mp4"
    make_video(vid_b, scenario="b")
    frames = dict(extract_frames(vid_b, config=cfg))
    res_vid = compare_frames(frames[1.0], frames[10.0], config=cfg)
    assert res_vid.relation == FrameRelation.DIFFERENT


def test_scenario_e_camera_movement_with_extra_content(tmp_path: Path) -> None:
    vid_e = tmp_path / "scenario_e.mp4"
    make_video(vid_e, scenario="e")
    cfg = Config(sample_interval_sec=1.0)
    frames = dict(extract_frames(vid_e, config=cfg))

    f_early = frames[1.0]
    f_late = frames[8.0]
    res = compare_frames(f_early, f_late, config=cfg)

    assert res.relation == FrameRelation.B_SUPERSEDES_A
    assert res.relation != FrameRelation.IDENTICAL
    assert res.homography_valid is True
    assert res.inliers >= cfg.min_inliers
    assert res.new_ratio_b_vs_a >= cfg.new_content_threshold
    assert res.coverage_a_in_b >= cfg.supersede_coverage


def test_out_of_fov_content_counts_as_new() -> None:
    cfg = Config()
    # Wide canvas: shared notes at x=210..630, extra notes at x=650..825 (outside A's FOV).
    canvas = np.full((360, 840, 3), 255, dtype=np.uint8)
    shared = make_page(lines=5, width=420, height=360, seed=101)
    canvas[:, 210:630] = shared
    for idx, y in enumerate((120, 180, 240)):
        cv2.putText(
            canvas,
            f"New {idx + 1}",
            (650, y),
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            0.85,
            (20, 20, 35),
            2,
            lineType=cv2.LINE_AA,
        )

    frame_a = canvas[:, 0:640].copy()
    frame_b = canvas[:, 200:840].copy()

    res = compare_frames(frame_a, frame_b, config=cfg)
    assert res.homography_valid is True
    assert res.new_b_outside_fov_pixels > 0
    assert res.new_ratio_b_vs_a >= cfg.new_content_threshold
    assert res.coverage_a_in_b >= cfg.supersede_coverage
    assert res.relation == FrameRelation.B_SUPERSEDES_A


def test_distinct_overlap_both_sides_have_unique_notes() -> None:
    cfg = Config()
    base = make_page(lines=4, seed=101)
    frame_a = base.copy()
    frame_b = base.copy()

    cv2.putText(
        frame_a,
        "Left Branch Note",
        (35, 275),
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        0.8,
        (20, 20, 35),
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        frame_b,
        "Right Branch Note",
        (320, 315),
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        0.8,
        (20, 20, 35),
        2,
        lineType=cv2.LINE_AA,
    )

    res = compare_frames(frame_a, frame_b, config=cfg)
    assert res.homography_valid is True
    assert res.new_ratio_b_vs_a >= cfg.new_content_threshold
    assert res.new_ratio_a_vs_b >= cfg.new_content_threshold
    assert res.relation == FrameRelation.DISTINCT_OVERLAP


def test_hand_in_one_frame_does_not_create_false_new_content() -> None:
    cfg = Config()
    clear = make_page(lines=7, seed=101)
    with_hand = add_hand(clear, coverage=0.15)

    # Hand in B only: B must report near-zero new content relative to A.
    res_clear_vs_hand = compare_frames(clear, with_hand, config=cfg)
    assert res_clear_vs_hand.new_ratio_b_vs_a < cfg.new_content_threshold
    assert res_clear_vs_hand.relation in (
        FrameRelation.IDENTICAL,
        FrameRelation.A_SUPERSEDES_B,
    )

    # Hand in A only: A must report near-zero new content relative to clear B.
    res_hand_vs_clear = compare_frames(with_hand, clear, config=cfg)
    assert res_hand_vs_clear.new_ratio_a_vs_b < cfg.new_content_threshold
    assert res_hand_vs_clear.relation in (
        FrameRelation.IDENTICAL,
        FrameRelation.B_SUPERSEDES_A,
    )


def test_degenerate_homographies_rejected() -> None:
    cfg = Config()
    shape = (360, 640)

    assert _is_valid_homography(np.eye(3, dtype=np.float64), shape, cfg) is True
    assert _is_valid_homography(np.diag([0.1, 0.1, 1.0]), shape, cfg) is False
    assert _is_valid_homography(np.diag([5.0, 5.0, 1.0]), shape, cfg) is False
    assert _is_valid_homography(np.diag([-1.0, 1.0, 1.0]), shape, cfg) is False
    assert _is_valid_homography(np.diag([4.0, 0.5, 1.0]), shape, cfg) is False
    assert _is_valid_homography(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.02, 0.0, 1.0]]), shape, cfg) is False


@pytest.mark.parametrize("threshold", [0.04, 0.08, 0.20, 0.40])
def test_threshold_sensitivity_and_metrics_report(threshold: float) -> None:
    cfg = Config(new_content_threshold=threshold)
    p3 = make_page(lines=3, seed=101)
    p6 = make_page(lines=6, seed=101)
    p9 = make_page(lines=9, seed=101)

    res_3_6 = compare_frames(p3, p6, config=cfg)
    res_6_9 = compare_frames(p6, p9, config=cfg)

    print(
        f"\n[thresh={threshold:.2f}] "
        f"3->6: rel={res_3_6.relation.value} ph={res_3_6.phash_distance} "
        f"ssim={res_3_6.ssim:.4f} inl={res_3_6.inliers}({res_3_6.inlier_ratio:.2f}) "
        f"newB={res_3_6.new_ratio_b_vs_a:.4f} covA={res_3_6.coverage_a_in_b:.4f} | "
        f"6->9: rel={res_6_9.relation.value} newB={res_6_9.new_ratio_b_vs_a:.4f} "
        f"covA={res_6_9.coverage_a_in_b:.4f}"
    )

    # 3->6 has ~49% new ink, so it supersedes across all thresholds up to 0.40.
    assert res_3_6.relation == FrameRelation.B_SUPERSEDES_A
    # 6->9 has ~31% new ink: supersedes at <=0.20, becomes IDENTICAL at 0.40.
    if threshold <= 0.20:
        assert res_6_9.relation == FrameRelation.B_SUPERSEDES_A
    else:
        assert res_6_9.relation == FrameRelation.IDENTICAL
