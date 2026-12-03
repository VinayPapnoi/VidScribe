"""Milestone 4 tests for screenshot_selector and cli.py."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import cli
from app.core.screenshot_selector import select_screenshots
from app.utils.config import Config
from tests.synthetic import DEFAULT_FPS, make_page, make_video


def _write_custom_mp4(path: Path, segments: list[tuple[np.ndarray, int]], fps: float = DEFAULT_FPS) -> None:
    """Write a sequence of ``(frame_bgr, repeat_count)`` segments to MP4."""
    h, w = segments[0][0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    try:
        for frame, count in segments:
            for _ in range(count):
                writer.write(frame)
    finally:
        writer.release()


def test_scenario_a_selects_one_screenshot(tmp_path: Path) -> None:
    vid = tmp_path / "a.mp4"
    make_video(vid, scenario="a")
    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)

    assert res.cancelled is False
    assert len(res.selected_frames) == 1
    assert res.stats.frames_analyzed == 10
    assert res.stats.frames_selected == 1
    assert res.stats.duplicates_removed == 9
    assert Path(res.selected_frames[0].image_path).exists()


def test_scenario_b_selects_two_in_order(tmp_path: Path) -> None:
    vid = tmp_path / "b.mp4"
    make_video(vid, scenario="b")
    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)

    assert len(res.selected_frames) == 2
    f0, f1 = res.selected_frames
    assert f0.timestamp_sec < f1.timestamp_sec
    assert f0.timestamp_sec < 8.0
    assert f1.timestamp_sec >= 8.0


def test_scenario_c_keeps_only_final_9_line_version(tmp_path: Path) -> None:
    vid = tmp_path / "c.mp4"
    make_video(vid, scenario="c")
    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)

    assert len(res.selected_frames) == 1
    kept = res.selected_frames[0]
    # 9-line segment starts at t=12.0s.
    assert kept.timestamp_sec >= 12.0
    assert res.stats.superseded_removed >= 2
    assert any(f.notes.startswith("superseded_by=") for f in res.all_frames)

    saved_img = cv2.imread(kept.image_path)
    assert saved_img is not None
    expected_9 = make_page(lines=9, seed=101)
    saved_ink = np.count_nonzero(np.any(saved_img < 200, axis=2))
    expected_9_ink = np.count_nonzero(np.any(expected_9 < 200, axis=2))
    assert saved_ink >= 0.9 * expected_9_ink


def test_scenario_d_never_selects_hand_frame(tmp_path: Path) -> None:
    vid = tmp_path / "d.mp4"
    make_video(vid, scenario="d")
    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)

    assert len(res.selected_frames) == 1
    kept = res.selected_frames[0]
    assert kept.timestamp_sec < 3.0 or kept.timestamp_sec >= 7.0
    assert kept.obstruction_ratio < 0.05
    assert res.stats.rejected_obstructed == 4


def test_scenario_e_keeps_shifted_zoomed_expanded_page(tmp_path: Path) -> None:
    vid = tmp_path / "e.mp4"
    make_video(vid, scenario="e")
    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)

    assert len(res.selected_frames) == 1
    assert res.selected_frames[0].timestamp_sec >= 6.0


def test_scenario_f_blurry_segment_contributes_no_screenshot(tmp_path: Path) -> None:
    vid = tmp_path / "f.mp4"
    make_video(vid, scenario="f")
    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)

    assert len(res.selected_frames) == 1
    kept = res.selected_frames[0]
    assert kept.timestamp_sec < 4.0 or kept.timestamp_sec >= 8.0
    assert res.stats.rejected_blurry == 4


def test_return_to_earlier_page_a_b_a_drops_final_a_and_preserves_order(tmp_path: Path) -> None:
    page_a = make_page(lines=7, seed=101)
    page_b = make_page(lines=8, seed=202)
    vid = tmp_path / "aba.mp4"
    _write_custom_mp4(
        vid,
        [
            (page_a, 20),  # 0-4s: Page A
            (page_b, 20),  # 4-8s: Page B
            (page_a, 20),  # 8-12s: Page A again
        ],
    )

    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)
    assert len(res.selected_frames) == 2
    first_a, first_b = res.selected_frames
    assert first_a.timestamp_sec < 4.0
    assert 4.0 <= first_b.timestamp_sec < 8.0

    # Final A frames (t >= 8s) should be marked duplicate_of=<first_a.index> or group dup.
    late_a_frames = [f for f in res.all_frames if f.timestamp_sec >= 8.0]
    assert all(not f.is_selected for f in late_a_frames)
    assert any(f.notes == f"duplicate_of={first_a.index}" for f in late_a_frames)


def test_long_unusable_segment_emits_low_confidence_fallback(tmp_path: Path) -> None:
    page = make_page(lines=7, seed=101)
    blurry = cv2.GaussianBlur(page, (25, 25), sigmaX=8.0)
    vid = tmp_path / "all_blur.mp4"
    _write_custom_mp4(vid, [(blurry, 40)])  # 8s @ 5 fps

    res = select_screenshots(vid, config=Config(sample_interval_sec=1.0), work_dir=tmp_path / "out", use_mediapipe=False)
    assert len(res.selected_frames) == 1
    assert res.selected_frames[0].notes == "low_confidence"
    assert res.stats.low_confidence_fallbacks == 1


def test_cancellation_cleans_up_temp_files(tmp_path: Path) -> None:
    vid = tmp_path / "b.mp4"
    make_video(vid, scenario="b")

    # 1) Explicit work_dir
    out_dir = tmp_path / "work"
    seen = 0
    should_cancel = False

    def progress_cb(done: int, _total: int) -> None:
        nonlocal seen, should_cancel
        seen = done
        if done >= 9:
            should_cancel = True

    res_explicit = select_screenshots(
        vid,
        config=Config(sample_interval_sec=1.0),
        work_dir=out_dir,
        cancel_callback=lambda: should_cancel,
        progress_callback=progress_cb,
        use_mediapipe=False,
    )
    assert res_explicit.cancelled is True
    assert res_explicit.selected_frames == []
    assert seen >= 9
    assert list(out_dir.glob("*")) == []

    # 2) Auto-created temp dir removed completely on cancel
    should_cancel = False
    res_auto = select_screenshots(
        vid,
        config=Config(sample_interval_sec=1.0),
        work_dir=None,
        cancel_callback=lambda: should_cancel,
        progress_callback=progress_cb,
        use_mediapipe=False,
    )
    assert res_auto.cancelled is True
    assert not Path(res_auto.work_dir).exists()


def test_full_resolution_preserved_when_analysis_width_smaller(tmp_path: Path) -> None:
    vid = tmp_path / "hd.mp4"
    make_video(vid, scenario="a", width=1280, height=720, fps=5.0)
    cfg = Config(sample_interval_sec=1.0, analysis_width=640)

    res = select_screenshots(vid, config=cfg, work_dir=tmp_path / "out", use_mediapipe=False)
    assert len(res.selected_frames) == 1
    img = cv2.imread(res.selected_frames[0].image_path)
    assert img is not None
    assert img.shape == (720, 1280, 3)


def test_cli_generates_screenshots_and_json_report(tmp_path: Path) -> None:
    vid = tmp_path / "b.mp4"
    make_video(vid, scenario="b")
    out_dir = tmp_path / "cli_out"

    exit_code = cli.main([str(vid), "--out", str(out_dir), "--interval", "1.0", "--no-mediapipe"])
    assert exit_code == 0

    report_path = out_dir / "report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["stats"]["frames_selected"] == 2
    assert len(report["selected_screenshots"]) == 2
    assert len(report["frames"]) == 16
    for item in report["selected_screenshots"]:
        assert Path(item["image_path"]).exists()
