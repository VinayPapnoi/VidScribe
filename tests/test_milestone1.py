"""Milestone 1 tests for video_processor, frame_extractor, and frame_quality."""

from __future__ import annotations

import ast
import json
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.core import frame_quality, video_processor
from app.core.frame_extractor import extract_frames
from app.core.video_processor import (
    UnreadableVideoError,
    UnsupportedVideoError,
    VideoProcessingError,
    get_video_metadata,
)
from app.utils.config import Config
from tests.synthetic import DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, make_page, make_video


def test_core_modules_have_zero_pyside6_imports() -> None:
    core_dir = Path("app/core")
    for py_file in core_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"PySide6 imported in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("PySide6"), f"PySide6 imported in {py_file}"


def test_video_metadata_mp4_and_avi(tmp_path: Path) -> None:
    mp4_path = tmp_path / "sample.mp4"
    make_video(mp4_path, scenario="a")
    meta = get_video_metadata(mp4_path)

    assert meta.duration_sec == pytest.approx(10.0, abs=0.2)
    assert meta.fps == pytest.approx(DEFAULT_FPS, abs=0.1)
    assert meta.frame_count == 50
    assert meta.resolution == (DEFAULT_WIDTH, DEFAULT_HEIGHT)
    assert meta.backend == "opencv"

    # Also verify AVI support
    avi_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (320, 240))
    assert writer.isOpened()
    page = make_page(lines=4, width=320, height=240)
    for _ in range(10):
        writer.write(page)
    writer.release()

    avi_meta = get_video_metadata(avi_path)
    assert avi_meta.resolution == (320, 240)
    assert avi_meta.frame_count == 10
    assert avi_meta.fps == pytest.approx(5.0, abs=0.1)


def test_video_processor_custom_exceptions(tmp_path: Path) -> None:
    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not a video", encoding="utf-8")
    with pytest.raises(UnsupportedVideoError):
        get_video_metadata(txt_file)

    # Missing file
    with pytest.raises(UnreadableVideoError):
        get_video_metadata(tmp_path / "missing.mp4")

    # Directory path
    with pytest.raises(UnreadableVideoError):
        get_video_metadata(tmp_path)

    # Empty 0-byte file
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(UnreadableVideoError):
        get_video_metadata(empty_mp4)

    # Corrupt file
    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not-valid-mp4-data" * 100)
    with pytest.raises(VideoProcessingError):
        get_video_metadata(corrupt_mp4)


def test_video_processor_ffmpeg_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mkv_file = tmp_path / "fallback.mkv"
    mkv_file.write_bytes(b"synthetic-unreadable-by-opencv")

    monkeypatch.setattr(video_processor, "_try_opencv_open", lambda _p: None)
    monkeypatch.setattr(video_processor, "is_ffmpeg_available", lambda: True)
    monkeypatch.setattr(video_processor, "is_ffprobe_available", lambda: True)

    fake_probe_json = json.dumps(
        {
            "streams": [
                {
                    "width": 640,
                    "height": 360,
                    "avg_frame_rate": "5/1",
                    "nb_frames": "25",
                    "duration": "5.0",
                }
            ],
            "format": {"duration": "5.0"},
        }
    )

    def fake_run(cmd, capture_output=True, text=False, check=False):
        if cmd[0] == "ffprobe":
            return SimpleNamespace(returncode=0, stdout=fake_probe_json, stderr="")
        return SimpleNamespace(returncode=0, stdout=b"\x00" * (640 * 360 * 3), stderr=b"")

    monkeypatch.setattr(video_processor.subprocess, "run", fake_run)

    meta = get_video_metadata(mkv_file)
    assert meta.backend == "ffmpeg"
    assert meta.resolution == (640, 360)
    assert meta.fps == pytest.approx(5.0)
    assert meta.frame_count == 25
    assert meta.duration_sec == pytest.approx(5.0)


def test_frame_extractor_intervals_fullres_and_callbacks(tmp_path: Path) -> None:
    hd_path = tmp_path / "hd_test.mp4"
    make_video(hd_path, scenario="a", width=1280, height=720, fps=5.0)

    cfg_1s = Config(sample_interval_sec=1.0, analysis_width=640)
    progress_events = []
    frames_1s = list(
        extract_frames(
            hd_path,
            config=cfg_1s,
            progress_callback=lambda done, total: progress_events.append((done, total)),
        )
    )
    assert len(frames_1s) == 10
    timestamps = [ts for ts, _ in frames_1s]
    assert timestamps == pytest.approx([float(i) for i in range(10)], abs=0.05)
    # Full-resolution frames are preserved regardless of analysis_width.
    assert frames_1s[0][1].shape == (720, 1280, 3)
    assert progress_events == [(i + 1, 10) for i in range(10)]

    # 2.0s interval -> 5 frames
    cfg_2s = Config(sample_interval_sec=2.0)
    timestamps_2s = [ts for ts, _ in extract_frames(hd_path, config=cfg_2s)]
    assert len(timestamps_2s) == 5
    assert timestamps_2s == pytest.approx([0.0, 2.0, 4.0, 6.0, 8.0], abs=0.05)


def test_frame_extractor_cancel_stops_early(tmp_path: Path) -> None:
    vid = tmp_path / "cancel.mp4"
    make_video(vid, scenario="a")

    yielded = []
    should_cancel = False

    def cancel_cb() -> bool:
        return should_cancel

    for ts, _frame in extract_frames(vid, config=Config(sample_interval_sec=1.0), cancel_callback=cancel_cb):
        yielded.append(ts)
        if len(yielded) >= 3:
            should_cancel = True

    assert len(yielded) == 3


def test_frame_extractor_memory_stays_flat(tmp_path: Path) -> None:
    vid = tmp_path / "mem_test.mp4"
    # 20s @ 5fps = 100 frames at 1280x720 (~2.76 MB per raw BGR frame).
    make_video(vid, scenario="a", width=1280, height=720, fps=5.0)
    cfg = Config(sample_interval_sec=0.2)

    tracemalloc.start()
    try:
        gen = extract_frames(vid, config=cfg)
        # Consume first frame to warm up decoder structures, then measure steady-state peak.
        first_ts, first_frame = next(gen)
        assert first_ts == pytest.approx(0.0)
        assert first_frame.shape == (720, 1280, 3)
        del first_frame

        tracemalloc.reset_peak()
        count = 1
        for _ts, frame in gen:
            assert frame.shape == (720, 1280, 3)
            count += 1
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert count == 50
    # 50 HD frames buffered in RAM would exceed 130 MB; flat streaming uses < 10 MB.
    assert peak < 10 * 1024 * 1024
    assert current < 5 * 1024 * 1024


def test_scenario_f_blur_detection_and_score_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vid_f = tmp_path / "scenario_f.mp4"
    make_video(vid_f, scenario="f")
    cfg = Config(sample_interval_sec=1.0)

    rows = []
    for ts, frame in extract_frames(vid_f, config=cfg):
        metrics = frame_quality.evaluate_frame(frame, config=cfg)
        rows.append((ts, metrics))

    assert len(rows) == 12
    clear_rows = [(ts, m) for ts, m in rows if ts < 4.0 or ts >= 8.0]
    blurry_rows = [(ts, m) for ts, m in rows if 4.0 <= ts < 8.0]

    assert len(clear_rows) == 8
    assert len(blurry_rows) == 4

    min_clear_sharpness = min(m.sharpness for _, m in clear_rows)
    max_blur_sharpness = max(m.sharpness for _, m in blurry_rows)
    min_clear_quality = min(m.quality_score for _, m in clear_rows)
    max_blur_quality = max(m.quality_score for _, m in blurry_rows)

    assert max_blur_sharpness < min_clear_sharpness
    assert max_blur_quality < min_clear_quality
    assert all(m.is_usable for _, m in clear_rows)
    assert all(not m.is_usable for _, m in blurry_rows)

    print("\nScenario (f) frame quality scores:")
    print(f"{'t(s)':>5} | {'sharpness':>10} | {'content':>8} | {'quality':>8} | {'usable':>6}")
    print("-" * 49)
    for ts, m in rows:
        print(
            f"{ts:5.1f} | {m.sharpness:10.2f} | {m.content_score:8.4f} | "
            f"{m.quality_score:8.2f} | {str(m.is_usable):>6}"
        )


def test_quality_scoring_rankings_and_rejections() -> None:
    cfg = Config()
    page = make_page(lines=7, seed=101)
    blurred = cv2.GaussianBlur(page, (25, 25), sigmaX=8.0)
    blank = make_page(lines=0, seed=101)
    too_dark = (page * 0.08).astype(np.uint8)
    washed_out = np.clip(page.astype(np.float32) * 0.15 + 212.0, 0, 255).astype(np.uint8)
    well_exposed = np.clip(page.astype(np.float32) * 0.80, 0, 255).astype(np.uint8)

    # Relative rankings
    assert frame_quality.quality_score(page, cfg) > frame_quality.quality_score(blurred, cfg)
    assert frame_quality.sharpness(page, cfg) > frame_quality.sharpness(blurred, cfg)
    assert frame_quality.quality_score(well_exposed, cfg) > frame_quality.quality_score(too_dark, cfg)
    assert frame_quality.quality_score(page, cfg) > frame_quality.quality_score(blank, cfg)
    assert frame_quality.content_score(page, cfg) > frame_quality.content_score(blank, cfg)

    # Usability hard rejections
    assert frame_quality.is_usable(page, cfg) is True
    assert frame_quality.is_usable(well_exposed, cfg) is True
    assert frame_quality.is_usable(blurred, cfg) is False
    assert frame_quality.is_usable(blank, cfg) is False
    assert frame_quality.is_usable(too_dark, cfg) is False
    assert frame_quality.is_usable(washed_out, cfg) is False
