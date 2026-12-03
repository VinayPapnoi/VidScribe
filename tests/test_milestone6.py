"""Milestone 6 PySide6 GUI and ProcessingWorker tests."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QThread, QTimer

import main as app_main
from app.core import video_processor
from app.utils.config import Config
from app.workers.processing_worker import ProcessingWorker
from tests.synthetic import make_video


@pytest.fixture(autouse=True)
def _offscreen_qt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")


def test_worker_never_touches_qtwidgets() -> None:
    worker_src = Path("app/workers/processing_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(worker_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "QtWidgets" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "QtWidgets" not in mod


def test_app_launches_offscreen_without_errors() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; os.environ['QT_QPA_PLATFORM'] = 'offscreen'; "
                "import main; app, win = main.create_app([]); win.show(); "
                "app.processEvents(); win.close(); print('LAUNCH_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "LAUNCH_OK" in result.stdout


def test_home_screen_controls_and_validation(qtbot, tmp_path: Path) -> None:
    _, window = app_main.create_app([], config=Config(use_mediapipe=False), show_dialogs=False)
    qtbot.addWidget(window)
    home = window.home_screen

    assert window.stack.currentWidget() is home
    assert "LectureNotes AI" in home.title_label.text()
    assert home.interval_spinbox.minimum() == pytest.approx(0.25)
    assert home.interval_spinbox.maximum() == pytest.approx(10.0)
    assert home.interval_spinbox.value() == pytest.approx(1.0)
    assert home.enhance_checkbox.isChecked() is False
    assert not home.youtube_url_edit.isHidden()
    assert home.youtube_url_edit.isEnabled() is False
    assert bool(home.youtube_url_edit.toolTip().strip())
    assert home.start_btn.isEnabled() is False

    # Unsupported file keeps Start disabled.
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hi", encoding="utf-8")
    out_dir = tmp_path / "out"
    home.video_path_edit.setText(str(bad_file))
    home.output_dir_edit.setText(str(out_dir))
    assert home.start_btn.isEnabled() is False

    # Valid MP4 + output directory enables Start.
    vid = tmp_path / "lecture.mp4"
    make_video(vid, scenario="a")
    home.video_path_edit.setText(str(vid))
    assert home.start_btn.isEnabled() is True


def test_worker_runs_offscreen_and_keeps_ui_responsive(qtbot, tmp_path: Path) -> None:
    vid = tmp_path / "lecture_b.mp4"
    make_video(vid, scenario="b")
    out_dir = tmp_path / "out"

    _, window = app_main.create_app([], config=Config(use_mediapipe=False), show_dialogs=False)
    qtbot.addWidget(window)

    # Set up a 10ms UI timer to prove the main thread event loop stays unblocked.
    timer_ticks = 0
    ui_timer = QTimer(window)
    ui_timer.setInterval(10)

    def on_tick() -> None:
        nonlocal timer_ticks
        timer_ticks += 1

    ui_timer.timeout.connect(on_tick)
    ui_timer.start()

    window.home_screen.video_path_edit.setText(str(vid))
    window.home_screen.output_dir_edit.setText(str(out_dir))
    window.home_screen.interval_spinbox.setValue(1.0)

    stages: list[str] = []
    # Capture stage emissions once worker starts.
    orig_start = window.start_processing

    def wrapped_start(vp: str, od: str, iv: float, enh: bool) -> None:
        orig_start(vp, od, iv, enh)
        assert window._worker is not None
        window._worker.stage_changed.connect(stages.append)

    window.home_screen.start_requested.disconnect(orig_start)
    window.home_screen.start_requested.connect(wrapped_start)

    with qtbot.waitSignal(window.processing_completed, timeout=30000) as blocker:
        window.home_screen.start_btn.click()

    ui_timer.stop()
    result = blocker.args[0]

    assert result.stats.frames_selected == 2
    assert len(result.selected_frames) == 2
    assert window.stack.currentWidget() is window.gallery_screen
    assert window.gallery_screen.list_widget.count() == 2
    assert window.processing_screen.progress_bar.value() == 100
    assert "Complete" in stages
    assert timer_ticks >= 3, f"Expected UI timer to fire during processing, got {timer_ticks}"


def test_cancel_emits_cancelled_and_cleans_up_files(qtbot, tmp_path: Path) -> None:
    vid = tmp_path / "lecture_c.mp4"
    make_video(vid, scenario="c")  # 18s video -> plenty of time to cancel cleanly
    out_dir = tmp_path / "cancel_out"

    _, window = app_main.create_app([], config=Config(use_mediapipe=False), show_dialogs=False)
    qtbot.addWidget(window)

    window.home_screen.video_path_edit.setText(str(vid))
    window.home_screen.output_dir_edit.setText(str(out_dir))
    window.home_screen.interval_spinbox.setValue(0.5)

    triggered_cancel = False

    def maybe_cancel(_analyzed: int, *_rest: int) -> None:
        nonlocal triggered_cancel
        if not triggered_cancel and _analyzed >= 3:
            triggered_cancel = True
            window.processing_screen.cancel_btn.click()

    orig_start = window.start_processing

    def wrapped_start(vp: str, od: str, iv: float, enh: bool) -> None:
        orig_start(vp, od, iv, enh)
        assert window._worker is not None
        window._worker.stats_updated.connect(maybe_cancel)

    window.home_screen.start_requested.disconnect(orig_start)
    window.home_screen.start_requested.connect(wrapped_start)

    with qtbot.waitSignal(window.processing_cancelled, timeout=30000):
        window.home_screen.start_btn.click()

    assert triggered_cancel is True
    assert window.stack.currentWidget() is window.home_screen
    assert list(out_dir.glob("*.png")) == []
    assert list(out_dir.glob("*.jpg")) == []


def test_invalid_file_emits_failed_with_helpful_message(
    qtbot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corrupt = tmp_path / "broken.mp4"
    corrupt.write_bytes(b"corrupted-video-bytes" * 20)
    monkeypatch.setattr("app.workers.processing_worker.is_ffmpeg_available", lambda: False)

    thread = QThread()
    worker = ProcessingWorker(video_path=corrupt, output_dir=tmp_path / "out", config=Config(use_mediapipe=False))
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.failed.connect(thread.quit)
    worker.finished.connect(thread.quit)

    try:
        with qtbot.waitSignal(worker.failed, timeout=10000) as blocker:
            thread.start()
        err_msg = blocker.args[0]
        assert "broken.mp4" in err_msg
        assert "FFmpeg" in err_msg
    finally:
        thread.quit()
        thread.wait(3000)
        worker.deleteLater()
        thread.deleteLater()
