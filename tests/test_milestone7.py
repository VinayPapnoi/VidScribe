"""Milestone 7 tests for GalleryModel, GalleryScreen, and review dialogs."""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import pytest

from app.core.screenshot_selector import SelectionResult, SelectionStats
from app.models.frame_data import FrameData
from app.models.gallery_model import GalleryModel, format_removal_reason
from app.ui.gallery_screen import (
    AddFrameDialog,
    FullSizeViewerDialog,
    GalleryScreen,
    RemovedFramesDialog,
)
from app.utils.config import Config
from tests.synthetic import make_page, make_video


@pytest.fixture(autouse=True)
def _offscreen_qt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")


def _make_sample_frames(tmp_path: Path) -> list[FrameData]:
    frames: list[FrameData] = []
    specs = [
        (0, 1.0, True, "selected", 85.0),
        (1, 2.0, False, "duplicate_of=0", 84.0),
        (2, 5.0, False, "blurry", 18.0),
        (3, 8.0, True, "selected", 88.0),
        (4, 12.0, True, "low_confidence", 42.0),
    ]
    for idx, ts, sel, notes, q in specs:
        img_path = ""
        if sel:
            p = tmp_path / f"frame_{idx:02d}.png"
            cv2.imwrite(str(p), make_page(lines=3 + idx, seed=100 + idx))
            img_path = str(p)
        frames.append(
            FrameData(
                index=idx,
                timestamp_sec=ts,
                image_path=img_path,
                quality_score=q,
                sharpness=1500.0 if q > 30 else 5.0,
                is_selected=sel,
                notes=notes,
            )
        )
    return frames


def test_gallery_model_has_no_pyside6_imports() -> None:
    tree = ast.parse(Path("app/models/gallery_model.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("PySide6")


def test_gallery_model_remove_restore_reorder_manual_add_and_undo(tmp_path: Path) -> None:
    frames = _make_sample_frames(tmp_path)
    model = GalleryModel(frames)

    assert [f.index for f in model.selected_frames] == [0, 3, 4]
    assert [f.index for f in model.removed_frames] == [1, 2]
    assert model.can_undo is False

    # 1) Remove keeps file on disk and moves frame to removed state.
    removed = model.remove(3)
    assert removed.is_selected is False
    assert Path(removed.image_path).exists()
    assert [f.index for f in model.selected_frames] == [0, 4]
    assert [f.index for f in model.removed_frames] == [1, 2, 3]
    assert model.can_undo is True

    # Undo remove -> restored at exact previous position.
    assert model.undo() is True
    assert [f.index for f in model.selected_frames] == [0, 3, 4]
    assert model.get_frame(3).is_selected is True

    # 2) Restore removed item
    model.remove(3)
    restored = model.restore(3)
    assert restored.is_selected is True
    assert [f.index for f in model.selected_frames] == [0, 3, 4]

    # 3) Reorder and move_left/move_right + undo
    model.reorder([4, 0, 3])
    assert [f.index for f in model.selected_frames] == [4, 0, 3]
    assert model.move_left(0) is True
    assert [f.index for f in model.selected_frames] == [0, 4, 3]
    assert model.move_right(4) is True
    assert [f.index for f in model.selected_frames] == [0, 3, 4]
    assert model.undo() is True
    assert [f.index for f in model.selected_frames] == [0, 4, 3]

    with pytest.raises(ValueError):
        model.reorder([0, 4])

    # 4) Manual add inserts chronologically, and can still be reordered afterward.
    model.load_frames(frames)  # reset to [0 (1s), 3 (8s), 4 (12s)]
    manual_path = tmp_path / "manual.png"
    cv2.imwrite(str(manual_path), make_page(lines=6, seed=999))
    inserted = model.add_manual_frame(
        FrameData(index=-1, timestamp_sec=5.5, image_path=str(manual_path), quality_score=82.0)
    )
    assert [f.timestamp_sec for f in model.selected_frames] == [1.0, 5.5, 8.0, 12.0]
    assert model.move_left(inserted.index) is True
    assert [f.timestamp_sec for f in model.selected_frames] == [5.5, 1.0, 8.0, 12.0]

    # Undo move_left, then undo manual add.
    assert model.undo() is True
    assert [f.timestamp_sec for f in model.selected_frames] == [1.0, 5.5, 8.0, 12.0]
    assert model.undo() is True
    assert [f.timestamp_sec for f in model.selected_frames] == [1.0, 8.0, 12.0]
    assert model.undo() is False


def test_format_removal_reason() -> None:
    assert format_removal_reason("blurry") == "blurry"
    assert format_removal_reason("obstructed") == "obstructed"
    assert format_removal_reason("duplicate_of=5") == "duplicate of #5"
    assert format_removal_reason("superseded_by=12") == "superseded by #12"
    assert format_removal_reason("removed_by_user") == "removed by user"


def test_gallery_screen_populates_remove_restore_and_manual_add(qtbot, tmp_path: Path) -> None:
    vid = tmp_path / "demo_b.mp4"
    make_video(vid, scenario="b")  # 16s video
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    frames = _make_sample_frames(work_dir)
    result = SelectionResult(
        selected_frames=[f for f in frames if f.is_selected],
        all_frames=frames,
        stats=SelectionStats(frames_analyzed=len(frames), frames_selected=3),
        work_dir=str(work_dir),
    )

    screen = GalleryScreen(config=Config(use_mediapipe=False))
    qtbot.addWidget(screen)
    screen.load_result(result, video_path=vid, duration_sec=16.0)

    # Populated with 3 selected cards, including low-confidence badge.
    assert screen.list_widget.count() == 3
    assert "3 selected" in screen.summary_label.text()
    assert "(2)" in screen.why_removed_btn.text()

    # Remove selected card -> 2 cards left; file still exists on disk.
    screen.list_widget.setCurrentRow(1)
    removed_path = Path(screen.model.selected_frames[1].image_path)
    screen.remove_btn.click()
    assert screen.list_widget.count() == 2
    assert removed_path.exists()
    assert "(3)" in screen.why_removed_btn.text()

    # Open RemovedFramesDialog and restore an algorithm-dropped frame (#2 blurry -> extracts from video).
    removed_dlg = RemovedFramesDialog(
        model=screen.model,
        video_path=vid,
        work_dir=work_dir,
        config=Config(use_mediapipe=False),
        parent=screen,
    )
    qtbot.addWidget(removed_dlg)
    assert removed_dlg.list_widget.count() == 3
    assert "duplicate of #0" in removed_dlg.list_widget.item(0).text()
    assert "blurry" in removed_dlg.list_widget.item(1).text()
    assert "removed by user" in removed_dlg.list_widget.item(2).text()

    # Restore frame #2 (which had image_path="" before restore).
    removed_dlg.list_widget.setCurrentRow(1)
    removed_dlg.restore_btn.click()
    screen.refresh()
    assert screen.list_widget.count() == 3
    assert Path(screen.model.get_frame(2).image_path).is_file()

    # Add screenshot manually from video at t=10.0s -> chronological insertion.
    add_dlg = AddFrameDialog(
        video_path=vid,
        duration_sec=16.0,
        work_dir=work_dir,
        config=Config(use_mediapipe=False),
        parent=screen,
    )
    qtbot.addWidget(add_dlg)
    add_dlg.set_timestamp(10.0)
    add_dlg.capture_and_accept()
    assert add_dlg.captured_frame_data is not None
    screen.model.add_manual_frame(add_dlg.captured_frame_data)
    screen.refresh()

    assert screen.list_widget.count() == 4
    timestamps = [f.timestamp_sec for f in screen.model.selected_frames]
    assert timestamps == sorted(timestamps)
    assert any(abs(t - 10.0) <= 0.25 for t in timestamps)

    # Full-size viewer dialog zooms and steps Next/Prev cleanly.
    viewer = FullSizeViewerDialog(screen.model.selected_frames, start_pos=0, parent=screen)
    qtbot.addWidget(viewer)
    viewer.zoom_in_btn.click()
    viewer.next_btn.click()
    viewer.prev_btn.click()
    viewer.fit_btn.click()
    assert viewer.info_label.text().startswith("1/4")
