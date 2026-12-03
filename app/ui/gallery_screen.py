"""Screenshot review gallery screen, lazy thumbnail cache, and inspection dialogs."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDropEvent, QFont, QIcon, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core import frame_quality
from app.core.duplicate_detector import compute_phash
from app.core.frame_extractor import extract_frame_at
from app.core.screenshot_selector import SelectionResult
from app.core.visibility_detector import detect_obstruction
from app.models.frame_data import FrameData
from app.models.gallery_model import GalleryModel, format_removal_reason
from app.utils.config import Config
from app.utils.file_utils import format_duration_hms


def _bgr_to_qimage(bgr: np.ndarray) -> QImage:
    """Convert a BGR numpy array into a standalone ``QImage``."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class _ThumbnailCache:
    """Bounded LRU cache that decodes scaled thumbnails lazily without full-res RAM."""

    def __init__(self, width: int, height: int, max_items: int) -> None:
        self.width = width
        self.height = height
        self.max_items = max(1, max_items)
        self._cache: OrderedDict[Tuple[str, bool], QPixmap] = OrderedDict()

    def clear(self) -> None:
        self._cache.clear()

    def make_placeholder(self) -> QPixmap:
        pix = QPixmap(self.width, self.height)
        pix.fill(QColor("#e2e8f0"))
        return pix

    def get(self, image_path: str, low_confidence: bool = False) -> QPixmap:
        key = (image_path, low_confidence)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        canvas = QPixmap(self.width, self.height)
        canvas.fill(QColor("#f8fafc"))

        reader = QImageReader(image_path)
        orig_size = reader.size()
        if orig_size.isValid() and orig_size.width() > 0 and orig_size.height() > 0:
            scaled_size = orig_size.scaled(
                QSize(self.width, self.height),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
            reader.setScaledSize(scaled_size)
        qimg = reader.read()

        painter = QPainter(canvas)
        try:
            if not qimg.isNull():
                thumb = QPixmap.fromImage(qimg)
                if thumb.width() > self.width or thumb.height() > self.height:
                    thumb = thumb.scaled(
                        self.width,
                        self.height,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                x = (self.width - thumb.width()) // 2
                y = (self.height - thumb.height()) // 2
                painter.drawPixmap(x, y, thumb)

            if low_confidence:
                badge_rect = QRect(6, 6, 118, 20)
                painter.fillRect(badge_rect, QColor("#d97706"))
                painter.setPen(QColor("#ffffff"))
                font = QFont("Segoe UI", 8, QFont.Weight.Bold)
                painter.setFont(font)
                painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, "LOW CONFIDENCE")
        finally:
            painter.end()

        self._cache[key] = canvas
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return canvas


class _GalleryListWidget(QListWidget):
    """Icon-mode QListWidget supporting drag-and-drop internal reordering."""

    order_changed = Signal(list)

    def __init__(self, thumb_size: QSize, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setFlow(QListWidget.Flow.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setMovement(QListWidget.Movement.Snap)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setIconSize(thumb_size)
        self.setGridSize(QSize(thumb_size.width() + 28, thumb_size.height() + 48))
        self.setSpacing(10)

    def dropEvent(self, event: QDropEvent) -> None:
        super().dropEvent(event)
        new_order = [
            int(self.item(i).data(Qt.ItemDataRole.UserRole))
            for i in range(self.count())
        ]
        self.order_changed.emit(new_order)


class FullSizeViewerDialog(QDialog):
    """Zoom/pan full-resolution screenshot viewer with Next/Previous navigation."""

    def __init__(
        self,
        frames: List[FrameData],
        start_pos: int = 0,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Screenshot Viewer")
        self.resize(960, 660)
        self._frames = frames
        self._pos = max(0, min(start_pos, max(0, len(frames) - 1)))
        self._zoom = 1.0
        self._fit_mode = True
        self._current_pixmap: Optional[QPixmap] = None
        self._drag_origin = None

        self._build_ui()
        self._render_current()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()

        self.prev_btn = QPushButton("← Prev")
        self.next_btn = QPushButton("Next →")
        self.zoom_out_btn = QPushButton("Zoom -")
        self.zoom_in_btn = QPushButton("Zoom +")
        self.actual_btn = QPushButton("100%")
        self.fit_btn = QPushButton("Fit")
        self.info_label = QLabel("")

        toolbar.addWidget(self.prev_btn)
        toolbar.addWidget(self.next_btn)
        toolbar.addSpacing(12)
        toolbar.addWidget(self.zoom_out_btn)
        toolbar.addWidget(self.zoom_in_btn)
        toolbar.addWidget(self.actual_btn)
        toolbar.addWidget(self.fit_btn)
        toolbar.addStretch(1)
        toolbar.addWidget(self.info_label)
        layout.addLayout(toolbar)

        self.scroll_area = QScrollArea()
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setWidgetResizable(False)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setWidget(self.image_label)
        layout.addWidget(self.scroll_area, stretch=1)

        self.prev_btn.clicked.connect(self._go_prev)
        self.next_btn.clicked.connect(self._go_next)
        self.zoom_out_btn.clicked.connect(lambda: self._set_zoom(self._zoom / 1.25))
        self.zoom_in_btn.clicked.connect(lambda: self._set_zoom(self._zoom * 1.25))
        self.actual_btn.clicked.connect(lambda: self._set_zoom(1.0))
        self.fit_btn.clicked.connect(self._enable_fit)

    def _enable_fit(self) -> None:
        self._fit_mode = True
        self._update_pixmap_scale()

    def _set_zoom(self, factor: float) -> None:
        self._fit_mode = False
        self._zoom = max(0.2, min(4.0, factor))
        self._update_pixmap_scale()

    def _go_prev(self) -> None:
        if self._pos > 0:
            self._pos -= 1
            self._render_current()

    def _go_next(self) -> None:
        if self._pos < len(self._frames) - 1:
            self._pos += 1
            self._render_current()

    def _render_current(self) -> None:
        if not self._frames:
            self._current_pixmap = None
            self.image_label.clear()
            return
        frame = self._frames[self._pos]
        self._current_pixmap = QPixmap(frame.image_path)
        self.prev_btn.setEnabled(self._pos > 0)
        self.next_btn.setEnabled(self._pos < len(self._frames) - 1)
        self.info_label.setText(
            f"{self._pos + 1}/{len(self._frames)}  |  "
            f"{format_duration_hms(frame.timestamp_sec)}  |  "
            f"Quality: {frame.quality_score:.1f}  |  {frame.notes or 'selected'}"
        )
        self._update_pixmap_scale()

    def _update_pixmap_scale(self) -> None:
        if self._current_pixmap is None or self._current_pixmap.isNull():
            return
        if self._fit_mode:
            viewport = self.scroll_area.viewport().size()
            target_w = max(100, viewport.width() - 12)
            target_h = max(100, viewport.height() - 12)
            scaled = self._current_pixmap.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        else:
            scaled = self._current_pixmap.scaled(
                max(1, int(self._current_pixmap.width() * self._zoom)),
                max(1, int(self._current_pixmap.height() * self._zoom)),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        self.image_label.setPixmap(scaled)
        self.image_label.resize(scaled.size())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_mode:
            self._update_pixmap_scale()


class AddFrameDialog(QDialog):
    """Dialog for seeking inside the source video and manually adding a full-res frame."""

    def __init__(
        self,
        video_path: Path,
        duration_sec: float,
        work_dir: Path,
        config: Config,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Screenshot from Video")
        self.resize(620, 470)
        self._video_path = Path(video_path)
        self._duration_sec = max(0.0, float(duration_sec))
        self._work_dir = Path(work_dir)
        self._config = config
        self._current_bgr: Optional[np.ndarray] = None
        self._current_ts: float = 0.0
        self.captured_frame_data: Optional[FrameData] = None

        self._build_ui()
        self.set_timestamp(0.0)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.preview_label = QLabel("Loading preview...")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(480, 270)
        self.preview_label.setStyleSheet("background-color: #0f172a; color: #e2e8f0; border-radius: 6px;")
        layout.addWidget(self.preview_label, stretch=1)

        controls = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(1, int(round(self._duration_sec * 10))))
        self.time_spin = QDoubleSpinBox()
        self.time_spin.setRange(0.0, max(0.0, self._duration_sec))
        self.time_spin.setSingleStep(0.2)
        self.time_spin.setDecimals(1)
        self.time_spin.setSuffix(" s")

        controls.addWidget(QLabel("Time:"))
        controls.addWidget(self.slider, stretch=1)
        controls.addWidget(self.time_spin)
        layout.addLayout(controls)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.add_btn = QPushButton("Add Screenshot")
        self.add_btn.setObjectName("PrimaryButton")
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.add_btn)
        layout.addLayout(buttons)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.time_spin.valueChanged.connect(self._on_spin_changed)
        self.cancel_btn.clicked.connect(self.reject)
        self.add_btn.clicked.connect(self.capture_and_accept)

    def _on_slider_changed(self, value: int) -> None:
        ts = value / 10.0
        self.time_spin.blockSignals(True)
        self.time_spin.setValue(ts)
        self.time_spin.blockSignals(False)
        self._load_preview(ts)

    def _on_spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(value * 10)))
        self.slider.blockSignals(False)
        self._load_preview(value)

    def set_timestamp(self, timestamp_sec: float) -> None:
        """Set slider/spinbox to ``timestamp_sec`` and update the live frame preview."""
        clamped = max(0.0, min(self._duration_sec, float(timestamp_sec)))
        self.time_spin.setValue(clamped)

    def _load_preview(self, timestamp_sec: float) -> None:
        try:
            actual_ts, bgr = extract_frame_at(self._video_path, timestamp_sec, self._config)
        except Exception as exc:
            self._current_bgr = None
            self.preview_label.setText(f"Preview unavailable: {exc}")
            return

        self._current_ts = actual_ts
        self._current_bgr = bgr
        qimg = _bgr_to_qimage(bgr)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pix)

    def capture_and_accept(self) -> None:
        """Save the previewed full-resolution frame to disk and accept the dialog."""
        if self._current_bgr is None:
            self._load_preview(self.time_spin.value())
        if self._current_bgr is None:
            self.reject()
            return

        self._work_dir.mkdir(parents=True, exist_ok=True)
        ms = int(round(self._current_ts * 1000))
        out_path = self._work_dir / f"manual_t{ms:08d}.png"
        counter = 1
        while out_path.exists():
            out_path = self._work_dir / f"manual_t{ms:08d}_{counter}.png"
            counter += 1

        if not cv2.imwrite(str(out_path), self._current_bgr):
            QMessageBox.warning(self, "Save Error", f"Failed to write {out_path}")
            return

        metrics = frame_quality.evaluate_frame(self._current_bgr, self._config)
        vis = detect_obstruction(self._current_bgr, config=self._config, use_mediapipe=False)
        phash = compute_phash(self._current_bgr, self._config)

        self.captured_frame_data = FrameData(
            index=-1,
            timestamp_sec=float(self._current_ts),
            image_path=str(out_path),
            quality_score=metrics.quality_score,
            sharpness=metrics.sharpness,
            obstruction_ratio=vis.content_obstruction_ratio,
            phash=phash,
            is_selected=True,
            group_id=None,
            notes="manual_add",
        )
        self.accept()


class RemovedFramesDialog(QDialog):
    """Dialog showing rejected/removed frames with reasons and one-click Restore."""

    frame_restored = Signal(int)

    def __init__(
        self,
        model: GalleryModel,
        video_path: Optional[Path],
        work_dir: Path,
        config: Config,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Why Was This Removed?")
        self.resize(760, 480)
        self._model = model
        self._video_path = video_path
        self._work_dir = work_dir
        self._config = config
        self._build_ui()
        self._populate()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.list_widget = QListWidget()
        self.preview_label = QLabel("Select a frame to inspect")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(320, 220)
        self.preview_label.setStyleSheet("background-color: #f1f5f9; border-radius: 6px;")

        splitter.addWidget(self.list_widget)
        splitter.addWidget(self.preview_label)
        splitter.setSizes([400, 320])
        layout.addWidget(splitter, stretch=1)

        footer = QHBoxLayout()
        self.restore_btn = QPushButton("Restore Selected")
        self.restore_btn.setObjectName("PrimaryButton")
        self.restore_btn.setEnabled(False)
        self.close_btn = QPushButton("Close")
        footer.addStretch(1)
        footer.addWidget(self.restore_btn)
        footer.addWidget(self.close_btn)
        layout.addLayout(footer)

        self.list_widget.currentRowChanged.connect(self._on_selection_changed)
        self.restore_btn.clicked.connect(self._on_restore_clicked)
        self.close_btn.clicked.connect(self.accept)

    def _populate(self) -> None:
        self.list_widget.clear()
        for frame in self._model.removed_frames:
            reason = format_removal_reason(frame.notes)
            label = (
                f"#{frame.index}  |  {format_duration_hms(frame.timestamp_sec)}  |  "
                f"{reason}  (Q: {frame.quality_score:.1f})"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, frame.index)
            self.list_widget.addItem(item)
        self.restore_btn.setEnabled(self.list_widget.count() > 0 and self.list_widget.currentRow() >= 0)

    def _on_selection_changed(self, row: int) -> None:
        if row < 0:
            self.restore_btn.setEnabled(False)
            self.preview_label.setText("Select a frame to inspect")
            return

        self.restore_btn.setEnabled(True)
        frame_idx = int(self.list_widget.item(row).data(Qt.ItemDataRole.UserRole))
        frame = self._model.get_frame(frame_idx)

        if frame.image_path and Path(frame.image_path).is_file():
            pix = QPixmap(frame.image_path)
        elif self._video_path is not None and self._video_path.is_file():
            try:
                _, bgr = extract_frame_at(self._video_path, frame.timestamp_sec, self._config)
                pix = QPixmap.fromImage(_bgr_to_qimage(bgr))
            except Exception:
                pix = QPixmap()
        else:
            pix = QPixmap()

        if pix.isNull():
            self.preview_label.setText(f"Frame #{frame.index}\n({format_removal_reason(frame.notes)})")
        else:
            scaled = pix.scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview_label.setPixmap(scaled)

    def _on_restore_clicked(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        frame_idx = int(self.list_widget.item(row).data(Qt.ItemDataRole.UserRole))
        frame = self._model.get_frame(frame_idx)

        extracted_path: Optional[str] = None
        if not frame.image_path or not Path(frame.image_path).is_file():
            if self._video_path is None or not self._video_path.is_file():
                QMessageBox.warning(self, "Cannot Restore", "Original video is unavailable to extract this frame.")
                return
            _, bgr = extract_frame_at(self._video_path, frame.timestamp_sec, self._config)
            self._work_dir.mkdir(parents=True, exist_ok=True)
            out_path = self._work_dir / f"restored_{frame.index:05d}_t{frame.timestamp_sec:07.2f}s.png"
            if not cv2.imwrite(str(out_path), bgr):
                QMessageBox.warning(self, "Cannot Restore", f"Failed to write {out_path}")
                return
            extracted_path = str(out_path)

        self._model.restore(frame_idx, image_path=extracted_path)
        self.frame_restored.emit(frame_idx)
        self._populate()


class GalleryScreen(QWidget):
    """Review screen displaying selected screenshots with reorder/remove/restore/add."""

    back_requested = Signal()
    export_requested = Signal(list)

    def __init__(
        self,
        config: Optional[Config] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ScreenRoot")
        self._config = config or Config()
        self.model = GalleryModel()
        self._video_path: Optional[Path] = None
        self._duration_sec: float = 0.0
        self._work_dir: Path = Path(".")
        self._thumb_cache = _ThumbnailCache(
            width=self._config.gallery_thumb_width,
            height=self._config.gallery_thumb_height,
            max_items=self._config.gallery_thumb_cache_max,
        )
        self._placeholder_icon = QIcon(self._thumb_cache.make_placeholder())
        self._loaded_thumb_keys: set[Tuple[int, str, bool]] = set()
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        self.title_label = QLabel("Review Selected Screenshots")
        self.title_label.setObjectName("TitleLabel")
        self.summary_label = QLabel("0 selected  |  0 removed/rejected")
        self.summary_label.setObjectName("SubtitleLabel")
        title_box.addWidget(self.title_label)
        title_box.addWidget(self.summary_label)
        header.addLayout(title_box, stretch=1)

        self.back_btn = QPushButton("Back to Home")
        self.export_btn = QPushButton("Export...")
        self.export_btn.setObjectName("PrimaryButton")
        header.addWidget(self.back_btn)
        header.addWidget(self.export_btn)
        layout.addLayout(header)

        toolbar = QHBoxLayout()
        self.view_btn = QPushButton("View Full Size")
        self.move_left_btn = QPushButton("← Move Left")
        self.move_right_btn = QPushButton("Move Right →")
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setObjectName("DangerButton")
        self.undo_btn = QPushButton("Undo")
        self.add_frame_btn = QPushButton("+ Add Screenshot from Video")
        self.why_removed_btn = QPushButton("Why Was This Removed? (0)")

        toolbar.addWidget(self.view_btn)
        toolbar.addWidget(self.move_left_btn)
        toolbar.addWidget(self.move_right_btn)
        toolbar.addWidget(self.remove_btn)
        toolbar.addWidget(self.undo_btn)
        toolbar.addStretch(1)
        toolbar.addWidget(self.add_frame_btn)
        toolbar.addWidget(self.why_removed_btn)
        layout.addLayout(toolbar)

        thumb_size = QSize(
            self._config.gallery_thumb_width,
            self._config.gallery_thumb_height,
        )
        self.list_widget = _GalleryListWidget(thumb_size=thumb_size)
        layout.addWidget(self.list_widget, stretch=1)

    def _connect_signals(self) -> None:
        self.back_btn.clicked.connect(self.back_requested.emit)
        self.export_btn.clicked.connect(lambda: self.export_requested.emit(self.model.selected_frames))
        self.view_btn.clicked.connect(self.open_viewer_for_selected)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self.open_viewer_for_selected())
        self.list_widget.currentRowChanged.connect(lambda _row: self._update_action_states())
        self.list_widget.order_changed.connect(self._on_drag_reordered)
        self.list_widget.verticalScrollBar().valueChanged.connect(lambda _v: self._populate_visible_thumbnails())
        self.move_left_btn.clicked.connect(self.move_selected_left)
        self.move_right_btn.clicked.connect(self.move_selected_right)
        self.remove_btn.clicked.connect(self.remove_selected)
        self.undo_btn.clicked.connect(self.undo_last_action)
        self.add_frame_btn.clicked.connect(self.open_add_frame_dialog)
        self.why_removed_btn.clicked.connect(self.open_removed_dialog)

    def load_result(
        self,
        result: SelectionResult,
        video_path: Optional[Path] = None,
        duration_sec: float = 0.0,
    ) -> None:
        """Populate the gallery from a completed ``SelectionResult``."""
        self._video_path = Path(video_path) if video_path is not None else None
        self._duration_sec = float(duration_sec)
        if self._duration_sec <= 0.0 and result.all_frames:
            self._duration_sec = max(f.timestamp_sec for f in result.all_frames)
        self._work_dir = Path(result.work_dir) if result.work_dir else Path(".")
        self._thumb_cache.clear()
        self._loaded_thumb_keys.clear()
        frames = result.all_frames if result.all_frames else result.selected_frames
        self.model.load_frames(frames)
        self.refresh()

    def refresh(self) -> None:
        """Rebuild list items from ``self.model`` and lazily bind visible thumbnails."""
        selected = self.model.selected_frames
        removed_count = len(self.model.removed_frames)

        current_id = self._current_frame_index()
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        self._loaded_thumb_keys.clear()

        target_row = -1
        for row, frame in enumerate(selected):
            ts_str = format_duration_hms(frame.timestamp_sec)
            suffix = " [Low Conf]" if frame.notes == "low_confidence" else ""
            item = QListWidgetItem(self._placeholder_icon, f"{ts_str}  |  Q: {frame.quality_score:.0f}{suffix}")
            item.setData(Qt.ItemDataRole.UserRole, frame.index)
            item.setToolTip(
                f"Frame #{frame.index}\nTime: {ts_str}\nQuality: {frame.quality_score:.1f}\n"
                f"Sharpness: {frame.sharpness:.1f}\nNotes: {frame.notes}"
            )
            self.list_widget.addItem(item)
            if frame.index == current_id:
                target_row = row

        if target_row >= 0:
            self.list_widget.setCurrentRow(target_row)
        elif selected:
            self.list_widget.setCurrentRow(0)
        self.list_widget.blockSignals(False)

        self.summary_label.setText(
            f"{len(selected)} selected  |  {removed_count} removed/rejected"
        )
        self.why_removed_btn.setText(f"Why Was This Removed? ({removed_count})")
        self.add_frame_btn.setEnabled(self._video_path is not None and self._video_path.is_file())
        self._update_action_states()
        self._populate_visible_thumbnails()

    def _populate_visible_thumbnails(self) -> None:
        """Lazily decode and bind thumbnails only for items near the viewport."""
        count = self.list_widget.count()
        if count == 0:
            return
        viewport_rect = self.list_widget.viewport().rect().adjusted(-120, -240, 120, 240)
        selected_map = {f.index: f for f in self.model.selected_frames}

        for row in range(count):
            item = self.list_widget.item(row)
            item_rect = self.list_widget.visualItemRect(item)
            # When the widget isn't yet laid out (e.g. offscreen), load first few items lazily.
            in_view = item_rect.intersects(viewport_rect) if not item_rect.isEmpty() else (row < 12)
            if not in_view:
                continue

            frame_idx = int(item.data(Qt.ItemDataRole.UserRole))
            frame = selected_map.get(frame_idx)
            if frame is None or not frame.image_path:
                continue
            low_conf = frame.notes == "low_confidence"
            cache_key = (frame_idx, frame.image_path, low_conf)
            if cache_key in self._loaded_thumb_keys:
                continue
            pix = self._thumb_cache.get(frame.image_path, low_confidence=low_conf)
            item.setIcon(QIcon(pix))
            self._loaded_thumb_keys.add(cache_key)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._populate_visible_thumbnails()

    def _current_frame_index(self) -> Optional[int]:
        row = self.list_widget.currentRow()
        if row < 0 or row >= self.list_widget.count():
            return None
        return int(self.list_widget.item(row).data(Qt.ItemDataRole.UserRole))

    def _update_action_states(self) -> None:
        row = self.list_widget.currentRow()
        count = self.list_widget.count()
        has_sel = 0 <= row < count
        self.view_btn.setEnabled(has_sel)
        self.remove_btn.setEnabled(has_sel)
        self.move_left_btn.setEnabled(has_sel and row > 0)
        self.move_right_btn.setEnabled(has_sel and row < count - 1)
        self.undo_btn.setEnabled(self.model.can_undo)
        self.export_btn.setEnabled(count > 0)

    def _on_drag_reordered(self, new_order: List[int]) -> None:
        self.model.reorder(new_order)
        self.refresh()

    def move_selected_left(self) -> None:
        idx = self._current_frame_index()
        if idx is not None and self.model.move_left(idx):
            self.refresh()

    def move_selected_right(self) -> None:
        idx = self._current_frame_index()
        if idx is not None and self.model.move_right(idx):
            self.refresh()

    def remove_selected(self) -> None:
        idx = self._current_frame_index()
        if idx is not None:
            self.model.remove(idx)
            self.refresh()

    def undo_last_action(self) -> None:
        if self.model.undo():
            self.refresh()

    def open_viewer_for_selected(self) -> None:
        frames = self.model.selected_frames
        if not frames:
            return
        row = max(0, self.list_widget.currentRow())
        dlg = FullSizeViewerDialog(frames, start_pos=row, parent=self)
        dlg.exec()

    def open_add_frame_dialog(self) -> None:
        if self._video_path is None or not self._video_path.is_file():
            return
        dlg = AddFrameDialog(
            video_path=self._video_path,
            duration_sec=self._duration_sec,
            work_dir=self._work_dir,
            config=self._config,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.captured_frame_data is not None:
            self.model.add_manual_frame(dlg.captured_frame_data)
            self.refresh()

    def open_removed_dialog(self) -> None:
        dlg = RemovedFramesDialog(
            model=self.model,
            video_path=self._video_path,
            work_dir=self._work_dir,
            config=self._config,
            parent=self,
        )
        dlg.frame_restored.connect(lambda _idx: self.refresh())
        dlg.exec()
        self.refresh()
