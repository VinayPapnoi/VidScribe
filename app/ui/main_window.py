"""Main application window coordinating screens and background processing worker."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox, QStackedWidget

from app.core.pdf_exporter import export_pdf
from app.core.screenshot_selector import SelectionResult
from app.ui.gallery_screen import GalleryScreen
from app.ui.home_screen import HomeScreen
from app.ui.processing_screen import ProcessingScreen
from app.utils.config import Config
from app.workers.processing_worker import ProcessingWorker


class MainWindow(QMainWindow):
    """Top-level desktop window using QStackedWidget to manage screens."""

    processing_completed = Signal(object)
    processing_failed = Signal(str)
    processing_cancelled = Signal()

    def __init__(
        self,
        config: Optional[Config] = None,
        show_dialogs: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config or Config()
        self._show_dialogs = show_dialogs
        self._thread: Optional[QThread] = None
        self._worker: Optional[ProcessingWorker] = None
        self._current_video_path: Optional[Path] = None
        self._current_duration_sec: float = 0.0
        self._current_run_config: Config = self._config
        self.last_result: Optional[SelectionResult] = None
        self.last_error: Optional[str] = None

        self.setWindowTitle("LectureNotes AI")
        self.resize(980, 640)

        self.stack = QStackedWidget()
        self.home_screen = HomeScreen(config=self._config)
        self.processing_screen = ProcessingScreen()
        self.gallery_screen = GalleryScreen(config=self._config)

        self.stack.addWidget(self.home_screen)
        self.stack.addWidget(self.processing_screen)
        self.stack.addWidget(self.gallery_screen)
        self.setCentralWidget(self.stack)

        self.home_screen.start_requested.connect(self.start_processing)
        self.processing_screen.cancel_requested.connect(self.cancel_processing)
        self.gallery_screen.back_requested.connect(self._go_home)
        self.gallery_screen.export_requested.connect(self._on_quick_export)

    def start_processing(
        self,
        video_path: str,
        output_dir: str,
        interval_sec: float,
        enhance: bool,
    ) -> None:
        """Launch ``ProcessingWorker`` on a dedicated ``QThread``."""
        if self._thread is not None and self._thread.isRunning():
            return

        self.last_error = None
        self.last_result = None
        self._current_video_path = Path(video_path)
        self._current_duration_sec = 0.0
        self.processing_screen.reset()
        self.stack.setCurrentWidget(self.processing_screen)

        run_cfg = Config(
            sample_interval_sec=interval_sec,
            enhance=enhance,
            use_mediapipe=self._config.use_mediapipe,
        )
        self._current_run_config = run_cfg
        thread = QThread(self)
        worker = ProcessingWorker(
            video_path=Path(video_path),
            output_dir=Path(output_dir),
            config=run_cfg,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.metadata_loaded.connect(self._on_metadata_loaded)
        worker.stage_changed.connect(self.processing_screen.set_stage)
        worker.progress.connect(self.processing_screen.set_progress)
        worker.stats_updated.connect(self.processing_screen.update_stats)
        worker.finished.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_worker_cancelled)

        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.cancelled.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_worker_refs)

        self._thread = thread
        self._worker = worker
        thread.start()

    def cancel_processing(self) -> None:
        """Cooperatively request cancellation of the running worker."""
        if self._worker is not None:
            self._worker.request_cancel()

    def _clear_worker_refs(self) -> None:
        self._thread = None
        self._worker = None

    def _on_metadata_loaded(self, duration_sec: float) -> None:
        self._current_duration_sec = float(duration_sec)
        self.processing_screen.set_duration(duration_sec)

    def _go_home(self) -> None:
        self.stack.setCurrentWidget(self.home_screen)

    def _on_quick_export(self, frames: list) -> None:
        if not frames:
            return
        if not self._show_dialogs:
            return
        default_dir = (
            str(Path(self.last_result.work_dir) / "lecture_notes.pdf")
            if self.last_result and self.last_result.work_dir
            else "lecture_notes.pdf"
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Lecture Notes PDF",
            default_dir,
            "PDF Files (*.pdf)",
        )
        if not out_path:
            return
        res = export_pdf(
            frames,
            out_path,
            include_timestamps=True,
            config=self._current_run_config,
            preserve_order=True,
        )
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported {res.image_count} screenshot(s) to {res.output_path} ({res.page_count} page(s)).",
        )

    def _on_worker_finished(self, result: SelectionResult) -> None:
        self.last_result = result
        self.gallery_screen.load_result(
            result,
            video_path=self._current_video_path,
            duration_sec=self._current_duration_sec,
        )
        self.stack.setCurrentWidget(self.gallery_screen)
        self.processing_completed.emit(result)

    def _on_worker_failed(self, message: str) -> None:
        self.last_error = message
        self.stack.setCurrentWidget(self.home_screen)
        self.processing_failed.emit(message)
        if self._show_dialogs:
            QMessageBox.warning(self, "Could Not Process Video", message)

    def _on_worker_cancelled(self) -> None:
        self.stack.setCurrentWidget(self.home_screen)
        self.processing_cancelled.emit()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure background thread shuts down cleanly when window closes."""
        if self._thread is not None and self._thread.isRunning():
            self.cancel_processing()
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(event)
