"""Background QObject worker running the Milestone 4 selection pipeline."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Union

from PySide6.QtCore import QObject, Signal, Slot

from app.core.screenshot_selector import SelectionResult, select_screenshots
from app.core.video_processor import (
    UnreadableVideoError,
    UnsupportedVideoError,
    VideoProcessingError,
    get_video_metadata,
    is_ffmpeg_available,
)
from app.utils.config import Config


class ProcessingWorker(QObject):
    """Runs video inspection and screenshot selection off the GUI thread."""

    stage_changed = Signal(str)
    progress = Signal(int)
    stats_updated = Signal(int, int, int, int)
    metadata_loaded = Signal(float)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        video_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        config: Optional[Config] = None,
    ) -> None:
        super().__init__()
        self.video_path = Path(video_path)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.config = config or Config()
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        """Set the cooperative cancellation flag from any thread."""
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested."""
        return self._cancel_event.is_set()

    def _format_friendly_error(self, exc: Exception) -> str:
        """Convert backend exceptions into actionable user-facing messages."""
        if isinstance(exc, UnsupportedVideoError):
            return (
                f"Unsupported video file: {exc}\n\n"
                "Please choose an MP4, MKV, MOV, or AVI video."
            )
        if isinstance(exc, UnreadableVideoError):
            base = f"Unable to read video '{self.video_path.name}': {exc}"
            if not is_ffmpeg_available():
                base += (
                    "\n\nTip: FFmpeg was not found on your system PATH. "
                    "Installing FFmpeg enables fallback decoding for additional codecs."
                )
            return base
        return f"Unexpected error while processing video: {exc}"

    @Slot()
    def run(self) -> None:
        """Execute metadata probing and incremental screenshot selection."""
        try:
            self.stage_changed.emit("Inspecting video...")
            self.progress.emit(0)
            if self.is_cancelled():
                self.stage_changed.emit("Cancelled")
                self.cancelled.emit()
                return

            metadata = get_video_metadata(self.video_path)
            self.metadata_loaded.emit(float(metadata.duration_sec))

            if self.is_cancelled():
                self.stage_changed.emit("Cancelled")
                self.cancelled.emit()
                return

            def on_progress(done: int, total: int) -> None:
                if total > 0:
                    pct = max(0, min(99, int(round((done / float(total)) * 100.0))))
                    self.progress.emit(pct)

            def on_stats(
                analyzed: int,
                selected: int,
                duplicates_removed: int,
                rejected: int,
            ) -> None:
                self.stats_updated.emit(analyzed, selected, duplicates_removed, rejected)

            def on_stage(stage: str) -> None:
                self.stage_changed.emit(stage)

            result: SelectionResult = select_screenshots(
                self.video_path,
                config=self.config,
                work_dir=self.output_dir,
                cancel_callback=self.is_cancelled,
                progress_callback=on_progress,
                use_mediapipe=self.config.use_mediapipe,
                stats_callback=on_stats,
                stage_callback=on_stage,
            )

            if result.cancelled or self.is_cancelled():
                self.stage_changed.emit("Cancelled")
                self.cancelled.emit()
                return

            final_rejected = (
                result.stats.rejected_blurry
                + result.stats.rejected_obstructed
                + result.stats.rejected_other
            )
            self.stats_updated.emit(
                result.stats.frames_analyzed,
                result.stats.frames_selected,
                result.stats.duplicates_removed,
                final_rejected,
            )
            self.progress.emit(100)
            self.stage_changed.emit("Complete")
            self.finished.emit(result)
        except VideoProcessingError as exc:
            self.stage_changed.emit("Error")
            self.failed.emit(self._format_friendly_error(exc))
        except Exception as exc:  # pragma: no cover - defensive guard
            self.stage_changed.emit("Error")
            self.failed.emit(self._format_friendly_error(exc))
