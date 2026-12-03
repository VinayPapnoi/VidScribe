"""Processing screen widget displaying live progress, stage, counters, and Cancel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.utils.file_utils import format_duration_hms


class ProcessingScreen(QWidget):
    """Displays real-time lecture processing state and cooperative cancellation."""

    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ScreenRoot")
        self._build_ui()
        self.reset()

    def _make_stat_card(self, title: str) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("StatCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        val_label = QLabel("0")
        val_label.setObjectName("StatValue")
        val_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_label = QLabel(title)
        title_label.setObjectName("StatTitle")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(val_label)
        layout.addWidget(title_label)
        return card, val_label

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(32, 28, 32, 28)
        root_layout.setSpacing(18)

        title = QLabel("Processing Lecture Video")
        title.setObjectName("TitleLabel")
        root_layout.addWidget(title)

        card = QFrame()
        card.setObjectName("CardFrame")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 20, 20, 20)
        card_layout.setSpacing(14)

        info_row = QHBoxLayout()
        self.stage_label = QLabel("Stage: Waiting...")
        self.stage_label.setObjectName("SectionLabel")
        self.duration_label = QLabel("Duration: --:--:--")
        self.duration_label.setObjectName("SubtitleLabel")
        info_row.addWidget(self.stage_label, stretch=1)
        info_row.addWidget(self.duration_label)
        card_layout.addLayout(info_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        card_layout.addWidget(self.progress_bar)

        stats_grid = QGridLayout()
        stats_grid.setSpacing(10)
        card_analyzed, self.analyzed_value = self._make_stat_card("Frames Analyzed")
        card_selected, self.selected_value = self._make_stat_card("Selected")
        card_dups, self.duplicates_value = self._make_stat_card("Duplicates Removed")
        card_rej, self.rejected_value = self._make_stat_card("Rejected (Blur/Hand)")

        stats_grid.addWidget(card_analyzed, 0, 0)
        stats_grid.addWidget(card_selected, 0, 1)
        stats_grid.addWidget(card_dups, 0, 2)
        stats_grid.addWidget(card_rej, 0, 3)
        card_layout.addLayout(stats_grid)

        root_layout.addWidget(card)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        footer.addWidget(self.cancel_btn)
        root_layout.addLayout(footer)
        root_layout.addStretch(1)

    def _on_cancel_clicked(self) -> None:
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("Cancelling...")
        self.set_stage("Cancelling...")
        self.cancel_requested.emit()

    def reset(self) -> None:
        """Reset indicators for a fresh processing run."""
        self.stage_label.setText("Stage: Preparing...")
        self.duration_label.setText("Duration: --:--:--")
        self.progress_bar.setValue(0)
        self.update_stats(0, 0, 0, 0)
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setText("Cancel")

    def set_duration(self, duration_sec: float) -> None:
        """Update displayed video duration in ``HH:MM:SS``."""
        self.duration_label.setText(f"Duration: {format_duration_hms(duration_sec)}")

    def set_stage(self, stage: str) -> None:
        """Update current pipeline stage label."""
        self.stage_label.setText(f"Stage: {stage}")

    def set_progress(self, percent: int) -> None:
        """Update progress bar value clamped to ``[0, 100]``."""
        self.progress_bar.setValue(max(0, min(100, int(percent))))

    def update_stats(
        self,
        frames_analyzed: int,
        selected: int,
        duplicates_removed: int,
        rejected: int,
    ) -> None:
        """Update live counter cards."""
        self.analyzed_value.setText(str(frames_analyzed))
        self.selected_value.setText(str(selected))
        self.duplicates_value.setText(str(duplicates_removed))
        self.rejected_value.setText(str(rejected))
