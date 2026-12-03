"""Home screen widget for selecting video, output folder, and processing options."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.utils.config import Config
from app.utils.file_utils import is_supported_video_file


class HomeScreen(QWidget):
    """Landing screen where the user configures a lecture video extraction job."""

    start_requested = Signal(str, str, float, bool)

    def __init__(
        self,
        config: Config | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ScreenRoot")
        self._config = config or Config()
        self._build_ui()
        self._connect_signals()
        self._update_start_enabled()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(32, 28, 32, 28)
        root_layout.setSpacing(18)

        header_layout = QVBoxLayout()
        header_layout.setSpacing(4)
        self.title_label = QLabel("LectureNotes AI")
        self.title_label.setObjectName("TitleLabel")
        self.subtitle_label = QLabel(
            "Extract the clearest, non-redundant original screenshots of lecture notes."
        )
        self.subtitle_label.setObjectName("SubtitleLabel")
        header_layout.addWidget(self.title_label)
        header_layout.addWidget(self.subtitle_label)
        root_layout.addLayout(header_layout)

        card = QFrame()
        card.setObjectName("CardFrame")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 20, 20, 20)
        card_layout.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(12)

        # Video file picker
        video_row = QHBoxLayout()
        self.video_path_edit = QLineEdit()
        self.video_path_edit.setPlaceholderText("Choose an MP4, MKV, MOV, or AVI lecture video...")
        self.select_video_btn = QPushButton("Select video")
        video_row.addWidget(self.video_path_edit, stretch=1)
        video_row.addWidget(self.select_video_btn)
        form.addRow("Lecture video:", video_row)

        # Output folder picker
        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText("Choose output folder for screenshots...")
        self.select_output_btn = QPushButton("Browse...")
        out_row.addWidget(self.output_dir_edit, stretch=1)
        out_row.addWidget(self.select_output_btn)
        form.addRow("Output folder:", out_row)

        # YouTube URL input (disabled until Milestone 8)
        self.youtube_url_edit = QLineEdit()
        self.youtube_url_edit.setPlaceholderText(
            "https://www.youtube.com/watch?v=... (available in Milestone 8)"
        )
        self.youtube_url_edit.setEnabled(False)
        self.youtube_url_edit.setToolTip(
            "YouTube URL import is disabled until Milestone 8."
        )
        form.addRow("YouTube URL:", self.youtube_url_edit)

        # Sampling interval spinbox (0.25-10.0s, default 1.0)
        self.interval_spinbox = QDoubleSpinBox()
        self.interval_spinbox.setRange(0.25, 10.0)
        self.interval_spinbox.setSingleStep(0.25)
        self.interval_spinbox.setDecimals(2)
        self.interval_spinbox.setSuffix(" s")
        self.interval_spinbox.setValue(float(self._config.sample_interval_sec))
        form.addRow("Sampling interval:", self.interval_spinbox)

        # Enhance screenshots checkbox (off by default)
        self.enhance_checkbox = QCheckBox("Enhance screenshots (contrast & mild sharpening)")
        self.enhance_checkbox.setChecked(bool(self._config.enhance))
        form.addRow("Enhancement:", self.enhance_checkbox)

        card_layout.addLayout(form)
        root_layout.addWidget(card)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setEnabled(False)
        footer.addWidget(self.start_btn)
        root_layout.addLayout(footer)
        root_layout.addStretch(1)

    def _connect_signals(self) -> None:
        self.select_video_btn.clicked.connect(self._on_select_video)
        self.select_output_btn.clicked.connect(self._on_select_output_dir)
        self.video_path_edit.textChanged.connect(self._update_start_enabled)
        self.output_dir_edit.textChanged.connect(self._update_start_enabled)
        self.start_btn.clicked.connect(self._on_start_clicked)

    def _on_select_video(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Lecture Video",
            "",
            "Lecture Videos (*.mp4 *.mkv *.mov *.avi);;All Files (*.*)",
        )
        if selected:
            self.video_path_edit.setText(selected)

    def _on_select_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder",
            self.output_dir_edit.text().strip() or str(Path.home()),
        )
        if selected:
            self.output_dir_edit.setText(selected)

    def is_input_valid(self) -> bool:
        """Return True when a supported existing video file and valid output path are set."""
        video_ok = is_supported_video_file(self.video_path_edit.text())
        out_str = self.output_dir_edit.text().strip()
        if not out_str:
            return False
        out_path = Path(out_str)
        if out_path.exists() and not out_path.is_dir():
            return False
        return video_ok

    def _update_start_enabled(self) -> None:
        self.start_btn.setEnabled(self.is_input_valid())

    def _on_start_clicked(self) -> None:
        if not self.is_input_valid():
            return
        self.start_requested.emit(
            self.video_path_edit.text().strip(),
            self.output_dir_edit.text().strip(),
            float(self.interval_spinbox.value()),
            bool(self.enhance_checkbox.isChecked()),
        )
