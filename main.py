"""Application entry point for LectureNotes AI desktop GUI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.utils.config import Config

STYLESHEET_PATH = Path(__file__).resolve().parent / "app" / "ui" / "styles.qss"


def load_stylesheet(app: QApplication) -> None:
    """Apply the single QSS stylesheet if present."""
    if STYLESHEET_PATH.is_file():
        app.setStyleSheet(STYLESHEET_PATH.read_text(encoding="utf-8"))


def create_app(
    argv: Optional[Sequence[str]] = None,
    config: Optional[Config] = None,
    show_dialogs: bool = True,
) -> Tuple[QApplication, MainWindow]:
    """Create the QApplication and main window without starting the event loop."""
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(list(argv or sys.argv))
    load_stylesheet(app)
    window = MainWindow(config=config, show_dialogs=show_dialogs)
    return app, window


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Launch the LectureNotes AI desktop application."""
    app, window = create_app(argv=argv)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
