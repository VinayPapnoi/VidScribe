"""Filesystem and formatting utility helpers."""

from __future__ import annotations

from pathlib import Path

from app.core.video_processor import SUPPORTED_VIDEO_EXTENSIONS


def is_supported_video_file(path_str: str) -> bool:
    """Return True if ``path_str`` points to an existing file with a supported video extension."""
    if not path_str or not path_str.strip():
        return False
    path = Path(path_str.strip())
    return path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def format_duration_hms(seconds: float) -> str:
    """Format duration in seconds as ``HH:MM:SS``."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
