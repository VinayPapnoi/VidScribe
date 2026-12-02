"""Video container validation, metadata inspection, and decoder selection."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2

SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mkv", ".mov", ".avi")


class VideoProcessingError(Exception):
    """Base exception for video opening and decoding errors."""


class UnsupportedVideoError(VideoProcessingError):
    """Raised when a video file extension or format is not supported."""


class UnreadableVideoError(VideoProcessingError):
    """Raised when a video file is missing, corrupt, or cannot be decoded."""


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing an opened lecture video."""

    path: str
    duration_sec: float
    fps: float
    frame_count: int
    width: int
    height: int
    backend: str = "opencv"

    @property
    def resolution(self) -> Tuple[int, int]:
        """Return video resolution as ``(width, height)``."""
        return (self.width, self.height)


def is_ffmpeg_available() -> bool:
    """Return True if ``ffmpeg`` is available on ``PATH``."""
    return shutil.which("ffmpeg") is not None


def is_ffprobe_available() -> bool:
    """Return True if ``ffprobe`` is available on ``PATH``."""
    return shutil.which("ffprobe") is not None


def _validate_video_path(video_path: Union[str, Path]) -> Path:
    """Verify the path exists, is a non-empty file, and has a supported extension."""
    path = Path(video_path)
    if not path.exists():
        raise UnreadableVideoError(f"Video file not found: {path}")
    if not path.is_file():
        raise UnreadableVideoError(f"Video path is not a file: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise UnsupportedVideoError(
            f"Unsupported video format '{ext or '<none>'}'. Supported formats: {supported}"
        )

    if path.stat().st_size == 0:
        raise UnreadableVideoError(f"Video file is empty (0 bytes): {path}")

    return path


def _parse_rate(rate_str: str) -> float:
    """Parse an FFprobe fraction string like ``'30000/1001'`` into a float."""
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num_str, den_str = rate_str.split("/", 1)
        num = float(num_str)
        den = float(den_str)
        return num / den if den > 0 else 0.0
    return float(rate_str)


def _probe_with_ffprobe(path: Path) -> VideoMetadata:
    """Extract video metadata and verify decoding via ffprobe/ffmpeg."""
    if not (is_ffprobe_available() and is_ffmpeg_available()):
        raise UnreadableVideoError(
            f"OpenCV could not decode '{path.name}', and FFmpeg/ffprobe is not available on PATH."
        )

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or "ffprobe failed"
        raise UnreadableVideoError(f"Could not decode '{path.name}' with FFmpeg: {detail}")

    try:
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            raise ValueError("No video stream found")
        stream = streams[0]
        width = int(stream["width"])
        height = int(stream["height"])
        fps = _parse_rate(stream.get("avg_frame_rate", "")) or _parse_rate(
            stream.get("r_frame_rate", "")
        )
        duration_raw = stream.get("duration") or (data.get("format") or {}).get("duration") or 0.0
        duration_sec = float(duration_raw)
        nb_frames_raw = stream.get("nb_frames")
        frame_count = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else 0
        if frame_count <= 0 and duration_sec > 0 and fps > 0:
            frame_count = max(1, int(round(duration_sec * fps)))
        if duration_sec <= 0 and frame_count > 0 and fps > 0:
            duration_sec = frame_count / fps
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise UnreadableVideoError(f"Invalid FFprobe metadata for '{path.name}': {exc}") from exc

    if width <= 0 or height <= 0 or fps <= 0:
        raise UnreadableVideoError(f"Invalid video dimensions or FPS reported for '{path.name}'.")

    # Verify FFmpeg can actually decode at least one frame.
    decode_check = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    expected_bytes = width * height * 3
    if decode_check.returncode != 0 or len(decode_check.stdout) < expected_bytes:
        detail = decode_check.stderr.decode("utf-8", errors="replace").strip()
        raise UnreadableVideoError(
            f"FFmpeg could not decode frames from '{path.name}': {detail or 'no decoded frame'}"
        )

    return VideoMetadata(
        path=str(path),
        duration_sec=duration_sec,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        backend="ffmpeg",
    )


def _try_opencv_open(path: Path) -> Optional[Tuple[cv2.VideoCapture, VideoMetadata]]:
    """Attempt to open and validate the first frame of ``path`` using OpenCV."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None

    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    ok, frame = cap.read()
    if not ok or frame is None or width <= 0 or height <= 0 or fps <= 0:
        cap.release()
        return None

    # Rewind back to frame 0 so callers read from the beginning.
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
        cap.release()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return None

    duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
    metadata = VideoMetadata(
        path=str(path),
        duration_sec=duration_sec,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        backend="opencv",
    )
    return cap, metadata


def get_video_metadata(video_path: Union[str, Path]) -> VideoMetadata:
    """Validate and inspect a video file, returning its ``VideoMetadata``."""
    path = _validate_video_path(video_path)
    opened = _try_opencv_open(path)
    if opened is not None:
        cap, metadata = opened
        cap.release()
        return metadata
    return _probe_with_ffprobe(path)


def open_video(video_path: Union[str, Path]) -> Tuple[Optional[cv2.VideoCapture], VideoMetadata]:
    """Open a video file and return ``(VideoCapture_or_None, VideoMetadata)``.

    When OpenCV can decode the file, ``VideoCapture`` is positioned at frame 0.
    When OpenCV cannot decode the file and FFmpeg succeeds as fallback, the first
    element is ``None`` and ``metadata.backend == 'ffmpeg'``.
    """
    path = _validate_video_path(video_path)
    opened = _try_opencv_open(path)
    if opened is not None:
        return opened
    metadata = _probe_with_ffprobe(path)
    return None, metadata


def open_ffmpeg_stream(
    metadata: VideoMetadata,
    interval_sec: float,
) -> subprocess.Popen:
    """Start an incremental FFmpeg rawvideo stream sampled at ``interval_sec``."""
    if interval_sec <= 0:
        raise ValueError("interval_sec must be positive")
    sample_fps = 1.0 / interval_sec
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        metadata.path,
        "-vf",
        f"fps={sample_fps:.6f}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
