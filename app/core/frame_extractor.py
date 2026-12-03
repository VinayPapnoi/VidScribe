"""Incremental, low-memory video frame sampler."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple, Union

import cv2
import numpy as np

from app.core.video_processor import VideoMetadata, open_ffmpeg_stream, open_video
from app.utils.config import Config

CancelCallback = Callable[[], bool]
ProgressCallback = Callable[[int, int], None]


def _estimate_sample_count(metadata: VideoMetadata, interval_sec: float) -> int:
    """Estimate total number of sampled frames for progress reporting."""
    if metadata.frame_count > 0 and metadata.fps > 0:
        max_time = (metadata.frame_count - 1) / metadata.fps
        return max(1, int(math.floor(max_time / interval_sec)) + 1)
    if metadata.duration_sec > 0:
        return max(1, int(math.ceil(metadata.duration_sec / interval_sec)))
    return 0


def _extract_opencv(
    cap: cv2.VideoCapture,
    metadata: VideoMetadata,
    config: Config,
    cancel_callback: Optional[CancelCallback],
    progress_callback: Optional[ProgressCallback],
) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield ``(timestamp_sec, full_res_frame)`` incrementally from OpenCV."""
    interval = config.sample_interval_sec
    fps = metadata.fps
    total_frames = metadata.frame_count
    estimated_total = _estimate_sample_count(metadata, interval)

    current_pos = 0
    sample_idx = 0

    try:
        while True:
            if cancel_callback is not None and cancel_callback():
                break

            target_time = sample_idx * interval
            target_idx = int(round(target_time * fps))
            if total_frames > 0 and target_idx >= total_frames:
                break

            delta = target_idx - current_pos
            if delta > config.seek_frame_threshold:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                pos_after_seek = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                if pos_after_seek >= 0:
                    current_pos = pos_after_seek

            while current_pos < target_idx:
                if cancel_callback is not None and cancel_callback():
                    return
                if not cap.grab():
                    return
                current_pos += 1

            ok, frame = cap.read()
            if not ok or frame is None:
                break
            decoded_idx = current_pos
            current_pos += 1

            actual_timestamp = decoded_idx / fps
            yield actual_timestamp, frame

            sample_idx += 1
            if progress_callback is not None:
                progress_callback(sample_idx, estimated_total)
    finally:
        cap.release()


def _extract_ffmpeg(
    metadata: VideoMetadata,
    config: Config,
    cancel_callback: Optional[CancelCallback],
    progress_callback: Optional[ProgressCallback],
) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield ``(timestamp_sec, full_res_frame)`` incrementally via FFmpeg pipe."""
    interval = config.sample_interval_sec
    estimated_total = _estimate_sample_count(metadata, interval)
    frame_bytes = metadata.width * metadata.height * 3

    proc = open_ffmpeg_stream(metadata, interval)
    sample_idx = 0
    try:
        assert proc.stdout is not None
        while True:
            if cancel_callback is not None and cancel_callback():
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                (metadata.height, metadata.width, 3)
            ).copy()
            yield sample_idx * interval, frame

            sample_idx += 1
            if progress_callback is not None:
                progress_callback(sample_idx, estimated_total)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def extract_frames(
    video_path: Union[str, Path],
    config: Optional[Config] = None,
    cancel_callback: Optional[CancelCallback] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Iterator[Tuple[float, np.ndarray]]:
    """Incrementally yield ``(timestamp_sec, full_res_frame)`` at ``sample_interval_sec``.

    Parameters
    ----------
    video_path:
        Path to a supported video file (MP4, MKV, MOV, AVI).
    config:
        Optional ``Config`` instance; defaults to ``Config()``.
    cancel_callback:
        Optional zero-argument callable polled before frame reads. Returning ``True``
        stops extraction immediately and releases decoder resources.
    progress_callback:
        Optional callable invoked after each yielded frame with
        ``(completed_samples, estimated_total_samples)``.
    """
    cfg = config or Config()
    if cfg.sample_interval_sec <= 0:
        raise ValueError("sample_interval_sec must be positive")

    cap, metadata = open_video(video_path)
    if cap is not None:
        yield from _extract_opencv(cap, metadata, cfg, cancel_callback, progress_callback)
    else:
        yield from _extract_ffmpeg(metadata, cfg, cancel_callback, progress_callback)


def extract_frame_at(
    video_path: Union[str, Path],
    timestamp_sec: float,
    config: Optional[Config] = None,
) -> Tuple[float, np.ndarray]:
    """Seek to ``timestamp_sec`` and return a single ``(actual_ts, full_res_frame)``."""
    cfg = config or Config()
    target_time = max(0.0, float(timestamp_sec))
    cap, metadata = open_video(video_path)

    if cap is not None:
        try:
            fps = metadata.fps
            total_frames = metadata.frame_count
            target_idx = int(round(target_time * fps))
            if total_frames > 0:
                target_idx = min(target_idx, total_frames - 1)

            if target_idx > cfg.seek_frame_threshold:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                current_pos = pos if pos >= 0 else 0
            else:
                current_pos = 0

            while current_pos < target_idx:
                if not cap.grab():
                    break
                current_pos += 1

            ok, frame = cap.read()
            if not ok or frame is None:
                # Retry from frame 0 or last readable frame if seek overshot.
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_idx - 1))
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(
                        f"Could not decode frame at {target_time:.2f}s from {video_path}"
                    )
                decoded_idx = max(0, target_idx - 1)
            else:
                decoded_idx = current_pos
            return decoded_idx / fps, frame
        finally:
            cap.release()

    # FFmpeg fallback single-frame seek
    frame_bytes = metadata.width * metadata.height * 3
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{target_time:.3f}",
        "-i",
        metadata.path,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or len(proc.stdout) < frame_bytes:
        raise RuntimeError(f"FFmpeg could not extract frame at {target_time:.2f}s from {video_path}")
    frame = np.frombuffer(proc.stdout[:frame_bytes], dtype=np.uint8).reshape(
        (metadata.height, metadata.width, 3)
    ).copy()
    return target_time, frame
