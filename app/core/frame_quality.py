"""Frame sharpness, exposure, ink-content, and overall usability scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from app.utils.config import Config


@dataclass(frozen=True)
class FrameQualityMetrics:
    """Detailed quality metrics computed on the analysis-size grayscale frame."""

    sharpness: float
    mean_brightness: float
    contrast_std: float
    brightness_contrast_ok: bool
    exposure_score: float
    content_score: float
    quality_score: float
    is_usable: bool


def to_analysis_gray(frame: np.ndarray, config: Optional[Config] = None) -> np.ndarray:
    """Convert ``frame`` to an analysis-width grayscale ``uint8`` image."""
    if frame is None or frame.size == 0:
        raise ValueError("frame must be a non-empty image array")

    cfg = config or Config()
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported frame shape: {frame.shape}")

    height, width = gray.shape[:2]
    target_w = cfg.analysis_width
    if width != target_w and target_w > 0:
        scale = target_w / float(width)
        target_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (target_w, target_h), interpolation=interp)

    return gray


def _sharpness_from_gray(gray: np.ndarray) -> float:
    """Compute Laplacian variance on an analysis-size grayscale image."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _brightness_contrast_from_gray(
    gray: np.ndarray,
    config: Config,
) -> Tuple[float, float, bool]:
    """Compute ``(mean_brightness, contrast_std, passes)`` on ``gray``."""
    mean_b = float(gray.mean())
    contrast_std = float(gray.std())
    min_bright, max_bright = config.brightness_range

    too_dark = mean_b < min_bright
    # White paper / digital notes can have high mean luminance (> max_bright) when
    # contrast is strong; only reject bright frames when contrast is washed out or
    # mean exceeds the extreme blank-white ceiling.
    too_bright = mean_b > config.extreme_brightness_max or (
        mean_b > max_bright and contrast_std < config.min_contrast_std
    )
    low_contrast = contrast_std < config.min_contrast_std
    passes = not (too_dark or too_bright or low_contrast)
    return mean_b, contrast_std, passes


def _exposure_from_stats(
    mean_b: float,
    contrast_std: float,
    config: Config,
) -> float:
    """Compute normalized exposure score in ``[0.0, 1.0]`` from brightness and std."""
    min_bright, max_bright = config.brightness_range
    if min_bright <= mean_b <= max_bright:
        bright_factor = 1.0
    elif mean_b < min_bright:
        bright_factor = max(0.0, mean_b / float(min_bright)) if min_bright > 0 else 0.0
    else:
        span = config.pixel_max_value - max_bright
        bright_factor = max(0.0, (config.pixel_max_value - mean_b) / span) if span > 0 else 0.0

    contrast_factor = (
        min(1.0, contrast_std / config.min_contrast_std)
        if config.min_contrast_std > 0
        else 1.0
    )
    return float(np.clip(bright_factor * contrast_factor, 0.0, 1.0))


def _content_from_gray(gray: np.ndarray, config: Config) -> float:
    """Estimate fraction of pixels containing ink-like dark strokes via adaptive threshold."""
    block_size = config.adaptive_thresh_block_size
    if block_size % 2 == 0:
        block_size += 1
    mask = cv2.adaptiveThreshold(
        gray,
        int(config.pixel_max_value),
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        config.adaptive_thresh_c,
    )
    return float(np.count_nonzero(mask)) / float(mask.size)


def evaluate_frame(
    frame: np.ndarray,
    config: Optional[Config] = None,
    obstruction_penalty: float = 1.0,
) -> FrameQualityMetrics:
    """Compute all quality metrics and usability status for a frame in one pass.

    Quality Score Formula (0.0 to 100.0)
    ------------------------------------
    1. ``sharp_norm = sharpness / (sharpness + sharpness_norm_ref)``
       Smoothly maps Laplacian variance onto ``[0, 1)`` without saturating high
       sharpness values.
    2. ``exposure = bright_factor * min(1, contrast_std / min_contrast_std)``
       Equals ``1.0`` inside ``brightness_range`` when contrast meets
       ``min_contrast_std``, tapering linearly outside ``brightness_range``.
    3. ``content_norm = min(1.0, content_score / content_norm_target)``
       Normalizes adaptive-threshold ink coverage onto ``[0, 1]``.
    4. ``quality_score = obstruction_penalty * quality_scale_max * (``
       ``quality_weight_sharpness * sharp_norm + ``
       ``quality_weight_exposure * exposure + ``
       ``quality_weight_content * content_norm)``
       where ``obstruction_penalty`` is a multiplier in ``[0.0, 1.0]`` (default
       ``1.0`` for unobstructed frames).
    """
    if not 0.0 <= obstruction_penalty <= 1.0:
        raise ValueError("obstruction_penalty must be between 0.0 and 1.0")
    cfg = config or Config()
    gray = to_analysis_gray(frame, cfg)

    sharp = _sharpness_from_gray(gray)
    mean_b, contrast_std, bc_ok = _brightness_contrast_from_gray(gray, cfg)
    exp = _exposure_from_stats(mean_b, contrast_std, cfg)
    content = _content_from_gray(gray, cfg)

    sharp_norm = sharp / (sharp + cfg.sharpness_norm_ref) if (sharp + cfg.sharpness_norm_ref) > 0 else 0.0
    content_norm = (
        min(1.0, content / cfg.content_norm_target)
        if cfg.content_norm_target > 0
        else 0.0
    )

    weighted = (
        cfg.quality_weight_sharpness * sharp_norm
        + cfg.quality_weight_exposure * exp
        + cfg.quality_weight_content * content_norm
    )
    q_score = float(
        np.clip(
            cfg.quality_scale_max * weighted * obstruction_penalty,
            0.0,
            cfg.quality_scale_max,
        )
    )

    usable = (
        sharp >= cfg.blur_min_laplacian
        and bc_ok
        and content >= cfg.min_content_ratio
    )

    return FrameQualityMetrics(
        sharpness=sharp,
        mean_brightness=mean_b,
        contrast_std=contrast_std,
        brightness_contrast_ok=bc_ok,
        exposure_score=exp,
        content_score=content,
        quality_score=q_score,
        is_usable=usable,
    )


def sharpness(frame: np.ndarray, config: Optional[Config] = None) -> float:
    """Return Laplacian variance on the analysis-size grayscale image."""
    cfg = config or Config()
    return _sharpness_from_gray(to_analysis_gray(frame, cfg))


def brightness_contrast_check(
    frame: np.ndarray,
    config: Optional[Config] = None,
) -> Tuple[float, float, bool]:
    """Return ``(mean_brightness, contrast_std, passes)`` for ``frame``."""
    cfg = config or Config()
    return _brightness_contrast_from_gray(to_analysis_gray(frame, cfg), cfg)


def exposure_score(frame: np.ndarray, config: Optional[Config] = None) -> float:
    """Return normalized exposure score in ``[0.0, 1.0]`` for ``frame``."""
    cfg = config or Config()
    mean_b, contrast_std, _ = _brightness_contrast_from_gray(to_analysis_gray(frame, cfg), cfg)
    return _exposure_from_stats(mean_b, contrast_std, cfg)


def content_score(frame: np.ndarray, config: Optional[Config] = None) -> float:
    """Return fraction of analysis pixels containing adaptive-thresholded ink strokes."""
    cfg = config or Config()
    return _content_from_gray(to_analysis_gray(frame, cfg), cfg)


def quality_score(
    frame: np.ndarray,
    config: Optional[Config] = None,
    obstruction_penalty: float = 1.0,
) -> float:
    """Return a 0-100 quality score combining sharpness, exposure, and ink content.

    ``obstruction_penalty`` is an optional multiplier in ``[0.0, 1.0]`` from
    visibility/obstruction policy evaluation. See :func:`evaluate_frame` for
    the exact normalized weighted formula.
    """
    return evaluate_frame(frame, config, obstruction_penalty=obstruction_penalty).quality_score


def is_usable(frame: np.ndarray, config: Optional[Config] = None) -> bool:
    """Return True if ``frame`` passes blur, exposure/contrast, and content checks."""
    return evaluate_frame(frame, config).is_usable
