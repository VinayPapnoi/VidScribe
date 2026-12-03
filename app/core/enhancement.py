"""Optional image enhancement and perspective correction (OFF by default)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from app.utils.config import Config


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as ``[top-left, top-right, bottom-right, bottom-left]``."""
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[int(np.argmin(sums))]
    rect[2] = pts[int(np.argmax(sums))]
    rect[1] = pts[int(np.argmin(diffs))]
    rect[3] = pts[int(np.argmax(diffs))]
    return rect


def correct_perspective(image: np.ndarray, config: Config) -> np.ndarray:
    """Attempt full-frame perspective rectification of a detected 4-corner page.

    Note: Because the detected quadrilateral is warped onto the full output
    dimensions ``(width, height)``, enabling this option may alter framing. When
    no dominant 4-corner contour is detected, the input image is returned
    unchanged without auto-cropping.
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(
        gray,
        config.perspective_canny_low,
        config.perspective_canny_high,
    )
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    min_area = config.perspective_min_area_ratio * float(width * height)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            break
        perimeter = cv2.arcLength(contour, closed=True)
        approx = cv2.approxPolyDP(
            contour,
            config.perspective_approx_epsilon_ratio * perimeter,
            closed=True,
        )
        if len(approx) == 4:
            src_pts = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            dst_pts = np.array(
                [
                    [0.0, 0.0],
                    [float(width - 1), 0.0],
                    [float(width - 1), float(height - 1)],
                    [0.0, float(height - 1)],
                ],
                dtype=np.float32,
            )
            matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
            return cv2.warpPerspective(
                image,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

    return image


def apply_clahe_and_sharpen(image: np.ndarray, config: Config) -> np.ndarray:
    """Apply gentle CLAHE on luminance (L in LAB) followed by mild unsharp masking."""
    if image.ndim == 3 and image.shape[2] == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        tile = max(1, config.enhance_clahe_tile_grid)
        clahe = cv2.createCLAHE(
            clipLimit=config.enhance_clahe_clip_limit,
            tileGridSize=(tile, tile),
        )
        l_enhanced = clahe.apply(l_chan)
        merged = cv2.merge((l_enhanced, a_chan, b_chan))
        contrasted = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    else:
        tile = max(1, config.enhance_clahe_tile_grid)
        clahe = cv2.createCLAHE(
            clipLimit=config.enhance_clahe_clip_limit,
            tileGridSize=(tile, tile),
        )
        contrasted = clahe.apply(image)

    amount = config.enhance_sharpen_amount
    if amount <= 0.0:
        return contrasted

    blurred = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=config.enhance_sharpen_sigma)
    return cv2.addWeighted(contrasted, 1.0 + amount, blurred, -amount, 0.0)


def enhance_image(
    image: np.ndarray,
    config: Optional[Config] = None,
) -> np.ndarray:
    """Apply configured enhancements to a BGR image.

    When both ``config.enhance`` and ``config.perspective_correction`` are False
    (the default), a pixel-identical copy of ``image`` is returned.
    """
    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty array")

    cfg = config or Config()
    if not cfg.enhance and not cfg.perspective_correction:
        return image.copy()

    result = image.copy()
    if cfg.perspective_correction:
        result = correct_perspective(result, cfg)
    if cfg.enhance:
        result = apply_clahe_and_sharpen(result, cfg)
    return result
