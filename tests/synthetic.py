"""Reproducible synthetic lecture-note pages, obstructions, and test videos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
DEFAULT_FPS = 5.0

_WORD_BANK = (
    "Lecture",
    "Theorem",
    "Proof",
    "Matrix",
    "Eigen",
    "Delta",
    "Vector",
    "Integral",
    "Gradient",
    "Limit",
    "Series",
    "Kernel",
    "Graph",
    "Model",
    "Alpha",
    "Beta",
    "Sigma",
    "Linear",
    "Norm",
    "Basis",
)

SCENARIO_SPECS: Dict[str, Dict[str, object]] = {
    "a": {
        "description": "One static page for 10s",
        "duration_sec": 10.0,
    },
    "b": {
        "description": "Page A (8s) followed by totally different Page B (8s)",
        "duration_sec": 16.0,
    },
    "c": {
        "description": "Page A with 3 lines (6s) -> 6 lines (6s) -> 9 lines (6s)",
        "duration_sec": 18.0,
    },
    "d": {
        "description": "Clear (3s) -> 50% hand obstruction (4s) -> clear (3s)",
        "duration_sec": 10.0,
    },
    "e": {
        "description": "Same page shifted/zoomed slightly with extra content (12s)",
        "duration_sec": 12.0,
    },
    "f": {
        "description": "Clear (4s) -> blurry segment (4s) -> clear (4s)",
        "duration_sec": 12.0,
    },
}


def _draw_handwriting_line(
    img: np.ndarray,
    line_idx: int,
    width: int,
    height: int,
    seed: int,
) -> None:
    """Draw one deterministic handwriting-like line (text + stroke polyline)."""
    rng = np.random.default_rng([seed, line_idx])
    top_margin = max(28, int(height * 0.11))
    line_step = max(24, (height - top_margin - 20) // 10)
    row = line_idx % 10
    col_shift = (line_idx // 10) * int(width * 0.45)

    y = top_margin + row * line_step
    x = max(20, int(width * 0.05) + col_shift)

    # Pick 3-4 words to form a realistic note line.
    word_count = int(rng.integers(3, 5))
    words = [str(_WORD_BANK[int(idx)]) for idx in rng.integers(0, len(_WORD_BANK), size=word_count)]
    text = f"{line_idx + 1}. " + " ".join(words)

    font_scale = max(0.5, (width / 640.0) * 0.72)
    thickness = max(1, round((width / 640.0) * 2))
    ink_color = (22, 24, 38)

    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        font_scale,
        ink_color,
        thickness,
        lineType=cv2.LINE_AA,
    )

    # Add a small handwriting-like squiggle/underline beside or beneath the text.
    squiggle_start_x = min(width - 90, x + int(width * 0.56))
    squiggle_y = max(10, y - 4)
    pts: List[List[int]] = []
    num_pts = 8
    for step in range(num_pts):
        px = min(width - 12, squiggle_start_x + step * max(6, int(width * 0.015)))
        py = int(np.clip(squiggle_y + int(rng.integers(-6, 7)), 8, height - 8))
        pts.append([px, py])
    polyline = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [polyline], isClosed=False, color=ink_color, thickness=thickness, lineType=cv2.LINE_AA)


def make_page(
    lines: int = 6,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = 42,
) -> np.ndarray:
    """Generate a white page BGR image with ``lines`` handwriting-like strokes."""
    if lines < 0:
        raise ValueError("lines must be non-negative")
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    for idx in range(lines):
        _draw_handwriting_line(img, idx, width, height, seed)
    return img


def _build_hand_mask(width: int, height: int, scale: float) -> np.ndarray:
    """Rasterize a hand/forearm silhouette scaled by ``scale`` onto a binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    cx = int(width * 0.68)
    cy = int(height * 0.66)
    unit = min(width, height) * 0.16 * scale

    # Palm ellipse
    palm_axes = (max(1, int(unit * 1.05)), max(1, int(unit * 1.25)))
    cv2.ellipse(mask, (cx, cy), palm_axes, -25, 0, 360, 255, -1)

    # Forearm extending toward bottom-right corner
    wrist_dx = int(unit * 1.9)
    wrist_dy = int(unit * 2.1)
    forearm_thickness = max(2, int(unit * 1.55))
    cv2.line(mask, (cx, cy), (cx + wrist_dx, cy + wrist_dy), 255, thickness=forearm_thickness)

    # Five fingers radiating up-left from the palm
    finger_offsets = [
        (-1.25, -0.35, 1.05, 0.32),  # thumb
        (-0.85, -1.35, 1.35, 0.30),  # index
        (-0.25, -1.60, 1.50, 0.30),  # middle
        (0.35, -1.45, 1.38, 0.29),   # ring
        (0.85, -1.10, 1.12, 0.26),   # pinky
    ]
    for dx_mul, dy_mul, length_mul, rad_mul in finger_offsets:
        fx = int(cx + unit * dx_mul)
        fy = int(cy + unit * dy_mul)
        tip_x = int(fx + unit * dx_mul * 0.65 * length_mul)
        tip_y = int(fy + unit * dy_mul * 0.65 * length_mul)
        cv2.line(mask, (cx, cy), (tip_x, tip_y), 255, thickness=max(2, int(unit * rad_mul * 2)))

    return mask


def add_hand(img: np.ndarray, coverage: float) -> np.ndarray:
    """Overlay a skin-colored hand blob covering approximately ``coverage`` of ``img``."""
    if not 0.0 <= coverage <= 1.0:
        raise ValueError("coverage must be between 0.0 and 1.0")

    out = img.copy()
    if coverage == 0.0:
        return out

    height, width = out.shape[:2]
    if coverage == 1.0:
        out[:, :] = (138, 168, 218)
        return out

    # Binary search scale factor so the hand mask matches the requested coverage.
    low, high = 0.05, 8.0
    best_mask = _build_hand_mask(width, height, low)
    best_diff = abs(float(np.count_nonzero(best_mask)) / best_mask.size - coverage)

    for _ in range(22):
        mid = 0.5 * (low + high)
        mask = _build_hand_mask(width, height, mid)
        ratio = float(np.count_nonzero(mask)) / mask.size
        diff = abs(ratio - coverage)
        if diff < best_diff:
            best_diff = diff
            best_mask = mask
        if ratio < coverage:
            low = mid
        else:
            high = mid

    # Paint skin tone with subtle edge shading for realistic contrast.
    skin_base = np.array([138, 168, 218], dtype=np.uint8)
    skin_edge = np.array([116, 144, 194], dtype=np.uint8)
    eroded = cv2.erode(best_mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
    edge_band = (best_mask > 0) & (eroded == 0)

    out[best_mask > 0] = skin_base
    out[edge_band] = skin_edge
    return out


def _transform_camera(
    img: np.ndarray,
    dx: float = 18.0,
    dy: float = -12.0,
    zoom: float = 1.06,
    angle_deg: float = 1.5,
) -> np.ndarray:
    """Apply slight shift, zoom, and rotation to simulate camera movement."""
    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, zoom)
    matrix[0, 2] += dx
    matrix[1, 2] += dy
    return cv2.warpAffine(
        img,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _build_scenario_segments(
    scenario: str,
    width: int,
    height: int,
    fps: float,
) -> List[Tuple[np.ndarray, int]]:
    """Return a list of (frame_bgr, repeat_count) segments for a scenario."""
    key = scenario.strip().lower()
    if key not in SCENARIO_SPECS:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {sorted(SCENARIO_SPECS)}")

    def frames_for(seconds: float) -> int:
        return max(1, int(round(seconds * fps)))

    if key == "a":
        page = make_page(lines=7, width=width, height=height, seed=101)
        return [(page, frames_for(10.0))]

    if key == "b":
        page_a = make_page(lines=7, width=width, height=height, seed=101)
        page_b = make_page(lines=8, width=width, height=height, seed=202)
        return [(page_a, frames_for(8.0)), (page_b, frames_for(8.0))]

    if key == "c":
        page_3 = make_page(lines=3, width=width, height=height, seed=101)
        page_6 = make_page(lines=6, width=width, height=height, seed=101)
        page_9 = make_page(lines=9, width=width, height=height, seed=101)
        return [
            (page_3, frames_for(6.0)),
            (page_6, frames_for(6.0)),
            (page_9, frames_for(6.0)),
        ]

    if key == "d":
        page = make_page(lines=7, width=width, height=height, seed=101)
        obstructed = add_hand(page, coverage=0.50)
        return [
            (page, frames_for(3.0)),
            (obstructed, frames_for(4.0)),
            (page, frames_for(3.0)),
        ]

    if key == "e":
        page_initial = make_page(lines=5, width=width, height=height, seed=101)
        page_extra = make_page(lines=8, width=width, height=height, seed=101)
        page_moved = _transform_camera(page_extra)
        return [
            (page_initial, frames_for(6.0)),
            (page_moved, frames_for(6.0)),
        ]

    # key == "f"
    page = make_page(lines=7, width=width, height=height, seed=101)
    blurry = cv2.GaussianBlur(page, (25, 25), sigmaX=8.0)
    return [
        (page, frames_for(4.0)),
        (blurry, frames_for(4.0)),
        (page, frames_for(4.0)),
    ]


def make_video(
    path: Union[str, Path],
    scenario: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: float = DEFAULT_FPS,
) -> Dict[str, object]:
    """Write a synthetic MP4 video for ``scenario`` and return its metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    segments = _build_scenario_segments(scenario, width=width, height=height, fps=fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    total_frames = 0
    try:
        for frame, count in segments:
            for _ in range(count):
                writer.write(frame)
                total_frames += 1
    finally:
        writer.release()

    return {
        "path": str(out_path),
        "scenario": scenario.strip().lower(),
        "width": width,
        "height": height,
        "fps": float(fps),
        "frame_count": total_frames,
        "duration_sec": total_frames / float(fps),
    }
