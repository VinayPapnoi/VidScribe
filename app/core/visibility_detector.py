"""Obstruction detection for hands or skin-toned objects blocking notes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from app.utils.config import Config

try:
    import mediapipe as mp  # type: ignore

    _HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
except ImportError:
    mp = None  # type: ignore
    _HAS_MEDIAPIPE = False


@dataclass(frozen=True)
class VisibilityResult:
    """Obstruction detection output for a single frame."""

    obstruction_ratio: float
    content_obstruction_ratio: float
    on_content_fraction: float
    mask: np.ndarray
    used_mediapipe: bool
    component_count: int


def is_mediapipe_available() -> bool:
    """Return True if ``mediapipe.solutions.hands`` is importable."""
    return _HAS_MEDIAPIPE


def _to_analysis_bgr(frame: np.ndarray, config: Config) -> np.ndarray:
    """Resize BGR ``frame`` to ``config.analysis_width`` preserving aspect ratio."""
    if frame is None or frame.size == 0:
        raise ValueError("frame must be a non-empty BGR image array")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR frame, got shape {frame.shape}")

    height, width = frame.shape[:2]
    target_w = config.analysis_width
    if width != target_w and target_w > 0:
        scale = target_w / float(width)
        target_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(frame, (target_w, target_h), interpolation=interp)
    return frame


def _segment_skin_mask(analysis_bgr: np.ndarray, config: Config) -> Tuple[np.ndarray, int]:
    """Segment skin-toned regions using YCrCb + HSV, morphology, and top components."""
    ycrcb = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(
        ycrcb,
        np.array(config.skin_ycrcb_lower, dtype=np.uint8),
        np.array(config.skin_ycrcb_upper, dtype=np.uint8),
    )
    mask_hsv = cv2.inRange(
        hsv,
        np.array(config.skin_hsv_lower, dtype=np.uint8),
        np.array(config.skin_hsv_upper, dtype=np.uint8),
    )
    raw_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    open_k = max(1, config.skin_morph_open_kernel)
    close_k = max(1, config.skin_morph_close_kernel)
    cleaned = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_OPEN,
        np.ones((open_k, open_k), dtype=np.uint8),
    )
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        np.ones((close_k, close_k), dtype=np.uint8),
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
    total_pixels = cleaned.size
    min_area = config.min_obstruction_component_ratio * float(total_pixels)

    candidates: List[Tuple[int, int]] = []
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= min_area:
            candidates.append((label_idx, area))

    candidates.sort(key=lambda item: item[1], reverse=True)
    kept_components = candidates[: max(0, config.max_obstruction_components)]

    max_val = int(config.pixel_max_value)
    final_mask = np.zeros_like(cleaned, dtype=np.uint8)
    for label_idx, _ in kept_components:
        final_mask[labels == label_idx] = max_val

    return final_mask, len(kept_components)


def refine_mask_with_landmarks(
    base_mask: np.ndarray,
    hands_landmarks: Iterable[object],
    config: Optional[Config] = None,
) -> Tuple[np.ndarray, int]:
    """Refine ``base_mask`` using convex hulls of normalized 2D hand landmarks.

    Each element in ``hands_landmarks`` may be a MediaPipe ``NormalizedLandmarkList``
    (with ``.landmark`` attributes having ``.x`` and ``.y``) or a sequence of
    ``(x, y)`` normalized coordinate pairs in ``[0, 1]``.
    """
    cfg = config or Config()
    height, width = base_mask.shape[:2]
    max_val = int(cfg.pixel_max_value)
    mp_mask = np.zeros((height, width), dtype=np.uint8)
    hand_count = 0

    for hand_obj in hands_landmarks:
        raw_points = getattr(hand_obj, "landmark", hand_obj)
        pts: List[List[int]] = []
        for lm in raw_points:
            if hasattr(lm, "x") and hasattr(lm, "y"):
                nx, ny = float(lm.x), float(lm.y)
            else:
                nx, ny = float(lm[0]), float(lm[1])
            px = int(np.clip(round(nx * width), 0, width - 1))
            py = int(np.clip(round(ny * height), 0, height - 1))
            pts.append([px, py])

        if len(pts) >= 3:
            hull = cv2.convexHull(np.array(pts, dtype=np.int32))
            cv2.fillConvexPoly(mp_mask, hull, max_val)
            hand_count += 1

    if hand_count > 0 and cfg.mediapipe_hull_dilate_kernel > 1:
        k = cfg.mediapipe_hull_dilate_kernel
        mp_mask = cv2.dilate(mp_mask, np.ones((k, k), dtype=np.uint8))

    refined = cv2.bitwise_or(base_mask, mp_mask)
    return refined, hand_count


def _compute_content_weighted_obstruction(
    analysis_bgr: np.ndarray,
    mask: np.ndarray,
    config: Config,
) -> Tuple[float, float, float]:
    """Compute ``(area_ratio, content_obstruction_ratio, on_content_fraction)``."""
    total_pixels = float(mask.size)
    mask_pixels = float(np.count_nonzero(mask))
    area_ratio = mask_pixels / total_pixels if total_pixels > 0 else 0.0
    if mask_pixels <= 0.0:
        return 0.0, 0.0, 0.0

    gray = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2GRAY)
    block_size = config.adaptive_thresh_block_size
    if block_size % 2 == 0:
        block_size += 1
    ink_mask = cv2.adaptiveThreshold(
        gray,
        int(config.pixel_max_value),
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        config.adaptive_thresh_c,
    )

    dil_k = max(1, config.obstruction_mask_dilate_kernel)
    mask_border = cv2.dilate(mask, np.ones((dil_k, dil_k), dtype=np.uint8))
    visible_ink = cv2.bitwise_and(ink_mask, cv2.bitwise_not(mask_border))

    if np.count_nonzero(visible_ink) == 0:
        # No visible ink outside the obstruction (e.g. full occlusion); weight fully.
        return area_ratio, area_ratio, 1.0

    # Writing rows inferred from visible ink lines so occlusion covering half a
    # line still registers as covering the active content region, while empty
    # top/bottom margins remain unmarked.
    row_has_ink = (visible_ink.sum(axis=1) > 0).astype(np.uint8).reshape(-1, 1)
    row_dil = max(1, config.content_band_dilate_rows)
    row_band = cv2.dilate(row_has_ink, np.ones((row_dil, 1), dtype=np.uint8))
    content_zone = np.repeat(row_band, analysis_bgr.shape[1], axis=1) * int(config.pixel_max_value)

    overlap_pixels = float(np.count_nonzero(cv2.bitwise_and(mask, content_zone)))
    on_content_fraction = overlap_pixels / mask_pixels

    margin_weight = config.obstruction_margin_weight
    effective_weight = margin_weight + (1.0 - margin_weight) * on_content_fraction
    content_weighted = float(np.clip(area_ratio * effective_weight, 0.0, 1.0))
    return area_ratio, content_weighted, on_content_fraction


class VisibilityDetector:
    """Reusable obstruction detector with optional MediaPipe Hands refinement."""

    def __init__(
        self,
        config: Optional[Config] = None,
        use_mediapipe: Optional[bool] = None,
    ) -> None:
        self.config = config or Config()
        if use_mediapipe is None:
            self.use_mediapipe = self.config.use_mediapipe and is_mediapipe_available()
        else:
            if use_mediapipe and not is_mediapipe_available():
                raise RuntimeError("MediaPipe Hands requested, but mediapipe is not available.")
            self.use_mediapipe = use_mediapipe

        self._hands = None
        if self.use_mediapipe:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=self.config.mediapipe_max_hands,
                min_detection_confidence=self.config.mediapipe_min_confidence,
            )

    def detect(self, frame: np.ndarray) -> VisibilityResult:
        """Detect hand/object obstructions in ``frame`` and return ``VisibilityResult``."""
        analysis_bgr = _to_analysis_bgr(frame, self.config)
        mask, component_count = _segment_skin_mask(analysis_bgr, self.config)

        used_mp = False
        if self._hands is not None:
            rgb = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2RGB)
            results = self._hands.process(rgb)
            used_mp = True
            landmarks = getattr(results, "multi_hand_landmarks", None)
            if landmarks:
                mask, hand_count = refine_mask_with_landmarks(mask, landmarks, self.config)
                component_count = max(component_count, hand_count)

        area_ratio, content_weighted, on_content = _compute_content_weighted_obstruction(
            analysis_bgr,
            mask,
            self.config,
        )
        return VisibilityResult(
            obstruction_ratio=area_ratio,
            content_obstruction_ratio=content_weighted,
            on_content_fraction=on_content,
            mask=mask,
            used_mediapipe=used_mp,
            component_count=component_count,
        )

    def close(self) -> None:
        """Release optional MediaPipe resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def __enter__(self) -> "VisibilityDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def detect_obstruction(
    frame: np.ndarray,
    config: Optional[Config] = None,
    use_mediapipe: Optional[bool] = None,
) -> VisibilityResult:
    """Detect hand/object obstruction on a single ``frame``."""
    with VisibilityDetector(config=config, use_mediapipe=use_mediapipe) as detector:
        return detector.detect(frame)


def should_reject(
    obstruction: Union[VisibilityResult, float],
    config: Optional[Config] = None,
) -> Tuple[bool, float]:
    """Evaluate obstruction policy, returning ``(rejected, penalty_multiplier)``.

    - Returns ``(True, 0.0)`` when content-weighted obstruction exceeds
      ``config.obstruction_reject_ratio``.
    - Returns ``(False, multiplier)`` with ``multiplier`` linearly scaled from
      ``1.0`` down to ``config.obstruction_min_penalty_multiplier`` when
      content-weighted obstruction exceeds ``config.obstruction_penalty_ratio``.
    - Returns ``(False, 1.0)`` otherwise.
    """
    cfg = config or Config()
    ratio = (
        obstruction.content_obstruction_ratio
        if isinstance(obstruction, VisibilityResult)
        else float(obstruction)
    )

    if ratio > cfg.obstruction_reject_ratio:
        return True, 0.0

    if ratio > cfg.obstruction_penalty_ratio:
        span = cfg.obstruction_reject_ratio - cfg.obstruction_penalty_ratio
        if span <= 0:
            return False, cfg.obstruction_min_penalty_multiplier
        frac = (ratio - cfg.obstruction_penalty_ratio) / span
        multiplier = 1.0 - frac * (1.0 - cfg.obstruction_min_penalty_multiplier)
        return False, float(np.clip(multiplier, cfg.obstruction_min_penalty_multiplier, 1.0))

    return False, 1.0
