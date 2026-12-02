"""Duplicate, supersession, and overlap detection between pairs of note frames."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np

from app.core.frame_quality import to_analysis_gray
from app.core.visibility_detector import VisibilityResult, detect_obstruction
from app.utils.config import Config


class FrameRelation(str, Enum):
    """Relationship between an earlier frame A and a later frame B."""

    IDENTICAL = "IDENTICAL"
    B_SUPERSEDES_A = "B_SUPERSEDES_A"
    A_SUPERSEDES_B = "A_SUPERSEDES_B"
    DISTINCT_OVERLAP = "DISTINCT_OVERLAP"
    DIFFERENT = "DIFFERENT"


@dataclass(frozen=True)
class ComparisonResult:
    """Comparison decision and intermediate metrics between frame A and frame B."""

    relation: FrameRelation
    reason: str
    phash_a: str
    phash_b: str
    phash_distance: int
    ssim: float
    good_matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    homography_valid: bool = False
    homography: Optional[np.ndarray] = None
    ink_pixels_a: int = 0
    ink_pixels_b: int = 0
    new_ratio_b_vs_a: float = 0.0
    new_ratio_a_vs_b: float = 0.0
    coverage_a_in_b: float = 0.0
    coverage_b_in_a: float = 0.0
    new_b_outside_fov_pixels: int = 0
    new_a_outside_fov_pixels: int = 0


def compute_phash(frame: np.ndarray, config: Optional[Config] = None) -> str:
    """Compute a 64-bit DCT perceptual hash as a lowercase hex string."""
    cfg = config or Config()
    gray = to_analysis_gray(frame, cfg)
    dct_size = cfg.phash_dct_size
    hash_size = cfg.phash_hash_size

    resized = cv2.resize(gray, (dct_size, dct_size), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    dct_coeffs = cv2.dct(resized)[:hash_size, :hash_size].flatten()
    ac_coeffs = dct_coeffs[1:]
    median_val = float(np.median(ac_coeffs)) if ac_coeffs.size > 0 else 0.0
    bits = dct_coeffs > median_val

    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bool(bit))
    hex_len = max(1, (hash_size * hash_size + 3) // 4)
    return f"{hash_int:0{hex_len}x}"


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Return Hamming distance between two hex perceptual hashes."""
    val_a = int(hash_a, 16)
    val_b = int(hash_b, 16)
    return bin(val_a ^ val_b).count("1")


def compute_ssim(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    config: Optional[Config] = None,
) -> float:
    """Compute structural similarity (SSIM) between two grayscale images."""
    cfg = config or Config()
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(
            gray_b,
            (gray_a.shape[1], gray_a.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    img_a = gray_a.astype(np.float64)
    img_b = gray_b.astype(np.float64)

    win = cfg.ssim_window_size
    if win % 2 == 0:
        win += 1
    ksize = (win, win)
    sigma = cfg.ssim_sigma

    c1 = (cfg.ssim_k1 * cfg.pixel_max_value) ** 2
    c2 = (cfg.ssim_k2 * cfg.pixel_max_value) ** 2

    mu_a = cv2.GaussianBlur(img_a, ksize, sigma)
    mu_b = cv2.GaussianBlur(img_b, ksize, sigma)

    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(img_a * img_a, ksize, sigma) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(img_b * img_b, ksize, sigma) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(img_a * img_b, ksize, sigma) - mu_ab

    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = numerator / np.where(denominator == 0.0, 1.0, denominator)
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def _is_valid_homography(
    homography: Optional[np.ndarray],
    src_shape: Tuple[int, int],
    config: Config,
) -> bool:
    """Validate that ``homography`` is non-degenerate without extreme scale or shear."""
    if homography is None or homography.shape != (3, 3):
        return False
    if not np.all(np.isfinite(homography)):
        return False
    if abs(float(homography[2, 2])) < config.homography_eps:
        return False

    h_norm = homography / homography[2, 2]
    linear = h_norm[:2, :2]
    det = float(np.linalg.det(linear))
    if not (config.homography_min_det <= det <= config.homography_max_det):
        return False

    singular_values = np.linalg.svd(linear, compute_uv=False)
    if singular_values.min() <= config.homography_eps:
        return False
    anisotropy = float(singular_values.max() / singular_values.min())
    if anisotropy > config.homography_max_anisotropy:
        return False

    if (
        abs(float(h_norm[2, 0])) > config.homography_max_perspective
        or abs(float(h_norm[2, 1])) > config.homography_max_perspective
    ):
        return False

    # Verify the transformed frame corners preserve positive orientation.
    height, width = src_shape
    corners = np.array(
        [[[0.0, 0.0]], [[width - 1.0, 0.0]], [[width - 1.0, height - 1.0]], [[0.0, height - 1.0]]],
        dtype=np.float32,
    )
    warped = cv2.perspectiveTransform(corners, h_norm).reshape(-1, 2)
    if not np.all(np.isfinite(warped)):
        return False

    # Shoelace signed area; positive in image coordinates (clockwise corners).
    x = warped[:, 0]
    y = warped[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area <= 0.0:
        return False

    return True


def _align_frames(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    orb_mask_a: Optional[np.ndarray],
    orb_mask_b: Optional[np.ndarray],
    config: Config,
) -> Tuple[int, int, float, bool, Optional[np.ndarray]]:
    """Detect ORB features, match with ratio test, and estimate RANSAC homography."""
    orb = cv2.ORB_create(nfeatures=config.orb_features)
    kp_a, desc_a = orb.detectAndCompute(gray_a, orb_mask_a)
    kp_b, desc_b = orb.detectAndCompute(gray_b, orb_mask_b)

    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return 0, 0, 0.0, False, None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = matcher.knnMatch(desc_a, desc_b, k=2)
    good_matches = [
        pair[0]
        for pair in raw_matches
        if len(pair) == 2 and pair[0].distance < config.match_ratio * pair[1].distance
    ]
    good_count = len(good_matches)
    if good_count < config.min_inliers:
        return good_count, 0, 0.0, False, None

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        pts_a,
        pts_b,
        cv2.RANSAC,
        config.ransac_reproj_threshold,
    )
    if homography is None or inlier_mask is None:
        return good_count, 0, 0.0, False, None

    inliers = int(inlier_mask.sum())
    inlier_ratio = float(inliers) / float(good_count) if good_count > 0 else 0.0
    if inliers < config.min_inliers or inlier_ratio < config.min_inlier_ratio:
        return good_count, inliers, inlier_ratio, False, None

    h_norm = homography / homography[2, 2] if abs(float(homography[2, 2])) > config.homography_eps else homography
    valid = _is_valid_homography(h_norm, gray_a.shape[:2], config)
    if not valid:
        return good_count, inliers, inlier_ratio, False, None

    return good_count, inliers, inlier_ratio, True, h_norm


def _build_clean_ink_mask(
    gray: np.ndarray,
    obstruction_mask: Optional[np.ndarray],
    config: Config,
) -> np.ndarray:
    """Build denoised binary ink mask excluding dilated obstruction regions."""
    block_size = config.adaptive_thresh_block_size
    if block_size % 2 == 0:
        block_size += 1
    max_val = int(config.pixel_max_value)

    raw_ink = cv2.adaptiveThreshold(
        gray,
        max_val,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        config.adaptive_thresh_c,
    )

    if obstruction_mask is not None and np.any(obstruction_mask):
        obs = obstruction_mask
        if obs.shape != raw_ink.shape:
            obs = cv2.resize(obs, (raw_ink.shape[1], raw_ink.shape[0]), interpolation=cv2.INTER_NEAREST)
        dil_k = max(1, config.obstruction_mask_dilate_kernel)
        obs_dilated = cv2.dilate(obs, np.ones((dil_k, dil_k), dtype=np.uint8))
        raw_ink = cv2.bitwise_and(raw_ink, cv2.bitwise_not(obs_dilated))

    min_area = max(1, config.ink_min_component_area)
    if min_area <= 1:
        return raw_ink

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_ink)
    clean_ink = np.zeros_like(raw_ink, dtype=np.uint8)
    for label_idx in range(1, num_labels):
        if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_area:
            clean_ink[labels == label_idx] = max_val
    return clean_ink


def _directional_new_content(
    src_ink: np.ndarray,
    dst_ink: np.ndarray,
    homography_src_to_dst: np.ndarray,
    config: Config,
) -> Tuple[float, float, int]:
    """Compute new-content ratio in ``dst_ink`` not covered by warped ``src_ink``.

    Content in ``dst_ink`` lying outside ``src``'s warped field of view is not
    covered by warped ``src_ink`` and therefore counts as new content.

    Returns ``(new_ratio_dst_vs_src, coverage_dst_by_src, outside_fov_new_pixels)``.
    """
    dst_total = int(np.count_nonzero(dst_ink))
    if dst_total == 0:
        return 0.0, 1.0, 0

    dst_h, dst_w = dst_ink.shape[:2]
    src_h, src_w = src_ink.shape[:2]
    max_val = int(config.pixel_max_value)

    warped_src_ink = cv2.warpPerspective(
        src_ink,
        homography_src_to_dst,
        (dst_w, dst_h),
        flags=cv2.INTER_NEAREST,
    )
    dil_k = max(1, config.ink_align_dilate_kernel)
    covered_by_src = cv2.dilate(warped_src_ink, np.ones((dil_k, dil_k), dtype=np.uint8))

    valid_src_fov = np.full((src_h, src_w), max_val, dtype=np.uint8)
    warped_fov = cv2.warpPerspective(
        valid_src_fov,
        homography_src_to_dst,
        (dst_w, dst_h),
        flags=cv2.INTER_NEAREST,
    )

    uncovered_mask = cv2.bitwise_and(dst_ink, cv2.bitwise_not(covered_by_src))
    uncovered_count = int(np.count_nonzero(uncovered_mask))
    outside_fov_mask = cv2.bitwise_and(uncovered_mask, cv2.bitwise_not(warped_fov))
    outside_fov_count = int(np.count_nonzero(outside_fov_mask))

    new_ratio = float(uncovered_count) / float(dst_total)
    coverage = 1.0 - new_ratio
    return new_ratio, coverage, outside_fov_count


def _resolve_obstruction_mask(
    frame: np.ndarray,
    vis_result: Optional[VisibilityResult],
    config: Config,
) -> Optional[np.ndarray]:
    """Obtain an obstruction mask for a color frame or return None for grayscale."""
    if vis_result is not None:
        return vis_result.mask
    if frame.ndim == 3 and frame.shape[2] == 3:
        return detect_obstruction(frame, config=config, use_mediapipe=False).mask
    return None


def _build_orb_valid_mask(
    gray: np.ndarray,
    obstruction_mask: Optional[np.ndarray],
    config: Config,
) -> Optional[np.ndarray]:
    """Return ORB detection mask (255 outside obstructions, 0 inside)."""
    if obstruction_mask is None or not np.any(obstruction_mask):
        return None
    obs = obstruction_mask
    if obs.shape != gray.shape:
        obs = cv2.resize(obs, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    dil_k = max(1, config.obstruction_mask_dilate_kernel)
    obs_dilated = cv2.dilate(obs, np.ones((dil_k, dil_k), dtype=np.uint8))
    return cv2.bitwise_not(obs_dilated)


def compare_frames(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    config: Optional[Config] = None,
    visibility_a: Optional[VisibilityResult] = None,
    visibility_b: Optional[VisibilityResult] = None,
) -> ComparisonResult:
    """Compare earlier frame A and later frame B, returning a ``ComparisonResult``."""
    cfg = config or Config()
    gray_a = to_analysis_gray(frame_a, cfg)
    gray_b = to_analysis_gray(frame_b, cfg)

    # Stage 1: Fast perceptual hash + SSIM check
    hash_a = compute_phash(gray_a, cfg)
    hash_b = compute_phash(gray_b, cfg)
    hash_dist = phash_distance(hash_a, hash_b)
    ssim_val = compute_ssim(gray_a, gray_b, cfg)

    if hash_dist <= cfg.phash_identical_distance and ssim_val >= cfg.ssim_near_identical:
        return ComparisonResult(
            relation=FrameRelation.IDENTICAL,
            reason="Stage 1 fast check: pHash and SSIM within identical thresholds",
            phash_a=hash_a,
            phash_b=hash_b,
            phash_distance=hash_dist,
            ssim=ssim_val,
        )

    # Resolve obstruction masks before ORB/ink analysis so hands never create
    # spurious keypoints or false new-content ink pixels.
    obs_mask_a = _resolve_obstruction_mask(frame_a, visibility_a, cfg)
    obs_mask_b = _resolve_obstruction_mask(frame_b, visibility_b, cfg)
    orb_mask_a = _build_orb_valid_mask(gray_a, obs_mask_a, cfg)
    orb_mask_b = _build_orb_valid_mask(gray_b, obs_mask_b, cfg)

    # Stage 2: ORB alignment + RANSAC homography
    good_matches, inliers, inlier_ratio, h_valid, homography = _align_frames(
        gray_a,
        gray_b,
        orb_mask_a,
        orb_mask_b,
        cfg,
    )
    if not h_valid or homography is None:
        return ComparisonResult(
            relation=FrameRelation.DIFFERENT,
            reason="Stage 2 alignment failed or homography rejected as degenerate",
            phash_a=hash_a,
            phash_b=hash_b,
            phash_distance=hash_dist,
            ssim=ssim_val,
            good_matches=good_matches,
            inliers=inliers,
            inlier_ratio=inlier_ratio,
            homography_valid=False,
        )

    # Stage 3: Bidirectional warped ink coverage & new-content measure
    ink_a = _build_clean_ink_mask(gray_a, obs_mask_a, cfg)
    ink_b = _build_clean_ink_mask(gray_b, obs_mask_b, cfg)
    ink_pixels_a = int(np.count_nonzero(ink_a))
    ink_pixels_b = int(np.count_nonzero(ink_b))

    homography_inv = np.linalg.inv(homography)
    new_b_vs_a, cov_b_in_a, outside_b = _directional_new_content(ink_a, ink_b, homography, cfg)
    new_a_vs_b, cov_a_in_b, outside_a = _directional_new_content(ink_b, ink_a, homography_inv, cfg)

    # Stage 4: Decision rules
    thresh = cfg.new_content_threshold
    sup = cfg.supersede_coverage

    if max(cov_a_in_b, cov_b_in_a) < cfg.min_overlap_coverage and (ink_pixels_a > 0 and ink_pixels_b > 0):
        relation = FrameRelation.DIFFERENT
        reason = "Stage 4: aligned ink overlap below minimum threshold"
    elif new_b_vs_a < thresh and new_a_vs_b < thresh:
        relation = FrameRelation.IDENTICAL
        reason = "Stage 4: both directions below new_content_threshold"
    elif new_b_vs_a >= thresh and new_a_vs_b >= thresh:
        relation = FrameRelation.DISTINCT_OVERLAP
        reason = "Stage 4: both frames contain distinct new content >= threshold"
    elif new_b_vs_a >= thresh and cov_a_in_b >= sup:
        relation = FrameRelation.B_SUPERSEDES_A
        reason = "Stage 4: B adds new content and covers A above supersede_coverage"
    elif new_a_vs_b >= thresh and cov_b_in_a >= sup:
        relation = FrameRelation.A_SUPERSEDES_B
        reason = "Stage 4: A adds/retains content not in B and covers B above supersede_coverage"
    else:
        relation = FrameRelation.DISTINCT_OVERLAP
        reason = "Stage 4: directional coverage below supersede_coverage; keeping both"

    return ComparisonResult(
        relation=relation,
        reason=reason,
        phash_a=hash_a,
        phash_b=hash_b,
        phash_distance=hash_dist,
        ssim=ssim_val,
        good_matches=good_matches,
        inliers=inliers,
        inlier_ratio=inlier_ratio,
        homography_valid=True,
        homography=homography,
        ink_pixels_a=ink_pixels_a,
        ink_pixels_b=ink_pixels_b,
        new_ratio_b_vs_a=new_b_vs_a,
        new_ratio_a_vs_b=new_a_vs_b,
        coverage_a_in_b=cov_a_in_b,
        coverage_b_in_a=cov_b_in_a,
        new_b_outside_fov_pixels=outside_b,
        new_a_outside_fov_pixels=outside_a,
    )
