"""Application configuration dataclass with all tunable parameters."""

from dataclasses import dataclass


@dataclass
class Config:
    """Centralized configuration for LectureNotes AI."""

    # Sampling & analysis sizing
    sample_interval_sec: float = 1.0
    analysis_width: int = 640
    seek_frame_threshold: int = 30

    # Frame quality thresholds & scoring weights
    blur_min_laplacian: float = 60.0
    brightness_range: tuple[int, int] = (40, 220)
    extreme_brightness_max: float = 252.0
    min_contrast_std: float = 25.0
    pixel_max_value: float = 255.0
    sharpness_norm_ref: float = 300.0
    adaptive_thresh_block_size: int = 25
    adaptive_thresh_c: int = 12
    min_content_ratio: float = 0.005
    content_norm_target: float = 0.08
    quality_weight_sharpness: float = 0.50
    quality_weight_exposure: float = 0.25
    quality_weight_content: float = 0.25
    quality_scale_max: float = 100.0

    # Deduplication & feature matching
    dedup_window_size: int = 20
    identical_replace_margin: float = 2.0
    writing_growth_margin: float = 0.01
    writing_min_quality_ratio: float = 0.85
    fallback_min_segment_sec: float = 6.0
    segment_break_frames: int = 2
    phash_identical_distance: int = 4
    phash_dct_size: int = 32
    phash_hash_size: int = 8
    ssim_near_identical: float = 0.97
    ssim_window_size: int = 11
    ssim_sigma: float = 1.5
    ssim_k1: float = 0.01
    ssim_k2: float = 0.03
    orb_features: int = 1500
    match_ratio: float = 0.75
    min_inliers: int = 25
    ransac_reproj_threshold: float = 3.0
    min_inlier_ratio: float = 0.25
    homography_min_det: float = 0.25
    homography_max_det: float = 4.0
    homography_max_anisotropy: float = 2.5
    homography_max_perspective: float = 0.005
    homography_eps: float = 1e-6
    ink_min_component_area: int = 4
    ink_align_dilate_kernel: int = 5
    new_content_threshold: float = 0.08
    supersede_coverage: float = 0.85
    min_overlap_coverage: float = 0.20

    # Visibility & obstruction detection
    obstruction_reject_ratio: float = 0.25
    obstruction_penalty_ratio: float = 0.10
    obstruction_min_penalty_multiplier: float = 0.50
    obstruction_margin_weight: float = 0.25
    skin_ycrcb_lower: tuple[int, int, int] = (40, 133, 77)
    skin_ycrcb_upper: tuple[int, int, int] = (255, 178, 130)
    skin_hsv_lower: tuple[int, int, int] = (0, 30, 45)
    skin_hsv_upper: tuple[int, int, int] = (25, 190, 255)
    skin_morph_open_kernel: int = 5
    skin_morph_close_kernel: int = 9
    min_obstruction_component_ratio: float = 0.005
    max_obstruction_components: int = 2
    content_band_dilate_rows: int = 25
    obstruction_mask_dilate_kernel: int = 5
    use_mediapipe: bool = True
    mediapipe_max_hands: int = 2
    mediapipe_min_confidence: float = 0.5
    mediapipe_hull_dilate_kernel: int = 7

    # Export & enhancement options
    screenshot_format: str = "png"
    jpeg_quality: int = 95
    pdf_page_size: str = "A4"
    pdf_per_page: int = 1
    pdf_orientation: str = "auto"
    pdf_margin_pt: float = 36.0
    pdf_slot_gap_pt: float = 14.0
    pdf_caption_height_pt: float = 16.0
    pdf_caption_font_name: str = "Helvetica"
    pdf_caption_font_size: int = 9
    enhance: bool = False
    enhance_clahe_clip_limit: float = 1.5
    enhance_clahe_tile_grid: int = 8
    enhance_sharpen_sigma: float = 1.0
    enhance_sharpen_amount: float = 0.30
    perspective_correction: bool = False
    perspective_canny_low: int = 50
    perspective_canny_high: int = 150
    perspective_approx_epsilon_ratio: float = 0.02
    perspective_min_area_ratio: float = 0.40

    # Gallery UI & thumbnail caching
    gallery_thumb_width: int = 220
    gallery_thumb_height: int = 135
    gallery_thumb_cache_max: int = 120
