"""End-to-end incremental screenshot selection pipeline."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import cv2
import numpy as np

from app.core import frame_quality
from app.core.duplicate_detector import FrameRelation, compare_frames, compute_phash
from app.core.frame_extractor import CancelCallback, ProgressCallback, extract_frames
from app.core.visibility_detector import VisibilityDetector, VisibilityResult, should_reject
from app.models.frame_data import FrameData
from app.utils.config import Config


@dataclass
class SelectionStats:
    """Summary counters emitted by the screenshot selection pipeline."""

    frames_analyzed: int = 0
    frames_selected: int = 0
    duplicates_removed: int = 0
    superseded_removed: int = 0
    rejected_blurry: int = 0
    rejected_obstructed: int = 0
    rejected_other: int = 0
    low_confidence_fallbacks: int = 0


@dataclass
class SelectionResult:
    """Complete output of running ``select_screenshots`` on a lecture video."""

    selected_frames: List[FrameData] = field(default_factory=list)
    all_frames: List[FrameData] = field(default_factory=list)
    stats: SelectionStats = field(default_factory=SelectionStats)
    work_dir: str = ""
    cancelled: bool = False


@dataclass
class _Candidate:
    """Internal working record for a frame under group/window consideration."""

    data: FrameData
    effective_score: float
    rejection_reason: str
    vis_result: Optional[VisibilityResult] = None
    analysis_bgr: Optional[np.ndarray] = None
    full_res_frame: Optional[np.ndarray] = None
    is_low_confidence: bool = False


def _resize_to_analysis_bgr(frame: np.ndarray, config: Config) -> np.ndarray:
    """Resize BGR frame to ``config.analysis_width`` for lightweight comparison."""
    height, width = frame.shape[:2]
    target_w = config.analysis_width
    if width != target_w and target_w > 0:
        scale = target_w / float(width)
        target_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(frame, (target_w, target_h), interpolation=interp)
    return frame.copy()


def _save_screenshot(
    frame: np.ndarray,
    frame_data: FrameData,
    work_dir: Path,
    config: Config,
) -> Path:
    """Save full-resolution screenshot to ``work_dir`` and return its path."""
    fmt = config.screenshot_format.strip().lower()
    ext = "jpg" if fmt in ("jpg", "jpeg") else "png"
    filename = f"frame_{frame_data.index:05d}_t{frame_data.timestamp_sec:07.2f}s.{ext}"
    out_path = work_dir / filename

    if ext == "jpg":
        ok = cv2.imwrite(
            str(out_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, int(config.jpeg_quality)],
        )
    else:
        ok = cv2.imwrite(str(out_path), frame)

    if not ok:
        raise RuntimeError(f"Failed to write screenshot to {out_path}")
    return out_path


def _delete_saved_file(cand: _Candidate, created_files: List[Path]) -> None:
    """Delete a candidate's saved screenshot file if one exists."""
    if cand.data.image_path:
        path = Path(cand.data.image_path)
        if path.exists():
            path.unlink()
        if path in created_files:
            created_files.remove(path)
        cand.data.image_path = ""


def _classify_rejection(
    metrics: frame_quality.FrameQualityMetrics,
    obs_rejected: bool,
    config: Config,
) -> str:
    """Return a concise reason code for an unusable frame."""
    if obs_rejected:
        return "obstructed"
    if metrics.sharpness < config.blur_min_laplacian:
        return "blurry"
    if not metrics.brightness_contrast_ok:
        return "bad_exposure"
    return "empty_content"


def _apply_window_dedup(
    winner: _Candidate,
    kept: List[_Candidate],
    work_dir: Path,
    config: Config,
    stats: SelectionStats,
    created_files: List[Path],
) -> None:
    """Compare ``winner`` against the last N kept screenshots and update ``kept``."""
    window_size = max(1, config.dedup_window_size)
    window_snapshot = list(kept[-window_size:])
    to_remove: List[Tuple[_Candidate, str]] = []

    for existing in window_snapshot:
        if existing.analysis_bgr is None or winner.analysis_bgr is None:
            continue
        cmp = compare_frames(
            existing.analysis_bgr,
            winner.analysis_bgr,
            config=config,
            visibility_a=existing.vis_result,
            visibility_b=winner.vis_result,
        )

        if cmp.relation == FrameRelation.IDENTICAL:
            if winner.effective_score > existing.effective_score + config.identical_replace_margin:
                to_remove.append((existing, f"duplicate_of={winner.data.index}"))
            else:
                winner.data.is_selected = False
                winner.data.notes = f"duplicate_of={existing.data.index}"
                winner.full_res_frame = None
                stats.duplicates_removed += 1
                return

        elif cmp.relation == FrameRelation.B_SUPERSEDES_A:
            to_remove.append((existing, f"superseded_by={winner.data.index}"))

        elif cmp.relation == FrameRelation.A_SUPERSEDES_B:
            winner.data.is_selected = False
            winner.data.notes = f"superseded_by={existing.data.index}"
            winner.full_res_frame = None
            stats.duplicates_removed += 1
            stats.superseded_removed += 1
            return

    for old_cand, reason in to_remove:
        if old_cand in kept:
            kept.remove(old_cand)
        _delete_saved_file(old_cand, created_files)
        old_cand.data.is_selected = False
        old_cand.data.notes = reason
        old_cand.analysis_bgr = None
        old_cand.full_res_frame = None
        stats.duplicates_removed += 1
        if reason.startswith("superseded_by="):
            stats.superseded_removed += 1

    if winner.full_res_frame is None:
        raise RuntimeError("Selected winner has no full-resolution frame buffer")

    saved_path = _save_screenshot(winner.full_res_frame, winner.data, work_dir, config)
    created_files.append(saved_path)
    winner.data.image_path = str(saved_path)
    winner.data.is_selected = True
    winner.data.notes = "low_confidence" if winner.is_low_confidence else "selected"
    # Release full-resolution buffer once saved; retain only lightweight analysis frame.
    winner.full_res_frame = None

    kept.append(winner)
    kept.sort(key=lambda item: item.data.timestamp_sec)

    # Free analysis buffers outside the sliding window to keep RAM bounded.
    if len(kept) > window_size:
        for stale in kept[:-window_size]:
            stale.analysis_bgr = None
            stale.vis_result = None


def _finalize_group(
    group_best: Optional[_Candidate],
    group_members: List[FrameData],
    kept: List[_Candidate],
    work_dir: Path,
    config: Config,
    stats: SelectionStats,
    created_files: List[Path],
) -> None:
    """Close a clear frame group, annotate member duplicates, and deduplicate winner."""
    if group_best is None:
        return

    for member in group_members:
        if member.index != group_best.data.index and not member.notes:
            member.notes = f"duplicate_of={group_best.data.index}"
            stats.duplicates_removed += 1

    _apply_window_dedup(group_best, kept, work_dir, config, stats, created_files)


def _handle_unusable_streak(
    streak_best: Optional[_Candidate],
    streak_start_ts: Optional[float],
    streak_end_ts: Optional[float],
    force_fallback: bool,
    kept: List[_Candidate],
    work_dir: Path,
    config: Config,
    stats: SelectionStats,
    created_files: List[Path],
) -> None:
    """Emit a low-confidence fallback if a long unusable segment lacked any usable frame."""
    if streak_best is None or streak_start_ts is None or streak_end_ts is None:
        return

    streak_duration = (streak_end_ts - streak_start_ts) + config.sample_interval_sec
    if not force_fallback and streak_duration < config.fallback_min_segment_sec:
        streak_best.full_res_frame = None
        return

    streak_best.is_low_confidence = True
    before_selected = len(kept)
    _apply_window_dedup(streak_best, kept, work_dir, config, stats, created_files)

    if len(kept) > before_selected or streak_best.data.is_selected:
        stats.low_confidence_fallbacks += 1
        # Adjust rejection tally because this frame was promoted as a fallback.
        if streak_best.rejection_reason == "blurry" and stats.rejected_blurry > 0:
            stats.rejected_blurry -= 1
        elif streak_best.rejection_reason == "obstructed" and stats.rejected_obstructed > 0:
            stats.rejected_obstructed -= 1
        elif stats.rejected_other > 0:
            stats.rejected_other -= 1


StatsCallback = Callable[[int, int, int, int], None]
StageCallback = Callable[[str], None]


def select_screenshots(
    video_path: Union[str, Path],
    config: Optional[Config] = None,
    work_dir: Optional[Union[str, Path]] = None,
    cancel_callback: Optional[CancelCallback] = None,
    progress_callback: Optional[ProgressCallback] = None,
    use_mediapipe: Optional[bool] = None,
    stats_callback: Optional[StatsCallback] = None,
    stage_callback: Optional[StageCallback] = None,
) -> SelectionResult:
    """Select the clearest, non-redundant original screenshots from ``video_path``.

    Comparisons against previously kept screenshots are bounded to a sliding
    window of the last ``config.dedup_window_size`` (default ``20``) kept frames.
    """
    cfg = config or Config()
    auto_temp = work_dir is None
    out_dir = Path(tempfile.mkdtemp(prefix="lecture_notes_")) if auto_temp else Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    created_files: List[Path] = []
    stats = SelectionStats()
    all_frames: List[FrameData] = []
    kept: List[_Candidate] = []

    group_id = 0
    group_best: Optional[_Candidate] = None
    group_members: List[FrameData] = []

    unusable_streak_count = 0
    streak_best: Optional[_Candidate] = None
    streak_start_ts: Optional[float] = None
    streak_end_ts: Optional[float] = None

    def cleanup_all() -> None:
        for file_path in list(created_files):
            if file_path.exists():
                file_path.unlink()
        created_files.clear()
        if auto_temp and out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)

    try:
        if stage_callback is not None:
            stage_callback("Analyzing frames & deduplicating...")
        with VisibilityDetector(config=cfg, use_mediapipe=use_mediapipe) as vis_detector:
            for idx, (ts, full_frame) in enumerate(
                extract_frames(
                    video_path,
                    config=cfg,
                    cancel_callback=cancel_callback,
                    progress_callback=progress_callback,
                )
            ):
                if cancel_callback is not None and cancel_callback():
                    cleanup_all()
                    return SelectionResult(
                        selected_frames=[],
                        all_frames=all_frames,
                        stats=stats,
                        work_dir=str(out_dir),
                        cancelled=True,
                    )

                stats.frames_analyzed += 1
                if stats_callback is not None:
                    live_selected = len(kept) + (1 if group_best is not None else 0)
                    total_rejected = (
                        stats.rejected_blurry + stats.rejected_obstructed + stats.rejected_other
                    )
                    stats_callback(
                        stats.frames_analyzed,
                        live_selected,
                        stats.duplicates_removed,
                        total_rejected,
                    )
                analysis_bgr = _resize_to_analysis_bgr(full_frame, cfg)
                q_metrics = frame_quality.evaluate_frame(analysis_bgr, cfg)
                vis = vis_detector.detect(analysis_bgr)
                obs_rejected, obs_penalty = should_reject(vis, cfg)
                adjusted_q = frame_quality.quality_score(
                    analysis_bgr,
                    cfg,
                    obstruction_penalty=obs_penalty,
                )
                effective_score = adjusted_q * (1.0 - vis.content_obstruction_ratio)
                phash = compute_phash(analysis_bgr, cfg)

                usable = q_metrics.is_usable and (not obs_rejected)
                reason = "" if usable else _classify_rejection(q_metrics, obs_rejected, cfg)

                frame_data = FrameData(
                    index=idx,
                    timestamp_sec=float(ts),
                    image_path="",
                    quality_score=adjusted_q,
                    sharpness=q_metrics.sharpness,
                    obstruction_ratio=vis.content_obstruction_ratio,
                    phash=phash,
                    is_selected=False,
                    group_id=None,
                    notes=reason,
                )
                all_frames.append(frame_data)

                if not usable:
                    if reason == "blurry":
                        stats.rejected_blurry += 1
                    elif reason == "obstructed":
                        stats.rejected_obstructed += 1
                    else:
                        stats.rejected_other += 1

                    unusable_streak_count += 1
                    if streak_start_ts is None:
                        streak_start_ts = float(ts)
                    streak_end_ts = float(ts)

                    if streak_best is None or effective_score > streak_best.effective_score:
                        streak_best = _Candidate(
                            data=frame_data,
                            effective_score=effective_score,
                            rejection_reason=reason,
                            vis_result=vis,
                            analysis_bgr=analysis_bgr,
                            full_res_frame=full_frame,
                        )

                    if unusable_streak_count >= cfg.segment_break_frames and group_best is not None:
                        _finalize_group(
                            group_best,
                            group_members,
                            kept,
                            out_dir,
                            cfg,
                            stats,
                            created_files,
                        )
                        group_best = None
                        group_members = []
                    continue

                # Usable frame arrived: evaluate any prior unusable streak before continuing.
                if unusable_streak_count > 0:
                    _handle_unusable_streak(
                        streak_best=streak_best,
                        streak_start_ts=streak_start_ts,
                        streak_end_ts=streak_end_ts,
                        force_fallback=False,
                        kept=kept,
                        work_dir=out_dir,
                        config=cfg,
                        stats=stats,
                        created_files=created_files,
                    )
                    unusable_streak_count = 0
                    streak_best = None
                    streak_start_ts = None
                    streak_end_ts = None

                cand = _Candidate(
                    data=frame_data,
                    effective_score=effective_score,
                    rejection_reason="",
                    vis_result=vis,
                    analysis_bgr=analysis_bgr,
                    full_res_frame=full_frame,
                )

                if group_best is None:
                    group_id += 1
                    frame_data.group_id = group_id
                    group_best = cand
                    group_members = [frame_data]
                    continue

                assert group_best.analysis_bgr is not None
                cmp = compare_frames(
                    group_best.analysis_bgr,
                    analysis_bgr,
                    config=cfg,
                    visibility_a=group_best.vis_result,
                    visibility_b=vis,
                )

                if cmp.relation == FrameRelation.IDENTICAL:
                    frame_data.group_id = group_id
                    group_members.append(frame_data)

                    # Writing-in-progress preference: prefer later more-complete frame
                    # if quality stays acceptable.
                    grew_slightly = (
                        cmp.new_ratio_b_vs_a
                        > cmp.new_ratio_a_vs_b + cfg.writing_growth_margin
                    )
                    acceptable_quality = (
                        effective_score
                        >= group_best.effective_score * cfg.writing_min_quality_ratio
                    )
                    if (grew_slightly and acceptable_quality) or (
                        effective_score > group_best.effective_score
                    ):
                        group_best.full_res_frame = None
                        group_best = cand
                else:
                    _finalize_group(
                        group_best,
                        group_members,
                        kept,
                        out_dir,
                        cfg,
                        stats,
                        created_files,
                    )
                    group_id += 1
                    frame_data.group_id = group_id
                    group_best = cand
                    group_members = [frame_data]

        if cancel_callback is not None and cancel_callback():
            cleanup_all()
            return SelectionResult(
                selected_frames=[],
                all_frames=all_frames,
                stats=stats,
                work_dir=str(out_dir),
                cancelled=True,
            )

        # Finalize trailing active group or trailing unusable segment.
        if stage_callback is not None:
            stage_callback("Finalizing selected screenshots...")
        if group_best is not None:
            _finalize_group(
                group_best,
                group_members,
                kept,
                out_dir,
                cfg,
                stats,
                created_files,
            )

        if unusable_streak_count > 0:
            _handle_unusable_streak(
                streak_best=streak_best,
                streak_start_ts=streak_start_ts,
                streak_end_ts=streak_end_ts,
                force_fallback=(len(kept) == 0),
                kept=kept,
                work_dir=out_dir,
                config=cfg,
                stats=stats,
                created_files=created_files,
            )

        kept.sort(key=lambda item: item.data.timestamp_sec)
        selected_frames = [item.data for item in kept]
        stats.frames_selected = len(selected_frames)
        return SelectionResult(
            selected_frames=selected_frames,
            all_frames=all_frames,
            stats=stats,
            work_dir=str(out_dir),
            cancelled=False,
        )
    except Exception:
        cleanup_all()
        raise
