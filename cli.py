"""Command-line runner for LectureNotes AI screenshot selection."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.pdf_exporter import PdfExportResult, export_pdf
from app.core.screenshot_selector import SelectionResult, select_screenshots
from app.core.video_processor import VideoProcessingError
from app.utils.config import Config


def build_report(
    input_path: Path,
    out_dir: Path,
    config: Config,
    result: SelectionResult,
    pdf_result: Optional[PdfExportResult] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable report dictionary from ``SelectionResult``."""
    report: Dict[str, Any] = {
        "input_video": str(input_path),
        "output_dir": str(out_dir),
        "cancelled": result.cancelled,
        "config": {
            "sample_interval_sec": config.sample_interval_sec,
            "analysis_width": config.analysis_width,
            "dedup_window_size": config.dedup_window_size,
            "screenshot_format": config.screenshot_format,
            "use_mediapipe": config.use_mediapipe,
            "enhance": config.enhance,
        },
        "stats": asdict(result.stats),
        "selected_screenshots": [asdict(frame) for frame in result.selected_frames],
        "frames": [asdict(frame) for frame in result.all_frames],
    }
    if pdf_result is not None:
        report["pdf"] = {
            "path": str(pdf_result.output_path),
            "page_count": pdf_result.page_count,
            "image_count": pdf_result.image_count,
        }
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Extract the clearest, non-redundant original note screenshots from a lecture video.",
    )
    parser.add_argument("input_video", help="Path to the input lecture video (MP4, MKV, MOV, AVI).")
    parser.add_argument(
        "--out",
        default="./out",
        help="Output directory for selected screenshots and report.json (default: ./out).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=defaults.sample_interval_sec,
        help=f"Sampling interval in seconds (default: {defaults.sample_interval_sec}).",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=defaults.dedup_window_size,
        help=f"Sliding deduplication window size (default: {defaults.dedup_window_size}).",
    )
    parser.add_argument(
        "--format",
        choices=("png", "jpg"),
        default=defaults.screenshot_format,
        help=f"Output screenshot format (default: {defaults.screenshot_format}).",
    )
    parser.add_argument(
        "--no-mediapipe",
        action="store_true",
        help="Disable optional MediaPipe Hands refinement and use skin segmentation only.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path for the JSON report (default: <out>/report.json).",
    )
    parser.add_argument(
        "--pdf",
        nargs="?",
        const="AUTO",
        default=None,
        help="Export selected screenshots to a PDF (optional path; default: <out>/notes.pdf).",
    )
    parser.add_argument(
        "--page-size",
        choices=("A4", "Letter"),
        default=defaults.pdf_page_size,
        help=f"PDF page size (default: {defaults.pdf_page_size}).",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        choices=(1, 2, 4),
        default=defaults.pdf_per_page,
        help=f"Screenshots per PDF page (default: {defaults.pdf_per_page}).",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Include HH:MM:SS timestamp captions beneath PDF screenshots.",
    )
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Apply optional gentle CLAHE contrast and mild sharpening when exporting.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the screenshot selection pipeline from the command line."""
    args = parse_args(argv)
    input_path = Path(args.input_video)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config(
        sample_interval_sec=args.interval,
        dedup_window_size=args.window,
        screenshot_format=args.format,
        use_mediapipe=not args.no_mediapipe,
        pdf_page_size=args.page_size,
        pdf_per_page=args.per_page,
        enhance=args.enhance,
    )

    try:
        result = select_screenshots(
            input_path,
            config=cfg,
            work_dir=out_dir,
            use_mediapipe=cfg.use_mediapipe,
        )
    except VideoProcessingError as exc:
        print(f"Error processing video: {exc}", file=sys.stderr)
        return 1

    pdf_result: Optional[PdfExportResult] = None
    if args.pdf is not None:
        if not result.selected_frames:
            print("Warning: no screenshots selected; skipping PDF export.", file=sys.stderr)
        else:
            pdf_path = out_dir / "notes.pdf" if args.pdf == "AUTO" else Path(args.pdf)
            pdf_result = export_pdf(
                result.selected_frames,
                pdf_path,
                page_size=args.page_size,
                per_page=args.per_page,
                include_timestamps=args.timestamps,
                orientation=cfg.pdf_orientation,
                config=cfg,
            )

    report_path = Path(args.report) if args.report else out_dir / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(input_path, out_dir, cfg, result, pdf_result=pdf_result)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Analyzed {result.stats.frames_analyzed} frames -> "
        f"selected {result.stats.frames_selected} screenshot(s) "
        f"(duplicates removed: {result.stats.duplicates_removed}, "
        f"blurry: {result.stats.rejected_blurry}, "
        f"obstructed: {result.stats.rejected_obstructed})."
    )
    if pdf_result is not None:
        print(f"PDF written to: {pdf_result.output_path} ({pdf_result.page_count} page(s))")
    print(f"Report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
