"""Milestone 5 tests for enhancement, pdf_exporter, and CLI --pdf."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from pypdf import PdfReader

import cli
from app.core.enhancement import enhance_image
from app.core.pdf_exporter import export_images, export_pdf
from app.models.frame_data import FrameData
from app.utils.config import Config
from tests.synthetic import make_page, make_video


def _save_sample_frames(
    tmp_path: Path,
    count: int = 5,
    width: int = 640,
    height: int = 360,
    ext: str = "png",
    timestamps: list[float] | None = None,
) -> list[FrameData]:
    frames: list[FrameData] = []
    for i in range(count):
        img = make_page(lines=3 + (i % 6), width=width, height=height, seed=100 + i)
        img_path = tmp_path / f"src_{i:02d}.{ext}"
        cv2.imwrite(str(img_path), img)
        ts = timestamps[i] if timestamps is not None else float(i * 65 + 5)
        frames.append(FrameData(index=i, timestamp_sec=ts, image_path=str(img_path), is_selected=True))
    return frames


def _extract_drawn_image_boxes(page) -> list[tuple[float, float]]:
    """Extract ``(draw_w, draw_h)`` from ReportLab PDF ``cm`` image transform operators."""
    contents = page.get_contents().get_data().decode("latin1", errors="ignore")
    # ReportLab emits `<w> 0 0 <h> <x> <y> cm` right before drawing an image XObject.
    matches = re.findall(
        r"([0-9]+(?:\.[0-9]+)?)\s+0\s+0\s+([0-9]+(?:\.[0-9]+)?)\s+[0-9.\-]+\s+[0-9.\-]+\s+cm",
        contents,
    )
    return [(float(w), float(h)) for w, h in matches if float(w) > 10.0 and float(h) > 10.0]


@pytest.mark.parametrize("per_page", [1, 2, 4])
@pytest.mark.parametrize("page_size", ["A4", "Letter"])
def test_pdf_page_counts_and_aspect_ratios(tmp_path: Path, per_page: int, page_size: str) -> None:
    frames = _save_sample_frames(tmp_path, count=5, width=640, height=360)
    pdf_path = tmp_path / f"notes_{page_size}_{per_page}.pdf"

    res = export_pdf(frames, pdf_path, page_size=page_size, per_page=per_page)
    expected_pages = math.ceil(len(frames) / per_page)

    assert pdf_path.exists()
    assert res.page_count == expected_pages
    assert res.image_count == len(frames)

    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == expected_pages

    expected_aspect = 640.0 / 360.0
    total_embedded = 0
    for page in reader.pages:
        # Check rendered box aspect ratio in PDF stream AND embedded XObject dimensions.
        boxes = _extract_drawn_image_boxes(page)
        assert len(boxes) == len(page.images)
        for (draw_w, draw_h), pdf_img in zip(boxes, page.images):
            assert (draw_w / draw_h) == pytest.approx(expected_aspect, abs=0.01)
            pil_img = pdf_img.image
            assert pil_img.size == (640, 360)
            total_embedded += 1

        if per_page == 1:
            # Auto orientation picks landscape page for wide 16:9 screenshots.
            media = page.mediabox
            assert float(media.width) > float(media.height)

    assert total_embedded == len(frames)


def test_pdf_auto_orientation_portrait_for_tall_frame(tmp_path: Path) -> None:
    frames = _save_sample_frames(tmp_path, count=1, width=360, height=640)
    pdf_path = tmp_path / "tall.pdf"
    export_pdf(frames, pdf_path, page_size="A4", per_page=1, orientation="auto")

    reader = PdfReader(str(pdf_path))
    media = reader.pages[0].mediabox
    assert float(media.height) > float(media.width)


def test_pdf_timestamps_toggle_and_ordering(tmp_path: Path) -> None:
    # Deliberately out of chronological order: 135s, 5s, 65s
    frames = _save_sample_frames(tmp_path, count=3, timestamps=[135.0, 5.0, 65.0])

    pdf_no_ts = tmp_path / "no_ts.pdf"
    pdf_with_ts = tmp_path / "with_ts.pdf"
    pdf_custom_order = tmp_path / "custom_order.pdf"

    export_pdf(frames, pdf_no_ts, per_page=1, include_timestamps=False)
    export_pdf(frames, pdf_with_ts, per_page=1, include_timestamps=True)
    export_pdf(frames, pdf_custom_order, per_page=1, include_timestamps=True, preserve_order=True)

    r_no = PdfReader(str(pdf_no_ts))
    r_yes = PdfReader(str(pdf_with_ts))
    r_custom = PdfReader(str(pdf_custom_order))

    assert all(page.extract_text().strip() == "" for page in r_no.pages)
    assert [p.extract_text().strip() for p in r_yes.pages] == [
        "00:00:05",
        "00:01:05",
        "00:02:15",
    ]
    assert [p.extract_text().strip() for p in r_custom.pages] == [
        "00:02:15",
        "00:00:05",
        "00:01:05",
    ]


def test_pdf_jpeg_passthrough_without_recompression_and_many_images(tmp_path: Path) -> None:
    frames = _save_sample_frames(tmp_path, count=25, ext="jpg")
    pdf_path = tmp_path / "many.pdf"
    res = export_pdf(frames, pdf_path, per_page=4, include_timestamps=True)

    assert res.page_count == 7
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 7

    # Check embedded XObject uses DCTDecode (raw JPEG stream preserved, not re-encoded).
    xobjects = reader.pages[0]["/Resources"]["/XObject"].get_object()
    first_xobj = next(iter(xobjects.values())).get_object()
    filt = first_xobj["/Filter"]
    filters = [str(f) for f in filt] if isinstance(filt, list) else [str(filt)]
    assert "/DCTDecode" in filters


def test_export_images_naming_counts_and_pixel_identity(tmp_path: Path) -> None:
    frames = _save_sample_frames(tmp_path, count=3, timestamps=[135.0, 5.0, 65.0])
    out_dir = tmp_path / "exported_imgs"

    exported = export_images(frames, out_dir, naming="001_00-02-15.png", config=Config(enhance=False))
    assert len(exported) == 3
    assert [p.name for p in exported] == [
        "001_00-00-05.png",
        "002_00-01-05.png",
        "003_00-02-15.png",
    ]

    # Chronologically first exported file corresponds to frame index=1 (timestamp 5.0).
    src_img = cv2.imread(frames[1].image_path)
    dst_img = cv2.imread(str(exported[0]))
    assert np.array_equal(src_img, dst_img)


def test_enhancement_off_is_pixel_identical_and_on_modifies(tmp_path: Path) -> None:
    src = make_page(lines=7, seed=101)
    # Add slightly softer shading so CLAHE + sharpening produces a measurable change.
    shaded = np.clip(src.astype(np.float32) * 0.85 + 15.0, 0, 255).astype(np.uint8)

    off_out = enhance_image(shaded, Config(enhance=False, perspective_correction=False))
    assert np.array_equal(off_out, shaded)

    on_out = enhance_image(shaded, Config(enhance=True, perspective_correction=False))
    assert on_out.shape == shaded.shape
    assert not np.array_equal(on_out, shaded)

    # Perspective correction flag is independent and never auto-crops when no quad is present.
    persp_out = enhance_image(shaded, Config(enhance=False, perspective_correction=True))
    assert persp_out.shape == shaded.shape


def test_cli_video_to_pdf_end_to_end(tmp_path: Path) -> None:
    vid = tmp_path / "lecture_b.mp4"
    make_video(vid, scenario="b")
    out_dir = tmp_path / "cli_pdf_out"
    pdf_path = out_dir / "lecture_notes.pdf"

    exit_code = cli.main(
        [
            str(vid),
            "--out",
            str(out_dir),
            "--interval",
            "1.0",
            "--no-mediapipe",
            "--pdf",
            str(pdf_path),
            "--per-page",
            "1",
            "--timestamps",
        ]
    )
    assert exit_code == 0
    assert pdf_path.exists()

    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 2

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["pdf"]["page_count"] == 2
    assert report["pdf"]["image_count"] == 2
