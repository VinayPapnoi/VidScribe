"""PDF and folder image export for selected lecture note screenshots."""

from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
from PIL import Image
from reportlab.lib.pagesizes import A4, landscape, letter, portrait
from reportlab.pdfgen import canvas

from app.core.enhancement import enhance_image
from app.models.frame_data import FrameData
from app.utils.config import Config

FrameInput = Union[FrameData, str, Path]


@dataclass(frozen=True)
class PdfExportResult:
    """Metadata describing a completed PDF export."""

    output_path: Path
    page_count: int
    image_count: int

    def __fspath__(self) -> str:
        return str(self.output_path)


@dataclass(frozen=True)
class _ExportItem:
    """Normalized internal frame entry for export ordering and rendering."""

    image_path: Path
    timestamp_sec: float
    index: int


def format_timestamp_hms(seconds: float, sep: str = ":") -> str:
    """Format ``seconds`` as ``HH:MM:SS`` (or custom separator for filenames)."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}{sep}{minutes:02d}{sep}{secs:02d}"


def _normalize_items(
    frames: Sequence[FrameInput],
    preserve_order: bool = False,
    custom_order: Optional[Sequence[int]] = None,
) -> List[_ExportItem]:
    """Validate and order input frames chronologically or by caller order."""
    if not frames:
        raise ValueError("frames must not be empty")

    raw_items: List[_ExportItem] = []
    for pos, item in enumerate(frames):
        if isinstance(item, FrameData):
            if not item.image_path:
                raise ValueError(f"FrameData index={item.index} has an empty image_path")
            path = Path(item.image_path)
            ts = float(item.timestamp_sec)
            idx = int(item.index)
        else:
            path = Path(item)
            ts = 0.0
            idx = pos

        if not path.is_file():
            raise FileNotFoundError(f"Screenshot image not found: {path}")
        raw_items.append(_ExportItem(image_path=path, timestamp_sec=ts, index=idx))

    if custom_order is not None:
        by_frame_index = {item.index: item for item in raw_items}
        if len(by_frame_index) == len(raw_items) and all(k in by_frame_index for k in custom_order):
            return [by_frame_index[k] for k in custom_order]
        return [raw_items[pos] for pos in custom_order]

    if preserve_order:
        return raw_items

    return sorted(raw_items, key=lambda item: (item.timestamp_sec, item.index))


def _resolve_base_pagesize(page_size: str) -> Tuple[float, float]:
    """Return ReportLab base page size tuple for ``'A4'`` or ``'Letter'``."""
    key = page_size.strip().lower()
    if key == "a4":
        return A4
    if key == "letter":
        return letter
    raise ValueError(f"Unsupported page_size '{page_size}'. Expected 'A4' or 'Letter'.")


def _read_image_dimensions(path: Path) -> Tuple[int, int]:
    """Read ``(width, height)`` lazily from image headers without decoding pixels."""
    with Image.open(path) as img:
        return img.size


def _choose_page_geometry(
    page_items: Sequence[_ExportItem],
    base_size: Tuple[float, float],
    per_page: int,
    orientation: str,
) -> Tuple[Tuple[float, float], int, int]:
    """Determine ``(page_dims, cols, rows)`` for a page of 1, 2, or 4 screenshots."""
    orient = orientation.strip().lower()
    if orient not in ("auto", "portrait", "landscape"):
        raise ValueError(
            f"Unsupported orientation '{orientation}'. Expected 'auto', 'portrait', or 'landscape'."
        )

    if per_page == 1:
        w, h = _read_image_dimensions(page_items[0].image_path)
        use_landscape = (w > h) if orient == "auto" else (orient == "landscape")
        dims = landscape(base_size) if use_landscape else portrait(base_size)
        return dims, 1, 1

    if per_page == 2:
        use_landscape = False if orient == "auto" else (orient == "landscape")
        if use_landscape:
            return landscape(base_size), 2, 1
        return portrait(base_size), 1, 2

    if per_page == 4:
        if orient == "auto":
            wide_count = sum(
                1 for item in page_items if _read_image_dimensions(item.image_path)[0] > _read_image_dimensions(item.image_path)[1]
            )
            use_landscape = wide_count >= math.ceil(len(page_items) / 2.0)
        else:
            use_landscape = orient == "landscape"
        dims = landscape(base_size) if use_landscape else portrait(base_size)
        return dims, 2, 2

    raise ValueError(f"Unsupported per_page={per_page}. Expected 1, 2, or 4.")


def _prepare_render_path(
    item: _ExportItem,
    slot_idx: int,
    temp_dir: Optional[Path],
    config: Config,
) -> Tuple[Path, int, int]:
    """Return ``(image_path_to_embed, width, height)``, applying enhancement if enabled."""
    if not config.enhance and not config.perspective_correction:
        w, h = _read_image_dimensions(item.image_path)
        return item.image_path, w, h

    if temp_dir is None:
        raise RuntimeError("temp_dir required when enhancement is enabled")

    bgr = cv2.imread(str(item.image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image for enhancement: {item.image_path}")
    enhanced = enhance_image(bgr, config)
    h, w = enhanced.shape[:2]

    src_ext = item.image_path.suffix.lower()
    if src_ext in (".jpg", ".jpeg"):
        out_path = temp_dir / f"enh_{slot_idx:05d}.jpg"
        ok = cv2.imwrite(
            str(out_path),
            enhanced,
            [cv2.IMWRITE_JPEG_QUALITY, int(config.jpeg_quality)],
        )
    else:
        out_path = temp_dir / f"enh_{slot_idx:05d}.png"
        ok = cv2.imwrite(str(out_path), enhanced)

    if not ok:
        raise RuntimeError(f"Failed to write temporary enhanced image: {out_path}")
    return out_path, w, h


def export_pdf(
    frames: Sequence[FrameInput],
    output_path: Union[str, Path],
    page_size: str = "A4",
    per_page: int = 1,
    include_timestamps: bool = False,
    orientation: str = "auto",
    config: Optional[Config] = None,
    preserve_order: bool = False,
    custom_order: Optional[Sequence[int]] = None,
) -> PdfExportResult:
    """Export selected screenshots to a multi-page PDF with preserved aspect ratios.

    Screenshots are read and drawn one by one (without holding all decoded images
    in memory). When enhancement is disabled, original files are passed directly to
    ReportLab, avoiding JPEG re-compression.
    """
    cfg = config or Config()
    items = _normalize_items(frames, preserve_order=preserve_order, custom_order=custom_order)
    base_size = _resolve_base_pagesize(page_size)
    if per_page not in (1, 2, 4):
        raise ValueError(f"Unsupported per_page={per_page}. Expected 1, 2, or 4.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    needs_temp = cfg.enhance or cfg.perspective_correction
    margin = cfg.pdf_margin_pt
    gap = cfg.pdf_slot_gap_pt
    caption_h = cfg.pdf_caption_height_pt if include_timestamps else 0.0

    page_count = 0
    global_idx = 0

    with tempfile.TemporaryDirectory(prefix="notes_pdf_") as tmp_str:
        tmp_dir = Path(tmp_str) if needs_temp else None
        pdf_canvas = canvas.Canvas(str(out_path))

        for start in range(0, len(items), per_page):
            page_items = items[start : start + per_page]
            page_dims, cols, rows = _choose_page_geometry(
                page_items,
                base_size=base_size,
                per_page=per_page,
                orientation=orientation,
            )
            page_w, page_h = page_dims
            pdf_canvas.setPageSize((page_w, page_h))

            usable_w = max(1.0, page_w - 2.0 * margin - gap * (cols - 1))
            usable_h = max(1.0, page_h - 2.0 * margin - gap * (rows - 1))
            slot_w = usable_w / float(cols)
            slot_h = usable_h / float(rows)

            for slot_pos, item in enumerate(page_items):
                col = slot_pos % cols
                row = slot_pos // cols

                slot_x = margin + col * (slot_w + gap)
                # ReportLab origin is bottom-left; row 0 sits at the top.
                slot_y = page_h - margin - (row + 1) * slot_h - row * gap

                render_path, img_w, img_h = _prepare_render_path(
                    item,
                    global_idx,
                    tmp_dir,
                    cfg,
                )
                global_idx += 1

                img_box_h = max(1.0, slot_h - caption_h)
                img_box_y = slot_y + caption_h
                scale = min(slot_w / float(img_w), img_box_h / float(img_h))
                draw_w = float(img_w) * scale
                draw_h = float(img_h) * scale
                draw_x = slot_x + (slot_w - draw_w) * 0.5
                draw_y = img_box_y + (img_box_h - draw_h) * 0.5

                pdf_canvas.drawImage(
                    str(render_path),
                    draw_x,
                    draw_y,
                    width=draw_w,
                    height=draw_h,
                    preserveAspectRatio=True,
                )

                if include_timestamps:
                    caption = format_timestamp_hms(item.timestamp_sec, sep=":")
                    pdf_canvas.setFont(cfg.pdf_caption_font_name, cfg.pdf_caption_font_size)
                    text_y = slot_y + max(2.0, (caption_h - float(cfg.pdf_caption_font_size)) * 0.5)
                    pdf_canvas.drawCentredString(slot_x + slot_w * 0.5, text_y, caption)

            pdf_canvas.showPage()
            page_count += 1

        pdf_canvas.save()

    return PdfExportResult(
        output_path=out_path,
        page_count=page_count,
        image_count=len(items),
    )


def _format_export_filename(
    seq_one_based: int,
    item: _ExportItem,
    naming: str,
) -> str:
    """Format an output screenshot filename from ``naming`` template or example pattern."""
    ts_dash = format_timestamp_hms(item.timestamp_sec, sep="-")
    src_ext = item.image_path.suffix.lstrip(".") or "png"

    if "{" in naming and "}" in naming:
        return naming.format(
            seq=seq_one_based,
            index=seq_one_based,
            frame_index=item.index,
            timestamp=ts_dash,
            ext=src_ext,
        )

    target_ext = Path(naming).suffix or f".{src_ext}"
    return f"{seq_one_based:03d}_{ts_dash}{target_ext}"


def export_images(
    frames: Sequence[FrameInput],
    folder: Union[str, Path],
    naming: str = "001_00-02-15.png",
    config: Optional[Config] = None,
    preserve_order: bool = False,
    custom_order: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Export selected screenshots to ``folder`` with formatted filenames.

    When enhancement is disabled and the target extension matches the source file,
    the original file is copied byte-for-byte without re-compression.
    """
    cfg = config or Config()
    items = _normalize_items(frames, preserve_order=preserve_order, custom_order=custom_order)
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: List[Path] = []
    needs_enhance = cfg.enhance or cfg.perspective_correction

    for seq, item in enumerate(items, start=1):
        filename = _format_export_filename(seq, item, naming)
        dst_path = out_dir / filename
        src_ext = item.image_path.suffix.lower()
        dst_ext = dst_path.suffix.lower()

        if not needs_enhance and src_ext == dst_ext:
            shutil.copy2(item.image_path, dst_path)
        else:
            bgr = cv2.imread(str(item.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read screenshot: {item.image_path}")
            out_img = enhance_image(bgr, cfg) if needs_enhance else bgr
            if dst_ext in (".jpg", ".jpeg"):
                ok = cv2.imwrite(
                    str(dst_path),
                    out_img,
                    [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpeg_quality)],
                )
            else:
                ok = cv2.imwrite(str(dst_path), out_img)
            if not ok:
                raise RuntimeError(f"Failed to write exported image: {dst_path}")

        exported.append(dst_path)

    return exported
