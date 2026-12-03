# LectureNotes AI

A local Windows desktop application that converts lecture videos into a PDF of the clearest, non-redundant **original screenshots** of the instructor's handwritten or projected notes (never converted to text).

## Requirements

- **Python:** 3.11+ (core Milestone 0 modules also run on Python 3.10+)
- **OS:** Windows 10/11
- **FFmpeg:** Optional/system binary on `PATH` for extended video/audio container support where needed
- **Optional Python packages:** `yt-dlp`, `mediapipe`

## Setup (Virtual Environment)

From the project root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script activation, run for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Running the Desktop App

With the virtual environment activated:

```powershell
python main.py
```

## Running Tests

With the virtual environment activated:

```powershell
pytest
```

## Project Structure

```text
.
├── app/
│   ├── core/        # Core video analysis & PDF export (no PySide6 imports)
│   ├── models/      # Data models (FrameData)
│   ├── ui/          # PySide6 desktop UI screens
│   ├── utils/       # Configuration & file helpers
│   └── workers/     # Background processing workers
├── tests/           # Synthetic video generators & pytest suite
├── requirements.txt
└── README.md
```

## Obstruction Detection & Known Limitations

`app/core/visibility_detector.py` combines YCrCb and HSV skin-tone segmentation with morphological cleanup and connected-component filtering, optionally refined via MediaPipe Hands landmark convex hulls when `mediapipe` is installed. Obstruction severity is weighted by overlap with active writing row bands so objects in blank margins are penalized less than obstructions over notes.

Known limitations of this local heuristic:
- **Gloves & non-skin objects:** Opaque gloves, dark sleeves, rulers, or pens/markers outside the skin-tone range are not detected by skin segmentation (MediaPipe Hands may still detect gloved hands if finger geometry is visible, though confidence can drop).
- **Skin tone & lighting variation:** Very harsh warm/cool lighting, deep shadows, overexposure, or skin tones outside the default `YCrCb`/`HSV` bounds can under- or over-segment. These thresholds can be adjusted in `app/utils/config.py`.
- **Skin-colored backgrounds & props:** Warm wooden desks, beige/tan paper, kraft notebooks, or orange/peach sticky notes can trigger false-positive skin masks.
- **Horizontal row-band approximation:** Single-frame content weighting marks full horizontal row bands that contain visible ink, so an obstruction sitting in a wide empty horizontal margin *next to* short lines of text may still receive partial content weighting.

## Duplicate & Overlap Detection Notes

`app/core/duplicate_detector.py` uses a 4-stage pipeline:
1. **Fast check:** 64-bit DCT perceptual hash (`phash_identical_distance`) + grayscale SSIM (`ssim_near_identical`).
2. **Alignment:** ORB keypoints (masked to exclude detected obstructions) + Lowe ratio test + RANSAC homography (`min_inliers`, `min_inlier_ratio`, and non-degeneracy checks for determinant, anisotropy, perspective, and corner orientation).
3. **Bidirectional ink coverage:** Adaptive-thresholded ink masks (denoised by component area and excluding dilated obstruction masks) are warped in both directions and dilated by `ink_align_dilate_kernel` (~5 px) to tolerate slight alignment residual. Any ink in frame B outside frame A's warped field of view is uncovered and counts directly as new content in `new_ratio(B vs A)` (and symmetrically for A outside B).
4. **Decision:** Checks `IDENTICAL` (both `< new_content_threshold`), `DISTINCT_OVERLAP` (both `>= new_content_threshold`), `B_SUPERSEDES_A` / `A_SUPERSEDES_B` (`>= new_content_threshold` in one direction and `>= supersede_coverage` in the other), and `DIFFERENT` when alignment fails or overlap falls below `min_overlap_coverage`.

Observed marginal cases & mitigations:
- **Totally different pages with similar typography/layout:** On synthetic pages sharing identical font style and numbered prefixes (`1.`, `2.`, ...), ORB + RANSAC can find ~60 accidental glyph inliers (`inlier_ratio ~ 0.15`). Requiring `min_inlier_ratio = 0.25` and `min_overlap_coverage = 0.20` prevents false alignment from misclassifying distinct pages as `DISTINCT_OVERLAP`.
- **Mutual edits with high overlap:** When both A and B add 8–15% unique content (so `coverage` is ~85–92%), evaluating `both >= new_content_threshold -> DISTINCT_OVERLAP` before supersession ensures neither side's unique notes are dropped.

## Screenshot Selection & CLI Usage

`app/core/screenshot_selector.py` streams frames incrementally, filters out blurry/poorly-exposed/obstructed frames (with a `low_confidence` fallback if a long segment of `>= fallback_min_segment_sec` has zero usable frames), groups consecutive similar frames, prefers the latest complete frame when content grows within a group, and deduplicates group winners against a **sliding window of the last `dedup_window_size` (default `20`) kept screenshots** to bound comparison time while catching returns to recent earlier pages (`A -> B -> A`).

Run from the command line:

```powershell
python cli.py path\to\lecture.mp4 --out .\out --interval 1.0 --pdf .\out\notes.pdf
```

This writes full-resolution selected screenshots, `report.json`, and optionally a PDF into `.\out` (supports `--page-size A4|Letter`, `--per-page 1|2|4`, `--timestamps`, and `--enhance`).

## PDF Export & Optional Enhancement

- `app/core/pdf_exporter.py` generates A4/Letter PDFs (`1`, `2`, or `4` screenshots per page) preserving original aspect ratios, centering within margins, using automatic page orientation, and embedding `HH:MM:SS` captions below images without overlapping them.
- JPEG screenshots are passed directly to ReportLab without re-compression when enhancement is disabled, and frames are processed sequentially to keep memory flat.
- `app/core/enhancement.py` is **OFF by default** (`enhance=False`, `perspective_correction=False`). When enabled, `enhance=True` applies gentle CLAHE on luminance (`L` in LAB) and mild unsharp-mask sharpening. `perspective_correction=True` is an independent flag that warps a detected 4-corner page contour onto the full canvas without auto-cropping; note that **enabling perspective correction may alter framing** if a strong background quadrilateral is detected.
