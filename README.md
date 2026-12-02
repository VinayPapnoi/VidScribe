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
