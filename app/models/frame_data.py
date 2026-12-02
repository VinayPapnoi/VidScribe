"""Frame metadata model for extracted video frames."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FrameData:
    """Represents a sampled video frame and its analysis metadata."""

    index: int
    timestamp_sec: float
    image_path: str
    quality_score: float = 0.0
    sharpness: float = 0.0
    obstruction_ratio: float = 0.0
    phash: Optional[str] = None
    is_selected: bool = False
    group_id: Optional[int] = None
    notes: str = ""
