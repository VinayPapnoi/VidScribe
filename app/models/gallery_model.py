"""Testable state model for screenshot review, reordering, removal, and undo."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from app.models.frame_data import FrameData


@dataclass(frozen=True)
class _UndoSnapshot:
    """Immutable snapshot of gallery selection order and frame states."""

    selected_order: Tuple[int, ...]
    frames_state: Tuple[Tuple[int, FrameData], ...]


def format_removal_reason(notes: str) -> str:
    """Format a frame's internal ``notes`` code into a human-readable reason."""
    raw = (notes or "").strip()
    if not raw:
        return "rejected"
    if raw.startswith("duplicate_of="):
        target = raw.split("=", 1)[1]
        return f"duplicate of #{target}"
    if raw.startswith("superseded_by="):
        target = raw.split("=", 1)[1]
        return f"superseded by #{target}"
    if raw == "removed_by_user":
        return "removed by user"
    if raw == "bad_exposure":
        return "bad exposure / contrast"
    if raw == "empty_content":
        return "empty / low content"
    return raw


class GalleryModel:
    """Holds reviewed screenshot state, custom ordering, removal/restore, and undo."""

    def __init__(self, frames: Optional[Sequence[FrameData]] = None) -> None:
        self._frames_by_id: Dict[int, FrameData] = {}
        self._selected_order: List[int] = []
        self._undo_stack: List[_UndoSnapshot] = []

        if frames:
            self.load_frames(frames)

    def load_frames(self, frames: Sequence[FrameData]) -> None:
        """Initialize model state from a sequence of ``FrameData`` records."""
        self._frames_by_id = {f.index: replace(f) for f in frames}
        selected = sorted(
            (f for f in self._frames_by_id.values() if f.is_selected),
            key=lambda item: (item.timestamp_sec, item.index),
        )
        self._selected_order = [f.index for f in selected]
        self._undo_stack.clear()

    @property
    def selected_frames(self) -> List[FrameData]:
        """Return currently selected frames in their custom display order."""
        return [self._frames_by_id[idx] for idx in self._selected_order]

    @property
    def removed_frames(self) -> List[FrameData]:
        """Return all non-selected (removed or algorithm-rejected) frames chronologically."""
        return sorted(
            (f for f in self._frames_by_id.values() if not f.is_selected),
            key=lambda item: (item.timestamp_sec, item.index),
        )

    @property
    def all_frames(self) -> List[FrameData]:
        """Return all frames sorted chronologically."""
        return sorted(
            self._frames_by_id.values(),
            key=lambda item: (item.timestamp_sec, item.index),
        )

    @property
    def can_undo(self) -> bool:
        """Return True when at least one undoable action is on the stack."""
        return len(self._undo_stack) > 0

    def get_frame(self, frame_index: int) -> FrameData:
        """Return ``FrameData`` by ``frame_index``, raising ``KeyError`` if missing."""
        return self._frames_by_id[frame_index]

    def _push_undo(self) -> None:
        snapshot = _UndoSnapshot(
            selected_order=tuple(self._selected_order),
            frames_state=tuple((k, replace(v)) for k, v in self._frames_by_id.items()),
        )
        self._undo_stack.append(snapshot)

    def _insert_chronologically(self, frame: FrameData) -> None:
        """Insert ``frame.index`` into ``_selected_order`` by ``timestamp_sec``."""
        insert_pos = len(self._selected_order)
        for pos, existing_id in enumerate(self._selected_order):
            existing = self._frames_by_id[existing_id]
            if (existing.timestamp_sec, existing.index) > (frame.timestamp_sec, frame.index):
                insert_pos = pos
                break
        self._selected_order.insert(insert_pos, frame.index)

    def remove(self, frame_index: int) -> FrameData:
        """Move a selected screenshot to the removed state without deleting its file."""
        if frame_index not in self._selected_order:
            raise KeyError(f"Frame index {frame_index} is not currently selected")

        self._push_undo()
        frame = self._frames_by_id[frame_index]
        frame.is_selected = False
        frame.notes = "removed_by_user"
        self._selected_order.remove(frame_index)
        return frame

    def restore(
        self,
        frame_index: int,
        image_path: Optional[str] = None,
    ) -> FrameData:
        """Restore a removed or algorithm-rejected frame back into the gallery."""
        if frame_index not in self._frames_by_id:
            raise KeyError(f"Unknown frame index {frame_index}")
        frame = self._frames_by_id[frame_index]
        if frame.is_selected:
            return frame

        self._push_undo()
        if image_path is not None:
            frame.image_path = image_path
        frame.is_selected = True
        frame.notes = "restored"
        self._insert_chronologically(frame)
        return frame

    def reorder(self, new_order_indices: Sequence[int]) -> None:
        """Apply a custom display ordering (must match the selected frame indices)."""
        new_list = list(new_order_indices)
        if len(new_list) != len(self._selected_order) or set(new_list) != set(self._selected_order):
            raise ValueError("new_order_indices must be a permutation of currently selected indices")
        if new_list == self._selected_order:
            return

        self._push_undo()
        self._selected_order = new_list

    def move_left(self, frame_index: int) -> bool:
        """Move ``frame_index`` one slot earlier in the custom order."""
        if frame_index not in self._selected_order:
            return False
        pos = self._selected_order.index(frame_index)
        if pos <= 0:
            return False
        self._push_undo()
        self._selected_order[pos - 1], self._selected_order[pos] = (
            self._selected_order[pos],
            self._selected_order[pos - 1],
        )
        return True

    def move_right(self, frame_index: int) -> bool:
        """Move ``frame_index`` one slot later in the custom order."""
        if frame_index not in self._selected_order:
            return False
        pos = self._selected_order.index(frame_index)
        if pos >= len(self._selected_order) - 1:
            return False
        self._push_undo()
        self._selected_order[pos + 1], self._selected_order[pos] = (
            self._selected_order[pos],
            self._selected_order[pos + 1],
        )
        return True

    def add_manual_frame(self, frame: FrameData) -> FrameData:
        """Insert a manually captured screenshot at its chronological position."""
        self._push_undo()
        assigned_index = frame.index
        if assigned_index in self._frames_by_id or assigned_index < 0:
            max_idx = max(self._frames_by_id.keys(), default=-1)
            assigned_index = max_idx + 1

        inserted = replace(
            frame,
            index=assigned_index,
            is_selected=True,
            notes=frame.notes or "manual_add",
        )
        self._frames_by_id[assigned_index] = inserted
        self._insert_chronologically(inserted)
        return inserted

    def undo(self) -> bool:
        """Undo the most recent remove, restore, reorder, or manual-add operation."""
        if not self._undo_stack:
            return False
        snapshot = self._undo_stack.pop()
        self._frames_by_id = {k: replace(v) for k, v in snapshot.frames_state}
        self._selected_order = list(snapshot.selected_order)
        return True
