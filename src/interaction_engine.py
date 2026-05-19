from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .object_detector import Detection
from .utils import bbox_iou, point_in_bbox


@dataclass
class InteractionState:
    hover_detection: Optional[Detection]
    active_detection: Optional[Detection]
    hold_progress: float
    event_text: Optional[str]
    selection_triggered: bool


class InteractionEngine:
    def __init__(self, hold_seconds: float, target_match_iou_threshold: float) -> None:
        self.hold_seconds = hold_seconds
        self.target_match_iou_threshold = target_match_iou_threshold

        self.current_hover: Optional[Detection] = None
        self.hover_start_time: Optional[float] = None
        self.active_detection: Optional[Detection] = None
        self.event_log: List[Tuple[float, str, str]] = []

    def update(self, fingertip: Optional[Tuple[int, int]], detections: List[Detection]) -> InteractionState:
        now = time.time()
        event_text: Optional[str] = None

        if fingertip is None:
            self.current_hover = None
            self.hover_start_time = None
            self.active_detection = None
            return InteractionState(None, None, 0.0, None, False)

        hovered = self._find_hovered_detection(fingertip, detections)

        if hovered is None:
            self.current_hover = None
            self.hover_start_time = None
            self.active_detection = None
            return InteractionState(None, None, 0.0, None, False)

        if self._is_same_target(self.current_hover, hovered):
            hold_time = now - (self.hover_start_time or now)
        else:
            self.current_hover = hovered
            self.hover_start_time = now
            hold_time = 0.0

        hold_progress = min(hold_time / self.hold_seconds, 1.0) if self.hold_seconds > 0 else 1.0
        selection_triggered = False

        if hold_time >= self.hold_seconds:
            if self.active_detection is None:
                event_text = f"SELECT {hovered.label}"
                selection_triggered = True
                self._append_event(now, hovered.label, "select")
            self.active_detection = hovered
        else:
            self.active_detection = None

        return InteractionState(hovered, self.active_detection, hold_progress, event_text, selection_triggered)

    def _find_hovered_detection(self, fingertip: Tuple[int, int], detections: List[Detection]) -> Optional[Detection]:
        candidates = [d for d in detections if point_in_bbox(fingertip, d.bbox)]
        if not candidates:
            return None
        candidates.sort(key=lambda d: d.confidence, reverse=True)
        return candidates[0]

    def _is_same_target(self, old: Optional[Detection], new: Detection) -> bool:
        if old is None:
            return False
        if old.cls_id != new.cls_id:
            return False
        return bbox_iou(old.bbox, new.bbox) >= self.target_match_iou_threshold

    def _append_event(self, ts: float, label: str, behavior: str) -> None:
        if self.event_log and ts - self.event_log[-1][0] < 0.4 and self.event_log[-1][1] == label:
            return
        self.event_log.append((ts, label, behavior))
        if len(self.event_log) > 8:
            self.event_log.pop(0)
