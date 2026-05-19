from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ultralytics import YOLO


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    cls_id: int
    label: str
    confidence: float


class ObjectDetector:
    def __init__(self, model_name: str, confidence: float) -> None:
        self.model = YOLO(model_name)
        self.confidence = confidence

    def detect(self, frame_bgr) -> List[Detection]:
        results = self.model.predict(frame_bgr, conf=self.confidence, verbose=False)
        detections: List[Detection] = []

        if not results:
            return detections

        result = results[0]
        names = result.names
        boxes = result.boxes

        if boxes is None:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

            detections.append(
                Detection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    cls_id=cls_id,
                    label=label,
                    confidence=conf,
                )
            )

        return detections
