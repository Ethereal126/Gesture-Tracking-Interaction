from __future__ import annotations

import cv2

from src.config import AppConfig
from src.event_logger import EventLogger
from src.hand_tracker import HandTracker
from src.interaction_engine import InteractionEngine
from src.object_detector import ObjectDetector
from src.visualizer import Visualizer


def main() -> None:
    cfg = AppConfig()

    cap = cv2.VideoCapture(cfg.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)

    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Please check camera connection and index.")

    hand_tracker = HandTracker(
        max_num_hands=cfg.hand_max_num,
        detection_confidence=cfg.hand_detection_confidence,
        tracking_confidence=cfg.hand_tracking_confidence,
        effect_distance_px=cfg.thumb_index_effect_distance_px,
    )
    object_detector = ObjectDetector(model_name=cfg.yolo_model, confidence=cfg.yolo_confidence)
    interaction_engine = InteractionEngine(
        hold_seconds=cfg.selection_hold_seconds,
        target_match_iou_threshold=cfg.target_match_iou_threshold,
    )
    visualizer = Visualizer(max_trail_points=cfg.max_trail_points, trail_lifetime_seconds=cfg.trail_lifetime_seconds)
    event_logger = EventLogger(output_path="logs/events.csv")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            hand_result = hand_tracker.process(frame)
            detections = object_detector.detect(frame)
            interaction = interaction_engine.update(hand_result.fingertip, detections)
            if interaction.selection_triggered and interaction.hover_detection:
                event_logger.log_event(target=interaction.hover_detection.label, behavior="select")

            visualizer.update_trail(hand_result.fingertip)

            visualizer.draw(frame, hand_result, interaction)
            cv2.imshow(cfg.window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    finally:
        event_logger.close()
        hand_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
