from dataclasses import dataclass


@dataclass
class AppConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    max_trail_points: int = 40
    trail_lifetime_seconds: float = 1.1

    # Hand tracking
    hand_max_num: int = 1
    hand_detection_confidence: float = 0.6
    hand_tracking_confidence: float = 0.6

    # YOLO detection
    yolo_model: str = "yolov8n.pt"
    yolo_confidence: float = 0.45

    # Interaction
    selection_hold_seconds: float = 0.8
    target_match_iou_threshold: float = 0.35
    thumb_index_effect_distance_px: float = 120.0
    window_name: str = "Gesture Tracking Interaction"
