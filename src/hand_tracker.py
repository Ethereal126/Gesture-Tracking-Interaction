from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from typing import Optional, Tuple

import cv2
import mediapipe as mp

from .utils import clamp


@dataclass
class HandResult:
    fingertip: Optional[Tuple[int, int]]
    thumbtip: Optional[Tuple[int, int]]
    has_hand: bool
    thumb_index_distance: Optional[float]
    chaos_active: bool


class HandTracker:
    def __init__(
        self,
        max_num_hands: int,
        detection_confidence: float,
        tracking_confidence: float,
        effect_distance_px: float,
    ) -> None:
        # Try multiple known import paths for different mediapipe package layouts.
        try:
            mp_solutions = mp.solutions
        except AttributeError:
            mp_solutions = None

            for module_name in ("mediapipe.solutions", "mediapipe.python.solutions"):
                try:
                    mp_solutions = importlib.import_module(module_name)
                    break
                except ModuleNotFoundError:
                    continue

            if mp_solutions is None:
                raise RuntimeError(
                    "Cannot find MediaPipe solutions API. Please install the official package, "
                    "for example: pip install mediapipe==0.10.14"
                )

        self._mp_hands = mp_solutions.hands
        self._mp_drawing = mp_solutions.drawing_utils
        self._mp_drawing_styles = mp_solutions.drawing_styles
        self._effect_distance_px = effect_distance_px
        self._hands = self._mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def process(self, frame_bgr) -> HandResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)

        if not result.multi_hand_landmarks:
            return HandResult(
                fingertip=None,
                thumbtip=None,
                has_hand=False,
                thumb_index_distance=None,
                chaos_active=False,
            )

        hand_landmarks = result.multi_hand_landmarks[0]
        h, w, _ = frame_bgr.shape

        self._mp_drawing.draw_landmarks(
            frame_bgr,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            self._mp_drawing_styles.get_default_hand_landmarks_style(),
            self._mp_drawing_styles.get_default_hand_connections_style(),
        )

        index_tip = hand_landmarks.landmark[self._mp_hands.HandLandmark.INDEX_FINGER_TIP]
        thumb_tip = hand_landmarks.landmark[self._mp_hands.HandLandmark.THUMB_TIP]
        wrist = hand_landmarks.landmark[self._mp_hands.HandLandmark.WRIST]

        middle_tip = hand_landmarks.landmark[self._mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        middle_pip = hand_landmarks.landmark[self._mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
        ring_tip = hand_landmarks.landmark[self._mp_hands.HandLandmark.RING_FINGER_TIP]
        ring_pip = hand_landmarks.landmark[self._mp_hands.HandLandmark.RING_FINGER_PIP]
        pinky_tip = hand_landmarks.landmark[self._mp_hands.HandLandmark.PINKY_TIP]
        pinky_pip = hand_landmarks.landmark[self._mp_hands.HandLandmark.PINKY_PIP]
        index_mcp = hand_landmarks.landmark[self._mp_hands.HandLandmark.INDEX_FINGER_MCP]
        middle_mcp = hand_landmarks.landmark[self._mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        ring_mcp = hand_landmarks.landmark[self._mp_hands.HandLandmark.RING_FINGER_MCP]
        pinky_mcp = hand_landmarks.landmark[self._mp_hands.HandLandmark.PINKY_MCP]

        x = clamp(int(index_tip.x * w), 0, w - 1)
        y = clamp(int(index_tip.y * h), 0, h - 1)
        thumb_x = clamp(int(thumb_tip.x * w), 0, w - 1)
        thumb_y = clamp(int(thumb_tip.y * h), 0, h - 1)

        distance = math.hypot(float(x - thumb_x), float(y - thumb_y))
        wrist_x = wrist.x * w
        wrist_y = wrist.y * h

        index_extended = self._is_extended(wrist_x, wrist_y, index_tip, hand_landmarks.landmark[self._mp_hands.HandLandmark.INDEX_FINGER_PIP], w, h)
        thumb_extended = self._is_thumb_extended(
            wrist_x,
            wrist_y,
            hand_landmarks.landmark[self._mp_hands.HandLandmark.THUMB_CMC],
            hand_landmarks.landmark[self._mp_hands.HandLandmark.THUMB_MCP],
            hand_landmarks.landmark[self._mp_hands.HandLandmark.THUMB_IP],
            thumb_tip,
            index_mcp,
            middle_mcp,
            ring_mcp,
            pinky_mcp,
            w,
            h,
        )

        middle_folded = self._is_folded(wrist_x, wrist_y, middle_tip, middle_pip, w, h)
        ring_folded = self._is_folded(wrist_x, wrist_y, ring_tip, ring_pip, w, h)
        pinky_folded = self._is_folded(wrist_x, wrist_y, pinky_tip, pinky_pip, w, h)

        chaos_active = (
            distance >= self._effect_distance_px
            and thumb_extended
            and index_extended
            and middle_folded
            and ring_folded
            and pinky_folded
        )

        cv2.circle(frame_bgr, (x, y), 6, (0, 255, 255), -1)
        cv2.circle(frame_bgr, (thumb_x, thumb_y), 6, (255, 200, 60), -1)

        return HandResult(
            fingertip=(x, y),
            thumbtip=(thumb_x, thumb_y),
            has_hand=True,
            thumb_index_distance=distance,
            chaos_active=chaos_active,
        )

    def close(self) -> None:
        self._hands.close()

    @staticmethod
    def _is_folded(wrist_x, wrist_y, tip, pip, width: int, height: int) -> bool:
        tip_distance = math.hypot((tip.x * width) - wrist_x, (tip.y * height) - wrist_y)
        pip_distance = math.hypot((pip.x * width) - wrist_x, (pip.y * height) - wrist_y)
        return tip_distance < pip_distance

    @staticmethod
    def _is_extended(wrist_x, wrist_y, tip, pip, width: int, height: int) -> bool:
        tip_distance = math.hypot((tip.x * width) - wrist_x, (tip.y * height) - wrist_y)
        pip_distance = math.hypot((pip.x * width) - wrist_x, (pip.y * height) - wrist_y)
        return tip_distance > pip_distance

    @staticmethod
    def _is_thumb_extended(
        wrist_x,
        wrist_y,
        cmc,
        mcp,
        ip,
        tip,
        index_mcp,
        middle_mcp,
        ring_mcp,
        pinky_mcp,
        width: int,
        height: int,
    ) -> bool:
        tip_distance = math.hypot((tip.x * width) - wrist_x, (tip.y * height) - wrist_y)
        mcp_distance = math.hypot((mcp.x * width) - wrist_x, (mcp.y * height) - wrist_y)
        ip_distance = math.hypot((ip.x * width) - wrist_x, (ip.y * height) - wrist_y)
        cmc_distance = math.hypot((cmc.x * width) - wrist_x, (cmc.y * height) - wrist_y)
        palm_center_x = (wrist_x + index_mcp.x * width + middle_mcp.x * width + ring_mcp.x * width + pinky_mcp.x * width) / 5.0
        palm_center_y = (wrist_y + index_mcp.y * height + middle_mcp.y * height + ring_mcp.y * height + pinky_mcp.y * height) / 5.0

        tip_to_palm = math.hypot((tip.x * width) - palm_center_x, (tip.y * height) - palm_center_y)
        mcp_to_palm = math.hypot((mcp.x * width) - palm_center_x, (mcp.y * height) - palm_center_y)

        thumb_angle = HandTracker._angle_at_point(
            (cmc.x * width, cmc.y * height),
            (mcp.x * width, mcp.y * height),
            (tip.x * width, tip.y * height),
        )

        return (
            thumb_angle >= 140.0
            and tip_distance > max(cmc_distance, mcp_distance, ip_distance) + 6.0
            and tip_to_palm > mcp_to_palm + 8.0
        )

    @staticmethod
    def _angle_at_point(a, b, c) -> float:
        bax = a[0] - b[0]
        bay = a[1] - b[1]
        bcx = c[0] - b[0]
        bcy = c[1] - b[1]

        dot = bax * bcx + bay * bcy
        mag_a = math.hypot(bax, bay)
        mag_c = math.hypot(bcx, bcy)
        if mag_a <= 1e-6 or mag_c <= 1e-6:
            return 0.0

        cos_theta = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
        return math.degrees(math.acos(cos_theta))
