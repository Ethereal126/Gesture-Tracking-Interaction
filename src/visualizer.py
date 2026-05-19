from __future__ import annotations

import math
import random
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2

from .interaction_engine import InteractionState
from .hand_tracker import HandResult


class Visualizer:
    def __init__(self, max_trail_points: int, trail_lifetime_seconds: float) -> None:
        self.trail: Deque[Tuple[Tuple[int, int], float]] = deque(maxlen=max_trail_points)
        self.trail_lifetime_seconds = trail_lifetime_seconds
        self.particles: List[List[float]] = []

    def update_trail(self, fingertip: Optional[Tuple[int, int]]) -> None:
        if fingertip is not None:
            self.trail.append((fingertip, time.time()))

    def draw(
        self,
        frame,
        hand_result: HandResult,
        interaction: InteractionState,
    ):
        self._draw_active_detection(frame, interaction)
        self._draw_chaos_effect(frame, hand_result)
        self._draw_trail(frame)

    def _draw_active_detection(self, frame, interaction: InteractionState) -> None:
        if interaction.active_detection is None:
            return

        det = interaction.active_detection
        x1, y1, x2, y2 = det.bbox
        pulse = 0.6 + 0.4 * (0.5 + 0.5 * math.sin(time.time() * 8.0))
        color = (int(80 + 40 * pulse), int(120 + 60 * pulse), 255)
        thickness = 3

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    def _draw_chaos_effect(self, frame, hand_result: HandResult) -> None:
        if not hand_result.chaos_active:
            self.particles.clear()
            return

        if hand_result.fingertip is None or hand_result.thumbtip is None:
            return

        fx, fy = hand_result.fingertip
        tx, ty = hand_result.thumbtip
        cx = int((fx + tx) / 2)
        cy = int((fy + ty) / 2)
        distance = max(1.0, float(hand_result.thumb_index_distance or 1.0))
        base_radius = max(12, int(distance * 0.18))
        t = time.time()

        self._update_black_hole_particles(cx, cy, base_radius)

        cv2.circle(frame, (cx, cy), base_radius + 16, (28, 28, 28), 2)
        cv2.circle(frame, (cx, cy), base_radius + 8, (70, 70, 70), 1)
        cv2.circle(frame, (cx, cy), base_radius, (0, 0, 0), -1)
        cv2.circle(frame, (cx, cy), max(3, base_radius // 3), (15, 15, 15), -1)

        for px, py, radius, _vx, _vy, _life in self.particles:
            shade = max(0, min(255, int(22 + radius * 2)))
            cv2.circle(frame, (int(px), int(py)), int(max(1.5, radius * 0.18)), (shade, shade, shade), -1)

        swirl_count = 9
        for i in range(swirl_count):
            angle = t * 3.2 + i * (math.tau / swirl_count)
            orbit_r = base_radius + 10 + (i % 4) * 6
            px = int(cx + math.cos(angle) * orbit_r)
            py = int(cy + math.sin(angle) * orbit_r)
            cv2.circle(frame, (px, py), 2, (10, 10, 10), -1)

    def _update_black_hole_particles(self, cx: int, cy: int, base_radius: int) -> None:
        target_count = 48
        while len(self.particles) < target_count:
            angle = random.random() * math.tau
            spawn_r = base_radius + random.uniform(55.0, 150.0)
            px = cx + math.cos(angle) * spawn_r
            py = cy + math.sin(angle) * spawn_r
            speed = random.uniform(1.4, 3.2)
            vx = -math.cos(angle) * speed + random.uniform(-0.6, 0.6)
            vy = -math.sin(angle) * speed + random.uniform(-0.6, 0.6)
            life = random.uniform(0.7, 1.8)
            self.particles.append([px, py, random.uniform(1.2, 3.8), vx, vy, life])

        updated: List[List[float]] = []
        for px, py, radius, vx, vy, life in self.particles:
            dx = cx - px
            dy = cy - py
            dist = max(1.0, math.hypot(dx, dy))
            pull = min(0.85, 40.0 / dist)
            swirl_x = -dy / dist * 0.6
            swirl_y = dx / dist * 0.6

            vx += (dx / dist) * pull * 1.8 + swirl_x * 0.15
            vy += (dy / dist) * pull * 1.8 + swirl_y * 0.15

            vx *= 0.96
            vy *= 0.96

            px += vx
            py += vy
            life -= 0.03

            if dist > base_radius * 0.55 and life > 0:
                updated.append([px, py, radius, vx, vy, life])

        self.particles = updated

    def _draw_trail(self, frame) -> None:
        if len(self.trail) < 1:
            return

        now = time.time()
        active_points = [item for item in self.trail if now - item[1] <= self.trail_lifetime_seconds]
        self.trail = deque(active_points, maxlen=self.trail.maxlen)

        if len(active_points) < 2:
            return

        pts = [item[0] for item in active_points]
        for i in range(1, len(pts)):
            age = now - active_points[i][1]
            alpha = max(0.0, 1.0 - age / self.trail_lifetime_seconds)
            thickness = max(1, int(1 + 5 * alpha))
            color = (
                int(50 + 120 * alpha),
                int(120 + 80 * alpha),
                int(220 + 20 * alpha),
            )
            cv2.line(frame, pts[i - 1], pts[i], color, thickness)

