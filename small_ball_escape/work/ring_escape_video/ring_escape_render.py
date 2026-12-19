from __future__ import annotations

from functools import lru_cache
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ring_escape_physics import BALL_RADIUS, CENTER, RING_SPACING, SimulationResult


FONT_PATH = "C:/Windows/Fonts/msyhbd.ttc"
INK = (221, 234, 244)
GOLD = (137, 191, 226)


@lru_cache(maxsize=48)
def _font(size):
    return ImageFont.truetype(FONT_PATH, size)


@lru_cache(maxsize=500)
def _label(value, size, color=INK):
    font = _font(size)
    bounds = font.getbbox(value)
    canvas = Image.new("RGBA", (bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 8))
    ImageDraw.Draw(canvas).text((4 - bounds[0], 4 - bounds[1]), value, font=font,
                               fill=(*color[::-1], 255))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGBA2BGRA)


def _blit(frame, sprite, center):
    height, width = sprite.shape[:2]
    x, y = int(center[0] - width / 2), int(center[1] - height / 2)
    left, top = max(0, x), max(0, y)
    right, bottom = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    if right <= left or bottom <= top:
        return
    piece = sprite[top - y:bottom - y, left - x:right - x]
    alpha = piece[:, :, 3:4].astype(np.float32) / 255
    region = frame[top:bottom, left:right]
    region[:] = region * (1 - alpha) + piece[:, :, :3] * alpha


class Renderer:
    def __init__(self, result: SimulationResult, width=1440, height=2560):
        self.result = result
        self.width, self.height = width, height
        self.scale = width / 540
        self.center = (width // 2, height // 2)
        self.background = self._background()
        self.title = _label(f"{result.config.time_limit:g}秒内逃离全部圆环？", round(21 * self.scale))
        self.caption = _label("剩余圆环", round(11 * self.scale))
        self.final_title = _label("全部逃离", round(31 * self.scale))
        self.timeout_title = _label("时间到 · 逃离失败", round(26 * self.scale), (135, 152, 235))
        self.event_times = np.array([event.time for event in result.events])
        self.collision_times = np.array([event.time for event in result.collisions])
        self.rng = np.random.default_rng(result.config.seed)
        self.stars = self.rng.uniform(0, 1, (140, 4))
        self.zoom = np.zeros(len(result.states), dtype=np.float32)
        current_zoom = 1.37
        for index, count in enumerate(result.progress):
            radius = result.ring_radii[index, min(count, len(result.rings) - 1)]
            desired = min(1.37, 225.0 / (radius + BALL_RADIUS + 16))
            current_zoom += (desired - current_zoom) * min(1, 8 / result.config.fps)
            self.zoom[index] = current_zoom

    def _background(self):
        yy, xx = np.mgrid[0:960, 0:540].astype(np.float32)
        distance = np.sqrt(((xx - 270) / 380) ** 2 + ((yy - 480) / 680) ** 2)
        glow = np.exp(-distance ** 2 * 2.8)
        frame = np.zeros((960, 540, 3), dtype=np.float32)
        frame[:] = (12, 13, 16)
        frame += glow[:, :, None] * np.array((6, 10, 15), dtype=np.float32)
        frame += np.random.default_rng(45).normal(0, 0.7, (960, 540, 1))
        return cv2.resize(np.uint8(np.clip(frame, 0, 255)), (self.width, self.height), interpolation=cv2.INTER_CUBIC)

    def point(self, point, zoom):
        return tuple(int(round(float((point[axis] - CENTER[axis]) * zoom * self.scale + self.center[axis]))) for axis in (0, 1))

    def arc(self, frame, radius, start, end, color, thickness, zoom):
        radius *= zoom * self.scale
        if radius <= 0:
            return
        count = max(12, min(560, int(abs(end - start) * radius / 8)))
        angles = np.linspace(start, end, count)
        points = np.column_stack((self.center[0] + radius * np.cos(angles),
                                  self.center[1] + radius * np.sin(angles)))
        points = np.round(points * 16).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [points], False, color, max(1, round(thickness * self.scale)), cv2.LINE_AA, shift=4)

    def circle(self, frame, point, radius, color, width=-1):
        cv2.circle(frame, tuple(map(int, point)), max(1, int(round(float(radius)))), color, width, cv2.LINE_AA)

    def _spark(self, frame, position, age, seed, zoom, large=False):
        rng = np.random.default_rng(seed)
        for _ in range(22 if large else 9):
            angle = rng.uniform(0, math.tau)
            speed = rng.uniform(35, 200) * (1.5 if large else 1)
            velocity = np.array((math.cos(angle), math.sin(angle))) * speed
            point = np.array(position) + velocity * age + np.array((0, 100 * age * age))
            tail = point - velocity * 0.018
            intensity = max(0, 1 - age / (0.62 if large else 0.30))
            color = tuple(round(channel * intensity) for channel in GOLD)
            cv2.line(frame, self.point(point, zoom), self.point(tail, zoom), color,
                     max(1, round(self.scale * (0.8 if large else 0.6))), cv2.LINE_AA)

    def frame(self, index):
        result = self.result
        time = (index + 1) / result.config.fps
        count = int(result.progress[index])
        zoom = float(self.zoom[index])
        frame = self.background.copy()
        for star in self.stars:
            x = (star[0] * 540 + 2.0 * math.sin(time * 0.4 + star[2] * 6)) * self.scale
            y = ((star[1] * 960 - time * (2 + star[2] * 7)) % 960) * self.scale
            intensity = 0.35 + 0.20 * math.sin(time * 1.7 + star[3] * 6)
            color = tuple(int(value * intensity) for value in (65, 82, 106))
            self.circle(frame, (x, y), self.scale * (0.3 + star[2] * 0.5), color)

        last_hit = self.collision_times.searchsorted(time, side="right") - 1
        hit_age = time - self.collision_times[last_hit] if last_hit >= 0 else 100
        hit_ring = result.collisions[last_hit].ring_index if last_hit >= 0 else -1
        maximum_radius = math.hypot(270, 480) / zoom + 40
        for ring_index in range(count, len(result.rings)):
            radius = float(result.ring_radii[index, ring_index])
            if radius > maximum_radius:
                break
            ring = result.rings[ring_index]
            angle = ring.gap_center + float(result.ring_angles[index, ring_index])
            start = angle + ring.gap_width / 2
            end = angle + math.tau - ring.gap_width / 2
            depth = ring_index - count
            shimmer = 0.83 + 0.15 * math.sin(time * 2.5 - depth * 0.6)
            pulse = math.exp(-hit_age * 15) * 0.7 if ring_index == hit_ring else 0
            for track in range(7):
                line_radius = radius + track * RING_SPACING / 7
                brightness = (1.0 - 0.38 * track / 7) * shimmer + pulse
                color = tuple(min(255, round(value * brightness)) for value in (85, 142, 195))
                self.arc(frame, line_radius, start, end, color, 0.55 if track else 1.1, zoom)
            if depth < 7:
                for offset in (0, math.pi * 0.8):
                    highlight = angle + 1.5 + offset + 0.22 * math.sin(time * 3 + ring_index)
                    if start < highlight < end - 0.12:
                        self.arc(frame, radius, highlight, highlight + 0.14, (156, 202, 232), 1.4, zoom)
            if depth < 3:
                for tip_angle in (start, end):
                    tip = (CENTER[0] + radius * math.cos(tip_angle), CENTER[1] + radius * math.sin(tip_angle))
                    point = self.point(tip, zoom)
                    self.circle(frame, point, 3.1 * self.scale * zoom, (67, 99, 124))
                    self.circle(frame, point, 1.5 * self.scale * zoom, (167, 220, 253))

        event_start = int(self.event_times.searchsorted(time - 0.62))
        event_end = int(self.event_times.searchsorted(time, side="right"))
        for event in result.events[event_start:event_end]:
            age = time - event.time
            self._spark(frame, (event.x, event.y), age, result.config.seed + event.ring_index, zoom, True)
            if age < 0.3:
                color = tuple(round(channel * (1 - age / 0.3)) for channel in (49, 91, 134))
                self.arc(frame, event.radius + age * 110, 0, math.tau, color, 1, zoom)

        collision_start = int(self.collision_times.searchsorted(time - 0.30))
        collision_end = int(self.collision_times.searchsorted(time, side="right"))
        for collision_index in range(collision_start, collision_end):
            event = result.collisions[collision_index]
            self._spark(frame, (event.x, event.y), time - event.time, collision_index + 170, zoom)

        state = result.states[index, 0]
        # 拖尾沿真实历史轨迹弯折，碰撞处保留折返形状。
        tail_frames = max(2, round(result.config.fps * 0.16))
        history = result.states[max(0, index - tail_frames):index + 1, 0, :2]
        for trail_index in range(1, len(history)):
            fade = trail_index / max(1, len(history) - 1)
            color = tuple(round(value * fade ** 1.6) for value in (99, 167, 210))
            cv2.line(frame, self.point(history[trail_index - 1], zoom), self.point(history[trail_index], zoom),
                     color, max(1, round(7 * self.scale * zoom * fade)), cv2.LINE_AA)

        ball_point = self.point(state[:2], zoom)
        radius = BALL_RADIUS * zoom * self.scale
        if -100 < ball_point[0] < self.width + 100 and -100 < ball_point[1] < self.height + 100:
            for halo in (1.75, 1.45, 1.2):
                color = tuple(round(v / (halo * 3.0)) for v in (59, 114, 153))
                self.circle(frame, ball_point, radius * halo, color)
            self.circle(frame, ball_point, radius, (39, 92, 137))
            for layer in range(9, 0, -1):
                fraction = layer / 10
                point = (ball_point[0] - radius * 0.22 * (1 - fraction),
                         ball_point[1] - radius * 0.25 * (1 - fraction))
                color = tuple(round(a + (b - a) * (1 - fraction)) for a, b in
                              zip((106, 174, 225), (211, 239, 255)))
                self.circle(frame, point, radius * fraction, color)
            self.circle(frame, (ball_point[0] - radius * 0.29, ball_point[1] - radius * 0.32),
                        radius * 0.13, (247, 252, 255))

        bloom = np.zeros((self.height // 4, self.width // 4, 3), dtype=np.uint8)
        if -100 < ball_point[0] < self.width + 100 and -100 < ball_point[1] < self.height + 100:
            self.circle(bloom, (ball_point[0] / 4, ball_point[1] / 4), radius * 0.52, (11, 23, 36))
        if last_hit >= 0 and hit_age < 0.16:
            hit = result.collisions[last_hit]
            point = self.point((hit.x, hit.y), zoom)
            brightness = math.exp(-hit_age * 19)
            color = tuple(round(value * brightness) for value in (26, 54, 83))
            self.circle(bloom, (point[0] / 4, point[1] / 4), self.scale * 6, color)
        bloom = cv2.GaussianBlur(bloom, (0, 0), 3.5)
        frame = cv2.add(frame, cv2.resize(bloom, (self.width, self.height), interpolation=cv2.INTER_LINEAR))

        remaining = len(result.rings) - count
        recent = time - self.event_times[event_end - 1] if event_end else 100
        size = round((45 + 3 * math.exp(-recent * 16)) * self.scale)
        _blit(frame, _label(str(remaining), size), (self.center[0], self.center[1] - 6 * self.scale))
        _blit(frame, self.caption, (self.center[0], self.center[1] + 31 * self.scale))
        _blit(frame, self.title, (self.center[0], round(159 * self.scale)))
        seconds = result.remaining_time(index)
        timer_color = (135, 152, 235) if seconds <= 5 else GOLD
        if count == len(result.rings):
            timer_color = GOLD
        _blit(frame, _label(f"剩余 {seconds:05.2f} 秒", round(19 * self.scale), timer_color),
              (self.center[0], round(202 * self.scale)))
        line_y = round(225 * self.scale)
        line_left = round(195 * self.scale)
        line_right = round(345 * self.scale)
        cv2.line(frame, (line_left, line_y), (line_right, line_y), (43, 53, 65),
                 max(1, round(self.scale)), cv2.LINE_AA)
        if seconds > 0:
            endpoint = round(line_left + (line_right - line_left) * seconds / result.config.time_limit)
            cv2.line(frame, (line_left, line_y), (endpoint, line_y), timer_color,
                     max(1, round(self.scale)), cv2.LINE_AA)
        if remaining == 0:
            _blit(frame, self.final_title, (self.center[0], round(720 * self.scale)))
        elif time >= result.config.time_limit:
            _blit(frame, self.timeout_title, (self.center[0], round(720 * self.scale)))
        return frame
