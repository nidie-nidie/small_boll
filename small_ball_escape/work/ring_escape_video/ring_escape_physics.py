from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime_deps"))
import pymunk


BALL_RADIUS = 10.0
CENTER = (270.0, 480.0)
CORE_RADIUS = 104.0
RING_SPACING = 32.0
PHYSICS_FPS = 720
MAX_SPEED = 700.0


@dataclass(frozen=True)
class RingConfig:
    radius: float
    gap_center: float
    gap_width: float
    omega: float
    phase: float
    thickness: float = 1.8


@dataclass(frozen=True)
class ArenaConfig:
    width: int = 540
    height: int = 960
    fps: int = 90
    duration: float = 42.0
    time_limit: float = 30.0
    ring_count: int = 72
    seed: int = 20261216

    @property
    def frames(self) -> int:
        return int(round(self.duration * self.fps))


@dataclass(frozen=True)
class EscapeEvent:
    frame: int
    ring_index: int
    time: float
    angle: float
    x: float
    y: float
    radius: float
    gap_angle: float
    angle_error: float
    gap_clearance: float
    crossing_angle_error: float
    crossing_gap_clearance: float


@dataclass(frozen=True)
class CollisionEvent:
    frame: int
    ring_index: int
    time: float
    x: float
    y: float
    strength: float


@dataclass
class SimulationResult:
    config: ArenaConfig
    rings: list[RingConfig]
    states: np.ndarray
    ring_angles: np.ndarray
    ring_radii: np.ndarray
    progress: np.ndarray
    events: list[EscapeEvent]
    collisions: list[CollisionEvent]
    maximum_penetration: float
    outcome: str

    @property
    def duration(self) -> float:
        return len(self.states) / self.config.fps

    @property
    def finished_at(self) -> float:
        if self.outcome == "success":
            return self.events[-1].time
        if self.outcome == "timeout":
            return self.config.time_limit
        return self.duration

    def remaining_time(self, frame: int) -> float:
        elapsed = min((frame + 1) / self.config.fps, self.finished_at)
        return max(0.0, self.config.time_limit - elapsed)

    @classmethod
    def load(cls, directory: Path):
        metadata = json.loads((directory / "simulation.json").read_text(encoding="utf-8"))
        with np.load(directory / "states.npz") as data:
            return cls(ArenaConfig(**metadata["config"]),
                       [RingConfig(**value) for value in metadata["rings"]],
                       data["states"], data["ring_angles"], data["ring_radii"], data["progress"],
                       [EscapeEvent(**value) for value in metadata["events"]],
                       [CollisionEvent(**value) for value in metadata["collisions"]],
                       metadata["statistics"]["maximum_penetration"], metadata["outcome"])

    def save_json(self, path: Path) -> None:
        speed = np.linalg.norm(self.states[:, 0, 2:4], axis=1)
        payload = {
            "config": asdict(self.config),
            "rings": [asdict(ring) for ring in self.rings],
            "events": [asdict(event) for event in self.events],
            "collisions": [asdict(event) for event in self.collisions],
            "frames": len(self.states),
            "duration": self.duration,
            "outcome": self.outcome,
            "finished_at": self.finished_at,
            "state_shape": list(self.states.shape),
            "statistics": {
                "median_speed": float(np.median(speed)),
                "p90_speed": float(np.percentile(speed, 90)),
                "minimum_speed": float(speed.min()),
                "maximum_speed": float(speed.max()),
                "maximum_penetration": self.maximum_penetration,
                "collision_count": len(self.collisions),
                "escape_count": len(self.events),
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def default_rings(config: ArenaConfig) -> list[RingConfig]:
    rng = np.random.default_rng(config.seed)
    return [RingConfig(
        CORE_RADIUS + index * RING_SPACING,
        float(rng.uniform(-math.pi, math.pi)),
        float(rng.uniform(1.55, 2.05)),
        float((-1 if index % 3 == 1 else 1) * rng.uniform(0.72, 1.50)),
        float(rng.uniform(-0.18, 0.18)),
    ) for index in range(config.ring_count)]


def _angle_distance(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _gap_clearance(ring: RingConfig, radius: float) -> float:
    return ring.gap_width / 2 - math.asin(min(1.0, (BALL_RADIUS + ring.thickness + 0.2) / radius))


def _inside_gap(ring: RingConfig, body_angle: float, point_angle: float, radius: float) -> bool:
    return _angle_distance(point_angle, ring.gap_center + body_angle) <= _gap_clearance(ring, radius)


def _ring_geometry(ring: RingConfig) -> np.ndarray:
    angles = np.linspace(ring.gap_center + ring.gap_width / 2,
                         ring.gap_center + math.tau - ring.gap_width / 2, 112)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def _add_ring(space: pymunk.Space, ring: RingConfig, radius: float, index: int):
    body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    body.position = CENTER
    body.ring_radius = -1.0
    unit = _ring_geometry(ring)
    points = unit * radius
    shapes = []
    space.add(body)
    for start, end in zip(points, points[1:]):
        shape = pymunk.Segment(body, tuple(start), tuple(end), ring.thickness)
        shape.elasticity = 0.995
        shape.friction = 0.0
        shape.collision_type = 2
        shape.ring_index = index
        shapes.append(shape)
    space.add(*shapes)
    _resize_ring(space, body, shapes, unit, radius)
    return body, shapes, unit


def _resize_ring(space, body, shapes, unit, radius):
    if abs(body.ring_radius - radius) < 1e-8:
        return
    points = unit * radius
    for index, shape in enumerate(shapes):
        shape.unsafe_set_endpoints(tuple(points[index]), tuple(points[index + 1]))
        before = points[max(0, index - 1)]
        after = points[min(len(points) - 1, index + 2)]
        shape.set_neighbors(tuple(before), tuple(after))
    space.reindex_shapes_for_body(body)
    body.ring_radius = radius


def _penetration(position, ring, radius, body_angle):
    relative = np.asarray(position) - np.asarray(CENTER)
    distance = float(np.linalg.norm(relative))
    angle = math.atan2(relative[1], relative[0])
    gap = ring.gap_center + body_angle
    if _angle_distance(angle, gap) >= ring.gap_width / 2:
        surface_distance = abs(distance - radius)
    else:
        ends = [np.array((math.cos(gap + sign * ring.gap_width / 2),
                          math.sin(gap + sign * ring.gap_width / 2))) * radius for sign in (-1, 1)]
        surface_distance = min(float(np.linalg.norm(relative - end)) for end in ends)
    return max(0.0, BALL_RADIUS + ring.thickness - surface_distance)


def simulate(config: ArenaConfig) -> SimulationResult:
    if config.fps <= 0 or config.duration <= 0 or config.time_limit <= 0 or config.ring_count < 1:
        raise ValueError("fps、duration 和 ring_count 必须为正数")
    if PHYSICS_FPS % config.fps:
        raise ValueError("fps 必须整除 720，建议使用 30、60 或 90")
    rings = default_rings(config)
    if RING_SPACING <= 2 * (BALL_RADIUS + max(ring.thickness for ring in rings)) + 4:
        raise ValueError("圆环之间必须留出完整球体的通行空间")

    space = pymunk.Space()
    space.gravity = (0.0, 210.0)
    space.iterations = 30
    space.collision_slop = 0.03
    space.collision_bias = math.pow(1.0 - 0.25, 60)
    ball = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0.0, BALL_RADIUS))
    ball.position = (CENTER[0] - 13, CENTER[1] - 17)
    start_angle = np.random.default_rng(config.seed + 31).uniform(-math.pi, math.pi)
    ball.velocity = (560 * math.cos(start_angle), 560 * math.sin(start_angle))
    ball_shape = pymunk.Circle(ball, BALL_RADIUS)
    ball_shape.elasticity = 0.995
    ball_shape.friction = 0.0
    ball_shape.collision_type = 1
    space.add(ball, ball_shape)

    states = np.zeros((config.frames, 1, 4), dtype=np.float32)
    angles = np.zeros((config.frames, len(rings)), dtype=np.float32)
    radii = np.zeros_like(angles)
    progress = np.zeros(config.frames, dtype=np.int32)
    events: list[EscapeEvent] = []
    collisions: list[CollisionEvent] = []
    bodies = {}
    current = 0
    offset = 0.0
    pending = False
    crossing_proof = (0.0, 0.0)
    clock = [0.0]
    last_hit = [-1.0]
    maximum_penetration = 0.0

    def record_collision(arbiter, collision_space, data):
        strength = float(arbiter.total_impulse.length)
        if strength > 65 and clock[0] - last_hit[0] > 0.055:
            contacts = arbiter.contact_point_set.points
            point = contacts[0].point_a if contacts else ball.position
            ring_index = arbiter.shapes[1].ring_index
            collisions.append(CollisionEvent(int(clock[0] * config.fps), ring_index, clock[0],
                                             float(point.x), float(point.y), min(1.0, strength / 1000)))
            last_hit[0] = clock[0]

    handler = space.add_collision_handler(1, 2)
    handler.post_solve = record_collision
    dt = 1.0 / PHYSICS_FPS
    substeps = PHYSICS_FPS // config.fps
    final_frame = config.frames
    outcome = "running"
    deadline_frame = min(config.frames, int(round(config.time_limit * config.fps)))

    for frame in range(config.frames):
        if frame >= deadline_frame and current < len(rings):
            outcome = "timeout"
            final_frame = min(config.frames, frame + math.ceil(1.25 * config.fps))
            states[frame:final_frame] = states[frame - 1]
            states[frame:final_frame, 0, 2:] = 0
            angles[frame:final_frame] = angles[frame - 1]
            radii[frame:final_frame] = radii[frame - 1]
            progress[frame:final_frame] = progress[frame - 1]
            break
        for substep in range(substeps):
            time = (frame * substeps + substep) * dt
            clock[0] = time + dt
            for index in range(current, min(len(rings), current + 3)):
                if index not in bodies:
                    bodies[index] = _add_ring(space, rings[index], rings[index].radius - offset, index)

            if current < len(rings):
                active = rings[current]
                active_radius = active.radius - offset
                relative = np.asarray(ball.position) - np.asarray(CENTER)
                distance = float(np.linalg.norm(relative))
                point_angle = math.atan2(relative[1], relative[0])
                body_angle = active.phase + active.omega * time
                wanted_offset = current * RING_SPACING
                shrink = min(150.0 * dt, max(0.0, wanted_offset - offset))
                if not _inside_gap(active, body_angle, point_angle, active_radius):
                    shrink = min(shrink, max(0.0, active_radius - distance - BALL_RADIUS - active.thickness - 0.5))
                offset += shrink

            for index, (body, shapes, unit) in bodies.items():
                ring = rings[index]
                body.angle = ring.phase + ring.omega * time
                body.angular_velocity = ring.omega
                _resize_ring(space, body, shapes, unit, ring.radius - offset)

            # 街机动量规则让连续碰撞保持速度，位置始终由物理引擎积分。
            speed = float(ball.velocity.length)
            target_min = 470.0 + 100.0 * current / max(1, len(rings))
            if speed > 1e-6:
                target = min(MAX_SPEED, max(target_min, speed))
                ball.velocity *= target / speed
            space.step(dt)
            speed = float(ball.velocity.length)
            if speed > MAX_SPEED:
                ball.velocity *= MAX_SPEED / speed

            if current < len(rings):
                ring = rings[current]
                radius = ring.radius - offset
                body = bodies[current][0]
                relative = np.asarray(ball.position) - np.asarray(CENTER)
                distance = float(np.linalg.norm(relative))
                point_angle = math.atan2(relative[1], relative[0])
                inside = _inside_gap(ring, body.angle, point_angle, radius)
                if distance >= radius and inside and not pending:
                    pending = True
                    crossing_proof = (_angle_distance(point_angle, ring.gap_center + body.angle),
                                      _gap_clearance(ring, radius))
                elif distance < radius - BALL_RADIUS - ring.thickness:
                    pending = False
                if distance > radius + BALL_RADIUS + ring.thickness + 0.1:
                    if not pending:
                        raise RuntimeError(f"第 {current + 1} 层出现未经缺口的穿越：{time:.4f}s")
                    gap_angle = ring.gap_center + body.angle
                    events.append(EscapeEvent(frame, current, time + dt, point_angle,
                                              float(ball.position.x), float(ball.position.y), radius,
                                              gap_angle, _angle_distance(point_angle, gap_angle),
                                              _gap_clearance(ring, radius), *crossing_proof))
                    old_body, old_shapes, _ = bodies.pop(current)
                    space.remove(*old_shapes, old_body)
                    current += 1
                    if current == len(rings):
                        outcome = "success"
                    pending = False
                if current < len(rings):
                    maximum_penetration = max(maximum_penetration,
                        _penetration(tuple(ball.position), rings[current],
                                     rings[current].radius - offset, bodies[current][0].angle))

        states[frame, 0] = (ball.position.x, ball.position.y, ball.velocity.x, ball.velocity.y)
        angles[frame] = [ring.phase + ring.omega * (frame + 1) / config.fps for ring in rings]
        radii[frame] = [ring.radius - offset for ring in rings]
        progress[frame] = current
        if current == len(rings) and frame / config.fps - events[-1].time >= 1.8:
            final_frame = frame + 1
            break

    return SimulationResult(config, rings, states[:final_frame], angles[:final_frame],
                            radii[:final_frame], progress[:final_frame], events, collisions,
                            maximum_penetration, outcome)
