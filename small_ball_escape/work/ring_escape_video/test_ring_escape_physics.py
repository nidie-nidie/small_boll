from pathlib import Path
import math
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from work.ring_escape_video.ring_escape_physics import (
    ArenaConfig, BALL_RADIUS, CENTER, MAX_SPEED, RingConfig, _gap_clearance, _inside_gap, simulate,
)


def test_seed_is_reproducible_and_motion_is_continuous():
    config = ArenaConfig(duration=3.0, fps=30, ring_count=12)
    first, second = simulate(config), simulate(config)
    assert first.states.shape == (90, 1, 4)
    assert first.ring_angles.shape == (90, 12)
    assert np.array_equal(first.states, second.states)
    assert first.events == second.events
    displacement = np.linalg.norm(np.diff(first.states[:, 0, :2], axis=0), axis=1)
    assert displacement.max() < MAX_SPEED / config.fps + 2
    assert np.linalg.norm(first.states[:, 0, 2:], axis=1).max() <= MAX_SPEED + 0.01


def test_gap_accounts_for_the_whole_ball():
    ring = RingConfig(104, 0, 1.6, 0, 0)
    clearance = _gap_clearance(ring, ring.radius)
    assert 0 < clearance < ring.gap_width / 2
    assert _inside_gap(ring, 0, clearance - 0.001, ring.radius)
    assert not _inside_gap(ring, 0, clearance + 0.001, ring.radius)


def test_every_escape_has_a_real_gap_witness_and_full_clearance():
    result = simulate(ArenaConfig(duration=4.0, fps=60, ring_count=12))
    assert len(result.events) >= 4
    assert [event.ring_index for event in result.events] == list(range(len(result.events)))
    for event in result.events:
        assert event.crossing_angle_error <= event.crossing_gap_clearance
        distance = math.hypot(event.x - CENTER[0], event.y - CENTER[1])
        assert distance > event.radius + BALL_RADIUS + result.rings[event.ring_index].thickness
    assert result.maximum_penetration < 1.5
    assert len(result.collisions) >= 8
    assert np.all(np.diff(result.progress) >= 0)


def test_invalid_frame_rate_fails_at_the_configuration():
    with pytest.raises(ValueError, match="720"):
        simulate(ArenaConfig(fps=29))


def test_timeout_stops_physics_and_rejects_late_escapes():
    config = ArenaConfig(duration=2.0, time_limit=0.25, fps=60)
    result = simulate(config)
    deadline = round(config.time_limit * config.fps)
    assert result.outcome == "timeout"
    assert result.duration == pytest.approx(1.5)
    assert all(event.time <= config.time_limit for event in result.events)
    assert len(result.events) < config.ring_count
    assert np.all(result.states[deadline:, 0, :2] == result.states[deadline - 1, 0, :2])
    assert np.all(result.states[deadline:, 0, 2:] == 0)
    assert np.all(result.progress[deadline:] == result.progress[deadline - 1])
    assert result.remaining_time(deadline) == 0


def test_success_stops_the_timer_before_zero():
    config = ArenaConfig(duration=4, time_limit=2, ring_count=1)
    result = simulate(config)
    assert result.outcome == "success"
    assert result.events[-1].time < config.time_limit
    assert result.remaining_time(len(result.states) - 1) == pytest.approx(config.time_limit - result.events[-1].time)
    assert result.remaining_time(0) > result.remaining_time(round(0.2 * config.fps))
