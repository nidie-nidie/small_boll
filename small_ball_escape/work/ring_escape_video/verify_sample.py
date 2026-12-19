from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from work.ring_escape_video.ring_escape_physics import ArenaConfig, BALL_RADIUS, CENTER, simulate


def verify(path):
    directory = path.parent / (path.stem + "_data")
    export = json.loads((directory / "export.json").read_text(encoding="utf-8"))
    simulation = json.loads((directory / "simulation.json").read_text(encoding="utf-8"))
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), "无法打开视频"
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    assert (width, height, frames) == (export["width"], export["height"], export["frames"])
    assert abs(fps - export["fps"]) < 0.01
    samples = []
    for at in np.linspace(0, frames - 1, 9, dtype=int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(at))
        ok, frame = capture.read()
        assert ok, f"无法读取第 {at} 帧"
        gray = cv2.cvtColor(cv2.resize(frame, (270, 480)), cv2.COLOR_BGR2GRAY)
        assert gray.std() > 15, f"第 {at} 帧没有有效画面"
        samples.append(float(np.count_nonzero(cv2.Canny(gray, 60, 160)) / gray.size))
    capture.release()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-an", "-f", "null", "NUL"], check=True)
    decoded = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le",
                              "-ac", "2", "-ar", "44100", "-"], capture_output=True, check=True)
    audio = np.frombuffer(decoded.stdout, dtype=np.float32).reshape((-1, 2))
    audio_duration = len(audio) / 44100
    assert abs(audio_duration - frames / fps) < 0.05
    assert np.max(np.abs(audio)) < 1.0
    assert np.sqrt(np.mean(audio ** 2)) > 0.02

    events = simulation["events"]
    assert [event["ring_index"] for event in events] == list(range(len(events)))
    limit = simulation["config"]["time_limit"]
    assert all(event["time"] <= limit + 1e-8 for event in events)
    for event in events:
        assert event["crossing_angle_error"] <= event["crossing_gap_clearance"]
        radius = math.hypot(event["x"] - CENTER[0], event["y"] - CENTER[1])
        assert radius > event["radius"] + BALL_RADIUS + simulation["rings"][event["ring_index"]]["thickness"]
    intervals = np.diff([0.0] + [event["time"] for event in events])
    tail = frames / fps - simulation["finished_at"]
    if simulation["outcome"] == "success":
        assert len(events) == len(simulation["rings"])
        assert 1.5 < tail < 2.2
    elif simulation["outcome"] == "timeout":
        assert len(events) < len(simulation["rings"])
        assert 1.2 < tail < 1.35
        with np.load(directory / "states.npz") as record:
            deadline = round(limit * fps)
            assert np.all(record["states"][deadline:, 0, :2] == record["states"][deadline - 1, 0, :2])
    else:
        raise AssertionError("视频没有完成成功或超时结算")
    assert simulation["statistics"]["maximum_penetration"] < 1.5

    trajectories = {}
    for seed in (20261216, 20261217, 20261218):
        sample = simulate(ArenaConfig(seed=seed, duration=4, ring_count=12))
        trajectories[str(seed)] = [round(event.time, 4) for event in sample.events]
    assert len(set(tuple(value) for value in trajectories.values())) == 3
    report = {
        "file": str(path.resolve()), "width": width, "height": height, "fps": fps,
        "frames": frames, "duration": frames / fps, "complete_video_decode": True,
        "audio_duration": audio_duration, "audio_peak": float(np.max(np.abs(audio))),
        "audio_rms": float(np.sqrt(np.mean(audio ** 2))), "ring_count": len(simulation["rings"]),
        "escaped_ring_count": len(events), "time_limit": limit, "outcome": simulation["outcome"],
        "finished_at": simulation["finished_at"],
        "collision_count": len(simulation["collisions"]),
        "maximum_escape_interval": float(max(intervals, default=0)), "ending_seconds": tail,
        "mean_edge_density": float(np.mean(samples)),
        "physics_statistics": simulation["statistics"], "seed_trajectories": trajectories,
    }
    (directory / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    verify(parser.parse_args().video)
