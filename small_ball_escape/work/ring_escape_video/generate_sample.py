from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time

import cv2
import imageio_ffmpeg
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from work.ring_escape_video.ring_escape_audio import make_audio
from work.ring_escape_video.ring_escape_physics import ArenaConfig, SimulationResult, simulate
from work.ring_escape_video.ring_escape_render import Renderer


def encode_part(job):
    result, width, height, start, end, output, ffmpeg, codec = job
    cv2.setNumThreads(1)
    renderer = Renderer(result, width, height)
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(result.config.fps), "-i", "-", "-an", "-c:v", codec]
    if codec == "h264_nvenc":
        command += ["-preset", "medium", "-rc", "vbr", "-cq", "17", "-b:v", "20M"]
    else:
        command += ["-preset", "fast", "-crf", "17"]
    command += ["-pix_fmt", "yuv420p", "-g", str(result.config.fps * 2), "-bf", "0",
                "-frames:v", str(end - start), str(output)]
    log_path = output.with_suffix(".log")
    status_path = output.with_suffix(".json")
    started = time.perf_counter()
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log, stdout=log)
        try:
            for index in range(start, end):
                if process.poll() is not None:
                    raise RuntimeError(log_path.read_text(encoding="utf-8", errors="replace"))
                process.stdin.write(renderer.frame(index).tobytes())
                completed = index - start + 1
                if completed % 180 == 0 or index == end - 1:
                    elapsed = time.perf_counter() - started
                    status_path.write_text(json.dumps({"completed": completed, "total": end - start,
                                                       "seconds": elapsed}), encoding="utf-8")
                    print(f"part {output.stem}: {completed}/{end - start} frames", flush=True)
            process.stdin.close()
            code = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
    if code:
        raise RuntimeError(log_path.read_text(encoding="utf-8", errors="replace"))
    return str(output)


def encode(result, output, audio, width, height, workers, codec):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # 使用真实编码探测，编码失败时立即停止。
    probe = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             f"color=s={width}x{height}:r={result.config.fps}:d=0.05", "-c:v", codec,
             "-preset", "medium", "-pix_fmt", "yuv420p", "-f", "null", "NUL"]
    subprocess.run(probe, check=True)
    workers = max(1, min(workers, len(result.states)))
    boundaries = np.linspace(0, len(result.states), workers + 1, dtype=int)
    jobs = [(result, width, height, int(start), int(end), audio.parent / f"part_{index:02d}.mp4", ffmpeg, codec)
            for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]))]
    if workers == 1:
        encode_part(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(encode_part, job) for job in jobs]
            for future in as_completed(futures):
                future.result()
    mux_parts(result, output, audio, workers)


def mux_parts(result, output, audio, workers):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    boundaries = np.linspace(0, len(result.states), workers + 1, dtype=int)
    parts = [audio.parent / f"part_{index:02d}.mp4" for index in range(workers)]
    for part, start, end in zip(parts, boundaries, boundaries[1:]):
        capture = cv2.VideoCapture(str(part))
        if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != end - start:
            raise RuntimeError(f"分段视频帧数不完整：{part}")
        capture.release()
    manifest = audio.parent / "parts.txt"
    manifest.write_text("".join(f"file '{part.name}'\n" for part in parts), encoding="utf-8")
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", manifest.resolve().as_posix(),
               "-i", audio.resolve().as_posix(), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "224k",
               "-af", "loudnorm=I=-15:TP=-1:LRA=6", "-ar", "44100",
               "-t", f"{result.duration:.9f}", "-movflags", "+faststart", output.resolve().as_posix()]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description="Generate a ring escape video")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--duration", type=float, default=42)
    parser.add_argument("--time-limit", type=float, default=30)
    parser.add_argument("--rings", type=int, default=72)
    parser.add_argument("--fps", type=int, default=90)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=2560)
    parser.add_argument("--out", type=Path, default=Path("outputs/ring_escape_video/ring_escape_30s_2k90.mp4"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--codec", choices=("h264_nvenc", "libx264"), default="h264_nvenc")
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--reuse-simulation", action="store_true")
    parser.add_argument("--mux-only", action="store_true")
    args = parser.parse_args()
    if args.width % 2 or args.height % 2 or args.width * 16 != args.height * 9:
        raise SystemExit("视频尺寸必须是偶数，并保持 9:16 竖屏比例")
    if args.duration < args.time_limit + 1.8:
        raise ValueError("duration 必须至少包含 time-limit 和 1.8 秒结算时间")
    config = ArenaConfig(seed=args.seed, duration=args.duration, time_limit=args.time_limit,
                         fps=args.fps, ring_count=args.rings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    work = args.out.parent / (args.out.stem + "_data")
    work.mkdir(parents=True, exist_ok=True)
    result = SimulationResult.load(work) if args.reuse_simulation else simulate(config)
    if result.config != config:
        raise ValueError("缓存物理参数与本次命令不同，请重新运行模拟")
    result.save_json(work / "simulation.json")
    np.savez_compressed(work / "states.npz", states=result.states, ring_angles=result.ring_angles,
                        ring_radii=result.ring_radii, progress=result.progress)
    renderer = Renderer(result, args.width, args.height)
    for at in (1.0, result.duration * 0.5, max(0, result.duration - 2)):
        index = min(len(result.states) - 1, round(at * config.fps))
        cv2.imwrite(str(work / f"preview_{at:.1f}s.jpg"), renderer.frame(index), [cv2.IMWRITE_JPEG_QUALITY, 97])
    export = {"width": args.width, "height": args.height, "fps": args.fps, "duration": result.duration,
              "time_limit": args.time_limit, "outcome": result.outcome,
              "frames": len(result.states), "codec": args.codec, "simulation": str(work / "simulation.json")}
    (work / "export.json").write_text(json.dumps(export, indent=2), encoding="utf-8")
    print(f"simulation: {len(result.events)} escapes, {len(result.collisions)} collisions, {result.duration:.2f}s", flush=True)
    if args.preview_only:
        return
    audio = work / "soundtrack.wav"
    make_audio(audio, result)
    if args.mux_only:
        if not args.reuse_simulation:
            raise ValueError("合并现有分段时必须同时指定 --reuse-simulation")
        mux_parts(result, args.out, audio, args.workers)
    else:
        encode(result, args.out, audio, args.width, args.height, args.workers, args.codec)
    print(f"output: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
