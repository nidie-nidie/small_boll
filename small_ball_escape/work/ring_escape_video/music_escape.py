from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import signal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from work.ring_escape_video.generate_sample import encode, mux_parts
from work.ring_escape_video.ring_escape_audio import SAMPLE_RATE, _note
from work.ring_escape_video.ring_escape_physics import ArenaConfig, SimulationResult, simulate
from work.ring_escape_video.ring_escape_render import Renderer


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "assets" / "upbeat_energetic_rock.mp3"
CLEAR_SECONDS = 0.22


def decode_music(path):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
               "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"]
    result = subprocess.run(command, capture_output=True, check=True)
    audio = np.frombuffer(result.stdout, dtype=np.float32).reshape((-1, 2)).copy()
    if len(audio) < SAMPLE_RATE * 40 or not np.isfinite(audio).all():
        raise ValueError("输入音乐必须是至少 40 秒的有效音频")
    return audio


def analyze_music(audio):
    hop = 441
    mono = audio.mean(axis=1)
    downsampled = signal.resample_poly(mono, 1, 4)
    _, times, spectrum = signal.stft(downsampled, SAMPLE_RATE / 4, nperseg=1024, noverlap=768,
                                     boundary=None)
    magnitudes = np.abs(spectrum)
    flux = np.maximum(0, np.diff(magnitudes, axis=1)).sum(axis=0)
    flux = np.concatenate(([0], flux))
    prominent = float(np.percentile(flux, 72))
    peaks, _ = signal.find_peaks(flux, distance=round(0.19 / (times[1] - times[0])),
                                prominence=max(1e-7, prominent * 0.45))
    onsets = times[peaks]
    blocks = mono[:len(mono) // hop * hop].reshape((-1, hop))
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    block_times = np.arange(len(rms)) * hop / SAMPLE_RATE
    # 固定长度高能窗口用来选取器乐高潮，结构判定不依赖曲名。
    window = 3000
    energy = np.convolve(rms, np.ones(window) / window, mode="valid")
    possible = block_times[:len(energy)]
    valid = (possible > 8) & (possible < len(audio) / SAMPLE_RATE - 33)
    candidates = np.where(valid)[0]
    best = int(candidates[np.argmax(energy[candidates])])
    offset = float(possible[best])
    onset_near = onsets[(onsets >= offset - 0.2) & (onsets <= offset + 0.5)]
    if len(onset_near):
        offset = float(onset_near[np.argmin(abs(onset_near - offset))])
    # 节拍估计只用于节奏检索和说明，渲染时间来自真实物理。
    centered = flux - flux.mean()
    correlation = signal.correlate(centered, centered, mode="full", method="fft")[len(centered) - 1:]
    step = float(times[1] - times[0])
    lags = np.arange(math.ceil(60 / 180 / step), math.floor(60 / 95 / step))
    lag = int(lags[np.argmax(correlation[lags])])
    tempo = float(60 / (lag * step))
    return {"duration": len(audio) / SAMPLE_RATE, "tempo_estimate_bpm": tempo,
            "high_energy_offset": offset, "onsets": onsets.tolist(),
            "energy_selection": "30 秒窗口均方根振幅排序，限制在开头 8 秒之后，吸附到附近起音"}


def choose_candidate(work, music_analysis):
    work.mkdir(parents=True, exist_ok=True)
    records = []
    results = []
    onsets = np.asarray(music_analysis["onsets"])
    source_offset = music_analysis["high_energy_offset"]
    for seed in (20261216, 20261218, 20261219):
        config = ArenaConfig(seed=seed)
        result = simulate(config)
        event_times = np.array([event.time for event in result.events])
        gap = float(np.diff(np.concatenate(([0.0], event_times))).max()) if len(event_times) else 30.0
        successful = result.outcome == "success"
        windows = []
        # 起音配准只调整原曲截取位置，不修改事件时刻或球体路径。
        for offset in np.arange(max(0, source_offset - 1.5), source_offset + 1.5, 0.01):
            if offset + result.duration > music_analysis["duration"]:
                continue
            targets = offset + event_times
            distances = np.min(abs(targets[:, None] - onsets[None, :]), axis=1)
            bonus = math.exp(-min(abs(onsets - (offset + result.finished_at))) / 0.04) if successful else 0
            match = float(np.mean(np.exp(-distances / 0.035)))
            windows.append((match + bonus * 0.18, offset, float(np.mean(distances)), match))
        matched, offset, mean_error, match = max(windows)
        score = (100 if successful else 0) + len(event_times) * 0.1 + matched * 8 - gap * 1.8
        record = {"seed": seed, "outcome": result.outcome, "duration": result.duration,
                  "finished_at": result.finished_at, "escapes": len(event_times),
                  "collisions": len(result.collisions), "maximum_escape_interval": gap,
                  "score": score, "source_offset": float(offset),
                  "onset_mean_distance_seconds": mean_error, "onset_match_score": match}
        results.append(result)
        records.append(record)
        print(json.dumps(record), flush=True)
    winner = int(np.argmax([record["score"] for record in records]))
    selection = {"candidates": records, "chosen": records[winner], "music_analysis": music_analysis}
    (work / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    return results[winner], selection


def clear_envelope(result, sample_count, sample_rate=SAMPLE_RATE):
    gate = np.zeros(sample_count, dtype=np.float32)
    windows = []
    for event in result.events:
        start = min(sample_count, round(event.time * sample_rate))
        end = min(sample_count, round((event.time + CLEAR_SECONDS) * sample_rate))
        gate[start:end] = 1
        windows.append((start, end))
    if result.outcome == "success":
        start = round(result.finished_at * sample_rate)
        gate[start:] = 1
    # 3 毫秒攻击和 12 毫秒释放让切换清楚，同时避免硬切爆音。
    attack = max(1, round(0.003 * sample_rate))
    release = max(1, round(0.012 * sample_rate))
    binary = gate.copy()
    edges = np.diff(np.pad(binary, (1, 1)))
    starts = np.where(edges > 0)[0]
    ends = np.where(edges < 0)[0]
    for start, end in zip(starts, ends):
        size = min(attack, end - start)
        gate[start:start + size] = np.minimum(gate[start:start + size], np.linspace(0, 1, size))
        if end < sample_count:
            size = min(release, sample_count - end)
            gate[end:end + size] = np.maximum(gate[end:end + size], np.linspace(1, 0, size))
    return gate


def make_music_audio(path, result, source_audio, source_offset):
    count = round(result.duration * SAMPLE_RATE)
    start = round(source_offset * SAMPLE_RATE)
    clean = source_audio[start:start + count].astype(np.float64)
    if len(clean) != count:
        raise ValueError("所选音乐片段无法覆盖完整视频")
    rms = float(np.sqrt(np.mean(clean ** 2)))
    if rms < 1e-5:
        raise ValueError("所选音乐片段没有有效响度")
    clean *= min(0.17 / rms, 0.82 / np.max(abs(clean)))
    lowpass = signal.butter(4, 1050, fs=SAMPLE_RATE, output="sos")
    muffled = signal.sosfilt(lowpass, clean, axis=0)
    crushed = np.round(np.tanh(muffled * 7.5) * 28) / 28
    held = np.repeat(crushed[::7], 7, axis=0)[:count]
    damaged = signal.sosfilt(signal.butter(2, 1550, fs=SAMPLE_RATE, output="sos"), held, axis=0)
    damaged *= 0.077 / max(1e-8, float(np.sqrt(np.mean(damaged ** 2))))
    rng = np.random.default_rng(result.config.seed)
    static = signal.sosfilt(signal.butter(2, (350, 3500), btype="bandpass", fs=SAMPLE_RATE, output="sos"),
                            rng.normal(0, 1, (count, 2)), axis=0) * 0.004
    damaged += static
    gate = clear_envelope(result, count)
    # 连续时间轴上的两条音色互相切换，歌曲不会暂停或重新起播。
    switched = damaged * (1 - gate[:, None]) + clean * gate[:, None]
    effects = np.zeros_like(switched)

    def mix(sound, at, pan=0):
        begin = round(at * SAMPLE_RATE)
        end = min(count, begin + len(sound))
        if end > begin:
            gains = np.sqrt(np.array((1 - pan, 1 + pan)) * 0.5)
            effects[begin:end] += sound[:end - begin, None] * gains

    for collision in result.collisions:
        mix(_note(76, 0.10, 0.016 * collision.strength), collision.time,
            float(np.clip((collision.x - 270) / 350, -0.6, 0.6)))
    for event in result.events:
        duration = 0.055
        time = np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE
        click = np.sin(2 * np.pi * (1200 * time + 6000 * time ** 2)) * np.exp(-time * 110) * 0.018
        mix(click, event.time)
    fade = round(0.04 * SAMPLE_RATE)
    ending = round(0.55 * SAMPLE_RATE)
    switched[:fade] *= np.linspace(0, 1, fade)[:, None]
    switched[-ending:] *= np.linspace(1, 0, ending)[:, None]
    output = switched + effects
    gain = min(1, 0.94 / max(1e-8, np.max(abs(output))))
    output *= gain
    import wave
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(np.int16(np.clip(output, -1, 1) * 32767).tobytes())
    np.savez_compressed(path.parent / "audio_gate.npz", clear_gain=gate)
    sample_times = np.arange(count) / SAMPLE_RATE
    transient_fade = (sample_times > 0.06) & (sample_times < result.duration - 0.60)
    dirty_region = (gate < 0.001) & transient_fade
    clean_region = (gate > 0.999) & transient_fade
    dirty_error = float(np.sqrt(np.mean((switched[dirty_region] - damaged[dirty_region]) ** 2)))
    clean_error = float(np.sqrt(np.mean((switched[clean_region] - clean[clean_region]) ** 2)))
    if dirty_error > 1e-8 or clean_error > 1e-8:
        raise AssertionError("音色切换未正确采用圈内和破环音轨")
    report = {"mode": "muffled_inside_clean_escape", "source_offset": source_offset,
              "source_file": str(SOURCE.resolve()), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "sample_rate": SAMPLE_RATE, "samples": count, "duration": count / SAMPLE_RATE,
              "clear_hold_seconds": CLEAR_SECONDS, "clean_fraction": float(np.mean(gate > 0.99)),
              "muffled_fraction": float(np.mean(gate < 0.01)), "clean_error": clean_error,
              "muffled_error": dirty_error, "peak": float(np.max(abs(output))),
              "clean_track_rms": float(np.sqrt(np.mean(clean ** 2))),
              "muffled_track_rms": float(np.sqrt(np.mean(damaged ** 2))),
              "events": [{"ring": event.ring_index + 1, "at": event.time,
                           "clear_until": min(result.duration, event.time + CLEAR_SECONDS)} for event in result.events]}
    (path.parent / "music_mix.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Create a distorted-inside, clear-escape music video")
    parser.add_argument("--out", type=Path, default=Path("outputs/ring_escape_video/ring_escape_music_2k90.mp4"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-simulation", action="store_true")
    parser.add_argument("--mux-only", action="store_true")
    args = parser.parse_args()
    work = args.out.parent / (args.out.stem + "_data")
    work.mkdir(parents=True, exist_ok=True)
    music = decode_music(SOURCE)
    if args.reuse_simulation:
        result = SimulationResult.load(work)
        selection = json.loads((work / "selection.json").read_text(encoding="utf-8"))
    else:
        analysis = analyze_music(music)
        print(json.dumps({key: value for key, value in analysis.items() if key != "onsets"}), flush=True)
        result, selection = choose_candidate(work, analysis)
        result.save_json(work / "simulation.json")
        np.savez_compressed(work / "states.npz", states=result.states, ring_angles=result.ring_angles,
                            ring_radii=result.ring_radii, progress=result.progress)
    mix = make_music_audio(work / "soundtrack.wav", result, music, selection["chosen"]["source_offset"])
    source = json.loads(SOURCE.with_name("music_source.json").read_text(encoding="utf-8"))
    (work / "music_source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    renderer = Renderer(result, 1440, 2560)
    for at in (1, result.duration * 0.5, result.finished_at):
        frame = min(len(result.states) - 1, round(at * result.config.fps))
        cv2.imwrite(str(work / f"preview_{at:.2f}s.jpg"), renderer.frame(frame))
    export = {"width": 1440, "height": 2560, "fps": result.config.fps, "duration": result.duration,
              "time_limit": result.config.time_limit, "outcome": result.outcome,
              "frames": len(result.states), "codec": "h264_nvenc", "simulation": str(work / "simulation.json"),
              "audio_mode": mix["mode"], "music_title": source["title"], "music_license_url": source["license_url"]}
    (work / "export.json").write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"chosen": selection["chosen"], "clear_fraction": mix["clean_fraction"]}), flush=True)
    if args.prepare_only:
        return
    if args.mux_only:
        mux_parts(result, args.out, work / "soundtrack.wav", args.workers)
    else:
        encode(result, args.out, work / "soundtrack.wav", 1440, 2560, args.workers, "h264_nvenc")
    print(f"output: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
