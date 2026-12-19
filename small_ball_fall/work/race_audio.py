from pathlib import Path
import csv
import json
import subprocess
import wave

import imageio_ffmpeg
import numpy as np


SAMPLE_RATE = 48000


def load_tracks(root, manifest_path=None, expected_count=12):
    manifest_path = manifest_path or root / "work" / "assets" / "album_music" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracks = manifest["tracks"]
    if len(tracks) != expected_count:
        raise ValueError(f"需要{expected_count}首已记录来源的录音")
    if len({track["title"] for track in tracks}) != expected_count:
        raise ValueError("歌单中存在重复歌曲名称")
    for track in tracks:
        if not (root / track["local_path"]).is_file():
            raise FileNotFoundError(track["local_path"])
        if not (root / track["cover_path"]).is_file():
            raise FileNotFoundError(track["cover_path"])
    return tracks


def decode_track(root, track):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(root / track["local_path"]),
               "-map", "0:a:0", "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    samples = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2).copy()
    if len(samples) < SAMPLE_RATE * 10 or not np.isfinite(samples).all():
        raise ValueError(f"无效录音：{track['title']}")
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(samples)))
    if rms < 0.00001:
        raise ValueError(f"录音静音：{track['title']}")
    samples *= min(0.16 / rms, 0.92 / peak)
    return samples


def compose_audio(root, tracks, events, frames, fps, output_path, timeline_path):
    # 用逐帧领先事件决定每个音频采样所属的歌曲。
    length = round(frames / fps * SAMPLE_RATE)
    mixed = np.empty((length, 2), dtype=np.float32)
    buffers = [decode_track(root, track) for track in tracks]
    cursors = [int(SAMPLE_RATE * 8) for _ in tracks]
    rows = []
    for index, event in enumerate(events):
        first = round(event["frame"] / fps * SAMPLE_RATE)
        next_frame = events[index + 1]["frame"] if index + 1 < len(events) else frames
        last = round(next_frame / fps * SAMPLE_RATE)
        ball = event["leader"]
        buffer = buffers[ball]
        take = last - first
        cursor = cursors[ball] % len(buffer)
        offsets = (np.arange(take, dtype=np.int64) + cursor) % len(buffer)
        mixed[first:last] = buffer[offsets]
        # 每次交接在边界两侧各淡化4ms，歌曲归属与领先帧完全一致。
        fade = min(round(0.004 * SAMPLE_RATE), take // 2)
        if fade:
            mixed[first:first + fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            mixed[last - fade:last] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        cursors[ball] += take
        rows.append({"start_frame": event["frame"], "end_frame_exclusive": next_frame,
                     "start_seconds": event["frame"] / fps, "end_seconds": next_frame / fps,
                     "ball_number": ball + 1, "title": tracks[ball]["title"],
                     "source_start_seconds": cursor / SAMPLE_RATE,
                     "source_url": tracks[ball]["source_url"]})
        if "reference_start_seconds" in tracks[ball]:
            rows[-1].update({"reference_segment_start_seconds": tracks[ball]["reference_start_seconds"],
                             "reference_segment_end_seconds": tracks[ball]["reference_end_seconds"],
                             "reference_playback_start_seconds": tracks[ball]["reference_start_seconds"] + cursor / SAMPLE_RATE})
    fade_out = min(SAMPLE_RATE, length)
    mixed[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)[:, None]
    pcm = np.clip(mixed * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(output_path), "wb") as target:
        target.setnchannels(2)
        target.setsampwidth(2)
        target.setframerate(SAMPLE_RATE)
        target.writeframes(pcm.tobytes())
    with timeline_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"sample_rate": SAMPLE_RATE, "channels": 2, "samples": length,
            "peak": float(np.max(np.abs(mixed))), "rms": float(np.sqrt(np.mean(mixed ** 2))),
            "used_tracks": sorted({event["leader"] for event in events})}


def write_credits(root, tracks, path):
    lines = ["小球下落音乐竞赛｜录音来源", "", f"{len(tracks)}个小球各自绑定下列真实录音。",
             "BGM由当时最靠下的小球决定；再次领跑时接续原歌曲播放进度。", "",
             "每个球体直接使用歌曲原名与对应歌曲或专辑的真实封面。", ""]
    for index, track in enumerate(tracks):
        lines.extend([f"{index+1:02d}. {track['title']}",
                      f"专辑：{track.get('album', '')}",
                      f"作者：{track['author'] or '来源未注明'}", f"录音：{track['source_url']}",
                      f"许可：{track['license_url']}", f"封面：{track['cover_source_url']}",
                      f"封面对应依据：{track['cover_match_basis']}", ""])
    lines.extend(["地形、动画和生成程序由本次任务编写生成。", "封面按各首录音对应的原歌曲或专辑来源列出。"])
    path.write_text("\n".join(lines), encoding="utf-8")
