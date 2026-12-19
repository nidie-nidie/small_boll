from __future__ import annotations

from pathlib import Path
import wave

import numpy as np


SAMPLE_RATE = 44100


def _frequency(note):
    return 440 * 2 ** ((note - 69) / 12)


def _note(note, duration, velocity=0.2):
    time = np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE
    frequency = _frequency(note)
    tone = np.sin(2 * np.pi * frequency * time + 1.6 * np.sin(2 * np.pi * frequency * 2 * time) * np.exp(-time * 14))
    tone += 0.15 * np.sin(2 * np.pi * frequency * 3 * time)
    envelope = (1 - np.exp(-time * 400)) * np.exp(-time * 9)
    return tone * envelope * velocity


def make_audio(path: Path, result):
    duration = result.duration
    count = round(duration * SAMPLE_RATE)
    audio = np.zeros((count, 2), dtype=np.float64)
    rng = np.random.default_rng(result.config.seed)
    beat = 60 / 144
    chords = [(57, 60, 64, 67), (53, 57, 60, 64), (60, 64, 67, 71), (55, 59, 62, 67)]

    def mix(sound, time, pan=0.0):
        start = round(time * SAMPLE_RATE)
        if start >= count or start < 0:
            return
        end = min(count, start + len(sound))
        gains = np.sqrt(np.array((1 - pan, 1 + pan)) * 0.5)
        audio[start:end] += sound[:end - start, None] * gains[None, :]

    for half in range(int(duration / (beat / 2)) + 1):
        at = half * beat / 2
        chord = chords[(half // 8) % len(chords)]
        note = chord[(half * 3 + half // 8) % 4] + 12
        mix(_note(note, 0.36, 0.10), at, (-1 if half % 2 else 1) * 0.25)
        if half % 2 == 0:
            time = np.arange(round(0.19 * SAMPLE_RATE)) / SAMPLE_RATE
            phase = 2 * np.pi * (45 * time + 70 * (1 - np.exp(-time * 30)) / 30)
            mix(np.sin(phase) * np.exp(-time * 23) * 0.33, at)
            mix(_note(chord[0] - 12, 0.30, 0.17), at)
        if half % 4 == 2:
            noise = rng.normal(0, 1, round(SAMPLE_RATE * 0.11))
            high = noise - np.roll(noise, 1)
            mix(high * np.exp(-np.linspace(0, 8, len(high))) * 0.042, at, 0.08)
        noise = rng.normal(0, 1, round(SAMPLE_RATE * 0.035))
        mix((noise - np.roll(noise, 1)) * np.exp(-np.linspace(0, 9, len(noise))) * 0.013,
            at, (-1 if half % 2 else 1) * 0.45)

    for index, collision in enumerate(result.collisions):
        chord = chords[int(collision.time / (beat * 4)) % len(chords)]
        note = chord[(index + index // 7) % 4] + 12
        strength = 0.07 + collision.strength * 0.075
        pan = float(np.clip((collision.x - 270) / 320, -0.65, 0.65))
        mix(_note(note, 0.32, strength), collision.time, pan)

    for event in result.events:
        chord = chords[int(event.time / (beat * 4)) % len(chords)]
        for step in range(3):
            mix(_note(chord[step] + 24, 0.28, 0.11 - step * 0.012), event.time + step * 0.018,
                -0.25 + step * 0.25)
        noise = rng.normal(0, 1, round(SAMPLE_RATE * 0.065))
        mix(noise * np.exp(-np.linspace(0, 8, len(noise))) * 0.022, event.time)

    for before in range(5, 0, -1):
        at = result.config.time_limit - before
        if 0 <= at < result.finished_at:
            mix(_note(88 if before <= 3 else 81, 0.12, 0.11), at)

    if result.outcome == "success":
        at = result.events[-1].time
        for index, note in enumerate((69, 72, 76, 79, 81)):
            mix(_note(note, 0.65, 0.18), at + index * 0.07, -0.3 + index * 0.15)
    elif result.outcome == "timeout":
        for index, note in enumerate((57, 53, 45)):
            mix(_note(note, 0.6, 0.20), result.config.time_limit + index * 0.12)

    delay = round(beat * 0.75 * SAMPLE_RATE)
    audio[delay:] += audio[:-delay, ::-1].copy() * 0.16
    peak = float(np.max(np.abs(audio)))
    audio *= 0.90 / max(peak, 0.9)
    fade = min(count, round(SAMPLE_RATE * 0.55))
    audio[-fade:] *= np.linspace(1, 0, fade)[:, None]
    encoded = np.int16(np.clip(audio, -1, 1) * 32767)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(encoded.tobytes())
