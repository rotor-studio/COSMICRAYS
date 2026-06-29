#!/usr/bin/env python3
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


SOUNDS = {
    "alpha_like": {"freq": 180.0, "duration": 0.12, "gain": 0.22, "wave": "saw"},
    "beta_like": {"freq": 560.0, "duration": 0.06, "gain": 0.14, "wave": "square"},
    "muon_like": {"freq": 920.0, "duration": 0.08, "gain": 0.16, "wave": "sine"},
    "unknown": {"freq": 360.0, "duration": 0.05, "gain": 0.10, "wave": "triangle"},
}


def _video_duration(video_path: Path) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return float(frames / fps), float(fps)


def _tone(freq: float, duration: float, sample_rate: int, gain: float, wave_kind: str) -> np.ndarray:
    count = max(1, int(duration * sample_rate))
    t = np.arange(count, dtype=np.float32) / sample_rate
    phase = 2.0 * np.pi * freq * t
    if wave_kind == "square":
        signal = np.sign(np.sin(phase))
    elif wave_kind == "saw":
        signal = 2.0 * ((freq * t) % 1.0) - 1.0
    elif wave_kind == "triangle":
        signal = 2.0 * np.abs(2.0 * ((freq * t) % 1.0) - 1.0) - 1.0
    else:
        signal = np.sin(phase)

    attack = max(1, int(0.006 * sample_rate))
    release = max(1, int(0.025 * sample_rate))
    envelope = np.ones(count, dtype=np.float32)
    envelope[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
    envelope[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)
    return signal.astype(np.float32) * envelope * gain


def render_audio(events_csv: Path, video_path: Path, out_wav: Path, sample_rate: int, max_events_per_frame: int) -> None:
    duration, fps = _video_duration(video_path)
    df = pd.read_csv(events_csv)
    audio = np.zeros(int((duration + 0.2) * sample_rate), dtype=np.float32)

    if "first_frame_index" not in df.columns:
        raise SystemExit("CSV must contain first_frame_index.")

    frame_counts: dict[int, int] = {}
    for row in df.sort_values("first_frame_index").itertuples(index=False):
        frame = int(getattr(row, "first_frame_index"))
        frame_counts[frame] = frame_counts.get(frame, 0) + 1
        if frame_counts[frame] > max_events_per_frame:
            continue

        label = getattr(row, "label_rule", "unknown")
        confidence = float(getattr(row, "label_rule_confidence", 0.5) or 0.5)
        cfg = SOUNDS.get(label, SOUNDS["unknown"])
        gain = cfg["gain"] * max(0.35, min(1.0, confidence))
        tone = _tone(cfg["freq"], cfg["duration"], sample_rate, gain, cfg["wave"])
        start = int((frame / fps) * sample_rate)
        end = min(len(audio), start + len(tone))
        audio[start:end] += tone[: end - start]

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.98:
        audio = audio / peak * 0.98
    pcm = (audio * 32767.0).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists():
        raise SystemExit(f"Refusing to overwrite existing file: {out_wav}")
    with wave.open(str(out_wav), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())
    print(f"Wrote audio: {out_wav}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render synthetic detection sounds from an events CSV.")
    parser.add_argument("--events-csv", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out-wav", required=True)
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--max-events-per-frame", type=int, default=6)
    args = parser.parse_args()

    render_audio(
        Path(args.events_csv),
        Path(args.video),
        Path(args.out_wav),
        args.sample_rate,
        args.max_events_per_frame,
    )


if __name__ == "__main__":
    main()
