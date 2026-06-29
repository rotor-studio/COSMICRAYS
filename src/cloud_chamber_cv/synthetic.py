from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _draw_polyline(frame: np.ndarray, points: np.ndarray, thickness: int, intensity: int) -> None:
    cv2.polylines(frame, [points.astype(np.int32)], False, (intensity, intensity, intensity), thickness, cv2.LINE_AA)


def generate_synthetic_frames(out_dir: str | Path, count: int = 30, size: tuple[int, int] = (320, 240), seed: int = 5) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to write synthetic frames into non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    width, height = size

    for idx in range(count):
        base = rng.normal(32, 6, (height, width)).clip(0, 255).astype(np.uint8)
        haze = cv2.GaussianBlur(rng.normal(0, 20, (height, width)).astype(np.float32), (0, 0), 18)
        frame = np.clip(base.astype(np.float32) + haze, 0, 255).astype(np.uint8)

        if 3 <= idx <= 8:
            _draw_polyline(frame, np.array([[35, 60], [120, 62], [210, 66], [300, 70]]), 2, 235)
        if 11 <= idx <= 15:
            _draw_polyline(frame, np.array([[70, 150], [95, 146], [130, 153], [165, 139], [205, 150]]), 1, 225)
        if 19 <= idx <= 22:
            _draw_polyline(frame, np.array([[210, 40], [235, 48], [260, 56]]), 7, 245)

        color = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(out_dir / f"frame_{idx:06d}.png"), color)
    return out_dir
