import cv2
import numpy as np
from .features import contour_features
from .preprocess import preprocess_frame


def candidate_mask(gray: np.ndarray, foreground: np.ndarray | None = None, min_area: int = 20) -> np.ndarray:
    """Build a candidate mask robust to uneven vapor, glare, and sensor noise."""
    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        41,
        -5,
    )
    _, high = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.bitwise_or(mask, high)
    if foreground is not None:
        mask = cv2.bitwise_and(mask, foreground)

    kernel_open = np.ones((2, 2), np.uint8)
    kernel_close = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    return mask


class TemporalBackgroundSubtractor:
    """Thin wrapper around MOG2 tuned for faint bright track candidates."""

    def __init__(self, history: int = 80, var_threshold: float = 18.0, learning_rate: float = 0.01):
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=False,
        )
        self.learning_rate = learning_rate

    def apply(self, gray: np.ndarray) -> np.ndarray:
        foreground = self.model.apply(gray, learningRate=self.learning_rate)
        _, foreground = cv2.threshold(foreground, 200, 255, cv2.THRESH_BINARY)
        foreground = cv2.medianBlur(foreground, 3)
        return foreground


def detect_tracks(
    frame_file: str,
    frame: np.ndarray,
    min_area: int = 20,
    min_aspect_ratio: float = 1.8,
    foreground: np.ndarray | None = None,
    frame_index: int = -1,
    max_area: int = 20000,
):
    gray = preprocess_frame(frame)
    if foreground is not None and foreground.shape != gray.shape:
        foreground = cv2.resize(foreground, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask = candidate_mask(gray, foreground=foreground, min_area=min_area)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    features = []
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = max(w, h) / max(1, min(w, h))
        if aspect_ratio < min_aspect_ratio:
            continue
        features.append(contour_features(frame_file, i, c, mask, gray, frame_index=frame_index))

    return features, mask


def draw_features(frame: np.ndarray, features):
    annotated = frame.copy()
    for f in features:
        cv2.rectangle(annotated, (f.x, f.y), (f.x + f.w, f.y + f.h), (0, 255, 0), 3)
        text = getattr(f, "event_id", None)
        suffix = f" #{text}" if text is not None else ""
        label = f"{f.label_rule}{suffix}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.9
        text_thickness = 2
        text_size, baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        text_x = f.x
        text_y = max(text_size[1] + baseline + 4, f.y - 8)
        cv2.rectangle(
            annotated,
            (text_x, text_y - text_size[1] - baseline - 6),
            (text_x + text_size[0] + 8, text_y + baseline),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (text_x + 4, text_y - 4),
            font,
            font_scale,
            (0, 255, 0),
            text_thickness,
            cv2.LINE_AA,
        )
    return annotated
