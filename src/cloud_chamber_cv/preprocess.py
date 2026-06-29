import cv2
import numpy as np


def to_gray(frame: np.ndarray) -> np.ndarray:
    if len(frame.shape) == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size))
    return clahe.apply(gray)


def preprocess_frame(frame: np.ndarray, blur: int = 3) -> np.ndarray:
    gray = to_gray(frame)
    enhanced = enhance_contrast(gray)
    if blur and blur > 1:
        enhanced = cv2.GaussianBlur(enhanced, (blur, blur), 0)
    return enhanced
