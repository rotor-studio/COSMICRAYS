from dataclasses import dataclass, asdict
import cv2
import numpy as np
from skimage.morphology import skeletonize

LABELS = ("alpha_like", "beta_like", "muon_like", "unknown")


@dataclass
class TrackFeatures:
    frame_file: str
    frame_index: int
    contour_id: int
    x: int
    y: int
    w: int
    h: int
    area: float
    length_px: float
    average_thickness: float
    thickness_proxy: float
    brightness: float
    mean_intensity: float
    aspect_ratio: float
    straightness: float
    curvature_roughness: float
    orientation_deg: float
    duration_frames: int
    label_rule: str
    label_rule_confidence: float
    visual_inference: bool = True

    def to_dict(self):
        return asdict(self)


def classify_rule(length_px: float, thickness_proxy: float, straightness: float) -> str:
    probabilities = rule_probabilities(length_px, thickness_proxy, straightness)
    return max(probabilities, key=probabilities.get)


def rule_probabilities(length_px: float, thickness_proxy: float, straightness: float) -> dict[str, float]:
    """Conservative visual-inference baseline, not definitive particle ID."""
    scores = dict.fromkeys(LABELS, 0.05)

    if length_px >= 180:
        scores["muon_like"] += 0.35
    if straightness >= 0.78:
        scores["muon_like"] += 0.30
        scores["alpha_like"] += 0.10
    if thickness_proxy <= 10:
        scores["muon_like"] += 0.15
        scores["beta_like"] += 0.10

    if length_px <= 160:
        scores["alpha_like"] += 0.20
    if thickness_proxy >= 7:
        scores["alpha_like"] += 0.40
    if straightness >= 0.65:
        scores["alpha_like"] += 0.10

    if length_px >= 45:
        scores["beta_like"] += 0.15
    if straightness < 0.75:
        scores["beta_like"] += 0.35
    if 2 <= thickness_proxy <= 10:
        scores["beta_like"] += 0.10

    if max(scores.values()) < 0.45:
        scores["unknown"] += 0.50
    total = sum(scores.values())
    return {label: float(score / total) for label, score in scores.items()}


def _orientation_deg(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    pts = points.reshape(-1, 2).astype(np.float32)
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    vx, vy = vt[0]
    angle = np.degrees(np.arctan2(vy, vx))
    return float(((angle + 90.0) % 180.0) - 90.0)


def contour_features(
    frame_file: str,
    contour_id: int,
    contour,
    mask: np.ndarray,
    gray: np.ndarray,
    frame_index: int = -1,
    duration_frames: int = 1,
) -> TrackFeatures:
    x, y, w, h = cv2.boundingRect(contour)
    area = float(cv2.contourArea(contour))
    aspect_ratio = float(max(w, h) / max(1, min(w, h)))

    roi_mask = mask[y:y+h, x:x+w] > 0
    skeleton = skeletonize(roi_mask)
    length_px = float(np.count_nonzero(skeleton))
    average_thickness = float(np.count_nonzero(roi_mask) / max(length_px, 1.0))
    thickness_proxy = float(area / max(length_px, 1.0))

    diag = float((w*w + h*h) ** 0.5)
    straightness = float(diag / max(length_px, 1.0))
    straightness = max(0.0, min(1.0, straightness))
    curvature_roughness = float(1.0 - straightness)

    brightness = float(gray[y:y+h, x:x+w][roi_mask].mean()) if np.any(roi_mask) else 0.0
    probabilities = rule_probabilities(length_px, thickness_proxy, straightness)
    label = max(probabilities, key=probabilities.get)
    if probabilities[label] < 0.40:
        label = "unknown"

    return TrackFeatures(
        frame_file=frame_file,
        frame_index=frame_index,
        contour_id=contour_id,
        x=x,
        y=y,
        w=w,
        h=h,
        area=area,
        length_px=length_px,
        average_thickness=average_thickness,
        thickness_proxy=thickness_proxy,
        brightness=brightness,
        mean_intensity=brightness,
        aspect_ratio=aspect_ratio,
        straightness=straightness,
        curvature_roughness=curvature_roughness,
        orientation_deg=_orientation_deg(contour),
        duration_frames=duration_frames,
        label_rule=label,
        label_rule_confidence=float(probabilities[label]),
    )
