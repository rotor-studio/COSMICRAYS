import cv2
import numpy as np

from cloud_chamber_cv.features import contour_features, rule_probabilities


def _single_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert contours
    return contours[0]


def test_contour_features_measure_long_straight_track():
    gray = np.zeros((80, 220), dtype=np.uint8)
    mask = np.zeros_like(gray)
    cv2.line(gray, (10, 40), (200, 42), 230, 2)
    cv2.line(mask, (10, 40), (200, 42), 255, 2)

    feature = contour_features("frame.png", 0, _single_contour(mask), mask, gray, frame_index=3)

    assert feature.frame_index == 3
    assert feature.length_px > 150
    assert feature.average_thickness > 1
    assert feature.straightness > 0.85
    assert feature.aspect_ratio > 20
    assert -10 <= feature.orientation_deg <= 10
    assert feature.visual_inference is True


def test_rule_probabilities_are_normalized_and_conservative():
    probs = rule_probabilities(length_px=220, thickness_proxy=3, straightness=0.95)

    assert set(probs) == {"alpha_like", "beta_like", "muon_like", "unknown"}
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert probs["muon_like"] == max(probs.values())
