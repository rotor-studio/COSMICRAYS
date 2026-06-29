from __future__ import annotations

from dataclasses import asdict, dataclass, field


def _bbox(feature) -> tuple[int, int, int, int]:
    return (int(feature.x), int(feature.y), int(feature.x + feature.w), int(feature.y + feature.h))


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom else 0.0


def _center_distance(a, b) -> float:
    acx, acy = a.x + a.w / 2.0, a.y + a.h / 2.0
    bcx, bcy = b.x + b.w / 2.0, b.y + b.h / 2.0
    return float(((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5)


@dataclass
class TrackEvent:
    event_id: int
    detections: list = field(default_factory=list)

    def add(self, detection) -> None:
        setattr(detection, "event_id", self.event_id)
        self.detections.append(detection)

    @property
    def last(self):
        return self.detections[-1]

    @property
    def last_frame_index(self) -> int:
        return int(self.last.frame_index)

    def to_row(self) -> dict:
        first = self.detections[0]
        last = self.detections[-1]
        duration = int(last.frame_index - first.frame_index + 1) if first.frame_index >= 0 else len(self.detections)
        row = asdict(last)
        row["event_id"] = self.event_id
        row["first_frame_index"] = int(first.frame_index)
        row["last_frame_index"] = int(last.frame_index)
        row["duration_frames"] = duration
        row["detection_count"] = len(self.detections)
        for key in (
            "area",
            "length_px",
            "average_thickness",
            "thickness_proxy",
            "brightness",
            "mean_intensity",
            "aspect_ratio",
            "straightness",
            "curvature_roughness",
        ):
            row[key] = float(sum(getattr(d, key) for d in self.detections) / len(self.detections))
        return row


class EventTracker:
    def __init__(self, max_gap: int = 2, min_iou: float = 0.05, max_center_distance: float = 35.0):
        self.max_gap = max_gap
        self.min_iou = min_iou
        self.max_center_distance = max_center_distance
        self.events: list[TrackEvent] = []
        self._next_id = 1

    def update(self, detections: list, frame_index: int) -> list[TrackEvent]:
        active = [e for e in self.events if frame_index - e.last_frame_index <= self.max_gap]
        for detection in detections:
            best_event = None
            best_score = -1.0
            for event in active:
                overlap = _iou(_bbox(detection), _bbox(event.last))
                distance = _center_distance(detection, event.last)
                if overlap < self.min_iou and distance > self.max_center_distance:
                    continue
                score = overlap + max(0.0, 1.0 - distance / self.max_center_distance)
                if score > best_score:
                    best_event = event
                    best_score = score
            if best_event is None:
                best_event = TrackEvent(self._next_id)
                self._next_id += 1
                self.events.append(best_event)
                active.append(best_event)
            best_event.add(detection)
        return self.events

    def rows(self) -> list[dict]:
        return [event.to_row() for event in self.events]
