"""Tracked-window puck detection: full-frame only to (re)acquire, a small native-resolution crop to follow.

First principles: the puck is ballistic/continuous, so once found it is within v*dt of its last position.
A 448px crop at native scale costs (448/960)^2 = 22% of a full-frame pass and keeps more pixels on the puck
(scale 1.0 vs 0.75). Full frames run only when there is no track, the crop misses, or on a periodic refresh
(re-centres a false lock, catches a different puck).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

Det = tuple[float, float, float]  # x, y, score (frame px)


def crop_box(cx: float, cy: float, size: int, w: int, h: int) -> tuple[int, int, int, int]:
    """size x size window centred on (cx, cy), shifted to stay inside the frame (clipped if frame is smaller)."""
    s = int(min(size, w, h))
    x0 = int(round(min(max(cx - s / 2.0, 0), w - s)))
    y0 = int(round(min(max(cy - s / 2.0, 0), h - s)))
    return x0, y0, x0 + s, y0 + s


@dataclass
class PuckCropTracker:
    crop: int = 448
    refresh: int = 8            # forced full-frame every N sampled frames while tracking
    max_gap_s: float = 0.40     # longer than this since the last hit -> reacquire on a full frame
    min_conf: float = 0.15      # hits below this never seed a track
    last: Optional[tuple[float, float, float]] = None  # x, y, t
    since_full: int = 0
    stats: dict = field(default_factory=lambda: {"full": 0, "crop": 0, "crop_hit": 0, "crop_miss": 0})

    def plan(self, t: float) -> str:
        if self.last is None or (t - self.last[2]) > self.max_gap_s or self.since_full >= self.refresh:
            return "full"
        return "crop"

    def window(self, w: int, h: int) -> tuple[int, int, int, int]:
        assert self.last is not None
        return crop_box(self.last[0], self.last[1], self.crop, w, h)

    def update(self, t: float, dets: list[Det], mode: str) -> None:
        best = max(dets, key=lambda d: d[2]) if dets else None
        if mode == "full":
            self.since_full = 0
        else:
            self.since_full += 1
        if best is not None and best[2] >= self.min_conf:
            self.last = (best[0], best[1], t)
        elif mode == "full":
            self.last = None


def step(
    tracker: PuckCropTracker,
    t: float,
    frame,
    predict_full: Callable[[object], list[Det]],
    predict_crop: Callable[[object], list[Det]],
) -> tuple[list[Det], str]:
    """One sampled frame. Returns (detections in frame px, mode used: 'full' | 'crop' | 'crop+full')."""
    h, w = frame.shape[:2]
    mode = tracker.plan(t)
    if mode == "crop":
        x0, y0, x1, y1 = tracker.window(w, h)
        tracker.stats["crop"] += 1
        dets = [(x + x0, y + y0, s) for x, y, s in predict_crop(frame[y0:y1, x0:x1])]
        if any(d[2] >= tracker.min_conf for d in dets):
            tracker.stats["crop_hit"] += 1
            tracker.update(t, dets, "crop")
            return dets, "crop"
        tracker.stats["crop_miss"] += 1
        # Crop lost it: recover on the full frame this same sample so recall never drops below baseline.
        tracker.stats["full"] += 1
        full = predict_full(frame)
        tracker.update(t, full, "full")
        return full, "crop+full"
    tracker.stats["full"] += 1
    dets = predict_full(frame)
    tracker.update(t, dets, "full")
    return dets, "full"
