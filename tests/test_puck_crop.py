import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hockey_research"))
import puck_crop as PC  # noqa: E402


def test_crop_box_clamps_inside_frame():
    assert PC.crop_box(10, 10, 448, 1280, 720) == (0, 0, 448, 448)
    assert PC.crop_box(1275, 715, 448, 1280, 720) == (832, 272, 1280, 720)
    x0, y0, x1, y1 = PC.crop_box(640, 360, 448, 1280, 720)
    assert (x1 - x0, y1 - y0) == (448, 448) and x0 == 416 and y0 == 136


def _run(pucks, refresh=8, hit_crop=True):
    """pucks: list of (x, y) or None per sample at 30 fps; returns modes."""
    fr = np.zeros((720, 1280, 3), np.uint8)
    tr = PC.PuckCropTracker(refresh=refresh)
    modes = []
    for i, p in enumerate(pucks):
        def full(_f, p=p):
            return [(p[0], p[1], 0.5)] if p else []

        def crop(_c, p=p, box=None):
            return []
        cur = {}

        def crop_fn(c, p=p, i=i):
            if not p or not hit_crop:
                return []
            x0, y0, _, _ = tr.window(1280, 720)
            return [(p[0] - x0, p[1] - y0, 0.5)] if 0 <= p[0] - x0 < c.shape[1] and 0 <= p[1] - y0 < c.shape[0] else []

        _, m = PC.step(tr, i / 30.0, fr, full, crop_fn)
        modes.append(m)
    return modes, tr


def test_acquire_then_follow_with_crops():
    pucks = [(300 + 6 * i, 400) for i in range(20)]
    modes, tr = _run(pucks)
    assert modes[0] == "full" and modes[1:9] == ["crop"] * 8
    assert modes[9] == "full"  # periodic refresh after 8 crops
    assert tr.stats["crop_miss"] == 0


def test_lost_puck_falls_back_to_full_same_frame_then_reacquires():
    pucks = [(300 + 6 * i, 400) for i in range(4)] + [None, None, None, None, None] + [(500, 300)] * 3
    modes, _ = _run(pucks, refresh=50)
    assert modes[4] == "crop+full"          # crop missed, full recovered the sample
    assert modes[5] == "full"               # track dropped after a full-frame miss
    assert modes[9] == "full"               # reacquire
    assert modes[10] == "crop"


def test_gap_longer_than_max_forces_full():
    tr = PC.PuckCropTracker()
    tr.update(0.0, [(100, 100, 0.6)], "full")
    assert tr.plan(0.2) == "crop"
    assert tr.plan(0.9) == "full"


def test_low_conf_never_seeds_track():
    tr = PC.PuckCropTracker()
    tr.update(0.0, [(100, 100, 0.10)], "full")
    assert tr.last is None
