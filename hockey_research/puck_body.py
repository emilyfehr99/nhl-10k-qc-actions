"""Current-frame puck-body measurement.

A detector peak is only a puck observation when the pixel sits on a compact
dark puck body, or when that body is measured a short distance from the peak
on the same frame. Empty ice, stick blades, board graphics, and clothing are
not bodies. Predicted or interpolated coordinates are not created here.
"""
from __future__ import annotations

import numpy as np

# CGY f68 is a faint puck at contrast 48. Empty-ice smears measured 32 and 41.
MIN_CONTRAST = 46.0
MIN_CORE_AREA = 3
# Close-up pucks measured area up to 212. CGY f250 pants measured 262.
MAX_CORE_AREA = 220
MAX_CORE_SIDE = 22
SNAP_RADIUS_PX = 36.0
# A mark already on a clear puck is not moved onto a darker nearby stick.
CLEAR_PUCK_CONTRAST = 110.0
SNAP_CONTRAST_GAIN = 45.0
# Wide-shot board marks measured fill 0.42. Close-up pucks stayed at or above 0.77.
MIN_LARGE_FILL = 0.68
MIN_LARGE_ASPECT = 0.55
# Pants on CGY f250 had ice-ring fraction 0.08. Goal-mouth pucks measured 0.25-0.29.
MIN_ICE_RING = 0.25
# A peak inside a player box is kept only when the body is a dark puck near the box edge.
# MTL f442 jersey depth was 17 px. PIT f536 net puck depth was 5.4 px.
MAX_BOX_DEPTH_PX = 12.0
MIN_BOX_PUCK_CONTRAST = 160.0
# PIT f484-f500 airborne pucks measured contrast 200, side 5, run 6-8, ring >= 0.83.
# MTL f86 stick tip measured run 16. NJD f334 blade measured contrast 153.
SMALL_PUCK_CONTRAST = 160.0
SMALL_PUCK_SIDE = 6
SMALL_PUCK_RUN = 8
SMALL_PUCK_RING = 0.80
# NJD f634 puck beside the blade measured fill 0.70, side 6, run 14, contrast 159.
# MTL f86 stick tip measured fill 0.60 and run 16.
BESIDE_STICK_FILL = 0.68
BESIDE_STICK_RUN = 14
BESIDE_STICK_CONTRAST = 150.0


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    import cv2

    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _ice_level(gray: np.ndarray, u: float, v: float, rad: int = 16) -> float:
    h, w = gray.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    patch = gray[max(0, vi - rad) : min(h, vi + rad + 1), max(0, ui - rad) : min(w, ui + rad + 1)]
    if patch.size == 0:
        return 0.0
    return float(np.percentile(patch, 80))


def _ice_ring_fraction(gray: np.ndarray, u: float, v: float, ice: float, rad: float) -> float:
    h, w = gray.shape[:2]
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    xs = np.clip(np.round(u + rad * np.cos(ang)).astype(int), 0, w - 1)
    ys = np.clip(np.round(v + rad * np.sin(ang)).astype(int), 0, h - 1)
    return float(np.mean(gray[ys, xs].astype(np.float64) >= ice - 25.0))


def _dark_run(gray: np.ndarray, u: float, v: float, ice: float) -> int:
    """Longest very-dark run through this pixel, both directions summed."""
    h, w = gray.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    thr = ice - 100.0
    if thr < 20:
        return 0
    longest = 0
    for ang in np.linspace(0, np.pi, 18, endpoint=False):
        run = 0
        for direction in (1, -1):
            for step in range(1, 22):
                x = int(round(ui + direction * step * np.cos(ang)))
                y = int(round(vi + direction * step * np.sin(ang)))
                if not (0 <= x < w and 0 <= y < h) or float(gray[y, x]) > thr:
                    break
                run += 1
        longest = max(longest, run)
    return longest


def _inside_player(u: float, v: float, boxes) -> bool:
    return _player_depth(u, v, boxes) is not None


def _player_depth(u: float, v: float, boxes) -> float | None:
    if boxes is None:
        return None
    best = None
    for box in boxes:
        x1, y1, x2, y2 = [float(x) for x in box[:4]]
        bw, bh = x2 - x1, y2 - y1
        if (x1 + 0.16 * bw < u < x2 - 0.16 * bw) and (y1 + 0.04 * bh < v < y2 - 0.12 * bh):
            depth = min(
                u - (x1 + 0.16 * bw),
                (x2 - 0.16 * bw) - u,
                v - (y1 + 0.04 * bh),
                (y2 - 0.12 * bh) - v,
            )
            best = float(depth) if best is None else max(best, float(depth))
    return best


def _rejected_body(body: dict) -> bool:
    """True when a measured dark body is a blade, board mark, stick, or glove.

    Blade bodies on NJD f372, NJD f468, CGY f402, and CGY f408 measured
    run >= 16, fill <= 0.58, side <= 10, contrast >= 150. The PIT f536 net puck
    measured side 13. MTL close-up pucks measured side 11 and 14.
    COL f350 board letter measured side 23, short 10, contrast 109, fill 0.37.
    MTL f456 motion puck measured side 15, short 4, contrast 73, fill 0.65.
    CGY f252 stick measured fill 0.44, contrast 97, area 32, run 0.
    PIT f494 and f500 goalie glove bodies measured fill 0.33, side 7, contrast >= 192.
    """
    run = int(body["run"])
    fill = float(body["fill"])
    side = int(body["side"])
    short = int(body.get("short", side))
    contrast = float(body["contrast"])
    area = int(body["area"])
    if run >= 16 and fill <= 0.60 and side <= 10 and contrast >= 150.0:
        return True
    # A motion-blurred puck is a thin streak. Board letters stay thick.
    if side >= 12 and short >= 8 and contrast < 125.0 and fill < 0.66:
        return True
    if fill < 0.50 and contrast < 120.0 and area >= 24 and run <= 6:
        return True
    # Airborne puck cores measured side 5 and fill 0.30-0.40. Glove bodies
    # measured side 7.
    if fill <= 0.35 and contrast >= 160.0 and 7 <= side <= 10:
        return True
    # NJD f280 snap beside the blade measured side 20, contrast 46.
    # MTL close-up pucks measured side 16-21 and contrast >= 100.
    # MTL f458 faint puck measured side 15, contrast 47.
    if side >= 18 and contrast < 70.0:
        return True
    return False


def _dark_extent(gray: np.ndarray, u: float, v: float, drop: float = 60.0, rad: int = 28) -> tuple[int, int] | None:
    """Long and short side of the ice-dark component under this pixel."""
    import cv2

    h, w = gray.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    if not (1 <= ui < w - 1 and 1 <= vi < h - 1):
        return None
    ice = _ice_level(gray, ui, vi)
    x0, x1 = max(0, ui - rad), min(w, ui + rad + 1)
    y0, y1 = max(0, vi - rad), min(h, vi + rad + 1)
    patch = gray[y0:y1, x0:x1]
    mask = (patch <= ice - drop).astype(np.uint8)
    nlab, labels, stats, _cents = cv2.connectedComponentsWithStats(mask, 8)
    ly, lx = vi - y0, ui - x0
    cid = int(labels[ly, lx]) if 0 <= ly < labels.shape[0] and 0 <= lx < labels.shape[1] else 0
    if cid <= 0 or cid >= nlab:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        nearest = int(np.argmin((xs - lx) ** 2 + (ys - ly) ** 2))
        cid = int(labels[ys[nearest], xs[nearest]])
        if cid <= 0 or cid >= nlab:
            return None
    side = max(int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT]))
    short = min(int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT]))
    return side, short


def _shaft_body(gray: np.ndarray, body: dict) -> bool:
    """True when the dark mark is a blade tip on a thin shaft.

    MTL f398-f412 blade tips and the MTL f430 blade measured extent side 31-32
    and short 6-8. NJD f634 measured short 27. PIT f536 measured short 43.
    CHI f432 measured side 11, short 8.
    """
    extent = _dark_extent(gray, body["u"], body["v"])
    if extent is None:
        return False
    side, short = extent
    return side >= 16 and short <= 8


def _local_core(gray: np.ndarray, u: float, v: float) -> dict | None:
    """Dark pixels around the darkest point within 6 px of the query."""
    h, w = gray.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    if not (8 <= ui < w - 8 and 8 <= vi < h - 8):
        return None
    ice = _ice_level(gray, ui, vi)
    best = None
    for y in range(vi - 6, vi + 7):
        for x in range(ui - 6, ui + 7):
            if (x - ui) ** 2 + (y - vi) ** 2 > 36:
                continue
            val = int(gray[y, x])
            if best is None or val < best[0]:
                best = (val, x, y)
    if best is None:
        return None
    mn, bx, by = best
    contrast = float(ice - mn)
    thr = min(ice - 35.0, float(mn) + 50.0)
    xs: list[int] = []
    ys: list[int] = []
    for y in range(max(0, by - 5), min(h, by + 6)):
        for x in range(max(0, bx - 5), min(w, bx + 6)):
            if (x - bx) ** 2 + (y - by) ** 2 <= 25 and int(gray[y, x]) <= thr:
                xs.append(x)
                ys.append(y)
    if len(xs) < 4:
        return None
    xa = np.asarray(xs)
    ya = np.asarray(ys)
    ww = int(xa.max() - xa.min() + 1)
    hh = int(ya.max() - ya.min() + 1)
    area = int(len(xs))
    side = max(ww, hh)
    short = min(ww, hh)
    fill = area / float(max(1, ww * hh))
    cu = float(xa.mean())
    cv = float(ya.mean())
    if float(np.hypot(cu - u, cv - v)) > 6.0:
        return None
    return {
        "u": cu,
        "v": cv,
        "contrast": contrast,
        "area": area,
        "side": side,
        "short": short,
        "fill": fill,
        "run": _dark_run(gray, cu, cv, ice),
        "min_gray": mn,
        "ice": ice,
        "ring": _ice_ring_fraction(gray, cu, cv, ice, 9.0),
    }


def _small_dark_puck(gray: np.ndarray, u: float, v: float) -> dict | None:
    """Airborne and wide-shot pucks whose dark core is only a few pixels across."""
    core = _local_core(gray, u, v)
    if core is None:
        return None
    if (
        core["contrast"] < SMALL_PUCK_CONTRAST
        or core["side"] > SMALL_PUCK_SIDE
        or core["run"] > SMALL_PUCK_RUN
        or core["ring"] < SMALL_PUCK_RING
        or core["area"] < 4
        or core["area"] > 16
        or core["fill"] < 0.30
    ):
        return None
    core.pop("ring", None)
    return core


def _beside_stick_puck(gray: np.ndarray, u: float, v: float) -> dict | None:
    """Compact puck whose wide component also touches a stick blade."""
    core = _local_core(gray, u, v)
    if core is None:
        return None
    if (
        core["contrast"] < BESIDE_STICK_CONTRAST
        or core["side"] > 6
        or core["fill"] < BESIDE_STICK_FILL
        or core["run"] > BESIDE_STICK_RUN
        or core["area"] > 28
    ):
        return None
    core.pop("ring", None)
    return core


def _fallback_body(gray: np.ndarray, u: float, v: float) -> dict | None:
    for body in (_tight_puck(gray, u, v), _small_dark_puck(gray, u, v), _beside_stick_puck(gray, u, v)):
        if body is not None and not _rejected_body(body) and not _shaft_body(gray, body):
            return body
    return None


def _box_allows_puck(gray: np.ndarray, body: dict, boxes) -> bool:
    depth = _player_depth(body["u"], body["v"], boxes)
    if depth is None:
        return True
    if depth > MAX_BOX_DEPTH_PX or body["contrast"] < MIN_BOX_PUCK_CONTRAST:
        return False
    ring_r = float(max(10.0, 0.5 * body["side"] + 4.0))
    return _ice_ring_fraction(gray, body["u"], body["v"], body["ice"], ring_r) >= MIN_ICE_RING


def _tight_puck(gray: np.ndarray, u: float, v: float) -> dict | None:
    """Compact dark core when the wide component also contains a stick blade.

    NJD f372 puck measured tight area 18, side 7, aspect 0.86. NJD f468 stick
    tip measured area 10, side 4. CGY blade cores stayed side 11 or wider.
    """
    import cv2

    h, w = gray.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    if not (2 <= ui < w - 2 and 2 <= vi < h - 2):
        return None
    ice = _ice_level(gray, ui, vi)
    rad = 16
    x0, x1 = max(0, ui - rad), min(w, ui + rad + 1)
    y0, y1 = max(0, vi - rad), min(h, vi + rad + 1)
    patch = gray[y0:y1, x0:x1]
    cy, cx = vi - y0, ui - x0
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    near = (yy - cy) ** 2 + (xx - cx) ** 2 <= 36
    if not np.any(near):
        return None
    masked = np.where(near, patch, 255)
    my, mx = np.unravel_index(int(np.argmin(masked)), masked.shape)
    mn = int(patch[my, mx])
    contrast = float(ice - mn)
    if contrast < 170.0:
        return None
    thr = min(ice - 30.0, float(mn) + 48.0)
    mask = (patch <= thr).astype(np.uint8)
    nlab, labels, _stats, _cents = cv2.connectedComponentsWithStats(mask, 8)
    cid = int(labels[my, mx])
    if cid <= 0 or cid >= nlab:
        return None
    ys, xs = np.where(labels == cid)
    keep = np.hypot(xs - mx, ys - my) <= 6.0
    if int(keep.sum()) < 16:
        return None
    core_x = xs[keep]
    core_y = ys[keep]
    ww = int(core_x.max() - core_x.min() + 1)
    hh = int(core_y.max() - core_y.min() + 1)
    area = int(keep.sum())
    side = max(ww, hh)
    short = min(ww, hh)
    fill = area / float(max(1, ww * hh))
    aspect = short / float(max(1, side))
    if side < 6 or side > 9 or aspect < 0.80 or fill < 0.40:
        return None
    cu = float(core_x.mean() + x0)
    cv = float(core_y.mean() + y0)
    if float(np.hypot(cu - u, cv - v)) > 8.0:
        return None
    if _ice_ring_fraction(gray, cu, cv, ice, 10.0) < 0.70:
        return None
    return {
        "u": cu,
        "v": cv,
        "contrast": contrast,
        "area": area,
        "side": side,
        "short": short,
        "fill": fill,
        "run": _dark_run(gray, cu, cv, ice),
        "min_gray": mn,
        "ice": ice,
    }


def measure_body(gray: np.ndarray, u: float, v: float) -> dict | None:
    """Measure the dark core nearest ``(u, v)``. None if that pixel is not a puck body."""
    import cv2

    gray = _gray(gray)
    h, w = gray.shape[:2]
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    ui, vi = int(round(float(u))), int(round(float(v)))
    if not (2 <= ui < w - 2 and 2 <= vi < h - 2):
        return None
    ice = _ice_level(gray, ui, vi)
    rad = 16
    x0, x1 = max(0, ui - rad), min(w, ui + rad + 1)
    y0, y1 = max(0, vi - rad), min(h, vi + rad + 1)
    patch = gray[y0:y1, x0:x1]
    cy, cx = vi - y0, ui - x0
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    near = (yy - cy) ** 2 + (xx - cx) ** 2 <= 36
    if not np.any(near):
        return None
    masked = np.where(near, patch, 255)
    my, mx = np.unravel_index(int(np.argmin(masked)), masked.shape)
    mn = int(patch[my, mx])
    contrast = float(ice - mn)
    if contrast < MIN_CONTRAST:
        return _fallback_body(gray, u, v)
    thr = min(ice - 30.0, float(mn) + 48.0)
    mask = (patch <= thr).astype(np.uint8)
    nlab, labels, stats, _cents = cv2.connectedComponentsWithStats(mask, 8)
    cid = int(labels[my, mx])
    if cid <= 0 or cid >= nlab:
        return _fallback_body(gray, u, v)
    ys, xs = np.where(labels == cid)
    dist = np.hypot(xs - mx, ys - my)
    keep = dist <= 12.0
    # Faint pucks can be a dark center with a softer halo. MTL f186 and CGY
    # f202 had a one-pixel strict core and an ice-40 cluster around it.
    if int(keep.sum()) < MIN_CORE_AREA:
        loose = (np.hypot(xx - mx, yy - my) <= 5.0) & (patch <= ice - 40.0)
        ys, xs = np.where(loose)
        if len(xs) < MIN_CORE_AREA:
            return _fallback_body(gray, u, v)
        keep = np.ones(len(xs), dtype=bool)
    core_x = xs[keep]
    core_y = ys[keep]
    ww = int(core_x.max() - core_x.min() + 1)
    hh = int(core_y.max() - core_y.min() + 1)
    area = int(keep.sum())
    side = max(ww, hh)
    short = min(ww, hh)
    fill = area / float(max(1, ww * hh))
    aspect = short / float(max(1, side))
    if area < MIN_CORE_AREA or area > MAX_CORE_AREA or side > MAX_CORE_SIDE:
        return _fallback_body(gray, u, v)
    cu = float(core_x.mean() + x0)
    cv = float(core_y.mean() + y0)
    limit = 10.0 if side >= 12 else 8.0
    if float(np.hypot(cu - u, cv - v)) > limit:
        return _fallback_body(gray, u, v)
    run = _dark_run(gray, cu, cv, ice)
    large_puck = side >= 14 and fill >= MIN_LARGE_FILL and aspect >= MIN_LARGE_ASPECT
    # A close-up puck can be a long dark run because the puck itself is dark
    # across its body. MTL f1840 measured area 39, aspect 0.73, side 11.
    body_run = area >= 30 and aspect >= 0.65 and side <= 13 and fill >= 0.40
    # Net and skate shadows leave holes, so fill drops, but the core stays round
    # and dark. PIT f536 net puck measured fill 0.28, aspect 0.92, contrast 183.
    round_dark = contrast >= 150.0 and aspect >= 0.85 and fill >= 0.25 and side <= 16
    # MTL f448-f458 faint pucks measured short 3-5, side 11-15, fill >= 0.63.
    motion_streak = short <= 6 and side <= 16 and fill >= 0.60 and run <= 2
    wide_ok = True
    if run >= 12 and not large_puck and not body_run and not round_dark:
        wide_ok = False
    if side >= 14 and not large_puck and not round_dark and not motion_streak:
        wide_ok = False
    # Stick shafts and board strokes are sparse. MTL f90 stick snap measured fill 0.16.
    if fill < 0.48 and not body_run and not round_dark:
        wide_ok = False
    # Board letters and skate marks are large, sparse, and not puck-dark.
    # COL board snaps measured contrast 109-117, fill 0.45-0.55, short >= 10.
    # CHI motion pucks measured fill >= 0.77. CGY f250 skate measured fill 0.41.
    if side >= 12 and short >= 8 and fill < 0.58 and contrast < 125.0:
        wide_ok = False
    # A skate beside the glass measured side 16 and fill 0.38. Close-up pucks
    # stayed at fill >= 0.46.
    if side >= 15 and fill < 0.42:
        wide_ok = False
    # Blade bodies measured run 17-18, fill <= 0.50, aspect 0.69.
    # CGY f178 puck measured aspect 0.75 and fill 0.71.
    if run >= 14 and side >= 12 and fill <= 0.55 and aspect <= 0.72:
        wide_ok = False
    body = {
        "u": cu,
        "v": cv,
        "contrast": contrast,
        "area": area,
        "side": side,
        "short": short,
        "fill": fill,
        "run": run,
        "min_gray": mn,
        "ice": ice,
    }
    ring_r = float(max(10.0, 0.5 * side + 4.0))
    if (not wide_ok) or _rejected_body(body) or _shaft_body(gray, body) or _ice_ring_fraction(gray, cu, cv, ice, ring_r) < MIN_ICE_RING:
        return _fallback_body(gray, u, v)
    return body


BODY_REMEASURE_SOURCE = "body_remeasure"


LOOKBACK_RADIUS_PX = 32.0


def _bright_fraction(gray: np.ndarray, u: float, v: float, rad: int = 18) -> float:
    h, w = gray.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    patch = gray[max(0, vi - rad) : min(h, vi + rad + 1), max(0, ui - rad) : min(w, ui + rad + 1)]
    if patch.size == 0:
        return 0.0
    return float(np.mean(patch >= 140))


def _lookback_body(gray: np.ndarray, body: dict) -> bool:
    """True when a measured body can be a lookback puck on this frame.

    PIT f534 helmet measured side 16, short 15, fill 0.43-0.57. Close-up pucks
    measured fill >= 0.69. The PIT f536 net puck measured side 13.
    CHI f522 blade measured side 15-18, short 10, fill 0.72-0.76, contrast
    84-102, extent 34-37. MTL close-up pucks measured extent long side <= 25
    and contrast >= 115.
    CGY f236 helmet measured bright fraction 0.42. NJD f2660 jersey measured
    0.51 at side 19. CHI f354 puck beside a player measured 0.53 at side 5.
    NJD f2680 skate measured side 19 and extent 47. COL f364 board letter
    measured fill 0.51 and contrast 55. COL f570 and COL f624 smears measured
    side 15-16 and short 4-6. CGY f554 smear measured contrast 47 at side 14.
    CGY f828 smear measured extent short 1. CHI close-up recoveries measured
    side 15-17 and short 13-15.
    """
    side = int(body["side"])
    short = int(body.get("short", side))
    fill = float(body["fill"])
    contrast = float(body["contrast"])
    if side >= 14 and short >= 10 and fill < 0.60:
        return False
    if side >= 14 and short <= 6:
        return False
    if side >= 12 and contrast < 50.0:
        return False
    if side >= 12 and fill < 0.55 and contrast < 80.0:
        return False
    bright = _bright_fraction(gray, body["u"], body["v"])
    if bright < 0.48:
        return False
    if bright < 0.52 and side >= 16:
        return False
    extent = _dark_extent(gray, body["u"], body["v"])
    if (
        extent is not None
        and side >= 12
        and short >= 10
        and fill >= 0.68
        and contrast < CLEAR_PUCK_CONTRAST
        and int(extent[0]) >= 32
    ):
        return False
    if extent is not None and side >= 12 and int(extent[1]) <= 1:
        return False
    if extent is not None and side >= 18 and int(extent[0]) >= 40:
        return False
    return True


def remeasure_predicted_puck(gray, u, v, boxes=None):
    """Measure the nearest puck body on this frame to a continuity prediction.

    ``(u, v)`` only chooses where to look. The returned pixel is a body measured
    on this frame. The darkest nearby mark is not preferred: MTL f438, MTL f264,
    and COL f182 each have a darker helmet or skate beside the puck. A helmet or
    blade that is the nearest body stays empty. A prediction with no body stays
    empty.
    """
    gray = _gray(gray)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    h, w = gray.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    rad = int(round(LOOKBACK_RADIUS_PX))
    x0, x1 = max(1, ui - rad), min(w - 1, ui + rad + 1)
    y0, y1 = max(1, vi - rad), min(h - 1, vi + rad + 1)
    found = []
    queries = [(float(u), float(v))]
    for y in range(y0, y1, 2):
        for x in range(x0, x1, 2):
            if float(np.hypot(x - u, y - v)) <= LOOKBACK_RADIUS_PX:
                queries.append((float(x), float(y)))
    for qx, qy in queries:
        body = measure_body(gray, qx, qy)
        if body is None or not _box_allows_puck(gray, body, boxes):
            continue
        dist = float(np.hypot(body["u"] - u, body["v"] - v))
        if dist > LOOKBACK_RADIUS_PX:
            continue
        if any(abs(body["u"] - prev["u"]) <= 2.0 and abs(body["v"] - prev["v"]) <= 2.0 for _d, prev in found):
            continue
        found.append((dist, body))
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    nearest = found[0][1]
    if not _lookback_body(gray, nearest):
        return None
    return nearest


def localize_observation(
    gray: np.ndarray,
    u: float,
    v: float,
    *,
    snap_radius: float = SNAP_RADIUS_PX,
    boxes=None,
) -> dict | None:
    """Return the puck body for a detector peak, snapping only to a measured body.

    The returned coordinate is a current-frame pixel measurement. If no puck
    body is visible at the peak or inside ``snap_radius``, the peak is not an
    observation.
    """
    gray = _gray(gray)
    here = measure_body(gray, u, v)
    if here is not None and not _box_allows_puck(gray, here, boxes):
        here = None
    here_ring = None
    if here is not None:
        here_ring = _ice_ring_fraction(gray, here["u"], here["v"], here["ice"], 10.0)
    # A peak already on a clear puck stays there.
    if here is not None and here["contrast"] >= CLEAR_PUCK_CONTRAST:
        return here
    h, w = gray.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    rad = int(round(snap_radius))
    x0, x1 = max(1, ui - rad), min(w - 1, ui + rad + 1)
    y0, y1 = max(1, vi - rad), min(h - 1, vi + rad + 1)
    best = here
    best_key = None if here is None else (here["contrast"], -float(np.hypot(here["u"] - u, here["v"] - v)))
    step = 2
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            if float(np.hypot(x - u, y - v)) > snap_radius:
                continue
            body = measure_body(gray, float(x), float(y))
            if body is None or not _box_allows_puck(gray, body, boxes):
                continue
            if float(np.hypot(body["u"] - u, body["v"] - v)) > snap_radius:
                continue
            if here is not None and body["contrast"] < here["contrast"] + SNAP_CONTRAST_GAIN:
                continue
            # CGY f556 mark is the gray puck. Blade destinations measured run 11
            # at side 3 and run 15 at side 7. PIT f536 snaps onto the net puck,
            # whose side is 13. CHI f432 snaps onto the puck, whose run is 8.
            # CGY f178 already sits on the puck. Using that puck's ice level,
            # the pad destination measured ice ring 0.00. The CHI f432 puck
            # destination measured 0.88.
            if here is not None and (
                (int(body["run"]) >= 11 and int(body["side"]) <= 5)
                or (int(body["run"]) >= 14 and int(body["side"]) <= 10)
            ):
                continue
            if (
                here is not None
                and here_ring is not None
                and int(here["side"]) <= 6
                and float(here["fill"]) >= 0.80
                and here_ring >= 0.60
            ):
                dest_ring = _ice_ring_fraction(gray, body["u"], body["v"], here["ice"], 10.0)
                if dest_ring < 0.50:
                    continue
            key = (body["contrast"], -float(np.hypot(body["u"] - u, body["v"] - v)))
            if best_key is None or key > best_key:
                best, best_key = body, key
    return best
