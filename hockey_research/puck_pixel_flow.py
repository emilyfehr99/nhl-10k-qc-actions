"""Pixel + optical-flow association for CPB pass hypotheses.

Scores candidate ice positions (usually blade tips) with:
  - local dark-blob evidence (puck is near-black on ice)
  - Lucas–Kanade flow at the tip vs lock→candidate ray

Writes/reads cache/pixel_puck_cues.json so holdout eval does not need the
video open. Pass hyp hard-snaps to high-scoring leave blades — this is the
measurement update that geometry-only gates could not make.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

CUE_NAME = "pixel_puck_cues.json"


def _feet_to_px(H_i2f: np.ndarray, x: float, y: float) -> tuple[float, float] | None:
    try:
        H_f2i = np.linalg.inv(np.asarray(H_i2f, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    v = H_f2i @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(v[2]) < 1e-9:
        return None
    return float(v[0] / v[2]), float(v[1] / v[2])


def _dark_blob_score(gray: np.ndarray, px: float, py: float, *, rad: int = 10) -> float:
    """Higher = darker compact blob near (px,py). Puck-like."""
    h, w = gray.shape[:2]
    x0, y0 = int(round(px)), int(round(py))
    if not (0 <= x0 < w and 0 <= y0 < h):
        return 0.0
    x1, x2 = max(0, x0 - rad), min(w, x0 + rad + 1)
    y1, y2 = max(0, y0 - rad), min(h, y0 + rad + 1)
    patch = gray[y1:y2, x1:x2]
    if patch.size < 16:
        return 0.0
    # Local contrast: center darkness vs ring
    cy, cx = patch.shape[0] // 2, patch.shape[1] // 2
    r0 = max(2, rad // 3)
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    core = (yy - cy) ** 2 + (xx - cx) ** 2 <= r0 * r0
    ring = ((yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad) & ~core
    if not core.any() or not ring.any():
        return 0.0
    c_mean = float(patch[core].mean())
    r_mean = float(patch[ring].mean())
    # Dark core, brighter surround
    contrast = (r_mean - c_mean) / 64.0
    darkness = (90.0 - c_mean) / 90.0
    return float(np.clip(0.55 * contrast + 0.45 * darkness, 0.0, 1.5))


def _flow_at(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    px: float,
    py: float,
) -> tuple[float, float]:
    """Return (flow_dx, flow_dy) in pixels via LK at tip."""
    pts = np.array([[[px, py]]], dtype=np.float32)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts, None,
        winSize=(21, 21), maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if nxt is None or st is None or int(st[0, 0]) != 1:
        return 0.0, 0.0
    return float(nxt[0, 0, 0] - px), float(nxt[0, 0, 1] - py)


def score_candidate(
    gray: np.ndarray,
    prev_gray: np.ndarray | None,
    H_i2f: np.ndarray,
    *,
    bx: float,
    by: float,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
) -> dict:
    """Score one ice candidate. Returns dict with pixel/flow/combined."""
    uv = _feet_to_px(H_i2f, bx, by)
    if uv is None:
        return {"pixel": 0.0, "flow_along": 0.0, "flow_mag": 0.0, "score": 0.0}
    px, py = uv
    pix = _dark_blob_score(gray, px, py)
    flow_along = 0.0
    flow_mag = 0.0
    if prev_gray is not None:
        fdx, fdy = _flow_at(prev_gray, gray, px, py)
        flow_mag = math.hypot(fdx, fdy)
        # Expected image motion of a pass from lock→blade (rough): use ice ray
        # projected tip direction in image via finite difference
        uv0 = _feet_to_px(H_i2f, lx, ly)
        if uv0 is not None:
            ex, ey = px - uv0[0], py - uv0[1]
            es = math.hypot(ex, ey)
            if es > 1e-3 and flow_mag > 0.3:
                flow_along = (fdx * ex + fdy * ey) / (es * max(flow_mag, 1e-3))
        # Also reward flow agreeing with lock velocity projected
        csp = math.hypot(cvx, cvy)
        if csp > 1e-3:
            # ice step along coast
            uv1 = _feet_to_px(H_i2f, lx + 0.15 * cvx, ly + 0.15 * cvy)
            if uv1 is not None and uv0 is not None:
                cx, cy = uv1[0] - uv0[0], uv1[1] - uv0[1]
                cs = math.hypot(cx, cy)
                if cs > 1e-3 and flow_mag > 0.3:
                    coast_al = (fdx * cx + fdy * cy) / (cs * flow_mag)
                    # Prefer anti-coast or cross flow for pass; mild bonus either way
                    flow_along = max(flow_along, abs(coast_al) * 0.5)
    # Combined: need some dark evidence; flow boosts leave blades
    score = float(np.clip(0.65 * pix + 0.25 * min(flow_mag / 8.0, 1.0) + 0.20 * max(flow_along, 0.0), 0.0, 1.5))
    d_lock = math.hypot(bx - lx, by - ly)
    # Only apply leave damping when lock ≠ candidate (infer-time). Precompute uses lock=blade.
    if d_lock > 1e-3:
        if d_lock < 10.0:
            score *= 0.35  # local occlusion pile
        elif d_lock >= 16.0:
            score *= 1.15
    return {
        "pixel": round(pix, 4),
        "flow_along": round(flow_along, 4),
        "flow_mag": round(flow_mag, 4),
        "score": round(float(np.clip(score, 0.0, 1.5)), 4),
        "px": round(px, 2),
        "py": round(py, 2),
    }


def compute_cues_for_cache(
    cache: Path,
    video: Path,
    sticks_by_frame: dict[int, list[dict]],
    H_i2f_map: dict[int, np.ndarray],
    *,
    frame_wh: tuple[int, int] = (1280, 720),
    max_frames: int = 0,
) -> dict[str, list[dict]]:
    """Build pixel/flow cues keyed by frame string."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import render_modern as RM
    except ImportError:
        RM = None

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame_wh[0])
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame_wh[1])

    frames = sorted(int(f) for f in H_i2f_map.keys() if int(f) in sticks_by_frame or str(f) in sticks_by_frame)
    # sticks keys may be str
    def _sticks(f: int) -> list:
        return sticks_by_frame.get(f) or sticks_by_frame.get(str(f)) or []

    if max_frames > 0:
        frames = frames[:max_frames]

    cues: dict[str, list[dict]] = {}
    prev_gray = None
    prev_f = None
    for i, fidx in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        H = H_i2f_map[fidx]
        items = _sticks(fidx)
        # blade ice points
        blades = []
        if RM is not None:
            try:
                blades = RM._blade_ice_points_ft(
                    {fidx: items}, int(fidx), H, (fw, fh),
                )
            except Exception:
                blades = []
        if not blades:
            # fallback: box bottoms from blade dets
            for it in items:
                if it.get("kind") != "blade":
                    continue
                box = it.get("box_n")
                if not box or len(box) < 4:
                    continue
                # approx feet via H on box bottom center
                px = 0.5 * (box[0] + box[2]) * fw
                py = box[3] * fh
                try:
                    import rink as RINK
                    ft = RINK.image_to_feet(H, np.array([[px, py]]))[0]
                    blades.append((float(ft[0]), float(ft[1]), float(it.get("score", 0.5)), str(it.get("team", ""))))
                except Exception:
                    continue
        # lock approx: mean of nearby blades or origin — caller passes via sticky; use frame blades only
        row = []
        for b in blades:
            bx, by, bsc = float(b[0]), float(b[1]), float(b[2])
            # Use blade itself as local lock proxy for leave scoring inside score_candidate
            sc = score_candidate(
                gray, prev_gray if prev_f is not None and fidx - prev_f <= 4 else None, H,
                bx=bx, by=by, lx=bx, ly=by, cvx=0.0, cvy=0.0,
            )
            # Re-score with weak leave bias using bsc
            sc["x_ft"] = round(bx, 3)
            sc["y_ft"] = round(by, 3)
            sc["bsc"] = round(bsc, 4)
            sc["score"] = round(float(np.clip(0.7 * sc["score"] + 0.3 * bsc, 0.0, 1.5)), 4)
            row.append(sc)
        if row:
            cues[str(fidx)] = row
        prev_gray, prev_f = gray, fidx
        if i % 40 == 0:
            print(f"  pixel cues {i}/{len(frames)} frames", flush=True)
    cap.release()
    out = cache / CUE_NAME
    out.write_text(json.dumps(cues))
    print(f"PIXEL_CUES: {sum(len(v) for v in cues.values())} tips across {len(cues)} frames → {out}")
    return cues


def load_cues(cache: Path) -> dict[int, list[dict]]:
    p = cache / CUE_NAME
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    return {int(k): v for k, v in raw.items()}


def best_pass_cue(
    cues_f: list[dict],
    *,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
    dark_s: float,
    min_leave: float = 14.0,
    min_score: float = 0.55,
) -> dict | None:
    """Pick best mid-gap cue for pass hyp — must leave lock pile."""
    if not cues_f:
        return None
    csp = math.hypot(cvx, cvy)
    max_travel = max(csp, 40.0) * max(dark_s, 0.12) + 22.0
    best = None
    best_sc = -1.0
    for c in cues_f:
        bx, by = float(c["x_ft"]), float(c["y_ft"])
        d = math.hypot(bx - lx, by - ly)
        if d < min_leave or d > max_travel:
            continue
        sc = float(c.get("score", 0.0))
        # Prefer anti-coast / cross-track for real passes
        if csp > 1e-3:
            along = ((bx - lx) * cvx + (by - ly) * cvy) / csp
            cross = abs((bx - lx) * cvy - (by - ly) * cvx) / csp
            if along > 12.0 and cross < 8.0:
                sc *= 0.75  # on-ray — primary/boost handles
            if along < 0.0 or cross >= 10.0:
                sc *= 1.20
        if sc < min_score:
            continue
        if sc > best_sc:
            best_sc = sc
            best = dict(c)
            best["d_lock"] = d
            best["score"] = sc
    return best
