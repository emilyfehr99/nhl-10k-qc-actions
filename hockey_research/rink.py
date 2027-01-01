"""Fast broadcast-frame -> NHL rink-plane (feet) homography using CVFH SegmentationProcessor.

First-principles projective geometry:
  1. Initial H_0 from CVFH line endpoints + faceoff circle centers.
  2. Overdetermined nonlinear refinement (Levenberg-Marquardt / TRF with Huber loss)
     directly against exact rink-plane manifolds from raw segmentation masks:
       - Line masks (BlueLine, RedCenterLine, GoalLine) constrain X = x_true
         (invariant to where players or image borders clip the line along Y).
       - Faceoff circle contours constrain ||(X, Y) - (x_c, y_c)|| = 15.0 ft.
       - Unclipped board intersections & circle centers anchor Y-scale.
  3. Exact PGL(3) temporal smoothing via 4-corner world-point EMA + ORB chaining
     with moving players masked out.

Rink coordinates (feet), origin at center ice:
  x in [-100, 100] (left goal line = -89, left blue = -25, center = 0, right blue = +25, right goal = +89)
  y in [-42.5, 42.5] (far boards = -42.5, near boards = +42.5)
  Faceoff circles: (-69, -22), (-69, +22), (+69, -22), (+69, +22); center circle: (0, 0); radius = 15 ft.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

CVFH_SRC = Path("/Users/emilyfehr8/CascadeProjects/Computer-Vision-for-Hockey/src")
for _p in (Path(__file__).resolve().parent, CVFH_SRC):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from segmentation_processor import SegmentationProcessor  # noqa: E402

RINK_HALF_LEN = 100.0
RINK_HALF_WID = 42.5
GOAL_LINE_HALF_WID = 36.75  # 14.5 + sqrt(28^2 - (28-11)^2) for NHL 28 ft corner radius at x=±89
CIRCLE_RADIUS_FT = 15.0
NHL_CIRCLES = [(-69.0, -22.0), (-69.0, 22.0), (0.0, 0.0), (69.0, -22.0), (69.0, 22.0)]


def make_cvfh_processor(model_path: str | Path | None = None) -> SegmentationProcessor:
    p = Path(model_path) if model_path else Path("/Users/emilyfehr8/CascadeProjects/Computer-Vision-for-Hockey/models/segmentation.pt")
    return SegmentationProcessor(str(p))


def _line_endpoints(feat_list: list[dict]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    out = []
    for item in feat_list or []:
        pts = item.get("points") or []
        if len(pts) >= 2:
            p0 = (float(pts[0]["x"]), float(pts[0]["y"]))
            p1 = (float(pts[-1]["x"]), float(pts[-1]["y"]))
            if p0[1] > p1[1]:
                p0, p1 = p1, p0
            out.append((p0, p1))
    return out


def _circle_centers(feat_list: list[dict]) -> list[tuple[float, float]]:
    out = []
    for item in feat_list or []:
        pts = item.get("points") or []
        if pts:
            out.append((float(pts[0]["x"]), float(pts[0]["y"])))
    return out


def _subsample_mask_pts(mask: np.ndarray, max_pts: int = 45) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return np.zeros((0, 2), dtype=np.float64)
    step = max(1, len(xs) // max_pts)
    return np.column_stack([xs[::step][:max_pts], ys[::step][:max_pts]]).astype(np.float64)


def _refine_homography_manifolds(
    H_init: np.ndarray,
    raw_masks: dict[str, np.ndarray],
    frame_hw: tuple[int, int],
    side: int,
    n_blue: int,
    anchor_src: np.ndarray,
    anchor_dst: np.ndarray,
    anchor_unclipped: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Refine 8-DOF homography directly against projective rink manifolds (lines X=const, circles ||p-c||=15)."""
    h, w = frame_hw
    H0 = H_init / (H_init[2, 2] if abs(H_init[2, 2]) > 1e-9 else 1.0)

    # 1) Collect line manifold points (u, v) -> target x_ft
    line_uv_list: list[np.ndarray] = []
    line_x_list: list[np.ndarray] = []
    for cname, x_const in [("RedCenterLine", 0.0), ("GoalLine", 89.0 * side), ("BlueLine", None)]:
        m = raw_masks.get(cname)
        if m is None or not np.any(m):
            continue
        pts = _subsample_mask_pts(m, max_pts=45)
        if len(pts) < 6:
            continue
        ft0 = image_to_feet(H0, pts)
        if cname == "BlueLine":
            if n_blue >= 2:
                xt = np.where(ft0[:, 0] < 0.0, -25.0, 25.0)
            else:
                xt = np.full(len(pts), 25.0 * side, dtype=np.float64)
        else:
            xt = np.full(len(pts), x_const, dtype=np.float64)
        # Keep only inliers within 12 ft of initial manifold (rejects stray logo/board mask noise)
        ok = np.abs(ft0[:, 0] - xt) < 12.0
        if ok.sum() >= 6:
            line_uv_list.append(pts[ok])
            line_x_list.append(xt[ok])

    line_uv = np.vstack(line_uv_list) if line_uv_list else np.zeros((0, 2), dtype=np.float64)
    line_x = np.concatenate(line_x_list) if line_x_list else np.zeros((0,), dtype=np.float64)

    # 2) Collect circle contour manifold points (u, v) -> (x_c, y_c, r=15)
    circ_uv_list: list[np.ndarray] = []
    circ_ctr_list: list[np.ndarray] = []
    circ_mask = np.zeros((h, w), dtype=np.uint8)
    for cname in ("FaceoffCircle", "RedCircle", "BlueCircle"):
        m = raw_masks.get(cname)
        if m is not None and np.any(m):
            circ_mask |= (m.astype(np.uint8) * 255)
    if np.any(circ_mask):
        cnts, _ = cv2.findContours(circ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < 300 or len(cnt) < 12:
                continue
            pts = cnt.reshape(-1, 2).astype(np.float64)
            step = max(1, len(pts) // 36)
            pts = pts[::step][:36]
            ft0 = image_to_feet(H0, pts)
            c0 = ft0.mean(axis=0)
            # Match contour centroid to nearest known NHL circle
            dists = [float(np.hypot(c0[0] - cx, c0[1] - cy)) for cx, cy in NHL_CIRCLES]
            bi = int(np.argmin(dists))
            if dists[bi] > 18.0:
                continue
            cx, cy = NHL_CIRCLES[bi]
            # Keep contour points not wildly off the 15ft circle
            r_err = np.abs(np.hypot(ft0[:, 0] - cx, ft0[:, 1] - cy) - CIRCLE_RADIUS_FT)
            ok = r_err < 10.0
            if ok.sum() >= 8:
                circ_uv_list.append(pts[ok])
                circ_ctr_list.append(np.tile([cx, cy], (int(ok.sum()), 1)))

    circ_uv = np.vstack(circ_uv_list) if circ_uv_list else np.zeros((0, 2), dtype=np.float64)
    circ_ctr = np.vstack(circ_ctr_list) if circ_ctr_list else np.zeros((0, 2), dtype=np.float64)

    # 3) Unclipped anchors (circle centers + line endpoints strictly inside image frame)
    anc_src = anchor_src[anchor_unclipped]
    anc_dst = anchor_dst[anchor_unclipped]

    n_constraints = len(line_uv) + len(circ_uv) + 2 * len(anc_src)
    if n_constraints < 10:
        return H0, float("nan"), n_constraints

    def residuals(p: np.ndarray) -> np.ndarray:
        H = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]], dtype=np.float64)
        res = []
        if len(line_uv):
            ft = image_to_feet(H, line_uv)
            res.append(ft[:, 0] - line_x)
        if len(circ_uv):
            ft = image_to_feet(H, circ_uv)
            res.append(np.hypot(ft[:, 0] - circ_ctr[:, 0], ft[:, 1] - circ_ctr[:, 1]) - CIRCLE_RADIUS_FT)
        if len(anc_src):
            ft = image_to_feet(H, anc_src)
            # Moderate anchor weight so manifold constraints dominate while preserving Y-scale
            res.append(0.8 * (ft - anc_dst).ravel())
        return np.concatenate(res)

    p0 = np.array([H0[0, 0], H0[0, 1], H0[0, 2], H0[1, 0], H0[1, 1], H0[1, 2], H0[2, 0], H0[2, 1]], dtype=np.float64)
    r0 = residuals(p0)
    init_med = float(np.median(np.abs(r0)))
    try:
        sol = least_squares(residuals, p0, method="trf", loss="soft_l1", f_scale=1.5, max_nfev=35)
        p = sol.x
        H_ref = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]], dtype=np.float64)
        r_fin = residuals(p)
        fin_med = float(np.median(np.abs(r_fin)))
        # Guard against degenerate or worse fits
        ctr_ft = image_to_feet(H_ref, np.array([[0.5 * w, 0.55 * h]]))[0]
        if (
            np.isfinite(ctr_ft).all()
            and abs(ctr_ft[0]) <= 115.0
            and abs(ctr_ft[1]) <= 55.0
            and fin_med <= max(init_med * 1.05, 0.25)
            and fin_med <= 2.5
        ):
            return H_ref, fin_med, n_constraints
    except Exception:
        pass
    return H0, init_med, n_constraints


def extract_yellow_kickplate(frame_bgr: np.ndarray, n_cols: int = 36) -> np.ndarray:
    """Detect the yellow kickplate ice-board seam (y = -42.5 ft) directly from HSV; works at any zoom."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr[: int(0.60 * h)], cv2.COLOR_BGR2HSV)
    ymask = cv2.inRange(hsv, (16, 85, 110), (42, 255, 255))
    ymask = cv2.morphologyEx(ymask, cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
    ymask = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8))
    cols = np.linspace(int(0.05 * w), int(0.95 * w), n_cols).astype(int)
    pts = []
    for u in cols:
        ys = np.flatnonzero(ymask[:, u])
        if len(ys) >= 4:
            v_bot = float(ys[-1])
            if 20.0 < v_bot < 0.58 * h:
                pts.append([float(u), v_bot])
    if len(pts) < 6:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    deg = 2 if len(arr) >= 12 else 1
    coef = np.polyfit(arr[:, 0], arr[:, 1], deg)
    ok = np.abs(arr[:, 1] - np.polyval(coef, arr[:, 0])) <= 10.0
    if ok.sum() >= 6:
        coef = np.polyfit(arr[ok, 0], arr[ok, 1], deg)
        ok = np.abs(arr[:, 1] - np.polyval(coef, arr[:, 0])) <= 7.0
    return arr[ok] if ok.sum() >= 6 else np.zeros((0, 2), dtype=np.float64)


def refine_homography_from_prior(
    H_prior: np.ndarray,
    raw_masks: dict[str, np.ndarray] | None,
    frame_hw: tuple[int, int],
    kickplate_uv: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int] | None:
    """Refine a propagated homography prior directly against ANY visible rink masks + HSV yellow kickplate."""
    raw_masks = raw_masks or {}
    h, w = frame_hw
    H0 = H_prior / (H_prior[2, 2] if abs(H_prior[2, 2]) > 1e-9 else 1.0)
    ctr_ft = image_to_feet(H0, np.array([[0.5 * w, 0.55 * h]]))[0]
    if not np.isfinite(ctr_ft).all():
        return None
    side = 1 if ctr_ft[0] >= 0.0 else -1

    grid_uv = np.array(
        [[w * fx, h * fy] for fx in (0.25, 0.75) for fy in (0.38, 0.72)],
        dtype=np.float64,
    )
    grid_ft = image_to_feet(H0, grid_uv)

    line_uv_list: list[np.ndarray] = []
    line_x_list: list[np.ndarray] = []
    for cname, x_const in [("RedCenterLine", 0.0), ("GoalLine", 89.0 * side), ("BlueLine", None)]:
        m = raw_masks.get(cname)
        if m is None or not np.any(m):
            continue
        pts = _subsample_mask_pts(m, max_pts=45)
        if len(pts) < 6:
            continue
        ft0 = image_to_feet(H0, pts)
        xt = np.where(ft0[:, 0] < 0.0, -25.0, 25.0) if cname == "BlueLine" else np.full(len(pts), x_const)
        ok = np.abs(ft0[:, 0] - xt) < 12.0
        if ok.sum() >= 6:
            line_uv_list.append(pts[ok])
            line_x_list.append(xt[ok])

    line_uv = np.vstack(line_uv_list) if line_uv_list else np.zeros((0, 2), dtype=np.float64)
    line_x = np.concatenate(line_x_list) if line_x_list else np.zeros((0,), dtype=np.float64)

    circ_uv_list: list[np.ndarray] = []
    circ_ctr_list: list[np.ndarray] = []
    circ_mask = np.zeros((h, w), dtype=np.uint8)
    for cname in ("FaceoffCircle", "RedCircle", "BlueCircle"):
        m = raw_masks.get(cname)
        if m is not None and np.any(m):
            circ_mask |= (m.astype(np.uint8) * 255)
    if np.any(circ_mask):
        cnts, _ = cv2.findContours(circ_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            if cv2.contourArea(cnt) < 300 or len(cnt) < 12:
                continue
            pts = cnt.reshape(-1, 2).astype(np.float64)
            step = max(1, len(pts) // 36)
            pts = pts[::step][:36]
            ft0 = image_to_feet(H0, pts)
            c0 = ft0.mean(axis=0)
            dists = [float(np.hypot(c0[0] - cx, c0[1] - cy)) for cx, cy in NHL_CIRCLES]
            bi = int(np.argmin(dists))
            if dists[bi] > 18.0:
                continue
            cx, cy = NHL_CIRCLES[bi]
            r_err = np.abs(np.hypot(ft0[:, 0] - cx, ft0[:, 1] - cy) - CIRCLE_RADIUS_FT)
            ok = r_err < 10.0
            if ok.sum() >= 8:
                circ_uv_list.append(pts[ok])
                circ_ctr_list.append(np.tile([cx, cy], (int(ok.sum()), 1)))

    circ_uv = np.vstack(circ_uv_list) if circ_uv_list else np.zeros((0, 2), dtype=np.float64)
    circ_ctr = np.vstack(circ_ctr_list) if circ_ctr_list else np.zeros((0, 2), dtype=np.float64)

    # Far-boards y = -42.5 ft seam: prefer crisp HSV yellow kickplate (works at any zoom!), fallback to Rink mask
    board_uv_list: list[np.ndarray] = []
    if kickplate_uv is not None and len(kickplate_uv) >= 6:
        bft0 = image_to_feet(H0, kickplate_uv)
        if np.isfinite(bft0).all():
            bok = (np.abs(bft0[:, 0]) < 68.0) & (np.abs(bft0[:, 1] - (-RINK_HALF_WID)) < 14.0)
            if bok.sum() >= 6:
                board_uv_list.append(kickplate_uv[bok])
    if not board_uv_list:
        rm = raw_masks.get("Rink")
        if rm is not None and np.any(rm):
            rm_u8 = (rm > 0).astype(np.uint8)
            cols = np.linspace(int(0.08 * w), int(0.92 * w), 32).astype(int)
            bpts = []
            for u in cols:
                ys = np.flatnonzero(rm_u8[:, u])
                if len(ys) and 15 < ys[0] < int(0.65 * h):
                    bpts.append([float(u), float(ys[0])])
            if len(bpts) >= 8:
                bpts_arr = np.asarray(bpts, dtype=np.float64)
                bft0 = image_to_feet(H0, bpts_arr)
                bok = (np.abs(bft0[:, 0]) < 70.0) & (np.abs(bft0[:, 1] - (-RINK_HALF_WID)) < 10.0)
                if bok.sum() >= 6:
                    board_uv_list.append(bpts_arr[bok])
    board_uv = np.vstack(board_uv_list) if board_uv_list else np.zeros((0, 2), dtype=np.float64)

    n_man = len(line_uv) + len(circ_uv) + len(board_uv)
    if n_man < 8:
        return None
    tether_w = 0.15 if (len(line_uv) + len(circ_uv)) >= 6 else 0.40

    def residuals(p: np.ndarray) -> np.ndarray:
        H = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]], dtype=np.float64)
        res = []
        if len(line_uv):
            res.append(image_to_feet(H, line_uv)[:, 0] - line_x)
        if len(circ_uv):
            ft = image_to_feet(H, circ_uv)
            res.append(np.hypot(ft[:, 0] - circ_ctr[:, 0], ft[:, 1] - circ_ctr[:, 1]) - CIRCLE_RADIUS_FT)
        if len(board_uv):
            res.append(0.80 * (image_to_feet(H, board_uv)[:, 1] - (-RINK_HALF_WID)))
        res.append(tether_w * (image_to_feet(H, grid_uv) - grid_ft).ravel())
        return np.concatenate(res)

    p0 = np.array([H0[0, 0], H0[0, 1], H0[0, 2], H0[1, 0], H0[1, 1], H0[1, 2], H0[2, 0], H0[2, 1]], dtype=np.float64)
    try:
        sol = least_squares(residuals, p0, method="trf", loss="soft_l1", f_scale=1.2, max_nfev=30)
        p = sol.x
        H_ref = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]], dtype=np.float64)
        man_res = []
        if len(line_uv):
            man_res.append(image_to_feet(H_ref, line_uv)[:, 0] - line_x)
        if len(circ_uv):
            ft = image_to_feet(H_ref, circ_uv)
            man_res.append(np.hypot(ft[:, 0] - circ_ctr[:, 0], ft[:, 1] - circ_ctr[:, 1]) - CIRCLE_RADIUS_FT)
        if len(board_uv):
            man_res.append(image_to_feet(H_ref, board_uv)[:, 1] - (-RINK_HALF_WID))
        fin_med = float(np.median(np.abs(np.concatenate(man_res))))
        if validate_homography(H_ref, frame_hw) and fin_med <= 2.2:
            return H_ref, fin_med, n_man
    except Exception:
        pass
    return None


def validate_homography(H_i2f: np.ndarray | None, frame_hw: tuple[int, int]) -> bool:
    """First-principles projective geometry guard: checks bounds, signed orientation, and wide-to-4x-zoom scale."""
    if H_i2f is None or not np.isfinite(H_i2f).all():
        return False
    h, w = frame_hw
    try:
        H_f2i = np.linalg.inv(H_i2f)
    except np.linalg.LinAlgError:
        return False
    ctr = image_to_feet(H_i2f, np.array([[0.5 * w, 0.55 * h]]))[0]
    if not (np.isfinite(ctr).all() and abs(ctr[0]) <= 108.0 and abs(ctr[1]) <= 48.0):
        return False
    p0 = image_to_feet(H_f2i, np.array([ctr]))[0]
    px = image_to_feet(H_f2i, np.array([[ctr[0] + 3.0, ctr[1]]]))[0]
    py_near = image_to_feet(H_f2i, np.array([[ctr[0], ctr[1] + 3.0]]))[0]
    if not (np.isfinite(p0).all() and np.isfinite(px).all() and np.isfinite(py_near).all()):
        return False
    rx_px = float(px[0] - p0[0])  # +x_ft MUST project RIGHT of left ice (prevents L/R mirroring!)
    ry_px = float(py_near[1] - p0[1])  # +y_ft MUST project BELOW far ice (larger pixel y!)
    scale = w / 1280.0
    if not (12.0 * scale <= rx_px <= 420.0 * scale):
        return False
    if not (3.0 * scale <= ry_px <= 220.0 * scale):
        return False
    aspect = rx_px / max(ry_px, 1e-6)
    if not (1.1 <= aspect <= 12.0):
        return False
    return True


def solve_homography_from_features(
    features: dict,
    frame_hw: tuple[int, int],
    raw_masks: dict[str, np.ndarray] | None = None,
    prev_H: np.ndarray | None = None,
) -> dict | None:
    """Match CVFH line endpoints + faceoff circle centers, then refine overdetermined H on raw masks."""
    h, w = frame_hw
    blue_lines = _line_endpoints(features.get("BlueLine", []))
    center_lines = _line_endpoints(features.get("RedCenterLine", []))
    goal_lines = _line_endpoints(features.get("GoalLine", []))
    circles = _circle_centers(features.get("FaceoffCircle", []))

    src_pts: list[tuple[float, float]] = []
    dst_pts: list[tuple[float, float]] = []
    unclipped: list[bool] = []
    matched_names: list[str] = []

    def _is_inside(pt: tuple[float, float], margin: float = 10.0) -> bool:
        return (margin < pt[0] < w - margin) and (margin < pt[1] < h - margin)

    # Determine zone side (left=-1, right=+1) from relative x of center/blue/circles, with prev_H fallback!
    if center_lines and blue_lines:
        cx = 0.5 * (center_lines[0][0][0] + center_lines[0][1][0])
        bx = 0.5 * (blue_lines[0][0][0] + blue_lines[0][1][0])
        side = 1 if bx > cx else -1
    elif blue_lines and circles:
        bx = 0.5 * (blue_lines[0][0][0] + blue_lines[0][1][0])
        fx = float(np.mean([c[0] for c in circles]))
        side = 1 if fx > bx else -1
    elif blue_lines and goal_lines:
        bx = 0.5 * (blue_lines[0][0][0] + blue_lines[0][1][0])
        gx = 0.5 * (goal_lines[0][0][0] + goal_lines[0][1][0])
        side = 1 if gx > bx else -1
    elif goal_lines and circles:
        # Left OZ: GoalLine (-89) is LEFT of FaceoffCircle (-69) -> gx < fx -> side = -1
        gx = 0.5 * (goal_lines[0][0][0] + goal_lines[0][1][0])
        fx = float(np.mean([c[0] for c in circles]))
        side = 1 if gx > fx else -1
    elif prev_H is not None:
        prev_ctr = image_to_feet(prev_H, np.array([[0.5 * w, 0.55 * h]]))[0]
        side = 1 if (np.isfinite(prev_ctr[0]) and prev_ctr[0] >= 0.0) else -1
    else:
        side = 1

    if center_lines:
        top, bot = center_lines[0]
        src_pts.extend([top, bot])
        dst_pts.extend([(0.0, -RINK_HALF_WID), (0.0, RINK_HALF_WID)])
        unclipped.extend([_is_inside(top), _is_inside(bot)])
        matched_names.extend(["center_top", "center_bot"])

    if blue_lines:
        blue_lines.sort(key=lambda ln: 0.5 * (ln[0][0] + ln[1][0]))
        if center_lines:
            cx = 0.5 * (center_lines[0][0][0] + center_lines[0][1][0])
            left_bls = [ln for ln in blue_lines if 0.5 * (ln[0][0] + ln[1][0]) < cx - 80.0]
            right_bls = [ln for ln in blue_lines if 0.5 * (ln[0][0] + ln[1][0]) > cx + 80.0]
            for bls, x_ft, tag in [(left_bls, -25.0, "blue_L"), (right_bls, 25.0, "blue_R")]:
                if bls:
                    # Pick longest vertical span blue line on this side of center red line
                    top, bot = max(bls, key=lambda ln: abs(ln[1][1] - ln[0][1]))
                    src_pts.extend([top, bot])
                    dst_pts.extend([(x_ft, -RINK_HALF_WID), (x_ft, RINK_HALF_WID)])
                    unclipped.extend([_is_inside(top), _is_inside(bot)])
                    matched_names.extend([f"{tag}_top", f"{tag}_bot"])
        elif len(blue_lines) >= 2:
            for (top, bot), x_ft, tag in [(blue_lines[0], -25.0, "blue_L"), (blue_lines[-1], 25.0, "blue_R")]:
                src_pts.extend([top, bot])
                dst_pts.extend([(x_ft, -RINK_HALF_WID), (x_ft, RINK_HALF_WID)])
                unclipped.extend([_is_inside(top), _is_inside(bot)])
                matched_names.extend([f"{tag}_top", f"{tag}_bot"])
        else:
            top, bot = blue_lines[0]
            x_ft = 25.0 * side
            src_pts.extend([top, bot])
            dst_pts.extend([(x_ft, -RINK_HALF_WID), (x_ft, RINK_HALF_WID)])
            unclipped.extend([_is_inside(top), _is_inside(bot)])
            matched_names.extend(["blue_top", "blue_bot"])

    if goal_lines:
        top, bot = goal_lines[0]
        x_ft = 89.0 * side
        src_pts.extend([top, bot])
        dst_pts.extend([(x_ft, -GOAL_LINE_HALF_WID), (x_ft, GOAL_LINE_HALF_WID)])
        unclipped.extend([_is_inside(top), _is_inside(bot)])
        matched_names.extend(["goal_top", "goal_bot"])

    # Center-ice circle (BlueCircle class): foot position is unambiguous — (0, 0).
    for c in _circle_centers(features.get("CenterCircle", []))[:2]:
        src_pts.append(c)
        dst_pts.append((0.0, 0.0))
        unclipped.append(True)
        matched_names.append("center_ice")

    blue_n = len(blue_lines)

    def _try(src_pts_v: list, dst_pts_v: list, unclipped_v: list,
             names_v: list) -> dict | None:
        src_arr = np.array(src_pts_v, dtype=np.float64)
        dst_arr = np.array(dst_pts_v, dtype=np.float64)
        unclipped_arr = np.array(unclipped_v, dtype=bool)
        method = cv2.RANSAC if len(src_pts_v) >= 5 else 0
        H_img_to_ft, _ = cv2.findHomography(src_arr, dst_arr, method, 8.0)
        if H_img_to_ft is None:
            return None

        # Refine against full line + circle conic manifolds when raw masks exist
        resid_ft = float("nan")
        n_constraints = len(src_pts_v) * 2
        if raw_masks:
            H_img_to_ft, resid_ft, n_constraints = _refine_homography_manifolds(
                H_img_to_ft, raw_masks, frame_hw, side, blue_n,
                src_arr, dst_arr, unclipped_arr
            )

        try:
            H_ft_to_img = np.linalg.inv(H_img_to_ft)
        except np.linalg.LinAlgError:
            return None

        proj = image_to_feet(H_ft_to_img, dst_arr)
        err_px = np.linalg.norm(proj - src_arr, axis=1)
        eval_err = err_px[unclipped_arr] if np.any(unclipped_arr) else err_px
        resid_px = float(np.median(eval_err))
        ctr_ft = image_to_feet(H_img_to_ft, np.array([[0.5 * w, 0.5 * h]]))[0]
        if not np.isfinite(ctr_ft).all() or abs(ctr_ft[0]) > 115.0 or abs(ctr_ft[1]) > 55.0:
            return None
        if np.isfinite(resid_ft) and n_constraints >= 16:
            if resid_ft > 2.5 or resid_px > 40.0:
                return None
        elif resid_px > 25.0:
            return None
        if not validate_homography(H_img_to_ft, frame_hw):
            return None
        return {
            "H_image_to_feet": H_img_to_ft.tolist(),
            "H_plane_to_image": H_ft_to_img.tolist(),
            "residual_px": resid_px,
            "residual_ft": resid_ft,
            "n_constraints": int(n_constraints),
            "groups": names_v,
            "n_pts": len(src_pts_v),
        }

    # Faceoff-circle correspondences are the ambiguous part: detected dots must
    # be paired into same-end pairs (dots of one end share foot-x = ±69 and sit
    # at y = ±22) and each pair assigned to an end. With >=3 dots visible the
    # old top/bottom heuristic picked a mismatched pair and produced garbage H.
    # Generate plausible variants, best-first; _try validates each.
    circle_variants = _faceoff_variants(circles, side, h, goal_lines, blue_lines, center_lines)
    base_src, base_dst = list(src_pts), list(dst_pts)
    base_unc, base_names = list(unclipped), list(matched_names)

    best = None
    for var in circle_variants:
        s2 = base_src + [p for p, _, _ in var]
        d2 = base_dst + [q for _, q, _ in var]
        u2 = base_unc + [True] * len(var)
        n2 = base_names + [nm for _, _, nm in var]
        if len(s2) < 4:
            continue
        res = _try(s2, d2, u2, n2)
        if res is not None:
            best = res
            break
    return best


def _faceoff_variants(circles: list, side: int, h: int,
                      goal_lines: list, blue_lines: list,
                      center_lines: list) -> list[list[tuple]]:
    """Candidate (img_pt -> foot_pt) correspondence sets for detected faceoff
    dots, best-first. Each variant is a list of (src, dst, name)."""
    if not circles:
        return [[]]
    variants: list[list[tuple]] = []

    def _pair_pts(pair: list, x_ft: float) -> list[tuple]:
        pair = sorted(pair, key=lambda c: c[1])
        return [(pair[0], (x_ft, -22.0), "fo_top"),
                (pair[1], (x_ft, 22.0), "fo_bot")]

    if len(circles) == 1:
        cy = circles[0][1]
        y_ft = -22.0 if cy < 0.5 * h else 22.0
        variants.append([(circles[0], (69.0 * side, y_ft), "fo_single")])
        variants.append([(circles[0], (-69.0 * side, y_ft), "fo_single")])
        return variants

    if len(circles) == 2:
        cs = sorted(circles, key=lambda c: c[1])
        variants.append(_pair_pts(cs, 69.0 * side))
        variants.append(_pair_pts(cs, -69.0 * side))
        return variants

    # >=3 dots: greedily pair nearest neighbors in image space — dots of the
    # same end project close together; dots of opposite ends are far apart.
    pts = list(circles)
    pairs: list[list] = []
    while len(pts) >= 2:
        best_i, best_j, best_d = 0, 1, float("inf")
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = float(np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
                if d < best_d:
                    best_i, best_j, best_d = i, j, d
        pairs.append(sorted([pts[best_i], pts[best_j]], key=lambda c: c[1]))
        pts = [p for k, p in enumerate(pts) if k not in (best_i, best_j)]

    # Reference image-x for the goal_lines[0] end (mapped to x = 89*side):
    # the pair nearest it in image-x belongs to that end (dots at 69*side).
    ref_x = None
    if goal_lines:
        gl = goal_lines[0]  # (top, bot) endpoint pair -> mean image-x
        ref_x = 0.5 * (gl[0][0] + gl[1][0])
    elif blue_lines:
        # nearest blue line to the side sign acts as the end reference
        bxs = [0.5 * (b[0][0] + b[1][0]) for b in blue_lines]
        ref_x = bxs[0] if side > 0 else bxs[-1]
    elif center_lines:
        cl = center_lines[0]
        ref_x = 0.5 * (cl[0][0] + cl[1][0])

    if len(pairs) == 2:
        (pa, pb) = pairs
        ax = 0.5 * (pa[0][0] + pa[1][0])
        bx = 0.5 * (pb[0][0] + pb[1][0])
        near, far = (pa, pb) if (ref_x is None or abs(ax - ref_x) <= abs(bx - ref_x)) else (pb, pa)
        # near pair -> same end as reference (x = 69*side); far pair -> opposite
        variants.append(_pair_pts(near, 69.0 * side) + _pair_pts(far, -69.0 * side))
        variants.append(_pair_pts(near, -69.0 * side) + _pair_pts(far, 69.0 * side))
    else:
        # single pair + leftover dots: use the pair, try both end signs
        variants.append(_pair_pts(pairs[0], 69.0 * side))
        variants.append(_pair_pts(pairs[0], -69.0 * side))
    return variants


def smooth_homography_pgl3(H_prev: np.ndarray, H_curr: np.ndarray, alpha: float, frame_hw: tuple[int, int]) -> np.ndarray:
    """Exact PGL(3) EMA smoothing: blend 4 interior image corners in rink-feet space and refit exact H."""
    h, w = frame_hw
    img_pts = np.array(
        [[0.25 * w, 0.35 * h], [0.75 * w, 0.35 * h], [0.75 * w, 0.75 * h], [0.25 * w, 0.75 * h]],
        dtype=np.float32,
    )
    ft_prev = image_to_feet(H_prev, img_pts)
    ft_curr = image_to_feet(H_curr, img_pts)
    ft_blend = (alpha * ft_curr + (1.0 - alpha) * ft_prev).astype(np.float32)
    return cv2.getPerspectiveTransform(img_pts, ft_blend).astype(np.float64)


def image_to_feet(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    pts = np.column_stack([pts_xy, np.ones(len(pts_xy))])
    q = (H @ pts.T).T
    return q[:, :2] / np.where(np.abs(q[:, 2:3]) < 1e-9, 1e-9, q[:, 2:3])


def template_points(step_ft: float = 1.0) -> dict[str, np.ndarray]:
    ys = np.arange(-RINK_HALF_WID, RINK_HALF_WID + 1e-6, step_ft)
    ang = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    out = {
        "center": np.stack([np.zeros_like(ys), ys], 1),
        "blue": np.concatenate([np.stack([np.full_like(ys, s * 25.0), ys], 1) for s in (-1, 1)]),
        "goal": np.concatenate([np.stack([np.full_like(ys, s * 89.0), ys], 1) for s in (-1, 1)]),
        "bcircle": np.stack([15 * np.cos(ang), 15 * np.sin(ang)], 1),
        "rcircle": np.concatenate([np.stack([sx * 69 + 15 * np.cos(ang), sy * 22 + 15 * np.sin(ang)], 1)
                                   for sx in (-1, 1) for sy in (-1, 1)]),
    }
    return out


def estimate_frame_similarity(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    exclude_boxes: np.ndarray | None = None,
    rink_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Estimate 4-DOF similarity A_c2p (2x3) mapping curr_gray pixels -> prev_gray pixels via bidirectional LK.

    Falls back cleanly from ice-plane mask -> full ice+dasher-boards mask -> FFT phase correlation
    so zoomed-in white-ice shots NEVER lose tracking!
    """
    h, w = curr_gray.shape[:2]

    # Build static broadcast UI exclusion mask once (scorebug / network bug)
    static_ui = np.zeros((h, w), dtype=np.uint8)
    diff = cv2.absdiff(curr_gray, prev_gray)
    if float(np.median(diff)) >= 1.5:
        gx = cv2.Sobel(curr_gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(curr_gray, cv2.CV_16S, 0, 1, ksize=3)
        grad = cv2.convertScaleAbs(gx) + cv2.convertScaleAbs(gy)
        static_ui = ((diff <= 1) & (grad >= 35)).astype(np.uint8) * 255
        static_ui[int(0.18 * h) : int(0.85 * h), :] = 0
        static_ui = cv2.dilate(static_ui, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))

    def _build_mask(include_boards: bool) -> np.ndarray:
        if (not include_boards) and rink_mask is not None and np.any(rink_mask):
            rm = (rink_mask > 0).astype(np.uint8) * 255
            m = cv2.dilate(rm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 15)))
        else:
            m = np.full((h, w), 255, dtype=np.uint8)
            m[: int(0.06 * h if include_boards else 0.14 * h), :] = 0
            m[int(0.94 * h) :, :] = 0
        # Always exclude scorebug corners
        m[: int(0.18 * h), : int(0.24 * w)] = 0
        m[: int(0.15 * h), int(0.82 * w) :] = 0
        m[static_ui > 0] = 0
        if exclude_boxes is not None and len(exclude_boxes):
            for b in exclude_boxes:
                x1, y1, x2, y2 = map(int, b)
                m[max(0, y1 - 10) : min(h, y2 + 10), max(0, x1 - 10) : min(w, x2 + 10)] = 0
        return m

    lk_params = dict(
        winSize=(27, 27),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    # Pass 1: ice-plane mask; Pass 2: include crisp dasher-board ads (Infosys/App/dasher) for zoomed white-ice shots!
    for include_boards in (False, True):
        mask = _build_mask(include_boards)
        pts1 = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=500, qualityLevel=0.005, minDistance=12, blockSize=7, mask=mask
        )
        if pts1 is not None and len(pts1) >= 12:
            pts2, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts1, None, **lk_params)
            pts1_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts2, None, **lk_params)
            fb_err = np.linalg.norm(pts1 - pts1_back, axis=2).ravel()
            good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.0)
            if int(good.sum()) >= 10:
                p1 = pts1[good].reshape(-1, 1, 2)
                p2 = pts2[good].reshape(-1, 1, 2)
                A_c2p, inliers = cv2.estimateAffinePartial2D(p2, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if A_c2p is not None and inliers is not None and int(inliers.sum()) >= 8:
                    sc = float(np.hypot(A_c2p[0, 0], A_c2p[0, 1]))
                    if 0.88 <= sc <= 1.12:
                        return A_c2p.astype(np.float64)

        orb = cv2.ORB_create(nfeatures=800)
        kp1, des1 = orb.detectAndCompute(prev_gray, mask)
        kp2, des2 = orb.detectAndCompute(curr_gray, mask)
        if des1 is not None and des2 is not None and len(kp1) >= 10 and len(kp2) >= 10:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:150]
            if len(matches) >= 10:
                p1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                p2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                A_c2p, inliers = cv2.estimateAffinePartial2D(p2, p1, method=cv2.RANSAC, ransacReprojThreshold=3.5)
                if A_c2p is not None and inliers is not None and int(inliers.sum()) >= 8:
                    sc = float(np.hypot(A_c2p[0, 0], A_c2p[0, 1]))
                    if 0.88 <= sc <= 1.12:
                        return A_c2p.astype(np.float64)

    # Pass 3 (guaranteed fallback): FFT phase correlation on upper board/ice strip (pure 2D pan even under heavy blur!)
    try:
        y0, y1 = int(0.14 * h), int(0.50 * h)
        x0, x1 = int(0.22 * w), int(0.84 * w)
        a = prev_gray[y0:y1, x0:x1].astype(np.float32)
        b = curr_gray[y0:y1, x0:x1].astype(np.float32)
        win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(b, a, win)
        if resp > 0.08 and abs(dx) < 120.0 and abs(dy) < 60.0:
            return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float64)
    except Exception:
        pass
    return None


def chain_homography_orb(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_H_img_to_ft: np.ndarray,
    exclude_boxes: np.ndarray | None = None,
    rink_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Propagate previous homography across camera pan/zoom via 4-DOF similarity LK (prevents projective blowup!)."""
    h, w = curr_gray.shape[:2]
    A_c2p = estimate_frame_similarity(prev_gray, curr_gray, exclude_boxes=exclude_boxes, rink_mask=rink_mask)
    if A_c2p is None:
        return None
    H_new = prev_H_img_to_ft @ np.vstack([A_c2p, [0.0, 0.0, 1.0]])
    if not np.isfinite(H_new).all() or abs(H_new[2, 2]) <= 1e-9:
        return None
    H_new = H_new / H_new[2, 2]
    return H_new if validate_homography(H_new, (h, w)) else None


def overlay_template(frame: np.ndarray, H_ft_to_img: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    vis = frame.copy()
    colors = {"center": (0, 0, 255), "blue": (255, 80, 0), "goal": (0, 220, 255), "bcircle": (255, 255, 0), "rcircle": (0, 255, 0)}
    for g, pts in template_points(1.5).items():
        uv = image_to_feet(H_ft_to_img, pts)
        col = colors.get(g, (0, 255, 0))
        for x, y in uv:
            if np.isfinite(x) and 0 <= x < w and 0 <= y < h:
                cv2.circle(vis, (int(x), int(y)), 2, col, -1)
    return vis


def transfer_homography_across_cut(
    prev_players: list[dict],
    curr_players: list[dict],
    prev_puck: tuple[float, float] | None,
    curr_puck_px: tuple[float, float] | None,
    frame_hw: tuple[int, int],
    prev_H: np.ndarray | None = None,
    curr_raw_masks: dict[str, np.ndarray] | None = None,
    curr_kickplate_uv: np.ndarray | None = None,
) -> np.ndarray | None:
    """First-principles cross-cut homography transfer (wide -> zoomed):
    Fits a 4-DOF similarity from curr pixels -> prev pixels using matched same-team players + puck,
    composes H0 = prev_H @ A_curr_to_prev (zero projective degeneracy!), then refines against
    the visible yellow kickplate (y=-42.5 ft) and any CVFH circle/line masks.
    """
    h, w = frame_hw
    if len(prev_players) < 2 or len(curr_players) < 2:
        return None

    # Compute prev pixels (or use foot_x_px/foot_y_px directly) + feet for matched anchors
    src_curr_px: list[tuple[float, float]] = []
    dst_prev_px: list[tuple[float, float]] = []
    dst_prev_ft: list[tuple[float, float]] = []

    H_prev_f2i = None
    if prev_H is not None:
        try:
            H_prev_f2i = np.linalg.inv(prev_H)
        except np.linalg.LinAlgError:
            H_prev_f2i = None

    if prev_puck is not None and curr_puck_px is not None:
        src_curr_px.append((float(curr_puck_px[0]), float(curr_puck_px[1])))
        dst_prev_ft.append((float(prev_puck[0]), float(prev_puck[1])))
        if H_prev_f2i is not None:
            p_prev_px = image_to_feet(H_prev_f2i, np.array([[prev_puck[0], prev_puck[1]]]))[0]
            dst_prev_px.append((float(p_prev_px[0]), float(p_prev_px[1])))

    ref_x = prev_puck[0] if prev_puck is not None else float(np.median([p["foot_x_ft"] for p in prev_players if np.isfinite(p.get("foot_x_ft", np.nan))]))
    ref_y = prev_puck[1] if prev_puck is not None else float(np.median([p["foot_y_ft"] for p in prev_players if np.isfinite(p.get("foot_y_ft", np.nan))]))

    for team in ("HOME", "AWAY"):
        pp = [p for p in prev_players if p.get("team") == team and np.isfinite(p.get("foot_x_ft", np.nan))]
        cp = [p for p in curr_players if p.get("team") == team]
        if not pp or not cp:
            continue
        pp.sort(key=lambda p: np.hypot(p["foot_x_ft"] - ref_x, p["foot_y_ft"] - ref_y))
        pp_sel = sorted(pp[: len(cp)], key=lambda p: p["foot_x_ft"])
        cp_sel = sorted(cp, key=lambda p: p["foot_x_px"])
        for a, b in zip(cp_sel, pp_sel):
            src_curr_px.append((float(a["foot_x_px"]), float(a["foot_y_px"])))
            dst_prev_ft.append((float(b["foot_x_ft"]), float(b["foot_y_ft"])))
            dst_prev_px.append((float(b["foot_x_px"]), float(b["foot_y_px"])))

    if len(src_curr_px) < 3:
        return None

    H0 = None
    if prev_H is not None and len(dst_prev_px) == len(src_curr_px):
        # 4-DOF similarity from zoomed frame pixels -> wide frame pixels: preserves exact broadcast perspective!
        src_arr = np.asarray(src_curr_px, dtype=np.float32).reshape(-1, 1, 2)
        dst_arr = np.asarray(dst_prev_px, dtype=np.float32).reshape(-1, 1, 2)
        A_c2p, _ = cv2.estimateAffinePartial2D(src_arr, dst_arr, method=cv2.LMEDS)
        if A_c2p is not None and np.isfinite(A_c2p).all():
            sc = float(np.hypot(A_c2p[0, 0], A_c2p[0, 1]))
            # Zoom-in means zoomed-frame -> wide-frame scale is in [0.18, 0.95] (1.05x to 5.5x zoom)
            if 0.15 <= sc <= 1.25:
                H_cand = prev_H @ np.vstack([A_c2p.astype(np.float64), [0.0, 0.0, 1.0]])
                H_cand = H_cand / (H_cand[2, 2] if abs(H_cand[2, 2]) > 1e-9 else 1.0)
                if validate_homography(H_cand, frame_hw):
                    H0 = H_cand

    if H0 is None and len(src_curr_px) >= 4:
        A, _ = cv2.estimateAffine2D(np.asarray(src_curr_px, dtype=np.float64), np.asarray(dst_prev_ft, dtype=np.float64), method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if A is not None:
            H_cand = np.vstack([A, [0.0, 0.0, 1.0]])
            if validate_homography(H_cand, frame_hw):
                H0 = H_cand

    if H0 is None:
        return None

    # Refine H0 immediately against the crisp yellow kickplate (y = -42.5 ft) + any CVFH circle/line masks!
    if curr_kickplate_uv is not None or curr_raw_masks:
        pref = refine_homography_from_prior(H0, curr_raw_masks, frame_hw, kickplate_uv=curr_kickplate_uv)
        if pref is not None:
            H0 = pref[0]
    return H0 if validate_homography(H0, frame_hw) else None


def fuse_forward_backward_homographies(
    H_fwd: list[np.ndarray | None],
    dist_fwd: list[int],
    H_bwd: list[np.ndarray | None],
    dist_bwd: list[int],
    frame_hw: tuple[int, int],
) -> list[np.ndarray | None]:
    """Fuse forward & backward propagated homographies via inverse-distance PGL(3) weighting."""
    out: list[np.ndarray | None] = []
    for hf, df, hb, db in zip(H_fwd, dist_fwd, H_bwd, dist_bwd):
        if hf is None and hb is None:
            out.append(None)
        elif hf is None:
            out.append(hb)
        elif hb is None:
            out.append(hf)
        else:
            wf = 1.0 / (df + 1.0)
            wb = 1.0 / (db + 1.0)
            out.append(smooth_homography_pgl3(hf, hb, wb / (wf + wb), frame_hw))
    return out


_PTZ_R_BASE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float64)


def ptz_rotation(pan: float, tilt: float, roll: float) -> np.ndarray:
    """Broadcast PTZ rotation matrix (world X=right, Y=near-boards, Z=up -> camera x=right, y=down, z=forward)."""
    cp, sp_ = np.cos(pan), np.sin(pan)
    ct, st = np.cos(tilt), np.sin(tilt)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz_w = np.array([[cp, -sp_, 0.0], [sp_, cp, 0.0], [0.0, 0.0, 1.0]])
    Rx_c = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
    Rz_c = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return Rz_c @ Rx_c @ _PTZ_R_BASE @ Rz_w


def ptz_H_ft_to_img(
    Xc: float, Yc: float, Zc: float, roll: float, pan: float, tilt: float, log_f: float, frame_hw: tuple[int, int]
) -> np.ndarray:
    """Exact projective ice-plane (Z=0, feet) -> image (px) homography for a fixed-tripod PTZ broadcast camera."""
    h, w = frame_hw
    f = float(np.exp(log_f))
    K = np.array([[f, 0.0, 0.5 * w], [0.0, f, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = ptz_rotation(pan, tilt, roll)
    t_col = -(R @ np.array([Xc, Yc, Zc], dtype=np.float64))
    return K @ np.column_stack([R[:, 0], R[:, 1], t_col])


def propagate_homography_optical_flow(
    prev_H_i2f: np.ndarray,
    gray_prev: np.ndarray,
    gray_curr: np.ndarray,
    exclude_boxes: np.ndarray | None = None,
    max_pts: int = 48,
) -> np.ndarray | None:
    """Propagate image→feet homography across a PTZ/zoom step via RANSAC LK on static arena points.

    Free (OpenCV only). Maps: u_curr ≈ H_flow @ u_prev, feet = H_i2f_prev @ u_prev
    ⇒ H_i2f_curr = H_i2f_prev @ inv(H_flow).
    """
    if prev_H_i2f is None or gray_prev is None or gray_curr is None:
        return None
    if gray_prev.shape != gray_curr.shape:
        return None
    h, w = gray_prev.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    # Ignore scorebug / ticker / player boxes (parallax)
    mask[: int(0.16 * h), : int(0.28 * w)] = 0
    mask[: int(0.14 * h), int(0.82 * w) :] = 0
    mask[int(0.92 * h) :, :] = 0
    if exclude_boxes is not None and len(exclude_boxes):
        for b in exclude_boxes:
            x1, y1, x2, y2 = map(int, b[:4])
            mask[max(0, y1 - 6) : min(h, y2 + 6), max(0, x1 - 6) : min(w, x2 + 6)] = 0
    pts1 = cv2.goodFeaturesToTrack(gray_prev, maxCorners=400, qualityLevel=0.01, minDistance=12, mask=mask)
    if pts1 is None or len(pts1) < 16:
        return None
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01))
    pts2, st1, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, pts1, None, **lk)
    pts1b, st2, _ = cv2.calcOpticalFlowPyrLK(gray_curr, gray_prev, pts2, None, **lk)
    if pts2 is None or pts1b is None:
        return None
    fb = np.linalg.norm(pts1.reshape(-1, 2) - pts1b.reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
    if int(ok.sum()) < 12:
        return None
    p1 = pts1[ok].reshape(-1, 2).astype(np.float64)
    p2 = pts2[ok].reshape(-1, 2).astype(np.float64)
    H_flow, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 2.5)
    if H_flow is None or inl is None or int(inl.sum()) < 10:
        return None
    try:
        H_flow_inv = np.linalg.inv(H_flow)
        H_new = prev_H_i2f @ H_flow_inv
        H_new = H_new / (H_new[2, 2] if abs(H_new[2, 2]) > 1e-9 else 1.0)
    except np.linalg.LinAlgError:
        return None
    if not validate_homography(H_new, (h, w)):
        return None
    return H_new


def extract_static_arena_flow(
    grays: list[np.ndarray],
    exclude_boxes_list: list[np.ndarray] | None = None,
    max_pts: int = 28,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract RANSAC-verified static arena LK correspondences (zero parallax for any fixed-tripod PTZ camera)."""
    T = len(grays)
    if T < 2:
        return []
    h, w = grays[0].shape[:2]
    lk_params = dict(
        winSize=(23, 23),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(T - 1):
        g1, g2 = grays[t], grays[t + 1]
        mask = np.full((h, w), 255, dtype=np.uint8)
        mask[: int(0.16 * h), : int(0.24 * w)] = 0
        mask[: int(0.14 * h), int(0.84 * w) :] = 0
        mask[int(0.93 * h) :, :] = 0
        if exclude_boxes_list is not None and len(exclude_boxes_list[t]):
            for b in exclude_boxes_list[t]:
                x1, y1, x2, y2 = map(int, b)
                mask[max(0, y1 - 8) : min(h, y2 + 8), max(0, x1 - 8) : min(w, x2 + 8)] = 0
        pts1 = cv2.goodFeaturesToTrack(g1, maxCorners=320, qualityLevel=0.008, minDistance=16, mask=mask)
        if pts1 is None or len(pts1) < 12:
            pairs.append((np.zeros((0, 2)), np.zeros((0, 2))))
            continue
        pts2, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts1, None, **lk_params)
        pts1b, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, pts2, None, **lk_params)
        fb = np.linalg.norm(pts1 - pts1b, axis=2).ravel()
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.2)
        if int(ok.sum()) < 10:
            pairs.append((np.zeros((0, 2)), np.zeros((0, 2))))
            continue
        p1, p2 = pts1[ok].reshape(-1, 2), pts2[ok].reshape(-1, 2)
        _, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
        if inl is not None and int(inl.sum()) >= 10:
            m = inl.ravel().astype(bool)
            p1, p2 = p1[m], p2[m]
            step = max(1, len(p1) // max_pts)
            pairs.append((p1[::step][:max_pts].astype(np.float64), p2[::step][:max_pts].astype(np.float64)))
        else:
            pairs.append((np.zeros((0, 2)), np.zeros((0, 2))))
    return pairs


def solve_shot_ptz_bundle_adjustment(
    grays: list[np.ndarray],
    kick_uv_list: list[np.ndarray],
    seg_masks: dict[int, dict[str, np.ndarray]],
    seg_feats: dict[int, dict],
    exclude_boxes_list: list[np.ndarray] | None = None,
    H_init_list: list[np.ndarray | None] | None = None,
    anchor_pts_t0: list[tuple[float, float, float, float]] | None = None,
    init_tripod: tuple[float, float, float, float] | None = None,
    f_bounds: tuple[float, float] = (700.0, 9000.0),
) -> tuple[list[np.ndarray | None], list[float], dict]:
    """First-principles Global Fixed-Tripod PTZ Camera Bundle Adjustment for an entire broadcast shot.

    Jointly optimizes 4 shared global arena camera parameters (Xc, Yc, Zc, roll) + 3 per-frame
    parameters (pan_t, tilt_t, log_f_t) against:
      1. All CVFH rink line/circle manifolds + HSV yellow kickplate (y = -42.5 ft).
      2. Exact zero-parallax inter-frame pure-rotation optical flow K_{t+1} R_{t+1} R_t^T K_t^-1.
      3. Broadcast fluid-head 2nd-derivative angular/zoom smoothness.
    Eliminates unconstrained 8-DOF breathing, camera teleporting, and mid-pan jumps!
    """
    from scipy.ndimage import median_filter
    from scipy.sparse import lil_matrix

    T = len(grays)
    h, w = grays[0].shape[:2]
    cx_img, cy_img = 0.5 * w, 0.5 * h

    flow_pairs = extract_static_arena_flow(grays, exclude_boxes_list=exclude_boxes_list, max_pts=28)

    # Build rough initial H per frame for landmark identity labeling
    H_rough: list[np.ndarray | None] = list(H_init_list) if H_init_list is not None else [None] * T
    if all(H is None for H in H_rough):
        for t in sorted(seg_masks.keys()):
            rres = solve_homography_from_features(seg_feats.get(t, {}), (h, w), raw_masks=seg_masks[t])
            if rres is not None and float(rres.get("residual_ft", 99.0)) < 1.2:
                H_rough[t] = np.array(rres["H_image_to_feet"], dtype=np.float64)
    for t in range(1, T):
        if H_rough[t] is None and H_rough[t - 1] is not None and len(flow_pairs[t - 1][0]) >= 8:
            A, _ = cv2.estimateAffinePartial2D(flow_pairs[t - 1][1], flow_pairs[t - 1][0])
            if A is not None:
                H_rough[t] = H_rough[t - 1] @ np.vstack([A, [0.0, 0.0, 1.0]])
    for t in range(T - 2, -1, -1):
        if H_rough[t] is None and H_rough[t + 1] is not None and len(flow_pairs[t][0]) >= 8:
            A, _ = cv2.estimateAffinePartial2D(flow_pairs[t][0], flow_pairs[t][1])
            if A is not None:
                H_rough[t] = H_rough[t + 1] @ np.vstack([A, [0.0, 0.0, 1.0]])

    if any(H is None for H in H_rough):
        n_seed = sum(1 for H in H_rough if H is not None)
        return H_rough, [float("nan")] * T, {"ok": False, "reason": "no_seed" if n_seed == 0 else "partial_seed",
                                             "seeded": n_seed, "frames": T}

    def _collect_observations(H_ref_list: list[np.ndarray], tol_line: float, tol_circ: float, tol_board: float):
        raw_ctrs = np.array([image_to_feet(H, np.array([[cx_img, cy_img]]))[0] for H in H_ref_list])
        ctr_x_sm = median_filter(raw_ctrs[:, 0], size=min(9, max(3, T | 1)))
        obs_lines, obs_circles, obs_boards = {}, {}, {}
        for t in range(T):
            H0 = H_ref_list[t]
            if len(kick_uv_list[t]) >= 6 and (t % 2 == 0 or T <= 50):
                bft = image_to_feet(H0, kick_uv_list[t])
                ok = (np.abs(bft[:, 0]) < 66.0) & (np.abs(bft[:, 1] - (-RINK_HALF_WID)) < tol_board)
                if int(ok.sum()) >= 6:
                    obs_boards[t] = kick_uv_list[t][ok]
            if t not in seg_masks:
                continue
            rm = seg_masks[t]
            luv, lx = [], []
            for cname in ("RedCenterLine", "BlueLine", "GoalLine"):
                m = rm.get(cname)
                if m is None or not np.any(m):
                    continue
                pts = _subsample_mask_pts(m, max_pts=24)
                if len(pts) < 6:
                    continue
                ft0 = image_to_feet(H0, pts)
                if cname == "BlueLine":
                    xt = np.where(ft0[:, 0] < 0.0, -25.0, 25.0)
                elif cname == "GoalLine":
                    xt = np.full(len(pts), -89.0 if ctr_x_sm[t] < 0.0 else 89.0)
                else:
                    xt = np.zeros(len(pts))
                ok = np.abs(ft0[:, 0] - xt) < tol_line
                if int(ok.sum()) >= 6:
                    luv.append(pts[ok])
                    lx.append(xt[ok])
            if luv:
                obs_lines[t] = (np.vstack(luv), np.concatenate(lx))

            cuv, cct = [], []
            cm = np.zeros((h, w), dtype=np.uint8)
            for cname in ("FaceoffCircle", "RedCircle", "BlueCircle"):
                m = rm.get(cname)
                if m is not None and np.any(m):
                    cm |= m.astype(np.uint8) * 255
            if np.any(cm):
                cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for cnt in cnts:
                    if cv2.contourArea(cnt) < 350 or len(cnt) < 12:
                        continue
                    pts = cnt.reshape(-1, 2).astype(np.float64)
                    step = max(1, len(pts) // 24)
                    pts = pts[::step][:24]
                    ft0 = image_to_feet(H0, pts)
                    c0 = ft0.mean(axis=0)
                    dists = [float(np.hypot(c0[0] - cx, c0[1] - cy)) for cx, cy in NHL_CIRCLES]
                    bi = int(np.argmin(dists))
                    if dists[bi] > 16.0:
                        continue
                    cx, cy = NHL_CIRCLES[bi]
                    ok = np.abs(np.hypot(ft0[:, 0] - cx, ft0[:, 1] - cy) - CIRCLE_RADIUS_FT) < tol_circ
                    if int(ok.sum()) >= 8:
                        cuv.append(pts[ok])
                        cct.append(np.tile([cx, cy], (int(ok.sum()), 1)))
            if cuv:
                obs_circles[t] = (np.vstack(cuv), np.vstack(cct))
        return obs_lines, obs_circles, obs_boards, ctr_x_sm

    # Initial parameter vector
    n_params = 4 + 3 * T
    x_cur = np.zeros(n_params, dtype=np.float64)
    if init_tripod is not None:
        x_cur[0:4] = list(init_tripod)
    else:
        x_cur[0:4] = [0.0, 130.0, 44.0, 0.0]

    # Estimate initial focal length from H_rough[0] scale
    H0_inv = np.linalg.inv(H_rough[0])
    c0_ft = image_to_feet(H_rough[0], np.array([[cx_img, cy_img]]))[0]
    p_a = image_to_feet(H0_inv, np.array([c0_ft]))[0]
    p_b = image_to_feet(H0_inv, np.array([[c0_ft[0] + 5.0, c0_ft[1]]]))[0]
    px_per_ft = max(5.0, float(abs(p_b[0] - p_a[0])) / 5.0)
    dist_est = float(np.hypot(c0_ft[0] - x_cur[0], np.hypot(c0_ft[1] - x_cur[1], x_cur[2])))
    f_init = float(np.clip(px_per_ft * dist_est, f_bounds[0] * 1.1, f_bounds[1] * 0.9))

    obs_lines, obs_circles, obs_boards, ctr_x_sm = _collect_observations(H_rough, 12.0, 9.0, 14.0)
    for t in range(T):
        c_t = image_to_feet(H_rough[t], np.array([[cx_img, cy_img]]))[0]
        dx = float(ctr_x_sm[t] - x_cur[0])
        dy = float(x_cur[1] - np.clip(c_t[1], -42.0, 42.0))
        x_cur[4 + 3 * t] = -np.arctan2(dx, max(dy, 30.0))
        x_cur[4 + 3 * t + 1] = np.clip(np.arctan2(x_cur[2], np.hypot(dx, max(dy, 30.0))), 0.08, 0.85)
        x_cur[4 + 3 * t + 2] = np.log(f_init)

    lb = np.full(n_params, -np.inf)
    ub = np.full(n_params, np.inf)
    if init_tripod is not None:
        # Tight arena-tripod bounds around known camera (prevents depth/focal gauge drift on zoomed shots!)
        Xc0, Yc0, Zc0, r0 = init_tripod
        lb[0:4] = [Xc0 - 15.0, max(55.0, Yc0 - 25.0), max(18.0, Zc0 - 12.0), -0.06]
        ub[0:4] = [Xc0 + 15.0, Yc0 + 25.0, Zc0 + 12.0, 0.06]
    else:
        lb[0:4] = [-40.0, 60.0, 18.0, -0.08]
        ub[0:4] = [40.0, 260.0, 120.0, 0.08]
    for t in range(T):
        lb[4 + 3 * t : 4 + 3 * t + 3] = [-1.25, 0.05, np.log(f_bounds[0])]
        ub[4 + 3 * t : 4 + 3 * t + 3] = [1.25, 0.95, np.log(f_bounds[1])]

    def _run_ba_stage(x_start, o_lines, o_circs, o_boards, max_nfev: int):
        res_meta, n_res = [], 0
        for t in range(T):
            if t in o_lines:
                m = len(o_lines[t][0]); res_meta.append(("line", t, n_res, m)); n_res += m
            if t in o_circs:
                m = len(o_circs[t][0]); res_meta.append(("circ", t, n_res, m)); n_res += m
            if t in o_boards:
                m = len(o_boards[t]); res_meta.append(("board", t, n_res, m)); n_res += m
        if anchor_pts_t0:
            m = 2 * len(anchor_pts_t0); res_meta.append(("anc0", 0, n_res, m)); n_res += m
        for t in range(T - 1):
            m = len(flow_pairs[t][0])
            if m > 0:
                res_meta.append(("flow", t, n_res, 2 * m)); n_res += 2 * m
        for t in range(1, T - 1):
            res_meta.append(("smooth", t, n_res, 3)); n_res += 3

        J_pat = lil_matrix((n_res, n_params), dtype=np.int8)
        for kind, t, r0, m in res_meta:
            if kind in ("line", "circ", "board", "anc0"):
                J_pat[r0 : r0 + m, 0:4] = 1
                J_pat[r0 : r0 + m, 4 + 3 * t : 4 + 3 * t + 3] = 1
            elif kind == "flow":
                J_pat[r0 : r0 + m, 3] = 1
                J_pat[r0 : r0 + m, 4 + 3 * t : 4 + 3 * (t + 1) + 3] = 1
            elif kind == "smooth":
                J_pat[r0 : r0 + m, 4 + 3 * (t - 1) : 4 + 3 * (t + 1) + 3] = 1

        anc_uv = np.array([[a[0], a[1]] for a in anchor_pts_t0], dtype=np.float64) if anchor_pts_t0 else None
        anc_ft = np.array([[a[2], a[3]] for a in anchor_pts_t0], dtype=np.float64) if anchor_pts_t0 else None

        def residuals(x: np.ndarray) -> np.ndarray:
            Xc, Yc, Zc, roll = x[0], x[1], x[2], x[3]
            C_vec = np.array([Xc, Yc, Zc], dtype=np.float64)
            out = np.empty(n_res, dtype=np.float64)
            Rs, Ks, K_invs, H_i2fs = [], [], [], []
            for t in range(T):
                pan, tilt, lf = x[4 + 3 * t], x[4 + 3 * t + 1], x[4 + 3 * t + 2]
                f = np.exp(lf)
                K = np.array([[f, 0.0, cx_img], [0.0, f, cy_img], [0.0, 0.0, 1.0]])
                K_inv = np.array([[1.0 / f, 0.0, -cx_img / f], [0.0, 1.0 / f, -cy_img / f], [0.0, 0.0, 1.0]])
                R = ptz_rotation(pan, tilt, roll)
                H_f2i = K @ np.column_stack([R[:, 0], R[:, 1], -(R @ C_vec)])
                Rs.append(R); Ks.append(K); K_invs.append(K_inv); H_i2fs.append(np.linalg.inv(H_f2i))

            for kind, t, r0, m in res_meta:
                if kind == "line":
                    uv, xt = o_lines[t]
                    out[r0 : r0 + m] = image_to_feet(H_i2fs[t], uv)[:, 0] - xt
                elif kind == "circ":
                    uv, ctr = o_circs[t]
                    ft = image_to_feet(H_i2fs[t], uv)
                    out[r0 : r0 + m] = np.hypot(ft[:, 0] - ctr[:, 0], ft[:, 1] - ctr[:, 1]) - CIRCLE_RADIUS_FT
                elif kind == "board":
                    uv = o_boards[t]
                    out[r0 : r0 + m] = 1.2 * (image_to_feet(H_i2fs[t], uv)[:, 1] - (-RINK_HALF_WID))
                elif kind == "anc0":
                    out[r0 : r0 + m] = 2.0 * (image_to_feet(H_i2fs[0], anc_uv) - anc_ft).ravel()
                elif kind == "flow":
                    p1, p2 = flow_pairs[t]
                    H_12 = Ks[t + 1] @ (Rs[t + 1] @ Rs[t].T) @ K_invs[t]
                    out[r0 : r0 + m] = 0.25 * (image_to_feet(H_12, p1) - p2).ravel()
                elif kind == "smooth":
                    i0, i1, i2 = 4 + 3 * (t - 1), 4 + 3 * t, 4 + 3 * (t + 1)
                    out[r0] = 40.0 * (x[i0] - 2.0 * x[i1] + x[i2])
                    out[r0 + 1] = 60.0 * (x[i0 + 1] - 2.0 * x[i1 + 1] + x[i2 + 1])
                    out[r0 + 2] = 60.0 * (x[i0 + 2] - 2.0 * x[i1 + 2] + x[i2 + 2])
            return out

        # TRF rejects x0 outside bounds: clamp strictly inside [lb, ub] (fixes chunk "Initial guess is outside of provided bounds")
        span = np.where(np.isfinite(ub - lb), ub - lb, 1.0)
        x_start = np.clip(np.asarray(x_start, dtype=np.float64), lb + 1e-6 * span, ub - 1e-6 * span)
        return least_squares(
            residuals, x_start, jac_sparsity=J_pat, bounds=(lb, ub),
            method="trf", loss="soft_l1", f_scale=0.5, max_nfev=max_nfev, verbose=0,
        )

    # Stage 1: coarse global convergence
    sol1 = _run_ba_stage(x_cur, obs_lines, obs_circles, obs_boards, max_nfev=55)
    Xc, Yc, Zc, roll = sol1.x[0:4]
    H_s1 = [np.linalg.inv(ptz_H_ft_to_img(Xc, Yc, Zc, roll, *sol1.x[4 + 3 * t : 4 + 3 * t + 3], (h, w))) for t in range(T)]

    # Stage 2: re-label all landmarks with Stage-1 accurate PTZ geometry (tight outlier gates!) and polish
    obs_lines2, obs_circles2, obs_boards2, _ = _collect_observations(H_s1, 4.5, 4.0, 4.5)
    sol2 = _run_ba_stage(sol1.x, obs_lines2, obs_circles2, obs_boards2, max_nfev=40)
    Xc, Yc, Zc, roll = sol2.x[0:4]

    H_out: list[np.ndarray | None] = []
    res_out: list[float] = []
    all_line, all_board, all_flow = [], [], []
    for t in range(T):
        pan, tilt, lf = sol2.x[4 + 3 * t : 4 + 3 * t + 3]
        H_i2f = np.linalg.inv(ptz_H_ft_to_img(Xc, Yc, Zc, roll, pan, tilt, lf, (h, w)))
        H_out.append(H_i2f)
        errs = []
        if t in obs_lines2:
            uv, xt = obs_lines2[t]
            e = np.abs(image_to_feet(H_i2f, uv)[:, 0] - xt)
            errs.append(e); all_line.append(e)
        if t in obs_boards2:
            e = np.abs(image_to_feet(H_i2f, obs_boards2[t])[:, 1] - (-RINK_HALF_WID))
            errs.append(e); all_board.append(e)
        if t in obs_circles2:
            uv, ctr = obs_circles2[t]
            ft = image_to_feet(H_i2f, uv)
            errs.append(np.abs(np.hypot(ft[:, 0] - ctr[:, 0], ft[:, 1] - ctr[:, 1]) - CIRCLE_RADIUS_FT))
        res_out.append(float(np.median(np.concatenate(errs))) if errs else float("nan"))
        if t < T - 1 and len(flow_pairs[t][0]):
            p1, p2 = flow_pairs[t]
            f1, f2 = np.exp(lf), np.exp(sol2.x[4 + 3 * (t + 1) + 2])
            K1_inv = np.array([[1.0 / f1, 0.0, -cx_img / f1], [0.0, 1.0 / f1, -cy_img / f1], [0.0, 0.0, 1.0]])
            K2 = np.array([[f2, 0.0, cx_img], [0.0, f2, cy_img], [0.0, 0.0, 1.0]])
            R1 = ptz_rotation(pan, tilt, roll)
            R2 = ptz_rotation(sol2.x[4 + 3 * (t + 1)], sol2.x[4 + 3 * (t + 1) + 1], roll)
            all_flow.append(np.linalg.norm(image_to_feet(K2 @ R2 @ R1.T @ K1_inv, p1) - p2, axis=1))

    meta = {
        "ok": True,
        "tripod": (float(Xc), float(Yc), float(Zc), float(roll)),
        "pan": [float(sol2.x[4 + 3 * t]) for t in range(T)],
        "tilt": [float(sol2.x[4 + 3 * t + 1]) for t in range(T)],
        "log_f": [float(sol2.x[4 + 3 * t + 2]) for t in range(T)],
        "med_line_ft": float(np.median(np.concatenate(all_line))) if all_line else float("nan"),
        "med_board_ft": float(np.median(np.concatenate(all_board))) if all_board else float("nan"),
        "med_flow_px": float(np.median(np.concatenate(all_flow))) if all_flow else float("nan"),
        "n_line_corr": int(sum(len(v[0]) for v in obs_lines2.values())),
        "n_circle_corr": int(sum(len(v[0]) for v in obs_circles2.values())),
        "n_board_corr": int(sum(len(v) for v in obs_boards2.values())),
        "n_line_frames": int(len(obs_lines2)),
        "n_circle_frames": int(len(obs_circles2)),
        "n_board_frames": int(len(obs_boards2)),
    }
    return H_out, res_out, meta
