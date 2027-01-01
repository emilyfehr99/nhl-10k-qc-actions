"""Board-aware rink visibility: whether a puck on the ice can be seen from the broadcast camera.

A planar homography maps the ice (Z=0). Dasher boards (~3.5 ft) and glass sit above that plane, so a puck
beside the near boards can be physically hidden even though its ice coordinate is well-defined. This module
does not correct the homography; it answers a different question: given camera pose, is the puck's 3-D
position on a clear line of sight, or does a board/glass surface sit in front of it?

Geometry (feet, origin at centre ice, ice Z=0, +Y = near boards in the broadcast convention):
  ice: 200 x 85 ft, 28 ft corner radius
  dasher: 42 in (3.5 ft) above the ice, ~1 in kick plate at the ice line
  glass: 5 ft above the dasher on the sides, 8 ft on the ends (NHL rink spec)
  board thickness: 2 in (inner face is the ice boundary)

Visibility of a point P:
  VISIBLE            camera-to-P segment does not meet a board or glass face
  PARTIALLY_OCCLUDED the puck disk (radius 1.5 in) is cut by a board silhouette
  FULLY_OCCLUDED     the puck centre itself is behind a board/glass face
  UNKNOWN            camera pose is not recoverable

Camera pose
  A homography of the ice plane determines camera pose only with extra assumptions. We recover a
  square-pixel pinhole camera (principal point at the image centre, zero skew) by Zhang's planar
  decomposition. That is not a full 3-D calibration: lens distortion, a non-centred principal point,
  and a non-zero roll/focal coupling are not measured. When PTZ bundle adjustment succeeded, its
  tripod (Xc, Yc, Zc, roll) plus per-frame pan/tilt/focal length is used instead, because those
  parameters were fit to lines, circles, the kick plate and inter-frame rotation.

The near-side boundary is not treated as permanently invisible. A high camera looks over the near
dasher onto ice that a low camera cannot see; the same ice point can be visible or hidden as the
camera pans, tilts or zooms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RINK_HALF_LEN = 100.0
RINK_HALF_WID = 42.5
CORNER_R = 28.0
DASHER_H_FT = 42.0 / 12.0  # 3.5 ft
KICK_H_FT = 1.0 / 12.0
BOARD_THICK_FT = 2.0 / 12.0
GLASS_SIDE_FT = 5.0
GLASS_END_FT = 8.0
PUCK_RADIUS_FT = 1.5 / 12.0
PUCK_HALF_H_FT = 0.5 / 12.0

VISIBLE = "VISIBLE"
PARTIAL = "PARTIALLY_OCCLUDED"
FULL = "FULLY_OCCLUDED"
UNKNOWN = "UNKNOWN"


@dataclass
class CameraPose:
    """Pinhole camera. R maps world (X right, Y toward +Y boards, Z up) to camera (x right, y down, z forward)."""

    C: np.ndarray  # camera centre, feet
    R: np.ndarray  # 3x3
    f: float
    cx: float
    cy: float
    source: str  # "ptz_ba" | "homography_zhang"
    assumptions: tuple[str, ...] = ()

    def K(self) -> np.ndarray:
        return np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def project(self, pts_xyz: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts_xyz, dtype=np.float64))
        cam = (p - self.C) @ self.R.T
        z = cam[:, 2]
        uv = np.full((len(p), 2), np.nan)
        ok = z > 1e-6
        uv[ok, 0] = self.f * cam[ok, 0] / z[ok] + self.cx
        uv[ok, 1] = self.f * cam[ok, 1] / z[ok] + self.cy
        return uv

    def ray_dir(self, uv: np.ndarray) -> np.ndarray:
        pix = np.array([uv[0], uv[1], 1.0], dtype=np.float64)
        d_cam = np.linalg.inv(self.K()) @ pix
        d = self.R.T @ d_cam
        n = np.linalg.norm(d)
        return d / n if n > 1e-12 else d


def _signed_outside_rink(x: float, y: float) -> float:
    """Positive outside the ice, negative inside. Zero on the boards."""
    ax, ay = abs(x), abs(y)
    qx, qy = ax - (RINK_HALF_LEN - CORNER_R), ay - (RINK_HALF_WID - CORNER_R)
    if qx > 0.0 and qy > 0.0:
        return float(np.hypot(qx, qy) - CORNER_R)
    return float(max(ax - RINK_HALF_LEN, ay - RINK_HALF_WID))


def _glass_height(x: float, y: float) -> float:
    return GLASS_END_FT if abs(x) > (RINK_HALF_LEN - CORNER_R) and abs(y) < (RINK_HALF_WID - CORNER_R + 1.0) else GLASS_SIDE_FT


def _in_board_solid(p: np.ndarray) -> str | None:
    """'dasher' or 'glass' if the 3-D point lies inside a board/glass slab, else None."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    if z < -0.05:
        return None
    d = _signed_outside_rink(x, y)
    if d < -0.02 or d > BOARD_THICK_FT + 0.05:
        return None
    if z <= DASHER_H_FT:
        return "dasher"
    if z <= DASHER_H_FT + _glass_height(x, y):
        return "glass"
    return None


def _segment_hits_board(C: np.ndarray, P: np.ndarray, step_ft: float = 0.20) -> str | None:
    """First board/glass hit on the open segment from camera C to point P.

    Step in feet, not in a fixed fraction of the segment: near the boards the occluding
    crossing sits within the last fraction of a foot, which a 2% endpoint margin skips.
    """
    d = P - C
    dist = float(np.linalg.norm(d))
    if dist < 0.15:
        return None
    n = max(8, int(np.ceil((dist - 0.08) / step_ft)))
    for i in range(1, n + 1):
        s = min(dist - 0.06, i * step_ft)
        hit = _in_board_solid(C + (s / dist) * d)
        # Glass is transparent: a ray through glass still sees the puck. Only the opaque dasher occludes.
        if hit == "dasher":
            return hit
        if s >= dist - 0.06:
            break
    return None


def classify_point(pose: CameraPose | None, xyz: tuple[float, float, float]) -> str:
    if pose is None:
        return UNKNOWN
    P = np.asarray(xyz, dtype=np.float64)
    hit = _segment_hits_board(pose.C, P)
    if hit is None:
        return VISIBLE
    return FULL


def classify_puck(pose: CameraPose | None, x: float, y: float, z: float | None = None) -> dict:
    """Visibility of a puck whose centre is at (x, y) on the ice (or at height z)."""
    if pose is None or not np.isfinite([x, y]).all():
        return {"visibility": UNKNOWN, "surface": None, "near_side": None}
    if _signed_outside_rink(float(x), float(y)) > 0.05:
        return {"visibility": UNKNOWN, "surface": "outside", "near_side": None}
    zc = PUCK_HALF_H_FT if z is None else float(z)
    centre = classify_point(pose, (x, y, zc))
    # Which boards are "near" is the side the camera sits on, not a fixed rink edge.
    cam_side = 1.0 if pose.C[1] >= 0.0 else -1.0
    near = bool(y * cam_side > 0.0)
    if centre == FULL:
        return {"visibility": FULL, "surface": "board", "near_side": near}
    # Partial: any sample on the puck disk is hidden while the centre is visible.
    hidden = 0
    samples = 0
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        sx = x + PUCK_RADIUS_FT * np.cos(ang)
        sy = y + PUCK_RADIUS_FT * np.sin(ang)
        samples += 1
        if classify_point(pose, (sx, sy, zc)) == FULL:
            hidden += 1
    if hidden:
        return {"visibility": PARTIAL, "surface": "board", "near_side": near, "hidden_frac": hidden / samples}
    return {"visibility": VISIBLE, "surface": "ice", "near_side": near}


def first_surface(pose: CameraPose | None, uv: tuple[float, float], max_ft: float = 400.0) -> dict:
    """What a pixel ray hits first: ice, dasher, glass, or nothing. Used to reject non-ice detections."""
    if pose is None:
        return {"surface": UNKNOWN, "xyz": None}
    d = pose.ray_dir(np.asarray(uv, dtype=np.float64))
    # 0.15 ft steps: the dasher is only 2 in thick, so a coarse march jumps over it onto the ice.
    prev = pose.C.copy()
    step = 0.15
    n = int(max_ft / step)
    for i in range(1, n + 1):
        p = pose.C + d * (i * step)
        hit = _in_board_solid(p)
        # Glass is transparent. Keep marching so a visible puck is classified by the ice or dasher behind it.
        if hit == "dasher":
            return {"surface": hit, "xyz": [float(p[0]), float(p[1]), float(p[2])]}
        if prev[2] > 0.0 >= p[2]:
            t = prev[2] / (prev[2] - p[2] + 1e-12)
            q = prev + t * (p - prev)
            if _signed_outside_rink(float(q[0]), float(q[1])) <= 0.05:
                return {"surface": "ice", "xyz": [float(q[0]), float(q[1]), 0.0]}
            return {"surface": "outside", "xyz": [float(q[0]), float(q[1]), 0.0]}
        prev = p
    return {"surface": "none", "xyz": None}


def occlusion_mask(pose: CameraPose | None, frame_hw: tuple[int, int], stride: int = 4) -> np.ndarray:
    """Image-space mask: 0 unknown/other, 1 ice, 2 dasher, 3 glass. Subsampled by `stride`."""
    h, w = frame_hw
    out = np.zeros((h, w), dtype=np.uint8)
    if pose is None:
        return out
    code = {"ice": 1, "dasher": 2, "glass": 3}
    for v in range(0, h, stride):
        for u in range(0, w, stride):
            s = first_surface(pose, (float(u), float(v)))["surface"]
            out[v : v + stride, u : u + stride] = code.get(s, 0)
    return out


def rink_visibility_grid(pose: CameraPose | None, step_ft: float = 2.0) -> dict:
    """Rink-space visibility of a puck centre on a grid. Unknown when pose is missing."""
    xs = np.arange(-RINK_HALF_LEN + 1.0, RINK_HALF_LEN, step_ft)
    ys = np.arange(-RINK_HALF_WID + 1.0, RINK_HALF_WID, step_ft)
    vis = np.full((len(ys), len(xs)), UNKNOWN, dtype=object)
    if pose is None:
        return {"x": xs, "y": ys, "visibility": vis}
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            if _signed_outside_rink(float(x), float(y)) > 0:
                continue
            vis[i, j] = classify_puck(pose, float(x), float(y))["visibility"]
    return {"x": xs, "y": ys, "visibility": vis}


def recover_pose_from_homography(H_i2f: np.ndarray, frame_hw: tuple[int, int]) -> CameraPose | None:
    """Zhang planar pose from an ice homography.

    Assumptions (documented; a homography is not a full 3-D calibration):
      - square pixels, zero skew, principal point at the image centre
      - ice is the plane Z=0
      - the camera is above the ice
    Not recovered: lens distortion, principal-point offset, rolling shutter.
    """
    if H_i2f is None or not np.isfinite(H_i2f).all():
        return None
    h, w = frame_hw
    cx, cy = 0.5 * w, 0.5 * h
    try:
        H = np.linalg.inv(np.asarray(H_i2f, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    H = H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)

    def ortho_err(f: float) -> float:
        Kinv = np.array([[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f], [0.0, 0.0, 1.0]])
        A = Kinv @ H
        r1, r2 = A[:, 0], A[:, 1]
        n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
        if n1 < 1e-9 or n2 < 1e-9:
            return 1e9
        return float((np.dot(r1, r2) / (n1 * n2)) ** 2 + ((n1 - n2) / (n1 + n2)) ** 2)

    # Coarse-to-fine search; broadcast focal lengths sit in a wide band.
    fs = np.geomspace(200.0, 20000.0, 48)
    errs = [ortho_err(float(f)) for f in fs]
    f0 = float(fs[int(np.argmin(errs))])
    fs2 = np.geomspace(f0 / 1.4, f0 * 1.4, 25)
    f = float(fs2[int(np.argmin([ortho_err(float(x)) for x in fs2]))])
    if ortho_err(f) > 0.08:
        return None

    def _decompose(f_try: float):
        Kinv_try = np.array([[1.0 / f_try, 0.0, -cx / f_try], [0.0, 1.0 / f_try, -cy / f_try], [0.0, 0.0, 1.0]])
        return Kinv_try @ H

    # Refine focal length by ice-point reprojection. Orthogonality alone leaves several pixels of error.
    Hi = np.linalg.inv(np.asarray(H_i2f, dtype=np.float64))
    probe = ((0.0, 0.0), (25.0, 10.0), (-40.0, -15.0), (0.0, 30.0))

    def _reproj_med(f_try: float) -> float:
        A_try = _decompose(f_try)
        best_e = 1e9
        for sign in (1.0, -1.0):
            lam = sign / max(np.linalg.norm(A_try[:, 0]), 1e-12)
            r1 = A_try[:, 0] * lam
            r2 = A_try[:, 1] * lam
            r2 = r2 - np.dot(r1, r2) * r1
            n2 = np.linalg.norm(r2)
            if n2 < 1e-9:
                continue
            r2 = r2 / n2
            r1 = r1 / max(np.linalg.norm(r1), 1e-12)
            Rm = np.column_stack([r1, r2, np.cross(r1, r2)])
            Cm = -Rm.T @ (A_try[:, 2] * lam)
            if Cm[2] <= 4.0:
                continue
            if float((Rm @ (np.zeros(3) - Cm))[2]) < 0.0:
                Rm = np.diag([-1.0, -1.0, -1.0]) @ Rm
            errs = []
            for x, y in probe:
                cam = Rm @ (np.array([x, y, 0.0]) - Cm)
                if cam[2] <= 1e-6:
                    errs.append(1e6)
                    continue
                uv = np.array([f_try * cam[0] / cam[2] + cx, f_try * cam[1] / cam[2] + cy])
                q = Hi @ np.array([x, y, 1.0])
                errs.append(1e6 if abs(q[2]) < 1e-12 else float(np.linalg.norm(uv - q[:2] / q[2])))
            best_e = min(best_e, float(np.median(errs)))
        return best_e

    f_grid = np.geomspace(f / 1.15, f * 1.15, 17)
    f = float(f_grid[int(np.argmin([_reproj_med(float(x)) for x in f_grid]))])
    Kinv = np.array([[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f], [0.0, 0.0, 1.0]])
    A = Kinv @ H
    # Two sign choices for the scale; keep the one with the camera above the ice.
    # The recovered rotation can face backward; flip it so ice points have positive depth,
    # then require the pose to reproject the homography. A pose that cannot reproject is unused.
    best = None
    for sign in (1.0, -1.0):
        lam = sign / max(np.linalg.norm(A[:, 0]), 1e-12)
        r1 = A[:, 0] * lam
        r2 = A[:, 1] * lam
        r2 = r2 - np.dot(r1, r2) * r1
        n2 = np.linalg.norm(r2)
        if n2 < 1e-9:
            continue
        r2 = r2 / n2
        r1 = r1 / max(np.linalg.norm(r1), 1e-12)
        r3 = np.cross(r1, r2)
        R = np.column_stack([r1, r2, r3])
        t = A[:, 2] * lam
        C = -R.T @ t
        if not (C[2] > 4.0 and abs(C[0]) < 180 and abs(C[1]) < 220):
            continue
        if float((R @ (np.array([0.0, 0.0, 0.0]) - C))[2]) < 0.0:
            R = np.diag([-1.0, -1.0, -1.0]) @ R
        errs = []
        for x, y in ((0.0, 0.0), (25.0, 10.0), (-40.0, -15.0), (0.0, 30.0)):
            cam = R @ (np.array([x, y, 0.0]) - C)
            if cam[2] <= 1e-6:
                errs.append(1e9)
                continue
            uv = np.array([f * cam[0] / cam[2] + cx, f * cam[1] / cam[2] + cy])
            q = Hi @ np.array([x, y, 1.0])
            if abs(q[2]) < 1e-12:
                errs.append(1e9)
                continue
            errs.append(float(np.linalg.norm(uv - q[:2] / q[2])))
        if float(np.median(errs)) > 8.0:
            continue
        best = CameraPose(C=C.astype(np.float64), R=R.astype(np.float64), f=f, cx=cx, cy=cy,
                          source="homography_zhang",
                          assumptions=("square_pixels", "principal_point_at_centre", "zero_skew", "ice_Z0"))
        break
    return best


def pose_from_ptz(tripod, pan: float, tilt: float, log_f: float, frame_hw: tuple[int, int], rink_mod) -> CameraPose:
    """Pose from PTZ bundle adjustment (Xc, Yc, Zc, roll) + per-frame pan, tilt, log focal length."""
    Xc, Yc, Zc, roll = [float(v) for v in tripod]
    h, w = frame_hw
    R = rink_mod.ptz_rotation(float(pan), float(tilt), float(roll))
    return CameraPose(
        C=np.array([Xc, Yc, Zc], dtype=np.float64), R=R, f=float(np.exp(log_f)),
        cx=0.5 * w, cy=0.5 * h, source="ptz_ba",
        assumptions=("fixed_tripod", "square_pixels", "principal_point_at_centre"),
    )


def pose_for_frame(H_i2f, frame_hw, ptz: dict | None = None, rink_mod=None) -> CameraPose | None:
    if ptz and ptz.get("tripod") is not None and rink_mod is not None:
        try:
            return pose_from_ptz(ptz["tripod"], ptz["pan"], ptz["tilt"], ptz["log_f"], frame_hw, rink_mod)
        except Exception:
            pass
    if H_i2f is None:
        return None
    return recover_pose_from_homography(np.asarray(H_i2f, dtype=np.float64), frame_hw)
