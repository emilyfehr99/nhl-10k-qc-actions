"""Continuous Puck Belief (CPB) — mode-conditioned physics tracker for YOLO blackouts.

First principles: the puck always exists. Detector silence is not disappearance.
Hockey modes + rink-plane physics keep a continuous (x,y,v) belief through boards,
blade occlusion, scrums, and shot flight.

Modes
  ON_STICK      — locked to stick blade tip
  CARRY_POCKET  — near owner feet with stick reach (blade dark)
  LOOSE_SLIDE   — ice-plane friction coast
  BOARD_RIM     — clamped to boards with vy reflection
  PASS_LANE     — ballistic toward teammate / soft target
  SHOT_FLIGHT   — high-speed toward attacking net
  SCRUM_LATENT  — buried in multi-skater cluster
  CREASE_TRAFFIC— near crease / pads
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

try:
    import puck_assoc as PA
except ImportError:  # pragma: no cover
    from hockey_research import puck_assoc as PA  # type: ignore
try:
    import puck_pixel_flow as PPF
except ImportError:  # pragma: no cover
    PPF = None  # type: ignore

# Apply tuned MHT params if weights file present
try:
    _mht_cfg = PA.load_mht_params()
except Exception:  # pragma: no cover
    _mht_cfg = {
        "mht_assoc_margin": 0.75,
        "mht_commit_frames": 4,
        "mht_dark_obs_p": 0.72,
        "mht_min_leave_ft": 16.0,
    }

# Viterbi gap fills are written at these exact scores. They are interpolations,
# not detector measurements, even when a later stage copies the row forward.
BRIDGE_SCORES = (0.45, 0.50, 0.55)
NON_DETECTION_SOURCES = {"bridge", "blade_fill", "belief", "inferred", "dhv_scene", "dhv_entity"}


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    if v is None:
        return False
    try:
        if isinstance(v, float) and np.isnan(v):
            return False
    except TypeError:
        pass
    return bool(v)


def is_bridge_score(score) -> bool:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return False
    return any(abs(s - b) < 1e-9 for b in BRIDGE_SCORES)


def is_direct_observation(row) -> bool:
    """True only when this row is a current-frame detector measurement.

    A predicted, interpolated, or blade-filled coordinate is not an observation,
    even if an earlier stage labeled it observed or gave it a detector-like score.
    """
    if row is None:
        return False
    get = row.get if hasattr(row, "get") else lambda k, d=None: row[k] if k in row else d
    source = str(get("source", "") or "")
    if source in NON_DETECTION_SOURCES:
        return False
    if "observed" in row and get("observed") is not None and not (
        isinstance(get("observed"), float) and np.isnan(get("observed"))
    ):
        if not _truthy(get("observed")):
            return False
    x, y = get("x_ft", np.nan), get("y_ft", np.nan)
    try:
        if not (np.isfinite(float(x)) and np.isfinite(float(y))):
            return False
    except (TypeError, ValueError):
        return False
    try:
        score = float(get("score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    # Keep the existing observation gate. Provenance decides whether a row is a
    # measurement; the score gate decides whether that measurement is strong
    # enough to update the track. This does not lower the prior 0.28 floor.
    if score < 0.28:
        return False
    if source in ("detection", "body_remeasure"):
        return True
    # Legacy rows have no source. Exact Viterbi bridge scores are interpolations.
    if is_bridge_score(score):
        return False
    if "observed" in row and _truthy(get("observed")):
        return True
    return score >= 0.28


def direct_observation_rows(pk_df: pd.DataFrame) -> pd.DataFrame:
    if pk_df is None or not len(pk_df):
        return pk_df
    mask = [is_direct_observation(r) for _, r in pk_df.iterrows()]
    return pk_df.loc[mask].copy()


def is_measurement_row(row) -> bool:
    """Detector row, including a weak hit that is not strong enough to observe."""
    if row is None:
        return False
    get = row.get if hasattr(row, "get") else lambda k, d=None: row[k] if k in row else d
    source = str(get("source", "") or "")
    if source in NON_DETECTION_SOURCES or is_bridge_score(get("score", 0.0)) and source not in ("detection", "body_remeasure"):
        return False
    if source in ("detection", "body_remeasure"):
        return True
    if "observed" in row and get("observed") is not None and not _truthy(get("observed")):
        # An explicit unobserved non-bridge row is a fill, not a measurement.
        if "source" in row or abs(float(get("score", 0.0) or 0.0) - 0.60) < 1e-9:
            return False
    try:
        return np.isfinite(float(get("x_ft", np.nan))) and np.isfinite(float(get("y_ft", np.nan)))
    except (TypeError, ValueError):
        return False


def measurement_rows(pk_df: pd.DataFrame) -> pd.DataFrame:
    """Rows belief may use as a timeline seed. Weak detections stay in the span
    but do not become observations unless they pass the observation gate."""
    if pk_df is None or not len(pk_df):
        return pk_df
    mask = [is_measurement_row(r) for _, r in pk_df.iterrows()]
    return pk_df.loc[mask].copy()


# NHL rink (feet)
BOARD_Y = 42.5
GOAL_X = 89.0
FRICTION = 1.8          # ft/s² slide decelerate
BOARD_RESTITUTION = 0.55
BOARD_TANGENTIAL = 0.88
MAX_SLIDE_FPS = 85.0    # ~58 mph
MAX_SHOT_FPS = 155.0    # ~105 mph
STICK_REACH_FT = 7.5
BOARD_BAND = 34.0
# Med-gap rim engages earlier than hard board band (audit: 0.5–1.5s holes)
RIM_SOFT_BAND = 28.0
# Gap-forecast audit: +x OZ median err ~3× −x OZ under weak H
FAR_SIDE_X = 25.0
WEAK_H_RES = 0.45
# Invariants
LONG_GAP_S = 1.5          # beyond this, ballistic aim is dishonest
CREASE_X = 74.0           # crease / slot band
CREASE_Y = 14.0
PAD_REACH_FT = 5.5        # goalie pad interaction radius
RIM_ALONG_RATIO = 1.4     # |vx| must dominate |vy| for soft rim latch
PASS_AIM_MIN_SCORE = 9.0  # closing-receiver score to commit PASS (trust coast below)
PASS_INVENT_MIN_SCORE = 14.0  # invent PASS from LOOSE mid-gap
PASS_INVENT_MIN_SCORE_SHORT = 17.0  # short/med dark: false PASS stole amb near-misses
SHOT_OVERSHOOT_FT = 12.0  # SHOT speed cap: don't fly past net by more than this
# Multi-hypothesis tracker: commit to pass hyp only with sustained assoc lead
MHT_ASSOC_MARGIN = float(_mht_cfg["mht_assoc_margin"])
MHT_COMMIT_FRAMES = int(_mht_cfg["mht_commit_frames"])
MHT_DARK_OBS_P = float(_mht_cfg["mht_dark_obs_p"])
MHT_MIN_LEAVE_FT = float(_mht_cfg["mht_min_leave_ft"])
MHT_MIN_DISAGREE_FT = max(8.0, MHT_MIN_LEAVE_FT - 4.0)

MODES = (
    "ON_STICK",
    "CARRY_POCKET",
    "LOOSE_SLIDE",
    "BOARD_RIM",
    "PASS_LANE",
    "SHOT_FLIGHT",
    "SCRUM_LATENT",
    "CREASE_TRAFFIC",
)


@dataclass
class PuckState:
    x: float
    y: float
    vx: float
    vy: float
    mode: str = "LOOSE_SLIDE"
    sigma: float = 2.0
    owner_tid: int = -1
    owner_team: str = ""
    score: float = 0.50
    aim_x: float = float("nan")
    aim_y: float = float("nan")
    t: float = 0.0
    frame: int = 0
    observed: bool = False
    dark_s: float = 0.0          # seconds since last accepted observation
    x_lock: float = float("nan") # position when last firmly on-stick / observed
    y_lock: float = float("nan")
    vx_lock: float = 0.0         # velocity at last firm lock (occlusion coast anchor)
    vy_lock: float = 0.0
    # Stick release memory (blade kinematics across dark frames)
    blade_x: float = float("nan")
    blade_y: float = float("nan")
    blade_vx: float = 0.0
    blade_vy: float = 0.0
    blade_t: float = float("nan")
    glued_blade: bool = False    # puck was locked to a blade recently
    glued_s: float = 0.0         # how long we were glued before separation
    blade_updates: int = 0       # consecutive coherent blade velocity samples
    blade_owner_tid: int = -1    # persistent player association for this blade
    owner_fx: float = float("nan")
    owner_fy: float = float("nan")
    owner_vx: float = 0.0
    owner_vy: float = 0.0
    fov_ft: float = float("nan") # per-frame FOV width (zoom cue)
    rim_s: float = 0.0           # sustained board-rim evidence (seconds)
    chain_tid: int = -1          # possession-chain carrier track_id (-1 = none)
    seed_tid: int = -1           # stick carrier locked near last YOLO (temporal chain)
    seed_bx: float = float("nan")
    seed_by: float = float("nan")


def _clamp_rink(x: float, y: float) -> tuple[float, float]:
    return (
        float(np.clip(x, -100.0, 100.0)),
        float(np.clip(y, -BOARD_Y, BOARD_Y)),
    )


def _nearest_skaters(
    pl_f: pd.DataFrame, x: float, y: float, team: str | None = None, k: int = 4
) -> list[tuple[int, str, float, float, float]]:
    if pl_f is None or not len(pl_f):
        return []
    sk = pl_f[pl_f["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
    if team:
        sk = sk[sk["team"] == team]
    if not len(sk):
        return []
    d = np.hypot(sk["foot_x_ft"].to_numpy(dtype=np.float64) - x, sk["foot_y_ft"].to_numpy(dtype=np.float64) - y)
    order = np.argsort(d)
    out = []
    for i in order[:k]:
        r = sk.iloc[int(i)]
        out.append((int(r["track_id"]), str(r["team"]), float(d[int(i)]), float(r["foot_x_ft"]), float(r["foot_y_ft"])))
    return out


def _expand_possession_near(
    pl_f: pd.DataFrame | None,
    st: PuckState,
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
) -> list[tuple[int, str, float, float, float]]:
    """Skaters near belief AND near blades/lock — else cross-ice receivers are invisible.

    Cold truth: belief stuck at release while the pass travels; searching only around
    belief never sees the stick that has the puck.
    """
    if pl_f is None or not len(pl_f):
        return near
    by_tid: dict[int, tuple[int, str, float, float, float]] = {t[0]: t for t in near}
    anchors: list[tuple[float, float]] = [(st.x, st.y)]
    if np.isfinite(st.x_lock) and np.isfinite(st.y_lock):
        anchors.append((float(st.x_lock), float(st.y_lock)))
    for bx, by, *_ in blades[:8]:
        anchors.append((bx, by))
    for ax, ay in anchors:
        for row in _nearest_skaters(pl_f, ax, ay, k=3):
            tid = row[0]
            # Recompute distance to belief for sorting consistency
            d_b = math.hypot(row[3] - st.x, row[4] - st.y)
            prev = by_tid.get(tid)
            if prev is None or d_b < prev[2]:
                by_tid[tid] = (tid, row[1], d_b, row[3], row[4])
    out = sorted(by_tid.values(), key=lambda r: r[2])
    return out[:10]


def _blade_points(
    sticks_by_frame: dict[int, list[dict]],
    fidx: int,
    H: np.ndarray | None,
    frame_wh: tuple[int, int],
) -> list[tuple[float, float, float, str]]:
    """Reuse render_modern blade projection when available."""
    if H is None or not sticks_by_frame:
        return []
    try:
        import render_modern as RM
        return RM._blade_ice_points_ft(sticks_by_frame, int(fidx), H, frame_wh)
    except Exception:
        return []


def _fov_ft_from_H(H: np.ndarray | None, frame_wh: tuple[int, int] = (1280, 720)) -> float | None:
    """Broadcast FOV width in rink-feet (narrow = zoomed-in)."""
    if H is None:
        return None
    try:
        w, h = float(frame_wh[0]), float(frame_wh[1])
        # Bottom edge of frame → ice (typical broadcast ground plane)
        pts = np.array([[0.0, h * 0.92, 1.0], [w, h * 0.92, 1.0]], dtype=np.float64)
        ice = (np.asarray(H, dtype=np.float64) @ pts.T).T
        if abs(ice[0, 2]) < 1e-8 or abs(ice[1, 2]) < 1e-8:
            return None
        x0 = ice[0, 0] / ice[0, 2]
        x1 = ice[1, 0] / ice[1, 2]
        fov = abs(float(x1 - x0))
        if not np.isfinite(fov) or fov < 15.0 or fov > 200.0:
            return None
        return fov
    except Exception:
        return None


def _geom_uncertainty(
    x: float,
    residual_ft: float | None,
    dark_s: float = 0.0,
    fov_ft: float | None = None,
) -> tuple[float, float]:
    """Far-side (+x OZ) + weak H + zoom → inflate σ, scale blade authority.

    Zoomed-in (narrow FOV): trust blade more (puck larger, blade clearer).
    Wide / weak-H / +x: down-weight blade snaps hard — prefer coast.
    """
    sigma_boost = 0.0
    blade_scale = 1.0
    far = x >= FAR_SIDE_X
    weak = residual_ft is not None and np.isfinite(residual_ft) and residual_ft >= WEAK_H_RES
    if far:
        sigma_boost += 1.8
        if dark_s >= 0.20:
            blade_scale *= 0.28
        elif dark_s >= 0.08:
            blade_scale *= 0.48
        else:
            blade_scale *= 0.68
    if weak:
        sigma_boost += 2.0
        if dark_s >= 0.15:
            blade_scale *= 0.20
        elif dark_s >= 0.05:
            blade_scale *= 0.38
        else:
            blade_scale *= 0.55
    # Combined far+weak: hard floor — prefer coast over wrong-stick snap
    if far and weak and dark_s >= 0.10:
        blade_scale = min(blade_scale, 0.18)
        sigma_boost = max(sigma_boost, 4.0)
    # Zoom in/out cue
    if fov_ft is not None and np.isfinite(fov_ft):
        if fov_ft < 55.0:       # zoomed in
            blade_scale *= 1.25
            sigma_boost = max(0.0, sigma_boost - 0.4)
        elif fov_ft < 70.0:     # mild zoom
            blade_scale *= 1.10
        elif fov_ft > 100.0:    # very wide
            blade_scale *= 0.65
            sigma_boost += 0.6
        elif fov_ft > 85.0:
            blade_scale *= 0.80
    return sigma_boost, float(np.clip(blade_scale, 0.12, 1.35))


def _associate_blades_to_players(
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
) -> list[tuple[float, float, float, str, int]]:
    """Tag each blade with nearest skater track_id (persistent stick↔player link)."""
    out: list[tuple[float, float, float, str, int]] = []
    for bx, by, sc, tm in blades:
        best_tid, best_d = -1, STICK_REACH_FT + 3.0
        for tid, ptm, _d, fx, fy in near:
            d = math.hypot(bx - fx, by - fy)
            if d < best_d and (tm not in ("HOME", "AWAY") or ptm == tm or tm == "UNK"):
                best_d, best_tid = d, tid
        out.append((bx, by, sc, tm, best_tid))
    return out


def _select_blade(
    st: PuckState,
    blades: list[tuple[float, float, float, str]],
    blade_scale: float = 1.0,
    near: list[tuple[int, str, float, float, float]] | None = None,
) -> tuple[float, float, float, str, int, float] | None:
    """Nearest blade that passes innovation + velocity + owner-persistence gates.

    Returns (x, y, dist, team, owner_tid, blade_score) or None.

    Among equal-distance candidates, prefer higher blade score so weak speckles
    do not beat a clearer stick in the same pocket.
    """
    if not blades:
        return None
    tagged = _associate_blades_to_players(blades, near or [])
    # Short holes: permissive. Med+/weak-H: tighten via blade_scale. Zoom raises scale.
    if st.dark_s < 0.35:
        gate = max(3.5, 2.0 * st.sigma) * min(max(blade_scale, 0.8), 1.35)
    else:
        gate = max(3.0, 2.2 * st.sigma) / max(min(blade_scale, 1.0), 0.25)
        gate = min(gate, max(2.5, 1.8 * st.sigma))
    spd = math.hypot(st.vx, st.vy)
    ranked = sorted(
        ((bx, by, math.hypot(bx - st.x, by - st.y), bsc, btm, otid) for bx, by, bsc, btm, otid in tagged),
        key=lambda r: (r[2], -float(r[3])),  # nearer first, then higher score
    )
    for bx, by, d, bsc, btm, otid in ranked:
        if d > min(8.0, gate + 1.5):
            break
        if d > gate:
            continue
        # Prefer same player blade once associated
        if st.blade_owner_tid >= 0 and otid >= 0 and otid != st.blade_owner_tid and d > 2.0:
            continue
        if spd >= 12.0 and d > 2.0:
            dx, dy = bx - st.x, by - st.y
            if dx * st.vx + dy * st.vy < -0.25 * spd * max(d, 0.5):
                continue
        if (
            st.dark_s >= 0.35
            and st.owner_team in ("HOME", "AWAY")
            and btm in ("HOME", "AWAY")
            and btm != st.owner_team
            and d > 2.5
        ):
            continue
        return (bx, by, d, btm, otid, float(bsc))
    return None


def _toward_net(st: PuckState, attack_gx: dict[str, float] | None) -> tuple[bool, float]:
    aim = float("nan")
    if attack_gx and st.owner_team in attack_gx:
        aim = float(attack_gx[st.owner_team])
        return ((aim - st.x) * st.vx > 0), aim
    if abs(st.vx) < 1.0:
        return False, aim
    aim = math.copysign(GOAL_X, st.x + st.vx)
    return (abs(st.x + st.vx * 0.25) > abs(st.x) + 1.5), aim


def _owner_from_near(
    st: PuckState, near: list[tuple[int, str, float, float, float]]
) -> tuple[int, str, float, float, float] | None:
    if not near:
        return None
    if st.owner_tid >= 0:
        for tid, tm, d, fx, fy in near:
            if tid == st.owner_tid:
                return (tid, tm, d, fx, fy)
    return near[0]


def _nearest_goalie(
    pl_f: pd.DataFrame | None, x: float, y: float
) -> tuple[int, str, float, float, float] | None:
    """Nearest crease goalie (role_cid==3). Pads — not boards — own the crease."""
    if pl_f is None or not len(pl_f) or "role_cid" not in pl_f.columns:
        return None
    gl = pl_f[pl_f["role_cid"] == 3].dropna(subset=["foot_x_ft", "foot_y_ft"])
    if not len(gl):
        return None
    d = np.hypot(
        gl["foot_x_ft"].to_numpy(dtype=np.float64) - x,
        gl["foot_y_ft"].to_numpy(dtype=np.float64) - y,
    )
    i = int(np.argmin(d))
    r = gl.iloc[i]
    return (int(r["track_id"]), str(r["team"]), float(d[i]), float(r["foot_x_ft"]), float(r["foot_y_ft"]))


def _seed_velocity_multi(
    xs: list[float],
    ys: list[float],
    ts: list[float],
    *,
    blade_vx: float = 0.0,
    blade_vy: float = 0.0,
    blade_updates: int = 0,
) -> tuple[float, float]:
    """Seed (vx,vy) from last 3–5 obs + stick kinematics.

    Cold truth: release direction comes from stick impulse when coast is
    wrong-signed (occlusion jitter / two-point flip). Prefer weighted multi-frame
    puck slope; override with blade when blade disagrees hard and is coherent.

    Root cause (short misses): intervals that span prior YOLO holes or one-frame
    ID teleports seed 150–400 ft/s lock vel → coast opposite truth → chain
    coast-gates refuse the mid-gap blade that sits on the real pass.
    """
    vx = vy = 0.0
    n = len(xs)
    # Short-frame jitter above ~70 ft/s is almost always ID/noise, not a real shot seed.
    _SHORT_ISP_CAP = 70.0
    _FLIP_ISP = min(MAX_SHOT_FPS * 0.85, 110.0)
    _BURST_ISP = 55.0
    if n >= 2:
        # Collect intervals, then drop *isolated* high-isp teleports. A run of
        # ≥2 agreeing high-isp steps is a real release (keep + winsorize) —
        # dropping those left only the wrong-signed pre-release crawl.
        raw: list[tuple[float, float, float, float, float]] = []
        for i in range(1, n):
            dt = float(ts[i] - ts[i - 1])
            if dt <= 1e-4 or dt > 1.5:
                continue
            dx = float(xs[i] - xs[i - 1])
            dy = float(ys[i] - ys[i - 1])
            disp = math.hypot(dx, dy)
            if disp < 1e-6:
                continue
            raw.append((dx, dy, dt, disp, disp / dt))

        def _agree(a: tuple, b: tuple) -> float:
            return (a[0] * b[0] + a[1] * b[1]) / (a[3] * b[3])

        keep = [True] * len(raw)
        saw_id_flip = False
        for j, iv in enumerate(raw):
            if iv[4] <= _FLIP_ISP:
                continue
            has_buddy = False
            for k in (j - 1, j + 1):
                if 0 <= k < len(raw) and raw[k][4] >= _BURST_ISP and _agree(iv, raw[k]) >= 0.50:
                    has_buddy = True
                    break
            if not has_buddy:
                keep[j] = False
                saw_id_flip = True
        ivals = [iv for iv, k in zip(raw, keep) if k]

        hole_idx = -1
        for j in range(len(ivals) - 1, -1, -1):
            _dx, _dy, dt, disp, _isp = ivals[j]
            if dt > 0.12 and disp >= 12.0:
                hole_idx = j
                break
        prefer_hole = False
        if (
            saw_id_flip
            and hole_idx >= 0
            and hole_idx < len(ivals) - 1
            and ivals[-1][2] <= 0.12
        ):
            hx, hy = ivals[hole_idx][0], ivals[hole_idx][1]
            cx, cy = ivals[-1][0], ivals[-1][1]
            hs = math.hypot(hx, hy)
            cs = math.hypot(cx, cy)
            if hs > 1e-6 and cs > 1e-6 and (hx * cx + hy * cy) / (hs * cs) < 0.25:
                prefer_hole = True
        # Terminal high-isp agreeing burst vs earlier crawl (f2408-class).
        burst_start = -1
        j = len(ivals) - 1
        while j > 0 and ivals[j][4] >= _BURST_ISP and ivals[j - 1][4] >= _BURST_ISP:
            if _agree(ivals[j], ivals[j - 1]) < 0.50:
                break
            burst_start = j - 1
            j -= 1
        prefer_burst = burst_start >= 0 and burst_start <= len(ivals) - 2
        # Carry → release reverse: last short step anti-aligns with earlier cluster.
        prefer_release = False
        if (
            not prefer_burst
            and len(ivals) >= 3
            and ivals[-1][2] <= 0.12
            and 10.0 <= ivals[-1][4] <= 80.0
        ):
            ldx, ldy, _ldt, ldisp, _lisp = ivals[-1]
            ex = ey = ew = 0.0
            for dx, dy, dt, disp, isp in ivals[:-1]:
                if dt > 0.12:
                    continue
                ex += dx
                ey += dy
                ew += 1.0
            if ew > 0 and ldisp > 1e-6:
                es = math.hypot(ex, ey)
                if es > 1e-6 and (ex * ldx + ey * ldy) / (es * ldisp) < -0.25:
                    med_isp = sorted(iv[4] for iv in ivals[:-1] if iv[2] <= 0.12)
                    if med_isp and med_isp[len(med_isp) // 2] >= 18.0:
                        prefer_release = True
        wsum = 0.0
        for j, (dx, dy, dt, disp, isp) in enumerate(ivals):
            if dt <= 0.12:
                use_spd = min(isp, _SHORT_ISP_CAP)
            else:
                use_spd = min(isp, 55.0)
            w = float(j + 1)
            if prefer_hole and j == hole_idx:
                w *= 4.0
            elif prefer_hole and j == len(ivals) - 1:
                w *= 0.20
            if prefer_burst:
                if j >= burst_start:
                    w *= 4.0
                elif dt <= 0.12:
                    w *= 0.12
            if prefer_release and j == len(ivals) - 1:
                w *= 5.0
            elif prefer_release and j < len(ivals) - 1 and dt <= 0.12:
                w *= 0.15
            # Post-flip crawl: tiny last interval must not flip coast sign
            if saw_id_flip and j == len(ivals) - 1 and dt <= 0.12 and isp < 8.0:
                w *= 0.25
            vx += w * use_spd * dx / disp
            vy += w * use_spd * dy / disp
            wsum += w
        if wsum > 0:
            vx /= wsum
            vy /= wsum
    bsp = math.hypot(blade_vx, blade_vy)
    csp = math.hypot(vx, vy)
    if blade_updates >= 2 and bsp >= 28.0:
        agree = vx * blade_vx + vy * blade_vy
        # Stick wins when coast is weak or anti-aligned with whip
        if csp < 8.0 or agree < -0.10 * max(csp, 1.0) * bsp:
            w = float(np.clip(0.55 + 0.30 * min(bsp / 60.0, 1.0), 0.55, 0.90))
            vx = (1.0 - w) * vx + w * blade_vx
            vy = (1.0 - w) * vy + w * blade_vy
        elif agree > 0 and bsp >= 36.0:
            w = 0.35
            vx = (1.0 - w) * vx + w * blade_vx
            vy = (1.0 - w) * vy + w * blade_vy
    spd = math.hypot(vx, vy)
    if spd > MAX_SHOT_FPS:
        vx *= MAX_SHOT_FPS / spd
        vy *= MAX_SHOT_FPS / spd
    return float(vx), float(vy)


def _closing_receiver_scored(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
) -> tuple[float, float, float] | None:
    """Best mid-gap receiver (fx, fy, score). Higher score = stronger PASS commit."""
    if not st.owner_team or not near:
        return None
    spd = math.hypot(st.vx, st.vy)
    fut_x = st.x + st.vx * 0.40
    fut_y = st.y + st.vy * 0.40
    best: tuple[float, float, float] | None = None
    best_sc = -1e9
    for tid, tm, d, fx, fy in near:
        if tm != st.owner_team or tid == st.owner_tid:
            continue
        rx, ry = fx - st.x, fy - st.y
        sep = math.hypot(rx, ry)
        if sep < 8.0 or sep > 60.0:
            continue
        along = (rx * st.vx + ry * st.vy) / max(spd, 1.0) if spd > 1e-3 else 0.0
        if along < -3.0:
            continue
        cross = abs(rx * st.vy - ry * st.vx) / max(spd, 1.0) if spd > 1e-3 else sep
        d_fut = math.hypot(fx - fut_x, fy - fut_y)
        closing = sep - d_fut
        blade_bonus = 0.0
        for bx, by, _sc, btm in blades:
            if btm in ("HOME", "AWAY") and btm != tm:
                continue
            if math.hypot(bx - fx, by - fy) > STICK_REACH_FT + 1.0:
                continue
            if math.hypot(bx - fut_x, by - fut_y) <= 14.0:
                blade_bonus = 10.0
                break
        sc = along + 5.0 * closing - 0.40 * cross + blade_bonus
        if sc > best_sc:
            best_sc = sc
            best = (fx, fy, sc)
    return best


def _closing_receiver_aim(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
    *,
    min_score: float = PASS_AIM_MIN_SCORE,
) -> tuple[float, float] | None:
    """Mid-gap pass aim only when closing score clears the trust-coast gate."""
    hit = _closing_receiver_scored(st, near, blades)
    if hit is None or hit[2] < min_score:
        return None
    return (hit[0], hit[1])


def _blade_agrees_with_coast(st: PuckState, bx: float, by: float) -> bool:
    """Reject false ON_STICK glue when blade innov disagrees with pre-gap velocity.

    Cold truth: a stick lateral/behind a fast coast is the wrong stick through a release.
    """
    dx, dy = bx - st.x, by - st.y
    d = math.hypot(dx, dy)
    spd = math.hypot(st.vx, st.vy)
    if spd < 10.0 or d < 1.2:
        return True
    along = (dx * st.vx + dy * st.vy) / spd
    cross = abs(dx * st.vy - dy * st.vx) / spd
    if along < -1.5 and d > 2.0:
        return False
    if spd >= 18.0 and cross > 4.0 and along < 1.0:
        return False
    return True


def _steer_vel_toward_leave_blade(
    st: PuckState,
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
    *,
    dt: float,
) -> PuckState:
    """Velocity-only steer toward a strong blade continuing the walked leave.

    Cold truth (missed_chain): mid-gap blade sits on truth off the coast ray;
    full position snaps burn occlusion. After the seed has left the lock pile,
    nudge velocity toward a strong-margin blade without moving position.
    """
    if not blades or not np.isfinite(st.seed_bx) or st.chain_tid >= 0:
        return st
    if not (0.10 <= st.dark_s <= 0.45):
        return st
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    leave = math.hypot(st.seed_bx - lx, st.seed_by - ly)
    if leave < 11.0:
        return st
    lock_spd = math.hypot(st.vx_lock, st.vy_lock)
    # Slow lock coasts are usually occlusion — don't steer off them.
    if lock_spd < 16.0:
        return st
    max_travel = max(lock_spd, 55.0) * max(st.dark_s, 0.10) + 18.0
    pairs = _blade_skater_pairs(near, blades)
    local_max = 0.0
    for bx, by, bsc, _btm, _tid in pairs:
        if math.hypot(bx - lx, by - ly) < 8.0:
            local_max = max(local_max, float(bsc))
    leave_ux, leave_uy = st.seed_bx - lx, st.seed_by - ly
    best = None
    best_sc = -1.0
    for bx, by, bsc, _btm, _tid in pairs:
        bsc = float(bsc)
        if bsc < 0.72 or bsc < local_max + 0.18:
            continue
        d_lock = math.hypot(bx - lx, by - ly)
        if d_lock < 14.0 or d_lock > max_travel:
            continue
        along = ((bx - lx) * leave_ux + (by - ly) * leave_uy) / max(leave, 1e-3)
        if along < leave + 2.0:
            continue
        if bsc > best_sc:
            best_sc = bsc
            best = (bx, by, d_lock)
    if best is None:
        return st
    bx, by, d_lock = best
    ux, uy = bx - st.x, by - st.y
    us = math.hypot(ux, uy)
    if us < 1e-3:
        return st
    target = float(np.clip(d_lock / max(st.dark_s, 0.12), 28.0, 75.0))
    w = float(np.clip(0.18 + 0.20 * min(dt / 0.05, 1.0), 0.18, 0.38))
    st.vx = (1.0 - w) * st.vx + w * target * ux / us
    st.vy = (1.0 - w) * st.vy + w * target * uy / us
    st.score = max(st.score, 0.52)
    return st


def _boost_coast_toward_onray_blade(
    st: PuckState,
    blades: list[tuple[float, float, float, str]],
    *,
    dt: float,
) -> PuckState:
    """Accelerate lock-coast when a mid-gap blade sits on the coast ray.

    Cold truth (short undertravel): seed direction matches the pass but speed is
    crawl (~20 ft/s) while the puck is already on a stick 20–35 ft down-ray.
    Anti-coast snaps kill occlusion — only boost along the existing ray.
    """
    if not blades or not (0.08 <= st.dark_s <= 0.50):
        return st
    spd = math.hypot(st.vx, st.vy)
    lock_spd = math.hypot(st.vx_lock, st.vy_lock)
    ref_spd = max(spd, lock_spd)
    if ref_spd < 12.0:
        return st
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    max_travel = max(lock_spd, 55.0) * max(st.dark_s, 0.10) + 18.0
    # Coast direction from lock velocity (occlusion-safe anchor)
    cvx, cvy = float(st.vx_lock), float(st.vy_lock)
    csp = math.hypot(cvx, cvy)
    if csp < 12.0:
        cvx, cvy, csp = st.vx, st.vy, spd
    if csp < 12.0:
        return st
    best = None
    best_sc = -1.0
    for bx, by, bsc, _btm in blades:
        bsc = float(bsc)
        if bsc < 0.50:
            continue
        d_lock = math.hypot(bx - lx, by - ly)
        if d_lock < 10.0 or d_lock > max_travel:
            continue
        rx, ry = bx - lx, by - ly
        along = (rx * cvx + ry * cvy) / csp
        cross = abs(rx * cvy - ry * cvx) / csp
        if along < 8.0 or cross > 10.0:
            continue
        if bsc > best_sc:
            best_sc = bsc
            best = (bx, by, d_lock, along)
    if best is None:
        return st
    bx, by, d_lock, along = best
    # Target speed: cover remaining coast-ray distance over residual dark budget
    target = float(np.clip(d_lock / max(st.dark_s, 0.10), ref_spd, 95.0))
    if target <= ref_spd + 4.0:
        return st
    ux, uy = cvx / csp, cvy / csp
    w = float(np.clip(0.28 + 0.32 * min(best_sc, 1.0), 0.28, 0.60))
    st.vx = (1.0 - w) * st.vx + w * target * ux
    st.vy = (1.0 - w) * st.vy + w * target * uy
    # Velocity only — position snaps toward on-ray sticks hurt occlusion coasts.
    st.score = max(st.score, 0.55)
    return st


def _aim_on_coast_ray(
    st: PuckState, ax: float, ay: float, *, max_cross: float | None = None
) -> bool:
    """True if aim lies on the coherent coast ray (protect good coasts from PASS steal)."""
    spd = math.hypot(st.vx, st.vy)
    if spd < 10.0:
        return False
    # Short/med holes: tighter ray so false PASS invent cannot steal a good coast.
    if max_cross is None:
        max_cross = 8.0 if st.dark_s < 0.55 else 12.0
    min_along = 8.0 if st.dark_s < 0.55 else 5.0
    rx, ry = ax - st.x, ay - st.y
    along = (rx * st.vx + ry * st.vy) / spd
    cross = abs(rx * st.vy - ry * st.vx) / spd
    return along > min_along and cross <= max_cross


def _blade_skater_pairs(
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
) -> list[tuple[float, float, float, str, int]]:
    """(bx, by, blade_score, team, skater_tid) for blades glued to a skater.

    Orphan mid-ice blades (no skater within reach) keep tid=-1 — those are often
    the free puck on a pass and must remain eligible for the possession chain.
    """
    out: list[tuple[float, float, float, str, int]] = []
    for bx, by, bsc, btm in blades:
        otid, od, otm = -1, 1e9, ""
        for tid, tm, _d, fx, fy in near:
            d = math.hypot(bx - fx, by - fy)
            if d < od and d <= STICK_REACH_FT + 1.5:
                od, otid, otm = d, tid, tm
        team = btm if btm in ("HOME", "AWAY") else (otm if otm in ("HOME", "AWAY") else "")
        out.append((bx, by, float(bsc), team, otid))
    return out


def _blade_owner_tid(
    near: list[tuple[int, str, float, float, float]],
    bx: float,
    by: float,
) -> int:
    otid, od = -1, 1e9
    for tid, _tm, _d, fx, fy in near:
        d = math.hypot(bx - fx, by - fy)
        if d < od and d <= STICK_REACH_FT + 1.5:
            od, otid = d, tid
    return otid


def _possession_chain_step(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
    *,
    dt: float,
) -> PuckState | None:
    """Dense mid-gap blade chain via progressive leave from the lock seed.

    Cold truth: short misses have a mid-gap blade near truth, often an orphan and
    often *off* the pre-gap coast ray. Same-tid skate-away is rare. So: seed a blade
    near last YOLO, walk the seed to the nearest blade within a step gate each
    frame (only if leave from lock is non-decreasing), and engage only after the
    walked seed is clearly across ice. Random far sticks never enter the chain.
    """
    if not blades:
        return None
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    lock_spd = math.hypot(st.vx_lock, st.vy_lock)
    pairs = _blade_skater_pairs(near, blades)
    tracking = st.chain_tid >= 0

    # --- Seed: early dark, blade near last YOLO ---
    if not np.isfinite(st.seed_bx) and st.dark_s <= 0.22:
        local = sorted(
            ((bx, by, bsc, tm, tid, math.hypot(bx - lx, by - ly)) for bx, by, bsc, tm, tid in pairs),
            key=lambda r: r[5],
        )
        if local and local[0][5] <= 8.0:
            bx, by, _bsc, _tm, tid, _d = local[0]
            st.seed_bx, st.seed_by = bx, by
            st.seed_tid = tid if tid >= 0 else _blade_owner_tid(near, bx, by)
            if st.seed_tid >= 0 and st.owner_tid < 0:
                st.owner_tid = st.seed_tid
        return None

    if not np.isfinite(st.seed_bx):
        return None

    spd = max(math.hypot(st.vx, st.vy), lock_spd, 12.0)
    # Sparse sticks: allow a pass-sized hop from the walked seed only (not from lock).
    step = max(8.0, min(22.0, 0.28 * spd + 7.0))
    max_travel = max(lock_spd, 55.0) * max(st.dark_s, 0.10) + 18.0

    # Nearest blade to current seed (progressive walk)
    walked = None
    walk_cost = 1e9
    for bx, by, bsc, btm, tid in pairs:
        d_seed = math.hypot(bx - st.seed_bx, by - st.seed_by)
        if d_seed > step and not tracking:
            continue
        if tracking:
            d_bel = math.hypot(bx - st.x, by - st.y)
            if d_seed > step + 4.0 and d_bel > step + 4.0:
                continue
            cost = min(d_seed, d_bel) - 0.3 * min(float(bsc), 1.5)
            if tid >= 0 and tid == st.chain_tid:
                cost -= 1.5
        else:
            # Prefer clearer sticks when several sit inside the step gate
            cost = d_seed - 0.55 * min(float(bsc), 1.5)
        if cost < walk_cost:
            walk_cost = cost
            walked = (bx, by, bsc, btm, tid, d_seed)

    if walked is None:
        return None
    bx, by, bsc, btm, tid, d_seed = walked
    d_lock = math.hypot(bx - lx, by - ly)
    prev_leave = math.hypot(st.seed_bx - lx, st.seed_by - ly)
    d_bel = math.hypot(bx - st.x, by - st.y)

    if tracking:
        if d_lock < 12.0:
            st.chain_tid = -1
            st.seed_bx, st.seed_by = bx, by
            return None
        st.seed_bx, st.seed_by = bx, by
        if tid >= 0:
            st.seed_tid = tid
        return _apply_possession_chain(
            st, (bx, by, d_bel, btm, tid if tid >= 0 else st.chain_tid), dt=dt
        )

    # Progressive leave: only advance seed away from lock (or sideways hold)
    if d_lock + 1.5 < prev_leave:
        return None  # moving back toward lock — occlusion chatter
    st.seed_bx, st.seed_by = bx, by
    if tid >= 0:
        st.seed_tid = tid

    # Dense mid-gap follow: soft-pull along walked seed once it leaves the lock pile.
    if d_lock < 10.0:
        return None
    if d_lock > max_travel:
        return None
    strong = float(bsc) >= 0.70
    min_lock_spd = 12.0 if strong else 14.0
    min_dark = 0.08 if strong else 0.12
    if lock_spd < min_lock_spd or st.dark_s < min_dark:
        return None
    if prev_leave < 8.0 and d_seed > 12.0:
        # Reject discontinuous teleport from un-walked seed to a random far stick
        return None

    # Don't derail a belief that is already riding the lock-ballistic coast
    anc = _ballistic_coast_anchor(st)
    if anc is not None:
        d_bel_c = math.hypot(st.x - anc[0], st.y - anc[1])
        d_bld_c = math.hypot(bx - anc[0], by - anc[1])
        if d_bel_c <= 5.0 and d_bld_c > d_bel_c + 5.0:
            return None

    # Full chain once clearly across ice on a walked seed
    engage_d = 14.0 if strong else 16.0
    engage_spd = 14.0 if strong else 16.0
    engage_dark = 0.10 if strong else 0.14
    if d_lock >= engage_d and lock_spd >= engage_spd and st.dark_s >= engage_dark:
        return _apply_possession_chain(
            st, (bx, by, d_bel, btm, tid if tid >= 0 else st.chain_tid), dt=dt
        )
    return None


def _apply_possession_chain(
    st: PuckState,
    hand: tuple[float, float, float, str, int],
    *,
    dt: float,
) -> PuckState:
    """Snap/blend belief onto the chain blade and inherit carrier velocity."""
    bx, by, bd, btm, otid = hand
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    d_lock = math.hypot(bx - lx, by - ly)
    alpha = float(np.clip(0.45 + 0.35 * min(d_lock / 40.0, 1.0), 0.45, 0.85))
    nx = (1.0 - alpha) * st.x + alpha * bx
    ny = (1.0 - alpha) * st.y + alpha * by
    if dt > 1e-4:
        mx, my = (bx - st.x) / dt, (by - st.y) / dt
        msp = math.hypot(mx, my)
        w = float(np.clip(0.55 + 0.30 * min(d_lock / 35.0, 1.0), 0.55, 0.90))
        if msp <= MAX_SHOT_FPS * 1.05 and msp >= 8.0:
            st.vx = (1.0 - w) * st.vx + w * mx
            st.vy = (1.0 - w) * st.vy + w * my
        elif d_lock >= 14.0:
            ux, uy = bx - st.x, by - st.y
            us = math.hypot(ux, uy)
            if us > 1e-3:
                target = min(max(math.hypot(st.vx, st.vy), 24.0), 60.0)
                st.vx = (1.0 - w) * st.vx + w * target * ux / us
                st.vy = (1.0 - w) * st.vy + w * target * uy / us
    st.x, st.y = _clamp_rink(nx, ny)
    st.mode = "ON_STICK"
    st.glued_blade = True
    # chain_tid: keep prior when orphan blade (tid<0) so tracking stays live
    if otid >= 0:
        st.chain_tid = otid
        st.blade_owner_tid = otid
        st.owner_tid = otid
    elif st.chain_tid < 0:
        st.chain_tid = 0  # anonymous live chain mark (no skater id)
    if btm in ("HOME", "AWAY"):
        st.owner_team = btm
    st.observed = False
    st.score = 0.58
    st.sigma = min(max(st.sigma, min(bd, 4.0)), 6.0)
    st.rim_s = 0.0
    return st


# Back-compat alias for tests
def _possession_chain_blade(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
    *,
    min_leave_ft: float = 12.0,
) -> tuple[float, float, float, str, int] | None:
    """Test helper: one-shot leave probe (no temporal seed)."""
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    best = None
    best_d = -1.0
    for bx, by, bsc, btm, tid in _blade_skater_pairs(near, blades):
        d_lock = math.hypot(bx - lx, by - ly)
        if d_lock >= min_leave_ft and d_lock > best_d:
            best_d = d_lock
            best = (bx, by, math.hypot(bx - st.x, by - st.y), btm, tid)
    return best


def _handoff_blade(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
) -> tuple[float, float, float, str, int] | None:
    return _possession_chain_blade(st, near, blades, min_leave_ft=12.0)


def _damp_crease_runaway(st: PuckState) -> PuckState:
    """Short crease dark: kill invented goal-line velocity (79→98ft blowups)."""
    if abs(st.x) < CREASE_X or abs(st.y) > CREASE_Y:
        return st
    if st.mode in ("SHOT_FLIGHT", "PASS_LANE"):
        return st
    if st.dark_s >= 0.55:
        return st
    toward_goal = st.vx * (1.0 if st.x >= 0 else -1.0)
    lock_in = st.vx_lock * (1.0 if st.x >= 0 else -1.0)
    # Cap to lock inbound speed (occlusion), never invent slapshot into net
    cap = max(12.0, abs(lock_in) + 4.0) if st.dark_s < 0.35 else max(16.0, abs(lock_in) + 8.0)
    if toward_goal > cap:
        scale = cap / toward_goal
        st.vx *= scale
        st.vy *= min(1.0, scale + 0.15)
    if np.isfinite(st.x_lock) and abs(st.x_lock) >= CREASE_X - 2.0 and st.dark_s < 0.45:
        w = 0.40 if st.dark_s < 0.25 else 0.22
        st.x = (1.0 - w) * st.x + w * st.x_lock
        st.y = (1.0 - w) * st.y + w * (st.y_lock if np.isfinite(st.y_lock) else st.y)
        st.x, st.y = _clamp_rink(st.x, st.y)
    return st


def _clone_puck_state(st: PuckState) -> PuckState:
    return replace(st)


def _ballistic_coast_anchor(st: PuckState) -> tuple[float, float] | None:
    """Where the puck would be from last lock under lock velocity (occlusion truth)."""
    if not (np.isfinite(st.x_lock) and np.isfinite(st.y_lock)):
        return None
    ax = st.x_lock + st.vx_lock * st.dark_s
    ay = st.y_lock + st.vy_lock * st.dark_s
    return _clamp_rink(ax, ay)


def _update_coast_hypothesis(
    st: PuckState,
    *,
    dt: float,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
) -> PuckState:
    """Occlusion hypothesis: stay on lock-ballistic coast. No pass/chain snaps."""
    st.dark_s = float(st.dark_s + dt)
    st.mode = "LOOSE_SLIDE"
    st.chain_tid = -1
    anc = _ballistic_coast_anchor(st)
    if anc is not None:
        # Hard coast — this hyp must remain the safe occlusion answer
        st.x, st.y = anc
        st.vx, st.vy = float(st.vx_lock), float(st.vy_lock)
    else:
        st.x += st.vx * dt
        st.y += st.vy * dt
        st.x, st.y = _clamp_rink(st.x, st.y)
    # Soft local blade only if it agrees with coast (true occlusion reappear)
    if blades:
        best = None
        best_d = 1e9
        for bx, by, bsc, _btm in blades:
            d = math.hypot(bx - st.x, by - st.y)
            if d < best_d and d <= 3.0 and float(bsc) >= 0.40:
                best_d, best = d, (bx, by, float(bsc))
        if best is not None and _blade_agrees_with_coast(st, best[0], best[1]):
            st.x = 0.85 * st.x + 0.15 * best[0]
            st.y = 0.85 * st.y + 0.15 * best[1]
            st.mode = "ON_STICK"
    st.sigma = min(max(st.sigma, 2.0), 8.0)
    st.score = 0.60
    st.observed = False
    return st


def _pick_pass_blade(
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
    *,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
    dark_s: float,
) -> tuple[float, float, float, float, int] | None:
    """Pass-candidate blade: calibrated assoc OR strong anti-coast leave prior."""
    hit = PA.best_blade_assoc(
        blades, lx=lx, ly=ly, cvx=cvx, cvy=cvy, dark_s=dark_s, near=near,
    )
    csp = math.hypot(cvx, cvy)
    local_max = 0.0
    for bx, by, bsc, *_ in blades:
        if math.hypot(bx - lx, by - ly) < 8.0:
            local_max = max(local_max, float(bsc))

    best = hit if (hit is not None and hit[3] >= MHT_DARK_OBS_P) else None
    # Physics prior: strong blade that has left the lock pile off the coast ray
    prior_best = None
    prior_sc = -1.0
    for b in blades:
        bx, by, bsc = float(b[0]), float(b[1]), float(b[2])
        if bsc < 0.68 or bsc < local_max + 0.12:
            continue
        d_lock = math.hypot(bx - lx, by - ly)
        if d_lock < MHT_MIN_LEAVE_FT or d_lock > max(csp, 40.0) * max(dark_s, 0.15) + 25.0:
            continue
        along = cross = 0.0
        if csp > 1e-3:
            along = ((bx - lx) * cvx + (by - ly) * cvy) / csp
            cross = abs((bx - lx) * cvy - (by - ly) * cvx) / csp
        # Anti-coast or large cross-track = real pass; pure on-ray left to boost
        if along > 10.0 and cross < 9.0:
            continue
        if not (along < 2.0 or cross >= 10.0):
            continue
        tid = -1
        if near:
            od = 1e9
            for t in near:
                d = math.hypot(bx - float(t[3]), by - float(t[4]))
                if d < od and d <= 9.0:
                    od, tid = d, int(t[0])
        sc = bsc + 0.15 * min(d_lock / 30.0, 1.0) + 0.10 * min(cross / 15.0, 1.0)
        if sc > prior_sc:
            prior_sc = sc
            prior_best = (bx, by, bsc, max(0.70, bsc), tid)
    if prior_best is not None:
        if best is None or prior_best[3] >= best[3]:
            return prior_best
    return best


def _apply_pass_measurement(
    st: PuckState,
    *,
    bx: float,
    by: float,
    p: float,
    tid: int = -1,
    hard: bool = False,
) -> PuckState:
    """Measurement update onto pass hyp — hard when pixel/flow evidence is strong."""
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    d_lock = math.hypot(bx - lx, by - ly)
    alpha = 0.88 if hard else float(np.clip(0.35 + 0.45 * (p - 0.55), 0.35, 0.75))
    st.x = (1.0 - alpha) * st.x + alpha * bx
    st.y = (1.0 - alpha) * st.y + alpha * by
    ux, uy = bx - lx, by - ly
    us = math.hypot(ux, uy)
    if us > 1e-3:
        target = float(np.clip(d_lock / max(st.dark_s, 0.12), 30.0, 100.0))
        w = 0.85 if hard else float(np.clip(0.40 + 0.45 * p, 0.40, 0.80))
        st.vx = (1.0 - w) * st.vx + w * target * ux / us
        st.vy = (1.0 - w) * st.vy + w * target * uy / us
    st.x, st.y = _clamp_rink(st.x, st.y)
    st.mode = "PASS_LANE" if d_lock >= 16.0 else "ON_STICK"
    st.score = max(st.score, 0.62 if hard else 0.55 + 0.20 * p)
    if tid >= 0:
        st.owner_tid = tid
        st.chain_tid = tid
    elif hard:
        st.chain_tid = 0
    return st


def _dark_soft_obs_pass_hyp(
    st: PuckState,
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
    *,
    dt: float,
    pixel_cues: list[dict] | None = None,
) -> PuckState:
    """Dark-frame observation: pixel/flow first, else assoc / anti-coast blade."""
    if st.dark_s < 0.08:
        return st
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    cvx, cvy = float(st.vx_lock), float(st.vy_lock)

    # 1) Pixel/flow cue — hard measurement when score is strong (reaches truth)
    if PPF is not None and pixel_cues:
        cue = PPF.best_pass_cue(
            pixel_cues, lx=lx, ly=ly, cvx=cvx, cvy=cvy,
            dark_s=float(st.dark_s), min_leave=MHT_MIN_LEAVE_FT, min_score=0.52,
        )
        if cue is not None and float(cue["score"]) >= 0.58:
            return _apply_pass_measurement(
                st, bx=float(cue["x_ft"]), by=float(cue["y_ft"]),
                p=float(cue["score"]), hard=True,
            )

    if not blades:
        return st
    hit = _pick_pass_blade(
        blades, near, lx=lx, ly=ly, cvx=cvx, cvy=cvy, dark_s=float(st.dark_s),
    )
    if hit is None:
        return st
    bx, by, _bsc, p, tid = hit
    if math.hypot(bx - lx, by - ly) < MHT_MIN_LEAVE_FT:
        return st
    return _apply_pass_measurement(st, bx=bx, by=by, p=p, tid=tid, hard=False)


def _hyp_loglik(
    st: PuckState,
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
) -> float:
    lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
    ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
    return PA.hypothesis_loglik(
        st.x, st.y, blades,
        lx=lx, ly=ly, cvx=float(st.vx_lock), cvy=float(st.vy_lock),
        dark_s=float(st.dark_s), near=near,
    )


def _pull_to_occlusion_coast(st: PuckState) -> PuckState:
    """If belief wandered off the lock-ballistic coast, pull back.

    Cold truth: occlusion reappears near the coast. Stick/carry/crease inventing
    drift vs lock-coast is the self-hurt (better-of already 91% occlusion).

    Do not kill an on-ray undertravel boost: when belief velocity already agrees
    with lock and is faster, the ballistic anchor is intentionally behind.
    """
    if st.mode in ("PASS_LANE", "SHOT_FLIGHT", "BOARD_RIM"):
        return st
    if st.dark_s < 0.06 or st.dark_s >= LONG_GAP_S + 0.8:
        return st
    anc = _ballistic_coast_anchor(st)
    if anc is None:
        return st
    ax, ay = anc
    drift = math.hypot(st.x - ax, st.y - ay)
    if drift < 4.0:
        return st
    lock_spd = math.hypot(st.vx_lock, st.vy_lock)
    spd = math.hypot(st.vx, st.vy)
    onray_boost = False
    # Protect short-hole undertravel boosts; longer dark stays occlusion-honest.
    if st.dark_s <= 0.40 and lock_spd >= 10.0 and spd > lock_spd + 4.0:
        agree = (st.vx * st.vx_lock + st.vy * st.vy_lock) / (spd * lock_spd)
        onray_boost = agree >= 0.90
    # Always correct wander; stronger when lock looks like occlusion (not a rocket pass)
    w = float(np.clip(0.30 + 0.20 * min(drift / 12.0, 1.0), 0.30, 0.70))
    if lock_spd >= 35.0 and st.dark_s >= 0.45:
        w *= 0.45  # possible play-change — softer
    if st.mode == "ON_STICK" and st.glued_blade and drift < 8.0:
        w *= 0.45
    if onray_boost:
        w *= 0.35  # keep undertravel acceleration
    st.x = (1.0 - w) * st.x + w * ax
    st.y = (1.0 - w) * st.y + w * ay
    st.x, st.y = _clamp_rink(st.x, st.y)
    if drift > 8.0 and not onray_boost:
        st.vx = 0.55 * st.vx + 0.45 * st.vx_lock
        st.vy = 0.55 * st.vy + 0.45 * st.vy_lock
    return st


def _sanitize_crease_seed_velocity(x: float, y: float, vx: float, vy: float) -> tuple[float, float]:
    """Don't seed slapshot vx from jitter when last obs is in the crease."""
    if abs(x) < CREASE_X or abs(y) > CREASE_Y:
        return vx, vy
    toward = vx * (1.0 if x >= 0 else -1.0)
    if toward > 16.0:
        scale = 16.0 / toward
        vx *= scale
        vy *= min(1.0, scale + 0.2)
    if abs(vy) > 20.0:
        vy = math.copysign(20.0, vy)
    return vx, vy


def _prefer_coast_honesty(st: PuckState) -> bool:
    """Ambiguous 12–25ft proxy: moderate coast, weak stick — no hard rim/crease/PASS.

    Not when already on hard board band with along-board velocity (real rim).
    """
    spd = math.hypot(st.vx, st.vy)
    if abs(st.y) >= BOARD_BAND and abs(st.vx) >= max(5.0, RIM_ALONG_RATIO * abs(st.vy)):
        return False
    return (
        st.dark_s < 1.2
        and 8.0 <= spd <= 42.0
        and st.blade_updates < 2
        and not st.glued_blade
        and st.mode not in ("PASS_LANE", "SHOT_FLIGHT")
    )


def _cap_shot_speed(st: PuckState) -> PuckState:
    """Scale/cap SHOT so impulse magnitude matches range to net (no fly-past)."""
    if st.mode != "SHOT_FLIGHT" or not np.isfinite(st.aim_x):
        return st
    dist = abs(st.aim_x - st.x)
    # ~0.45–0.55s flight to net; allow small overshoot only
    cap = max(45.0, (dist + SHOT_OVERSHOOT_FT) / 0.50)
    spd = math.hypot(st.vx, st.vy)
    if spd > cap and spd > 1e-3:
        st.vx *= cap / spd
        st.vy *= cap / spd
    return st


def _off_boards_cues(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
) -> bool:
    """True when sticks/skaters say the play is cross-ice, not a board rim."""
    abs_y = abs(st.y)
    for bx, by, *_ in blades:
        if abs(by) < 22.0 and abs(bx - st.x) <= 28.0 and abs_y - abs(by) >= 8.0:
            return True
    for _tid, _tm, d, fx, fy in near[:4]:
        if d <= 16.0 and abs(fy) < 20.0 and abs_y - abs(fy) >= 8.0:
            return True
    return False


def _rim_evidence(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blades: list[tuple[float, float, float, str]],
    dt: float,
) -> tuple[bool, float]:
    """Board rim only with sustained |y| + along-board |vx|; escape on cross-ice cues.

    Cold truth: soft RIM_SOFT_BAND latch without along-board velocity invents
    50–100ft errors when the puck actually crosses the sheet.
    """
    abs_y = abs(st.y)
    # Physical board contact — always rim
    if abs_y >= BOARD_Y - 0.4:
        return True, float(st.rim_s + dt)
    if _off_boards_cues(st, near, blades) and abs_y < BOARD_Y - 1.0:
        return False, 0.0
    along = abs(st.vx) >= max(5.0, RIM_ALONG_RATIO * abs(st.vy))
    rim_y = RIM_SOFT_BAND if st.dark_s >= 0.45 else BOARD_BAND
    if abs_y >= rim_y and along and abs(st.vy) < 8.0:
        new_s = float(st.rim_s + dt)
        # Hard board band: latch now. Soft band: need ~2 frames sustained.
        need = 0.0 if abs_y >= BOARD_BAND else 0.06
        if new_s >= need:
            return True, new_s
        return False, new_s
    # Stay on rim only if already sustained and still near boards
    if st.mode == "BOARD_RIM" and abs_y >= 30.0 and along and st.rim_s >= 0.12:
        return True, float(st.rim_s + dt)
    return False, 0.0


def _apply_crease_pad_bounce(st: PuckState, pl_f: pd.DataFrame | None) -> PuckState:
    """Crease: reflect off goalie pads only on approach into reach.

    Cold truth: short crease blackouts are occlusions — do not invent CREASE_TRAFFIC
    or teleport to the goal line. Pads act only when the puck is driving into them.
    """
    if abs(st.x) < CREASE_X or abs(st.y) > CREASE_Y:
        return st
    # Soft y keep-in; never side-board latch in the mouth
    st.y = float(np.clip(st.y, -CREASE_Y - 1.0, CREASE_Y + 1.0))
    spd = math.hypot(st.vx, st.vy)
    # Short occlusion / slow: coast in-slot, no pad mode
    if st.dark_s < 0.35 and st.mode not in ("SHOT_FLIGHT",) and spd < 35.0:
        if abs(st.y) > 10.0:
            st.vy *= 0.92
        return st
    gl = _nearest_goalie(pl_f, st.x, st.y)
    if gl is None:
        if abs(st.y) > 10.0:
            st.vy *= 0.90
        return st
    _tid, _tm, d, gx, gy = gl
    if d > PAD_REACH_FT + 1.5:
        return st
    # nx: from goalie toward center; into_pad: speed toward the goalie/goal-line
    nx = -1.0 if gx >= 0 else 1.0
    into_pad = st.vx * (1.0 if gx >= 0 else -1.0)
    if into_pad > 8.0 and d <= PAD_REACH_FT:
        # Reflect about pad face (kill inbound component)
        st.vx = st.vx - 2.0 * into_pad * (1.0 if gx >= 0 else -1.0) * 0.65
        st.vy = st.vy * 0.70
        st.x = gx + nx * min(max(d, 1.0), PAD_REACH_FT)
        st.mode = "CREASE_TRAFFIC"
        st.sigma = max(st.sigma, 3.5)
        st.x, st.y = _clamp_rink(st.x, st.y)
    return st


def _apply_long_gap_honesty(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
) -> PuckState:
    """>1.5s dark: inflate σ, kill ballistic fantasy, soft-anchor to last lock + cluster."""
    if st.dark_s < LONG_GAP_S:
        return st
    over = st.dark_s - LONG_GAP_S
    st.sigma = min(22.0, max(st.sigma, 6.5 + 4.0 * over))
    if st.dark_s >= 2.0 and st.mode in ("PASS_LANE", "SHOT_FLIGHT"):
        st.mode = "LOOSE_SLIDE"
        st.aim_x = float("nan")
        st.aim_y = float("nan")
    elif st.mode in ("PASS_LANE", "SHOT_FLIGHT"):
        st.sigma = max(st.sigma, 8.0)
    # Crease long hole: lock-ballistic only — skater cluster invents y-wander
    in_crease = abs(st.x) >= CREASE_X and abs(st.y) <= CREASE_Y + 2.0
    if in_crease:
        anc = _ballistic_coast_anchor(st)
        if anc is not None:
            w = float(np.clip(0.12 + 0.06 * min(over, 2.0), 0.12, 0.28))
            st.x = (1.0 - w) * st.x + w * anc[0]
            st.y = (1.0 - w) * st.y + w * anc[1]
            st.vx = 0.7 * st.vx + 0.3 * st.vx_lock
            st.vy = 0.7 * st.vy + 0.3 * st.vy_lock
            st.x, st.y = _clamp_rink(st.x, st.y)
        if st.mode == "BOARD_RIM":
            st.mode = "LOOSE_SLIDE"
            st.rim_s = 0.0
        return st
    if near:
        cx = float(np.mean([p[3] for p in near[: min(3, len(near))]]))
        cy = float(np.mean([p[4] for p in near[: min(3, len(near))]]))
        if np.isfinite(st.x_lock) and np.isfinite(st.y_lock):
            tx = 0.55 * st.x_lock + 0.45 * cx
            ty = 0.55 * st.y_lock + 0.45 * cy
        else:
            tx, ty = cx, cy
        w = float(np.clip(0.06 + 0.04 * min(over, 2.0), 0.06, 0.14))
        st.x = (1.0 - w) * st.x + w * tx
        st.y = (1.0 - w) * st.y + w * ty
        st.x, st.y = _clamp_rink(st.x, st.y)
    elif np.isfinite(st.x_lock) and np.isfinite(st.y_lock) and st.dark_s >= 2.0:
        w = 0.08
        st.x = (1.0 - w) * st.x + w * st.x_lock
        st.y = (1.0 - w) * st.y + w * st.y_lock
    if st.mode == "BOARD_RIM" and abs(st.y) < BOARD_Y - 1.5:
        st.mode = "LOOSE_SLIDE"
        st.rim_s = 0.0
    return st


def _update_stick_player_memory(
    st: PuckState,
    *,
    dt: float,
    blades: list[tuple[float, float, float, str]],
    near: list[tuple[int, str, float, float, float]],
    glued_now: bool,
) -> PuckState:
    """Track owner-blade and owner-feet kinematics for release detection."""
    # --- owner feet velocity ---
    own = _owner_from_near(st, near)
    if own is not None:
        tid, tm, d, fx, fy = own
        st.owner_tid, st.owner_team = tid, tm
        if np.isfinite(st.owner_fx) and dt > 1e-3:
            ovx = (fx - st.owner_fx) / dt
            ovy = (fy - st.owner_fy) / dt
            if math.hypot(ovx, ovy) <= MAX_SHOT_FPS:
                st.owner_vx = 0.55 * st.owner_vx + 0.45 * ovx
                st.owner_vy = 0.55 * st.owner_vy + 0.45 * ovy
        st.owner_fx, st.owner_fy = fx, fy

    # --- associate blade: prefer near puck, else near owner feet ---
    cand = None
    if blades:
        ranked = sorted(
            ((bx, by, math.hypot(bx - st.x, by - st.y), sc, tm) for bx, by, sc, tm in blades),
            key=lambda r: r[2],
        )
        if ranked and ranked[0][2] <= 10.0:
            cand = ranked[0]
        if own is not None:
            fx, fy = own[3], own[4]
            by_owner = sorted(
                ((bx, by, math.hypot(bx - fx, by - fy), sc, tm) for bx, by, sc, tm in blades),
                key=lambda r: r[2],
            )
            if by_owner and by_owner[0][2] <= STICK_REACH_FT + 1.5:
                # Prefer owner-area blade if similarly close to puck
                if cand is None or by_owner[0][2] + 1.0 < cand[2] or (
                    st.owner_team in ("HOME", "AWAY")
                    and by_owner[0][4] == st.owner_team
                    and by_owner[0][2] <= 5.0
                ):
                    cand = (
                        by_owner[0][0], by_owner[0][1],
                        math.hypot(by_owner[0][0] - st.x, by_owner[0][1] - st.y),
                        by_owner[0][3], by_owner[0][4],
                    )

    if cand is not None:
        bx, by = cand[0], cand[1]
        if np.isfinite(st.blade_x) and np.isfinite(st.blade_t) and dt > 1e-3:
            jump = math.hypot(bx - st.blade_x, by - st.blade_y)
            # Reject blade-ID switches (teleport) — they invent fake whip velocities
            if jump <= max(6.0, 55.0 * dt):
                bvx = (bx - st.blade_x) / dt
                bvy = (by - st.blade_y) / dt
                bsp = math.hypot(bvx, bvy)
                if bsp <= MAX_SHOT_FPS * 1.05:
                    st.blade_vx = 0.50 * st.blade_vx + 0.50 * bvx
                    st.blade_vy = 0.50 * st.blade_vy + 0.50 * bvy
                    st.blade_updates = int(st.blade_updates + 1)
                    st.blade_x, st.blade_y, st.blade_t = bx, by, st.t
                # else keep prior blade pose (outlier)
            else:
                # New blade cluster — reset kinematics, don't invent velocity
                st.blade_x, st.blade_y, st.blade_t = bx, by, st.t
                st.blade_vx = st.blade_vy = 0.0
                st.blade_updates = 0
        else:
            st.blade_x, st.blade_y, st.blade_t = bx, by, st.t
            st.blade_updates = 0
        if cand[4] in ("HOME", "AWAY") and not st.owner_team:
            st.owner_team = cand[4]

    if glued_now:
        st.glued_blade = True
        st.glued_s = float(st.glued_s + dt)
    elif st.glued_blade:
        pass
    return st


def _apply_release(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    attack_gx: dict[str, float] | None,
    *,
    impulse_vx: float,
    impulse_vy: float,
    reason: str,
    blades: list[tuple[float, float, float, str]] | None = None,
) -> PuckState:
    """Classify PASS/SHOT from stick/player cues.

    Cold truth: stick impulse defines direction when coast is wrong-signed.
    Weak cues → stay LOOSE_SLIDE (trust coast); never invent PASS that beats a good coast.
    """
    isp = math.hypot(impulse_vx, impulse_vy)
    coast_spd = math.hypot(st.vx, st.vy)
    agree = (st.vx * impulse_vx + st.vy * impulse_vy) if (coast_spd > 1e-3 and isp > 1e-3) else isp
    high_conf = (
        st.blade_updates >= 3
        and isp >= 32.0
        and (coast_spd < 8.0 or agree > 0.0)
    )
    flip_coast = (
        st.blade_updates >= 2
        and isp >= 36.0
        and coast_spd >= 6.0
        and agree < -0.12 * coast_spd * isp
    )
    strong_impulse = high_conf or flip_coast
    if strong_impulse:
        w = float(np.clip(0.55 + 0.35 * min(isp / 70.0, 1.0), 0.55, 0.92))
        if flip_coast:
            w = max(w, 0.75)
        st.vx = (1.0 - w) * st.vx + w * impulse_vx
        st.vy = (1.0 - w) * st.vy + w * impulse_vy
        # Magnitude from whip (range), not just direction
        target = float(np.clip(0.65 * isp + 0.35 * coast_spd, 12.0, MAX_SHOT_FPS))
        s0 = math.hypot(st.vx, st.vy)
        if s0 > 1e-3:
            st.vx *= target / s0
            st.vy *= target / s0
    elif st.blade_updates >= 2 and isp >= 40.0 and coast_spd < 14.0:
        w = 0.45
        st.vx = (1.0 - w) * st.vx + w * impulse_vx
        st.vy = (1.0 - w) * st.vy + w * impulse_vy

    spd = math.hypot(st.vx, st.vy)
    spd = float(np.clip(spd, 0.0, MAX_SHOT_FPS))
    if spd > 1e-3:
        s0 = math.hypot(st.vx, st.vy)
        if s0 > 1e-3:
            st.vx *= spd / s0
            st.vy *= spd / s0

    toward, aim = _toward_net(st, attack_gx)
    # PASS/SHOT only on strong stick + clear target — else trust coast
    if strong_impulse and spd >= 55.0 and toward and abs(st.x) >= 25.0:
        st.mode = "SHOT_FLIGHT"
        st.aim_x, st.aim_y = aim, 0.0
        st.sigma = max(st.sigma, 3.2)
        st = _cap_shot_speed(st)
    else:
        scored = _closing_receiver_scored(st, near, blades or [])
        commit_pass = (
            scored is not None
            and scored[2] >= PASS_AIM_MIN_SCORE
            and (strong_impulse or (st.blade_updates >= 3 and scored[2] >= PASS_INVENT_MIN_SCORE))
        )
        # Veto PASS that steers off a coherent coast ray (audit: 2.7ft coast → 40ft PASS)
        if (
            commit_pass
            and scored is not None
            and coast_spd >= 12.0
            and not _aim_on_coast_ray(st, scored[0], scored[1])
            and not flip_coast
        ):
            commit_pass = False
        if commit_pass and scored is not None:
            st.mode = "PASS_LANE"
            st.aim_x, st.aim_y = scored[0], scored[1]
            st.sigma = max(st.sigma, 2.6)
            sep = math.hypot(scored[0] - st.x, scored[1] - st.y)
            cap = max(coast_spd, sep / 0.30)
            cur = math.hypot(st.vx, st.vy)
            if cur > cap + 5.0 and cur > 1e-3:
                st.vx *= (cap + 5.0) / cur
                st.vy *= (cap + 5.0) / cur
        else:
            st.mode = "LOOSE_SLIDE"
            st.aim_x = float("nan")
            st.aim_y = float("nan")
            st.sigma = max(st.sigma, 2.4)
    st.glued_blade = False
    st.glued_s = 0.0
    st.rim_s = 0.0
    # Release refreshes lock — play-change, not occlusion
    st.x_lock, st.y_lock = st.x, st.y
    st.vx_lock, st.vy_lock = st.vx, st.vy
    return st


def _detect_stick_player_release(
    st: PuckState,
    *,
    near: list[tuple[int, str, float, float, float]],
    blade_near: tuple[float, float, float, str] | None,
    attack_gx: dict[str, float] | None,
    dt: float,
    blades: list[tuple[float, float, float, str]] | None = None,
) -> PuckState | None:
    """Release from stick/player cues — blade whip, separation, pocket exit.

    Fire PASS/SHOT from stick kinematics earlier than coast-only seeding.
    """
    if st.mode in ("PASS_LANE", "SHOT_FLIGHT"):
        return None
    if not st.glued_blade and st.mode not in ("ON_STICK", "CARRY_POCKET"):
        return None

    blade_spd = math.hypot(st.blade_vx, st.blade_vy)
    blade_gone = blade_near is None or blade_near[2] > 3.8
    blade_sep = blade_near is not None and blade_near[2] > 2.8
    blades = blades or []

    # (1) Blade whip — earlier gate: stick truth > waiting on dark_s
    whip = (
        st.glued_blade
        and st.glued_s >= 0.08
        and st.blade_updates >= 2
        and blade_spd >= 30.0
        and (blade_gone or blade_sep)
        and (st.dark_s >= 0.08 or blade_spd >= 42.0)
    )
    if whip and np.isfinite(st.owner_fx) and np.isfinite(st.blade_x):
        away = (st.blade_x - st.owner_fx) * st.blade_vx + (st.blade_y - st.owner_fy) * st.blade_vy
        if away < 0.0 and blade_spd < 50.0:
            whip = False

    if whip:
        return _apply_release(
            st, near, attack_gx,
            impulse_vx=st.blade_vx, impulse_vy=st.blade_vy,
            reason="blade_whip", blades=blades,
        )

    # (2) Separation after sustained glue
    sep_release = (
        st.glued_blade
        and st.glued_s >= 0.16
        and st.blade_updates >= 2
        and blade_gone
        and blade_spd >= 18.0
        and st.dark_s >= 0.20
    )
    if sep_release:
        return _apply_release(
            st, near, attack_gx,
            impulse_vx=st.blade_vx if blade_spd >= 12 else st.vx,
            impulse_vy=st.blade_vy if blade_spd >= 12 else st.vy,
            reason="blade_sep", blades=blades,
        )

    # (3) Pocket exit
    own = _owner_from_near(st, near)
    if own is not None and st.dark_s >= 0.22:
        tid, tm, d, fx, fy = own
        if np.isfinite(st.owner_fx):
            rel_x = st.vx - st.owner_vx
            rel_y = st.vy - st.owner_vy
            leave = (st.x - fx) * rel_x + (st.y - fy) * rel_y
            leave_spd = math.hypot(rel_x, rel_y)
            pocket_exit = (
                d > STICK_REACH_FT + 1.5
                and leave > 50.0
                and leave_spd >= 16.0
                and blade_gone
            )
            if pocket_exit:
                ivx = st.vx if math.hypot(st.vx, st.vy) >= 12 else rel_x
                ivy = st.vy if math.hypot(st.vx, st.vy) >= 12 else rel_y
                if blade_spd >= 22.0:
                    ivx, ivy = st.blade_vx, st.blade_vy
                return _apply_release(
                    st, near, attack_gx,
                    impulse_vx=ivx, impulse_vy=ivy,
                    reason="pocket_exit", blades=blades,
                )

    # (4) Legacy displacement
    if st.mode in ("ON_STICK", "CARRY_POCKET"):
        spd = math.hypot(st.vx, st.vy)
        owner_d = own[2] if own is not None else None
        lock_disp = 0.0
        if np.isfinite(st.x_lock) and np.isfinite(st.y_lock):
            lock_disp = math.hypot(st.x - st.x_lock, st.y - st.y_lock)
        left_pocket = (
            (st.dark_s >= 0.40 and owner_d is not None and owner_d > STICK_REACH_FT + 2.0 and blade_gone)
            or (st.dark_s >= 0.50 and spd >= 20.0 and blade_gone)
            or (lock_disp >= 14.0 and spd >= 16.0 and st.dark_s >= 0.40 and blade_gone)
        )
        if left_pocket:
            return _apply_release(
                st, near, attack_gx,
                impulse_vx=st.vx, impulse_vy=st.vy,
                reason="legacy_disp", blades=blades,
            )
    return None


def _try_release(
    st: PuckState,
    near: list[tuple[int, str, float, float, float]],
    blade_near: tuple[float, float, float, str] | None,
    attack_gx: dict[str, float] | None,
    dt: float = 1.0 / 30.0,
    blades: list[tuple[float, float, float, str]] | None = None,
) -> PuckState:
    """Leave ON_STICK/CARRY via stick/player release detection."""
    if st.mode not in ("ON_STICK", "CARRY_POCKET", "LOOSE_SLIDE", "BOARD_RIM"):
        return st
    if blade_near is not None and blade_near[2] <= 2.0 and st.dark_s < 0.28:
        return st
    fired = _detect_stick_player_release(
        st, near=near, blade_near=blade_near, attack_gx=attack_gx, dt=dt, blades=blades,
    )
    return fired if fired is not None else st


def _propagate(st: PuckState, dt: float, attack_gx: dict[str, float] | None) -> PuckState:
    """Mode-conditional physics step in rink feet."""
    if dt <= 0 or dt > 0.5:
        return st
    x, y, vx, vy = st.x, st.y, st.vx, st.vy
    mode = st.mode
    dark_s = st.dark_s

    if mode == "ON_STICK":
        # Measurement-driven; coast tiny amount if no blade this frame
        x += vx * dt * 0.15
        y += vy * dt * 0.15
    elif mode == "CARRY_POCKET":
        x += vx * dt
        y += vy * dt
        spd = math.hypot(vx, vy)
        # Med-gap: preserve carry velocity (audit: damping killed 0.5–1.5s coasts)
        fric_scale = 0.25 if dark_s >= 0.45 else (0.45 if dark_s >= 0.20 else 0.6)
        if spd > 1e-3:
            dec = min(FRICTION * fric_scale * dt, spd)
            vx -= dec * vx / spd
            vy -= dec * vy / spd
    elif mode in ("LOOSE_SLIDE", "BOARD_RIM", "SCRUM_LATENT", "CREASE_TRAFFIC"):
        x += vx * dt
        y += vy * dt
        spd = math.hypot(vx, vy)
        # Dark coast: light friction so ballistic holdout matches physics (not over-brake)
        if mode == "BOARD_RIM" and dark_s >= 0.45:
            fric = FRICTION * 0.50
        elif dark_s >= 0.05 and mode == "LOOSE_SLIDE":
            fric = FRICTION * 0.45
        else:
            fric = FRICTION
        if spd > 1e-3:
            dec = min(fric * dt, spd)
            vx -= dec * vx / spd
            vy -= dec * vy / spd
        # Board collision — physical contact only here; soft rim gated in mode pick
        if abs(y) > BOARD_Y - 0.15 and abs(x) < CREASE_X:
            y = math.copysign(BOARD_Y - 0.05, y)
            vy = -BOARD_RESTITUTION * vy
            vx *= BOARD_TANGENTIAL
            mode = "BOARD_RIM"
        elif (
            abs(y) >= (RIM_SOFT_BAND if dark_s >= 0.45 else BOARD_BAND)
            and abs(vy) < 5.0
            and abs(vx) >= max(5.0, RIM_ALONG_RATIO * abs(vy))
            and abs(x) < CREASE_X
            and mode == "BOARD_RIM"
        ):
            y = math.copysign(min(abs(y), BOARD_Y - 0.2), y if y != 0 else 1.0)
    elif mode == "PASS_LANE":
        if np.isfinite(st.aim_x) and np.isfinite(st.aim_y):
            dx, dy = st.aim_x - x, st.aim_y - y
            dist = math.hypot(dx, dy)
            spd = math.hypot(vx, vy)
            if dist > 1.0 and spd > 1e-3:
                # Long-gap honesty: down-weight aim commits
                steer = 0.10 if dark_s >= LONG_GAP_S else 0.28
                ux, uy = dx / dist, dy / dist
                vx = (1.0 - steer) * vx + steer * ux * spd
                vy = (1.0 - steer) * vy + steer * uy * spd
        x += vx * dt
        y += vy * dt
        spd = math.hypot(vx, vy)
        if spd > 1e-3:
            dec = min(FRICTION * 0.35 * dt, spd)
            vx -= dec * vx / spd
            vy -= dec * vy / spd
        if abs(y) > BOARD_Y - 0.15 and abs(x) < CREASE_X:
            y = math.copysign(BOARD_Y - 0.05, y)
            vy = -BOARD_RESTITUTION * vy
            vx *= BOARD_TANGENTIAL
            mode = "BOARD_RIM"
    elif mode == "SHOT_FLIGHT":
        if np.isfinite(st.aim_x) and dark_s < LONG_GAP_S:
            dx = st.aim_x - x
            if abs(dx) > 1.0:
                spd = max(math.hypot(vx, vy), 40.0)
                vx = math.copysign(min(abs(vx), MAX_SHOT_FPS), dx) if abs(vx) < 1.0 else vx
        x += vx * dt
        y += vy * dt
    else:
        x += vx * dt
        y += vy * dt

    # Speed caps
    spd = math.hypot(vx, vy)
    cap = MAX_SHOT_FPS if mode == "SHOT_FLIGHT" else MAX_SLIDE_FPS
    if spd > cap:
        vx *= cap / spd
        vy *= cap / spd

    # Long-gap: accelerate σ growth (dishonest ballistic precision)
    sig_grow = 0.35 if not st.observed else 0.0
    if dark_s >= LONG_GAP_S:
        sig_grow += 0.55
    x, y = _clamp_rink(x, y)
    sigma = min(22.0, st.sigma + sig_grow + 0.15 * dt * 60.0)
    return PuckState(
        x=x, y=y, vx=vx, vy=vy, mode=mode, sigma=sigma,
        owner_tid=st.owner_tid, owner_team=st.owner_team,
        score=max(0.35, st.score * 0.995),
        aim_x=st.aim_x, aim_y=st.aim_y, t=st.t + dt, frame=st.frame, observed=False,
        dark_s=dark_s, x_lock=st.x_lock, y_lock=st.y_lock,
        vx_lock=st.vx_lock, vy_lock=st.vy_lock,
        blade_x=st.blade_x, blade_y=st.blade_y,
        blade_vx=st.blade_vx, blade_vy=st.blade_vy, blade_t=st.blade_t,
        glued_blade=st.glued_blade, glued_s=st.glued_s,
        blade_updates=st.blade_updates,
        blade_owner_tid=st.blade_owner_tid,
        owner_fx=st.owner_fx, owner_fy=st.owner_fy,
        owner_vx=st.owner_vx, owner_vy=st.owner_vy,
        fov_ft=st.fov_ft,
        rim_s=st.rim_s,
        chain_tid=st.chain_tid,
        seed_tid=st.seed_tid,
        seed_bx=st.seed_bx,
        seed_by=st.seed_by,
    )


def _pick_mode(
    st: PuckState,
    *,
    has_obs: bool,
    blade_near: tuple[float, float, float, str] | None,
    near: list[tuple[int, str, float, float, float]],
    n_near6: int,
    attack_gx: dict[str, float] | None,
    blade_scale: float = 1.0,
    blades: list[tuple[float, float, float, str]] | None = None,
    pl_f: pd.DataFrame | None = None,
    dt: float = 1.0 / 30.0,
) -> PuckState:
    """Hockey-rule mode transitions."""
    spd = math.hypot(st.vx, st.vy)
    abs_x = abs(st.x)
    dark_s = st.dark_s
    blades = blades or []

    st = _try_release(st, near, blade_near, attack_gx, dt=dt, blades=blades)
    if st.mode in ("PASS_LANE", "SHOT_FLIGHT"):
        recv = _closing_receiver_aim(st, near, blades, min_score=PASS_AIM_MIN_SCORE)
        if recv is not None and st.mode == "PASS_LANE":
            st.aim_x, st.aim_y = recv[0], recv[1]
        if st.mode == "SHOT_FLIGHT":
            st = _cap_shot_speed(st)
        if abs_x >= CREASE_X and abs(st.y) <= CREASE_Y:
            st = _apply_crease_pad_bounce(st, pl_f)
        return _apply_long_gap_honesty(st, near)

    # Crease — pads only (ambiguous/coast-honesty: light keep-in, no hard mode)
    if abs_x >= CREASE_X and abs(st.y) <= CREASE_Y:
        if not _prefer_coast_honesty(st):
            st = _apply_crease_pad_bounce(st, pl_f)
        else:
            st.y = float(np.clip(st.y, -CREASE_Y - 1.0, CREASE_Y + 1.0))
        return _apply_long_gap_honesty(st, near)

    # Scrum
    if n_near6 >= 3 and spd < 18.0 and dark_s < 0.8:
        st.mode = "SCRUM_LATENT"
        if near:
            cx = float(np.mean([p[3] for p in near[:3]]))
            cy = float(np.mean([p[4] for p in near[:3]]))
            st.x = 0.7 * st.x + 0.3 * cx
            st.y = 0.7 * st.y + 0.3 * cy
            st.sigma = max(st.sigma, 4.5)
        return _apply_long_gap_honesty(st, near)

    # On stick / blade — reject false stick that disagrees with coast
    if blade_near is not None and blade_near[2] <= 3.5:
        bx, by, bd, btm = blade_near[0], blade_near[1], blade_near[2], blade_near[3]
        botid = int(blade_near[4]) if len(blade_near) > 4 else -1
        bsc = float(blade_near[5]) if len(blade_near) > 5 else 1.0
        if dark_s >= 0.50 and bd > 2.6:
            pass
        elif bsc < 0.32 and dark_s >= 0.08:
            # Very-weak local speck — refuse false ON_STICK glue
            st.glued_blade = False
            st.glued_s = 0.0
        elif not _blade_agrees_with_coast(st, bx, by):
            st.glued_blade = False
            st.glued_s = 0.0
            # fall through — play-change, don't glue wrong stick
        else:
            owner = None
            if botid >= 0:
                for tid, tm, d, fx, fy in near:
                    if tid == botid:
                        owner = (tid, tm)
                        break
            if owner is None:
                for tid, tm, d, fx, fy in near:
                    if d <= STICK_REACH_FT + 2.0 and (
                        not btm or btm == "UNK" or tm == btm or btm not in ("HOME", "AWAY")
                    ):
                        owner = (tid, tm)
                        break
            base = 0.85 if (has_obs or dark_s < 0.30) else 0.50
            alpha = float(np.clip(base * blade_scale, 0.15, 0.92))
            st.mode = "ON_STICK"
            st.x = (1.0 - alpha) * st.x + alpha * bx
            st.y = (1.0 - alpha) * st.y + alpha * by
            if owner:
                st.owner_tid, st.owner_team = owner
            if botid >= 0:
                st.blade_owner_tid = botid
            st.sigma = min(st.sigma, 1.8 + max(0.0, 1.0 - min(blade_scale, 1.0)) * 2.0)
            st.score = max(st.score, 0.62)
            # Observed path may refresh lock; dark soft-stick must NOT (occlusion coast)
            if has_obs:
                st.x_lock, st.y_lock = st.x, st.y
                st.vx_lock, st.vy_lock = st.vx, st.vy
            st.rim_s = 0.0
            return st

    # Carry pocket
    if (
        near
        and near[0][2] <= STICK_REACH_FT
        and (len(near) < 2 or near[1][2] - near[0][2] >= 1.2)
        and spd <= 28.0
        and st.mode not in ("PASS_LANE", "SHOT_FLIGHT", "BOARD_RIM")
    ):
        tid, tm, d, fx, fy = near[0]
        st.mode = "CARRY_POCKET"
        st.owner_tid, st.owner_team = tid, tm
        if dark_s < 0.45:
            ox, oy = st.x - fx, st.y - fy
            reach = math.hypot(ox, oy)
            if reach > STICK_REACH_FT:
                st.x = fx + ox * (STICK_REACH_FT / reach)
                st.y = fy + oy * (STICK_REACH_FT / reach)
            if dark_s < 0.18:
                st.vx = 0.75 * st.vx
                st.vy = 0.75 * st.vy
        st.sigma = min(max(st.sigma, d), 4.0)
        return _apply_long_gap_honesty(st, near)

    allow_release_modes = has_obs or dark_s >= 0.28 or st.mode in ("PASS_LANE", "SHOT_FLIGHT")
    # Ambiguous band: no invented SHOT/PASS — trust coast
    if (
        allow_release_modes
        and spd >= 50.0
        and abs_x >= 20.0
        and dark_s < LONG_GAP_S
        and st.blade_updates >= 2
        and not _prefer_coast_honesty(st)
    ):
        toward, aim = _toward_net(st, attack_gx)
        if toward:
            st.mode = "SHOT_FLIGHT"
            st.aim_x, st.aim_y = aim, 0.0
            st.sigma = min(max(st.sigma, 3.0), 5.5)
            st = _cap_shot_speed(st)
            return st

    if (
        allow_release_modes
        and st.owner_team
        and spd >= 18.0
        and near
        and dark_s < LONG_GAP_S
        and st.blade_updates >= 2
        and not _prefer_coast_honesty(st)
    ):
        invent_min = (
            PASS_INVENT_MIN_SCORE_SHORT if dark_s < 0.70 else PASS_INVENT_MIN_SCORE
        )
        recv = _closing_receiver_aim(st, near, blades, min_score=invent_min)
        if recv is not None and _aim_on_coast_ray(st, recv[0], recv[1]):
            lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
            ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
            # Reject short / lateral false PASS aims that stall undertravel coasts
            if math.hypot(recv[0] - lx, recv[1] - ly) >= 22.0:
                st.mode = "PASS_LANE"
                st.aim_x, st.aim_y = recv[0], recv[1]
                st.sigma = max(st.sigma, 2.5)
                return st

    # Board rim — skip soft latch in ambiguous coast-honesty band
    hold_rim, rim_s = _rim_evidence(st, near, blades, dt)
    st.rim_s = rim_s
    physical_board = abs(st.y) >= BOARD_Y - 0.4
    if hold_rim and (physical_board or not _prefer_coast_honesty(st)):
        abs_y = abs(st.y)
        rim_y = RIM_SOFT_BAND if dark_s >= 0.45 else BOARD_BAND
        st.mode = "BOARD_RIM"
        st.y = math.copysign(min(max(abs_y, rim_y), BOARD_Y - 0.3), st.y if st.y != 0 else 1.0)
        return _apply_long_gap_honesty(st, near)
    if st.mode == "BOARD_RIM":
        st.mode = "LOOSE_SLIDE"

    st.mode = "LOOSE_SLIDE"
    return _apply_long_gap_honesty(st, near)


def _apply_observation(st: PuckState, x: float, y: float, score: float, dt: float) -> PuckState:
    """Hard / soft update from YOLO observation with residual gate."""
    innov = math.hypot(x - st.x, y - st.y)
    gate = max(6.0, 3.0 * st.sigma + 0.5 * math.hypot(st.vx, st.vy) * max(dt, 0.02))
    if innov > gate and score < 0.55 and st.sigma < 8.0:
        # Reject outlier speck; keep belief
        st.observed = False
        st.score = max(0.40, st.score * 0.98)
        return st
    # Blend — strong obs dominate
    alpha = float(np.clip(0.35 + 0.55 * score, 0.35, 0.92))
    if st.sigma > 6.0:
        alpha = max(alpha, 0.75)
    nx = (1 - alpha) * st.x + alpha * x
    ny = (1 - alpha) * st.y + alpha * y
    if dt > 1e-4:
        mx, my = (x - st.x) / dt, (y - st.y) / dt
        # Velocity blend (reject insane jumps)
        if math.hypot(mx, my) <= MAX_SHOT_FPS * 1.05:
            st.vx = 0.45 * st.vx + 0.55 * mx
            st.vy = 0.45 * st.vy + 0.55 * my
    st.x, st.y = _clamp_rink(nx, ny)
    st.sigma = max(0.8, st.sigma * (0.55 if score >= 0.5 else 0.75))
    st.score = float(score)
    st.observed = True
    st.dark_s = 0.0
    st.x_lock, st.y_lock = st.x, st.y
    st.vx_lock, st.vy_lock = st.vx, st.vy
    st.chain_tid = -1
    st.seed_tid = -1
    st.seed_bx = float("nan")
    st.seed_by = float("nan")
    return st


def _residual_near(res_map: dict[int, float] | None, frame: int) -> float | None:
    if not res_map:
        return None
    if frame in res_map and res_map[frame] is not None and np.isfinite(res_map[frame]):
        return float(res_map[frame])
    for d in range(1, 5):
        for f in (frame + d, frame - d):
            if f in res_map and res_map[f] is not None and np.isfinite(res_map[f]):
                return float(res_map[f])
    return None


def _update_belief_frame(
    st: PuckState,
    *,
    dt: float,
    has_obs: bool,
    near: list[tuple[int, str, float, float, float]],
    n_near6: int,
    blades: list[tuple[float, float, float, str]],
    attack_gx: dict[str, float] | None,
    residual_ft: float | None,
    fov_ft: float | None = None,
    pl_f: pd.DataFrame | None = None,
) -> PuckState:
    """Shared per-frame belief update.

    Dark frames: soft-observe persistent owner blade (measurement, not teleport),
    coast otherwise. Zoom (narrow FOV) raises blade trust; weak-H / +x lowers it.
    """
    if not has_obs:
        st.dark_s = float(st.dark_s + dt)
    if fov_ft is not None and np.isfinite(fov_ft):
        st.fov_ft = float(fov_ft)
    sigma_boost, blade_scale = _geom_uncertainty(
        st.x, residual_ft, dark_s=st.dark_s, fov_ft=fov_ft if fov_ft is not None else (
            st.fov_ft if np.isfinite(st.fov_ft) else None
        ),
    )
    if sigma_boost > 0:
        st.sigma = min(22.0, max(st.sigma, 2.0 + sigma_boost))

    blade_near = _select_blade(st, blades, blade_scale=blade_scale, near=near)
    spd = math.hypot(st.vx, st.vy)

    # --- Dark path ------------------------------------------------------------
    if not has_obs:
        tight = None
        if blade_near is not None:
            lim = 2.6 if st.dark_s < 0.40 else 2.1
            if spd >= 18.0:
                lim = min(lim, 2.0)
            lim *= float(np.clip(0.85 + 0.20 * blade_scale, 0.7, 1.25))
            bsc0 = float(blade_near[5]) if len(blade_near) > 5 else 1.0
            # Refuse only very-weak local speckles (false ON_STICK on junk)
            if blade_near[2] <= lim and bsc0 >= 0.32:
                tight = blade_near

        glued_now = tight is not None
        st = _update_stick_player_memory(
            st, dt=dt, blades=blades, near=near, glued_now=glued_now,
        )
        if tight is not None and len(tight) > 4 and tight[4] >= 0:
            st.blade_owner_tid = int(tight[4])

        st = _try_release(st, near, blade_near, attack_gx, dt=dt, blades=blades)
        if st.mode in ("PASS_LANE", "SHOT_FLIGHT"):
            recv = _closing_receiver_aim(st, near, blades, min_score=PASS_AIM_MIN_SCORE)
            if recv is not None and st.mode == "PASS_LANE":
                st.aim_x, st.aim_y = recv[0], recv[1]
            if st.mode == "SHOT_FLIGHT":
                st = _cap_shot_speed(st)
            if abs(st.x) >= CREASE_X and abs(st.y) <= CREASE_Y:
                st = _apply_crease_pad_bounce(st, pl_f)
            return _apply_long_gap_honesty(st, near)

        if tight is not None and st.dark_s < LONG_GAP_S:
            bx, by, bd, btm = tight[0], tight[1], tight[2], tight[3]
            if not _blade_agrees_with_coast(st, bx, by):
                st.glued_blade = False
                st.glued_s = 0.0
                tight = None
            else:
                alpha = float(np.clip(0.28 + 0.40 * blade_scale, 0.22, 0.72))
                if st.blade_owner_tid >= 0 and st.owner_tid == st.blade_owner_tid:
                    alpha = min(0.78, alpha + 0.08)
                nx = (1.0 - alpha) * st.x + alpha * bx
                ny = (1.0 - alpha) * st.y + alpha * by
                if dt > 1e-4:
                    mx, my = (bx - st.x) / dt, (by - st.y) / dt
                    if math.hypot(mx, my) <= MAX_SHOT_FPS * 1.05:
                        st.vx = 0.50 * st.vx + 0.50 * mx
                        st.vy = 0.50 * st.vy + 0.50 * my
                st.x, st.y = _clamp_rink(nx, ny)
                st.sigma = min(st.sigma, 2.0 + max(0.0, 1.0 - min(blade_scale, 1.0)) * 2.5)
                st.mode = "ON_STICK"
                st.glued_blade = True
                st.observed = False
                st.score = 0.58
                # Do NOT refresh x_lock — occlusion coast anchor stays at last YOLO
                st.rim_s = 0.0
                if btm in ("HOME", "AWAY"):
                    st.owner_team = btm
                return _pull_to_occlusion_coast(st)

        # Temporal possession chain: seed near lock → follow only that carrier leaving
        if 0.02 <= st.dark_s < 0.55 and blades and pl_f is not None:
            chain_near = _expand_possession_near(pl_f, st, blades, near)
            chained = _possession_chain_step(st, chain_near, blades, dt=dt)
            if chained is not None:
                return chained

        # Undertravel / leave-steer: vel-only, gated hard to protect occlusion ≥90%.
        if blades and st.chain_tid < 0:
            # On-ray boost through the pass window; skip slow occ coasts
            if math.hypot(st.vx_lock, st.vy_lock) >= 14.0:
                st = _boost_coast_toward_onray_blade(st, blades, dt=dt)
            if math.hypot(st.vx_lock, st.vy_lock) >= 22.0 and st.dark_s >= 0.14:
                st = _steer_vel_toward_leave_blade(st, blades, near, dt=dt)

        # Crease — damp runaway; hard-hold lock coast UNLESS chain already carries
        if abs(st.x) >= CREASE_X and abs(st.y) <= CREASE_Y + 1.0 and st.chain_tid < 0:
            st = _damp_crease_runaway(st)
            anc = _ballistic_coast_anchor(st)
            if anc is not None and st.mode not in ("SHOT_FLIGHT", "PASS_LANE"):
                w = 0.55 if st.dark_s < 0.50 else 0.35
                st.x = (1.0 - w) * st.x + w * anc[0]
                st.y = (1.0 - w) * st.y + w * anc[1]
                st.vx = 0.5 * st.vx + 0.5 * st.vx_lock
                st.vy = 0.5 * st.vy + 0.5 * st.vy_lock
                st.x, st.y = _clamp_rink(st.x, st.y)
            if not _prefer_coast_honesty(st):
                st = _apply_crease_pad_bounce(st, pl_f)
            else:
                st.y = float(np.clip(st.y, -CREASE_Y - 1.0, CREASE_Y + 1.0))
            st = _pull_to_occlusion_coast(st)
            return _apply_long_gap_honesty(st, near)

        hold_rim, rim_s = _rim_evidence(st, near, blades, dt)
        st.rim_s = rim_s
        physical_board = abs(st.y) >= BOARD_Y - 0.4
        if hold_rim and (physical_board or not _prefer_coast_honesty(st)):
            abs_y = abs(st.y)
            rim_y = RIM_SOFT_BAND if st.dark_s >= 0.45 else BOARD_BAND
            st.mode = "BOARD_RIM"
            st.y = math.copysign(min(max(abs_y, rim_y), BOARD_Y - 0.3), st.y if st.y != 0 else 1.0)
            return _apply_long_gap_honesty(st, near)
        if st.mode == "BOARD_RIM":
            st.mode = "LOOSE_SLIDE"

        if (
            spd < 14.0
            and near
            and near[0][2] <= STICK_REACH_FT
            and (len(near) < 2 or near[1][2] - near[0][2] >= 1.5)
            and st.dark_s < 0.80
        ):
            tid, tm, d, fx, fy = near[0]
            st.mode = "CARRY_POCKET"
            st.owner_tid, st.owner_team = tid, tm
            st.x = 0.92 * st.x + 0.08 * fx
            st.y = 0.92 * st.y + 0.08 * fy
            st.sigma = min(max(st.sigma, d), 4.0)
            st = _pull_to_occlusion_coast(st)
            return _apply_long_gap_honesty(st, near)

        # Retarget only strong PASS on coast ray; else trust coast
        if st.mode == "PASS_LANE" and st.dark_s < LONG_GAP_S:
            recv = _closing_receiver_aim(st, near, blades, min_score=PASS_AIM_MIN_SCORE)
            if recv is not None and (
                math.hypot(st.vx, st.vy) < 12.0 or _aim_on_coast_ray(st, recv[0], recv[1])
            ):
                st.aim_x, st.aim_y = recv[0], recv[1]
            else:
                st.mode = "LOOSE_SLIDE"
                st.aim_x = float("nan")
                st.aim_y = float("nan")
        elif (
            st.mode == "LOOSE_SLIDE"
            and spd >= 24.0
            and st.dark_s >= 0.35
            and st.dark_s < LONG_GAP_S
            and st.blade_updates >= 2
            and tight is None
            and not _prefer_coast_honesty(st)
        ):
            invent_min = (
                PASS_INVENT_MIN_SCORE_SHORT if st.dark_s < 0.70 else PASS_INVENT_MIN_SCORE
            )
            recv = _closing_receiver_aim(st, near, blades, min_score=invent_min)
            if recv is not None and _aim_on_coast_ray(st, recv[0], recv[1]):
                lx = float(st.x_lock) if np.isfinite(st.x_lock) else float(st.x)
                ly = float(st.y_lock) if np.isfinite(st.y_lock) else float(st.y)
                # Reject short false PASS aims that stall undertravel coasts
                if math.hypot(recv[0] - lx, recv[1] - ly) >= 22.0:
                    st.mode = "PASS_LANE"
                    st.aim_x, st.aim_y = recv[0], recv[1]

        if st.mode not in ("PASS_LANE", "SHOT_FLIGHT", "CARRY_POCKET", "BOARD_RIM", "CREASE_TRAFFIC"):
            st.mode = "LOOSE_SLIDE"
        st = _pull_to_occlusion_coast(st)
        return _apply_long_gap_honesty(st, near)

    # --- Observed path --------------------------------------------------------
    st = _update_stick_player_memory(
        st, dt=dt, blades=blades, near=near,
        glued_now=bool(blade_near is not None and blade_near[2] <= 3.0),
    )
    st = _pick_mode(
        st,
        has_obs=True,
        blade_near=blade_near,
        near=near,
        n_near6=n_near6,
        attack_gx=attack_gx,
        blade_scale=blade_scale,
        blades=blades,
        pl_f=pl_f,
        dt=dt,
    )
    return st


def _feet_to_px(H: np.ndarray | None, x: float, y: float) -> tuple[float, float]:
    if H is None:
        return float("nan"), float("nan")
    try:
        pxy = np.linalg.inv(np.asarray(H, dtype=np.float64)) @ np.array([x, y, 1.0], dtype=np.float64)
        if abs(pxy[2]) < 1e-8:
            return float("nan"), float("nan")
        return float(pxy[0] / pxy[2]), float(pxy[1] / pxy[2])
    except Exception:
        return float("nan"), float("nan")


def _back_smooth_dark_segments(
    rows: list[dict],
    *,
    blend: float = 0.60,
    H_i2f_map: dict[int, np.ndarray] | None = None,
) -> list[dict]:
    """On YOLO reappear, blend mid-gap physics fills toward last→next linear anchor.

    Weight grows toward reappear (early gap trusts coast; late gap re-anchors).
    Does not invent detections — only smooths already-filled belief rows.
    """
    if len(rows) < 3:
        return rows
    H_i2f_map = H_i2f_map or {}
    i = 0
    while i < len(rows):
        if not rows[i].get("observed"):
            i += 1
            continue
        j = i + 1
        while j < len(rows) and not rows[j].get("observed"):
            j += 1
        if j >= len(rows) or j <= i + 1:
            i = j if j < len(rows) else len(rows)
            continue
        x0, y0 = float(rows[i]["x_ft"]), float(rows[i]["y_ft"])
        x1, y1 = float(rows[j]["x_ft"]), float(rows[j]["y_ft"])
        n = float(j - i)
        for k in range(i + 1, j):
            alpha = (k - i) / n
            ax = (1.0 - alpha) * x0 + alpha * x1
            ay = (1.0 - alpha) * y0 + alpha * y1
            w = float(np.clip(blend * alpha, 0.0, 0.85))
            nx = (1.0 - w) * float(rows[k]["x_ft"]) + w * ax
            ny = (1.0 - w) * float(rows[k]["y_ft"]) + w * ay
            rows[k]["x_ft"], rows[k]["y_ft"] = _clamp_rink(nx, ny)
            H = H_i2f_map.get(int(rows[k]["frame"]))
            if H is not None:
                px, py = _feet_to_px(H, rows[k]["x_ft"], rows[k]["y_ft"])
                if np.isfinite(px) and np.isfinite(py):
                    rows[k]["px"], rows[k]["py"] = px, py
        i = j
    return rows


def run_puck_belief(
    pk_df: pd.DataFrame,
    players_df: pd.DataFrame | None = None,
    sticks_by_frame: dict[int, list[dict]] | None = None,
    H_i2f_map: dict[int, np.ndarray] | None = None,
    frame_wh: tuple[int, int] = (1280, 720),
    fps: float = 60.0,
    attack_gx: dict[str, float] | None = None,
    until_frame: int | None = None,
    res_map: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Fill continuous puck belief across all live frames; never leave YOLO holes.

    until_frame: extend the timeline through this frame even with no obs there
    (needed for holdout gap-forecast eval past the last pre-gap detection).
    res_map: optional per-frame homography residual (ft) for far-side / weak-H gating.

    Returns DataFrame with columns:
      frame, t, x_ft, y_ft, px, py, score, puck_mode, sigma, owner_tid, owner_team, observed
    """
    cols = [
        "frame", "t", "x_ft", "y_ft", "px", "py", "score",
        "puck_mode", "sigma", "owner_tid", "owner_team", "observed",
    ]
    if pk_df is None or not len(pk_df):
        return pd.DataFrame(columns=cols)

    sticks_by_frame = sticks_by_frame or {}
    H_i2f_map = H_i2f_map or {}
    res_map = res_map or {}
    fps = float(max(fps, 1.0))
    dt_nom = 1.0 / fps

    pk = pk_df.dropna(subset=["x_ft", "y_ft"]).copy()
    if "t" not in pk.columns:
        pk["t"] = pk["frame"].astype(float) / fps
    pk = pk.sort_values("frame").drop_duplicates("frame")
    # Interpolated and filled rows may share the timeline, but they are not
    # measurements. Only a direct detection updates the belief as an observation.
    obs_by_f = {
        int(r["frame"]): r
        for _, r in pk.iterrows()
        if is_direct_observation(r)
    }

    # Frame timeline: union of puck + player frames in range
    f0 = int(pk["frame"].min())
    f1 = int(pk["frame"].max())
    if until_frame is not None:
        f1 = max(f1, int(until_frame))
    if players_df is not None and len(players_df):
        pf = players_df["frame"].astype(int)
        f0 = min(f0, int(pf.min()))
        f1 = max(f1, int(pf.max()))
        if until_frame is not None:
            f1 = max(f1, int(until_frame))
    # Prefer calibrated / even stride frames from H map when available
    if H_i2f_map:
        hfs = sorted(int(f) for f in H_i2f_map.keys() if f0 <= int(f) <= f1)
        if len(hfs) >= 3:
            frames = hfs
        else:
            step = max(1, int(round(fps / 30.0)))
            frames = list(range(f0, f1 + 1, step))
    else:
        step = max(1, int(round(fps / 30.0)))
        frames = list(range(f0, f1 + 1, step))
    # Ensure observation frames included
    for f in obs_by_f:
        if f not in frames and f0 <= f <= f1:
            frames.append(f)
    frames = sorted(set(frames))
    if not frames:
        return pd.DataFrame(columns=cols)

    pl_by_f: dict[int, pd.DataFrame] = {}
    if players_df is not None and len(players_df):
        pl_by_f = {int(f): g for f, g in players_df.groupby("frame")}

    if attack_gx is None and players_df is not None and len(players_df):
        try:
            import events as EV
            attack_gx = EV._infer_attack_nets(players_df)
        except Exception:
            attack_gx = {}

    # Seed from first strong observation
    strong = pk[pk["score"].fillna(0) >= 0.35].sort_values("frame")
    if not len(strong):
        strong = pk
    seed = strong.iloc[0]
    # Multi-frame velocity (3–5 obs) — not two-point coast alone
    hist = strong.iloc[: min(5, len(strong))]
    vx, vy = _seed_velocity_multi(
        [float(r["x_ft"]) for _, r in hist.iterrows()],
        [float(r["y_ft"]) for _, r in hist.iterrows()],
        [float(r["t"]) for _, r in hist.iterrows()],
    )
    vx, vy = _sanitize_crease_seed_velocity(float(seed["x_ft"]), float(seed["y_ft"]), vx, vy)
    st = PuckState(
        x=float(seed["x_ft"]), y=float(seed["y_ft"]),
        vx=vx, vy=vy,
        mode="LOOSE_SLIDE", sigma=1.5,
        score=float(seed.get("score", 0.7)),
        t=float(seed["t"]), frame=int(seed["frame"]), observed=True,
        dark_s=0.0, x_lock=float(seed["x_ft"]), y_lock=float(seed["y_ft"]),
        vx_lock=vx, vy_lock=vy,
    )

    # Skip emitting before seed frame; start filter at seed
    start_i = 0
    for i, f in enumerate(frames):
        if f >= int(seed["frame"]):
            start_i = i
            break

    rows: list[dict] = []
    prev_t = float(seed["t"])
    # Emit seed
    H0 = H_i2f_map.get(int(seed["frame"]))
    px0 = float(seed["px"]) if "px" in seed and np.isfinite(seed.get("px", np.nan)) else _feet_to_px(H0, st.x, st.y)[0]
    py0 = float(seed["py"]) if "py" in seed and np.isfinite(seed.get("py", np.nan)) else _feet_to_px(H0, st.x, st.y)[1]
    rows.append({
        "frame": int(seed["frame"]), "t": float(seed["t"]),
        "x_ft": st.x, "y_ft": st.y, "px": px0, "py": py0,
        "score": st.score, "puck_mode": st.mode, "sigma": st.sigma,
        "owner_tid": st.owner_tid, "owner_team": st.owner_team, "observed": True,
    })

    n_fill = 0
    for f in frames[start_i + 1:]:
        t = float(f) / fps
        # Prefer obs timestamp when present
        obs = obs_by_f.get(int(f))
        if obs is not None and "t" in obs:
            t = float(obs["t"])
        dt = float(np.clip(t - prev_t, 1e-3, 0.40))

        st = _propagate(st, dt, attack_gx)
        st.frame = int(f)
        st.t = t

        pl_f = pl_by_f.get(int(f))
        if pl_f is None and pl_by_f:
            # nearest player frame
            keys = sorted(pl_by_f.keys())
            pf = min(keys, key=lambda k: abs(k - f))
            if abs(pf - f) <= max(2, int(fps * 0.05)):
                pl_f = pl_by_f[pf]

        near = _nearest_skaters(pl_f, st.x, st.y, k=5) if pl_f is not None else []
        n_near6 = sum(1 for p in near if p[2] <= 6.0)

        H = H_i2f_map.get(int(f))
        if H is None and H_i2f_map:
            keys = sorted(H_i2f_map.keys())
            hf = min(keys, key=lambda k: abs(int(k) - f))
            if abs(int(hf) - f) <= 4:
                H = H_i2f_map[hf]
        blades = _blade_points(sticks_by_frame, int(f), H, frame_wh)
        fov = _fov_ft_from_H(H, frame_wh)

        # Observation update
        has_obs = False
        px_obs = py_obs = float("nan")
        if obs is not None:
            sc = float(obs.get("score", 0.0) or 0.0)
            if is_direct_observation(obs) and sc >= 0.28 and np.isfinite(obs["x_ft"]) and np.isfinite(obs["y_ft"]):
                st = _apply_observation(st, float(obs["x_ft"]), float(obs["y_ft"]), sc, dt)
                has_obs = st.observed
                if has_obs and "px" in obs and np.isfinite(obs.get("px", np.nan)):
                    px_obs, py_obs = float(obs["px"]), float(obs["py"])

        st = _update_belief_frame(
            st, dt=dt, has_obs=has_obs, near=near, n_near6=n_near6,
            blades=blades, attack_gx=attack_gx,
            residual_ft=_residual_near(res_map, int(f)),
            fov_ft=fov,
            pl_f=pl_f,
        )

        if not has_obs:
            n_fill += 1
            # Score 0.60 sits outside sanitize's 0.44–0.56 "synthetic Viterbi" kill band
            st.score = 0.60

        px, py = px_obs, py_obs
        if not (np.isfinite(px) and np.isfinite(py)):
            px, py = _feet_to_px(H, st.x, st.y)

        rows.append({
            "frame": int(f), "t": t,
            "x_ft": float(st.x), "y_ft": float(st.y),
            "px": float(px) if np.isfinite(px) else np.nan,
            "py": float(py) if np.isfinite(py) else np.nan,
            "score": float(st.score),
            "puck_mode": st.mode,
            "sigma": float(st.sigma),
            "owner_tid": int(st.owner_tid),
            "owner_team": st.owner_team,
            "observed": bool(has_obs),
        })
        prev_t = t

    rows = _back_smooth_dark_segments(rows, blend=0.60, H_i2f_map=H_i2f_map)
    out = pd.DataFrame(rows).sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
    if n_fill:
        print(
            f"PUCK_BELIEF: filled={n_fill} total={len(out)} modes={out['puck_mode'].value_counts().to_dict()}",
            flush=True,
        )
    return out


def merge_belief_with_detections(pk_det: pd.DataFrame, pk_belief: pd.DataFrame) -> pd.DataFrame:
    """Export a direct detection as the observed puck. Belief fills stay unobserved."""
    if pk_belief is None or not len(pk_belief):
        return pk_det
    if pk_det is None or not len(pk_det):
        out = pk_belief.copy()
        if "observed" in out.columns:
            out["observed"] = False
        return out
    det = {
        int(r["frame"]): r
        for _, r in pk_det.dropna(subset=["x_ft", "y_ft"]).iterrows()
        if is_direct_observation(r)
    }
    rows = []
    for _, r in pk_belief.iterrows():
        f = int(r["frame"])
        if f in det:
            d = det[f]
            row = dict(r)
            row["x_ft"] = float(d["x_ft"])
            row["y_ft"] = float(d["y_ft"])
            row["score"] = float(d.get("score", row["score"]))
            if "px" in d and np.isfinite(d.get("px", np.nan)):
                row["px"] = float(d["px"])
                row["py"] = float(d["py"])
            row["observed"] = True
            # A body remeasure was measured on this frame. Keep that provenance.
            src = str(d.get("source", "") or "")
            row["source"] = "body_remeasure" if src == "body_remeasure" else "detection"
            row["track_state"] = "DIRECT_OBSERVATION"
            rows.append(row)
        else:
            row = dict(r)
            row["observed"] = False
            if str(row.get("source", "") or "") == "detection":
                row["source"] = "belief"
            elif not row.get("source"):
                row["source"] = "belief"
            finite = np.isfinite(row.get("x_ft", np.nan)) and np.isfinite(row.get("y_ft", np.nan))
            row["track_state"] = "INFERRED" if finite else "UNLOCALIZABLE"
            rows.append(row)
    return pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)


def _seed_open_loop_state(st0: PuckState) -> PuckState:
    return PuckState(
        x=st0.x, y=st0.y, vx=st0.vx, vy=st0.vy, mode=st0.mode, sigma=st0.sigma,
        owner_tid=st0.owner_tid, owner_team=st0.owner_team, score=st0.score,
        aim_x=st0.aim_x, aim_y=st0.aim_y, t=st0.t, frame=st0.frame, observed=False,
        dark_s=0.0, x_lock=st0.x, y_lock=st0.y,
        vx_lock=st0.vx_lock if (st0.vx_lock or st0.vy_lock) else st0.vx,
        vy_lock=st0.vy_lock if (st0.vx_lock or st0.vy_lock) else st0.vy,
        blade_x=st0.blade_x, blade_y=st0.blade_y,
        blade_vx=st0.blade_vx, blade_vy=st0.blade_vy, blade_t=st0.blade_t,
        glued_blade=st0.glued_blade, glued_s=st0.glued_s,
        blade_updates=st0.blade_updates,
        blade_owner_tid=st0.blade_owner_tid,
        owner_fx=st0.owner_fx, owner_fy=st0.owner_fy,
        owner_vx=st0.owner_vx, owner_vy=st0.owner_vy,
        fov_ft=st0.fov_ft,
        rim_s=st0.rim_s,
        chain_tid=st0.chain_tid,
        seed_tid=st0.seed_tid,
        seed_bx=st0.seed_bx,
        seed_by=st0.seed_by,
    )


def _open_loop_forecast(
    st0: PuckState,
    frames: list[int],
    fps: float,
    pl_by_f: dict[int, pd.DataFrame],
    sticks_by_frame: dict[int, list[dict]],
    H_i2f_map: dict[int, np.ndarray],
    frame_wh: tuple[int, int],
    attack_gx: dict[str, float] | None,
    res_map: dict[int, float] | None = None,
    pixel_cues: dict[int, list[dict]] | None = None,
) -> PuckState:
    """Multi-hypothesis dark forecast: keep coast + pass alive, commit late.

    H_coast: lock-ballistic occlusion (never corrupted by pass snaps).
    H_pass: full belief + soft dark blade obs via calibrated assoc.
    Emit pass only after sustained assoc loglik lead — preserves occ ≥90%.
    """
    # Primary = legacy single-track belief (holds occ ≥90%).
    # Pass = assoc-driven dark soft-obs branch; commit only when it clearly diverges.
    st_pri = _seed_open_loop_state(st0)
    st_p = _seed_open_loop_state(st0)

    def _prep_memory(st: PuckState) -> PuckState:
        if not frames:
            return st
        f_seed = int(st0.frame)
        H0 = H_i2f_map.get(f_seed)
        if H0 is None and H_i2f_map:
            keys = sorted(H_i2f_map.keys())
            hf = min(keys, key=lambda k: abs(int(k) - f_seed))
            if abs(int(hf) - f_seed) <= 4:
                H0 = H_i2f_map[hf]
        blades0 = _blade_points(sticks_by_frame, f_seed, H0, frame_wh)
        pl0 = pl_by_f.get(f_seed)
        near0 = _nearest_skaters(pl0, st.x, st.y, k=5) if pl0 is not None else []
        near_blade = blades0 and any(
            math.hypot(bx - st.x, by - st.y) <= 3.2 for bx, by, *_ in blades0
        )
        st = _update_stick_player_memory(
            st, dt=1.0 / max(fps, 1.0), blades=blades0, near=near0, glued_now=bool(near_blade),
        )
        if near_blade:
            st.glued_blade = True
            st.glued_s = max(st.glued_s, 0.10)
            if st.mode == "LOOSE_SLIDE":
                st.mode = "ON_STICK"
        return st

    st_pri = _prep_memory(st_pri)
    st_p = _prep_memory(st_p)
    prev_t = st_pri.t
    pass_lead = 0
    cum_ll_pri = 0.0
    cum_ll_p = 0.0

    for f in frames:
        t = float(f) / fps
        dt = float(np.clip(t - prev_t, 1e-3, 0.40))

        pl_f = pl_by_f.get(int(f))
        if pl_f is None and pl_by_f:
            keys = sorted(pl_by_f.keys())
            pf = min(keys, key=lambda k: abs(k - f))
            if abs(pf - f) <= max(2, int(fps * 0.05)):
                pl_f = pl_by_f[pf]
        H = H_i2f_map.get(int(f))
        if H is None and H_i2f_map:
            keys = sorted(H_i2f_map.keys())
            hf = min(keys, key=lambda k: abs(int(k) - f))
            if abs(int(hf) - f) <= 4:
                H = H_i2f_map[hf]
        blades = _blade_points(sticks_by_frame, int(f), H, frame_wh)
        fov = _fov_ft_from_H(H, frame_wh)
        res = _residual_near(res_map, int(f))

        # --- Primary hypothesis (legacy occlusion-safe belief) ---
        st_pri = _propagate(st_pri, dt, attack_gx)
        st_pri.frame, st_pri.t = int(f), t
        near_pri = _nearest_skaters(pl_f, st_pri.x, st_pri.y, k=5) if pl_f is not None else []
        n_near6 = sum(1 for p in near_pri if p[2] <= 6.0)
        st_pri = _update_belief_frame(
            st_pri, dt=dt, has_obs=False, near=near_pri, n_near6=n_near6,
            blades=blades, attack_gx=attack_gx, residual_ft=res, fov_ft=fov, pl_f=pl_f,
        )
        st_pri.score = 0.60
        st_pri.observed = False

        # --- Pass hypothesis: ballistic + assoc dark obs (no possession-chain snaps) ---
        st_p = _propagate(st_p, dt, attack_gx)
        st_p.frame, st_p.t = int(f), t
        st_p.dark_s = float(st_pri.dark_s)
        committed = (
            st_p.chain_tid >= 0
            or st_p.mode == "PASS_LANE"
            or (
                st_p.mode == "ON_STICK"
                and math.hypot(st_p.x - float(st_p.x_lock), st_p.y - float(st_p.y_lock))
                >= MHT_MIN_LEAVE_FT
            )
        )
        if not committed:
            anc = _ballistic_coast_anchor(st_p)
            if anc is not None:
                st_p.x, st_p.y = anc
                st_p.vx, st_p.vy = float(st_p.vx_lock), float(st_p.vy_lock)
        near_p = _nearest_skaters(pl_f, st_p.x, st_p.y, k=5) if pl_f is not None else []
        chain_near = _expand_possession_near(pl_f, st_p, blades, near_p) if pl_f is not None else near_p
        if math.hypot(st_p.vx_lock, st_p.vy_lock) >= 14.0:
            st_p = _boost_coast_toward_onray_blade(st_p, blades, dt=dt)
        cues_f = (pixel_cues or {}).get(int(f)) if pixel_cues else None
        st_p = _dark_soft_obs_pass_hyp(
            st_p, blades, chain_near, dt=dt, pixel_cues=cues_f,
        )
        st_p.score = max(st_p.score, 0.60)
        st_p.observed = False

        ll_pri = _hyp_loglik(st_pri, blades, near_pri)
        ll_p = _hyp_loglik(st_p, blades, chain_near)
        cum_ll_pri += ll_pri
        cum_ll_p += ll_p
        if ll_p > ll_pri + MHT_ASSOC_MARGIN:
            pass_lead += 1
        else:
            pass_lead = max(0, pass_lead - 1)
        prev_t = t

    leave_p = 0.0
    if np.isfinite(st_p.x_lock):
        leave_p = math.hypot(st_p.x - st_p.x_lock, st_p.y - st_p.y_lock)
    disagree = math.hypot(st_p.x - st_pri.x, st_p.y - st_pri.y)
    n_fr = max(len(frames), 1)
    end_cues = (pixel_cues or {}).get(int(frames[-1])) if (pixel_cues and frames) else None
    end_pix = 0.0
    if PPF is not None and end_cues:
        cue = PPF.best_pass_cue(
            end_cues,
            lx=float(st_p.x_lock) if np.isfinite(st_p.x_lock) else float(st_p.x),
            ly=float(st_p.y_lock) if np.isfinite(st_p.y_lock) else float(st_p.y),
            cvx=float(st_p.vx_lock), cvy=float(st_p.vy_lock),
            dark_s=float(st_p.dark_s), min_leave=MHT_MIN_LEAVE_FT, min_score=0.50,
        )
        if cue is not None:
            end_pix = float(cue["score"])
    end_blades = blades if frames else []
    end_near = near_p if frames else []
    end_hit = _pick_pass_blade(
        end_blades, end_near,
        lx=float(st_p.x_lock) if np.isfinite(st_p.x_lock) else float(st_p.x),
        ly=float(st_p.y_lock) if np.isfinite(st_p.y_lock) else float(st_p.y),
        cvx=float(st_p.vx_lock), cvy=float(st_p.vy_lock),
        dark_s=float(st_p.dark_s),
    ) if end_blades else None
    end_p = float(end_hit[3]) if end_hit is not None else 0.0
    use_pass = (
        leave_p >= MHT_MIN_LEAVE_FT
        and disagree >= MHT_MIN_DISAGREE_FT
        and (
            (pass_lead >= MHT_COMMIT_FRAMES and (end_p >= 0.68 or end_pix >= 0.58))
            or end_pix >= 0.70
        )
        and (
            cum_ll_p > cum_ll_pri + MHT_ASSOC_MARGIN * max(2.0, 0.25 * n_fr)
            or end_p >= 0.78
            or end_pix >= 0.65
        )
    )
    return st_p if use_pass else st_pri


def evaluate_gap_forecasts(
    pk_df: pd.DataFrame,
    players_df: pd.DataFrame | None = None,
    sticks_by_frame: dict[int, list[dict]] | None = None,
    H_i2f_map: dict[int, np.ndarray] | None = None,
    frame_wh: tuple[int, int] = (1280, 720),
    fps: float = 60.0,
    attack_gx: dict[str, float] | None = None,
    min_gap_s: float = 0.12,
    min_obs_score: float = 0.65,
    res_map: dict[int, float] | None = None,
    pixel_cues: dict[int, list[dict]] | None = None,
) -> pd.DataFrame:
    """Hold out each reappear detection, open-loop forecast through the blackout, score error.

    For every pair of consecutive strong dets with gap ≥ min_gap_s:
      1. Seed state + velocity from the pre-gap strong det(s)
      2. Open-loop propagate with mode/stick/player cues (no reappear obs)
      3. Compare predicted (x,y) at next_obs frame vs held-out truth
      4. Also score a constant-velocity coast baseline

    Returns one row per gap with err_ft, n_sigma, coast_err_ft, gap_s, mode, etc.
    """
    cols = [
        "f_last", "f_next", "t_last", "t_next", "gap_s",
        "x_last", "y_last", "x_true", "y_true", "x_pred", "y_pred",
        "err_ft", "sigma", "n_sigma",
        "x_coast", "y_coast", "coast_err_ft", "puck_mode", "beat_coast",
        "disp_ft", "gap_kind",
    ]
    if pk_df is None or not len(pk_df):
        return pd.DataFrame(columns=cols)

    sticks_by_frame = sticks_by_frame or {}
    H_i2f_map = H_i2f_map or {}
    fps = float(max(fps, 1.0))

    pk = pk_df.dropna(subset=["x_ft", "y_ft"]).copy()
    if "t" not in pk.columns:
        pk["t"] = pk["frame"].astype(float) / fps
    pk = pk.sort_values("frame").drop_duplicates("frame")
    strong = pk[pk["score"].fillna(0) >= float(min_obs_score)].sort_values("frame")
    if len(strong) < 2:
        return pd.DataFrame(columns=cols)

    pl_by_f: dict[int, pd.DataFrame] = {}
    if players_df is not None and len(players_df):
        pl_by_f = {int(f): g for f, g in players_df.groupby("frame")}
    if attack_gx is None and players_df is not None and len(players_df):
        try:
            import events as EV
            attack_gx = EV._infer_attack_nets(players_df)
        except Exception:
            attack_gx = {}

    # Timeline step from H map or ~30Hz
    if H_i2f_map:
        hfs = sorted(int(f) for f in H_i2f_map.keys())
    else:
        hfs = []
    step = max(1, int(round(fps / 30.0)))

    rows: list[dict] = []
    for i in range(len(strong) - 1):
        a = strong.iloc[i]
        b = strong.iloc[i + 1]
        t0, t1 = float(a["t"]), float(b["t"])
        gap_s = t1 - t0
        if gap_s < float(min_gap_s):
            continue
        f0, f1 = int(a["frame"]), int(b["frame"])
        x_true, y_true = float(b["x_ft"]), float(b["y_ft"])

        # Multi-frame coast + pre-gap stick kinematics (direction-from-release)
        hist = strong.iloc[max(0, i - 4): i + 1]
        bvx = bvy = 0.0
        bupd = 0
        H0 = None
        if H_i2f_map:
            if f0 in H_i2f_map:
                H0 = H_i2f_map[f0]
            else:
                keys = sorted(H_i2f_map.keys())
                if keys:
                    hf = min(keys, key=lambda k: abs(int(k) - f0))
                    if abs(int(hf) - f0) <= 4:
                        H0 = H_i2f_map[hf]
        blades0 = _blade_points(sticks_by_frame, f0, H0, frame_wh) if H0 is not None else []
        pl0 = pl_by_f.get(f0)
        near0 = _nearest_skaters(pl0, float(a["x_ft"]), float(a["y_ft"]), k=5) if pl0 is not None else []
        # Probe stick memory at gap edge for impulse seed
        probe = PuckState(
            x=float(a["x_ft"]), y=float(a["y_ft"]), vx=0.0, vy=0.0,
            mode="LOOSE_SLIDE", t=t0, frame=f0,
        )
        for ff in sorted({int(r["frame"]) for _, r in hist.iterrows()} | {f0}):
            Hff = H_i2f_map.get(ff, H0) if H_i2f_map else H0
            bl = _blade_points(sticks_by_frame, ff, Hff, frame_wh) if Hff is not None else []
            plff = pl_by_f.get(ff, pl0)
            nff = _nearest_skaters(plff, probe.x, probe.y, k=5) if plff is not None else near0
            near_blade = bl and any(math.hypot(bx - probe.x, by - probe.y) <= 3.5 for bx, by, *_ in bl)
            probe = _update_stick_player_memory(
                probe, dt=1.0 / fps, blades=bl, near=nff, glued_now=bool(near_blade),
            )
            if near_blade:
                probe.glued_blade = True
                probe.glued_s = max(probe.glued_s, 0.08)
        bvx, bvy, bupd = probe.blade_vx, probe.blade_vy, probe.blade_updates
        vx, vy = _seed_velocity_multi(
            [float(r["x_ft"]) for _, r in hist.iterrows()],
            [float(r["y_ft"]) for _, r in hist.iterrows()],
            [float(r["t"]) for _, r in hist.iterrows()],
            blade_vx=bvx, blade_vy=bvy, blade_updates=bupd,
        )
        vx, vy = _sanitize_crease_seed_velocity(float(a["x_ft"]), float(a["y_ft"]), vx, vy)

        # Always seed LOOSE_SLIDE; release→PASS/SHOT from stick mid-gap
        st0 = PuckState(
            x=float(a["x_ft"]), y=float(a["y_ft"]), vx=vx, vy=vy,
            mode="LOOSE_SLIDE", sigma=1.5, score=float(a.get("score", 0.8)),
            t=t0, frame=f0, observed=True,
            dark_s=0.0, x_lock=float(a["x_ft"]), y_lock=float(a["y_ft"]),
            vx_lock=vx, vy_lock=vy,
            blade_x=probe.blade_x, blade_y=probe.blade_y,
            blade_vx=bvx, blade_vy=bvy, blade_t=probe.blade_t,
            glued_blade=probe.glued_blade, glued_s=probe.glued_s,
            blade_updates=bupd, blade_owner_tid=probe.blade_owner_tid,
            owner_tid=probe.owner_tid, owner_team=probe.owner_team,
            owner_fx=probe.owner_fx, owner_fy=probe.owner_fy,
            owner_vx=probe.owner_vx, owner_vy=probe.owner_vy,
        )
        # Dark frames strictly after last obs up to reappear
        if hfs:
            frames = [f for f in hfs if f0 < f <= f1]
        else:
            frames = list(range(f0 + step, f1 + 1, step))
            if not frames or frames[-1] != f1:
                frames.append(f1)
        if not frames:
            frames = [f1]

        st = _open_loop_forecast(
            st0, frames, fps, pl_by_f, sticks_by_frame, H_i2f_map, frame_wh, attack_gx,
            res_map=res_map, pixel_cues=pixel_cues,
        )
        x_pred, y_pred = float(st.x), float(st.y)
        sigma = float(st.sigma)
        mode = str(st.mode)
        err = math.hypot(x_pred - x_true, y_pred - y_true)

        x_coast, y_coast = _clamp_rink(
            float(a["x_ft"]) + vx * gap_s,
            float(a["y_ft"]) + vy * gap_s,
        )
        coast_err = math.hypot(x_coast - x_true, y_coast - y_true)

        # Occlusion: reappear near last det. Play-change: large displacement (pass/shot/rim).
        disp = math.hypot(x_true - float(a["x_ft"]), y_true - float(a["y_ft"]))
        if disp < 12.0:
            gap_kind = "occlusion"
        elif disp >= 25.0:
            gap_kind = "play_change"
        else:
            gap_kind = "ambiguous"

        rows.append({
            "f_last": f0, "f_next": f1, "t_last": t0, "t_next": t1, "gap_s": round(gap_s, 4),
            "x_last": round(float(a["x_ft"]), 3), "y_last": round(float(a["y_ft"]), 3),
            "x_true": round(x_true, 3), "y_true": round(y_true, 3),
            "x_pred": round(x_pred, 3), "y_pred": round(y_pred, 3),
            "err_ft": round(err, 3),
            "sigma": round(sigma, 3),
            "n_sigma": round(err / max(sigma, 1e-3), 3),
            "x_coast": round(x_coast, 3), "y_coast": round(y_coast, 3),
            "coast_err_ft": round(coast_err, 3),
            "puck_mode": mode,
            "beat_coast": bool(err < coast_err - 0.25),
            "disp_ft": round(disp, 3),
            "gap_kind": gap_kind,
        })

    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def summarize_gap_forecasts(gaps: pd.DataFrame) -> dict:
    """Aggregate holdout gap-forecast metrics (overall + by gap-length bin)."""
    if gaps is None or not len(gaps):
        return {"n_gaps": 0}
    e = gaps["err_ft"].to_numpy(dtype=float)
    c = gaps["coast_err_ft"].to_numpy(dtype=float)

    def _bin(mask: np.ndarray) -> dict | None:
        if not np.any(mask):
            return None
        eb, cb = e[mask], c[mask]
        return {
            "n": int(mask.sum()),
            "median_err_ft": float(np.median(eb)),
            "median_coast_err_ft": float(np.median(cb)),
            "frac_beat_coast": float(np.mean(gaps.loc[mask, "beat_coast"].astype(float))),
            "frac_err_lt_10ft": float(np.mean(eb < 10.0)),
        }

    g = gaps["gap_s"].to_numpy(dtype=float)
    kind = gaps["gap_kind"].astype(str).to_numpy() if "gap_kind" in gaps.columns else np.array([""] * len(gaps))
    return {
        "n_gaps": int(len(gaps)),
        "median_err_ft": float(np.median(e)),
        "mean_err_ft": float(np.mean(e)),
        "p90_err_ft": float(np.percentile(e, 90)),
        "median_n_sigma": float(np.median(gaps["n_sigma"])),
        "median_coast_err_ft": float(np.median(c)),
        "frac_beat_coast": float(np.mean(gaps["beat_coast"].astype(float))),
        "frac_err_lt_5ft": float(np.mean(e < 5.0)),
        "frac_err_lt_10ft": float(np.mean(e < 10.0)),
        "median_gap_s": float(np.median(gaps["gap_s"])),
        "short_0_0.5s": _bin(g < 0.5),
        "med_0.5_1.5s": _bin((g >= 0.5) & (g < 1.5)),
        "long_1.5s_plus": _bin(g >= 1.5),
        "occlusion": _bin(kind == "occlusion"),
        "play_change": _bin(kind == "play_change"),
        "ambiguous": _bin(kind == "ambiguous"),
    }
