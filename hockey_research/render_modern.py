"""Modern broadcast-grade hockey CV overlay renderer.

Renders:
- Perspective-projected NHL rink homography overlay on the ice plane (cool ice-white / soft blue)
- Perspective ground-plane ellipses under each skater's skates (projected 3D ice circles)
- Anti-aliased frosted pill badges (San Francisco / Helvetica via Pillow) with collision avoidance
- Sleek frosted-glass 2D tactical minimap (bottom-right) with NHL markings & player/puck dots
- Minimal dark glass HUD pill (bottom-left)
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# NHL rink dimensions in feet (origin at center ice)
RINK_HALF_LEN = 100.0
RINK_HALF_WID = 42.5
CORNER_R = 28.0
FACEOFF_CIRCLES = [(-69.0, -22.0), (-69.0, 22.0), (69.0, -22.0), (69.0, 22.0)]

# Modern palette (RGBA)
TEAM_COLORS = {
    "HOME": (239, 68, 68),      # crisp crimson (#EF4444)
    "AWAY": (59, 130, 246),     # modern cobalt (#3B82F6)
    "REF": (100, 116, 139),     # slate (#64748B)
    "UNK": (148, 163, 184),     # cool gray
}
NHL_TEAM_COLORS: dict[str, tuple[int, int, int]] = {
    "ANA": (244, 122, 56), "BOS": (252, 181, 20), "BUF": (0, 48, 135), "CAR": (206, 17, 38),
    "CBJ": (0, 38, 84), "CGY": (200, 16, 46), "CHI": (207, 10, 44), "COL": (111, 38, 61),
    "DAL": (0, 104, 71), "DET": (206, 17, 38), "EDM": (4, 30, 66), "FLA": (200, 16, 46),
    "LAK": (17, 17, 17), "MIN": (21, 71, 52), "MTL": (175, 30, 45), "NJD": (206, 17, 38),
    "NSH": (255, 184, 28), "NYI": (0, 83, 155), "NYR": (0, 56, 168), "OTT": (200, 16, 46),
    "PHI": (247, 73, 2), "PIT": (252, 181, 20), "SEA": (0, 22, 40), "SJS": (0, 109, 117),
    "STL": (0, 47, 135), "TBL": (0, 40, 104), "TOR": (0, 32, 91), "UTA": (105, 179, 231),
    "VAN": (0, 32, 91), "VGK": (185, 151, 91), "WPG": (4, 30, 66), "WSH": (200, 16, 46),
}


def matchup_colors(home: str, away: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """NHL primaries. When they collide (CHI/FLA, DET/CAR, …) the away side
    takes near-black so rings, pills, and the minimap stay separable."""
    hc = NHL_TEAM_COLORS.get(str(home).upper(), (239, 68, 68))
    ac = NHL_TEAM_COLORS.get(str(away).upper(), (59, 130, 246))
    if sum(abs(a - b) for a, b in zip(hc, ac)) < 90:
        ac = (17, 24, 39)
    return hc, ac
NHL_ESPN_SLUG: dict[str, str] = {"SJS": "sj", "LAK": "la", "NJD": "nj", "TBL": "tb", "UTA": "utah"}
# Rink projection — cool, thin, low-contrast (not broadcast-gold “AR toy”)
ICE_LINE = (226, 232, 240)      # cool slate-white (#E2E8F0)
BLUE_LINE_COL = (147, 197, 253) # soft sky (#93C5FD)
CREASE_LINE = (186, 230, 253)   # pale ice-blue (#BAE6FD)
PUCK_GLOW = (248, 250, 252)     # near-white puck accent
# Legacy alias (play-log goal bar still soft-gold, not rink)
GOLD_LINE = (250, 204, 21)


def load_team_logo(abbrev: str, cache_dir: str = "/tmp") -> Image.Image | None:
    """Load (and cache) official transparent PNG team logo for an NHL team abbreviation."""
    import subprocess
    ab = abbrev.upper()
    p = Path(cache_dir) / f"logo_{ab}.png"
    if not p.exists() or p.stat().st_size < 500:
        slug = NHL_ESPN_SLUG.get(ab, ab.lower())
        url = f"https://a.espncdn.com/i/teamlogos/nhl/500/{slug}.png"
        subprocess.run(["curl", "-sL", url, "-o", str(p)], check=False)
    if p.exists() and p.stat().st_size > 500:
        try:
            return Image.open(p).convert("RGBA")
        except Exception:
            return None
    return None


def smooth_players_df(players_df: pd.DataFrame, min_track_len: int = 4, max_gap_frames: int = 2) -> pd.DataFrame:
    """Drop flicker tracks, bridge ≤1–2 frame flicker, Gaussian-smooth. No long ghost invent."""
    if not len(players_df):
        return players_df
    df = players_df.sort_values(["track_id", "frame"]).copy()
    u_frames = np.sort(df["frame"].unique())
    f_to_t = df.groupby("frame")["t"].first().to_dict() if "t" in df.columns else {}
    step = int(np.median(np.diff(u_frames))) if len(u_frames) >= 2 else 1

    # 1) Filter short flicker tracks & bridge only 1–2 frame gaps (not multi-frame ghosts)
    kept_parts = []
    num_cols = [c for c in ("x1", "y1", "x2", "y2", "foot_x_px", "foot_y_px", "foot_x_ft", "foot_y_ft") if c in df.columns]
    for tid, grp in df.groupby("track_id"):
        if len(grp) < min_track_len:
            continue
        grp = grp.sort_values("frame").drop_duplicates("frame")
        # Drop already-bridged tracker rows before any further interpolate
        if "bridged" in grp.columns:
            grp = grp[grp["bridged"].fillna(0).astype(int) == 0]
        elif "L" in grp.columns and "max_iou" in grp.columns:
            grp = grp[~(grp["L"].isna() & grp["max_iou"].isna())]
        if len(grp) < min_track_len:
            continue
        fs = grp["frame"].to_numpy()
        if len(fs) >= 2:
            orig = set(int(x) for x in fs)
            all_f = []
            for a, b in zip(fs[:-1], fs[1:]):
                all_f.append(a)
                if step < (b - a) <= max_gap_frames * step:
                    for mid in range(a + step, b, step):
                        if mid in f_to_t:
                            all_f.append(mid)
            all_f.append(fs[-1])
            g2 = grp.set_index("frame").reindex(all_f)
            for c in num_cols:
                g2[c] = g2[c].interpolate(method="index", limit_area="inside")
            g2["bridged"] = [0 if int(ff) in orig else 1 for ff in g2.index]
            g2["track_id"] = int(tid)
            g2["role_cid"] = int(grp["role_cid"].mode().iloc[0])
            if "team" in grp.columns:
                g2["team"] = str(grp["team"].mode().iloc[0])
            if "rf_team" in grp.columns:
                # Preserve RF-DETR prior across occlusion bridges (mode of non-null)
                rf_mode = grp["rf_team"].dropna()
                g2["rf_team"] = str(rf_mode.mode().iloc[0]) if len(rf_mode) else None
            if "t" in g2.columns:
                g2["t"] = [f_to_t.get(int(ff), np.nan) for ff in g2.index]
            # Do not keep invent-bridge rows for drawing (1-frame hold only via trail, not solid ring)
            g2 = g2[g2["bridged"] == 0]
            grp = g2.reset_index().rename(columns={"index": "frame"})
        kept_parts.append(grp)

    if not kept_parts:
        return players_df.iloc[0:0].copy()
    df = pd.concat(kept_parts, ignore_index=True)

    # 2) 7-frame Gaussian smoothing per track_id (sigma=1.4 -> butter-smooth boxes, rings, and rink feet)
    kern = np.array([0.03, 0.11, 0.22, 0.28, 0.22, 0.11, 0.03], dtype=np.float64)
    for tid, grp in df.groupby("track_id"):
        if len(grp) < 4:
            continue
        idx = grp.index
        for c in num_cols:
            vals = grp[c].to_numpy(dtype=np.float64)
            ok = np.isfinite(vals)
            if ok.sum() >= 4:
                x_i = np.arange(len(vals))
                filled = np.interp(x_i, x_i[ok], vals[ok])
                sm = np.convolve(np.pad(filled, 3, mode="edge"), kern, mode="valid")
                sm[~ok] = np.nan
                df.loc[idx, c] = sm
    return df.sort_values(["frame", "track_id"]).reset_index(drop=True)


def track_puck_rink(
    raw_pucks_df: pd.DataFrame,
    f_indices: list[int],
    H_i2f_map: dict[int, np.ndarray],
    fps: float = 30.0,
    max_speed_fps: float = 155.0,
    max_bridge_frames: int = 5,
) -> pd.DataFrame:
    """Camera-pan-invariant puck tracker in NHL rink feet: rejects crowd/skate FPs & bridges brief blur gaps."""
    if raw_pucks_df is None or not len(raw_pucks_df):
        return pd.DataFrame(columns=["frame", "px", "py", "x_ft", "y_ft", "score"])

    # Keep only in-rink candidates
    cands = raw_pucks_df.dropna(subset=["x_ft", "y_ft"]).copy()
    cands = cands[(cands["x_ft"].abs() <= 99.5) & (cands["y_ft"].abs() <= 42.0)]
    if not len(cands):
        return pd.DataFrame(columns=["frame", "px", "py", "x_ft", "y_ft", "score"])

    tracked: list[dict] = []
    pos_ft: np.ndarray | None = None
    vel_ft = np.zeros(2, dtype=np.float64)
    missed = 0
    dt = 1.0 / max(fps, 1.0)

    for fidx in f_indices:
        cf = cands[cands["frame"] == fidx]
        best = None
        if len(cf):
            if pos_ft is None or missed > 12:
                # Re-acquire with highest-confidence in-rink puck detection (conf >= 0.22)
                hi = cf[cf["score"] >= 0.22]
                if len(hi):
                    best = hi.sort_values("score", ascending=False).iloc[0]
            else:
                pred = pos_ft + vel_ft * dt * (missed + 1)
                max_jump = max_speed_fps * dt * (missed + 1) + 4.0
                pts = cf[["x_ft", "y_ft"]].to_numpy(dtype=np.float64)
                dists = np.linalg.norm(pts - pred, axis=1)
                scores = cf["score"].to_numpy(dtype=np.float64)
                ok = dists <= max_jump
                if ok.any():
                    # Combined kinematic + confidence cost
                    cost = dists - 18.0 * scores
                    cost[~ok] = 1e9
                    bi = int(np.argmin(cost))
                    best = cf.iloc[bi]
        if best is not None:
            new_pos = np.array([float(best["x_ft"]), float(best["y_ft"])], dtype=np.float64)
            if pos_ft is not None and missed <= 4:
                inst_v = (new_pos - pos_ft) / (dt * (missed + 1))
                vel_ft = 0.55 * vel_ft + 0.45 * np.clip(inst_v, -max_speed_fps, max_speed_fps)
            else:
                vel_ft[:] = 0.0
            pos_ft = new_pos
            missed = 0
            tracked.append({
                "frame": int(fidx), "px": float(best["px"]), "py": float(best["py"]),
                "x_ft": float(new_pos[0]), "y_ft": float(new_pos[1]), "score": float(best["score"]),
            })
        else:
            missed += 1

    if not tracked:
        out_ft = pd.DataFrame(columns=["frame", "px", "py", "x_ft", "y_ft", "score"])
    else:
        tdf = pd.DataFrame(tracked).set_index("frame")
        # Bridge short 1..max_bridge_frames blur gaps in rink feet and re-project to image pixels via H_p2i
        idx_pos = {f: i for i, f in enumerate(f_indices)}
        known_f = list(tdf.index)
        rows = []
        for a, b in zip(known_f[:-1], known_f[1:]):
            ia, ib = idx_pos[a], idx_pos[b]
            rows.append(tdf.loc[a].to_dict() | {"frame": a})
            gap = ib - ia - 1
            if 1 <= gap <= max_bridge_frames:
                pa = np.array([tdf.loc[a, "x_ft"], tdf.loc[a, "y_ft"]])
                pb = np.array([tdf.loc[b, "x_ft"], tdf.loc[b, "y_ft"]])
                if float(np.linalg.norm(pb - pa)) <= max_speed_fps * dt * (gap + 1):
                    for j in range(1, gap + 1):
                        fm = f_indices[ia + j]
                        H_i2f = H_i2f_map.get(fm)
                        if H_i2f is None:
                            continue
                        pm = pa + (pb - pa) * (j / (gap + 1))
                        try:
                            pxy = _project_pts(pm.reshape(1, 2), np.linalg.inv(H_i2f))[0]
                            rows.append({
                                "frame": fm, "px": float(pxy[0]), "py": float(pxy[1]),
                                "x_ft": float(pm[0]), "y_ft": float(pm[1]), "score": 0.5,
                            })
                        except Exception:
                            pass
        rows.append(tdf.loc[known_f[-1]].to_dict() | {"frame": known_f[-1]})
        out_ft = pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)
        if len(out_ft) >= 3:
            for col in ("x_ft", "y_ft", "px", "py"):
                out_ft[col] = out_ft[col].rolling(3, center=True, min_periods=1).mean()

    # Pixel-space fallback tracker for uncalibrated zoomed shots (H_i2f is None)
    uncal_frames = [f for f in f_indices if H_i2f_map.get(f) is None]
    px_rows: list[dict] = []
    if uncal_frames:
        pos_px: np.ndarray | None = None
        vel_px = np.zeros(2, dtype=np.float64)
        pmissed = 0
        for fidx in uncal_frames:
            cf = raw_pucks_df[raw_pucks_df["frame"] == fidx]
            best = None
            if len(cf):
                if pos_px is None or pmissed > 8:
                    hi = cf[cf["score"] >= 0.35]
                    if len(hi):
                        best = hi.sort_values("score", ascending=False).iloc[0]
                else:
                    pred = pos_px + vel_px * (pmissed + 1)
                    pts = cf[["px", "py"]].to_numpy(dtype=np.float64)
                    dists = np.linalg.norm(pts - pred, axis=1)
                    scores = cf["score"].to_numpy(dtype=np.float64)
                    ok = (dists <= 130.0 * (pmissed + 1)) & (scores >= 0.25)
                    if ok.any():
                        cost = dists - 180.0 * scores
                        cost[~ok] = 1e9
                        best = cf.iloc[int(np.argmin(cost))]
            if best is not None:
                np_xy = np.array([float(best["px"]), float(best["py"])], dtype=np.float64)
                if pos_px is not None and pmissed <= 3:
                    vel_px = 0.5 * vel_px + 0.5 * (np_xy - pos_px) / (pmissed + 1)
                else:
                    vel_px[:] = 0.0
                pos_px = np_xy
                pmissed = 0
                px_rows.append({
                    "frame": int(fidx), "px": float(np_xy[0]), "py": float(np_xy[1]),
                    "x_ft": np.nan, "y_ft": np.nan, "score": float(best["score"]),
                })
            else:
                pmissed += 1

    if px_rows:
        out_px = pd.DataFrame(px_rows)
        out = pd.concat([out_ft, out_px], ignore_index=True).sort_values("frame").reset_index(drop=True)
    else:
        out = out_ft
    return out


def track_puck_viterbi(
    cands_df: pd.DataFrame,
    f_indices: list[int],
    H_i2f_map: dict[int, np.ndarray],
    fps: float = 30.0,
    max_speed_fps: float = 165.0,
    max_gap: int = 14,
    max_bridge_frames: int = 30,
) -> pd.DataFrame:
    """First-principles global Viterbi / DP puck tracker in NHL rink feet (with pixel fallback).

    Eliminates greedy lock-on to stick blades/logos by jointly optimizing unary physical puck
    evidence (detector + 360° ice isolation + camera-compensated motion) and kinematic continuity
    across the entire shot.
    """
    cols = ["frame", "px", "py", "x_ft", "y_ft", "score", "observed", "source"]
    if cands_df is None or not len(cands_df) or not f_indices:
        return pd.DataFrame(columns=cols)

    dt = 1.0 / max(fps, 1.0)
    by_f: list[list[dict]] = []
    for fidx in f_indices:
        sub = cands_df[cands_df["frame"] == fidx].sort_values("unary", ascending=False).head(10)
        by_f.append(sub.to_dict("records"))

    T = len(f_indices)
    dp: list[list[float]] = []
    parent: list[list[tuple[int, int] | None]] = []

    for t in range(T):
        c_t = by_f[t]
        dp_t = [float(c["unary"]) for c in c_t]
        par_t: list[tuple[int, int] | None] = [None] * len(c_t)
        for j, cj in enumerate(c_t):
            best_val = dp_t[j]
            best_p: tuple[int, int] | None = None
            xj, yj = float(cj.get("x_ft", np.nan)), float(cj.get("y_ft", np.nan))
            pxj, pyj = float(cj["px"]), float(cj["py"])
            has_ft_j = np.isfinite(xj) and np.isfinite(yj)

            for gap in range(1, min(max_gap, t) + 1):
                tp = t - gap
                c_p = by_f[tp]
                if not c_p:
                    continue
                for i, ci in enumerate(c_p):
                    xi, yi = float(ci.get("x_ft", np.nan)), float(ci.get("y_ft", np.nan))
                    if has_ft_j and np.isfinite(xi) and np.isfinite(yi):
                        d_ft = float(np.hypot(xj - xi, yj - yi))
                        max_d = max_speed_fps * dt * gap + 2.8
                        if d_ft > max_d:
                            continue
                        # Reject long jumps (>=3 frames, >6 ft) into weak background specks (score < 0.42)
                        sc_j = float(cj.get("score", 0.0))
                        sc_i = float(ci.get("score", 0.0))
                        if gap >= 3 and d_ft > 6.0 and min(sc_i, sc_j) < 0.42:
                            continue
                        # Distance + gap penalty (steeper for low-confidence detections to stop speck latching)
                        weak_pen = 0.035 * d_ft if sc_j < 0.45 else 0.018 * d_ft
                        trans = -weak_pen - 0.16 * (gap - 1)
                        gp = parent[tp][i]
                        if gp is not None:
                            tpp, ii = gp
                            cg = by_f[tpp][ii]
                            xg, yg = float(cg.get("x_ft", np.nan)), float(cg.get("y_ft", np.nan))
                            if np.isfinite(xg) and np.isfinite(yg) and (tp - tpp) <= 4:
                                v_prev = np.array([xi - xg, yi - yg]) / max((tp - tpp) * dt, 1e-3)
                                pred_x = xi + v_prev[0] * gap * dt
                                pred_y = yi + v_prev[1] * gap * dt
                                accel_err = float(np.hypot(xj - pred_x, yj - pred_y))
                                trans -= 0.055 * min(accel_err, 25.0)
                    else:
                        d_px = float(np.hypot(pxj - float(ci["px"]), pyj - float(ci["py"])))
                        if d_px > 95.0 * gap + 25.0:
                            continue
                        trans = -0.006 * d_px - 0.18 * (gap - 1)

                    cand_val = dp[tp][i] + float(cj["unary"]) + trans
                    if cand_val > best_val:
                        best_val = cand_val
                        best_p = (tp, i)
            dp_t[j] = best_val
            par_t[j] = best_p
        dp.append(dp_t)
        parent.append(par_t)

    # Extract globally optimal chain(s): repeatedly peel top high-scoring non-overlapping physical segments
    used_t: set[int] = set()
    chosen: dict[int, dict] = {}
    while True:
        best_score, best_end = 0.85, None
        for t in range(T):
            if t in used_t:
                continue
            for j, val in enumerate(dp[t]):
                if val > best_score:
                    best_score = val
                    best_end = (t, j)
        if best_end is None:
            break
        seg: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = best_end
        while cur is not None and cur[0] not in used_t:
            seg.append(cur)
            cur = parent[cur[0]][cur[1]]
        seg.reverse()
        # Keep only multi-frame consistent segments (>= 3 frames) or very high-confidence detections
        if len(seg) >= 3 or (len(seg) >= 1 and float(by_f[seg[0][0]][seg[0][1]]["unary"]) >= 1.15):
            for t_i, j_i in seg:
                used_t.add(t_i)
                chosen[f_indices[t_i]] = by_f[t_i][j_i]
            # Mask out time span [seg[0][0], seg[-1][0]] so competing weaker tracks don't interleave
            for t_fill in range(seg[0][0], seg[-1][0] + 1):
                used_t.add(t_fill)
        else:
            for t_i, j_i in seg:
                dp[t_i][j_i] = -1e9

    if not chosen:
        return pd.DataFrame(columns=cols)

    # Bridge short 1..max_bridge_frames occlusion/blur gaps linearly in rink feet (or pixels if uncalibrated)
    idx_pos = {f: i for i, f in enumerate(f_indices)}
    known_f = sorted(chosen.keys())
    rows: list[dict] = []
    for a, b in zip(known_f[:-1], known_f[1:]):
        ca, cb = chosen[a], chosen[b]
        rows.append({
            "frame": a, "px": float(ca["px"]), "py": float(ca["py"]),
            "x_ft": float(ca.get("x_ft", np.nan)), "y_ft": float(ca.get("y_ft", np.nan)),
            "score": float(ca["score"]),
            "observed": True,
            "source": str(ca.get("source", "detection") or "detection")
            if str(ca.get("source", "detection") or "detection") in ("detection", "body_remeasure")
            else "detection",
        })
        ia, ib = idx_pos[a], idx_pos[b]
        gap = ib - ia - 1
        if 1 <= gap <= max_bridge_frames:
            pa = np.array([ca.get("x_ft", np.nan), ca.get("y_ft", np.nan)], dtype=np.float64)
            pb = np.array([cb.get("x_ft", np.nan), cb.get("y_ft", np.nan)], dtype=np.float64)
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                min_sc = min(float(ca.get("score", 0.0)), float(cb.get("score", 0.0)))
                d_ab = float(np.linalg.norm(pb - pa))
                gap_t = dt * (gap + 1)
                spd_mph = (d_ab / max(gap_t, 1e-3)) * 0.681818
                toward_gl = (abs(float(pb[0])) >= abs(float(pa[0])) + 4.0) or (abs(float(pb[0])) >= 85.0)
                # Three coast classes (data-driven from Malkin 84-frame gap audit):
                # 1) shot-like: 25-95 mph toward goal (airborne YOLO blackout)
                # 2) pass-like: 12-55 mph any direction (stretch/clear gaps 168-180)
                # 3) carry-like: <=20 mph short drift (stickhandle holes 370-382, 518-526)
                shot_like = (25.0 <= spd_mph <= 95.0) and toward_gl and gap >= 3
                pass_like = (12.0 <= spd_mph <= 75.0) and gap <= 28  # stretch clears ~65 mph (gap 192-204)
                carry_like = (spd_mph <= 22.0) and d_ab <= 32.0 and gap <= 30
                # First principles: a motionless synthetic coast is an ice/logo latch, not a puck.
                # Reject frozen bridges (TBL@FLA failure: 0.45-score park at one rink point for >0.5s).
                frozen = (spd_mph < 2.0 and gap >= 6) or (spd_mph < 1.0 and gap >= 4)
                ok_bridge = (not frozen) and d_ab <= min(max_speed_fps, 140.0) * gap_t and (
                    gap < 3 or min_sc >= 0.30 or shot_like or pass_like or carry_like
                )
                if ok_bridge:
                    syn_sc = 0.55 if shot_like else (0.50 if pass_like else 0.45)
                    for j in range(1, gap + 1):
                        fm = f_indices[ia + j]
                        H_i2f = H_i2f_map.get(fm)
                        if H_i2f is None:
                            continue
                        pm = pa + (pb - pa) * (j / (gap + 1))
                        try:
                            pxy = _project_pts(pm.reshape(1, 2), np.linalg.inv(H_i2f))[0]
                            rows.append({
                                "frame": fm, "px": float(pxy[0]), "py": float(pxy[1]),
                                "x_ft": float(pm[0]), "y_ft": float(pm[1]),
                                "score": syn_sc,
                                "observed": False,
                                "source": "bridge",
                            })
                        except Exception:
                            pass

    cl = chosen[known_f[-1]]
    rows.append({
        "frame": known_f[-1], "px": float(cl["px"]), "py": float(cl["py"]),
        "x_ft": float(cl.get("x_ft", np.nan)), "y_ft": float(cl.get("y_ft", np.nan)),
        "score": float(cl["score"]),
        "observed": True,
        "source": str(cl.get("source", "detection") or "detection")
        if str(cl.get("source", "detection") or "detection") in ("detection", "body_remeasure")
        else "detection",
    })
    out = pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)
    return out


def _blade_ice_points_ft(
    sticks_by_frame: dict[int, list[dict]],
    fidx: int,
    H_i2f: np.ndarray,
    frame_wh: tuple[int, int],
) -> list[tuple[float, float, float, str]]:
    """Project stick blade (or shaft tip) ice contacts to rink feet.

    Returns list of (x_ft, y_ft, score, team). Blade bottom-center approximates ice
    contact; when the puck sits on the camera-far face of the blade, YOLO goes dark
    but this contact point remains the correct ice-plane location.
    """
    fw, fh = float(frame_wh[0]), float(frame_wh[1])
    out: list[tuple[float, float, float, str]] = []
    for it in sticks_by_frame.get(int(fidx), []) or []:
        sc = float(it.get("score", 0.0))
        tm = str(it.get("team", "UNK"))
        px = py = None
        if it.get("kind") == "blade" and it.get("box_n") and len(it["box_n"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in it["box_n"]]
            # Ice contact ≈ bottom edge; also sample mid-bottom (far-side occlusion)
            px, py = 0.5 * (x1 + x2) * fw, y2 * fh
            # Secondary sample slightly above bottom (hosel) for upright blades
            px2, py2 = 0.5 * (x1 + x2) * fw, (0.72 * y1 + 0.28 * y2) * fh
            samples = [(px, py, sc), (px2, py2, sc * 0.92)]
        elif it.get("kind") == "shaft" and it.get("poly_n") and len(it["poly_n"]) >= 3:
            tip = max(it["poly_n"], key=lambda p: float(p[1]))
            px, py = float(tip[0]) * fw, float(tip[1]) * fh
            samples = [(px, py, sc * 0.85)]
        else:
            continue
        for sx, sy, ssc in samples:
            try:
                import rink as RINK  # local — same package as caller
                pt = RINK.image_to_feet(H_i2f, np.array([[sx, sy]], dtype=np.float64))[0]
            except Exception:
                continue
            if abs(float(pt[0])) > 99.5 or abs(float(pt[1])) > 42.2:
                continue
            out.append((float(pt[0]), float(pt[1]), float(ssc), tm))
    return out


def refine_puck_with_blade_occlusion(
    pk_df: pd.DataFrame,
    sticks_by_frame: dict[int, list[dict]],
    H_i2f_map: dict[int, np.ndarray],
    players_df: pd.DataFrame | None = None,
    frame_wh: tuple[int, int] = (1280, 720),
    fps: float = 60.0,
) -> pd.DataFrame:
    """Fill short YOLO blackouts when the puck is on the camera-far side of a stick blade.

    Only fills gaps BETWEEN strong puck observations (carry / stickhandle holes). Does not
    invent tracks across long empty windows — that created false possession & killed goals.
    """
    cols = ["frame", "px", "py", "x_ft", "y_ft", "score"]
    if pk_df is None or not len(pk_df) or not sticks_by_frame or not H_i2f_map:
        return pk_df if pk_df is not None else pd.DataFrame(columns=cols)

    import rink as RINK

    pk = pk_df.dropna(subset=["x_ft", "y_ft"]).copy()
    if "t" not in pk.columns:
        pk["t"] = pk["frame"].astype(float) / max(fps, 1.0)
    pk = pk.sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
    if len(pk) < 2:
        return pk_df

    if "source" in pk.columns:
        strong = pk[pk["source"].astype(str) == "detection"].copy()
    elif "observed" in pk.columns:
        strong = pk[pk["observed"].fillna(False).astype(bool)].copy()
    elif "score" in pk.columns:
        # Legacy rows: exact Viterbi bridge scores are not detections.
        sc = pk["score"].fillna(0)
        bridge = sc.isin([0.45, 0.50, 0.55])
        strong = pk[(sc >= 0.42) & ~bridge].copy()
    else:
        strong = pk.copy()
    if len(strong) < 2:
        strong = pk
    new_rows = {int(r["frame"]): dict(r) for _, r in pk.iterrows()}
    injected = 0
    snapped = 0
    dt_nom = 1.0 / max(fps, 1.0)

    for i in range(len(strong) - 1):
        a, b = strong.iloc[i], strong.iloc[i + 1]
        fa, fb = int(a["frame"]), int(b["frame"])
        ta, tb = float(a["t"]), float(b["t"])
        dt = tb - ta
        if not (0.06 <= dt <= 1.20):
            continue
        xa, ya = float(a["x_ft"]), float(a["y_ft"])
        xb, yb = float(b["x_ft"]), float(b["y_ft"])
        dist = math.hypot(xb - xa, yb - ya)
        spd_mph = (dist / max(dt, 1e-3)) * 0.681818
        # Carry / stickhandle occlusion — not slapshot blackouts (those stay linear/Viterbi)
        carry_like = (
            dt <= 0.90
            and ((spd_mph <= 28.0 and dist <= 28.0) or (spd_mph <= 40.0 and dist <= 14.0))
        )
        # Board-corridor rim/pass: YOLO dies on glass stanchions / kickplate
        # (CHI@FLA 6382220921112 @~8s: puck (-33,22)→(-76,4) dark 0.87s)
        board_like = (
            (abs(ya) >= 18.0 or abs(yb) >= 18.0)
            and dist <= 55.0
            and spd_mph <= 55.0
            and dt <= 1.20
        )
        if not (carry_like or board_like):
            continue
        blade_max_d = 8.0 if board_like and not carry_like else 4.0
        # Mid calibrated frames
        mids = [f for f in sorted(H_i2f_map.keys()) if fa < int(f) < fb and H_i2f_map.get(f) is not None]
        for fidx in mids:
            H = H_i2f_map[int(fidx)]
            if H is None:
                continue
            try:
                H = np.asarray(H, dtype=np.float64)
                if H.shape != (3, 3) or not np.isfinite(H).all():
                    continue
            except Exception:
                continue
            alpha = (int(fidx) - fa) / max(fb - fa, 1)
            ex = xa + alpha * (xb - xa)
            ey = ya + alpha * (yb - ya)
            blades = _blade_ice_points_ft(sticks_by_frame, int(fidx), H, frame_wh)
            # Blade nearest expected coast point
            best = None
            for bx, by, bsc, btm in blades:
                d = math.hypot(bx - ex, by - ey)
                if d > blade_max_d:
                    continue
                rank = (blade_max_d - d) + 0.4 * bsc
                if best is None or rank > best[0]:
                    best = (rank, bx, by, bsc)
            # Board corridor: if no blade in range, keep linear ice coast (puck still on ice)
            if best is None and board_like:
                bx, by, bsc = ex, ey, 0.48
            elif best is None:
                continue
            else:
                _, bx, by, bsc = best
            try:
                pxy = np.linalg.inv(H) @ np.array([bx, by, 1.0], dtype=np.float64)
                if abs(pxy[2]) < 1e-8:
                    continue
                bpx, bpy = float(pxy[0] / pxy[2]), float(pxy[1] / pxy[2])
            except Exception:
                if board_like:
                    bpx, bpy = float("nan"), float("nan")
                else:
                    continue
            t = float(fidx) * dt_nom
            cur = new_rows.get(int(fidx))
            fill_sc = 0.58 if best is not None else 0.48
            if cur is None:
                row = {
                    "frame": int(fidx), "x_ft": bx, "y_ft": by, "score": fill_sc, "t": t,
                    "observed": False, "source": "blade_fill",
                }
                if np.isfinite(bpx) and np.isfinite(bpy):
                    row["px"], row["py"] = bpx, bpy
                else:
                    row["px"], row["py"] = np.nan, np.nan
                new_rows[int(fidx)] = row
                injected += 1
            elif str(cur.get("source", "")) != "detection" and float(cur.get("score", 0.0)) < 0.42:
                if math.hypot(float(cur["x_ft"]) - bx, float(cur["y_ft"]) - by) <= blade_max_d:
                    row = {
                        "frame": int(fidx), "x_ft": bx, "y_ft": by,
                        "score": max(fill_sc, float(cur.get("score", 0.0))),
                        "t": t,
                        "observed": False, "source": "blade_fill",
                    }
                    if np.isfinite(bpx) and np.isfinite(bpy):
                        row["px"], row["py"] = bpx, bpy
                    else:
                        row["px"] = cur.get("px", np.nan)
                        row["py"] = cur.get("py", np.nan)
                    new_rows[int(fidx)] = row
                    snapped += 1

    out = pd.DataFrame(list(new_rows.values())).sort_values("frame").reset_index(drop=True)
    if injected or snapped:
        print(f"BLADE_OCCLUSION_REFINE: injected={injected} snapped={snapped} → {len(out)} puck frames", flush=True)
    return out



class RenderState:
    """Temporal state across video frames to eliminate pill jitter, speed flicker, and puck trail discontinuities."""

    def __init__(self) -> None:
        self.pill_xy: dict[int, tuple[float, float]] = {}
        self.speed_ema: dict[int, float] = {}
        self.speed_shown: dict[int, bool] = {}
        self.puck_trail_ft: list[tuple[float, float]] = []
        self.playlog_key: tuple | None = None
        self.playlog_sprite: np.ndarray | None = None
        self.playlog_origin: tuple[int, int] = (0, 0)
        self.minimap_base_key: tuple | None = None
        self.minimap_base: Image.Image | None = None


_FONT_CACHE: dict[tuple[int, bool], ImageFont.ImageFont] = {}


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ]
    )
    key = (int(size), bool(bold))
    hit = _FONT_CACHE.get(key)
    if hit is not None:
        return hit
    font: ImageFont.ImageFont = ImageFont.load_default()
    for p in candidates:
        if Path(p).exists():
            try:
                font = ImageFont.truetype(p, size=size)
                break
            except Exception:
                continue
    _FONT_CACHE[key] = font
    return font


def _blend_rgba(bgr: np.ndarray, rgba: np.ndarray | Image.Image, x: int, y: int) -> None:
    """Alpha-composite a small RGBA sprite onto a BGR frame. No full-frame copy."""
    if isinstance(rgba, Image.Image):
        rgba = np.asarray(rgba)
    if rgba is None or rgba.size == 0:
        return
    h, w = rgba.shape[:2]
    H, W = bgr.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, int(x) + w), min(H, int(y) + h)
    if x1 <= x0 or y1 <= y0:
        return
    crop = rgba[y0 - int(y) : y0 - int(y) + (y1 - y0), x0 - int(x) : x0 - int(x) + (x1 - x0)]
    a = crop[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    if float(a.max()) <= 0.0:
        return
    src = crop[:, :, 2::-1].astype(np.float32)
    roi = bgr[y0:y1, x0:x1]
    bgr[y0:y1, x0:x1] = (roi.astype(np.float32) * (1.0 - a) + src * a).astype(np.uint8)


def _project_pts(pts_ft: np.ndarray, H_p2i: np.ndarray) -> np.ndarray:
    """Project (N, 2) rink-plane feet -> (N, 2) image pixels."""
    p = np.asarray(pts_ft, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(p, H_p2i.astype(np.float64)).reshape(-1, 2)
    return out


def _rink_perimeter_pts(n_arc: int = 16) -> np.ndarray:
    """Closed polyline of the NHL rounded-rectangle boards in feet."""
    L, W, R = RINK_HALF_LEN, RINK_HALF_WID, CORNER_R
    corners = [
        (L - R, W - R, 0.0, np.pi / 2),
        (-L + R, W - R, np.pi / 2, np.pi),
        (-L + R, -W + R, np.pi, 1.5 * np.pi),
        (L - R, -W + R, 1.5 * np.pi, 2.0 * np.pi),
    ]
    pts = []
    for cx, cy, a0, a1 in corners:
        for a in np.linspace(a0, a1, n_arc):
            pts.append((cx + R * np.cos(a), cy + R * np.sin(a)))
    pts.append(pts[0])
    return np.asarray(pts, dtype=np.float64)


def _draw_projected_polyline(
    overlay: np.ndarray,
    pts_ft: np.ndarray,
    H_p2i: np.ndarray,
    color_bgr: tuple[int, int, int],
    thickness: int = 2,
    closed: bool = False,
) -> None:
    h, w = overlay.shape[:2]
    # Check w-coordinate in homogeneous space (canonicalize projective sign so valid points have w > 0!)
    hom = np.hstack([pts_ft, np.ones((len(pts_ft), 1))]) @ H_p2i.T
    if float(np.median(hom[:, 2])) < 0.0:
        hom = -hom
    valid = hom[:, 2] > 1e-3
    if valid.sum() < 2:
        return
    px = hom[:, :2] / np.maximum(hom[:, 2:3], 1e-6)
    # Split into contiguous valid segments within reasonable bounds
    in_bounds = valid & (px[:, 0] > -w) & (px[:, 0] < 2 * w) & (px[:, 1] > -h) & (px[:, 1] < 2 * h)
    seg = []
    for i, ok in enumerate(in_bounds):
        if ok:
            seg.append(px[i])
        else:
            if len(seg) >= 2:
                cv2.polylines(overlay, [np.round(seg).astype(np.int32)], False, color_bgr, thickness, cv2.LINE_AA)
            seg = []
    if len(seg) >= 2:
        cv2.polylines(overlay, [np.round(seg).astype(np.int32)], closed and bool(in_bounds.all()), color_bgr, thickness, cv2.LINE_AA)


def draw_homography_overlay(frame_bgr: np.ndarray, H_p2i: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    """Project NHL rink geometry onto ice — thin cool lines, low opacity (clipped to ice)."""
    overlay = np.zeros_like(frame_bgr)
    ice_bgr = (ICE_LINE[2], ICE_LINE[1], ICE_LINE[0])
    blue_bgr = (BLUE_LINE_COL[2], BLUE_LINE_COL[1], BLUE_LINE_COL[0])
    crease_bgr = (CREASE_LINE[2], CREASE_LINE[1], CREASE_LINE[0])

    # Boards — hairline cool white
    _draw_projected_polyline(overlay, _rink_perimeter_pts(18), H_p2i, ice_bgr, thickness=1, closed=True)

    # Center line (soft white)
    pts = np.column_stack([np.full(40, 0.0), np.linspace(-RINK_HALF_WID, RINK_HALF_WID, 40)])
    _draw_projected_polyline(overlay, pts, H_p2i, ice_bgr, thickness=1)
    # Blue lines
    for x in (-25.0, 25.0):
        pts = np.column_stack([np.full(40, x), np.linspace(-RINK_HALF_WID, RINK_HALF_WID, 40)])
        _draw_projected_polyline(overlay, pts, H_p2i, blue_bgr, thickness=1)
    # Goal lines
    for x in (-89.0, 89.0):
        pts = np.column_stack([np.full(30, x), np.linspace(-36.5, 36.5, 30)])
        _draw_projected_polyline(overlay, pts, H_p2i, ice_bgr, thickness=1)

    # Center circle + faceoff circles — thinner than boards
    ang = np.linspace(0, 2 * np.pi, 65)
    for cx, cy in [(0.0, 0.0)] + FACEOFF_CIRCLES:
        cpts = np.column_stack([cx + 15.0 * np.cos(ang), cy + 15.0 * np.sin(ang)])
        _draw_projected_polyline(overlay, cpts, H_p2i, ice_bgr, thickness=1, closed=True)

    # Goal creases
    for gx, sign in [(-89.0, 1.0), (89.0, -1.0)]:
        ca = np.linspace(-np.pi / 2, np.pi / 2, 24)
        cpts = np.column_stack([gx + sign * 6.0 * np.cos(ca), 6.0 * np.sin(ca)])
        _draw_projected_polyline(overlay, cpts, H_p2i, crease_bgr, thickness=1)

    # Clip projected lines to bright ice region (computed at 1/4 res for speed at 4K)
    h, w = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    ice_s = ((hsv_s[:, :, 1] <= 90) & (hsv_s[:, :, 2] >= 120)).astype(np.uint8) * 255
    ice_s = cv2.morphologyEx(ice_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7)))
    ice = cv2.resize(ice_s, (w, h), interpolation=cv2.INTER_NEAREST)
    ov_gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
    mask = cv2.bitwise_and(ov_gray, ice)
    ys, xs = np.nonzero(mask)
    if len(ys):
        frame_bgr[ys, xs] = (frame_bgr[ys, xs] * (1.0 - alpha) + overlay[ys, xs] * alpha).astype(np.uint8)
    return frame_bgr


def draw_trails_and_vectors(
    frame_bgr: np.ndarray,
    all_players_df: pd.DataFrame,
    frame_idx: int,
    H_p2i: np.ndarray | None,
    trail_len: int = 10,
) -> tuple[np.ndarray, dict[int, float]]:
    """Draw fading skating trails (jump-gated) and compute OLS ground-plane speeds; return {track_id: mph}."""
    out = frame_bgr
    speeds_mph: dict[int, float] = {}
    if H_p2i is None or all_players_df is None or not len(all_players_df):
        return out, speeds_mph

    cur = all_players_df[all_players_df["frame"] == frame_idx]
    if not len(cur):
        return out, speeds_mph
    t0 = float(cur["t"].iloc[0])
    vel_win = all_players_df[(all_players_df["t"] >= t0 - 0.25) & (all_players_df["t"] <= t0 + 0.25)]
    hist = all_players_df[(all_players_df["frame"] <= frame_idx) & (all_players_df["frame"] >= frame_idx - trail_len)]

    for _, row in cur.iterrows():
        tid = int(row["track_id"])
        role = int(row.get("role_cid", 4))
        if role == 6:
            continue
        team = str(row.get("team", "UNK"))
        rgb = TEAM_COLORS.get(team, TEAM_COLORS["UNK"])
        bgr = (rgb[2], rgb[1], rgb[0])

        tr = hist[hist["track_id"] == tid].dropna(subset=["foot_x_ft", "foot_y_ft"]).sort_values("frame")
        if len(tr) >= 2:
            pts_ft = tr[["foot_x_ft", "foot_y_ft"]].to_numpy(dtype=np.float64)
            pts_px = np.round(_project_pts(pts_ft, H_p2i)).astype(np.int32)
            # Walk backward from newest skate position and stop at first jump -> strictly contiguous tail!
            n = len(pts_px)
            start_i = n - 1
            while start_i > 0:
                if float(np.linalg.norm(pts_ft[start_i] - pts_ft[start_i - 1])) > 4.2:
                    break
                if float(np.linalg.norm(pts_px[start_i] - pts_px[start_i - 1])) > 75.0:
                    break
                start_i -= 1
            for i in range(start_i + 1, n):
                a = 0.14 + 0.52 * ((i - start_i) / max(n - 1 - start_i, 1))
                p0, p1 = (int(pts_px[i - 1][0]), int(pts_px[i - 1][1])), (int(pts_px[i][0]), int(pts_px[i][1]))
                x0 = max(0, min(p0[0], p1[0]) - 4)
                y0 = max(0, min(p0[1], p1[1]) - 4)
                x1 = min(out.shape[1], max(p0[0], p1[0]) + 5)
                y1 = min(out.shape[0], max(p0[1], p1[1]) + 5)
                if x1 > x0 and y1 > y0:
                    roi = out[y0:y1, x0:x1]
                    seg = roi.copy()
                    cv2.line(seg, (p0[0] - x0, p0[1] - y0), (p1[0] - x0, p1[1] - y0), bgr, 2, cv2.LINE_AA)
                    cv2.addWeighted(seg, a, roi, 1.0 - a, 0, dst=roi)

        # OLS linear regression velocity over >= 0.30s and >= 7 unique samples
        gw = vel_win[vel_win["track_id"] == tid].dropna(subset=["foot_x_ft", "foot_y_ft"]).sort_values("t")
        if len(gw) >= 7:
            t = gw["t"].to_numpy(dtype=np.float64) - t0
            span = float(t[-1] - t[0])
            if span >= 0.30:
                x = gw["foot_x_ft"].to_numpy(dtype=np.float64)
                y = gw["foot_y_ft"].to_numpy(dtype=np.float64)
                vt = float(np.var(t))
                if vt > 1e-6:
                    vx = float(np.cov(t, x, bias=True)[0, 1] / vt)
                    vy = float(np.cov(t, y, bias=True)[0, 1] / vt)
                    rx = x - (np.mean(x) + vx * (t - np.mean(t)))
                    ry = y - (np.mean(y) + vy * (t - np.mean(t)))
                    rmse = float(np.sqrt(np.mean(rx**2 + ry**2)))
                    spd_fps = float(np.hypot(vx, vy))
                    if rmse <= 1.5 and 0.5 < spd_fps < 42.0:
                        mph = spd_fps * 0.681818
                        speeds_mph[tid] = mph
    return out, speeds_mph


def _is_bridged_ghost_row(row) -> bool:
    """True for occlusion-bridge inventions (NaN Lab / max_iou or explicit bridged flag)."""
    if int(row.get("bridged", 0) or 0) == 1:
        return True
    L = row.get("L", np.nan)
    mi = row.get("max_iou", np.nan)
    # Both missing ⇒ bridged row from rink_tracker interpolate (not a real det)
    if ("L" in getattr(row, "index", []) or hasattr(row, "get")) and not np.isfinite(L) and not np.isfinite(mi if mi is not None else np.nan):
        # Only treat as ghost when max_iou column exists and is also non-finite
        if "max_iou" in getattr(row, "index", []) or (hasattr(row, "get") and "max_iou" in row.index if hasattr(row, "index") else True):
            return not np.isfinite(float(mi) if mi is not None and np.isfinite(mi) else np.nan) and not np.isfinite(float(L) if L is not None and np.isfinite(L) else np.nan)
    return False


def _filter_drawable_players(players_df: pd.DataFrame) -> pd.DataFrame:
    """Drop bridged ghosts; if two boxes overlap heavily, keep the real (finite L) one."""
    if players_df is None or not len(players_df):
        return players_df
    df = players_df.copy()
    if "bridged" in df.columns:
        df = df[df["bridged"].fillna(0).astype(int) == 0]
    elif "L" in df.columns and "max_iou" in df.columns:
        bridged = df["L"].isna() & df["max_iou"].isna()
        df = df[~bridged]
    if not len(df) or not {"x1", "y1", "x2", "y2"}.issubset(df.columns):
        return df.reset_index(drop=True)
    # Draw-time NMS: drop NaN-L when IoU≥0.5 vs a real row (safety if bridged slipped through)
    if "L" not in df.columns:
        return df.reset_index(drop=True)
    drop_idx: list = []
    rows = list(df.iterrows())
    for i, (ii, a) in enumerate(rows):
        if np.isfinite(a.get("L", np.nan)):
            continue
        ba = np.array([a["x1"], a["y1"], a["x2"], a["y2"]], dtype=np.float64)
        for jj, b in rows:
            if jj == ii or not np.isfinite(b.get("L", np.nan)):
                continue
            bb = np.array([b["x1"], b["y1"], b["x2"], b["y2"]], dtype=np.float64)
            xx1, yy1 = max(ba[0], bb[0]), max(ba[1], bb[1])
            xx2, yy2 = min(ba[2], bb[2]), min(ba[3], bb[3])
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            aa = max(0.0, ba[2] - ba[0]) * max(0.0, ba[3] - ba[1])
            ab = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
            if inter / max(aa + ab - inter, 1e-6) >= 0.50:
                drop_idx.append(ii)
                break
    if drop_idx:
        df = df.drop(index=drop_idx)
    return df.reset_index(drop=True)


def draw_player_rings(
    frame_bgr: np.ndarray,
    players_df: pd.DataFrame,
    H_p2i: np.ndarray | None,
) -> np.ndarray:
    """Draw perspective-accurate ground-plane rings under each player's skates."""
    out = frame_bgr
    H_img, W_img = out.shape[:2]
    ang = np.linspace(0, 2 * np.pi, 40)
    players_df = _filter_drawable_players(players_df)

    def _blend_poly(pts: np.ndarray, bgr: tuple[int, int, int]) -> None:
        x0 = max(0, int(pts[:, 0].min()) - 2)
        y0 = max(0, int(pts[:, 1].min()) - 2)
        x1 = min(W_img, int(pts[:, 0].max()) + 3)
        y1 = min(H_img, int(pts[:, 1].max()) + 3)
        if x1 > x0 and y1 > y0:
            roi = out[y0:y1, x0:x1]
            fill = roi.copy()
            cv2.fillPoly(fill, [pts - np.array([x0, y0], dtype=np.int32)], bgr)
            cv2.addWeighted(roi, 0.84, fill, 0.16, 0, dst=roi)

    for _, row in players_df.iterrows():
        role = int(row.get("role_cid", 4))
        if role == 6:
            continue
        team = str(row.get("team", "UNK"))
        rgb = TEAM_COLORS.get(team, TEAM_COLORS["UNK"])
        bgr = (rgb[2], rgb[1], rgb[0])

        fx_ft, fy_ft = row.get("foot_x_ft", np.nan), row.get("foot_y_ft", np.nan)
        bh = max(20.0, float(row["y2"] - row["y1"]))
        use_proj = False
        if H_p2i is not None and np.isfinite(fx_ft) and np.isfinite(fy_ft):
            r_ft = 3.6 if role == 3 else 3.0
            ring_ft = np.column_stack([fx_ft + r_ft * np.cos(ang), fy_ft + r_ft * np.sin(ang)])
            ring_px = np.round(_project_pts(ring_ft, H_p2i)).astype(np.int32)
            rw_px = float(ring_px[:, 0].max() - ring_px[:, 0].min())
            rh_px = float(ring_px[:, 1].max() - ring_px[:, 1].min())
            if 18.0 <= rw_px <= max(165.0, 1.35 * bh) and 6.0 <= rh_px <= max(80.0, 0.55 * bh):
                use_proj = True
                _blend_poly(ring_px, bgr)
                cv2.polylines(out, [ring_px], True, bgr, 2, cv2.LINE_AA)
                if role == 3:
                    ring2_ft = np.column_stack([fx_ft + (r_ft + 0.8) * np.cos(ang), fy_ft + (r_ft + 0.8) * np.sin(ang)])
                    ring2_px = np.round(_project_pts(ring2_ft, H_p2i)).astype(np.int32)
                    cv2.polylines(out, [ring2_px], True, (255, 255, 255), 1, cv2.LINE_AA)
        if not use_proj:
            fx, fy = int(round(row["foot_x_px"])), int(round(row["foot_y_px"]))
            ax = (int(bh * 0.28), int(bh * 0.10))
            x0, y0 = max(0, fx - ax[0] - 2), max(0, fy - ax[1] - 2)
            x1, y1 = min(W_img, fx + ax[0] + 3), min(H_img, fy + ax[1] + 3)
            if x1 > x0 and y1 > y0:
                roi = out[y0:y1, x0:x1]
                fill = roi.copy()
                cv2.ellipse(fill, (fx - x0, fy - y0), ax, 0, 0, 360, bgr, -1, cv2.LINE_AA)
                cv2.addWeighted(roi, 0.84, fill, 0.16, 0, dst=roi)
            cv2.ellipse(out, (fx, fy), ax, 0, 0, 360, bgr, 2, cv2.LINE_AA)

    return out


def draw_puck_and_sticks(
    frame_bgr: np.ndarray,
    sticks_df: pd.DataFrame | list[dict] | None,
    pucks_df: pd.DataFrame | None,
    H_p2i: np.ndarray | None = None,
    state: RenderState | None = None,
) -> np.ndarray:
    out = frame_bgr
    H_img, W_img = out.shape[:2]
    scale = max(1.0, W_img / 1280.0)

    # Render stick shaft segmentation masks + stick blade detections
    if isinstance(sticks_df, list) and sticks_df:
        for s in sticks_df:
            team = str(s.get("team", "UNK"))
            rgb = TEAM_COLORS.get(team, (226, 232, 240))
            bgr = (rgb[2], rgb[1], rgb[0])
            kind = s.get("kind", "")
            if kind == "shaft":
                poly = s.get("poly")
                if poly is not None and len(poly) >= 3:
                    pts = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)
                    x0, y0 = max(0, int(pts[:, 0].min()) - 2), max(0, int(pts[:, 1].min()) - 2)
                    x1, y1 = min(W_img, int(pts[:, 0].max()) + 3), min(H_img, int(pts[:, 1].max()) + 3)
                    if x1 > x0 and y1 > y0:
                        roi = out[y0:y1, x0:x1]
                        fill = roi.copy()
                        cv2.fillPoly(fill, [pts - np.array([x0, y0], dtype=np.int32)], bgr)
                        cv2.addWeighted(roi, 0.62, fill, 0.38, 0, dst=roi)
                    cv2.polylines(out, [pts], True, bgr, max(1, int(round(1.2 * scale))), cv2.LINE_AA)
                axis = s.get("axis")
                if axis is not None and len(axis) == 2:
                    p_top = (int(round(axis[0][0])), int(round(axis[0][1])))
                    p_bot = (int(round(axis[1][0])), int(round(axis[1][1])))
                    cv2.line(out, p_top, p_bot, (255, 255, 255), max(1, int(round(1.4 * scale))), cv2.LINE_AA)
                    cv2.circle(out, p_bot, max(2, int(round(2.5 * scale))), bgr, -1, cv2.LINE_AA)
            elif kind == "blade":
                box = s.get("box")
                if box is not None and len(box) == 4:
                    bx1, by1, bx2, by2 = [int(round(v)) for v in box]
                    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                    t_ln = max(1, int(round(1.8 * scale)))
                    cl = max(4, min(int(round(8 * scale)), (bx2 - bx1) // 3, (by2 - by1) // 3))
                    # Crisp tactical corner brackets around detected stick blade
                    for (px_a, py_a), (px_b, py_b), (px_c, py_c) in [
                        ((bx1, by1 + cl), (bx1, by1), (bx1 + cl, by1)),
                        ((bx2 - cl, by1), (bx2, by1), (bx2, by1 + cl)),
                        ((bx1, by2 - cl), (bx1, by2), (bx1 + cl, by2)),
                        ((bx2 - cl, by2), (bx2, by2), (bx2, by2 - cl)),
                    ]:
                        cv2.line(out, (px_a, py_a), (px_b, py_b), (255, 255, 255), t_ln, cv2.LINE_AA)
                        cv2.line(out, (px_b, py_b), (px_c, py_c), (255, 255, 255), t_ln, cv2.LINE_AA)
                    cv2.circle(out, (cx, cy), max(2, int(round(3.0 * scale))), bgr, -1, cv2.LINE_AA)
                    cv2.circle(out, (cx, cy), max(3, int(round(4.5 * scale))), (255, 255, 255), max(1, int(round(1.0 * scale))), cv2.LINE_AA)
    elif isinstance(sticks_df, pd.DataFrame) and len(sticks_df):
        for _, s in sticks_df.iterrows():
            bx, by = s.get("blade_x", np.nan), s.get("blade_y", np.nan)
            if np.isfinite(bx) and np.isfinite(by) and int(s.get("track_id", -1)) >= 0:
                cv2.circle(out, (int(bx), int(by)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    bgr = (PUCK_GLOW[2], PUCK_GLOW[1], PUCK_GLOW[0])
    if pucks_df is not None and len(pucks_df):
        p = pucks_df.sort_values("score", ascending=False).iloc[0]
        xf, yf = p.get("x_ft", np.nan), p.get("y_ft", np.nan)
        if state is not None and np.isfinite(xf) and np.isfinite(yf):
            # Break puck trail on any re-acquisition jump > 10 ft so it never draws a false arc across the ice
            if state.puck_trail_ft:
                lx, ly = state.puck_trail_ft[-1]
                if float(np.hypot(float(xf) - lx, float(yf) - ly)) > 10.0:
                    state.puck_trail_ft.clear()
            state.puck_trail_ft.append((float(xf), float(yf)))
            if len(state.puck_trail_ft) > 10:
                state.puck_trail_ft.pop(0)
            if H_p2i is not None and len(state.puck_trail_ft) >= 2:
                pts_px = np.round(_project_pts(np.array(state.puck_trail_ft), H_p2i)).astype(np.int32)
                for i in range(1, len(pts_px)):
                    if float(np.hypot(*(pts_px[i] - pts_px[i - 1]))) > 160.0:
                        continue
                    a = 0.15 + 0.65 * (i / max(len(pts_px) - 1, 1))
                    p0, p1 = (int(pts_px[i - 1][0]), int(pts_px[i - 1][1])), (int(pts_px[i][0]), int(pts_px[i][1]))
                    x0 = max(0, min(p0[0], p1[0]) - 6)
                    y0 = max(0, min(p0[1], p1[1]) - 6)
                    x1 = min(out.shape[1], max(p0[0], p1[0]) + 7)
                    y1 = min(out.shape[0], max(p0[1], p1[1]) + 7)
                    if x1 > x0 and y1 > y0:
                        roi = out[y0:y1, x0:x1]
                        seg = roi.copy()
                        cv2.line(seg, (p0[0] - x0, p0[1] - y0), (p1[0] - x0, p1[1] - y0), bgr, max(1, int(3 * a)), cv2.LINE_AA)
                        cv2.addWeighted(seg, a, roi, 1.0 - a, 0, dst=roi)
        px, py = int(round(p["px"])), int(round(p["py"]))
        cv2.circle(out, (px, py), 10, bgr, 2, cv2.LINE_AA)
        cv2.circle(out, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
    elif state is not None and len(state.puck_trail_ft):
        state.puck_trail_ft.clear()
    return out


def _pretty_system_line(system_info: dict | None) -> str:
    if not system_info:
        return ""
    off_s = str(system_info.get("off_system", "") or "")
    def_s = str(system_info.get("def_system", "") or "")
    rush = str(system_info.get("rush", "NONE") or "NONE")
    if not def_s or def_s == "INSUFFICIENT":
        return ""

    def _words(s: str) -> str:
        s = s.replace("NZ_", "").replace("_", " ").replace("(", " ").replace(")", "")
        return " ".join(w if any(ch.isdigit() for ch in w) else w.capitalize() for w in s.split())

    if rush != "NONE":
        return f"{rush} Rush"
    off_clean = "" if off_s in ("", "INSUFFICIENT", "NZ_TRANSITION") else _words(off_s)
    parts = [p for p in (off_clean, _words(def_s)) if p]
    return "  ·  ".join(parts)


def _draw_minimap(
    frame_wh: tuple[int, int],
    players_df: pd.DataFrame,
    pucks_df: pd.DataFrame | None,
    margin: int = 20,
    map_w: int = 300,
    events_df: pd.DataFrame | None = None,
    t_sec: float | None = None,
    system_info: dict | None = None,
    state: RenderState | None = None,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Frosted rink minimap sprite, bottom-right. Ice markings are cached; dots are per frame."""
    frame_w, frame_h = frame_wh
    map_h = int(round(map_w * (85.0 / 200.0)))
    scale = max(1.0, frame_w / 1280.0)
    sys_txt = _pretty_system_line(system_info)
    sh = int(round(24 * scale)) if sys_txt else 0
    gap = int(round(6 * scale)) if sys_txt else 0
    y0 = sh + gap
    x0 = 0
    r_px = int(round(CORNER_R / 200.0 * map_w))
    sprite_w = map_w + 8
    sprite_h = y0 + map_h + 8

    def ft2px(xf: float, yf: float) -> tuple[float, float]:
        ux = (xf + RINK_HALF_LEN) / (2.0 * RINK_HALF_LEN)
        uy = (yf + RINK_HALF_WID) / (2.0 * RINK_HALF_WID)
        return (x0 + ux * map_w, y0 + uy * map_h)

    ov = Image.new("RGBA", (sprite_w, sprite_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    if sys_txt:
        font_sys = _load_font(int(round(11 * scale)), bold=True)
        d.rounded_rectangle([x0, 0, x0 + map_w, sh], radius=int(round(7 * scale)), fill=(15, 20, 30, 212), outline=(255, 255, 255, 28), width=1)
        shown = sys_txt if d.textlength(sys_txt, font=font_sys) <= map_w - 22 else _ellipsize(d, sys_txt, font_sys, map_w - 22)
        d.text((x0 + int(11 * scale), int(5 * scale)), shown, font=font_sys, fill=(226, 232, 240, 240))

    # Soft drop shadow
    d.rounded_rectangle([x0 + 3, y0 + 5, x0 + map_w + 3, y0 + map_h + 5], radius=r_px, fill=(15, 23, 42, 110))
    # Frosted white ice base
    d.rounded_rectangle(
        [x0, y0, x0 + map_w, y0 + map_h],
        radius=r_px,
        fill=(248, 250, 252, 228),
        outline=(203, 213, 225, 240),
        width=2,
    )

    # Lines
    for xf, col, lw in [
        (-89.0, (239, 68, 68, 170), 1),
        (89.0, (239, 68, 68, 170), 1),
        (-25.0, (37, 99, 235, 200), 2),
        (25.0, (37, 99, 235, 200), 2),
        (0.0, (220, 38, 38, 210), 2),
    ]:
        p1 = ft2px(xf, -RINK_HALF_WID + (4.0 if abs(xf) > 80 else 1.0))
        p2 = ft2px(xf, RINK_HALF_WID - (4.0 if abs(xf) > 80 else 1.0))
        d.line([p1, p2], fill=col, width=lw)

    # Faceoff circles
    rc = 15.0 / 200.0 * map_w
    for cx, cy in [(0.0, 0.0)] + FACEOFF_CIRCLES:
        px, py = ft2px(cx, cy)
        col = (37, 99, 235, 130) if (cx == 0 and cy == 0) else (239, 68, 68, 130)
        d.ellipse([px - rc, py - rc, px + rc, py + rc], outline=col, width=1)

    # Players
    for _, row in players_df.iterrows():
        xf, yf = row.get("foot_x_ft", np.nan), row.get("foot_y_ft", np.nan)
        if not (np.isfinite(xf) and np.isfinite(yf)):
            continue
        xf = float(np.clip(xf, -RINK_HALF_LEN + 2, RINK_HALF_LEN - 2))
        yf = float(np.clip(yf, -RINK_HALF_WID + 2, RINK_HALF_WID - 2))
        px, py = ft2px(xf, yf)
        role = int(row.get("role_cid", 4))
        if role == 6:
            continue
        team = str(row.get("team", "UNK"))
        rgb = TEAM_COLORS.get(team, TEAM_COLORS["UNK"])
        rad = 4.5 if role != 6 else 3.2
        d.ellipse([px - rad - 1, py - rad - 1, px + rad + 1, py + rad + 1], fill=(255, 255, 255, 240))
        d.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(*rgb, 255))

    # Puck
    if pucks_df is not None and len(pucks_df):
        p = pucks_df.sort_values("score", ascending=False).iloc[0]
        xf, yf = p.get("x_ft", np.nan), p.get("y_ft", np.nan)
        if np.isfinite(xf) and np.isfinite(yf):
            px, py = ft2px(float(np.clip(xf, -99, 99)), float(np.clip(yf, -41, 41)))
            d.ellipse([px - 4.5, py - 4.5, px + 4.5, py + 4.5], fill=(*PUCK_GLOW, 220))
            d.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=(15, 23, 42, 255))

    origin = (int(frame_w - margin - map_w), int(frame_h - margin - (y0 + map_h)))
    return np.asarray(ov), origin


EVENT_COLORS: dict[str, tuple[int, int, int]] = {
    "SHOT_ATTEMPT": (239, 68, 68),
    "ONE_TIMER": (249, 115, 22),
    "REBOUND_SHOT": (239, 68, 68),
    "GOALIE_SCREEN": (245, 158, 11),
    "BLOCKED_SHOT": (234, 88, 12),
    "ZONE_ENTRY": (56, 189, 248),
    "ZONE_EXIT": (56, 189, 248),
    "ENTRY_DENIAL": (14, 165, 233),
    "DUMP_IN_RECOVERY": (34, 211, 238),
    "PASS_COMPLETE": (16, 185, 129),
    "BOARD_PASS": (16, 185, 129),
    "DROP_PASS": (16, 185, 129),
    "BREAKOUT_PASS": (16, 185, 129),
    "HIGH_TO_LOW_PASS": (16, 185, 129),
    "LOW_TO_HIGH_PASS": (16, 185, 129),
    "D_TO_D_PASS": (16, 185, 129),
    "STRETCH_PASS": (16, 185, 129),
    "ROYAL_ROAD_PASS": (250, 204, 21),
    "TURNOVER": (168, 85, 247),
    "PUCK_BATTLE": (245, 158, 11),
    "FACEOFF": (148, 163, 184),
    "ICING": (148, 163, 184),
}


def _clean_tid(tid: int) -> int:
    """Shot-offset track ids are tid + shot*1000. NHL player ids stay intact."""
    n = int(tid)
    if 1000 <= n < 100_000:
        return n % 1000
    return n


def _pretty_token(tok: str) -> str:
    tok = str(tok or "").strip()
    m = re.fullmatch(r"#?(\d+)", tok)
    if not m:
        return tok
    return f"#{_clean_tid(int(m.group(1)))}"


def _pass_route(sub: str) -> str:
    if "->" not in sub:
        return ""
    a, b = sub.split("->", 1)
    return f"{_pretty_token(a)} → {_pretty_token(b)}"


_SHOT_SUB = re.compile(r"^(CREASE|SLOT|POINT|CIRCLE)_SHOT(?:_(SOG|WIDE|BLOCKED|MISS))?$", re.I)


def _display_num(row) -> int:
    """Prefer stable per-team roster slot (HOME_S03 → 3) over raw track_id."""
    import re
    pid = str(row.get("player_id", "") or "")
    m = re.search(r"(\d+)$", pid)
    if m:
        return int(m.group(1))
    return _clean_tid(int(row.get("track_id", 0) or 0))


def _format_event_editorial(er: pd.Series, team_names: dict[str, str] | None = None) -> tuple[str, str, str]:
    """Return (team_abbrev, clean_title, right_stat) for the editorial broadcast play log."""
    def _s(v) -> str:
        # CSV round-trip turns "" into NaN, and NaN is truthy ("nan" leaked into the play log)
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)

    ev = _s(er.get("event", ""))
    sub = _s(er.get("subtype", ""))
    team = _s(er.get("team", ""))
    meta = _s(er.get("meta", ""))
    if team:
        t_lbl = (team_names or {}).get(team, team)
    elif ev == "PUCK_BATTLE":
        names = team_names or {}
        t_lbl = f"{names.get('HOME', 'HOME')}/{names.get('AWAY', 'AWAY')}"
    else:
        t_lbl = ""

    sub_c = re.sub(r"#(\d+)", lambda m: f"#{_clean_tid(int(m.group(1)))}", sub)

    title_map = {
        "ZONE_ENTRY": "Zone Entry",
        "ZONE_EXIT": "Zone Exit",
        "PASS_COMPLETE": "Pass Complete",
        "BREAKOUT_PASS": "Breakout Pass",
        "ROYAL_ROAD_PASS": "Royal Road Pass",
        "LOW_TO_HIGH_PASS": "Low-to-High Pass",
        "HIGH_TO_LOW_PASS": "High-to-Low Pass",
        "D_TO_D_PASS": "D-to-D Pass",
        "STRETCH_PASS": "Stretch Pass",
        "BOARD_PASS": "Board Pass",
        "DROP_PASS": "Drop Pass",
        "TURNOVER": "Turnover",
        "PASS": "Pass",
        "INTERCEPT": "Intercept",
        "GIVEAWAY": "Giveaway",
        "SHOT_ATTEMPT": "Shot",
        "GOAL": "Goal",
        "ONE_TIMER": "One-Timer",
        "REBOUND_SHOT": "Rebound Shot",
        "GOALIE_SCREEN": "Goalie Screen",
        "BLOCKED_SHOT": "Blocked Shot",
        "ENTRY_DENIAL": "Entry Denial",
        "DUMP_IN_RECOVERY": "Dump Recovery",
        "PUCK_BATTLE": "Puck Battle",
        "FACEOFF": "Faceoff",
        "ICING": "Icing",
    }
    base = title_map.get(ev, ev.replace("_", " ").title())
    shot_m = _SHOT_SUB.match(sub_c) if ev == "SHOT_ATTEMPT" else None
    route = _pass_route(sub_c) if "PASS" in ev else ""
    if shot_m:
        title = f"{shot_m.group(1).title()} Shot"
    elif route:
        title = f"{base}  {route}"
    elif ev in ("ZONE_ENTRY", "ZONE_EXIT") and sub_c:
        title = f"{sub_c.replace('_', ' ').title()} {base}"
        if "contested=" in meta:
            title = f"Contested {title}"
    elif ev == "TURNOVER" and sub_c:
        kind = ("Takeaway" if "TAKEAWAY" in sub_c.upper()
                else "Giveaway" if "GIVEAWAY" in sub_c.upper()
                else "Intercept" if "INTERCEPT" in sub_c.upper() else "Turnover")
        who = re.search(r"#\d+|\bS\d+\b", sub_c)
        title = f"{kind} {_pretty_token(who.group(0))}" if who else kind
    else:
        title = base

    # Extract single crisp primary stat (right-aligned)
    kv = {}
    for part in meta.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()
    if ev == "SHOT_ATTEMPT" and "xG" in kv:
        v_str = kv.get("v", "").replace("mph", " mph")
        outcome = (shot_m.group(2) or kv.get("outcome") or "").upper() if shot_m else (kv.get("outcome") or "")
        # Fenwick xG: blocked attempts carry none (matches compute_clip_analytics)
        xg_str = f"xG {kv['xG']}" if kv.get("xG") and outcome != "BLOCKED" else ""
        bits = [b for b in (outcome, v_str, xg_str) if b]
        stat = " · ".join(bits)
    else:
        stat = kv.get("v") or kv.get("len") or kv.get("dist") or kv.get("dy") or kv.get("dur") or kv.get("gap") or ""
        stat = stat.replace("mph", " mph").replace("ft", " ft")
    return t_lbl, title, stat


def _ellipsize(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> str:
    if max_w <= 8 or not text:
        return ""
    if draw.textlength(text, font=font) <= max_w:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid].rstrip() + "…", font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo].rstrip()
    return (cut + "…") if cut else ""


def _events_up_to(events_df: pd.DataFrame, t_sec: float, state: RenderState | None) -> pd.DataFrame:
    if state is None:
        return events_df[events_df["t"] <= t_sec].sort_values("t")
    if getattr(state, "_ev_id", None) is not id(events_df):
        evs = events_df.sort_values("t").reset_index(drop=True)
        state._ev_id = id(events_df)
        state._ev_t = evs["t"].to_numpy(dtype=np.float64)
        state._ev_df = evs
    idx = int(np.searchsorted(state._ev_t, float(t_sec), side="right"))
    return state._ev_df.iloc[:idx]


def _project_event_pts(pts_ft: list[tuple[float, float]], H_p2i: np.ndarray) -> np.ndarray | None:
    arr = np.array(pts_ft, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    return np.round(_project_pts(arr, H_p2i)).astype(np.int32)


def _draw_event_fx(
    img: np.ndarray,
    events_df: pd.DataFrame | None,
    t_sec: float | None,
    H_p2i: np.ndarray | None,
) -> np.ndarray:
    """Spatial markers on the ice plane for plays in the last ~2.5s.

    Pass routes draw as arrows (green complete / orange contested), zone
    entries+exits pulse as rings, turnovers get a cross, goals flash gold.
    """
    if events_df is None or not len(events_df) or H_p2i is None or t_sec is None:
        return img
    recent = events_df[(events_df["t"] <= float(t_sec)) & (events_df["t"] >= float(t_sec) - 2.5)]
    if not len(recent):
        return img
    out = img
    frame_h, frame_w = out.shape[:2]
    scale = max(1.0, frame_w / 1280.0)

    def _pt(er, xk: str, yk: str) -> tuple[float, float] | None:
        try:
            x, y = float(er.get(xk, np.nan)), float(er.get(yk, np.nan))
        except (TypeError, ValueError):
            return None
        return (x, y) if np.isfinite(x) and np.isfinite(y) else None

    for _, er in recent.iterrows():
        age = max(0.0, float(t_sec) - float(er["t"]))
        fade = max(0.30, 1.0 - age / 2.5)
        ev = str(er.get("event", "") or "")
        sub = str(er.get("subtype", "") or "")
        meta = str(er.get("meta", "") or "")
        col = EVENT_COLORS.get(ev, (226, 232, 240))
        contested = "contested=" in meta
        thick = max(1, int(round(2.2 * scale * fade)))

        if ev in ("PASS", "PASS_COMPLETE", "BOARD_PASS", "DROP_PASS", "BREAKOUT_PASS",
                  "HIGH_TO_LOW_PASS", "LOW_TO_HIGH_PASS", "D_TO_D_PASS", "STRETCH_PASS",
                  "ROYAL_ROAD_PASS") or ("PASS" in ev and ev != "ZONE_ENTRY"):
            p0, p1 = _pt(er, "x_start_ft", "y_start_ft"), _pt(er, "x_ft", "y_ft")
            # emit() stores end point in x_ft/y_ft for passes (x_end mirrors it)
            p1b = _pt(er, "x_end_ft", "y_end_ft")
            end = p1b if p1b is not None else p1
            if p0 is None or end is None:
                continue
            proj = _project_event_pts([p0, end], H_p2i)
            if proj is None:
                continue
            (ax, ay), (bx, by) = proj[0], proj[1]
            if contested or ev == "TURNOVER":
                bgr = (34, 140, 230)  # orange: broken-up pass
            else:
                bgr = (col[2], col[1], col[0])
            cv2.arrowedLine(out, (int(ax), int(ay)), (int(bx), int(by)), bgr, thick,
                            cv2.LINE_AA, tipLength=0.18)
            cv2.circle(out, (int(bx), int(by)), max(2, int(4 * scale * fade)), bgr, -1, cv2.LINE_AA)

        elif ev in ("ZONE_ENTRY", "ZONE_EXIT"):
            p = _pt(er, "x_ft", "y_ft")
            if p is None:
                continue
            proj = _project_event_pts([p], H_p2i)
            if proj is None:
                continue
            cx, cy = int(proj[0][0]), int(proj[0][1])
            r = max(6, int((10 + 14 * (1.0 - fade)) * scale))
            ring_col = (34, 140, 230) if contested else (col[2], col[1], col[0])
            cv2.circle(out, (cx, cy), r, ring_col, max(1, thick), cv2.LINE_AA)
            cv2.circle(out, (cx, cy), max(2, r // 3), ring_col, -1, cv2.LINE_AA)

        elif ev in ("TURNOVER", "INTERCEPT"):
            p = _pt(er, "x_ft", "y_ft")
            if p is None:
                continue
            proj = _project_event_pts([p], H_p2i)
            if proj is None:
                continue
            cx, cy = int(proj[0][0]), int(proj[0][1])
            s = max(4, int(7 * scale * fade))
            bgr = (col[2], col[1], col[0])
            cv2.line(out, (cx - s, cy - s), (cx + s, cy + s), bgr, thick, cv2.LINE_AA)
            cv2.line(out, (cx - s, cy + s), (cx + s, cy - s), bgr, thick, cv2.LINE_AA)

        elif ev in ("GOAL", "SHOT_ATTEMPT", "ONE_TIMER", "REBOUND_SHOT", "BLOCKED_SHOT"):
            p = _pt(er, "x_ft", "y_ft")
            if p is None:
                continue
            proj = _project_event_pts([p], H_p2i)
            if proj is None:
                continue
            cx, cy = int(proj[0][0]), int(proj[0][1])
            bgr = (34, 197, 94) if ev == "GOAL" else (col[2], col[1], col[0])
            r = max(3, int((8 if ev == "GOAL" else 5) * scale * fade))
            cv2.circle(out, (cx, cy), r, bgr, max(1, thick), cv2.LINE_AA)

    return out


def _draw_events_overlay(
    frame_wh: tuple[int, int],
    events_df: pd.DataFrame | None,
    t_sec: float | None,
    H_p2i: np.ndarray | None = None,
    team_logos: dict[str, Image.Image] | None = None,
    team_names: dict[str, str] | None = None,
    state: RenderState | None = None,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Play-log card sprite. Rebuilt only when the visible rows or the 3s highlight change."""
    if events_df is None or not len(events_df) or t_sec is None:
        return None
    frame_w, frame_h = frame_wh
    past = _events_up_to(events_df, float(t_sec), state)
    if not len(past):
        return None
    scale = max(1.0, frame_w / 1280.0)
    tail = past.tail(4)
    hot = (float(t_sec) - float(tail["t"].iloc[-1])) <= 3.0
    key = (
        tuple(
            (str(r.event), str(r.subtype), str(r.team), round(float(r.t), 3))
            for r in tail.itertuples(index=False)
        ),
        hot,
        round(scale, 3),
        int(frame_w),
        int(frame_h),
    )
    if state is not None and state.playlog_key == key and state.playlog_sprite is not None:
        return state.playlog_sprite, state.playlog_origin

    font_hdr = _load_font(int(round(11 * scale)), bold=True)
    font_team = _load_font(int(round(13 * scale)), bold=True)
    font_title = _load_font(int(round(14 * scale)), bold=False)
    font_title_b = _load_font(int(round(14 * scale)), bold=True)
    font_stat = _load_font(int(round(12 * scale)), bold=True)

    # Pre-scale crisp team logos for the play log
    log_logos: dict[str, Image.Image] = {}
    lsz = int(round(22 * scale))
    if team_logos:
        for k, im in team_logos.items():
            if im is not None:
                log_logos[k] = im.resize((lsz, lsz), Image.LANCZOS)

    rows_list = list(past.tail(4).iterrows())
    n_rows = len(rows_list)
    hdr_h = int(round(30 * scale))
    row_h = int(round(38 * scale))
    pad_b = int(round(8 * scale))
    panel_w = int(round(460 * scale))
    panel_h = hdr_h + n_rows * row_h + pad_b
    pad_s = int(round(8 * scale))
    x0 = 0
    y0 = 0
    y1 = panel_h
    ov = Image.new("RGBA", (panel_w + pad_s, panel_h + pad_s), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    rad = int(round(12 * scale))

    # Deep drop shadow + frosted broadcast-grade charcoal card
    d.rounded_rectangle([x0 + int(3 * scale), y0 + int(6 * scale), x0 + panel_w + int(3 * scale), y1 + int(6 * scale)], radius=rad, fill=(4, 7, 14, 130))
    d.rounded_rectangle(
        [x0, y0, x0 + panel_w, y1],
        radius=rad,
        fill=(12, 17, 27, 232),
        outline=(255, 255, 255, 42),
        width=max(1, int(round(1.2 * scale))),
    )

    # Header bar with live dot + title + event count pill
    dot_r = int(round(3.5 * scale))
    dot_cx = x0 + int(round(16 * scale))
    dot_cy = y0 + hdr_h // 2
    d.ellipse([dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r], fill=(56, 189, 248, 245))
    d.text((dot_cx + int(round(10 * scale)), y0 + int(round(8 * scale))), "PLAY LOG", font=font_hdr, fill=(203, 213, 225, 235))
    cnt_txt = f"{len(past)} EVENTS"
    cb = d.textbbox((0, 0), cnt_txt, font=font_hdr)
    d.text((x0 + panel_w - int(round(14 * scale)) - (cb[2] - cb[0]), y0 + int(round(8 * scale))), cnt_txt, font=font_hdr, fill=(148, 163, 184, 210))

    # Render newest at top of list so eye reads top-down naturally
    for idx_r, (_, er) in enumerate(reversed(rows_list)):
        ry0 = y0 + hdr_h + idx_r * row_h
        ry1 = ry0 + row_h
        d.line([(x0 + int(12 * scale), ry0), (x0 + panel_w - int(12 * scale), ry0)], fill=(255, 255, 255, 22), width=1)

        age_s = max(0.0, t_sec - float(er["t"]))
        is_latest = (idx_r == 0 and age_s <= 3.0)
        ev_name = str(er.get("event", "") or "")
        is_goal = (ev_name == "GOAL")
        is_shot = ev_name in ("SHOT_ATTEMPT", "ONE_TIMER", "REBOUND_SHOT", "RUSH_SHOT")
        team = str(er.get("team", "") or "")
        t_rgb = TEAM_COLORS.get(team, (148, 163, 184))
        t_lbl, title, stat = _format_event_editorial(er, team_names=team_names)

        # Opaque dark-tinted highlight for latest play / GOAL (avoids punching alpha hole in charcoal card!)
        if is_goal:
            d.rounded_rectangle([x0 + int(6 * scale), ry0 + int(3 * scale), x0 + panel_w - int(6 * scale), ry1 - int(3 * scale)], radius=int(round(7 * scale)), fill=(46, 36, 12, 245))
        elif is_latest:
            d.rounded_rectangle([x0 + int(6 * scale), ry0 + int(3 * scale), x0 + panel_w - int(6 * scale), ry1 - int(3 * scale)], radius=int(round(7 * scale)), fill=(26, 36, 54, 245))

        # Crisp 3.5px team accent bar
        bar_x = x0 + int(round(12 * scale))
        bar_col = (250, 204, 21) if is_goal else t_rgb
        bar_a = 255 if (is_latest or is_goal) else 155
        d.rounded_rectangle([bar_x, ry0 + int(7 * scale), bar_x + int(round(3.5 * scale)), ry1 - int(7 * scale)], radius=int(round(2 * scale)), fill=(*bar_col, bar_a))

        tx = bar_x + int(round(10 * scale))
        # Embedded crisp team logo
        logo_im = log_logos.get(team)
        if logo_im is not None:
            ly = ry0 + (row_h - lsz) // 2
            ov.alpha_composite(logo_im, (tx, ly))
            tx += lsz + int(round(8 * scale))
        elif t_lbl:
            d.text((tx, ry0 + int(round(10 * scale))), t_lbl, font=font_team, fill=(241, 245, 249, 250 if is_latest else 175))
            tx += int(round(36 * scale))

        if t_lbl and logo_im is not None:
            d.text((tx, ry0 + int(round(10 * scale))), t_lbl, font=font_team, fill=(226, 232, 240, 245 if (is_latest or is_goal) else 165))
            tx += int(round(38 * scale))

        title_font = font_title_b if (is_latest or is_goal) else font_title
        title_col = (254, 240, 138, 255) if is_goal else ((255, 255, 255, 255) if is_latest else (186, 198, 214, 225))
        title_max = panel_w - (tx - x0) - int(round(16 * scale))
        if stat:
            sb_pre = d.textbbox((0, 0), stat, font=font_stat)
            title_max -= (sb_pre[2] - sb_pre[0]) + int(round(28 * scale))
        title = _ellipsize(d, title, title_font, max(24, title_max))
        d.text((tx, ry0 + int(round(10 * scale))), title, font=title_font, fill=title_col)

        if stat:
            sb = d.textbbox((0, 0), stat, font=font_stat)
            sw = sb[2] - sb[0]
            sh = sb[3] - sb[1]
            px_pad = int(round(8 * scale))
            py_pad = int(round(4 * scale))
            pill_x1 = x0 + panel_w - int(round(12 * scale))
            pill_x0 = pill_x1 - sw - 2 * px_pad
            pill_y0 = ry0 + (row_h - (sh + 2 * py_pad)) // 2
            pill_y1 = pill_y0 + sh + 2 * py_pad
            if is_goal:
                p_bg, p_fg = (250, 204, 21, 250), (15, 23, 42, 255)
            elif is_shot:
                p_bg, p_fg = (14, 64, 96, 245), (186, 230, 253, 255)
            elif is_latest:
                p_bg, p_fg = (38, 52, 74, 245), (241, 245, 249, 255)
            else:
                p_bg, p_fg = (26, 35, 50, 245), (186, 200, 218, 245)
            d.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=int(round(6 * scale)), fill=p_bg)
            d.text((pill_x0 + px_pad, pill_y0 + py_pad - int(round(1 * scale))), stat, font=font_stat, fill=p_fg)

    origin = (int(round(22 * scale)), int(frame_h - int(round(22 * scale)) - panel_h))
    sprite = np.asarray(ov)
    if state is not None:
        state.playlog_key = key
        state.playlog_sprite = sprite
        state.playlog_origin = origin
    return sprite, origin


def _draw_pills_and_hud(
    frame_bgr: np.ndarray,
    players_df: pd.DataFrame,
    residual_ft: float | None = None,
    speeds_mph: dict[int, float] | None = None,
    team_logos: dict[str, Image.Image] | None = None,
    team_names: dict[str, str] | None = None,
    H_p2i: np.ndarray | None = None,
    state: RenderState | None = None,
) -> None:
    """Stamp skate logos and name pills as small sprites. No full-frame PIL buffer."""
    frame_h, frame_w = frame_bgr.shape[:2]
    meas = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    scale = max(1.0, frame_w / 1280.0)
    font_pill = _load_font(int(round(13 * scale)), bold=True)

    # Pre-scale logos once for ground rings (perspective-flattened) and pill badges
    ring_logos: dict[str, Image.Image] = {}
    pill_logos: dict[str, Image.Image] = {}
    if team_logos:
        rw, rh = int(round(30 * scale)), int(round(18 * scale))
        ps = int(round(16 * scale))
        for k, im in team_logos.items():
            if im is not None:
                ring_logos[k] = im.resize((rw, rh), Image.LANCZOS)
                pill_logos[k] = im.resize((ps, ps), Image.LANCZOS)

    # Per-clip Lab centroids for anti-glitch team override on the pill
    _lab_home = _lab_away = None
    if "L" in players_df.columns and "team" in players_df.columns:
        _h = players_df.loc[players_df["team"] == "HOME", "L"].dropna()
        _a = players_df.loc[players_df["team"] == "AWAY", "L"].dropna()
        if len(_h) >= 8 and len(_a) >= 8 and abs(float(_h.median()) - float(_a.median())) >= 18.0:
            _lab_home, _lab_away = float(_h.median()), float(_a.median())

    players_df = _filter_drawable_players(players_df)
    placed: list[tuple[int, int, int, int]] = []
    for _, row in players_df.sort_values("track_id").iterrows():
        role = int(row.get("role_cid", 4))
        if role == 6:
            continue
        team = str(row.get("team", "UNK"))
        # First principles: if this frame's torso L strongly belongs to the other jersey, fix the pill
        # (stops track-locked wrong-team logos during crossings / Lab flicker).
        if _lab_home is not None and team in ("HOME", "AWAY") and np.isfinite(row.get("L", np.nan)):
            L = float(row["L"])
            mid = 0.5 * (_lab_home + _lab_away)
            sep = abs(_lab_away - _lab_home)
            if abs(L - mid) >= 0.28 * sep:
                lab_tm = "HOME" if L < mid else "AWAY"
                if lab_tm != team:
                    team = lab_tm
        # Hide unreliable pills during heavy occlusion (jersey crop polluted → team/ID glitch)
        if float(row.get("max_iou", 0.0) or 0.0) >= 0.45:
            continue
        rgb = TEAM_COLORS.get(team, TEAM_COLORS["UNK"])
        tid = int(row["track_id"])

        # Composite perspective-flattened team logo at the EXACT same projected center as draw_player_rings
        if team in ring_logos:
            rl = ring_logos[team]
            fx_ft, fy_ft = row.get("foot_x_ft", np.nan), row.get("foot_y_ft", np.nan)
            if H_p2i is not None and np.isfinite(fx_ft) and np.isfinite(fy_ft):
                c_px = _project_pts(np.array([[fx_ft, fy_ft]], dtype=np.float64), H_p2i)[0]
                fx, fy = int(round(c_px[0])), int(round(c_px[1]))
            elif np.isfinite(row.get("foot_x_px", np.nan)) and np.isfinite(row.get("foot_y_px", np.nan)):
                fx, fy = int(round(row["foot_x_px"])), int(round(row["foot_y_px"]))
            else:
                fx, fy = None, None
            if fx is not None and 0 <= fx < frame_w and 0 <= fy < frame_h:
                _blend_rgba(frame_bgr, rl, fx - rl.width // 2, fy - rl.height // 2)

        # Temporal speed EMA + hysteresis (eliminates pill width jumping / flicker!)
        raw_spd = (speeds_mph or {}).get(tid)
        if state is not None:
            if raw_spd is not None:
                prev_s = state.speed_ema.get(tid, raw_spd)
                spd = 0.80 * prev_s + 0.20 * raw_spd
                state.speed_ema[tid] = spd
            else:
                spd = state.speed_ema.get(tid)
            was_shown = state.speed_shown.get(tid, False)
            show_spd = (spd is not None) and ((spd >= 6.5) or (was_shown and spd >= 3.5))
            state.speed_shown[tid] = show_spd
        else:
            spd = raw_spd
            show_spd = spd is not None and spd >= 5.0

        t_lbl = (team_names or {}).get(team, team)
        disp_tid = _display_num(row)
        base = f"G #{disp_tid}" if role == 3 else f"#{disp_tid} {t_lbl}"
        label = f"{base} · {spd:.0f} mph" if (show_spd and spd is not None) else base

        bbox = meas.textbbox((0, 0), label, font=font_pill)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = int(8 * scale), int(4 * scale)
        has_logo = team in pill_logos
        logo_w = (pill_logos[team].width + int(5 * scale)) if has_logo else 0
        pw, ph = tw + 2 * pad_x + logo_w, max(th + 2 * pad_y, int(20 * scale))

        cx = 0.5 * (float(row["x1"]) + float(row["x2"]))
        targ_x = float(np.clip(cx - pw / 2.0, 8, frame_w - pw - 8))
        targ_y = float(max(8, float(row["y1"]) - ph - 8.0 * scale))

        # Gentle repulsion (max 2 steps so labels never fly away)
        for _ in range(2):
            hit = any(
                not (targ_x + pw + 2 < bx1 or targ_x - 2 > bx2 or targ_y + ph + 2 < by1 or targ_y - 2 > by2)
                for (bx1, by1, bx2, by2) in placed
            )
            if not hit:
                break
            targ_y = max(6.0, targ_y - (ph + 3.0))

        # Snappy EMA damping on pill (x, y) -> locked to player with zero trailing lag
        if state is not None:
            if tid in state.pill_xy:
                ox, oy = state.pill_xy[tid]
                targ_x = 0.15 * ox + 0.85 * targ_x
                targ_y = 0.15 * oy + 0.85 * targ_y
            state.pill_xy[tid] = (targ_x, targ_y)

        px1, py1 = int(round(targ_x)), int(round(targ_y))
        placed.append((px1, py1, px1 + pw, py1 + ph))

        pill = Image.new("RGBA", (pw + 2, ph + 3), (0, 0, 0, 0))
        pdw = ImageDraw.Draw(pill)
        pdw.rounded_rectangle([1, 2, pw + 1, ph + 2], radius=int(7 * scale), fill=(15, 23, 42, 120))
        pdw.rounded_rectangle([0, 0, pw, ph], radius=int(7 * scale), fill=(*rgb, 226), outline=(255, 255, 255, 145), width=1)
        if has_logo:
            pill.alpha_composite(pill_logos[team], (pad_x - 2, (ph - pill_logos[team].height) // 2))
        pdw.text((pad_x + logo_w, (ph - th) // 2 - 1), label, font=font_pill, fill=(255, 255, 255, 255))
        _blend_rgba(frame_bgr, pill, px1, py1)


def recover_H_from_players(players_df: pd.DataFrame) -> np.ndarray | None:
    """Recover H_plane_to_image from player (foot_x_ft, foot_y_ft) -> (foot_x_px, foot_y_px)."""
    ok = players_df.dropna(subset=["foot_x_ft", "foot_y_ft", "foot_x_px", "foot_y_px"])
    if len(ok) < 4:
        return None
    src = ok[["foot_x_ft", "foot_y_ft"]].to_numpy(dtype=np.float64)
    dst = ok[["foot_x_px", "foot_y_px"]].to_numpy(dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H


def render_modern_frame(
    frame_bgr: np.ndarray,
    players_df: pd.DataFrame,
    sticks_df: pd.DataFrame | None = None,
    pucks_df: pd.DataFrame | None = None,
    H_p2i: np.ndarray | None = None,
    residual_ft: float | None = None,
    all_players_df: pd.DataFrame | None = None,
    frame_idx: int | None = None,
    team_logos: dict[str, Image.Image] | None = None,
    team_names: dict[str, str] | None = None,
    state: RenderState | None = None,
    events_df: pd.DataFrame | None = None,
    t_sec: float | None = None,
    system_info: dict | None = None,
) -> np.ndarray:
    """Render full modern broadcast overlay onto a BGR frame."""
    if H_p2i is None:
        H_p2i = recover_H_from_players(players_df)
    img = frame_bgr.copy()
    if H_p2i is not None:
        img = draw_homography_overlay(img, H_p2i, alpha=0.26)
    speeds_mph: dict[int, float] = {}
    if all_players_df is not None and frame_idx is not None:
        img, speeds_mph = draw_trails_and_vectors(img, all_players_df, frame_idx, H_p2i)
    img = draw_player_rings(img, players_df, H_p2i)
    img = draw_puck_and_sticks(img, sticks_df, pucks_df, H_p2i=H_p2i, state=state)
    img = _draw_event_fx(img, events_df, t_sec, H_p2i)

    _draw_pills_and_hud(
        img, players_df, residual_ft=residual_ft, speeds_mph=speeds_mph,
        team_logos=team_logos, team_names=team_names, H_p2i=H_p2i, state=state,
    )
    card = _draw_events_overlay(
        (img.shape[1], img.shape[0]), events_df, t_sec,
        team_logos=team_logos, team_names=team_names, state=state,
    )
    if card is not None:
        sprite, (cx, cy) = card
        _blend_rgba(img, sprite, cx, cy)
    mini = _draw_minimap(
        (img.shape[1], img.shape[0]), players_df, pucks_df,
        map_w=int(round(300 * max(1.0, img.shape[1] / 1280.0))),
        system_info=system_info, state=state,
    )
    if mini is not None:
        msprite, (mx, my) = mini
        _blend_rgba(img, msprite, mx, my)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--frame", type=int, default=705)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.csv_dir)
    players = pd.read_csv(d / "players.csv")
    sticks = pd.read_csv(d / "sticks.csv") if (d / "sticks.csv").exists() else pd.DataFrame()
    pucks = pd.read_csv(d / "pucks.csv") if (d / "pucks.csv").exists() else pd.DataFrame()
    rink = pd.read_csv(d / "rink.csv") if (d / "rink.csv").exists() else pd.DataFrame()

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    assert ok, f"Could not read frame {args.frame}"

    pf = players[players["frame"] == args.frame].copy()
    sf = sticks[sticks["frame"] == args.frame].copy() if len(sticks) else None
    pkf = pucks[pucks["frame"] == args.frame].copy() if len(pucks) else None
    # Match extract_clip.py 1280px width scaling if video is higher-res than CSV coords
    fh, fw = frame.shape[:2]
    if fw > 1285 and players["x2"].max() <= 1285:
        sx = fw / 1280.0
        sy = fh / round(fh * 1280.0 / fw)
        for col in ("x1", "x2", "foot_x_px"):
            if col in pf:
                pf[col] = pf[col] * sx
        for col in ("y1", "y2", "foot_y_px"):
            if col in pf:
                pf[col] = pf[col] * sy
        if sf is not None and len(sf):
            for col in ("blade_x", "wrist_x", "box_x1", "box_x2"):
                if col in sf:
                    sf[col] = sf[col] * sx
            for col in ("blade_y", "wrist_y", "box_y1", "box_y2"):
                if col in sf:
                    sf[col] = sf[col] * sy
        if pkf is not None and len(pkf):
            pkf["px"] = pkf["px"] * sx
            pkf["py"] = pkf["py"] * sy
    res_ft = None
    H_p2i = None
    if len(rink) and (rink["frame"] == args.frame).any():
        rrow = rink[rink["frame"] == args.frame].iloc[0]
        res_ft = float(rrow.get("residual_ft", np.nan))
        if all(f"h{k}" in rrow and np.isfinite(rrow[f"h{k}"]) for k in range(9)):
            H_i2f = np.array([float(rrow[f"h{k}"]) for k in range(9)], dtype=np.float64).reshape(3, 3)
            # Account for frame upscale if CSV was extracted at 1280px width
            if fw > 1285 and players["x2"].max() <= 1285:
                S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
                H_i2f = H_i2f @ S_inv
            try:
                H_p2i = np.linalg.inv(H_i2f)
            except np.linalg.LinAlgError:
                H_p2i = None

    out = render_modern_frame(frame, pf, sf, pkf, H_p2i=H_p2i, residual_ft=res_ft, all_players_df=players, frame_idx=args.frame)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
